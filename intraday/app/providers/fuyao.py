from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx

from .base import CORE_INDICES, BaseMarketProvider, normalize_stock_code
from .news import rule_analyze_news_item

FUYAO_BASE_URL = "https://fuyao.aicubes.cn"

INDEX_THSCODE_MAP: Dict[str, str] = {
    "000001": "000001.SH",
    "399001": "399001.SZ",
    "399006": "399006.SZ",
    "000300": "000300.SH",
    "000852": "000852.SH",
    "000688": "000688.SH",
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "-" or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "-" or val == "":
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _format_fuyao_exc(exc: Exception, timeout: float) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"Fuyao HTTP {exc.response.status_code} ({exc.request.url.path})"
    msg = str(exc).strip()
    err_type = type(exc).__name__
    if msg:
        if isinstance(exc, RuntimeError) or err_type in msg:
            return msg
        return f"{err_type}: {msg}"
    return f"{err_type} (timeout={timeout}s)"


def to_thscode(code: str) -> str | None:
    """Normalize a 6-digit A-share / index / ETF code to Fuyao thscode (e.g. 600519.SH)."""
    raw = str(code or "").strip().upper()
    if not raw:
        return None
    if "." in raw and raw.split(".")[0].isdigit() and len(raw.split(".")[0]) == 6:
        return raw
    if raw in INDEX_THSCODE_MAP:
        return INDEX_THSCODE_MAP[raw]
    norm = normalize_stock_code(raw)
    if not norm:
        return None
    mkt = norm["market"].upper()
    return f"{norm['code']}.{mkt}"


def _load_fuyao_api_key() -> str:
    env_key = (os.environ.get("HITHINK_FINANCE_API_KEY") or "").strip()
    if env_key:
        return env_key
    root_dir = Path(__file__).resolve().parent.parent.parent
    for cand in (root_dir.parent / "config.json", root_dir / "config.json"):
        if cand.exists():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                k = str(data.get("fuyao_api_key") or "").strip()
                if k:
                    return k
            except Exception:
                pass
    return ""


class FuyaoProvider(BaseMarketProvider):
    """Official Channel: Hithink Fuyao Financial-API (REST, zero anti-bot IP blocking)."""

    name = "fuyao"
    label = "同花顺 Fuyao（官方通道）"
    role = "primary"

    def __init__(self, timeout: float = 4.5, api_key: str | None = None) -> None:
        self.timeout = timeout
        self.api_key = (api_key if api_key is not None else _load_fuyao_api_key()).strip()
        self.enabled = bool(self.api_key)
        self._sem = asyncio.Semaphore(3)
        self._client = httpx.AsyncClient(
            base_url=FUYAO_BASE_URL,
            timeout=timeout,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=6),
        )
        self.limit_stats_ttl: float = 45.0
        self.pulse_ttl: float = 50.0
        self.news_ttl: float = 45.0
        self._limit_stats_cache: tuple[float, tuple[Dict[str, Any] | None, Dict[str, Any] | None]] = (
            0.0,
            (None, None),
        )
        self._limit_stats_lock = asyncio.Lock()
        self._pulse_cache: tuple[float, Dict[str, Any]] = (0.0, {})
        self._pulse_cached_at: float = 0.0
        self._pulse_lock = asyncio.Lock()
        self._news_cache: tuple[float, List[Dict[str, Any]]] = (0.0, [])
        self._news_lock = asyncio.Lock()

    async def close(self) -> None:
        await self._client.aclose()

    async def _get(
        self,
        path: str,
        params: Dict[str, Any] | None = None,
        retries: int = 2,
    ) -> Dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("未配置 fuyao_api_key")

        max_attempts = max(1, retries)
        headers = {"X-api-key": self.api_key, "User-Agent": "A-Share-Workbench/2.0"}
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            acquired = False
            try:
                try:
                    await asyncio.wait_for(self._sem.acquire(), timeout=self.timeout)
                    acquired = True
                except asyncio.TimeoutError as exc:
                    raise RuntimeError(f"Fuyao 并发队列繁忙超时 (>{self.timeout}s)") from exc

                try:
                    resp = await self._client.get(path, params=params, headers=headers, timeout=self.timeout)
                finally:
                    if acquired:
                        self._sem.release()

                if resp.status_code == 429:
                    last_err = RuntimeError("Fuyao HTTP 429 rate limited")
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.4 * (attempt + 1))
                        continue
                    raise last_err
                if resp.status_code == 504:
                    raise RuntimeError(f"Fuyao HTTP 504 Gateway Time-out ({path})")
                if resp.status_code in (502, 503):
                    last_err = RuntimeError(f"Fuyao HTTP {resp.status_code} ({path})")
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.25 * (attempt + 1))
                        continue
                    raise last_err
                resp.raise_for_status()
                payload = resp.json()
                code = payload.get("code")
                if code == 0:
                    return payload.get("data") or {}
                if code == 4001:
                    last_err = RuntimeError("Fuyao rate limited (code=4001)")
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.4 * (attempt + 1))
                        continue
                    raise last_err
                if code in (5001, 5002, 5003):
                    last_err = RuntimeError(f"Fuyao upstream error code={code}: {payload.get('message')}")
                    if attempt < max_attempts - 1:
                        await asyncio.sleep(0.3 * (attempt + 1))
                        continue
                    raise last_err
                # 1xxx / 2xxx / 3xxx: client/auth/data-not-ready errors -> do not retry
                raise RuntimeError(f"Fuyao API error code={code}: {payload.get('message')}")
            except (httpx.ReadTimeout, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                last_err = exc
                if attempt < max_attempts - 1:
                    await asyncio.sleep(0.25 * (attempt + 1))
                    continue
                raise RuntimeError(_format_fuyao_exc(exc, self.timeout)) from exc
        raise RuntimeError(f"Fuyao request failed: {last_err}")

    async def _fetch_limit_stats_cached(
        self, force: bool = False
    ) -> tuple[Dict[str, Any] | None, Dict[str, Any] | None]:
        now = time.monotonic()
        if not force and now < self._limit_stats_cache[0]:
            return self._limit_stats_cache[1]

        async with self._limit_stats_lock:
            now = time.monotonic()
            if not force and now < self._limit_stats_cache[0]:
                return self._limit_stats_cache[1]

            stat_d, ld_d = await asyncio.gather(
                self._get("/api/a-share/special-data/limit-up-statistics"),
                self._get("/api/a-share/special-data/limit-down-pool", {"page": 1, "size": 1}),
                return_exceptions=True,
            )
            stat_ok = stat_d if not isinstance(stat_d, Exception) and isinstance(stat_d, dict) else None
            ld_ok = ld_d if not isinstance(ld_d, Exception) and isinstance(ld_d, dict) else None
            if stat_ok is not None or ld_ok is not None:
                res = (stat_ok, ld_ok)
                self._limit_stats_cache = (time.monotonic() + self.limit_stats_ttl, res)
                return res
            if self._limit_stats_cache[1] != (None, None):
                return self._limit_stats_cache[1]
            return (None, None)

    async def fetch_indices_and_breadth(self) -> Dict[str, Any]:
        idx_codes = [to_thscode(item["code"]) for item in CORE_INDICES]
        thscodes_str = ",".join(c for c in idx_codes if c)

        snap_task = self._get("/api/a-share-index/prices/snapshot", {"thscodes": thscodes_str})
        stats_task = self._fetch_limit_stats_cached(force=False)

        snap_data, (stat_data, ld_data) = await asyncio.gather(snap_task, stats_task)

        items_map = {str(r.get("thscode", "")).upper(): r for r in (snap_data.get("item") or [])}
        indices: List[Dict[str, Any]] = []
        total_turnover = 0.0

        for meta in CORE_INDICES:
            ths = to_thscode(meta["code"]) or ""
            row = items_map.get(ths)
            if not row:
                continue
            price = _safe_float(row.get("last_price"))
            chg = _safe_float(row.get("price_change"))
            pct = _safe_float(row.get("price_change_ratio_pct"))
            pre_close = _safe_float(row.get("prev_price"))
            vol = _safe_float(row.get("volume"))
            amt = _safe_float(row.get("turnover"))
            if meta["code"] in ("000001", "399001"):
                total_turnover += amt

            indices.append(
                {
                    "code": meta["code"],
                    "name": meta["name"],
                    "style": meta["style"],
                    "price": round(price, 2),
                    "change": round(chg, 2),
                    "pct": round(pct, 2),
                    "pre_close": round(pre_close, 2),
                    "volume": vol,
                    "amount": amt,
                }
            )

        stat_ok = not isinstance(stat_data, Exception) and isinstance(stat_data, dict)
        limit_up = 0
        broken_limit = 0
        seal_rate_pct = 0.0
        if stat_ok:
            limit_up = _safe_int(stat_data.get("limit_up_stock_count"))
            broken_limit = _safe_int(stat_data.get("open_stock_count"))
            seal_rate_pct = round(_safe_float(stat_data.get("seal_rate")) * 100.0, 1)

        ld_ok = not isinstance(ld_data, Exception) and isinstance(ld_data, dict)
        limit_down = 0
        if ld_ok:
            limit_down = _safe_int((ld_data.get("pagination") or {}).get("total"))

        limit_exact = bool(stat_ok or ld_ok)
        note = (
            "同花顺官方 Fuyao 指数快照 + 精准涨跌停统计"
            if limit_exact
            else "同花顺官方 Fuyao 指数快照（涨跌停统计暂不可用）"
        )

        return {
            "indices": indices,
            "breadth": {
                "up": 0,
                "down": 0,
                "flat": 0,
                "total": 0,
                "up_ratio": 50.0,
                "limit_up": limit_up,
                "limit_down": limit_down,
                "broken_limit": broken_limit,
                "seal_rate_pct": seal_rate_pct,
                "strong_up": limit_up,
                "strong_down": limit_down,
                "total_turnover": total_turnover,
                "estimated": False,
                "limit_exact": limit_exact,
                "note": note,
            },
        }

    async def fetch_watchlist_quotes(self, codes: List[str]) -> Dict[str, Dict[str, Any]]:
        ths_list = []
        code_by_ths: Dict[str, str] = {}
        for c in codes:
            ths = to_thscode(c)
            if ths:
                ths_list.append(ths)
                code_by_ths[ths] = str(c).strip()
        if not ths_list:
            return {}

        data = await self._get("/api/a-share/prices/snapshot", {"thscodes": ",".join(ths_list)})
        out: Dict[str, Dict[str, Any]] = {}
        for row in data.get("item") or []:
            ths = str(row.get("thscode") or "").upper()
            ticker = str(row.get("ticker") or code_by_ths.get(ths, ""))
            if not ticker:
                continue
            out[ticker] = {
                "price": round(_safe_float(row.get("last_price")), 2),
                "change": round(_safe_float(row.get("price_change")), 2),
                "pct": round(_safe_float(row.get("price_change_ratio_pct")), 2),
                "amount": round(_safe_float(row.get("turnover")), 2),
                "volume": _safe_float(row.get("volume")),
            }
        return out

    async def fetch_market_pulse(self, force: bool = False) -> Dict[str, Any]:
        """Fetch official Fuyao limit-up ladder, seal rate & intraday anomaly reasons (50s cache)."""
        now = time.monotonic()
        if not force and now < self._pulse_cache[0] and self._pulse_cache[1]:
            return self._pulse_cache[1]

        async with self._pulse_lock:
            now = time.monotonic()
            if not force and now < self._pulse_cache[0] and self._pulse_cache[1]:
                return self._pulse_cache[1]

            stats_task = self._fetch_limit_stats_cached(force=force)
            lu_task = self._get("/api/a-share/special-data/limit-up-pool", {"page": 1, "size": 50})
            anom_task = self._get("/api/a-share/special-data/anomaly-analysis-list")

            stats_res, lu_d, anom_d = await asyncio.gather(
                stats_task, lu_task, anom_task, return_exceptions=True
            )
            if isinstance(stats_res, Exception):
                stat_d, ld_d = None, None
            else:
                stat_d, ld_d = stats_res

            if (
                stat_d is None
                and ld_d is None
                and isinstance(lu_d, Exception)
                and isinstance(anom_d, Exception)
            ):
                raise lu_d

        stats: Dict[str, Any] = {
            "trade_date": "",
            "limit_up": 0,
            "limit_down": 0,
            "broken_limit": 0,
            "touched_limit_up": 0,
            "seal_rate_pct": 0.0,
            "max_board": 0,
            "page_boards": [],
        }
        if not isinstance(stat_d, Exception) and isinstance(stat_d, dict):
            exact = stat_d.get("exact_boards") or []
            max_b = max((_safe_int(x.get("board_num")) for x in exact), default=0)
            stats.update(
                {
                    "trade_date": str(stat_d.get("trade_date") or ""),
                    "limit_up": _safe_int(stat_d.get("limit_up_stock_count")),
                    "broken_limit": _safe_int(stat_d.get("open_stock_count")),
                    "touched_limit_up": _safe_int(stat_d.get("touched_limit_up_stock_count")),
                    "seal_rate_pct": round(_safe_float(stat_d.get("seal_rate")) * 100.0, 1),
                    "max_board": max_b,
                    "page_boards": stat_d.get("page_boards") or [],
                }
            )
        if not isinstance(ld_d, Exception) and isinstance(ld_d, dict):
            stats["limit_down"] = _safe_int((ld_d.get("pagination") or {}).get("total"))

        ladder_items: List[Dict[str, Any]] = []
        if not isinstance(lu_d, Exception) and isinstance(lu_d, dict):
            raw_lu = lu_d.get("item") or []
            high = [r for r in raw_lu if _safe_int(r.get("continue_day_cnt"), 1) >= 2]
            first = [r for r in raw_lu if _safe_int(r.get("continue_day_cnt"), 1) < 2]
            high.sort(key=lambda r: (_safe_int(r.get("continue_day_cnt"), 1), _safe_float(r.get("seal_money"))), reverse=True)
            first.sort(key=lambda r: _safe_float(r.get("seal_money")), reverse=True)
            for r in high + first[:8]:
                cnt = _safe_int(r.get("continue_day_cnt"), 1)
                if stats["max_board"] < cnt:
                    stats["max_board"] = cnt
                ladder_items.append(
                    {
                        "code": str(r.get("ticker") or ""),
                        "thscode": str(r.get("thscode") or ""),
                        "name": str(r.get("name") or ""),
                        "continue_day_cnt": cnt,
                        "continue_day_text": str(r.get("continue_day_text") or ("首板" if cnt == 1 else f"{cnt}连板")),
                        "price": round(_safe_float(r.get("last_price")), 2),
                        "pct": round(_safe_float(r.get("price_change_ratio_pct")), 2),
                        "limit_up_time": str(r.get("limit_up_time") or ""),
                        "seal_money": round(_safe_float(r.get("seal_money")), 2),
                        "open_times": _safe_int(r.get("open_times")),
                        "reason": str(r.get("limit_up_reason") or ""),
                    }
                )

        anomalies: List[Dict[str, Any]] = []
        if not isinstance(anom_d, Exception) and isinstance(anom_d, dict):
            for r in (anom_d.get("item") or [])[:15]:
                ths = str(r.get("thscode") or "")
                code = ths.split(".")[0] if "." in ths else ths
                content = str(r.get("analysis_content") or "").strip()
                first_line = content.splitlines()[0] if content else ""
                anomalies.append(
                    {
                        "code": code,
                        "thscode": ths,
                        "name": str(r.get("stock_name") or ""),
                        "summary": first_line[:95] + ("..." if len(first_line) > 95 else ""),
                        "content": content,
                    }
                )

        result = {
            "source": "fuyao",
            "stats": stats,
            "ladder": ladder_items,
            "anomalies": anomalies,
        }
        self._pulse_cache = (time.monotonic() + self.pulse_ttl, result)
        self._pulse_cached_at = time.monotonic()
        return result

    def get_cached_pulse(self) -> tuple[Dict[str, Any], int | None]:
        """返回缓存的涨停梯队数据及其已缓存秒数；无缓存时返回 ({}, None)"""
        data = self._pulse_cache[1]
        if not data:
            return {}, None
        if self._pulse_cached_at <= 0.0:
            return data, None
        return data, max(0, int(time.monotonic() - self._pulse_cached_at))

    async def fetch_flash_news(self, limit: int = 20, important_only: bool = False) -> List[Dict[str, Any]]:
        now = time.monotonic()
        if now < self._news_cache[0] and self._news_cache[1]:
            items = self._news_cache[1]
        else:
            async with self._news_lock:
                now = time.monotonic()
                if now < self._news_cache[0] and self._news_cache[1]:
                    items = self._news_cache[1]
                else:
                    r_a, r_anom = await asyncio.gather(
                        self._get("/api/news/flash/list", {"tag_id": 21103, "seq": "0"}),
                        self._get("/api/news/flash/list", {"tag_id": 21111, "seq": "0"}),
                        return_exceptions=True,
                    )
                    merged: Dict[str, Dict[str, Any]] = {}
                    for res in (r_a, r_anom):
                        if isinstance(res, Exception) or not isinstance(res, dict):
                            continue
                        for row in res.get("items") or []:
                            nid = str(row.get("id") or "")
                            if nid and nid not in merged:
                                merged[nid] = row

                    if not merged:
                        raise RuntimeError("Fuyao flash news returned empty list")

                    parsed: List[Dict[str, Any]] = []
                    for row in sorted(merged.values(), key=lambda x: _safe_int(x.get("create_time_ms")), reverse=True):
                        title = str(row.get("title") or "").strip()
                        summary = str(row.get("summary") or "").strip()
                        raw_text = f"【{title}】{summary}" if title else summary
                        tags = [str(t.get("name", "")) for t in (row.get("tags") or []) if t.get("name")]
                        analysis = rule_analyze_news_item(raw_text, tags)
                        if any(t in ("异动", "A股") for t in tags):
                            analysis["important"] = analysis["important"] or ("异动" in tags)
                        ts_ms = _safe_int(row.get("create_time_ms"))
                        if ts_ms > 0:
                            dt_obj = dt.datetime.fromtimestamp(ts_ms / 1000.0)
                            t_str = dt_obj.strftime("%H:%M:%S")
                            full_t = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
                        else:
                            t_str = ""
                            full_t = ""
                        parsed.append(
                            {
                                "id": str(row.get("id") or ""),
                                "time": t_str,
                                "full_time": full_t,
                                "title": title or (summary[:36] + ("..." if len(summary) > 36 else "")),
                                "content": summary or title,
                                "raw_text": raw_text,
                                "tags": tags[:3],
                                "ai": analysis,
                            }
                        )
                    self._news_cache = (time.monotonic() + self.news_ttl, parsed)
                    items = parsed

        if important_only:
            return [x for x in items if x["ai"]["important"]][:limit]
        return items[:limit]

    async def fetch_intraday_trend(self, index_code: str = "000001") -> Dict[str, Any]:
        raise NotImplementedError("Fuyao does not provide minute intraday trend; route to tencent")

    async def fetch_stock_ticks(self, stock_code: str) -> Dict[str, Any]:
        raise NotImplementedError("Fuyao does not provide 3s ticks; route to tencent")

    async def fetch_market_flow(self) -> Dict[str, Any]:
        raise NotImplementedError("Fuyao capital-flow is in-app only; use ETF net subscription summary")

    async def fetch_sector_flows(self, kind: str = "industry", limit: int = 12) -> Dict[str, Any]:
        raise NotImplementedError("Fuyao sector flow is not exposed via REST")

    async def fetch_watchlist(self, codes: List[str]) -> List[Dict[str, Any]]:
        raise NotImplementedError("Use Fuyao fetch_watchlist_quotes fused with tencent")

    async def fetch_top_etfs(self, limit: int = 5) -> List[Dict[str, Any]]:
        raise NotImplementedError("Fuyao ETF net-inflow is in-app only; route to tencent")

    async def health_check(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if not self.enabled:
            return {"ok": False, "latency_ms": 0.0, "error": "未配置 fuyao_api_key"}
        try:
            await self._get("/api/a-share-index/prices/snapshot", {"thscodes": "000001.SH"}, retries=1)
            return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": None}
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "error": _format_fuyao_exc(exc, self.timeout),
            }
