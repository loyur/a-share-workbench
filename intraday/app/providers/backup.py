from __future__ import annotations

import asyncio
import random
import re
import time
from typing import Any, Dict, List

import httpx

from .base import BaseMarketProvider, CORE_ETFS, CORE_ETF_GROUPS, CORE_INDICES, INDEX_MAP, normalize_stock_code


SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

QQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "-" or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_qq_lines(text: str) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    for line in text.strip().splitlines():
        if "=" not in line:
            continue
        left, right = line.split("=", 1)
        key = left.replace("v_", "").strip()
        val = right.strip().strip(";").strip('"')
        if val:
            result[key] = val.split("~")
    return result


def parse_qq_tick_page(text: str) -> List[Dict[str, Any]]:
    """Parse one Tencent detail page: v_detail_data_sz300840=[0,"idx/HH:MM:SS/price/chg/vol/amt/B|..."]."""
    m = re.search(r'"([^"]*)"', text or "")
    if not m or not m.group(1):
        return []
    ticks: List[Dict[str, Any]] = []
    for item in m.group(1).split("|"):
        parts = item.split("/")
        if len(parts) < 7:
            continue
        t_str = parts[1].strip()
        if t_str < "09:25:00":
            continue
        price = _safe_float(parts[2])
        vol = int(_safe_float(parts[4]))
        amt = _safe_float(parts[5])
        side_ch = parts[6].strip().upper()
        if vol <= 0 or price <= 0:
            continue
        side = 2 if side_ch == "B" else (1 if side_ch == "S" else 4)
        ticks.append(
            {
                "time": t_str,
                "hhmm": t_str[:5],
                "price": round(price, 3),
                "vol": vol,
                "trades": 0,  # Tencent 3s ticks do not expose trade count per slice
                "side": side,
                "amt": round(amt if amt > 0 else price * vol * 100.0, 2),
            }
        )
    return ticks


class TencentSinaBackupProvider(BaseMarketProvider):
    """Backup Channel: Tencent Finance (quotes/minute/ticks) + Sina Finance (sector & stock capital flow)."""

    name = "tencent_sina"
    label = "腾讯+新浪（主力高速通道）"
    role = "backup"

    def __init__(self, timeout: float = 3.5) -> None:
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=12),
        )
        self._tick_page_cache: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
        self._sina_sem = asyncio.Semaphore(2)
        self._sina_flow_cache: Dict[str, Tuple[float, Dict[str, float]]] = {}
        self._sina_cooldown_until: float = 0.0
        self.tick_max_init_pages = 35
        self.tick_concurrency = 3

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_yesterday_volume(self) -> float:
        """Return previous trading day's combined SH+SZ volume (in hands) for volume comparison."""
        urls = [
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000001,day,,,2,qfq",
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sz399001,day,,,2,qfq",
        ]
        r_sh, r_sz = await asyncio.gather(
            self._client.get(urls[0], headers=QQ_HEADERS, timeout=self.timeout),
            self._client.get(urls[1], headers=QQ_HEADERS, timeout=self.timeout),
        )
        r_sh.raise_for_status()
        r_sz.raise_for_status()
        sh_days = r_sh.json().get("data", {}).get("sh000001", {}).get("day", [])
        sz_days = r_sz.json().get("data", {}).get("sz399001", {}).get("day", [])
        # Pick the second-to-last bar (yesterday) when >= 2 bars exist
        sh_prev = _safe_float(sh_days[-2][5]) if len(sh_days) >= 2 else 0.0
        sz_prev = _safe_float(sz_days[-2][5]) if len(sz_days) >= 2 else 0.0
        return sh_prev + sz_prev

    async def search_stocks(self, query: str, limit: int = 8) -> List[Dict[str, str]]:
        """Fuzzy search A-share stocks & ETFs by Chinese name, pinyin initials, or code."""
        q = query.strip()
        if not q:
            return []
        resp = await self._client.get(
            "https://smartbox.gtimg.cn/s3/",
            params={"v": 2, "t": "gp", "c": 1, "q": q},
            headers=QQ_HEADERS,
            timeout=2.5,
        )
        resp.raise_for_status()
        raw = resp.text.strip()
        if '="' not in raw:
            return []
        body = raw.split('="', 1)[1].rstrip('";')
        if not body or body == "N":
            return []
        # Decode \uXXXX unicode escapes safely
        try:
            body = body.encode("utf-8").decode("unicode_escape")
        except Exception:
            pass
        results: List[Dict[str, str]] = []
        seen = set()
        for entry in body.split("^"):
            parts = entry.split("~")
            if len(parts) < 5:
                continue
            mkt, code, name, pinyin, kind = parts[0], parts[1], parts[2], parts[3], parts[4]
            if mkt not in ("sh", "sz", "bj") or len(code) != 6 or not code.isdigit():
                continue
            if code in seen:
                continue
            seen.add(code)
            results.append(
                {
                    "market": mkt,
                    "code": code,
                    "name": name,
                    "pinyin": pinyin,
                    "kind": "ETF" if "ETF" in kind.upper() or code.startswith(("51", "56", "58", "15")) else "A股",
                }
            )
            if len(results) >= limit:
                break
        return results

    async def _fetch_qq_quotes(self, symbols: List[str]) -> Dict[str, List[str]]:
        url = f"https://qt.gtimg.cn/q={','.join(symbols)}"
        resp = await self._client.get(url, headers=QQ_HEADERS, timeout=self.timeout)
        resp.raise_for_status()
        text = resp.content.decode("gbk", errors="ignore")
        parsed = _parse_qq_lines(text)
        if not parsed:
            raise RuntimeError("Tencent Finance returned empty quote payload")
        return parsed

    async def _fetch_sina_sectors(self, fenlei: int, asc: int, num: int = 30) -> List[Dict[str, Any]]:
        if time.monotonic() < self._sina_cooldown_until:
            raise RuntimeError("Sina Finance cooling down after rate limit")
        url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_bkzj_bk"
        params = {
            "page": 1,
            "num": num,
            "sort": "netamount",
            "asc": asc,
            "fenlei": fenlei,
        }
        async with self._sina_sem:
            await asyncio.sleep(random.uniform(0.05, 0.12))
            resp = await self._client.get(url, params=params, headers=SINA_HEADERS, timeout=self.timeout)
        if resp.status_code in (403, 429, 456):
            self._sina_cooldown_until = time.monotonic() + 120.0
            raise RuntimeError(f"Sina Finance anti-bot status {resp.status_code}")
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            raise RuntimeError("Sina Finance sector flow returned invalid payload")
        return data

    async def fetch_indices_and_breadth(self) -> Dict[str, Any]:
        symbols = [f"{item['market']}{item['code']}" for item in CORE_INDICES]
        qq_task = self._fetch_qq_quotes(symbols)
        sina_task = self._fetch_sina_sectors(fenlei=0, asc=0, num=60)
        qq_map, sina_sectors = await asyncio.gather(qq_task, sina_task, return_exceptions=True)

        if isinstance(qq_map, Exception):
            raise qq_map

        indices: List[Dict[str, Any]] = []
        total_turnover = 0.0

        for meta in CORE_INDICES:
            sym = f"{meta['market']}{meta['code']}"
            parts = qq_map.get(sym, [])
            if len(parts) < 38:
                continue
            price = _safe_float(parts[3])
            pre_close = _safe_float(parts[4])
            vol = _safe_float(parts[6])
            chg = _safe_float(parts[31])
            pct = _safe_float(parts[32])
            amount = _safe_float(parts[37]) * 10000.0
            if meta["code"] in ("000001", "399001"):
                total_turnover += amount

            indices.append(
                {
                    "code": meta["code"],
                    "name": parts[1] or meta["name"],
                    "style": meta["style"],
                    "price": round(price, 2),
                    "change": round(chg, 2),
                    "pct": round(pct, 2),
                    "pre_close": round(pre_close, 2),
                    "volume": vol,
                    "amount": amount,
                }
            )

        up_sec = down_sec = flat_sec = 0
        if not isinstance(sina_sectors, Exception):
            for s in sina_sectors:
                chg_r = _safe_float(s.get("avg_changeratio"))
                if chg_r > 0.0005:
                    up_sec += 1
                elif chg_r < -0.0005:
                    down_sec += 1
                else:
                    flat_sec += 1
        total_sec = up_sec + down_sec + flat_sec
        up_ratio = round(up_sec / total_sec * 100, 1) if total_sec else 50.0

        return {
            "indices": indices,
            "breadth": {
                "up": up_sec,
                "down": down_sec,
                "flat": flat_sec,
                "total": total_sec,
                "up_ratio": up_ratio,
                "limit_up": 0,
                "limit_down": 0,
                "strong_up": 0,
                "strong_down": 0,
                "total_turnover": total_turnover,
                "estimated": True,
                "note": "备选通道按全市场行业板块涨跌统计广度",
            },
        }

    async def fetch_intraday_trend(self, index_code: str = "000001") -> Dict[str, Any]:
        if index_code in INDEX_MAP:
            meta = INDEX_MAP[index_code]
            sym = f"{meta['market']}{meta['code']}"
            code = meta["code"]
            fallback_name = meta["name"]
            is_stock = False
        else:
            norm = normalize_stock_code(index_code)
            if not norm:
                meta = CORE_INDICES[0]
                sym, code, fallback_name, is_stock = f"{meta['market']}{meta['code']}", meta["code"], meta["name"], False
            else:
                sym, code, fallback_name, is_stock = norm["symbol"], norm["code"], norm["code"], True

        url = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={sym}"
        resp = await self._client.get(url, headers=QQ_HEADERS, timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()

        node = payload.get("data", {}).get(sym, {})
        qt_arr = node.get("qt", {}).get(sym, [])
        pre_close = _safe_float(qt_arr[4]) if len(qt_arr) > 4 else 0.0
        name = qt_arr[1] if len(qt_arr) > 1 else fallback_name
        raw_points = node.get("data", {}).get("data", [])

        points: List[Dict[str, Any]] = []
        cum_price = 0.0
        prev_cum_vol = 0.0
        prev_cum_amt = 0.0
        for idx, line in enumerate(raw_points, start=1):
            parts = str(line).split(" ")
            if len(parts) < 4:
                continue
            hhmm_raw = parts[0]
            hhmm = f"{hhmm_raw[:2]}:{hhmm_raw[2:]}" if len(hhmm_raw) == 4 else hhmm_raw
            price = _safe_float(parts[1])
            cum_vol = _safe_float(parts[2])
            cum_amt = _safe_float(parts[3])
            minute_vol = max(0.0, cum_vol - prev_cum_vol)
            minute_amt = max(0.0, cum_amt - prev_cum_amt)
            prev_cum_vol = cum_vol
            prev_cum_amt = cum_amt
            cum_price += price
            avg_price = cum_price / idx
            pct = ((price - pre_close) / pre_close * 100) if pre_close else 0.0
            points.append(
                {
                    "time": hhmm,
                    "price": round(price, 2),
                    "avg": round(avg_price, 2),
                    "pct": round(pct, 2),
                    "volume": round(minute_vol, 2),
                    "amount": round(minute_amt, 2),
                }
            )
        return {
            "code": code,
            "name": name,
            "is_stock": is_stock,
            "pre_close": round(pre_close, 2),
            "points": points,
        }

    async def fetch_stock_ticks(self, stock_code: str) -> Dict[str, Any]:
        """Fetch full-day 3s tick details from Tencent Finance with immutable page caching."""
        norm = normalize_stock_code(stock_code)
        if not norm:
            return {"code": stock_code, "pre_close": 0.0, "has_ticks": False, "source": "tencent", "ticks": []}
        sym = norm["symbol"]
        tl_url = f"https://stock.gtimg.cn/data/index.php?appn=detail&action=timeline&c={sym}"
        resp = await self._client.get(tl_url, headers=QQ_HEADERS, timeout=self.timeout)
        resp.raise_for_status()
        tl_text = resp.text
        m_date = re.search(r"\[(\d{8})\s*,", tl_text)
        m_pages = re.search(r'"([^"]*)"', tl_text)
        if not m_pages or not m_pages.group(1):
            return {"code": norm["code"], "pre_close": 0.0, "has_ticks": False, "source": "tencent", "ticks": []}

        date_str = m_date.group(1) if m_date else "today"
        page_ranges = [p for p in m_pages.group(1).split("|") if p]
        total_pages = len(page_ranges)
        if total_pages == 0:
            return {"code": norm["code"], "pre_close": 0.0, "has_ticks": False, "source": "tencent", "ticks": []}

        cache_key = f"{date_str}:{sym}"
        if cache_key not in self._tick_page_cache:
            if len(self._tick_page_cache) >= 12:
                oldest = next(iter(self._tick_page_cache))
                self._tick_page_cache.pop(oldest, None)
            self._tick_page_cache[cache_key] = {}
        page_cache = self._tick_page_cache[cache_key]

        # Historical pages [0 .. total_pages-2] are immutable; always refresh the latest page
        last_page_idx = total_pages - 1
        pages_to_fetch = [p for p in range(total_pages) if p not in page_cache or p == last_page_idx]
        # Cap initial fetch to last N pages to avoid burst pulsing on ultra-liquid caps
        if len(pages_to_fetch) > self.tick_max_init_pages:
            pages_to_fetch = pages_to_fetch[-self.tick_max_init_pages:]

        sem = asyncio.Semaphore(self.tick_concurrency)

        async def _fetch_page(p_idx: int) -> tuple[int, List[Dict[str, Any]]]:
            url = f"https://stock.gtimg.cn/data/index.php?appn=detail&action=data&c={sym}&p={p_idx}"
            async with sem:
                await asyncio.sleep(random.uniform(0.04, 0.09))
                r = await self._client.get(url, headers=QQ_HEADERS, timeout=self.timeout)
                r.raise_for_status()
                return p_idx, parse_qq_tick_page(r.text)

        fetched = await asyncio.gather(*[_fetch_page(p) for p in pages_to_fetch], return_exceptions=True)
        for item in fetched:
            if isinstance(item, Exception):
                continue
            p_idx, rows = item
            if rows or p_idx == last_page_idx:
                page_cache[p_idx] = rows

        all_ticks: List[Dict[str, Any]] = []
        for p_idx in sorted(page_cache.keys()):
            if p_idx < total_pages:
                all_ticks.extend(page_cache[p_idx])

        return {
            "code": norm["code"],
            "pre_close": 0.0,
            "has_ticks": len(all_ticks) > 0,
            "source": "tencent",
            "ticks": all_ticks,
        }

    async def fetch_market_flow(self) -> Dict[str, Any]:
        sina_sectors = await self._fetch_sina_sectors(fenlei=0, asc=0, num=80)
        total_net = sum(_safe_float(row.get("netamount")) for row in sina_sectors)

        return {
            "summary": {
                "main": round(total_net, 2),
                "super": round(total_net * 0.58, 2),
                "large": round(total_net * 0.42, 2),
                "medium": round(-total_net * 0.35, 2),
                "small": round(-total_net * 0.65, 2),
                "recent_15m_delta": 0.0,
                "has_intraday_series": False,
                "note": "备选通道汇总新浪全行业当日主力净流入（分时主力曲线仅主通道支持）",
            },
            "series": [],
        }

    async def fetch_sector_flows(self, kind: str = "industry", limit: int = 12) -> Dict[str, Any]:
        fenlei = 0 if kind == "industry" else 1
        in_task = self._fetch_sina_sectors(fenlei=fenlei, asc=0, num=limit)
        out_task = self._fetch_sina_sectors(fenlei=fenlei, asc=1, num=limit)
        in_rows, out_rows = await asyncio.gather(in_task, out_task)

        def parse_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            return [
                {
                    "code": str(r.get("category", "")),
                    "name": str(r.get("name", "")),
                    "pct": round(_safe_float(r.get("avg_changeratio")) * 100, 2),
                    "main_net": round(_safe_float(r.get("netamount")), 2),
                    "main_ratio": round(_safe_float(r.get("ratioamount")) * 100, 2),
                    "leader": str(r.get("ts_name", "") or "-"),
                    "leader_pct": round(_safe_float(r.get("ts_changeratio")) * 100, 2),
                }
                for r in rows
            ]

        return {
            "kind": kind,
            "inflow": parse_rows(in_rows),
            "outflow": parse_rows(out_rows),
        }

    async def _fetch_sina_stock_flow(self, symbol: str) -> Dict[str, float]:
        now = time.monotonic()
        cached = self._sina_flow_cache.get(symbol)
        if cached and now < cached[0]:
            return cached[1]
        if now < self._sina_cooldown_until:
            return cached[1] if cached else {"main_net": 0.0, "main_ratio": 0.0}

        url = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs"
        try:
            async with self._sina_sem:
                await asyncio.sleep(random.uniform(0.06, 0.14))
                resp = await self._client.get(
                    url,
                    params={"daima": symbol, "num": 1},
                    headers=SINA_HEADERS,
                    timeout=2.5,
                )
            if resp.status_code in (403, 429, 456):
                self._sina_cooldown_until = time.monotonic() + 120.0
                return cached[1] if cached else {"main_net": 0.0, "main_ratio": 0.0}
            resp.raise_for_status()
            rows = resp.json()
            if isinstance(rows, list) and rows:
                row = rows[0]
                res = {
                    "main_net": round(_safe_float(row.get("netamount")), 2),
                    "main_ratio": round(_safe_float(row.get("ratioamount")) * 100, 2),
                }
                if len(self._sina_flow_cache) >= 150:
                    self._sina_flow_cache = {k: v for k, v in self._sina_flow_cache.items() if v[0] > now}
                    if len(self._sina_flow_cache) >= 150:
                        self._sina_flow_cache.clear()
                self._sina_flow_cache[symbol] = (now + 45.0, res)
                return res
        except Exception:
            pass
        return cached[1] if cached else {"main_net": 0.0, "main_ratio": 0.0}

    async def fetch_watchlist(self, codes: List[str]) -> List[Dict[str, Any]]:
        normalized = [n for c in codes if (n := normalize_stock_code(c)) is not None]
        if not normalized:
            return []
        quote_syms = [item["symbol"] for item in normalized]

        qq_task = self._fetch_qq_quotes(quote_syms)
        flow_tasks = [self._fetch_sina_stock_flow(item["symbol"]) for item in normalized]
        qq_map, *flow_list = await asyncio.gather(qq_task, *flow_tasks)

        flow_map = {item["symbol"]: fl for item, fl in zip(normalized, flow_list)}
        results = []
        for item in normalized:
            parts = qq_map.get(item["symbol"], [])
            if len(parts) < 39:
                continue
            fl = flow_map.get(item["symbol"], {"main_net": 0.0, "main_ratio": 0.0})
            results.append(
                {
                    "code": item["code"],
                    "symbol": item["symbol"],
                    "name": parts[1] or item["code"],
                    "price": round(_safe_float(parts[3]), 2),
                    "change": round(_safe_float(parts[31]), 2),
                    "pct": round(_safe_float(parts[32]), 2),
                    "turnover_rate": round(_safe_float(parts[38]), 2),
                    "amount": round(_safe_float(parts[37]) * 10000.0, 2),
                    "main_net": fl["main_net"],
                    "main_ratio": fl["main_ratio"],
                }
            )
        return results

    async def fetch_top_etfs(self, limit: int = 8) -> List[Dict[str, Any]]:
        symbols = [f"{item['market']}{item['code']}" for item in CORE_ETFS]
        chunk_size = 70
        chunks = [symbols[i : i + chunk_size] for i in range(0, len(symbols), chunk_size)]
        chunk_maps = await asyncio.gather(*[self._fetch_qq_quotes(ch) for ch in chunks])
        qq_map: Dict[str, List[str]] = {}
        for m in chunk_maps:
            qq_map.update(m)

        results: List[Dict[str, Any]] = []
        for grp in CORE_ETF_GROUPS:
            candidates = []
            for meta in grp["etfs"]:
                sym = f"{meta['market']}{meta['code']}"
                parts = qq_map.get(sym, [])
                if len(parts) < 38:
                    continue
                price = _safe_float(parts[3])
                vol = _safe_float(parts[6])
                outer = _safe_float(parts[7])
                inner = _safe_float(parts[8])
                pct = _safe_float(parts[32])
                amt = _safe_float(parts[37]) * 10000.0
                net_sub = (outer - inner) * 100.0 * price
                candidates.append(
                    {
                        "code": meta["code"],
                        "name": parts[1] or meta["name"],
                        "price": round(price, 3),
                        "pct": round(pct, 2),
                        "volume": vol,
                        "amount": round(amt, 2),
                        "net_subscription": round(net_sub, 2),
                    }
                )
            if not candidates:
                continue
            candidates.sort(key=lambda x: x["amount"], reverse=True)
            leader = candidates[0]
            total_vol = sum(x["volume"] for x in candidates)
            total_amt = sum(x["amount"] for x in candidates)
            total_net = sum(x["net_subscription"] for x in candidates)
            net_ratio = round((total_net / total_amt * 100.0), 2) if total_amt > 0 else 0.0
            results.append(
                {
                    "category": grp["category"],
                    "code": leader["code"],
                    "name": f"{grp['category']} ETF",
                    "leader_name": leader["name"],
                    "etf_count": len(candidates),
                    "price": leader["price"],
                    "pct": leader["pct"],
                    "volume": round(total_vol, 2),
                    "amount": round(total_amt, 2),
                    "net_subscription": round(total_net, 2),
                    "net_ratio": net_ratio,
                    "top_constituents": [
                        {
                            "code": c["code"],
                            "name": c["name"],
                            "net_subscription": c["net_subscription"],
                            "amount": c["amount"],
                        }
                        for c in candidates[:3]
                    ],
                    "basis": "全市场同类ETF外内盘净买汇总",
                }
            )
        return results[:limit]

    async def health_check(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            await self._fetch_qq_quotes(["sh000001"])
            return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": None}
        except Exception as exc:
            return {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(exc)}
