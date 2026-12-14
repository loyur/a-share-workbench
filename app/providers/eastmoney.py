from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List

import httpx

from .base import BaseMarketProvider, CORE_ETFS, CORE_ETF_GROUPS, CORE_INDICES, INDEX_MAP, normalize_stock_code


EM_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://quote.eastmoney.com/",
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


class EastmoneyProvider(BaseMarketProvider):
    """Primary Channel: Eastmoney real-time quotes, market breadth & capital flow."""

    name = "eastmoney"
    label = "东方财富（主通道）"
    role = "primary"

    def __init__(self, timeout: float = 2.8) -> None:
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            headers={**EM_HEADERS, "Connection": "close"},
            timeout=timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=0),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def _get_json(self, url: str, params: Dict[str, Any], timeout: float | None = None) -> Dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = await self._client.get(url, params=params, timeout=timeout or self.timeout)
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict) or data.get("data") is None:
                    raise RuntimeError(f"Eastmoney empty payload for {url}")
                return data["data"]
            except httpx.RemoteProtocolError as exc:
                last_exc = exc
                if attempt == 0:
                    await asyncio.sleep(0.08)
                    continue
                raise
        raise RuntimeError(f"Eastmoney request failed: {last_exc}")

    async def fetch_indices_and_breadth(self) -> Dict[str, Any]:
        secids = ",".join(item["secid"] for item in CORE_INDICES)
        idx_task = self._get_json(
            "https://push2.eastmoney.com/api/qt/ulist.np/get",
            {
                "fltt": 2,
                "invt": 2,
                "fields": "f2,f3,f4,f5,f6,f12,f14,f18,f104,f105,f106",
                "secids": secids,
            },
        )
        up_task = self._get_json(
            "https://push2.eastmoney.com/api/qt/clist/get",
            {
                "pn": 1,
                "pz": 80,
                "po": 1,
                "np": 1,
                "fltt": 2,
                "invt": 2,
                "fid": "f3",
                "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
                "fields": "f3,f12,f14",
            },
            timeout=2.0,
        )
        down_task = self._get_json(
            "https://push2.eastmoney.com/api/qt/clist/get",
            {
                "pn": 1,
                "pz": 80,
                "po": 0,
                "np": 1,
                "fltt": 2,
                "invt": 2,
                "fid": "f3",
                "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
                "fields": "f3,f12,f14",
            },
            timeout=2.0,
        )
        idx_data, up_data, down_data = await asyncio.gather(
            idx_task, up_task, down_task, return_exceptions=True
        )

        if isinstance(idx_data, Exception):
            raise idx_data

        diff_map = {str(row.get("f12")): row for row in idx_data.get("diff", [])}
        indices: List[Dict[str, Any]] = []
        up_count = 0
        down_count = 0
        flat_count = 0
        total_turnover = 0.0

        for meta in CORE_INDICES:
            row = diff_map.get(meta["code"], {})
            price = _safe_float(row.get("f2"))
            pct = _safe_float(row.get("f3"))
            chg = _safe_float(row.get("f4"))
            vol = _safe_float(row.get("f5"))
            amount = _safe_float(row.get("f6"))
            pre_close = _safe_float(row.get("f18"))

            if meta["code"] in ("000001", "399001"):
                up_count += _safe_int(row.get("f104"))
                down_count += _safe_int(row.get("f105"))
                flat_count += _safe_int(row.get("f106"))
                total_turnover += amount

            indices.append(
                {
                    "code": meta["code"],
                    "name": row.get("f14") or meta["name"],
                    "style": meta["style"],
                    "price": round(price, 2),
                    "change": round(chg, 2),
                    "pct": round(pct, 2),
                    "pre_close": round(pre_close, 2),
                    "volume": vol,
                    "amount": amount,
                }
            )

        limit_up = 0
        strong_up = 0
        if not isinstance(up_data, Exception):
            for r in up_data.get("diff", []):
                p = _safe_float(r.get("f3"))
                name = str(r.get("f14", ""))
                code = str(r.get("f12", ""))
                threshold = 19.8 if code.startswith(("30", "68")) else (4.8 if "ST" in name.upper() else 9.8)
                if p >= threshold:
                    limit_up += 1
                if p >= 5.0:
                    strong_up += 1

        limit_down = 0
        strong_down = 0
        if not isinstance(down_data, Exception):
            for r in down_data.get("diff", []):
                p = _safe_float(r.get("f3"))
                name = str(r.get("f14", ""))
                code = str(r.get("f12", ""))
                threshold = -19.8 if code.startswith(("30", "68")) else (-4.8 if "ST" in name.upper() else -9.8)
                if p <= threshold:
                    limit_down += 1
                if p <= -5.0:
                    strong_down += 1

        total_stocks = up_count + down_count + flat_count
        return {
            "indices": indices,
            "breadth": {
                "up": up_count,
                "down": down_count,
                "flat": flat_count,
                "total": total_stocks,
                "up_ratio": round((up_count / total_stocks * 100), 1) if total_stocks else 50.0,
                "limit_up": limit_up,
                "limit_down": limit_down,
                "strong_up": strong_up,
                "strong_down": strong_down,
                "total_turnover": total_turnover,
                "estimated": False,
            },
        }

    async def fetch_intraday_trend(self, index_code: str = "000001") -> Dict[str, Any]:
        if index_code in INDEX_MAP:
            meta = INDEX_MAP[index_code]
            secid = meta["secid"]
            code = meta["code"]
            fallback_name = meta["name"]
            is_stock = False
        else:
            norm = normalize_stock_code(index_code)
            if not norm:
                meta = CORE_INDICES[0]
                secid, code, fallback_name, is_stock = meta["secid"], meta["code"], meta["name"], False
            else:
                secid, code, fallback_name, is_stock = norm["secid"], norm["code"], norm["code"], True

        data = await self._get_json(
            "https://push2.eastmoney.com/api/qt/stock/trends2/get",
            {
                "fields1": "f1,f2,f3,f4,f5,f6,f7,f8",
                "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                "secid": secid,
            },
        )
        pre_close = _safe_float(data.get("preClose"))
        points: List[Dict[str, Any]] = []
        for raw in data.get("trends", []):
            parts = str(raw).split(",")
            if len(parts) < 8:
                continue
            dt_str = parts[0]
            hhmm = dt_str.split(" ")[-1] if " " in dt_str else dt_str
            if hhmm < "09:30":
                continue
            price = _safe_float(parts[2])
            avg_price = _safe_float(parts[7], price)
            pct = ((price - pre_close) / pre_close * 100) if pre_close else 0.0
            points.append(
                {
                    "time": hhmm,
                    "price": round(price, 2),
                    "avg": round(avg_price, 2),
                    "pct": round(pct, 2),
                    "volume": round(_safe_float(parts[5]), 2),
                    "amount": round(_safe_float(parts[6]), 2),
                }
            )
        return {
            "code": code,
            "name": data.get("name") or fallback_name,
            "is_stock": is_stock,
            "pre_close": round(pre_close, 2),
            "points": points,
        }

    async def fetch_stock_flow(self, stock_code: str) -> Dict[str, Any]:
        norm = normalize_stock_code(stock_code)
        if not norm:
            return {"summary": {"main": 0.0, "super": 0.0, "has_intraday_series": False}, "series": []}
        data = await self._get_json(
            "https://push2.eastmoney.com/api/qt/stock/fflow/kline/get",
            {
                "lmt": 0,
                "klt": 1,
                "secid": norm["secid"],
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56",
            },
        )
        series = []
        for row in data.get("klines", []):
            parts = str(row).split(",")
            if len(parts) < 6:
                continue
            hhmm = parts[0].split(" ")[-1]
            series.append(
                {
                    "time": hhmm,
                    "main": round(_safe_float(parts[1]), 2),
                    "small": round(_safe_float(parts[2]), 2),
                    "medium": round(_safe_float(parts[3]), 2),
                    "large": round(_safe_float(parts[4]), 2),
                    "super": round(_safe_float(parts[5]), 2),
                }
            )
        latest = series[-1] if series else {"main": 0.0, "super": 0.0}
        return {
            "summary": {
                "main": latest["main"],
                "super": latest["super"],
                "has_intraday_series": len(series) > 0,
            },
            "series": series,
        }

    async def fetch_market_flow(self) -> Dict[str, Any]:
        sh_task = self._get_json(
            "https://push2.eastmoney.com/api/qt/stock/fflow/kline/get",
            {
                "lmt": 0,
                "klt": 1,
                "secid": "1.000001",
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56",
            },
        )
        sz_task = self._get_json(
            "https://push2.eastmoney.com/api/qt/stock/fflow/kline/get",
            {
                "lmt": 0,
                "klt": 1,
                "secid": "0.399001",
                "fields1": "f1,f2,f3,f7",
                "fields2": "f51,f52,f53,f54,f55,f56",
            },
        )
        sh_data, sz_data = await asyncio.gather(sh_task, sz_task)

        merged: Dict[str, Dict[str, float]] = {}
        for payload in (sh_data, sz_data):
            for row in payload.get("klines", []):
                parts = str(row).split(",")
                if len(parts) < 6:
                    continue
                hhmm = parts[0].split(" ")[-1]
                if hhmm not in merged:
                    merged[hhmm] = {"main": 0.0, "small": 0.0, "medium": 0.0, "large": 0.0, "super": 0.0}
                merged[hhmm]["main"] += _safe_float(parts[1])
                merged[hhmm]["small"] += _safe_float(parts[2])
                merged[hhmm]["medium"] += _safe_float(parts[3])
                merged[hhmm]["large"] += _safe_float(parts[4])
                merged[hhmm]["super"] += _safe_float(parts[5])

        times = sorted(merged.keys())
        series = [
            {
                "time": t,
                "main": round(merged[t]["main"], 2),
                "super": round(merged[t]["super"], 2),
                "large": round(merged[t]["large"], 2),
                "medium": round(merged[t]["medium"], 2),
                "small": round(merged[t]["small"], 2),
            }
            for t in times
        ]

        latest = series[-1] if series else {"main": 0.0, "super": 0.0, "large": 0.0, "medium": 0.0, "small": 0.0}
        recent_delta = 0.0
        if len(series) >= 16:
            recent_delta = round(series[-1]["main"] - series[-16]["main"], 2)
        elif len(series) >= 2:
            recent_delta = round(series[-1]["main"] - series[0]["main"], 2)

        return {
            "summary": {
                "main": latest["main"],
                "super": latest["super"],
                "large": latest["large"],
                "medium": latest["medium"],
                "small": latest["small"],
                "recent_15m_delta": recent_delta,
                "has_intraday_series": len(series) > 0,
            },
            "series": series,
        }

    async def fetch_sector_flows(self, kind: str = "industry", limit: int = 12) -> Dict[str, Any]:
        fs = "m:90+t:2+f:!50" if kind == "industry" else "m:90+t:3+f:!50"
        base_params = {
            "pn": 1,
            "pz": limit,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f62",
            "fs": fs,
            "fields": "f2,f3,f12,f14,f62,f184,f128,f136",
        }
        in_task = self._get_json("https://push2.eastmoney.com/api/qt/clist/get", {**base_params, "po": 1})
        out_task = self._get_json("https://push2.eastmoney.com/api/qt/clist/get", {**base_params, "po": 0})
        in_data, out_data = await asyncio.gather(in_task, out_task)

        def parse_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            return [
                {
                    "code": str(r.get("f12", "")),
                    "name": str(r.get("f14", "")),
                    "pct": round(_safe_float(r.get("f3")), 2),
                    "main_net": round(_safe_float(r.get("f62")), 2),
                    "main_ratio": round(_safe_float(r.get("f184")), 2),
                    "leader": str(r.get("f128", "") or "-"),
                    "leader_pct": round(_safe_float(r.get("f136")), 2),
                }
                for r in rows
            ]

        return {
            "kind": kind,
            "inflow": parse_rows(in_data.get("diff", [])),
            "outflow": parse_rows(out_data.get("diff", [])),
        }

    async def fetch_watchlist(self, codes: List[str]) -> List[Dict[str, Any]]:
        normalized = [n for c in codes if (n := normalize_stock_code(c)) is not None]
        if not normalized:
            return []
        secids = ",".join(item["secid"] for item in normalized)
        data = await self._get_json(
            "https://push2.eastmoney.com/api/qt/ulist.np/get",
            {
                "fltt": 2,
                "invt": 2,
                "fields": "f2,f3,f4,f6,f8,f12,f14,f62,f184",
                "secids": secids,
            },
        )
        rows_map = {str(r.get("f12")): r for r in data.get("diff", [])}
        results = []
        for item in normalized:
            r = rows_map.get(item["code"])
            if not r:
                continue
            results.append(
                {
                    "code": item["code"],
                    "symbol": item["symbol"],
                    "name": str(r.get("f14", item["code"])),
                    "price": round(_safe_float(r.get("f2")), 2),
                    "change": round(_safe_float(r.get("f4")), 2),
                    "pct": round(_safe_float(r.get("f3")), 2),
                    "turnover_rate": round(_safe_float(r.get("f8")), 2),
                    "amount": round(_safe_float(r.get("f6")), 2),
                    "main_net": round(_safe_float(r.get("f62")), 2),
                    "main_ratio": round(_safe_float(r.get("f184")), 2),
                }
            )
        return results

    async def fetch_top_etfs(self, limit: int = 8) -> List[Dict[str, Any]]:
        chunk_size = 70
        secid_chunks = [
            ",".join(item["secid"] for item in CORE_ETFS[i : i + chunk_size])
            for i in range(0, len(CORE_ETFS), chunk_size)
        ]
        chunk_results = await asyncio.gather(
            *[
                self._get_json(
                    "https://push2.eastmoney.com/api/qt/ulist.np/get",
                    {
                        "fltt": 2,
                        "invt": 2,
                        "fields": "f2,f3,f5,f6,f12,f14,f62,f184",
                        "secids": secids,
                    },
                )
                for secids in secid_chunks
            ]
        )
        row_map: Dict[str, Dict[str, Any]] = {}
        for data in chunk_results:
            for r in data.get("diff", []):
                row_map[str(r.get("f12", ""))] = r

        results: List[Dict[str, Any]] = []
        for grp in CORE_ETF_GROUPS:
            candidates = []
            for meta in grp["etfs"]:
                r = row_map.get(meta["code"])
                if not r:
                    continue
                candidates.append(
                    {
                        "code": str(r.get("f12", meta["code"])),
                        "name": str(r.get("f14") or meta["name"]),
                        "price": round(_safe_float(r.get("f2")), 3),
                        "pct": round(_safe_float(r.get("f3")), 2),
                        "volume": _safe_float(r.get("f5")),
                        "amount": round(_safe_float(r.get("f6")), 2),
                        "net_subscription": round(_safe_float(r.get("f62")), 2),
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
                    "basis": "全市场同类ETF主力净流入汇总",
                }
            )
        return results[:limit]

    async def health_check(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            await self._get_json(
                "https://push2.eastmoney.com/api/qt/ulist.np/get",
                {"fltt": 2, "fields": "f2,f12", "secids": "1.000001"},
                timeout=2.5,
            )
            return {"ok": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": None}
        except Exception as exc:
            return {"ok": False, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(exc)}
