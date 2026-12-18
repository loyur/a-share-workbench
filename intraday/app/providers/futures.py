from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Any, Dict, List, Tuple

import httpx

from .base import normalize_stock_code


SINA_FUT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

QQ_KLINE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _parse_jsonp_array(text: str) -> list:
    m = re.search(r"\((\[.*\])\)", text, flags=re.S)
    if not m:
        raise RuntimeError("Invalid JSONP array payload from Sina Futures")
    return json.loads(m.group(1))


class FuturesAndKLineProvider:
    """Provides CFFEX IM Main Contract (IM0) intraday trend & 5m K-lines, plus A-share 5m K-lines."""

    def __init__(self, timeout: float = 4.5) -> None:
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=10),
        )
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._kline_sem = asyncio.Semaphore(2)

    async def close(self) -> None:
        await self._client.aclose()

    def _get_cached(self, key: str) -> Any | None:
        hit = self._cache.get(key)
        if hit and time.monotonic() < hit[0]:
            return hit[1]
        return None

    def _set_cached(self, key: str, val: Any, ttl: float) -> None:
        if len(self._cache) > 120:
            now = time.monotonic()
            self._cache = {k: v for k, v in self._cache.items() if v[0] > now}
        self._cache[key] = (time.monotonic() + ttl, val)

    async def fetch_im_intraday_trend(self, force: bool = False) -> Dict[str, Any]:
        """Fetch IM Main Contract (IM0) 1-minute intraday trend with stale-cache fallback."""
        if not force:
            cached = self._get_cached("im_trend")
            if cached is not None:
                return cached

        try:
            resp = await self._client.get(
                "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_IM0_1=/InnerFuturesNewService.getMinLine",
                params={"symbol": "IM0"},
                headers=SINA_FUT_HEADERS,
                timeout=self.timeout,
            )
            resp.raise_for_status()
            rows = _parse_jsonp_array(resp.text)
        except Exception:
            stale = self._cache.get("im_trend")
            if stale is not None:
                return stale[1]
            return {
                "code": "IM0",
                "name": "中证1000期指主力(IM)",
                "is_futures": True,
                "is_stock": False,
                "trade_date": "",
                "pre_close": 0.0,
                "points": [],
            }

        pre_settle = _safe_float(rows[0][5]) if rows and len(rows[0]) > 5 else 0.0
        trade_date = str(rows[0][6]) if rows and len(rows[0]) > 6 else ""

        points: List[Dict[str, Any]] = []
        for row in rows:
            if len(row) < 4:
                continue
            hhmm = str(row[0])
            price = _safe_float(row[1])
            avg = _safe_float(row[2], price)
            vol = _safe_float(row[3])
            oi = _safe_float(row[4]) if len(row) > 4 else 0.0
            if pre_settle <= 0:
                pre_settle = price
            pct = ((price - pre_settle) / pre_settle * 100.0) if pre_settle else 0.0
            points.append(
                {
                    "time": hhmm,
                    "price": round(price, 2),
                    "avg": round(avg, 2),
                    "pct": round(pct, 2),
                    "volume": round(vol, 2),
                    "open_interest": round(oi, 0),
                }
            )

        result = {
            "code": "IM0",
            "name": "中证1000期指主力(IM)",
            "is_futures": True,
            "is_stock": False,
            "trade_date": trade_date,
            "pre_close": round(pre_settle, 2),
            "points": points,
        }
        self._set_cached("im_trend", result, ttl=15.0)
        return result

    async def fetch_im_5m_klines(self, limit: int = 80, force: bool = False) -> List[Dict[str, Any]]:
        """Fetch IM Main Contract (IM0) recent 5-minute OHLCV bars."""
        if not force:
            cached = self._get_cached("im_5m")
            if cached is not None:
                return cached[-limit:]

        resp = await self._client.get(
            "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_IM0_5=/InnerFuturesNewService.getFewMinLine",
            params={"symbol": "IM0", "type": 5},
            headers=SINA_FUT_HEADERS,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        rows = _parse_jsonp_array(resp.text)
        bars: List[Dict[str, Any]] = []
        for r in rows[-120:]:
            bars.append(
                {
                    "time": str(r.get("d", ""))[-8:-3] or str(r.get("d", "")),
                    "full_time": str(r.get("d", "")),
                    "open": _safe_float(r.get("o")),
                    "high": _safe_float(r.get("h")),
                    "low": _safe_float(r.get("l")),
                    "close": _safe_float(r.get("c")),
                    "volume": _safe_float(r.get("v")),
                }
            )
        self._set_cached("im_5m", bars, ttl=30.0)
        return bars[-limit:]

    async def fetch_stock_5m_klines(self, code: str, limit: int = 60, force: bool = False) -> Tuple[str, List[Dict[str, Any]]]:
        """Fetch A-share / ETF recent 5-minute OHLCV bars via Tencent mkline."""
        norm = normalize_stock_code(code)
        if not norm:
            return code, []
        sym = norm["symbol"]
        cache_key = f"s5m:{sym}"
        if not force:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached[0], cached[1][-limit:]

        async with self._kline_sem:
            await asyncio.sleep(random.uniform(0.06, 0.12))
            resp = await self._client.get(
                "https://ifzq.gtimg.cn/appstock/app/kline/mkline",
                params={"param": f"{sym},m5,,{max(limit, 60)}"},
                headers=QQ_KLINE_HEADERS,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        node = resp.json().get("data", {}).get(sym, {})
        qt = node.get("qt", {}).get(sym, [])
        name = str(qt[1]) if len(qt) > 1 and qt[1] else norm["code"]
        raw_bars = node.get("m5", [])

        bars: List[Dict[str, Any]] = []
        for row in raw_bars:
            if len(row) < 6:
                continue
            ts = str(row[0])
            hhmm = f"{ts[8:10]}:{ts[10:12]}" if len(ts) >= 12 else ts
            bars.append(
                {
                    "time": hhmm,
                    "full_time": ts,
                    "open": _safe_float(row[1]),
                    "close": _safe_float(row[2]),
                    "high": _safe_float(row[3]),
                    "low": _safe_float(row[4]),
                    "volume": _safe_float(row[5]),
                }
            )
        self._set_cached(cache_key, (name, bars), ttl=25.0)
        return name, bars[-limit:]
