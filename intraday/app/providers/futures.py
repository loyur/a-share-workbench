from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, List, Tuple

import httpx

from .base import INDEX_MAP, normalize_stock_code


QQ_KLINE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://gu.qq.com/",
}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class FuturesAndKLineProvider:
    """Provides A-share core index & stock/ETF 5-minute OHLCV K-lines via Tencent mkline."""

    def __init__(self, timeout: float = 4.5) -> None:
        self.timeout = timeout
        self._client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=10),
        )
        self._cache: Dict[str, Tuple[float, Any]] = {}
        self._stale_cache: Dict[str, Any] = {}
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
        self._stale_cache[key] = val
        if len(self._stale_cache) > 120:
            oldest = next(iter(self._stale_cache))
            self._stale_cache.pop(oldest, None)

    async def _get_with_retry(
        self,
        url: str,
        params: Dict[str, Any] | None = None,
        retries: int = 2,
    ) -> httpx.Response:
        max_attempts = max(1, int(retries))
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = await self._client.get(
                    url, params=params, headers=QQ_KLINE_HEADERS, timeout=self.timeout
                )
                resp.raise_for_status()
                return resp
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    await asyncio.sleep(0.15)
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Tencent kline request failed: {url}")

    async def _fetch_mkline_5m(
        self,
        sym: str,
        fallback_name: str,
        cache_key: str,
        limit: int = 60,
        force: bool = False,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if not force:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return cached[0], cached[1][-limit:]

        try:
            async with self._kline_sem:
                await asyncio.sleep(random.uniform(0.06, 0.12))
                resp = await self._get_with_retry(
                    "https://ifzq.gtimg.cn/appstock/app/kline/mkline",
                    params={"param": f"{sym},m5,,{max(limit, 60)}"},
                )
            node = resp.json().get("data", {}).get(sym, {})
            qt = node.get("qt", {}).get(sym, [])
            name = str(qt[1]) if len(qt) > 1 and qt[1] else fallback_name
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
            if bars:
                self._set_cached(cache_key, (name, bars), ttl=25.0)
                return name, bars[-limit:]
            stale = self._stale_cache.get(cache_key)
            if stale is not None:
                return stale[0], stale[1][-limit:]
            return name, []
        except Exception:
            stale = self._stale_cache.get(cache_key)
            if stale is not None:
                return stale[0], stale[1][-limit:]
            raise

    async def fetch_index_5m_klines(
        self, index_code: str = "000852", limit: int = 60, force: bool = False
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Fetch core index recent 5-minute OHLCV bars via Tencent mkline."""
        meta = INDEX_MAP.get(index_code) or INDEX_MAP["000852"]
        sym = f"{meta['market']}{meta['code']}"
        cache_key = f"i5m:{sym}"
        return await self._fetch_mkline_5m(sym, meta["name"], cache_key, limit=limit, force=force)

    async def fetch_im_5m_klines(self, limit: int = 80, force: bool = False) -> List[Dict[str, Any]]:
        """Compatibility proxy returning CSI 1000 (000852) 5-minute OHLCV bars."""
        _, bars = await self.fetch_index_5m_klines("000852", limit=limit, force=force)
        return bars

    async def fetch_stock_5m_klines(
        self, code: str, limit: int = 60, force: bool = False
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Fetch A-share / ETF recent 5-minute OHLCV bars via Tencent mkline."""
        norm = normalize_stock_code(code)
        if not norm:
            return code, []
        sym = norm["symbol"]
        cache_key = f"s5m:{sym}"
        return await self._fetch_mkline_5m(sym, norm["code"], cache_key, limit=limit, force=force)


# Alias for clearer naming in new callers
KLineProvider = FuturesAndKLineProvider
