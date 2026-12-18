from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Coroutine, Dict, List, Literal, Tuple

from .backup import TencentSinaBackupProvider
from .base import BaseMarketProvider
from .fuyao import FuyaoProvider


RouteMode = Literal["auto", "primary", "backup"]


def _format_error(exc: Exception) -> str:
    msg = str(exc).strip()
    err_type = type(exc).__name__
    if not msg:
        return err_type
    if isinstance(exc, RuntimeError) or err_type in msg:
        return msg
    return f"{err_type}: {msg}"


@dataclass
class ChannelMetrics:
    name: str
    label: str
    role: str
    ok: bool = True
    latency_ms: float = 0.0
    success_count: int = 0
    error_count: int = 0
    consecutive_failures: int = 0
    last_error: str | None = None
    last_checked_at: str | None = None
    cooldown_until: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        now = time.monotonic()
        return {
            "name": self.name,
            "label": self.label,
            "role": self.role,
            "ok": self.ok,
            "latency_ms": self.latency_ms,
            "success_count": self.success_count,
            "error_count": self.error_count,
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error,
            "last_checked_at": self.last_checked_at,
            "in_cooldown": now < self.cooldown_until,
            "cooldown_remaining_s": max(0, int(self.cooldown_until - now)),
        }


class DualChannelManager:
    """Manages primary + backup market data channels with automatic failover & manual override."""

    def __init__(self, cooldown_seconds: int = 180, fail_threshold: int = 2) -> None:
        self.primary: FuyaoProvider = FuyaoProvider()
        self.backup: TencentSinaBackupProvider = TencentSinaBackupProvider()
        self.mode: RouteMode = "auto"
        self.cooldown_seconds = cooldown_seconds
        self.fail_threshold = fail_threshold
        self.active_channel: str = self.primary.name if self.primary.enabled else self.backup.name
        self.failover_events: List[Dict[str, str]] = []
        self._cache: Dict[str, Tuple[float, Any, str]] = {}
        self._inflight_locks: Dict[str, asyncio.Lock] = {}
        self._max_cache_entries = 200
        self.metrics: Dict[str, ChannelMetrics] = {
            self.primary.name: ChannelMetrics(
                name=self.primary.name, label=self.primary.label, role="primary"
            ),
            self.backup.name: ChannelMetrics(
                name=self.backup.name, label=self.backup.label, role="backup"
            ),
        }

    def set_mode(self, mode: RouteMode) -> Dict[str, Any]:
        if mode not in ("auto", "primary", "backup"):
            raise ValueError(f"Unsupported channel mode: {mode}")
        self.mode = mode
        if mode == "primary":
            self.metrics[self.primary.name].cooldown_until = 0.0
            self.active_channel = self.primary.name
        elif mode == "backup":
            self.active_channel = self.backup.name
        elif mode == "auto":
            self.metrics[self.primary.name].cooldown_until = 0.0
        self._record_event(f"手动切换模式 -> {mode}")
        return self.get_status()

    def _record_event(self, message: str) -> None:
        self.failover_events.insert(
            0,
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "message": message,
            },
        )
        del self.failover_events[15:]

    def is_primary_available(self) -> bool:
        if self.mode == "backup" or not self.primary.enabled:
            return False
        if self.mode == "primary":
            return True
        return time.monotonic() >= self.metrics[self.primary.name].cooldown_until

    def record_primary_failure(self, exc: Exception, action_name: str = "") -> None:
        metric = self.metrics[self.primary.name]
        metric.ok = False
        metric.error_count += 1
        metric.consecutive_failures += 1
        metric.last_error = _format_error(exc)[:180]
        metric.last_checked_at = datetime.now().strftime("%H:%M:%S")
        now = time.monotonic()
        if (
            self.mode == "auto"
            and metric.consecutive_failures >= self.fail_threshold
            and now >= metric.cooldown_until
        ):
            metric.cooldown_until = now + self.cooldown_seconds
            prefix = f"[{action_name}] " if action_name else ""
            self._record_event(
                f"{prefix}主通道连续异常({metric.consecutive_failures}次)，自动降级至备选通道({self.cooldown_seconds}s冷却)"
            )

    def _get_order(self, prefer: Literal["backup", "primary"] = "backup") -> List[BaseMarketProvider]:
        if self.mode == "primary":
            return [self.primary]
        if self.mode == "backup":
            return [self.backup]
        # Auto mode (智能混动):
        # - prefer='primary': 优先同花顺 Fuyao 官方通道，不可用或冷却时降级腾讯+新浪
        # - prefer='backup': 直接走已防封加固的腾讯+新浪（Fuyao不提供的分时/逐笔/板块资金）
        now = time.monotonic()
        p_metric = self.metrics[self.primary.name]
        in_cooldown = now < p_metric.cooldown_until
        if prefer == "primary":
            if not self.primary.enabled or in_cooldown:
                return [self.backup]
            return [self.primary, self.backup]
        return [self.backup]

    async def execute(
        self,
        action_name: str,
        fn: Callable[[BaseMarketProvider], Coroutine[Any, Any, Any]],
        cache_key: str | None = None,
        ttl: float = 0.0,
        prefer: Literal["backup", "primary"] = "backup",
        allow_fallback: bool = True,
        force: bool = False,
    ) -> Tuple[Any, str]:
        full_key = f"{self.mode}:{prefer}:{cache_key}" if cache_key else None
        if full_key and ttl > 0 and not force:
            cached = self._cache.get(full_key)
            if cached and time.monotonic() < cached[0]:
                return cached[1], cached[2]

        async def _fetch_and_cache() -> Tuple[Any, str]:
            providers = self._get_order(prefer=prefer)
            if not allow_fallback:
                target_name = self.primary.name if prefer == "primary" else self.backup.name
                providers = [p for p in providers if p.name == target_name]
                if not providers:
                    raise RuntimeError(f"指定通道不可用 ({action_name})")
            last_exc: Exception | None = None

            for idx, provider in enumerate(providers):
                metric = self.metrics[provider.name]
                t0 = time.perf_counter()
                try:
                    result = await fn(provider)
                    metric.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                    metric.ok = True
                    metric.success_count += 1
                    metric.consecutive_failures = 0
                    metric.last_error = None
                    metric.last_checked_at = datetime.now().strftime("%H:%M:%S")

                    if prefer == "primary" and self.active_channel != provider.name:
                        self._record_event(f"[{action_name}] 切换至 {provider.label}")
                    if prefer == "primary":
                        self.active_channel = provider.name
                    if full_key and ttl > 0:
                        if len(self._cache) >= self._max_cache_entries:
                            now_mono = time.monotonic()
                            self._cache = {k: v for k, v in self._cache.items() if v[0] > now_mono}
                            if len(self._cache) >= self._max_cache_entries:
                                self._cache.clear()
                        self._cache[full_key] = (time.monotonic() + ttl, result, provider.name)
                    elif full_key and force:
                        self._cache.pop(full_key, None)
                    return result, provider.name
                except Exception as exc:
                    last_exc = exc
                    metric.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                    metric.ok = False
                    metric.error_count += 1
                    metric.consecutive_failures += 1
                    metric.last_error = _format_error(exc)[:180]
                    metric.last_checked_at = datetime.now().strftime("%H:%M:%S")
                    if (
                        provider.name == self.primary.name
                        and metric.consecutive_failures >= self.fail_threshold
                        and self.mode == "auto"
                    ):
                        metric.cooldown_until = time.monotonic() + self.cooldown_seconds
                        self._record_event(
                            f"主通道连续异常({metric.consecutive_failures}次)，自动降级至备选通道({self.cooldown_seconds}s冷却)"
                        )
                    elif idx == 0 and len(providers) > 1:
                        self._record_event(f"[{action_name}] {provider.label}失败，尝试备选通道")

            raise RuntimeError(f"主备双通道均不可用 ({action_name}): {last_exc}")

        if not full_key:
            return await _fetch_and_cache()

        if len(self._inflight_locks) > self._max_cache_entries * 2:
            self._inflight_locks = {
                k: v for k, v in self._inflight_locks.items() if v.locked()
            }
        lock = self._inflight_locks.setdefault(full_key, asyncio.Lock())
        async with lock:
            if ttl > 0 and not force:
                cached = self._cache.get(full_key)
                if cached and time.monotonic() < cached[0]:
                    return cached[1], cached[2]
            return await _fetch_and_cache()

    async def probe_all(self) -> Dict[str, Any]:
        p_res, b_res = await asyncio.gather(
            self.primary.health_check(), self.backup.health_check()
        )
        now_str = datetime.now().strftime("%H:%M:%S")
        for prov, res in ((self.primary, p_res), (self.backup, b_res)):
            m = self.metrics[prov.name]
            m.ok = bool(res["ok"])
            m.latency_ms = float(res["latency_ms"])
            m.last_error = res["error"]
            m.last_checked_at = now_str
            if m.ok:
                m.consecutive_failures = 0
                m.cooldown_until = 0.0
        self._record_event("完成主备双通道连通性探测")
        return self.get_status()

    async def close(self) -> None:
        for prov in (self.primary, self.backup):
            close_fn = getattr(prov, "close", None)
            if callable(close_fn):
                await close_fn()

    def get_status(self) -> Dict[str, Any]:
        active_meta = self.metrics.get(self.active_channel, self.metrics[self.primary.name])
        return {
            "mode": self.mode,
            "active_channel": self.active_channel,
            "active_label": active_meta.label,
            "active_role": active_meta.role,
            "channels": [
                self.metrics[self.primary.name].to_dict(),
                self.metrics[self.backup.name].to_dict(),
            ],
            "events": self.failover_events[:8],
        }
