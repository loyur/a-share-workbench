#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股市场每日复盘 - Tushare Pro 全量精确数据拉取、缓存与多日周期引擎
纯 Python 标准库实现，零第三方依赖。
用法：python fetch_data.py [--date YYYYMMDD] [--backfill-days N] [--force]
输出：data/YYYY-MM-DD.json
"""

from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor
import datetime
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from common import (
    BASE_DIR,
    CACHE_DIR,
    CONFIG_PATH,
    DATA_DIR,
    DC_INDEX_CACHE_DIR,
    MARKET_DAY_CACHE_DIR,
    PICKS_HISTORY_PATH,
    WATCHLIST_PATH,
    FileRunLock,
    atomic_write_json,
    parse_watchlist_entries,
)

API_URL = "https://api.tushare.pro"

CORE_INDICES = [
    ("000001.SH", "上证指数"),
    ("000300.SH", "沪深300"),
    ("399006.SZ", "创业板指"),
    ("000688.SH", "科创50"),
    ("000852.SH", "中证1000"),
    ("000985.CSI", "中证全指(全A)"),
]

MIN_CONCEPT_CONSTITUENTS = 10

NOISE_CONCEPT_KEYWORDS = (
    "昨日",
    "ST股",
    "退市",
    "标准普尔",
    "富时罗素",
    "MSCI",
    "深股通",
    "沪股通",
    "融资融券",
    "转债标的",
    "HS300_",
    "上证50_",
    "上证180_",
    "上证380",
    "深成500",
    "中证500",
    "央视50_",
    "基金重仓",
    "社保重仓",
    "QFII重仓",
    "机构重仓",
    "证金持股",
    "百元股",
    "破净股",
    "微盘股",
    "茅指数",
    "宁组合",
    "高股息",
    "内贸概念",
    "AB股",
    "AH股",
    "B股",
    "次新股",
    "基金减仓",
    "基金增仓",
    "大盘股",
    "中盘股",
    "小盘股",
    "回购计划",
    "股权激励",
    "预盈预增",
    "预亏预减",
    "高送转",
    "送转预期",
    "股权转让",
    "举牌",
    "定增破发",
)


def load_token() -> str:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"未找到配置文件: {CONFIG_PATH}")
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    token = data.get("tushare_token", "").strip()
    if not token:
        raise ValueError("config.json 中缺少 tushare_token")
    return token


_HTTP_LOCK = threading.Lock()
_HTTP_CLIENT: Any = None
_QUALITY_LOCK = threading.Lock()


class _TokenBucketRateLimiter:
    """线程安全的轻量令牌桶限流器，避免多线程并发触发 Tushare 频控。"""

    def __init__(self, rate: float = 3.0, capacity: float = 4.0) -> None:
        self.rate = max(0.2, float(rate))
        self.capacity = max(1.0, float(capacity))
        self._tokens = self.capacity
        self._last_ts = time.monotonic()
        self._cooldown_until = 0.0
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            wait_s = 0.0
            with self._lock:
                now = time.monotonic()
                if now < self._cooldown_until:
                    wait_s = self._cooldown_until - now
                else:
                    elapsed = max(0.0, now - self._last_ts)
                    self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
                    self._last_ts = now
                    if self._tokens >= 1.0:
                        self._tokens -= 1.0
                        return
                    wait_s = (1.0 - self._tokens) / self.rate
            time.sleep(max(0.01, wait_s))

    def penalize(self, cooldown_seconds: float) -> None:
        if cooldown_seconds <= 0:
            return
        with self._lock:
            now = time.monotonic()
            self._tokens = 0.0
            self._last_ts = now
            self._cooldown_until = max(self._cooldown_until, now + float(cooldown_seconds))


def _build_ts_rate_limiter() -> _TokenBucketRateLimiter:
    cfg_qps = None
    cfg_burst = None
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg_qps = cfg.get("tushare_max_qps")
            cfg_burst = cfg.get("tushare_burst")
        except Exception:
            pass
    try:
        raw_qps = os.environ.get("TUSHARE_MAX_QPS")
        qps = float(raw_qps if raw_qps is not None else (cfg_qps if cfg_qps is not None else 3.0))
    except (TypeError, ValueError):
        qps = 3.0
    try:
        raw_burst = os.environ.get("TUSHARE_BURST")
        burst = float(raw_burst if raw_burst is not None else (cfg_burst if cfg_burst is not None else 4.0))
    except (TypeError, ValueError):
        burst = 4.0
    return _TokenBucketRateLimiter(rate=qps, capacity=burst)


_TS_RATE_LIMITER = _build_ts_rate_limiter()


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        kw in msg
        for kw in (
            "code=40203",
            "每分钟最多访问",
            "每小时最多访问",
            "频率",
            "rate limit",
            "429",
            "too many",
        )
    )


def _is_non_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(kw in msg for kw in ("没有接口访问权限", "token无效", "token不对"))


def _close_http_client() -> None:
    global _HTTP_CLIENT
    with _HTTP_LOCK:
        client = _HTTP_CLIENT
        _HTTP_CLIENT = None
    if client is not None:
        try:
            client.close()
        except Exception:
            pass


atexit.register(_close_http_client)


def _get_http_client() -> Any:
    global _HTTP_CLIENT
    if httpx is None:
        return None
    if _HTTP_CLIENT is None:
        with _HTTP_LOCK:
            if _HTTP_CLIENT is None:
                _HTTP_CLIENT = httpx.Client(
                    timeout=25.0,
                    limits=httpx.Limits(max_connections=12, max_keepalive_connections=8),
                )
    return _HTTP_CLIENT


def ts_call(token: str, api_name: str, params: dict | None = None, fields: str = "", retries: int = 4) -> list[dict[str, Any]]:
    body_obj = {
        "api_name": api_name,
        "token": token,
        "params": params or {},
        "fields": fields,
    }
    client = _get_http_client()
    payload = None if client is not None else json.dumps(body_obj).encode("utf-8")

    last_err = None
    for attempt in range(retries):
        _TS_RATE_LIMITER.acquire()
        try:
            if client is not None:
                resp = client.post(API_URL, json=body_obj)
                resp.raise_for_status()
                res = resp.json()
            else:
                req = urllib.request.Request(
                    API_URL,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
            if res.get("code") != 0:
                raise RuntimeError(f"Tushare API {api_name} 返回错误: code={res.get('code')}, msg={res.get('msg')}")
            data = res.get("data") or {}
            cols = data.get("fields") or []
            items = data.get("items") or []
            return [dict(zip(cols, row)) for row in items]
        except Exception as e:
            last_err = e
            if _is_non_retryable_error(e):
                raise RuntimeError(f"调用 Tushare API {api_name} 失败: {last_err}") from e
            if attempt < retries - 1:
                if _is_rate_limit_error(e):
                    delay = min(30.0, 2.0 * (2**attempt)) + random.uniform(0.2, 1.2)
                    _TS_RATE_LIMITER.penalize(min(10.0, delay * 0.5))
                else:
                    delay = min(15.0, 1.0 * (2**attempt)) + random.uniform(0.1, 0.6)
                time.sleep(delay)
    raise RuntimeError(f"调用 Tushare API {api_name} 失败: {last_err}")


def ts_call_tracked(
    token: str,
    api_name: str,
    params: dict | None = None,
    fields: str = "",
    required: bool = False,
    quality: dict[str, Any] | None = None,
    warn_if_empty: bool = False,
    label: str = "",
) -> list[dict[str, Any]]:
    tag = label or api_name
    try:
        rows = ts_call(token, api_name, params, fields)
        if quality is not None:
            with _QUALITY_LOCK:
                quality["endpoints"][tag] = {"ok": True, "rows": len(rows)}
                if warn_if_empty and not rows:
                    quality["status"] = "degraded"
                    quality["warnings"].append(f"接口 {tag} 在当前交易日返回 0 条记录，相关统计可能偏低或缺失。")
        return rows
    except Exception as exc:
        if required:
            raise
        if quality is not None:
            with _QUALITY_LOCK:
                quality["endpoints"][tag] = {"ok": False, "rows": 0, "error": str(exc)}
                quality["status"] = "degraded"
                quality["warnings"].append(f"接口 {tag} 调用失败（{exc}），已按空数据降级处理。")
        return []


def _call_optional_ts(
    token: str,
    api_name: str,
    params: dict | None = None,
    fields: str = "",
    quality: dict[str, Any] | None = None,
    label: str = "",
) -> tuple[list[dict[str, Any]], bool]:
    """调用可选补充接口：权限不足或异常时不将整日 data_quality 降级为 degraded，并返回调用是否成功。"""
    tag = label or api_name
    try:
        rows = ts_call(token, api_name, params, fields)
        if quality is not None:
            with _QUALITY_LOCK:
                quality["endpoints"][tag] = {"ok": True, "rows": len(rows)}
        return rows, True
    except Exception as exc:
        if quality is not None:
            with _QUALITY_LOCK:
                quality["endpoints"][tag] = {
                    "ok": False,
                    "rows": 0,
                    "optional": True,
                    "error": str(exc),
                }
        return [], False


def is_noise_concept(name: str) -> bool:
    if not name:
        return True
    return any(kw in name for kw in NOISE_CONCEPT_KEYWORDS)


def round_or_none(val: Any, digits: int = 2) -> float | None:
    if val is None:
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def parse_board_height(tag: str) -> int:
    if not tag:
        return 1
    m = re.search(r"(\d+)\s*连板", tag)
    if m:
        return int(m.group(1))
    if "首板" in tag:
        return 1
    m2 = re.search(r"\d+天(\d+)板", tag)
    if m2:
        return int(m2.group(1))
    return 1


def valid_concept(r: dict[str, Any]) -> bool:
    if r.get("idx_type") != "概念板块" or r.get("pct_change") is None:
        return False
    if is_noise_concept(r.get("name", "")):
        return False
    total_members = (r.get("up_num") or 0) + (r.get("down_num") or 0)
    return total_members >= MIN_CONCEPT_CONSTITUENTS


def fmt_concept(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "ts_code": r["ts_code"],
        "name": r["name"],
        "pct_change": round_or_none(r.get("pct_change"), 2),
        "leading": r.get("leading"),
        "leading_code": r.get("leading_code"),
        "leading_pct": round_or_none(r.get("leading_pct"), 2),
        "up_num": r.get("up_num"),
        "down_num": r.get("down_num"),
        "turnover_rate": round_or_none(r.get("turnover_rate"), 2),
    }


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_json(path: Path, obj: Any) -> None:
    atomic_write_json(path, obj, trailing_newline=False)


def get_trade_calendar(token: str, start_date: str, end_date: str, force: bool = False) -> list[dict[str, Any]]:
    cache_path = CACHE_DIR / "trade_cal.json"
    today_real = datetime.datetime.now().strftime("%Y%m%d")
    cached = _read_json(cache_path)
    if (
        not force
        and cached
        and cached.get("cached_on") == today_real
        and cached.get("start_date", "99999999") <= start_date
        and cached.get("end_date", "00000000") >= end_date
    ):
        return cached["rows"]
    rows = ts_call(token, "trade_cal", {"exchange": "SSE", "start_date": start_date, "end_date": end_date})
    rows.sort(key=lambda x: x["cal_date"])
    _write_json(cache_path, {"cached_on": today_real, "start_date": start_date, "end_date": end_date, "rows": rows})
    return rows


def get_stock_basic(token: str, force: bool = False) -> list[dict[str, Any]]:
    cache_path = CACHE_DIR / "stock_basic.json"
    today_real = datetime.datetime.now().strftime("%Y%m%d")
    cached = _read_json(cache_path)
    if not force and cached and cached.get("cached_on") == today_real and cached.get("rows"):
        return cached["rows"]
    rows = ts_call(token, "stock_basic", {"list_status": "L"}, "ts_code,symbol,name,industry,market")
    _write_json(cache_path, {"cached_on": today_real, "rows": rows})
    return rows


def get_dc_index_day(
    token: str,
    date_str: str,
    raw_rows: list[dict[str, Any]] | None = None,
    force: bool = False,
    memo: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    if not force and raw_rows is None and memo is not None and date_str in memo:
        return memo[date_str]
    cache_path = DC_INDEX_CACHE_DIR / f"{date_str}.json"
    if not force and raw_rows is None:
        cached = _read_json(cache_path)
        if isinstance(cached, list):
            if memo is not None:
                memo[date_str] = cached
            return cached
    if raw_rows is None:
        raw_rows = ts_call(token, "dc_index", {"trade_date": date_str})
    filtered = [fmt_concept(r) for r in raw_rows if valid_concept(r)]
    filtered.sort(key=lambda x: float(x["pct_change"] or 0), reverse=True)
    if filtered:
        _write_json(cache_path, filtered)
    if memo is not None:
        memo[date_str] = filtered
    return filtered


def build_market_day_snapshot(
    date_str: str,
    daily_rows: list[dict[str, Any]],
    lu_rows: list[dict[str, Any]],
    ld_rows: list[dict[str, Any]],
    zb_rows: list[dict[str, Any]],
    lu_prev_rows: list[dict[str, Any]],
    all_a_pct_chg: float | None = None,
) -> dict[str, Any]:
    daily_map = {r["ts_code"]: r for r in daily_rows}
    total_amount_yi = sum(float(r["amount"]) for r in daily_rows if r.get("amount") is not None) / 1e5
    pcts = [float(r["pct_chg"]) for r in daily_rows if r.get("pct_chg") is not None]
    up_cnt = sum(1 for p in pcts if p > 0)
    down_cnt = sum(1 for p in pcts if p < 0)
    flat_cnt = len(daily_rows) - up_cnt - down_cnt
    median_pct = round(statistics.median(pcts), 2) if pcts else None

    prev_lu_returns = []
    lu_today_codes = {r["ts_code"] for r in lu_rows}
    promoted_cnt = 0
    for r in lu_prev_rows:
        code = r["ts_code"]
        if code in daily_map and daily_map[code].get("pct_chg") is not None:
            prev_lu_returns.append(float(daily_map[code]["pct_chg"]))
        if code in lu_today_codes:
            promoted_cnt += 1

    prev_lu_avg_premium = round(sum(prev_lu_returns) / len(prev_lu_returns), 2) if prev_lu_returns else None
    promotion_rate = round(promoted_cnt / len(lu_prev_rows) * 100, 1) if lu_prev_rows else None
    seal_rate = round(len(lu_rows) / (len(lu_rows) + len(zb_rows)) * 100, 1) if (len(lu_rows) + len(zb_rows)) > 0 else None

    heights = [parse_board_height(r.get("tag") or "首板") for r in lu_rows]
    max_board_height = max(heights) if heights else (1 if lu_rows else 0)

    return {
        "trade_date": date_str,
        "trade_date_iso": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}",
        "total_amount_yi": round_or_none(total_amount_yi, 2),
        "total_stocks": len(daily_rows),
        "up_count": up_cnt,
        "down_count": down_cnt,
        "flat_count": flat_cnt,
        "median_pct_chg": median_pct,
        "limit_up_count": len(lu_rows),
        "limit_down_count": len(ld_rows),
        "broken_limit_count": len(zb_rows),
        "seal_rate_pct": seal_rate,
        "prev_limit_up_count": len(lu_prev_rows),
        "prev_lu_avg_premium_pct": prev_lu_avg_premium,
        "promotion_count": promoted_cnt,
        "promotion_rate_pct": promotion_rate,
        "max_board_height": max_board_height,
        "all_a_pct_chg": round_or_none(all_a_pct_chg, 2),
    }


def backfill_history_caches(
    token: str,
    cal_map: dict[str, dict[str, Any]],
    open_dates: list[str],
    days: int,
    force: bool = False,
) -> None:
    if days <= 0:
        return
    targets = open_dates[-days:]
    if not targets:
        return

    # 一次性拉取全A指数用于补充涨跌幅
    all_a_rows = ts_call(token, "index_daily", {"ts_code": "000985.CSI", "start_date": targets[0], "end_date": targets[-1]})
    all_a_map = {r["trade_date"]: round_or_none(r.get("pct_chg"), 2) for r in all_a_rows}

    lu_cache: dict[str, list[dict[str, Any]]] = {}
    for d in targets:
        md_path = MARKET_DAY_CACHE_DIR / f"{d}.json"
        dc_path = DC_INDEX_CACHE_DIR / f"{d}.json"
        need_md = force or not md_path.exists()
        need_dc = force or not dc_path.exists()
        if not need_md and not need_dc:
            continue

        if need_dc:
            try:
                get_dc_index_day(token, d, force=force)
                time.sleep(0.12)
            except Exception as exc:
                print(f"WARN: backfill dc_index {d} failed: {exc}", file=sys.stderr)

        if need_md:
            try:
                daily_rows = ts_call(token, "daily", {"trade_date": d})
                if not daily_rows:
                    continue
                lu_rows = lu_cache.get(d)
                if lu_rows is None:
                    lu_rows = ts_call(token, "limit_list_ths", {"trade_date": d, "limit_type": "涨停池"})
                    lu_cache[d] = lu_rows
                ld_rows = ts_call(token, "limit_list_ths", {"trade_date": d, "limit_type": "跌停池"})
                zb_rows = ts_call(token, "limit_list_ths", {"trade_date": d, "limit_type": "炸板池"})

                prev_d = cal_map.get(d, {}).get("pretrade_date")
                lu_prev_rows: list[dict[str, Any]] = []
                if prev_d:
                    if prev_d in lu_cache:
                        lu_prev_rows = lu_cache[prev_d]
                    else:
                        try:
                            lu_prev_rows = ts_call(token, "limit_list_ths", {"trade_date": prev_d, "limit_type": "涨停池"})
                            lu_cache[prev_d] = lu_prev_rows
                        except Exception:
                            lu_prev_rows = []

                snap = build_market_day_snapshot(
                    d, daily_rows, lu_rows, ld_rows, zb_rows, lu_prev_rows, all_a_map.get(d)
                )
                _write_json(md_path, snap)
                time.sleep(0.15)
            except Exception as exc:
                print(f"WARN: backfill market_day {d} failed: {exc}", file=sys.stderr)


def build_theme_heatmap(
    open_dates_10d: list[str],
    token: str,
    force: bool = False,
    dc_memo: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    day_concepts: dict[str, dict[str, dict[str, Any]]] = {}
    tracker: dict[str, dict[str, Any]] = {}

    for d in open_dates_10d:
        try:
            c_list = get_dc_index_day(token, d, force=(force and d == open_dates_10d[-1]), memo=dc_memo)
        except Exception:
            c_list = []
        day_concepts[d] = {c["ts_code"]: c for c in c_list}
        top20 = {c["ts_code"] for c in c_list[:20]}
        for c in c_list:
            code = c["ts_code"]
            if code not in tracker:
                tracker[code] = {
                    "ts_code": code,
                    "name": c["name"],
                    "compound": 1.0,
                    "hits_10d": 0,
                    "today_pct": None,
                }
            rec = tracker[code]
            pct = float(c.get("pct_change") or 0)
            rec["compound"] *= 1.0 + pct / 100.0
            if code in top20:
                rec["hits_10d"] += 1
            if d == open_dates_10d[-1]:
                rec["today_pct"] = round_or_none(pct, 2)

    # 优先保证当日涨幅前 5 概念入榜，其余按综合热度排序补足 15 个
    last_day = open_dates_10d[-1] if open_dates_10d else ""
    today_top5_codes = [c["ts_code"] for c in sorted(day_concepts.get(last_day, {}).values(), key=lambda x: float(x.get("pct_change") or 0), reverse=True)[:5]]

    ranked = sorted(
        tracker.values(),
        key=lambda x: (x["hits_10d"] * 2.5 + (x["compound"] - 1.0) * 100.0),
        reverse=True,
    )
    selected_map: dict[str, dict[str, Any]] = {}
    for code in today_top5_codes:
        if code in tracker:
            selected_map[code] = tracker[code]
    for rec in ranked:
        if len(selected_map) >= 15:
            break
        selected_map.setdefault(rec["ts_code"], rec)

    selected = sorted(selected_map.values(), key=lambda x: (x["compound"] - 1.0), reverse=True)
    themes_out = []
    for rec in selected:
        code = rec["ts_code"]
        vals = []
        for d in open_dates_10d:
            c = day_concepts.get(d, {}).get(code)
            vals.append(round_or_none(c.get("pct_change"), 2) if c else None)
        themes_out.append(
            {
                "ts_code": code,
                "name": rec["name"],
                "hits_10d": rec["hits_10d"],
                "cum_10d_pct": round((rec["compound"] - 1.0) * 100.0, 2),
                "today_pct": rec["today_pct"],
                "values": vals,
            }
        )

    return {
        "dates": [f"{d[4:6]}-{d[6:8]}" for d in open_dates_10d],
        "full_dates": [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in open_dates_10d],
        "themes": themes_out,
    }


def evaluate_watchlist_alerts(close_p: float, tp: float | None, sl: float | None) -> tuple[float | None, float | None, str, str]:
    tp_dist = round(((tp / close_p) - 1.0) * 100.0, 2) if (tp and close_p) else None
    sl_dist = round(((close_p / sl) - 1.0) * 100.0, 2) if (sl and close_p) else None

    if sl is not None and close_p <= sl:
        return tp_dist, sl_dist, "stop_loss_hit", f"已触及/跌破止损线 {sl:.2f}"
    if tp is not None and close_p >= tp:
        return tp_dist, sl_dist, "take_profit_hit", f"已触及/突破止盈线 {tp:.2f}"
    if sl is not None and sl_dist is not None and sl_dist <= 3.0:
        return tp_dist, sl_dist, "near_stop_loss", f"距止损线 {sl:.2f} 仅剩 {sl_dist:.2f}%"
    if tp is not None and tp_dist is not None and tp_dist <= 3.0:
        return tp_dist, sl_dist, "near_take_profit", f"距止盈线 {tp:.2f} 仅差 {tp_dist:.2f}%"
    return tp_dist, sl_dist, "normal", ""


def main():
    parser = argparse.ArgumentParser(description="拉取 A 股每日复盘 Tushare Pro 精确数据")
    parser.add_argument("--date", help="交易日期 YYYYMMDD，默认为当天北京时间", default=None)
    parser.add_argument("--backfill-days", type=int, default=0, help="回填最近 N 个交易日缓存（默认 0）")
    parser.add_argument("--force", action="store_true", help="强制刷新当日缓存")
    args = parser.parse_args()

    today_str = args.date or datetime.datetime.now().strftime("%Y%m%d")
    today_dt = datetime.datetime.strptime(today_str, "%Y%m%d")
    today_iso = today_dt.strftime("%Y-%m-%d")
    month_start = today_dt.strftime("%Y%m01")
    cal_start = (today_dt - datetime.timedelta(days=95)).strftime("%Y%m%d")
    cal_end = (today_dt + datetime.timedelta(days=5)).strftime("%Y%m%d")
    lookback_start = (today_dt - datetime.timedelta(days=50)).strftime("%Y%m%d")
    float_end = (today_dt + datetime.timedelta(days=60)).strftime("%Y%m%d")

    token = load_token()
    quality: dict[str, Any] = {"status": "ok", "warnings": [], "endpoints": {}}

    # 1. 交易日历校验
    cal = get_trade_calendar(token, cal_start, cal_end, force=args.force)
    cal_map = {row["cal_date"]: row for row in cal}
    today_cal = cal_map.get(today_str)
    if not today_cal or int(today_cal.get("is_open", 0)) != 1:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        out = {
            "is_trading_day": False,
            "trade_date": today_str,
            "trade_date_iso": today_iso,
            "message": "今日为非交易日/A股休市",
        }
        out_path = DATA_DIR / f"{today_iso}.json"
        with FileRunLock(f"fetch_data_write:{today_iso}", lock_path=BASE_DIR / f".data_{today_iso}.lock"):
            atomic_write_json(out_path, out, trailing_newline=False)
        print(json.dumps(out, ensure_ascii=False))
        return

    all_open_dates = sorted([r["cal_date"] for r in cal if int(r.get("is_open", 0)) == 1 and r["cal_date"] <= today_str])
    month_open_dates = [d for d in all_open_dates if month_start <= d <= today_str]
    prev_trade_date = today_cal.get("pretrade_date")

    if args.backfill_days > 0:
        backfill_history_caches(token, cal_map, all_open_dates, args.backfill_days, force=args.force)

    # 2. 六大核心指数（并发拉取）
    indices_data = []
    all_a_pct_chg = None
    with ThreadPoolExecutor(max_workers=4) as pool:
        idx_futures = [
            (
                ts_code,
                name,
                pool.submit(
                    ts_call_tracked,
                    token,
                    "index_daily",
                    {"ts_code": ts_code, "start_date": lookback_start, "end_date": today_str},
                    required=True,
                    quality=quality,
                    label=f"index_daily:{ts_code}",
                ),
            )
            for ts_code, name in CORE_INDICES
        ]
        idx_rows_list = [(ts_code, name, fut.result()) for ts_code, name, fut in idx_futures]

    for ts_code, name, rows in idx_rows_list:
        rows.sort(key=lambda x: x["trade_date"])
        if not rows or rows[-1]["trade_date"] != today_str:
            indices_data.append({"ts_code": ts_code, "name": name, "error": "当日数据暂未更新"})
            quality["status"] = "degraded"
            quality["warnings"].append(f"指数 {name}({ts_code}) 当日数据暂未更新。")
            continue
        cur = rows[-1]
        closes = [float(r["close"]) for r in rows]

        ma5 = sum(closes[-5:]) / min(len(closes), 5)
        ma10 = sum(closes[-10:]) / min(len(closes), 10)
        ma20 = sum(closes[-20:]) / min(len(closes), 20)
        pct_5d = ((closes[-1] / closes[-6]) - 1) * 100 if len(closes) >= 6 else None

        prev_month_rows = [r for r in rows if r["trade_date"] < month_start]
        if prev_month_rows:
            base_close = float(prev_month_rows[-1]["close"])
            mtd_pct = ((closes[-1] / base_close) - 1) * 100
        else:
            mtd_pct = ((closes[-1] / float(rows[0]["pre_close"])) - 1) * 100

        prev_amt = float(rows[-2]["amount"]) if len(rows) >= 2 and rows[-2].get("amount") else None
        amt_yi = float(cur["amount"]) / 1e5 if cur.get("amount") is not None else None
        amt_chg_pct = ((float(cur["amount"]) / prev_amt) - 1) * 100 if prev_amt else None

        if ts_code == "000985.CSI":
            all_a_pct_chg = round_or_none(cur.get("pct_chg"), 2)

        indices_data.append(
            {
                "ts_code": ts_code,
                "name": name,
                "trade_date": cur["trade_date"],
                "close": round_or_none(cur["close"], 2),
                "open": round_or_none(cur["open"], 2),
                "high": round_or_none(cur["high"], 2),
                "low": round_or_none(cur["low"], 2),
                "pct_chg": round_or_none(cur["pct_chg"], 2),
                "amount_yi": round_or_none(amt_yi, 2),
                "amount_chg_pct": round_or_none(amt_chg_pct, 2),
                "ma5": round_or_none(ma5, 2),
                "ma10": round_or_none(ma10, 2),
                "ma20": round_or_none(ma20, 2),
                "above_ma5": closes[-1] >= ma5,
                "above_ma20": closes[-1] >= ma20,
                "pct_5d": round_or_none(pct_5d, 2),
                "mtd_pct": round_or_none(mtd_pct, 2),
                "close_20d": [round_or_none(r["close"], 2) for r in rows[-20:]],
                "recent_5d": [
                    {"date": r["trade_date"], "close": round_or_none(r["close"], 2), "pct_chg": round_or_none(r["pct_chg"], 2)}
                    for r in rows[-5:]
                ],
            }
        )

    # 3-7. 全市场个股日线、估值、情绪池、概念、行业、资金流、自选股前置数据（并发拉取）
    watchlist_entries = parse_watchlist_entries(WATCHLIST_PATH)
    prev_total_amount_yi = None
    if prev_trade_date and not args.force:
        prev_snap = _read_json(MARKET_DAY_CACHE_DIR / f"{prev_trade_date}.json")
        if isinstance(prev_snap, dict) and prev_snap.get("total_amount_yi") is not None:
            prev_total_amount_yi = float(prev_snap["total_amount_yi"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_basic = pool.submit(get_stock_basic, token, force=args.force)
        fut_daily = pool.submit(ts_call_tracked, token, "daily", {"trade_date": today_str}, required=True, quality=quality)
        fut_daily_prev = (
            pool.submit(ts_call_tracked, token, "daily", {"trade_date": prev_trade_date}, quality=quality, label="daily_prev")
            if (prev_trade_date and prev_total_amount_yi is None)
            else None
        )
        fut_db = pool.submit(
            ts_call_tracked,
            token,
            "daily_basic",
            {"trade_date": today_str},
            "ts_code,turnover_rate,volume_ratio,pe_ttm,pb,total_mv,circ_mv",
            quality=quality,
            warn_if_empty=True,
        )
        fut_lu = pool.submit(ts_call_tracked, token, "limit_list_ths", {"trade_date": today_str, "limit_type": "涨停池"}, quality=quality, warn_if_empty=True, label="limit_up_ths")
        fut_ld = pool.submit(ts_call_tracked, token, "limit_list_ths", {"trade_date": today_str, "limit_type": "跌停池"}, quality=quality, label="limit_down_ths")
        fut_zb = pool.submit(ts_call_tracked, token, "limit_list_ths", {"trade_date": today_str, "limit_type": "炸板池"}, quality=quality, label="broken_limit_ths")
        fut_lu_prev = (
            pool.submit(ts_call_tracked, token, "limit_list_ths", {"trade_date": prev_trade_date, "limit_type": "涨停池"}, quality=quality, label="prev_limit_up_ths")
            if prev_trade_date
            else None
        )
        fut_dc = pool.submit(ts_call_tracked, token, "dc_index", {"trade_date": today_str}, quality=quality, warn_if_empty=True)
        fut_ind = pool.submit(ts_call_tracked, token, "moneyflow_ind_ths", {"trade_date": today_str}, quality=quality, warn_if_empty=True)
        fut_mf_dc = pool.submit(ts_call_tracked, token, "moneyflow_ind_dc", {"trade_date": today_str}, quality=quality, warn_if_empty=True)
        fut_lhb = (
            pool.submit(_call_optional_ts, token, "top_list", {"trade_date": today_str}, "", quality, "top_list")
            if watchlist_entries
            else None
        )

        stock_basic_rows = fut_basic.result()
        basic_by_tscode = {r["ts_code"]: r for r in stock_basic_rows}
        basic_by_symbol = {r["symbol"]: r for r in stock_basic_rows}
        basic_by_name = {r["name"]: r for r in stock_basic_rows}

        daily_today = fut_daily.result()
        if not daily_today:
            raise RuntimeError(f"Tushare daily 在 {today_str} 返回空数据，可能尚未收盘更新。")
        daily_today_map = {r["ts_code"]: r for r in daily_today}
        daily_prev = fut_daily_prev.result() if fut_daily_prev is not None else []
        daily_basic_rows = fut_db.result()
        db_map = {r["ts_code"]: r for r in daily_basic_rows}
        if prev_total_amount_yi is None and daily_prev:
            prev_total_amount_yi = sum(float(r["amount"]) for r in daily_prev if r.get("amount") is not None) / 1e5

        lu_today = fut_lu.result()
        ld_today = fut_ld.result()
        zb_today = fut_zb.result()
        lu_prev = fut_lu_prev.result() if fut_lu_prev is not None else []
        dc_raw_today = fut_dc.result()
        ind_ths = fut_ind.result()
        mf_dc = fut_mf_dc.result()
        lhb_rows_raw: list[dict[str, Any]] = []
        if fut_lhb is not None:
            try:
                lhb_rows_raw, _ = fut_lhb.result()
            except Exception:
                lhb_rows_raw = []

    today_snapshot = build_market_day_snapshot(today_str, daily_today, lu_today, ld_today, zb_today, lu_prev, all_a_pct_chg)
    _write_json(MARKET_DAY_CACHE_DIR / f"{today_str}.json", today_snapshot)

    # 读取近 20 日 & 近 10 日统一口径序列（单次读盘复用）
    recent_20_dates = all_open_dates[-20:]
    snap_map: dict[str, dict[str, Any]] = {}
    sentiment_series_20d = []
    for d in recent_20_dates:
        snap = today_snapshot if d == today_str else _read_json(MARKET_DAY_CACHE_DIR / f"{d}.json")
        if snap:
            snap_map[d] = snap
            sentiment_series_20d.append(snap)

    recent_10_dates = all_open_dates[-10:]
    turnover_10d_series = []
    for d in recent_10_dates:
        snap = snap_map.get(d)
        if snap:
            turnover_10d_series.append(
                {
                    "date": d,
                    "label": f"{d[4:6]}-{d[6:8]}",
                    "amount_yi": round_or_none(snap.get("total_amount_yi"), 1),
                    "pct_chg": snap.get("all_a_pct_chg"),
                    "median_pct_chg": snap.get("median_pct_chg"),
                }
            )

    # 连板梯队与最高板
    high_board_stocks = []
    for r in lu_today:
        tag = r.get("tag") or "首板"
        h = parse_board_height(tag)
        if "连板" in tag or h >= 2:
            high_board_stocks.append(
                {
                    "ts_code": r["ts_code"],
                    "symbol": r["ts_code"].split(".")[0],
                    "name": r.get("name"),
                    "tag": tag,
                    "height": h,
                    "price": round_or_none(r.get("price"), 2),
                    "pct_chg": round_or_none(r.get("pct_chg"), 2),
                    "lu_desc": r.get("lu_desc") or "",
                }
            )
    high_board_stocks.sort(key=lambda x: (x["height"], x["pct_chg"] or 0), reverse=True)

    sentiment = {
        "limit_up_count": today_snapshot["limit_up_count"],
        "limit_down_count": today_snapshot["limit_down_count"],
        "broken_limit_count": today_snapshot["broken_limit_count"],
        "seal_rate_pct": today_snapshot["seal_rate_pct"],
        "prev_limit_up_count": today_snapshot["prev_limit_up_count"],
        "prev_lu_avg_premium_pct": today_snapshot["prev_lu_avg_premium_pct"],
        "promotion_count": today_snapshot["promotion_count"],
        "promotion_rate_pct": today_snapshot["promotion_rate_pct"],
        "max_board_height": today_snapshot["max_board_height"],
        "high_board_stocks": high_board_stocks[:8],
    }

    total_amount_yi = today_snapshot["total_amount_yi"] or 0.0
    market_breadth = {
        "total_stocks": today_snapshot["total_stocks"],
        "up_count": today_snapshot["up_count"],
        "down_count": today_snapshot["down_count"],
        "flat_count": today_snapshot["flat_count"],
        "median_pct_chg": today_snapshot["median_pct_chg"],
        "total_amount_yi": total_amount_yi,
        "prev_total_amount_yi": round_or_none(prev_total_amount_yi, 2),
        "amount_diff_yi": round_or_none(total_amount_yi - prev_total_amount_yi, 2) if prev_total_amount_yi is not None else None,
        "turnover_10d": turnover_10d_series,
    }

    # 5. 东方财富概念板块（按日缓存 + 内存复用 + 本月累计 + 近10日热力图）
    dc_memo: dict[str, list[dict[str, Any]]] = {}
    concepts_today = get_dc_index_day(token, today_str, raw_rows=dc_raw_today, force=args.force, memo=dc_memo)

    top10_concepts = concepts_today[:10]
    bottom5_concepts = sorted(concepts_today, key=lambda x: float(x.get("pct_change") or 0))[:5]

    mtd_tracker: dict[str, dict[str, Any]] = {}
    for d in month_open_dates:
        try:
            c_d = concepts_today if d == today_str else get_dc_index_day(token, d, memo=dc_memo)
        except Exception as exc:
            with _QUALITY_LOCK:
                quality["warnings"].append(f"月度概念板块 {d} 拉取失败（{exc}），已跳过该日。")
            continue
        top20_codes = {r["ts_code"] for r in c_d[:20]}
        for r in c_d:
            code = r["ts_code"]
            if code not in mtd_tracker:
                mtd_tracker[code] = {
                    "ts_code": code,
                    "name": r["name"],
                    "compound": 1.0,
                    "days": 0,
                    "top20_hits": 0,
                    "today_pct": None,
                    "today_leading": None,
                    "today_leading_code": None,
                }
            rec = mtd_tracker[code]
            rec["compound"] *= 1.0 + float(r["pct_change"] or 0) / 100.0
            rec["days"] += 1
            if code in top20_codes:
                rec["top20_hits"] += 1
            if d == today_str:
                rec["today_pct"] = r["pct_change"]
                rec["today_leading"] = r.get("leading")
                rec["today_leading_code"] = r.get("leading_code")

    mtd_concepts_ranked = sorted(mtd_tracker.values(), key=lambda x: (x["compound"] - 1.0), reverse=True)
    mtd_top15_concepts = [
        {
            "ts_code": r["ts_code"],
            "name": r["name"],
            "mtd_pct": round((r["compound"] - 1.0) * 100, 2),
            "top20_hits": r["top20_hits"],
            "trading_days_in_month": r["days"],
            "today_pct": r["today_pct"],
            "today_leading": r["today_leading"],
            "today_leading_code": r["today_leading_code"],
        }
        for r in mtd_concepts_ranked[:15]
    ]

    theme_heatmap_10d = build_theme_heatmap(recent_10_dates, token, force=args.force, dc_memo=dc_memo)

    # 6. 同花顺行业板块涨跌前 5
    ind_valid = [r for r in ind_ths if r.get("pct_change") is not None]
    ind_valid.sort(key=lambda x: float(x["pct_change"]), reverse=True)

    def fmt_ind(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "ts_code": r.get("ts_code"),
            "name": r.get("industry"),
            "pct_change": round_or_none(r.get("pct_change"), 2),
            "lead_stock": r.get("lead_stock"),
            "company_num": r.get("company_num"),
            "net_amount_yi": round_or_none(r.get("net_amount"), 2),
        }

    industries_top5 = [fmt_ind(r) for r in ind_valid[:5]]
    industries_bottom5 = [fmt_ind(r) for r in sorted(ind_valid, key=lambda x: float(x["pct_change"]))[:5]]

    # 7. 东方财富主力资金净流入前 5 / 净流出前 5
    mf_concepts = [
        r
        for r in mf_dc
        if r.get("content_type") == "概念" and r.get("net_amount") is not None and not is_noise_concept(r.get("name", ""))
    ]
    mf_concepts.sort(key=lambda x: float(x["net_amount"]), reverse=True)

    def fmt_mf(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": r.get("name"),
            "pct_change": round_or_none(r.get("pct_change"), 2),
            "net_amount_yi": round_or_none(float(r["net_amount"]) / 1e8, 2),
            "net_amount_rate": round_or_none(r.get("net_amount_rate"), 2),
            "lead_stock": r.get("buy_elg_amount_stock") or r.get("lead_stock"),
        }

    moneyflow_top5 = [fmt_mf(r) for r in mf_concepts[:5]]
    moneyflow_bottom5 = [fmt_mf(r) for r in sorted(mf_concepts, key=lambda x: float(x["net_amount"]))[:5]]

    # 8. 分层候选股池
    def enrich_stock(r: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        code = r["ts_code"]
        info = basic_by_tscode.get(code, {})
        db = db_map.get(code, {})
        out = {
            "ts_code": code,
            "symbol": info.get("symbol", code.split(".")[0]),
            "name": info.get("name", ""),
            "industry": info.get("industry", ""),
            "close": round_or_none(r.get("close"), 2),
            "pct_chg": round_or_none(r.get("pct_chg"), 2),
            "amount_yi": round_or_none(float(r["amount"]) / 1e5, 2) if r.get("amount") is not None else None,
            "total_mv_yi": round_or_none(float(db["total_mv"]) / 1e4, 1) if db.get("total_mv") is not None else None,
            "pe_ttm": round_or_none(db.get("pe_ttm"), 1),
            "pb": round_or_none(db.get("pb"), 2),
            "turnover_rate": round_or_none(db.get("turnover_rate"), 2),
        }
        if extra:
            out.update(extra)
        return out

    emotion_candidates = []
    for lu in lu_today:
        code = lu["ts_code"]
        if code in daily_today_map:
            r = daily_today_map[code]
            amt_yi = float(r["amount"]) / 1e5 if r.get("amount") is not None else 0.0
            if amt_yi >= 8.0 and "ST" not in (lu.get("name") or ""):
                emotion_candidates.append(
                    enrich_stock(r, {"tag": lu.get("tag") or "首板", "lu_desc": lu.get("lu_desc") or ""})
                )
    emotion_candidates.sort(key=lambda x: (parse_board_height(x["tag"]), x["amount_yi"] or 0), reverse=True)

    trend_candidates = []
    for r in daily_today:
        code = r["ts_code"]
        amt_yi = float(r["amount"]) / 1e5 if r.get("amount") is not None else 0.0
        pct = float(r["pct_chg"]) if r.get("pct_chg") is not None else 0.0
        db = db_map.get(code, {})
        mv_yi = float(db["total_mv"]) / 1e4 if db.get("total_mv") is not None else 0.0
        name = basic_by_tscode.get(code, {}).get("name", "")
        if mv_yi >= 150.0 and amt_yi >= 15.0 and pct >= 3.0 and "ST" not in name:
            trend_candidates.append(enrich_stock(r))
    trend_candidates.sort(key=lambda x: (x["amount_yi"] or 0, x["pct_chg"] or 0), reverse=True)

    # 9. 历史推荐潜力股回测
    picks_backtest = []
    if PICKS_HISTORY_PATH.exists():
        try:
            hist = json.loads(PICKS_HISTORY_PATH.read_text(encoding="utf-8"))
            past_dates = sorted([d for d in hist.keys() if d < today_iso], reverse=True)[:5]
            for d in past_dates:
                items = hist[d]
                evaluated = []
                rets = []
                for p in items:
                    code = p.get("ts_code")
                    entry_p = p.get("entry_close")
                    cur_r = daily_today_map.get(code)
                    cur_c = float(cur_r["close"]) if cur_r and cur_r.get("close") is not None else None
                    ret_pct = round(((cur_c / entry_p) - 1) * 100, 2) if (cur_c and entry_p) else None
                    if ret_pct is not None:
                        rets.append(ret_pct)
                    evaluated.append(
                        {
                            "name": p.get("name"),
                            "symbol": p.get("symbol"),
                            "tier": p.get("tier", ""),
                            "entry_close": entry_p,
                            "current_close": round_or_none(cur_c, 2),
                            "return_pct": ret_pct,
                        }
                    )
                win_cnt = sum(1 for x in rets if x > 0)
                picks_backtest.append(
                    {
                        "pick_date": d,
                        "avg_return_pct": round(sum(rets) / len(rets), 2) if rets else None,
                        "win_rate_pct": round(win_cnt / len(rets) * 100, 1) if rets else None,
                        "stocks": evaluated,
                    }
                )
        except Exception:
            pass

    # 10. 自选股专项数据（含成本盈亏、止盈止损预警、估值市值、未来60日解禁排雷、主力资金、龙虎榜、量价特征）
    lhb_map: dict[str, dict[str, Any]] = {}
    mf_start = (today_dt - datetime.timedelta(days=18)).strftime("%Y%m%d")
    median_pct = market_breadth.get("median_pct_chg")

    for lr in lhb_rows_raw:
        code = lr.get("ts_code")
        if not code:
            continue
        rec = lhb_map.setdefault(code, {"net_buy_wan": 0.0, "reasons": []})
        if lr.get("net_amount") is not None:
            rec["net_buy_wan"] += float(lr["net_amount"]) / 1e4
        reason = str(lr.get("reason") or "").strip()
        if reason and reason not in rec["reasons"]:
            rec["reasons"].append(reason)
    for rec in lhb_map.values():
        rec["net_buy_wan"] = round(rec["net_buy_wan"], 1)

    def _calc_main_flow_wan(row: dict[str, Any]) -> float | None:
        keys = ("buy_lg_amount", "buy_elg_amount", "sell_lg_amount", "sell_elg_amount")
        if all(row.get(k) is not None for k in keys):
            return (float(row["buy_lg_amount"]) + float(row["buy_elg_amount"])) - (
                float(row["sell_lg_amount"]) + float(row["sell_elg_amount"])
            )
        if row.get("net_mf_amount") is not None:
            return float(row["net_mf_amount"])
        return None

    def _fetch_one_watchlist_item(entry: dict[str, Any]) -> dict[str, Any]:
        item = entry["raw"]
        matched = None
        if entry["ts_code"] and entry["ts_code"] in basic_by_tscode:
            matched = basic_by_tscode[entry["ts_code"]]
        elif entry["symbol"] and entry["symbol"] in basic_by_symbol:
            matched = basic_by_symbol[entry["symbol"]]
        else:
            token_name = re.split(r"[\s,，;；]+", entry["cleaned"])[0] if entry["cleaned"] else ""
            if token_name in basic_by_name:
                matched = basic_by_name[token_name]
            else:
                for nm, info in basic_by_name.items():
                    if nm in item:
                        matched = info
                        break

        if not matched:
            return {"input": item, "matched": False, "error": "未能匹配到 A 股上市股票，请检查名称或 6 位代码"}

        ts_code = matched["ts_code"]
        try:
            s_rows = ts_call(token, "daily", {"ts_code": ts_code, "start_date": lookback_start, "end_date": today_str})
        except Exception as exc:
            return {
                "input": item,
                "matched": True,
                "ts_code": ts_code,
                "symbol": matched["symbol"],
                "name": matched["name"],
                "error": f"日线拉取失败: {exc}",
            }
        s_rows.sort(key=lambda x: x["trade_date"])
        if not s_rows:
            return {
                "input": item,
                "matched": True,
                "ts_code": ts_code,
                "symbol": matched["symbol"],
                "name": matched["name"],
                "error": "近期无日线数据(可能停牌)",
            }
        cur = s_rows[-1]
        closes = [float(r["close"]) for r in s_rows]
        ma5 = sum(closes[-5:]) / min(len(closes), 5)
        ma10 = sum(closes[-10:]) / min(len(closes), 10)
        ma20 = sum(closes[-20:]) / min(len(closes), 20)
        pct_5d = ((closes[-1] / closes[-6]) - 1) * 100 if len(closes) >= 6 else None
        prev_m = [r for r in s_rows if r["trade_date"] < month_start]
        mtd_pct = ((closes[-1] / float(prev_m[-1]["close"])) - 1) * 100 if prev_m else None

        db = db_map.get(ts_code, {})
        cost_price = entry["cost_price"]
        pnl_pct = round(((closes[-1] / cost_price) - 1) * 100, 2) if cost_price else None
        tp_dist, sl_dist, alert_status, alert_msg = evaluate_watchlist_alerts(
            closes[-1], entry["take_profit_price"], entry["stop_loss_price"]
        )

        is_latest_day = today_str >= datetime.datetime.now().strftime("%Y%m%d")
        sf_cache_path = CACHE_DIR / "share_float" / f"{ts_code}.json"
        sf_cached = None if (args.force or not is_latest_day) else _read_json(sf_cache_path)
        floats = (
            sf_cached.get("rows")
            if isinstance(sf_cached, dict) and sf_cached.get("cached_on") == today_str and isinstance(sf_cached.get("rows"), list)
            else None
        )
        if not isinstance(floats, list):
            floats, sf_ok = _call_optional_ts(
                token,
                "share_float",
                {"ts_code": ts_code, "start_date": today_str, "end_date": float_end},
                quality=quality,
                label=f"share_float:{matched['symbol']}",
            )
            if sf_ok and is_latest_day:
                _write_json(sf_cache_path, {"cached_on": today_str, "rows": floats})
        upcoming_floats = [
            {
                "float_date": f.get("float_date"),
                "float_ratio_pct": round_or_none(f.get("float_ratio"), 2),
                "share_type": f.get("share_type") or "",
            }
            for f in floats[:3]
        ]

        # Optional daily-cached shareholder reduction scan (last 45 days; skipped gracefully if no permission)
        hr_cache_path = CACHE_DIR / "holder_trade" / f"{ts_code}.json"
        hr_cached = None if (args.force or not is_latest_day) else _read_json(hr_cache_path)
        hr_rows = (
            hr_cached.get("rows")
            if isinstance(hr_cached, dict) and hr_cached.get("cached_on") == today_str and isinstance(hr_cached.get("rows"), list)
            else None
        )
        if not isinstance(hr_rows, list):
            hr_start = (today_dt - datetime.timedelta(days=45)).strftime("%Y%m%d")
            hr_rows, hr_ok = _call_optional_ts(
                token,
                "stk_holdertrade",
                {"ts_code": ts_code, "start_date": hr_start, "end_date": today_str},
                quality=quality,
                label=f"stk_holdertrade:{matched['symbol']}",
            )
            if hr_ok and is_latest_day:
                _write_json(hr_cache_path, {"cached_on": today_str, "rows": hr_rows})
        holder_reductions = []
        for hr in hr_rows:
            in_de = str(hr.get("in_de") or "").upper()
            ttype = str(hr.get("trade_type") or "")
            if in_de == "DE" or "减" in ttype:
                holder_reductions.append(
                    {
                        "ann_date": hr.get("ann_date") or "",
                        "holder_name": str(hr.get("holder_name") or "")[:24],
                        "change_ratio_pct": round_or_none(hr.get("change_ratio"), 2),
                    }
                )
        holder_reductions.sort(key=lambda x: x["ann_date"], reverse=True)
        holder_reductions = holder_reductions[:3]

        # Optional daily-cached earnings forecast scan (last 90 days; skipped gracefully if no permission)
        fc_cache_path = CACHE_DIR / "forecast" / f"{ts_code}.json"
        fc_cached = None if (args.force or not is_latest_day) else _read_json(fc_cache_path)
        fc_rows = (
            fc_cached.get("rows")
            if isinstance(fc_cached, dict) and fc_cached.get("cached_on") == today_str and isinstance(fc_cached.get("rows"), list)
            else None
        )
        if not isinstance(fc_rows, list):
            fc_start = (today_dt - datetime.timedelta(days=90)).strftime("%Y%m%d")
            fc_rows, fc_ok = _call_optional_ts(
                token,
                "forecast",
                {"ts_code": ts_code, "start_date": fc_start, "end_date": today_str},
                quality=quality,
                label=f"forecast:{matched['symbol']}",
            )
            if fc_ok and is_latest_day:
                _write_json(fc_cache_path, {"cached_on": today_str, "rows": fc_rows})
        latest_forecast = None
        if fc_rows:
            fc_rows_sorted = sorted(fc_rows, key=lambda x: str(x.get("ann_date") or ""), reverse=True)
            f0 = fc_rows_sorted[0]
            ftype = str(f0.get("type") or "")
            pmin = round_or_none(f0.get("p_change_min"), 1)
            pmax = round_or_none(f0.get("p_change_max"), 1)
            is_neg = any(k in ftype for k in ("预减", "首亏", "续亏", "增亏", "略减")) or (pmax is not None and pmax < 0)
            latest_forecast = {
                "ann_date": str(f0.get("ann_date") or ""),
                "end_date": str(f0.get("end_date") or ""),
                "type": ftype,
                "p_change_min": pmin,
                "p_change_max": pmax,
                "is_negative": is_neg,
            }

        note = entry["cleaned"]
        note = note.replace(matched["name"], "").replace(matched["symbol"], "").replace(ts_code, "").strip()

        main_net_flow_wan = None
        main_net_flow_5d_wan = None
        net_mf_amount_wan = None
        main_net_ratio_pct = None
        amount_yi_val = round_or_none(float(cur["amount"]) / 1e5, 2) if cur.get("amount") is not None else None

        mf_err: str | None = None
        try:
            mf_rows = ts_call(
                token,
                "moneyflow",
                {"ts_code": ts_code, "start_date": mf_start, "end_date": today_str},
                retries=2,
            )
            mf_rows.sort(key=lambda x: x.get("trade_date", ""))
            if mf_rows:
                if mf_rows[-1].get("trade_date") == today_str:
                    main_net_flow_wan = round_or_none(_calc_main_flow_wan(mf_rows[-1]), 1)
                    net_mf_amount_wan = round_or_none(mf_rows[-1].get("net_mf_amount"), 1)
                vals_5d = [_calc_main_flow_wan(r) for r in mf_rows[-5:]]
                vals_5d_valid = [v for v in vals_5d if v is not None]
                if vals_5d_valid:
                    main_net_flow_5d_wan = round(sum(vals_5d_valid), 1)
                if main_net_flow_wan is not None and amount_yi_val and amount_yi_val > 0:
                    main_net_ratio_pct = round(main_net_flow_wan / (amount_yi_val * 10000.0) * 100.0, 2)
        except Exception as exc:
            mf_err = str(exc)

        if main_net_flow_wan is None:
            try:
                mf_dc_rows = ts_call(
                    token,
                    "moneyflow_dc",
                    {"ts_code": ts_code, "trade_date": today_str},
                    retries=2,
                )
                if mf_dc_rows:
                    r_dc = mf_dc_rows[0]
                    if r_dc.get("net_amount") is not None:
                        main_net_flow_wan = round_or_none(r_dc.get("net_amount"), 1)
                    if r_dc.get("net_amount_rate") is not None:
                        main_net_ratio_pct = round_or_none(r_dc.get("net_amount_rate"), 2)
            except Exception as exc:
                mf_err = f"{mf_err}; {exc}" if mf_err else str(exc)
        if main_net_flow_wan is None and mf_err:
            with _QUALITY_LOCK:
                quality["endpoints"][f"moneyflow:{matched['symbol']}"] = {"ok": False, "rows": 0, "error": mf_err[:180]}

        high_20d = round_or_none(max(float(r["high"]) for r in s_rows[-20:]), 2)
        low_20d = round_or_none(min(float(r["low"]) for r in s_rows[-20:]), 2)
        pos_20d_pct = (
            round_or_none((closes[-1] - low_20d) / (high_20d - low_20d) * 100.0, 1)
            if high_20d is not None and low_20d is not None and high_20d > low_20d
            else None
        )
        pre_close = float(cur["pre_close"]) if cur.get("pre_close") is not None else None
        amplitude_pct = (
            round_or_none((float(cur["high"]) - float(cur["low"])) / pre_close * 100.0, 2)
            if pre_close and pre_close > 0 and cur.get("high") is not None and cur.get("low") is not None
            else None
        )
        if closes[-1] > ma5 > ma10 > ma20:
            ma_alignment = "多头排列"
        elif closes[-1] < ma5 < ma10 < ma20:
            ma_alignment = "空头排列"
        elif ma20 > 0 and (max(ma5, ma10, ma20) - min(ma5, ma10, ma20)) / ma20 <= 0.025:
            ma_alignment = "均线粘合"
        else:
            ma_alignment = "均线震荡"

        bias_ma5_pct = round_or_none((closes[-1] / ma5 - 1.0) * 100.0, 2) if ma5 > 0 else None
        bias_ma20_pct = round_or_none((closes[-1] / ma20 - 1.0) * 100.0, 2) if ma20 > 0 else None

        # 过去 20 个交易日成交量加权平均成本（Tushare daily: amount 单位千元, vol 单位手=100股 -> 均价 = amount / vol * 10）
        amt_sum_20d = 0.0
        vol_sum_20d = 0.0
        for r in s_rows[-20:]:
            a = r.get("amount")
            v = r.get("vol")
            if a is not None and v is not None:
                af = float(a)
                vf = float(v)
                if af > 0 and vf > 0:
                    amt_sum_20d += af
                    vol_sum_20d += vf
        vwap_20d_raw = (amt_sum_20d / vol_sum_20d * 10.0) if vol_sum_20d > 0 else None
        vwap_20d = round_or_none(vwap_20d_raw, 2)
        bias_vwap20_pct = (
            round_or_none((closes[-1] / vwap_20d_raw - 1.0) * 100.0, 2)
            if vwap_20d_raw and vwap_20d_raw > 0
            else None
        )

        streak_days = 0
        for r in reversed(s_rows):
            p = float(r.get("pct_chg") or 0.0)
            if streak_days == 0:
                if p > 0:
                    streak_days = 1
                elif p < 0:
                    streak_days = -1
                else:
                    break
            elif streak_days > 0 and p > 0:
                streak_days += 1
            elif streak_days < 0 and p < 0:
                streak_days -= 1
            else:
                break

        alpha_vs_median_pct = (
            round_or_none(float(cur["pct_chg"]) - float(median_pct), 2)
            if cur.get("pct_chg") is not None and median_pct is not None
            else None
        )
        recent_5d = [
            {
                "date": r["trade_date"],
                "close": round_or_none(r.get("close"), 2),
                "pct_chg": round_or_none(r.get("pct_chg"), 2),
                "amount_yi": round_or_none(float(r["amount"]) / 1e5, 2) if r.get("amount") is not None else None,
            }
            for r in s_rows[-5:]
        ]

        return {
            "input": item,
            "matched": True,
            "ts_code": ts_code,
            "symbol": matched["symbol"],
            "name": matched["name"],
            "industry": matched.get("industry", ""),
            "trade_date": cur["trade_date"],
            "open": round_or_none(cur.get("open"), 2),
            "high": round_or_none(cur.get("high"), 2),
            "low": round_or_none(cur.get("low"), 2),
            "pre_close": round_or_none(pre_close, 2),
            "close": round_or_none(cur["close"], 2),
            "pct_chg": round_or_none(cur["pct_chg"], 2),
            "amplitude_pct": amplitude_pct,
            "amount_yi": amount_yi_val,
            "total_mv_yi": round_or_none(float(db["total_mv"]) / 1e4, 1) if db.get("total_mv") is not None else None,
            "pe_ttm": round_or_none(db.get("pe_ttm"), 1),
            "pb": round_or_none(db.get("pb"), 2),
            "turnover_rate": round_or_none(db.get("turnover_rate"), 2),
            "volume_ratio": round_or_none(db.get("volume_ratio"), 2),
            "ma5": round_or_none(ma5, 2),
            "ma10": round_or_none(ma10, 2),
            "ma20": round_or_none(ma20, 2),
            "vwap_20d": vwap_20d,
            "bias_vwap20_pct": bias_vwap20_pct,
            "ma_alignment": ma_alignment,
            "bias_ma5_pct": bias_ma5_pct,
            "bias_ma20_pct": bias_ma20_pct,
            "pct_5d": round_or_none(pct_5d, 2),
            "mtd_pct": round_or_none(mtd_pct, 2),
            "high_20d": high_20d,
            "low_20d": low_20d,
            "pos_20d_pct": pos_20d_pct,
            "streak_days": streak_days,
            "alpha_vs_median_pct": alpha_vs_median_pct,
            "main_net_flow_wan": main_net_flow_wan,
            "main_net_flow_5d_wan": main_net_flow_5d_wan,
            "net_mf_amount_wan": net_mf_amount_wan,
            "main_net_ratio_pct": main_net_ratio_pct,
            "lhb": lhb_map.get(ts_code),
            "recent_5d": recent_5d,
            "cost_price": cost_price,
            "position": entry["position"],
            "pnl_pct": pnl_pct,
            "take_profit_price": entry["take_profit_price"],
            "stop_loss_price": entry["stop_loss_price"],
            "tp_dist_pct": tp_dist,
            "sl_dist_pct": sl_dist,
            "alert_status": alert_status,
            "alert_message": alert_msg,
            "user_note": note,
            "upcoming_floats": upcoming_floats,
            "holder_reductions": holder_reductions,
            "latest_forecast": latest_forecast,
        }

    if watchlist_entries:
        with ThreadPoolExecutor(max_workers=min(4, len(watchlist_entries))) as pool:
            watchlist_data = list(pool.map(_fetch_one_watchlist_item, watchlist_entries))
    else:
        watchlist_data = []

    result = {
        "is_trading_day": True,
        "trade_date": today_str,
        "trade_date_iso": today_iso,
        "month_trading_days": len(month_open_dates),
        "data_quality": quality,
        "market_breadth": market_breadth,
        "sentiment": sentiment,
        "sentiment_series_20d": sentiment_series_20d,
        "theme_heatmap_10d": theme_heatmap_10d,
        "indices": indices_data,
        "concepts_top10": top10_concepts,
        "concepts_bottom5": bottom5_concepts,
        "concepts_mtd_top15": mtd_top15_concepts,
        "industries_top5": industries_top5,
        "industries_bottom5": industries_bottom5,
        "moneyflow_top5": moneyflow_top5,
        "moneyflow_bottom5": moneyflow_bottom5,
        "emotion_candidates": emotion_candidates[:12],
        "trend_candidates": trend_candidates[:12],
        "picks_backtest": picks_backtest,
        "watchlist": watchlist_data,
    }

    mf_failed_syms = [
        k.split(":", 1)[1]
        for k, v in quality["endpoints"].items()
        if k.startswith("moneyflow:") and not v.get("ok", True)
    ]
    if mf_failed_syms:
        quality["warnings"].append(
            f"部分自选股主力资金流接口获取失败（{len(mf_failed_syms)} 只：{', '.join(mf_failed_syms[:6])}），已按空值降级。"
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_DIR / f"{today_iso}.json"
    with FileRunLock(f"fetch_data_write:{today_iso}"):
        _write_json(out_path, result)
    print(
        f"OK: saved {out_path} (quality={quality['status']}, indices={len(indices_data)}, "
        f"lu={len(lu_today)}, ld={len(ld_today)}, median={market_breadth['median_pct_chg']}%, "
        f"series20d={len(sentiment_series_20d)}, heatmap={len(theme_heatmap_10d['themes'])}, watchlist={len(watchlist_data)})"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
