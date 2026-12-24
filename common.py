#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股市场每日复盘工作台 - 公共基础模块
提供动态路径定位、跨进程文件锁、自选股双向解析/序列化、数据完整性检查与 AI 提示词生成。
"""

from __future__ import annotations

import ctypes
import datetime
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """同目录临时文件 + fsync + os.replace 原子写入文本"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(
    path: Path,
    obj: Any,
    *,
    indent: int = 2,
    trailing_newline: bool = True,
) -> None:
    """原子写入 UTF-8 JSON 文件"""
    text = json.dumps(obj, ensure_ascii=False, indent=indent)
    if trailing_newline:
        text += "\n"
    atomic_write_text(path, text, encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"
WATCHLIST_PATH = BASE_DIR / "watchlist.md"
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
MARKET_DAY_CACHE_DIR = CACHE_DIR / "market_day"
DC_INDEX_CACHE_DIR = CACHE_DIR / "dc_index"
REPORTS_DIR = BASE_DIR / "reports"
NOTES_DIR = BASE_DIR / "notes"
WEB_DIR = BASE_DIR / "web"
ASSETS_DIR = BASE_DIR / "assets"
PICKS_HISTORY_PATH = DATA_DIR / "picks_history.json"
LATEST_HTML_PATH = BASE_DIR / "最新复盘.html"
ARCHIVE_HTML_PATH = BASE_DIR / "历史复盘目录.html"
LOCK_PATH = BASE_DIR / ".run.lock"
CONFIG_LOCK_PATH = BASE_DIR / ".config.lock"
WATCHLIST_LOCK_PATH = BASE_DIR / ".watchlist.lock"
DESKTOP_STATE_PATH = BASE_DIR / ".desktop_server.json"
INTRADAY_DIR = Path(os.environ.get("ASHARE_INTRADAY_DIR") or (BASE_DIR / "intraday")).resolve()

DEFAULT_WATCHLIST_HEADER = """# A股自选股列表

> 请在下方直接填写你关注的股票（每行一只，支持“名称 代码”，也支持可选写成本价、仓位、止盈/止损预警价和备注，例如：`贵州茅台 600519 成本1500 2成仓 止盈1700 止损1400 长期观察`）。
> 每日 20:00 复盘任务会自动读取此文件，计算浮动盈亏、预警状态并扫描未来 60 天解禁风险；你可以随时在工作台或此文件中增删。
> 以 `#` 或 `>` 开头的行会被自动忽略。

<!-- 示例（取消注释或直接替换为你自己的自选股）：
贵州茅台 600519
宁德时代 300750
中芯国际 688981
-->
"""


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class FileRunLock:
    """跨进程文件锁，防止定时任务与工作台补跑/自选保存同时写文件"""

    def __init__(
        self,
        task_name: str = "task",
        lock_path: Path = LOCK_PATH,
        timeout_seconds: float = 30.0,
        stale_seconds: float = 900.0,
    ):
        self.task_name = task_name
        self.lock_path = lock_path
        self.timeout_seconds = timeout_seconds
        self.stale_seconds = stale_seconds
        self._acquired = False

    def __enter__(self) -> "FileRunLock":
        deadline = time.monotonic() + self.timeout_seconds
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                payload = json.dumps(
                    {
                        "pid": os.getpid(),
                        "task": self.task_name,
                        "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                        "ts": time.time(),
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                try:
                    os.write(fd, payload)
                finally:
                    os.close(fd)
                self._acquired = True
                return self
            except FileExistsError:
                if self._try_clear_stale():
                    continue
                if time.monotonic() >= deadline:
                    holder = self._read_holder()
                    raise TimeoutError(
                        f"工作台正在执行其他写入任务（{holder.get('task', '未知任务')}, PID={holder.get('pid', '?')}），请稍后重试。"
                    )
                time.sleep(0.25)

    def _read_holder(self) -> dict[str, Any]:
        try:
            return json.loads(self.lock_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _try_clear_stale(self) -> bool:
        try:
            holder = self._read_holder()
            pid = int(holder.get("pid") or 0)
            ts = float(holder.get("ts") or 0)
            if not ts:
                ts = self.lock_path.stat().st_mtime
            age = time.time() - ts
            if (pid and not _is_pid_alive(pid)) or age > self.stale_seconds:
                self.lock_path.unlink(missing_ok=True)
                return True
        except FileNotFoundError:
            return True
        except Exception:
            pass
        return False

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._acquired:
            try:
                self.lock_path.unlink(missing_ok=True)
            except Exception:
                pass
            self._acquired = False


def parse_watchlist_entries(path: Path = WATCHLIST_PATH) -> list[dict[str, Any]]:
    """
    解析 watchlist.md，支持格式示例：
      贵州茅台 600519
      贵州茅台 600519 成本1500 2成仓 止盈1700 止损1400 长期观察
      - 宁德时代 300750 成本220 3成仓 目标260 防守200
    按严格顺序提取代码、成本、止盈、止损、仓位，防止 6 位股票代码紧跟“成”字被误识别为仓位。
    """
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    entries: list[dict[str, Any]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(">") or line.startswith("---"):
            continue
        line = re.sub(r"^(?:[-*•]|\d+[.、)])\s*", "", line).strip()
        if not line:
            continue

        work = line

        # 1. 优先提取 ts_code 或 6 位 symbol，并从 work 移除
        ts_code = None
        symbol = None
        m_ts = re.search(r"\b(\d{6}\.(?:SH|SZ|BJ))\b", work, flags=re.I)
        if m_ts:
            ts_code = m_ts.group(1).upper()
            symbol = ts_code.split(".")[0]
            work = work[: m_ts.start()] + " " + work[m_ts.end() :]
        else:
            m_code = re.search(r"(?<!\d)(\d{6})(?!\d)", work)
            if m_code:
                symbol = m_code.group(1)
                work = work[: m_code.start()] + " " + work[m_code.end() :]

        # 2. 提取成本价
        cost_price = None
        m_cost = re.search(r"成本[:：=]?\s*(\d+(?:\.\d+)?)", work)
        if m_cost:
            cost_price = float(m_cost.group(1))
            work = work[: m_cost.start()] + " " + work[m_cost.end() :]

        # 3. 提取止盈目标价
        take_profit_price = None
        m_tp = re.search(r"(?:止盈|目标)[:：=]?\s*(\d+(?:\.\d+)?)", work)
        if m_tp:
            take_profit_price = float(m_tp.group(1))
            work = work[: m_tp.start()] + " " + work[m_tp.end() :]

        # 4. 提取止损防守价
        stop_loss_price = None
        m_sl = re.search(r"(?:止损|防守)[:：=]?\s*(\d+(?:\.\d+)?)", work)
        if m_sl:
            stop_loss_price = float(m_sl.group(1))
            work = work[: m_sl.start()] + " " + work[m_sl.end() :]

        # 5. 提取仓位（校验合理范围：成/成仓 <= 10，% <= 100）
        position = None
        for m_pos in re.finditer(r"(?<!\d)(\d+(?:\.\d+)?)\s*(成仓|成|%)", work):
            val = float(m_pos.group(1))
            unit = m_pos.group(2)
            if (unit in ("成", "成仓") and val <= 10.0) or (unit == "%" and val <= 100.0):
                position = f"{m_pos.group(1)}{unit}"
                work = work[: m_pos.start()] + " " + work[m_pos.end() :]
                break

        cleaned = re.sub(r"\s+", " ", work).strip()
        entries.append(
            {
                "raw": line,
                "ts_code": ts_code,
                "symbol": symbol,
                "cost_price": cost_price,
                "position": position,
                "take_profit_price": take_profit_price,
                "stop_loss_price": stop_loss_price,
                "cleaned": cleaned,
            }
        )
    return entries


def _fmt_price_token(val: Any) -> str:
    f = float(val)
    if f.is_integer():
        return str(int(f))
    return f"{f:.2f}".rstrip("0").rstrip(".")


def save_watchlist_entries(items: list[dict[str, Any]], path: Path = WATCHLIST_PATH) -> None:
    """将结构化自选股列表写回 watchlist.md，保留顶部注释说明头"""
    header_lines: list[str] = []
    if path.exists():
        raw_text = path.read_text(encoding="utf-8")
        in_comment = False
        for line in raw_text.splitlines():
            s = line.strip()
            if "<!--" in s:
                in_comment = True
            if in_comment or not s or s.startswith("#") or s.startswith(">") or s.startswith("---"):
                header_lines.append(line)
                if "-->" in s:
                    in_comment = False
            else:
                break
    header = "\n".join(header_lines).strip()
    if not header:
        header = DEFAULT_WATCHLIST_HEADER.strip()

    body_lines: list[str] = []
    for item in items:
        name = str(item.get("name") or "").strip()
        symbol = str(item.get("symbol") or "").strip()
        ts_code = str(item.get("ts_code") or "").strip()
        code_part = symbol or ts_code
        parts: list[str] = []
        if name:
            parts.append(name)
        if code_part:
            parts.append(code_part)
        if item.get("cost_price") not in (None, ""):
            parts.append(f"成本{_fmt_price_token(item['cost_price'])}")
        if item.get("position"):
            parts.append(str(item["position"]).strip().replace(" ", ""))
        if item.get("take_profit_price") not in (None, ""):
            parts.append(f"止盈{_fmt_price_token(item['take_profit_price'])}")
        if item.get("stop_loss_price") not in (None, ""):
            parts.append(f"止损{_fmt_price_token(item['stop_loss_price'])}")
        note = str(item.get("user_note") or item.get("note") or "").strip()
        if note:
            parts.append(note)
        if parts:
            body_lines.append(" ".join(parts))

    content = header + "\n\n" + ("\n".join(body_lines) + "\n" if body_lines else "")
    atomic_write_text(path, content, encoding="utf-8")


_CACHE_LOCK = threading.Lock()
_TRADE_CAL_CACHE: dict[str, tuple[tuple[bool, int, int], dict[str, Any] | None]] = {}
_DAY_SUMMARY_CACHE: dict[
    tuple[str, str, str, str],
    tuple[tuple[tuple[bool, int, int], ...], dict[str, Any]],
] = {}


def _file_sig(path: Path) -> tuple[bool, int, int]:
    try:
        st = path.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, 0, 0)


def _load_trade_cal_cached() -> dict[str, Any] | None:
    cal_path = CACHE_DIR / "trade_cal.json"
    key = str(cal_path)
    sig = _file_sig(cal_path)
    with _CACHE_LOCK:
        cached = _TRADE_CAL_CACHE.get(key)
        if cached and cached[0] == sig:
            return cached[1]
    obj = _load_json_safe(cal_path) if sig[0] else None
    with _CACHE_LOCK:
        _TRADE_CAL_CACHE[key] = (sig, obj)
    return obj


def _load_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def has_full_market_analysis(ana_obj: dict[str, Any] | None) -> bool:
    """判断 _analysis.json 是否包含全市场主线/指数/要闻复盘（区别于仅含自选股 AI 点评）"""
    if not isinstance(ana_obj, dict) or not ana_obj:
        return False
    return bool(
        str(ana_obj.get("market_headline") or "").strip()
        or ana_obj.get("major_news")
        or ana_obj.get("index_forecasts")
    )


def has_watchlist_ai(ana_obj: dict[str, Any] | None) -> bool:
    """判断 _analysis.json 是否已包含自选股 AI 点评"""
    if not isinstance(ana_obj, dict):
        return False
    wc = ana_obj.get("watchlist_comments")
    return isinstance(wc, list) and len(wc) > 0


DEFAULT_AUTO_SYNC_CONFIG: dict[str, Any] = {
    "enabled": True,
    "ai_mode": "full",
    "interval_minutes": 15,
    "after_close_hour": 16,
    "after_close_minute": 15,
    "max_days": 20,
}


def load_auto_sync_config() -> dict[str, Any]:
    """读取 config.json 中的 auto_sync 配置，缺省时自动启用盘后静默补齐"""
    cfg = dict(DEFAULT_AUTO_SYNC_CONFIG)
    root = _load_json_safe(CONFIG_PATH) or {}
    raw = root.get("auto_sync")
    if isinstance(raw, dict):
        if "enabled" in raw:
            cfg["enabled"] = bool(raw["enabled"])
        if raw.get("ai_mode") in ("full", "watchlist", "none"):
            cfg["ai_mode"] = raw["ai_mode"]
        for k, lo, hi, default_v in (
            ("interval_minutes", 5, 180, 15),
            ("after_close_hour", 15, 23, 16),
            ("after_close_minute", 0, 59, 15),
            ("max_days", 1, 60, 20),
        ):
            if raw.get(k) is not None:
                try:
                    cfg[k] = max(lo, min(hi, int(raw[k])))
                except Exception:
                    cfg[k] = default_v
    return cfg


def save_auto_sync_config(patch: dict[str, Any]) -> dict[str, Any]:
    """原子更新 config.json 中的 auto_sync 配置段，保留其他密钥与设置"""
    with FileRunLock("save_auto_sync_config", lock_path=CONFIG_LOCK_PATH):
        root = _load_json_safe(CONFIG_PATH) or {}
        current = load_auto_sync_config()
        if "enabled" in patch and patch["enabled"] is not None:
            current["enabled"] = bool(patch["enabled"])
        if patch.get("ai_mode") in ("full", "watchlist", "none"):
            current["ai_mode"] = patch["ai_mode"]
        for k, lo, hi in (
            ("interval_minutes", 5, 180),
            ("after_close_hour", 15, 23),
            ("after_close_minute", 0, 59),
            ("max_days", 1, 60),
        ):
            if patch.get(k) is not None:
                try:
                    current[k] = max(lo, min(hi, int(patch[k])))
                except Exception:
                    pass
        root["auto_sync"] = current
        atomic_write_json(CONFIG_PATH, root)
    return load_auto_sync_config()


def check_data_integrity(
    max_days: int = 20,
    after_close_hour: int | None = None,
    after_close_minute: int | None = None,
) -> dict[str, Any]:
    """
    检查最近 max_days 个已收盘交易日的数据、分析与报告完整性。
    今天若早于盘后触发时间（默认读取 auto_sync 配置的 after_close_hour:after_close_minute），不把今天标红缺失。
    """
    now = datetime.datetime.now()
    today_str = now.strftime("%Y%m%d")
    today_iso = now.strftime("%Y-%m-%d")
    if after_close_hour is None or after_close_minute is None:
        sync_cfg = load_auto_sync_config()
        close_h = int(sync_cfg.get("after_close_hour") if after_close_hour is None else after_close_hour)
        close_m = int(sync_cfg.get("after_close_minute") if after_close_minute is None else after_close_minute)
    else:
        close_h = int(after_close_hour)
        close_m = int(after_close_minute)
    after_close = (now.hour, now.minute) >= (close_h, close_m)

    cal_cache = _load_trade_cal_cached()
    open_dates_iso: list[str] = []
    if cal_cache and isinstance(cal_cache.get("rows"), list):
        for r in cal_cache["rows"]:
            d = str(r.get("cal_date", ""))
            if int(r.get("is_open", 0)) == 1 and len(d) == 8:
                if d < today_str or (d == today_str and after_close):
                    open_dates_iso.append(f"{d[:4]}-{d[4:6]}-{d[6:8]}")
        open_dates_iso = sorted(set(open_dates_iso), reverse=True)[:max_days]

    existing_dates = set()
    if DATA_DIR.exists():
        for p in DATA_DIR.glob("????-??-??.json"):
            existing_dates.add(p.stem)
    if REPORTS_DIR.exists():
        for p in REPORTS_DIR.glob("????-??-??.html"):
            existing_dates.add(p.stem)

    all_dates = sorted(existing_dates | set(open_dates_iso), reverse=True)
    recent_set = set(open_dates_iso) if open_dates_iso else set(all_dates[:max_days])

    items: list[dict[str, Any]] = []
    missing_dates: list[str] = []
    data_only_dates: list[str] = []
    degraded_dates: list[str] = []

    for d_iso in all_dates:
        data_path = DATA_DIR / f"{d_iso}.json"
        ana_path = DATA_DIR / f"{d_iso}_analysis.json"
        html_path = REPORTS_DIR / f"{d_iso}.html"
        note_path = NOTES_DIR / f"{d_iso}.md"

        cache_key = (str(data_path), str(ana_path), str(html_path), str(note_path))
        sig_tuple = (_file_sig(data_path), _file_sig(ana_path), _file_sig(html_path), _file_sig(note_path))
        with _CACHE_LOCK:
            cached = _DAY_SUMMARY_CACHE.get(cache_key)
            summary = cached[1] if (cached and cached[0] == sig_tuple) else None

        if summary is None:
            has_data = sig_tuple[0][0]
            ana_obj = _load_json_safe(ana_path) if sig_tuple[1][0] else None
            has_analysis = has_full_market_analysis(ana_obj)
            has_wl_ai = has_watchlist_ai(ana_obj)
            has_html = sig_tuple[2][0]
            has_note = False
            if sig_tuple[3][0] and sig_tuple[3][2] > 0:
                try:
                    has_note = bool(note_path.read_text(encoding="utf-8").strip())
                except Exception:
                    has_note = False

            data_obj = _load_json_safe(data_path) if has_data else None
            is_non_trading = data_obj is not None and data_obj.get("is_trading_day") is False
            dq = (data_obj or {}).get("data_quality") or {}
            dq_status = dq.get("status", "ok")
            mb = (data_obj or {}).get("market_breadth") or {}
            wl = (data_obj or {}).get("watchlist") or []
            alert_cnt = sum(
                1
                for w in wl
                if w.get("alert_status") in ("take_profit_hit", "stop_loss_hit", "near_take_profit", "near_stop_loss")
            )
            summary = {
                "is_non_trading": is_non_trading,
                "has_data": has_data,
                "has_analysis": has_analysis,
                "has_wl_ai": has_wl_ai,
                "has_html": has_html,
                "has_note": has_note,
                "headline": (ana_obj or {}).get("market_headline", ""),
                "sentiment_phase": (ana_obj or {}).get("sentiment_phase", ""),
                "total_amount_yi": mb.get("total_amount_yi"),
                "median_pct_chg": mb.get("median_pct_chg"),
                "up_count": mb.get("up_count"),
                "down_count": mb.get("down_count"),
                "dq_status": dq_status,
                "alert_cnt": alert_cnt,
            }
            with _CACHE_LOCK:
                if len(_DAY_SUMMARY_CACHE) > 400:
                    _DAY_SUMMARY_CACHE.clear()
                _DAY_SUMMARY_CACHE[cache_key] = (sig_tuple, summary)

        if summary["is_non_trading"]:
            continue

        has_data = summary["has_data"]
        has_analysis = summary["has_analysis"]
        has_wl_ai = summary["has_wl_ai"]
        has_html = summary["has_html"]
        has_note = summary["has_note"]
        dq_status = summary["dq_status"]

        if has_data and has_analysis and has_html:
            status = "complete"
        elif has_data and not has_analysis:
            status = "data_only"
            if d_iso in recent_set:
                data_only_dates.append(d_iso)
        elif has_data and has_analysis and not has_html:
            status = "missing_report"
            missing_dates.append(d_iso)
        else:
            status = "missing_all"
            if d_iso in recent_set:
                missing_dates.append(d_iso)

        if dq_status == "degraded":
            degraded_dates.append(d_iso)

        items.append(
            {
                "date": d_iso,
                "status": status,
                "has_data": has_data,
                "has_analysis": has_analysis,
                "has_watchlist_ai": has_wl_ai,
                "has_html": has_html,
                "has_note": has_note,
                "headline": summary["headline"],
                "sentiment_phase": summary["sentiment_phase"],
                "total_amount_yi": summary["total_amount_yi"],
                "median_pct_chg": summary["median_pct_chg"],
                "up_count": summary["up_count"],
                "down_count": summary["down_count"],
                "data_quality_status": dq_status,
                "alert_count": summary["alert_cnt"],
            }
        )

    return {
        "today_iso": today_iso,
        "after_close": after_close,
        "items": items,
        "missing_dates": missing_dates,
        "data_only_dates": data_only_dates,
        "degraded_dates": degraded_dates,
    }


def build_ai_review_prompt(date_iso: str) -> str:
    """生成自包含的 AI 复盘提示词，用于补充 YYYY-MM-DD_analysis.json"""
    date_dt = datetime.datetime.strptime(date_iso, "%Y-%m-%d")
    date_cn = f"{date_dt.year}年{date_dt.month}月{date_dt.day}日"
    data_file = (DATA_DIR / f"{date_iso}.json").as_posix()
    analysis_file = (DATA_DIR / f"{date_iso}_analysis.json").as_posix()
    render_script = (BASE_DIR / "render_report.py").as_posix()
    return (
        f"请基于已拉取的精确行情数据，为 {date_cn}（{date_iso}）生成 A 股市场每日复盘分析，全程使用简体中文输出。\n\n"
        f"1. 读取精确数据文件：{data_file}\n"
        f"   - 重点关注 `market_breadth`（含 `median_pct_chg` 全市场涨跌幅中位数）、`sentiment`、`sentiment_series_20d`（近 20 日情绪周期轨迹）、"
        f"`theme_heatmap_10d`（近 10 日题材轮动热力图）、`indices`、`concepts_top10`、`concepts_mtd_top15`、`moneyflow_top5/bottom5`、`watchlist`（含 `main_net_flow_wan`/`main_net_flow_5d_wan`/`ma_alignment`/`pos_20d_pct`/`alpha_vs_median_pct`/`lhb`/`alert_status` 止盈止损状态/`upcoming_floats`）及 `data_quality`。\n"
        f"   - 严禁编造或篡改任何行情数字；若 `data_quality.warnings` 非空，须在分析中如实说明。\n"
        f"2. 结合联网搜索（关键词务必带上“{date_cn}”）补充当日宏观政策、领涨主线催化、自选股重要公告与次日重大财经日历。\n"
        f"3. 将结构化复盘写入：{analysis_file}（UTF-8 编码），严格包含字段：\n"
        f"   - `market_headline`、`sentiment_phase`、`prev_prediction_review`\n"
        f"   - `major_news`（6-8 条，含 category/impact/title/summary/market_impact）\n"
        f"   - `index_forecasts`（6 大核心指数，含 name/stance/comment）\n"
        f"   - `monthly_top3_themes`（3 个对象，含 name/tag/logic/strategy）\n"
        f"   - `potential_stocks`（5 只分层潜力股：2 只短线情绪高弹性 + 3 只机构趋势中军，精确保留 close/pct_chg/amount_yi/total_mv_yi/pe_ttm/turnover_rate，含 logic/technical_analysis/trend_prob(up/sideways/down 三个整数且之和严格等于 100)/trend_note；不输出操作建议与风险提示）\n"
        f"   - `watchlist_comments`（必须逐只覆盖 `watchlist` 中所有已匹配股票，每只含 symbol/name/status_tag/support_level/resistance_level/technical_analysis/trend_prob(up/sideways/down 三个整数且之和严格等于 100)/trend_note；严禁输出操作建议或风险提示）\n"
        f"   - `tomorrow_events`（次日重点关注事件数组）\n"
        f"4. 写完后运行命令重新渲染并同步工作台：\n"
        f"   python {render_script} --date {date_iso}\n"
        f"5. 完成后在对话中输出精炼核心复盘摘要（含每只自选股的技术分析与预期走势概率）并提示在「A股全天候工作台」查看，无需附带静态 HTML/Markdown 文件链接。\n"
    )


def get_recommended_workbench_tab(now: datetime.datetime | None = None) -> dict[str, Any]:
    """
    根据当前北京时间与交易日历，判断全天候工作台应默认打开「盘中盯盘」还是「盘后复盘」。
    交易日 09:15–15:30 推荐进入 intraday，其余时间进入 review。
    """
    now = now or datetime.datetime.now()
    today_str = now.strftime("%Y%m%d")
    cal_cache = _load_trade_cal_cached()

    is_trading_day = now.weekday() < 5
    if cal_cache and isinstance(cal_cache.get("rows"), list):
        for r in cal_cache["rows"]:
            if str(r.get("cal_date")) == today_str:
                is_trading_day = int(r.get("is_open", 0)) == 1
                break

    mins = now.hour * 60 + now.minute
    is_intraday_window = is_trading_day and (9 * 60 + 15 <= mins <= 15 * 60 + 30)

    if not is_trading_day:
        session_label = "非交易日/休市"
    elif is_intraday_window:
        session_label = "盘中交易时段"
    else:
        session_label = "盘后复盘时段"

    return {
        "is_trading_day": is_trading_day,
        "is_intraday_window": is_intraday_window,
        "recommended_tab": "intraday" if is_intraday_window else "review",
        "session_label": session_label,
        "now": now.strftime("%Y-%m-%d %H:%M:%S"),
    }


def sync_watchlist_symbol(
    action: str,
    symbol: str,
    name: str = "",
    path: Path = WATCHLIST_PATH,
) -> dict[str, Any]:
    """
    供盘中盯盘页面增删自选股时增量同步回 watchlist.md，
    完整保留原有条目的成本价、仓位、止盈/止损预警价与备注。
    """
    code = str(symbol or "").strip()
    if not re.match(r"^\d{6}$", code):
        raise ValueError(f"无效的 6 位股票代码: {symbol}")
    if action not in ("add", "remove"):
        raise ValueError(f"不支持的同步动作: {action}")

    stock_cache = _load_json_safe(CACHE_DIR / "stock_basic.json") or {}
    rows = stock_cache.get("rows") or []
    by_sym = {str(r.get("symbol")): r for r in rows}
    by_name = {str(r.get("name")): r for r in rows}

    with FileRunLock(f"sync_watchlist:{action}:{code}", lock_path=WATCHLIST_LOCK_PATH):
        entries = parse_watchlist_entries(path)
        items: list[dict[str, Any]] = []
        found = False

        for e in entries:
            e_sym = e.get("symbol")
            cleaned = e.get("cleaned", "")
            tok = cleaned.split()[0] if cleaned else ""
            info = by_sym.get(e_sym) if e_sym else by_name.get(tok)
            if not info and not e_sym:
                for nm, inf in by_name.items():
                    if nm in cleaned:
                        info = inf
                        break
            item_name = (info or {}).get("name") or tok
            item_sym = (info or {}).get("symbol") or e_sym or ""
            item_ts = (info or {}).get("ts_code") or e.get("ts_code") or ""
            note = cleaned.replace(item_name, "").replace(item_sym, "").replace(item_ts, "").strip()

            if item_sym == code:
                found = True
                if action == "remove":
                    continue

            items.append(
                {
                    "name": item_name,
                    "symbol": item_sym,
                    "ts_code": item_ts,
                    "cost_price": e.get("cost_price"),
                    "position": e.get("position"),
                    "take_profit_price": e.get("take_profit_price"),
                    "stop_loss_price": e.get("stop_loss_price"),
                    "user_note": note,
                }
            )

        if action == "add" and not found:
            info = by_sym.get(code) or {}
            items.insert(
                0,
                {
                    "name": (name or info.get("name") or "").strip(),
                    "symbol": code,
                    "ts_code": info.get("ts_code") or "",
                    "cost_price": None,
                    "position": None,
                    "take_profit_price": None,
                    "stop_loss_price": None,
                    "user_note": "",
                },
            )

        save_watchlist_entries(items, path)
    return {"ok": True, "action": action, "symbol": code, "count": len(items)}
