#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股市场每日复盘工作台 - FastAPI 本地后端服务
仅监听 127.0.0.1，为独立桌面容器（desktop_app.pyw）提供数据 API、任务补跑与实时日志流。
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import datetime
import hmac
import html as html_lib
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from common import (
    BASE_DIR,
    CACHE_DIR,
    DATA_DIR,
    DC_INDEX_CACHE_DIR,
    INTRADAY_DIR,
    MARKET_DAY_CACHE_DIR,
    NOTES_DIR,
    WATCHLIST_LOCK_PATH,
    WATCHLIST_PATH,
    WEB_DIR,
    FileRunLock,
    _load_trade_cal_cached,
    atomic_write_text,
    build_ai_review_prompt,
    check_data_integrity,
    get_recommended_workbench_tab,
    has_full_market_analysis,
    has_watchlist_ai,
    load_auto_sync_config,
    parse_watchlist_entries,
    save_auto_sync_config,
    save_watchlist_entries,
    sync_watchlist_symbol,
)
from review_analytics import (
    INTRADAY_DB_PATH,
    build_weekly_review,
    compute_ai_prediction_backtest,
    compute_portfolio_summary,
    load_intraday_t0_bridge,
)
from watchlist_ai import (
    generate_watchlist_comments,
    get_ai_engine_status,
    save_ai_config,
)
from ai_review import generate_full_review
import render_report

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}
# 需要作为 HTML 文档加载的页面路由（禁止被图片/脚本/iframe 以外的嵌入方式加载）
_PAGE_ROUTES = ("/", "/review")


def _referer_origin(request: Request) -> str:
    ref = (request.headers.get("referer") or "").strip()
    if not ref:
        return ""
    parts = urllib.parse.urlsplit(ref)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    return f"{parts.scheme}://{parts.netloc.lower()}"


def _browser_embed_block_reason(request: Request, path: str) -> str | None:
    """拦截外部网页对本地服务的被动访问。

    图片 / iframe / no-cors 请求不携带 Origin 头，仅靠 Origin 校验拦不住，
    这里依据浏览器发送的 Sec-Fetch-* 头判断；非浏览器客户端不带这些头，直接放行。
    """
    site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    dest = (request.headers.get("sec-fetch-dest") or "").strip().lower()
    if not site and not dest:
        return None
    if site == "cross-site":
        # 允许用户主动点击链接打开页面；允许本机其他本地端口页面以 iframe 嵌入
        if dest == "document":
            return None
        if dest == "iframe" and _LOCAL_ORIGIN_RE.match(_referer_origin(request)):
            return None
        return "禁止跨站嵌入访问本地服务"
    if path in _PAGE_ROUTES and dest not in ("", "document", "iframe"):
        return "页面仅允许作为文档加载"
    return None


class _ApiOnlyCors(CORSMiddleware):
    """仅对 /api/ 路径输出 CORS 响应头。

    HTML 页面（meta 中含本地令牌）绝不跨域可读，否则本机任意端口上的网页
    都能先 GET / 读走令牌、再携带令牌调用全部本地 API。
    """

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not str(scope.get("path") or "").startswith("/api/"):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


class _SafeGZipMiddleware(GZipMiddleware):
    """跳过 SSE /stream 响应，避免 gzip 缓冲实时日志流"""

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and str(scope.get("path") or "").endswith("/stream"):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


def _extract_host_name(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.split(":", 1)[0]


def _inject_token_meta(html_path: Path, token: str) -> HTMLResponse:
    text = html_path.read_text(encoding="utf-8")
    meta = f'<meta name="ashare-token" content="{html_lib.escape(token, quote=True)}" />'
    if "</head>" in text:
        text = text.replace("</head>", f"  {meta}\n</head>", 1)
    else:
        text = meta + "\n" + text
    return HTMLResponse(content=text, headers={"Cache-Control": "no-store"})

JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}
ACTIVE_SYNC_JOB_ID: str | None = None
ACTIVE_TASK_JOB_ID: str | None = None
_NOTES_LOCK = threading.Lock()

_SERVER_CACHE_LOCK = threading.Lock()
_STOCK_BASIC_CACHE: dict[str, tuple[tuple[bool, int, int], dict[str, Any]]] = {}
_AI_BACKTEST_CACHE: dict[tuple[str, str], tuple[tuple[Any, ...], dict[str, Any]]] = {}
_SEARCH_DAY_CACHE: dict[
    tuple[str, str, str],
    tuple[tuple[tuple[bool, int, int], ...], list[tuple[str, dict[str, Any]]]],
] = {}


def _file_sig(path: Path) -> tuple[bool, int, int]:
    try:
        st = path.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, 0, 0)


_AI_REVIEW_LOCK = threading.Lock()
_AI_REVIEW_DATES: set[str] = set()
_WEEKLY_AI_LOCK = threading.Lock()
_WEEKLY_AI_DATES: set[str] = set()


def _job_touches_ai_review(job: dict[str, Any], date_iso: str) -> bool:
    """判断一个运行中的后台任务是否会对指定日期执行 AI 复盘"""
    if job.get("status") != "running":
        return False
    mode = job.get("mode")
    if mode == "ai_only":
        return job.get("date_iso") == date_iso
    if job.get("ai_mode") == "none" or mode == "render_only":
        return False
    if mode == "sync_missing":
        # 批量补齐任务可能包含仅需渲染的日期，只有会执行 AI 的日期才算冲突
        ai_dates = job.get("ai_dates")
        if ai_dates is None:
            ai_dates = job.get("dates") or []
        return date_iso in ai_dates
    return job.get("date_iso") == date_iso


def _claim_ai_review(date_iso: str) -> None:
    """同一日期同一时刻只允许一个进程内 AI 复盘请求，且不与后台任务撞车（重复请求返回 409）"""
    with _AI_REVIEW_LOCK:
        if date_iso in _AI_REVIEW_DATES:
            raise HTTPException(status_code=409, detail="该日期的 AI 复盘正在进行中，请等待完成")
        with JOBS_LOCK:
            for active_id in (ACTIVE_SYNC_JOB_ID, ACTIVE_TASK_JOB_ID):
                job = JOBS.get(active_id) if active_id else None
                if job and _job_touches_ai_review(job, date_iso):
                    raise HTTPException(status_code=409, detail="后台任务正在处理该日期，请等待其完成后再试")
        _AI_REVIEW_DATES.add(date_iso)


def _release_ai_review(date_iso: str) -> None:
    with _AI_REVIEW_LOCK:
        _AI_REVIEW_DATES.discard(date_iso)


def _prune_jobs(max_finished: int = 50) -> None:
    """在 JOBS_LOCK 持有期间调用：清理超出上限的已完成任务，防止长期运行内存增长"""
    finished_ids = [
        jid for jid, j in JOBS.items()
        if jid not in (ACTIVE_SYNC_JOB_ID, ACTIVE_TASK_JOB_ID) and j.get("status") in ("done", "error")
    ]
    if len(finished_ids) > max_finished:
        for old_id in finished_ids[: len(finished_ids) - max_finished]:
            JOBS.pop(old_id, None)


def _resolve_step_timeout(cmd: list[str]) -> float:
    """根据子进程脚本类型计算超时秒数（支持环境变量覆盖）"""
    joined = " ".join(cmd)
    if "--backfill-days" in cmd:
        default_s = 600.0
        env_key = "ASHARE_FETCH_BACKFILL_TIMEOUT_SEC"
    elif "fetch_data.py" in joined:
        default_s = 240.0
        env_key = "ASHARE_FETCH_TIMEOUT_SEC"
    elif "ai_review.py" in joined or "watchlist_ai.py" in joined:
        default_s = 240.0
        env_key = "ASHARE_AI_STEP_TIMEOUT_SEC"
    elif "render_report.py" in joined:
        default_s = 120.0
        env_key = "ASHARE_RENDER_TIMEOUT_SEC"
    else:
        default_s = 240.0
        env_key = "ASHARE_STEP_TIMEOUT_SEC"
    try:
        return max(10.0, float(os.environ.get(env_key, default_s)))
    except Exception:
        return default_s


def _run_subprocess_with_timeout(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_sec: float,
    append_log: Callable[[str], None],
) -> int:
    """执行子进程并流式读取日志，超时后强制终止进程"""
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creation_flags,
        env=env,
    )

    def _drain_stdout() -> None:
        if proc.stdout is None:
            return
        try:
            for raw in proc.stdout:
                append_log(raw.rstrip("\r\n"))
        except Exception:
            pass

    reader = threading.Thread(target=_drain_stdout, daemon=True)
    reader.start()
    try:
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            append_log(f"TIMEOUT: 命令超过 {int(timeout_sec)}s，已强制终止: {' '.join(cmd)}")
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
            reader.join(timeout=2.0)
            raise TimeoutError(f"命令超时（>{int(timeout_sec)}s）: {' '.join(cmd)}")
        reader.join(timeout=2.0)
        return int(rc)
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass


def _validate_date(date_iso: str) -> str:
    if not DATE_RE.match(date_iso):
        raise HTTPException(status_code=400, detail="日期格式必须为 YYYY-MM-DD")
    return date_iso


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


_HIST_CHART_CACHE: dict[tuple[str, str], tuple[tuple[tuple[str, int, int], ...], Any]] = {}


def _files_sig(files: list[Path]) -> tuple[tuple[str, int, int], ...]:
    sig: list[tuple[str, int, int]] = []
    for p in files:
        try:
            st = p.stat()
            sig.append((p.stem, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
    return tuple(sig)


def _enrich_historical_charts(date_iso: str, data: dict[str, Any]) -> dict[str, Any]:
    """若历史 JSON 缺少情绪周期或热力图，尝试从 cache/ 截至该日动态拼装（带 mtime 缓存）"""
    date_compact = date_iso.replace("-", "")
    if not data.get("sentiment_series_20d") and MARKET_DAY_CACHE_DIR.exists():
        files = sorted(p for p in MARKET_DAY_CACHE_DIR.glob("????????.json") if p.stem <= date_compact)[-20:]
        sig = _files_sig(files)
        cache_key = ("sentiment", date_compact)
        with _SERVER_CACHE_LOCK:
            cached = _HIST_CHART_CACHE.get(cache_key)
        if cached and cached[0] == sig:
            series = cached[1]
        else:
            series = []
            for p in files:
                obj = _read_json(p)
                if obj:
                    series.append(obj)
            with _SERVER_CACHE_LOCK:
                if len(_HIST_CHART_CACHE) >= 64:
                    _HIST_CHART_CACHE.clear()
                _HIST_CHART_CACHE[cache_key] = (sig, series)
        if series:
            data["sentiment_series_20d"] = series

    if not data.get("theme_heatmap_10d") and DC_INDEX_CACHE_DIR.exists():
        files = sorted(p for p in DC_INDEX_CACHE_DIR.glob("????????.json") if p.stem <= date_compact)[-10:]
        if files:
            sig = _files_sig(files)
            cache_key = ("heatmap", date_compact)
            with _SERVER_CACHE_LOCK:
                cached = _HIST_CHART_CACHE.get(cache_key)
            if cached and cached[0] == sig:
                data["theme_heatmap_10d"] = cached[1]
            else:
                open_10d = [p.stem for p in files]
                day_map: dict[str, dict[str, Any]] = {}
                tracker: dict[str, dict[str, Any]] = {}
                for p in files:
                    d = p.stem
                    c_list = _read_json(p) or []
                    day_map[d] = {c["ts_code"]: c for c in c_list}
                    top20 = {c["ts_code"] for c in c_list[:20]}
                    for c in c_list:
                        code = c["ts_code"]
                        rec = tracker.setdefault(
                            code,
                            {"ts_code": code, "name": c["name"], "compound": 1.0, "hits_10d": 0, "today_pct": None},
                        )
                        pct = float(c.get("pct_change") or 0)
                        rec["compound"] *= 1.0 + pct / 100.0
                        if code in top20:
                            rec["hits_10d"] += 1
                        if d == open_10d[-1]:
                            rec["today_pct"] = round(pct, 2)
                ranked = sorted(tracker.values(), key=lambda x: (x["hits_10d"] * 2.5 + (x["compound"] - 1.0) * 100.0), reverse=True)[:15]
                ranked.sort(key=lambda x: (x["compound"] - 1.0), reverse=True)
                heatmap = {
                    "dates": [f"{d[4:6]}-{d[6:8]}" for d in open_10d],
                    "full_dates": [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in open_10d],
                    "themes": [
                        {
                            "ts_code": r["ts_code"],
                            "name": r["name"],
                            "hits_10d": r["hits_10d"],
                            "cum_10d_pct": round((r["compound"] - 1.0) * 100.0, 2),
                            "today_pct": r["today_pct"],
                            "values": [
                                round(float(day_map[d][r["ts_code"]]["pct_change"]), 2)
                                if r["ts_code"] in day_map[d] and day_map[d][r["ts_code"]].get("pct_change") is not None
                                else None
                                for d in open_10d
                            ],
                        }
                        for r in ranked
                    ],
                }
                with _SERVER_CACHE_LOCK:
                    if len(_HIST_CHART_CACHE) >= 64:
                        _HIST_CHART_CACHE.clear()
                    _HIST_CHART_CACHE[cache_key] = (sig, heatmap)
                data["theme_heatmap_10d"] = heatmap
    return data


class WatchlistItemIn(BaseModel):
    name: str = ""
    symbol: str = ""
    ts_code: str = ""
    cost_price: float | None = None
    position: str | None = None
    take_profit_price: float | None = None
    stop_loss_price: float | None = None
    user_note: str = ""


class WatchlistUpdateIn(BaseModel):
    items: list[WatchlistItemIn]


class NoteUpdateIn(BaseModel):
    content: str


class NoteAppendIn(BaseModel):
    content: str
    section_title: str = "盘中盯盘快照"


class WatchlistSyncCodeIn(BaseModel):
    action: str  # "add" | "remove"
    symbol: str
    name: str = ""


class TaskRunIn(BaseModel):
    date: str | None = None
    mode: str = "fetch_and_render"  # fetch_and_render | backfill_20d | render_only | ai_only
    force: bool = False
    ai_mode: str | None = None  # full | watchlist | none
    run_watchlist_ai: bool | None = None


class FullAiReviewIn(BaseModel):
    provider: str | None = None


class SyncMissingIn(BaseModel):
    include_missing_data: bool = True
    include_missing_ai: bool = True
    include_missing_report: bool = True
    ai_mode: str = "full"  # full | watchlist | none
    max_days: int = 20
    backfill_20d_cache: bool = True


class AutoSyncConfigIn(BaseModel):
    enabled: bool | None = None
    ai_mode: str | None = None
    interval_minutes: int | None = None
    after_close_hour: int | None = None
    after_close_minute: int | None = None
    max_days: int | None = None


class AiConfigUpdateIn(BaseModel):
    provider: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str | None = None
    gemini_base_url: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    timeout_sec: int | None = None
    clear_gemini_key: bool = False
    clear_openai_key: bool = False


class WatchlistAiRunIn(BaseModel):
    symbols: list[str] | None = None
    provider: str | None = None


class IntradayProcessManager:
    """按需托管盘中盯盘后端（8787），盘后时段不启动，关窗时自动停止"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._port: int = 8787
        self._managed: bool = False
        self._shared_token: str = ""

    def set_shared_token(self, token: str) -> None:
        self._shared_token = token or ""

    def is_available(self) -> bool:
        return (INTRADAY_DIR / "app" / "main.py").exists()

    def _is_port_open(self, port: int, timeout: float = 0.12) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                return True
        except Exception:
            return False

    def is_online(self, port: int | None = None) -> bool:
        p = port or self._port
        if not self._is_port_open(p):
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/channels/status", timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _pick_port(self, preferred: int = 8787) -> int:
        for port in [preferred] + list(range(8788, 8820)):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        return preferred

    def ensure_started(self) -> dict[str, Any]:
        already_starting = False
        with self._lock:
            if self.is_online(self._port):
                return {
                    "ok": True,
                    "port": self._port,
                    "url": f"http://127.0.0.1:{self._port}",
                    "managed": self._managed,
                    "already_running": True,
                }
            if not self.is_available():
                raise RuntimeError(f"未找到盘中工作台目录: {INTRADAY_DIR}")

            if self._proc is not None and self._proc.poll() is None:
                port = self._port
                proc = self._proc
                already_starting = True
            else:
                port = self._pick_port(8787)
                self._port = port
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                if self._shared_token:
                    env["ASHARE_LOCAL_TOKEN"] = self._shared_token
                proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                    cwd=str(INTRADAY_DIR),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                    env=env,
                )
                self._proc = proc
                self._managed = True

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self.is_online(port):
                return {
                    "ok": True,
                    "port": port,
                    "url": f"http://127.0.0.1:{port}",
                    "managed": True,
                    "already_running": already_starting,
                }
            if proc.poll() is not None:
                with self._lock:
                    if self._proc is proc:
                        self._proc = None
                        self._managed = False
                raise RuntimeError(f"盘中工作台后端启动失败（退出码 {proc.returncode}）")
            time.sleep(0.25)

        if not already_starting:
            with self._lock:
                if self._proc is proc and self._managed and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=3.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    self._proc = None
                    self._managed = False
        raise RuntimeError("盘中工作台后端启动超时（15s）")

    def status(self) -> dict[str, Any]:
        online = self.is_online(self._port)
        return {
            "intraday_exists": self.is_available(),
            "intraday_online": online,
            "intraday_port": self._port if online else None,
            "intraday_managed": self._managed,
        }

    def shutdown_if_managed(self) -> None:
        """停止本壳拉起的盘中 FastAPI（8787）"""
        with self._lock:
            if self._managed and self._proc and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
            self._managed = False


intraday_mgr = IntradayProcessManager()


def _resolve_ai_mode(ai_mode: str | None, run_watchlist_ai: bool | None) -> str:
    if ai_mode in ("full", "watchlist", "none"):
        return ai_mode
    if run_watchlist_ai is False:
        return "none"
    return "full"


def _run_job_thread(
    job_id: str,
    date_iso: str,
    mode: str,
    force: bool,
    ai_mode: str = "full",
) -> None:
    global ACTIVE_TASK_JOB_ID
    date_compact = date_iso.replace("-", "")
    py = sys.executable
    cmds: list[list[str]] = []

    if mode in ("fetch_and_render", "backfill_20d"):
        fetch_cmd = [py, str(BASE_DIR / "fetch_data.py"), "--date", date_compact]
        if mode == "backfill_20d":
            fetch_cmd += ["--backfill-days", "20"]
        if force:
            fetch_cmd.append("--force")
        cmds.append(fetch_cmd)
        if ai_mode == "full":
            cmds.append([py, str(BASE_DIR / "ai_review.py"), "--date", date_iso, "--mode", "full", "--no-render"])
        elif ai_mode == "watchlist":
            cmds.append([py, str(BASE_DIR / "watchlist_ai.py"), "--date", date_iso, "--no-render"])
    elif mode == "ai_only":
        cmds.append([py, str(BASE_DIR / "ai_review.py"), "--date", date_iso, "--mode", "full", "--no-render"])

    if mode in ("fetch_and_render", "backfill_20d", "render_only", "ai_only"):
        cmds.append([py, str(BASE_DIR / "render_report.py"), "--date", date_iso, "--no-open"])

    def append_log(line: str) -> None:
        _append_job_log(job_id, line)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        for cmd in cmds:
            append_log(f"$ {' '.join(cmd)}")
            rc = _run_subprocess_with_timeout(
                cmd,
                cwd=str(BASE_DIR),
                env=env,
                timeout_sec=_resolve_step_timeout(cmd),
                append_log=append_log,
            )
            if rc != 0:
                raise RuntimeError(f"命令退出码 {rc}: {' '.join(cmd)}")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            JOBS[job_id]["finished_mono"] = time.monotonic()
    except Exception as exc:
        append_log(f"ERROR: {exc}")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            JOBS[job_id]["finished_mono"] = time.monotonic()
    finally:
        with JOBS_LOCK:
            if ACTIVE_TASK_JOB_ID == job_id:
                ACTIVE_TASK_JOB_ID = None


def _build_sync_missing_plan(
    body: SyncMissingIn,
    after_close_hour: int = 16,
    after_close_minute: int = 15,
) -> list[dict[str, Any]]:
    """扫描最近 N 个交易日并按升序生成一键补齐队列"""
    info = check_data_integrity(
        body.max_days,
        after_close_hour=after_close_hour,
        after_close_minute=after_close_minute,
    )
    plan: list[dict[str, Any]] = []
    seen_dates: set[str] = set()

    for it in info.get("items") or []:
        d = it.get("date")
        st = it.get("status")
        if not d:
            continue
        action = None
        if st == "missing_all" and body.include_missing_data:
            action = "fetch_ai_render"
        elif st == "data_only" and body.include_missing_ai:
            action = "ai_render"
        elif st == "missing_report" and body.include_missing_report:
            action = "render_only"
        if action:
            plan.append({"date": d, "status": st, "action": action})
            seen_dates.add(d)

    now = datetime.datetime.now()
    today_iso = now.strftime("%Y-%m-%d")
    today_compact = now.strftime("%Y%m%d")
    today_is_open = now.weekday() < 5
    cal_cache = _load_trade_cal_cached()
    if cal_cache and isinstance(cal_cache.get("rows"), list):
        for r in cal_cache["rows"]:
            if isinstance(r, dict) and str(r.get("cal_date") or "") == today_compact:
                today_is_open = int(r.get("is_open", 0)) == 1
                break
    if (
        body.include_missing_data
        and today_is_open
        and (now.hour, now.minute) >= (after_close_hour, after_close_minute)
        and today_iso not in seen_dates
        and not (DATA_DIR / f"{today_iso}.json").exists()
    ):
        plan.append({"date": today_iso, "status": "missing_all", "action": "fetch_ai_render"})

    plan.sort(key=lambda x: x["date"])
    return plan


_MAX_JOB_LOGS = 2000


def _append_job_log(job_id: str, line: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        logs = job["logs"]
        logs.append(line)
        overflow = len(logs) - _MAX_JOB_LOGS
        if overflow > 0:
            del logs[:overflow]
            job["log_dropped"] = int(job.get("log_dropped") or 0) + overflow


def _run_batch_sync_thread(
    job_id: str,
    plan_items: list[dict[str, Any]],
    ai_mode: str,
    backfill_20d_cache: bool,
) -> None:
    global ACTIVE_SYNC_JOB_ID
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    def append_log(line: str) -> None:
        _append_job_log(job_id, line)

    def set_progress(idx: int, d_iso: str, phase: str, ok_c: int, fail_c: int) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["progress"] = {
                "current": idx,
                "total": len(plan_items),
                "current_date": d_iso,
                "phase": phase,
                "ok_count": ok_c,
                "fail_count": fail_c,
            }

    total = len(plan_items)
    ok_cnt = 0
    fail_cnt = 0
    failed_dates: list[str] = []
    did_backfill = False

    try:
        for idx, item in enumerate(plan_items, 1):
            d_iso = item["date"]
            d_compact = d_iso.replace("-", "")
            action = item["action"]
            append_log(f"=== [{idx}/{total}] {d_iso} ({action}) ===")

            steps: list[tuple[str, list[str]]] = []
            render_cmd = [py, str(BASE_DIR / "render_report.py"), "--date", d_iso, "--no-open"]
            if total > 1:
                render_cmd.append("--skip-archive")
            if action == "fetch_ai_render":
                fetch_cmd = [py, str(BASE_DIR / "fetch_data.py"), "--date", d_compact]
                if backfill_20d_cache and not did_backfill:
                    fetch_cmd += ["--backfill-days", "20"]
                    did_backfill = True
                steps.append(("拉取行情", fetch_cmd))
                if ai_mode == "full":
                    steps.append(("云端AI复盘", [py, str(BASE_DIR / "ai_review.py"), "--date", d_iso, "--mode", "full", "--no-render"]))
                elif ai_mode == "watchlist":
                    steps.append(("自选AI点评", [py, str(BASE_DIR / "watchlist_ai.py"), "--date", d_iso, "--no-render"]))
                steps.append(("渲染报告", render_cmd))
            elif action == "ai_render":
                if ai_mode == "full":
                    steps.append(("云端AI复盘", [py, str(BASE_DIR / "ai_review.py"), "--date", d_iso, "--mode", "full", "--no-render"]))
                elif ai_mode == "watchlist":
                    steps.append(("自选AI点评", [py, str(BASE_DIR / "watchlist_ai.py"), "--date", d_iso, "--no-render"]))
                steps.append(("渲染报告", render_cmd))
            elif action == "render_only":
                steps.append(("渲染报告", render_cmd))

            day_ok = True
            for phase_label, cmd in steps:
                set_progress(idx, d_iso, phase_label, ok_cnt, fail_cnt)
                append_log(f"$ {' '.join(cmd)}")
                try:
                    rc = _run_subprocess_with_timeout(
                        cmd,
                        cwd=str(BASE_DIR),
                        env=env,
                        timeout_sec=_resolve_step_timeout(cmd),
                        append_log=append_log,
                    )
                except TimeoutError as exc:
                    day_ok = False
                    append_log(f"WARN: {d_iso} {exc}，继续处理后续日期")
                    break
                if rc != 0:
                    day_ok = False
                    append_log(f"WARN: {d_iso} 命令退出码 {rc}，继续处理后续日期")
                    break
            if day_ok:
                ok_cnt += 1
                with JOBS_LOCK:
                    JOBS[job_id]["completed_dates"].append(d_iso)
            else:
                fail_cnt += 1
                failed_dates.append(d_iso)
                with JOBS_LOCK:
                    JOBS[job_id].setdefault("failed_dates", []).append(d_iso)
            set_progress(idx, d_iso, "完成" if day_ok else "失败", ok_cnt, fail_cnt)

        if total > 1 and ok_cnt > 0:
            try:
                render_report.rebuild_archive_index()
            except Exception as exc:
                append_log(f"WARN: rebuild_archive_index failed: {exc}")
        append_log(f"=== 批量补齐完成：成功 {ok_cnt} 天，失败 {fail_cnt} 天 ===")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error" if (ok_cnt == 0 and fail_cnt > 0) else "done"
            if ok_cnt == 0 and fail_cnt > 0:
                JOBS[job_id]["error"] = f"全部 {fail_cnt} 天处理失败"
            elif failed_dates:
                JOBS[job_id]["error"] = f"部分日期处理失败（{len(failed_dates)} 天）：{', '.join(failed_dates)}"
            JOBS[job_id]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            JOBS[job_id]["finished_mono"] = time.monotonic()
    except Exception as exc:
        append_log(f"ERROR: {exc}")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            JOBS[job_id]["finished_mono"] = time.monotonic()
    finally:
        with JOBS_LOCK:
            if ACTIVE_SYNC_JOB_ID == job_id:
                ACTIVE_SYNC_JOB_ID = None


def _start_sync_missing_job(
    req: SyncMissingIn,
    trigger: str = "manual",
    after_close_hour: int = 16,
    after_close_minute: int = 15,
) -> dict[str, Any]:
    """统一去重启动批量补齐任务，防止自动巡检与手动触发撞车"""
    global ACTIVE_SYNC_JOB_ID
    ai_mode = _resolve_ai_mode(req.ai_mode, None)

    with JOBS_LOCK:
        if ACTIVE_SYNC_JOB_ID and ACTIVE_SYNC_JOB_ID in JOBS:
            existing = JOBS[ACTIVE_SYNC_JOB_ID]
            if existing.get("status") == "running":
                return {
                    "job_id": ACTIVE_SYNC_JOB_ID,
                    "status": "running",
                    "already_running": True,
                    "total": (existing.get("progress") or {}).get("total", len(existing.get("dates") or [])),
                    "dates": list(existing.get("dates") or []),
                }
        if ACTIVE_TASK_JOB_ID and ACTIVE_TASK_JOB_ID in JOBS:
            existing_t = JOBS[ACTIVE_TASK_JOB_ID]
            if existing_t.get("status") == "running":
                return {
                    "job_id": ACTIVE_TASK_JOB_ID,
                    "status": "running",
                    "already_running": True,
                    "total": 1,
                    "dates": [existing_t.get("date_iso")] if existing_t.get("date_iso") else [],
                }

    plan = _build_sync_missing_plan(req, after_close_hour=after_close_hour, after_close_minute=after_close_minute)
    if not plan:
        return {
            "job_id": None,
            "status": "up_to_date",
            "already_running": False,
            "total": 0,
            "dates": [],
            "message": "最近交易日的数据、AI 复盘与报告均已完整，无需补充。",
        }

    job_id = uuid.uuid4().hex[:10]
    dates_list = [x["date"] for x in plan]
    ai_dates = [x["date"] for x in plan if x["action"] != "render_only"]
    with _AI_REVIEW_LOCK:
        with JOBS_LOCK:
            if ACTIVE_SYNC_JOB_ID and ACTIVE_SYNC_JOB_ID in JOBS and JOBS[ACTIVE_SYNC_JOB_ID].get("status") == "running":
                existing = JOBS[ACTIVE_SYNC_JOB_ID]
                return {
                    "job_id": ACTIVE_SYNC_JOB_ID,
                    "status": "running",
                    "already_running": True,
                    "total": (existing.get("progress") or {}).get("total", len(existing.get("dates") or [])),
                    "dates": list(existing.get("dates") or []),
                }
            if ACTIVE_TASK_JOB_ID and ACTIVE_TASK_JOB_ID in JOBS:
                existing_t = JOBS[ACTIVE_TASK_JOB_ID]
                if existing_t.get("status") == "running":
                    return {
                        "job_id": ACTIVE_TASK_JOB_ID,
                        "status": "running",
                        "already_running": True,
                        "total": 1,
                        "dates": [existing_t.get("date_iso")] if existing_t.get("date_iso") else [],
                    }
            if ai_mode != "none":
                conflict_dates = sorted(_AI_REVIEW_DATES.intersection(ai_dates))
                if conflict_dates:
                    msg = f"AI 复盘正在处理 {', '.join(conflict_dates)}，请等待完成后再试"
                    if trigger == "manual":
                        raise HTTPException(status_code=409, detail=msg)
                    return {
                        "job_id": None,
                        "status": "busy",
                        "already_running": False,
                        "total": 0,
                        "dates": conflict_dates,
                        "message": f"AI 复盘正在处理 {', '.join(conflict_dates)}，暂缓补齐",
                    }
            _prune_jobs()
            ACTIVE_SYNC_JOB_ID = job_id
            JOBS[job_id] = {
                "job_id": job_id,
                "date_iso": plan[-1]["date"],
                "mode": "sync_missing",
                "ai_mode": ai_mode,
                "ai_dates": ai_dates,
                "trigger": trigger,
                "dates": dates_list,
                "completed_dates": [],
                "failed_dates": [],
                "log_dropped": 0,
                "progress": {
                    "current": 0,
                    "total": len(plan),
                    "current_date": plan[0]["date"],
                    "phase": "准备中",
                    "ok_count": 0,
                    "fail_count": 0,
                },
                "status": "running",
                "logs": [f"[{'自动巡检' if trigger == 'auto' else '手动一键'}] 待补齐日期共 {len(plan)} 天：{', '.join(dates_list)}"],
                "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "finished_at": None,
                "error": None,
            }
    t = threading.Thread(
        target=_run_batch_sync_thread,
        args=(job_id, plan, ai_mode, req.backfill_20d_cache),
        daemon=True,
    )
    t.start()
    return {
        "job_id": job_id,
        "status": "running",
        "already_running": False,
        "total": len(plan),
        "dates": dates_list,
    }


class AutoSyncScheduler:
    """工作台后台静默巡检与自动补齐调度器"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_check_at: str | None = None
        self.last_result: str = "尚未检查"
        self._last_fail_ts: float = 0.0
        self._last_fail_job_id: str | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(target=self._loop, name="AutoSyncScheduler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def trigger_now(self) -> None:
        self._wake_event.set()

    def _loop(self) -> None:
        # 启动后稍等 2 秒让窗口和接口先就绪
        if self._stop_event.wait(2.0):
            return
        while not self._stop_event.is_set():
            cfg = load_auto_sync_config()
            if cfg.get("enabled", True):
                try:
                    self.run_once(trigger="auto")
                except Exception as exc:
                    self.last_result = f"巡检异常: {exc}"
            else:
                self.last_result = "自动补齐已关闭"

            wait_sec = max(5, int(cfg.get("interval_minutes") or 15)) * 60
            woken = self._wake_event.wait(timeout=wait_sec)
            if woken:
                self._wake_event.clear()

    def run_once(self, trigger: str = "auto") -> dict[str, Any]:
        cfg = load_auto_sync_config()
        self.last_check_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not cfg.get("enabled", True) and trigger == "auto":
            self.last_result = "自动补齐已关闭"
            return {"status": "disabled"}

        with JOBS_LOCK:
            if ACTIVE_SYNC_JOB_ID and ACTIVE_SYNC_JOB_ID in JOBS and JOBS[ACTIVE_SYNC_JOB_ID].get("status") == "running":
                self.last_result = "后台补齐任务运行中"
                return {"status": "running", "job_id": ACTIVE_SYNC_JOB_ID, "already_running": True}
            # 检查最近一次失败冷却（10 分钟，从任务实际结束时间起算）
            if self._last_fail_job_id and self._last_fail_job_id in JOBS:
                last_job = JOBS[self._last_fail_job_id]
                if last_job.get("status") == "error":
                    end_mono = last_job.get("finished_mono")
                    if end_mono is None:
                        end_mono = self._last_fail_ts
                    if time.monotonic() - float(end_mono) < 600.0:
                        self.last_result = "上次补齐失败，冷却中（10分钟后重试）"
                        return {"status": "cooldown"}

        req = SyncMissingIn(
            ai_mode=str(cfg.get("ai_mode") or "full"),
            max_days=int(cfg.get("max_days") or 20),
        )
        res = _start_sync_missing_job(
            req,
            trigger=trigger,
            after_close_hour=int(16 if cfg.get("after_close_hour") is None else cfg.get("after_close_hour")),
            after_close_minute=int(15 if cfg.get("after_close_minute") is None else cfg.get("after_close_minute")),
        )
        if res.get("status") == "up_to_date":
            self.last_result = "已完整，无需补齐"
        elif res.get("status") == "busy":
            self.last_result = res.get("message") or "AI 复盘进行中，暂缓补齐"
        elif res.get("already_running"):
            self.last_result = "后台补齐任务运行中"
        else:
            self.last_result = f"已自动启动补齐 {res.get('total', 0)} 天"
            self._last_fail_job_id = res.get("job_id")
            self._last_fail_ts = 0.0
        return res

    def status(self) -> dict[str, Any]:
        cfg = load_auto_sync_config()
        active_job = None
        active_id = None
        with JOBS_LOCK:
            if ACTIVE_SYNC_JOB_ID and ACTIVE_SYNC_JOB_ID in JOBS:
                j = JOBS[ACTIVE_SYNC_JOB_ID]
                if j.get("status") == "running":
                    active_id = ACTIVE_SYNC_JOB_ID
                    active_job = {
                        "progress": dict(j.get("progress") or {}),
                        "completed_dates": list(j.get("completed_dates") or []),
                        "dates": list(j.get("dates") or []),
                        "trigger": j.get("trigger", "manual"),
                    }
        return {
            **cfg,
            "running": active_job is not None,
            "active_job_id": active_id,
            "progress": (active_job or {}).get("progress"),
            "completed_dates": (active_job or {}).get("completed_dates", []),
            "dates": (active_job or {}).get("dates", []),
            "trigger": (active_job or {}).get("trigger"),
            "last_check_at": self.last_check_at,
            "last_result": self.last_result,
        }


auto_sync_mgr = AutoSyncScheduler()


def create_app(
    on_focus: Callable[..., None] | None = None,
    enable_auto_sync: bool = False,
    api_token: str | None = None,
) -> FastAPI:
    app = FastAPI(title="A股全天候工作台 API", version="2.1.0")
    token = (api_token or os.environ.get("ASHARE_LOCAL_TOKEN") or "").strip() or secrets.token_urlsafe(24)
    app.state.api_token = token
    app.state.on_focus = on_focus
    intraday_mgr.set_shared_token(token)
    if enable_auto_sync and os.environ.get("ASHARE_DISABLE_AUTO_SYNC") != "1":
        auto_sync_mgr.start()

    @app.middleware("http")
    async def _local_security_middleware(request: Request, call_next):
        host = _extract_host_name(request.headers.get("host", ""))
        if host and host not in _ALLOWED_HOSTS:
            return JSONResponse({"detail": "禁止访问非本地 Host"}, status_code=403)
        origin = (request.headers.get("origin") or "").strip()
        if origin and not _LOCAL_ORIGIN_RE.match(origin):
            return JSONResponse({"detail": "禁止非本地 Origin 跨域请求"}, status_code=403)

        path = request.url.path
        block_reason = _browser_embed_block_reason(request, path)
        if block_reason:
            return JSONResponse({"detail": block_reason}, status_code=403)

        if request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
            provided = (request.headers.get("x-local-token") or "").strip()
            if not provided and path.endswith("/stream"):
                provided = (request.query_params.get("token") or "").strip()
            expected = str(app.state.api_token)
            # compare_digest 比较 str 时遇到非 ASCII 字符会抛 TypeError，统一按字节比较
            if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
                return JSONResponse({"detail": "无效的本地访问令牌"}, status_code=403)
        response = await call_next(request)
        if path.startswith("/static/") and "cache-control" not in response.headers:
            if path.startswith("/static/vendor/"):
                response.headers["Cache-Control"] = "public, max-age=86400"
            elif path.endswith((".js", ".css")):
                response.headers["Cache-Control"] = "no-cache"
            else:
                response.headers["Cache-Control"] = "public, max-age=86400"
        return response

    app.add_middleware(_SafeGZipMiddleware, minimum_size=1024)
    app.add_middleware(
        _ApiOnlyCors,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Local-Token"],
    )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index():
        shell = WEB_DIR / "shell.html"
        if shell.exists():
            return _inject_token_meta(shell, app.state.api_token)
        idx = WEB_DIR / "index.html"
        if not idx.exists():
            return JSONResponse({"error": "web/index.html 未找到"}, status_code=404)
        return _inject_token_meta(idx, app.state.api_token)

    @app.get("/review")
    def review_page():
        idx = WEB_DIR / "index.html"
        if not idx.exists():
            return JSONResponse({"error": "web/index.html 未找到"}, status_code=404)
        return _inject_token_meta(idx, app.state.api_token)

    @app.get("/api/workbench/status")
    def workbench_status():
        tab_info = get_recommended_workbench_tab()
        return {**tab_info, **intraday_mgr.status()}

    @app.post("/api/workbench/intraday/ensure")
    def ensure_intraday():
        try:
            return intraday_mgr.ensure_started()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.get("/api/health")
    def health():
        return {"ok": True, "pid": os.getpid(), "base_dir": str(BASE_DIR)}

    @app.get("/api/dates")
    def list_dates():
        return check_data_integrity(20)

    @app.get("/api/report/{date_iso}")
    def get_report(date_iso: str):
        _validate_date(date_iso)
        data_path = DATA_DIR / f"{date_iso}.json"
        ana_path = DATA_DIR / f"{date_iso}_analysis.json"
        note_path = NOTES_DIR / f"{date_iso}.md"

        data_obj = _read_json(data_path)
        ana_obj = _read_json(ana_path)
        if data_obj and data_obj.get("is_trading_day", True):
            data_obj = _enrich_historical_charts(date_iso, data_obj)

        note_txt = note_path.read_text(encoding="utf-8") if note_path.exists() else ""
        portfolio_summary = compute_portfolio_summary((data_obj or {}).get("watchlist") or [])
        intraday_t0 = load_intraday_t0_bridge(date_iso, db_path=INTRADAY_DB_PATH, days=30)
        bt_key = (str(DATA_DIR), date_iso)
        bt_files = (
            [p for p in sorted(DATA_DIR.glob("????-??-??.json")) if p.stem <= date_iso][-50:]
            + [p for p in sorted(DATA_DIR.glob("????-??-??_analysis.json")) if p.stem[:10] <= date_iso][-50:]
            if DATA_DIR.exists()
            else []
        )
        bt_sig = _files_sig(bt_files) + (_file_sig(CACHE_DIR / "trade_cal.json"),)
        with _SERVER_CACHE_LOCK:
            cached_bt = _AI_BACKTEST_CACHE.get(bt_key)
            ai_backtest = copy.deepcopy(cached_bt[1]) if (cached_bt and cached_bt[0] == bt_sig) else None
        if ai_backtest is None:
            ai_backtest = compute_ai_prediction_backtest(date_iso, DATA_DIR, lookback_days=30)
            with _SERVER_CACHE_LOCK:
                if len(_AI_BACKTEST_CACHE) >= 64:
                    _AI_BACKTEST_CACHE.clear()
                _AI_BACKTEST_CACHE[bt_key] = (bt_sig, copy.deepcopy(ai_backtest))
        return {
            "date_iso": date_iso,
            "has_data": data_obj is not None,
            "has_analysis": has_full_market_analysis(ana_obj),
            "has_watchlist_ai": has_watchlist_ai(ana_obj),
            "data": data_obj,
            "analysis": ana_obj,
            "portfolio_summary": portfolio_summary,
            "intraday_t0": intraday_t0,
            "ai_backtest": ai_backtest,
            "note": note_txt,
            "ai_prompt": build_ai_review_prompt(date_iso),
        }

    @app.get("/api/review/weekly")
    def get_weekly_review(
        date_iso: str | None = Query(None, description="锚点日期 YYYY-MM-DD，默认最新已存交易日"),
        use_llm: bool = Query(False, description="是否调用云端/本地 LLM 提炼周度总结"),
        provider: str | None = Query(None),
    ):
        if date_iso:
            anchor = _validate_date(date_iso)
        else:
            files = sorted(DATA_DIR.glob("????-??-??.json"), reverse=True) if DATA_DIR.exists() else []
            anchor = ""
            for fp in files:
                d_obj = _read_json(fp)
                if isinstance(d_obj, dict) and d_obj.get("is_trading_day") is not False:
                    anchor = fp.stem
                    break
            if not anchor:
                anchor = files[0].stem if files else datetime.date.today().isoformat()
        if use_llm:
            with _WEEKLY_AI_LOCK:
                if anchor in _WEEKLY_AI_DATES:
                    raise HTTPException(status_code=409, detail="该周期的 AI 周报提炼正在进行中，请等待完成")
                _WEEKLY_AI_DATES.add(anchor)
            try:
                return build_weekly_review(
                    anchor_date_iso=anchor,
                    data_dir=DATA_DIR,
                    notes_dir=NOTES_DIR,
                    intraday_db_path=INTRADAY_DB_PATH,
                    use_llm=True,
                    provider_override=provider,
                )
            finally:
                with _WEEKLY_AI_LOCK:
                    _WEEKLY_AI_DATES.discard(anchor)
        return build_weekly_review(
            anchor_date_iso=anchor,
            data_dir=DATA_DIR,
            notes_dir=NOTES_DIR,
            intraday_db_path=INTRADAY_DB_PATH,
            use_llm=False,
            provider_override=provider,
        )

    def _get_search_day_entries(dp: Path, d_iso: str) -> list[tuple[str, dict[str, Any]]]:
        ana_p = DATA_DIR / f"{d_iso}_analysis.json"
        note_p = NOTES_DIR / f"{d_iso}.md"
        cache_key = (str(dp), str(ana_p), str(note_p))
        sig = (_file_sig(dp), _file_sig(ana_p), _file_sig(note_p))
        with _SERVER_CACHE_LOCK:
            cached = _SEARCH_DAY_CACHE.get(cache_key)
            if cached and cached[0] == sig:
                return cached[1]

        ana_obj = _read_json(ana_p) or {}
        data_obj = _read_json(dp) or {}
        note_txt = note_p.read_text(encoding="utf-8") if sig[2][0] else ""
        entries: list[tuple[str, dict[str, Any]]] = []

        hl = ana_obj.get("market_headline", "")
        if hl:
            entries.append((hl.lower(), {"date": d_iso, "source": "市场定调", "title": hl, "snippet": hl}))

        for n in ana_obj.get("major_news", []):
            blob = f"{n.get('title', '')} {n.get('summary', '')} {n.get('market_impact', '')}".lower()
            entries.append((blob, {"date": d_iso, "source": "财经要闻", "title": n.get("title", ""), "snippet": (n.get("summary") or "")[:90]}))

        for t in ana_obj.get("monthly_top3_themes", []):
            blob = f"{t.get('name', '')} {t.get('logic', '')} {t.get('strategy', '')}".lower()
            entries.append((blob, {"date": d_iso, "source": "核心主线", "title": t.get("name", ""), "snippet": (t.get("logic") or "")[:90]}))

        for s in ana_obj.get("potential_stocks", []):
            blob = f"{s.get('name', '')} {s.get('symbol', '')} {s.get('logic', '')} {s.get('technical_analysis', '')} {s.get('trend_note', '')}".lower()
            entries.append((blob, {"date": d_iso, "source": "潜力精选", "title": f"{s.get('name')} ({s.get('symbol')})", "snippet": (s.get("technical_analysis") or s.get("logic") or "")[:90]}))

        for wc in ana_obj.get("watchlist_comments", []):
            blob = " ".join(
                str(wc.get(k) or "")
                for k in ("name", "symbol", "status_tag", "technical_analysis", "trend_note", "technical_view", "capital_view", "comment")
            ).lower()
            nm = wc.get("name") or wc.get("symbol") or ""
            tag = wc.get("status_tag") or ""
            entries.append((
                blob,
                {
                    "date": d_iso,
                    "source": "自选点评",
                    "title": f"{nm} ({wc.get('symbol', '')}) · {tag}".strip(" ·"),
                    "snippet": (wc.get("technical_analysis") or wc.get("comment") or wc.get("technical_view") or "")[:90],
                },
            ))

        for c in data_obj.get("concepts_top10", []):
            blob = f"{c.get('name', '')} {c.get('leading', '')}".lower()
            entries.append((blob, {"date": d_iso, "source": "概念前10", "title": f"{c.get('name')} ({c.get('pct_change')}%)", "snippet": f"领涨：{c.get('leading', '-')}"}))

        if note_txt:
            entries.append((note_txt.lower(), {"date": d_iso, "source": "复盘日记", "title": f"{d_iso} 日记", "snippet": note_txt.strip()[:90]}))

        with _SERVER_CACHE_LOCK:
            if len(_SEARCH_DAY_CACHE) > 400:
                _SEARCH_DAY_CACHE.clear()
            _SEARCH_DAY_CACHE[cache_key] = (sig, entries)
        return entries

    def _get_stock_basic_index() -> dict[str, Any]:
        sb_path = CACHE_DIR / "stock_basic.json"
        key = str(sb_path)
        sig = _file_sig(sb_path)
        with _SERVER_CACHE_LOCK:
            cached = _STOCK_BASIC_CACHE.get(key)
            if cached and cached[0] == sig:
                return cached[1]
        cache = _read_json(sb_path) or {}
        rows = cache.get("rows") or []
        idx = {
            "rows": rows,
            "by_sym": {r.get("symbol"): r for r in rows},
            "by_name": {r.get("name"): r for r in rows},
            "search_rows": [
                (
                    str(r.get("symbol", "")).lower(),
                    str(r.get("name", "")).lower(),
                    str(r.get("industry", "")).lower(),
                    r,
                )
                for r in rows
            ],
        }
        with _SERVER_CACHE_LOCK:
            _STOCK_BASIC_CACHE[key] = (sig, idx)
        return idx

    @app.get("/api/search")
    def search_reports(q: str = Query(..., min_length=1)):
        kw = q.strip().lower()
        results: list[dict[str, Any]] = []
        if not DATA_DIR.exists():
            return {"query": q, "results": results}

        data_files = sorted(DATA_DIR.glob("????-??-??.json"), reverse=True)
        for dp in data_files:
            d_iso = dp.stem
            for blob, item in _get_search_day_entries(dp, d_iso):
                if kw in blob:
                    results.append(item)
                    if len(results) >= 40:
                        return {"query": q, "results": results[:40]}

        return {"query": q, "results": results[:40]}

    @app.get("/api/stocks/search")
    def search_stocks(q: str = Query(..., min_length=1)):
        kw = q.strip().lower()
        idx = _get_stock_basic_index()
        matched = []
        for sym, name, ind, r in idx["search_rows"]:
            if sym.startswith(kw) or kw in name or kw in ind:
                matched.append(r)
                if len(matched) >= 15:
                    break
        return {"items": matched}

    @app.get("/api/watchlist")
    def get_watchlist():
        entries = parse_watchlist_entries(WATCHLIST_PATH)
        idx = _get_stock_basic_index()
        by_sym = idx["by_sym"]
        by_name = idx["by_name"]

        latest_data = None
        latest_date = None
        if DATA_DIR.exists():
            for p in sorted(DATA_DIR.glob("????-??-??.json"), reverse=True):
                obj = _read_json(p)
                if obj and obj.get("is_trading_day", True):
                    latest_data = obj
                    latest_date = p.stem
                    break

        latest_wl_map = {
            w.get("symbol"): w
            for w in (latest_data or {}).get("watchlist", [])
            if w.get("matched") and w.get("symbol")
        }

        out = []
        for e in entries:
            sym = e.get("symbol")
            cleaned = e.get("cleaned", "")
            tok = cleaned.split()[0] if cleaned else ""
            info = by_sym.get(sym) if sym else by_name.get(tok)
            if not info and not sym:
                for nm, inf in by_name.items():
                    if nm in cleaned:
                        info = inf
                        break
            name = (info or {}).get("name") or tok
            sym_final = (info or {}).get("symbol") or sym or ""
            ts_code = (info or {}).get("ts_code") or e.get("ts_code") or ""
            note = cleaned.replace(name, "").replace(sym_final, "").replace(ts_code, "").strip()
            live = latest_wl_map.get(sym_final, {})

            out.append(
                {
                    "name": name,
                    "symbol": sym_final,
                    "ts_code": ts_code,
                    "industry": (info or {}).get("industry") or live.get("industry", ""),
                    "cost_price": e.get("cost_price"),
                    "position": e.get("position"),
                    "take_profit_price": e.get("take_profit_price"),
                    "stop_loss_price": e.get("stop_loss_price"),
                    "user_note": note,
                    "close": live.get("close"),
                    "pct_chg": live.get("pct_chg"),
                    "pnl_pct": live.get("pnl_pct"),
                    "alert_status": live.get("alert_status", "normal"),
                    "alert_message": live.get("alert_message", ""),
                }
            )
        return {"items": out, "latest_trade_date": latest_date}

    @app.put("/api/watchlist")
    def update_watchlist(body: WatchlistUpdateIn):
        items_dict = [item.model_dump() for item in body.items]
        with FileRunLock("save_watchlist", lock_path=WATCHLIST_LOCK_PATH):
            save_watchlist_entries(items_dict, WATCHLIST_PATH)
        return {"ok": True, "count": len(items_dict)}

    @app.post("/api/watchlist/sync-codes")
    def sync_watchlist_codes(body: WatchlistSyncCodeIn):
        try:
            return sync_watchlist_symbol(body.action, body.symbol, body.name, WATCHLIST_PATH)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/ai/status")
    def get_ai_status():
        return get_ai_engine_status(probe_local=True)

    @app.put("/api/ai/config")
    def update_ai_config(body: AiConfigUpdateIn):
        return save_ai_config(body.model_dump(exclude_none=True))

    @app.post("/api/ai/review/{date_iso}")
    def run_full_ai_review_api(date_iso: str, body: FullAiReviewIn | None = None):
        _validate_date(date_iso)
        _claim_ai_review(date_iso)
        req = body or FullAiReviewIn()
        try:
            return generate_full_review(
                date_iso=date_iso,
                provider_override=req.provider,
                rerender=True,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"AI 复盘失败: {exc}")
        finally:
            _release_ai_review(date_iso)

    @app.post("/api/watchlist/ai-review/{date_iso}")
    def run_watchlist_ai_review(date_iso: str, body: WatchlistAiRunIn | None = None):
        _validate_date(date_iso)
        _claim_ai_review(date_iso)
        req = body or WatchlistAiRunIn()
        try:
            return generate_watchlist_comments(
                date_iso=date_iso,
                symbols=req.symbols,
                provider_override=req.provider,
                rerender=True,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"自选股 AI 点评失败: {exc}")
        finally:
            _release_ai_review(date_iso)

    @app.get("/api/notes/{date_iso}")
    def get_note(date_iso: str):
        _validate_date(date_iso)
        p = NOTES_DIR / f"{date_iso}.md"
        return {"date_iso": date_iso, "content": p.read_text(encoding="utf-8") if p.exists() else ""}

    @app.put("/api/notes/{date_iso}")
    def save_note(date_iso: str, body: NoteUpdateIn):
        _validate_date(date_iso)
        p = NOTES_DIR / f"{date_iso}.md"
        with _NOTES_LOCK:
            atomic_write_text(p, body.content, encoding="utf-8")
        return {"ok": True, "date_iso": date_iso}

    @app.post("/api/notes/{date_iso}/append")
    def append_note(date_iso: str, body: NoteAppendIn):
        _validate_date(date_iso)
        p = NOTES_DIR / f"{date_iso}.md"
        with _NOTES_LOCK:
            existing = p.read_text(encoding="utf-8").rstrip() if p.exists() else ""
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            block = f"\n\n---\n<!-- {body.section_title} @ {ts} -->\n{body.content.strip()}\n"
            new_content = (existing + block).lstrip("\n")
            atomic_write_text(p, new_content, encoding="utf-8")
        return {"ok": True, "date_iso": date_iso, "content": new_content}

    @app.post("/api/tasks/run")
    def run_task(body: TaskRunIn):
        global ACTIVE_TASK_JOB_ID
        date_iso = body.date or datetime.datetime.now().strftime("%Y-%m-%d")
        _validate_date(date_iso)
        if body.mode not in ("fetch_and_render", "backfill_20d", "render_only", "ai_only"):
            raise HTTPException(status_code=400, detail="不支持的任务模式")

        ai_mode = _resolve_ai_mode(body.ai_mode, body.run_watchlist_ai)
        touches_ai = body.mode == "ai_only" or (body.mode != "render_only" and ai_mode != "none")
        job_id = uuid.uuid4().hex[:10]
        with _AI_REVIEW_LOCK:
            if touches_ai and date_iso in _AI_REVIEW_DATES:
                raise HTTPException(status_code=409, detail="该日期的 AI 复盘正在进行中，请等待其完成")
            with JOBS_LOCK:
                if ACTIVE_SYNC_JOB_ID and ACTIVE_SYNC_JOB_ID in JOBS and JOBS[ACTIVE_SYNC_JOB_ID].get("status") == "running":
                    raise HTTPException(status_code=409, detail="后台批量补齐任务正在运行中，请等待其完成")
                if ACTIVE_TASK_JOB_ID and ACTIVE_TASK_JOB_ID in JOBS:
                    running_job = JOBS[ACTIVE_TASK_JOB_ID]
                    if running_job.get("status") == "running":
                        same_params = (
                            running_job.get("date_iso") == date_iso
                            and running_job.get("mode") == body.mode
                            and bool(running_job.get("force")) == bool(body.force)
                            and running_job.get("ai_mode") == ai_mode
                        )
                        if same_params:
                            return {"job_id": ACTIVE_TASK_JOB_ID, "status": "running", "already_running": True}
                        raise HTTPException(status_code=409, detail="已有单日任务正在运行中，请等待其完成")
                _prune_jobs()
                ACTIVE_TASK_JOB_ID = job_id
                JOBS[job_id] = {
                    "job_id": job_id,
                    "date_iso": date_iso,
                    "mode": body.mode,
                    "force": bool(body.force),
                    "ai_mode": ai_mode,
                    "status": "running",
                    "logs": [],
                    "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                    "finished_at": None,
                    "finished_mono": None,
                    "error": None,
                }
        t = threading.Thread(
            target=_run_job_thread,
            args=(job_id, date_iso, body.mode, body.force, ai_mode),
            daemon=True,
        )
        t.start()
        return {"job_id": job_id, "status": "running", "already_running": False}

    @app.post("/api/tasks/sync-missing")
    def sync_missing_tasks(body: SyncMissingIn | None = None):
        req = body or SyncMissingIn()
        cfg = load_auto_sync_config()
        return _start_sync_missing_job(
            req,
            trigger="manual",
            after_close_hour=int(16 if cfg.get("after_close_hour") is None else cfg.get("after_close_hour")),
            after_close_minute=int(15 if cfg.get("after_close_minute") is None else cfg.get("after_close_minute")),
        )

    @app.get("/api/tasks/auto-sync/status")
    def get_auto_sync_status():
        return auto_sync_mgr.status()

    @app.put("/api/tasks/auto-sync/config")
    def update_auto_sync_config(body: AutoSyncConfigIn):
        saved = save_auto_sync_config(body.model_dump(exclude_none=True))
        if saved.get("enabled"):
            auto_sync_mgr.trigger_now()
        return auto_sync_mgr.status()

    @app.get("/api/tasks/{job_id}")
    def get_task(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="任务不存在")
            return copy.deepcopy(job)

    @app.get("/api/tasks/{job_id}/stream")
    async def stream_task(job_id: str):
        async def event_gen():
            idx = 0
            while True:
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                    if not job:
                        yield f"data: {json.dumps({'type': 'error', 'message': '任务不存在'}, ensure_ascii=False)}\n\n"
                        return
                    dropped = int(job.get("log_dropped") or 0)
                    raw_logs = job["logs"]
                    start_off = max(0, idx - dropped)
                    logs = raw_logs[start_off:]
                    idx = dropped + len(raw_logs)
                    status = job["status"]
                    err = job.get("error")

                for line in logs:
                    yield f"data: {json.dumps({'type': 'log', 'line': line}, ensure_ascii=False)}\n\n"

                if status in ("done", "error"):
                    yield f"data: {json.dumps({'type': 'status', 'status': status, 'error': err}, ensure_ascii=False)}\n\n"
                    return
                await asyncio.sleep(0.15)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.post("/api/focus")
    def focus_window(date: str = "", tab: str = "", stock: str = ""):
        cb = getattr(app.state, "on_focus", None)
        if callable(cb):
            try:
                cb(tab=tab, date=date, stock=stock)
            except TypeError:
                cb(date)
        return {"ok": True, "date": date, "tab": tab, "stock": stock}

    return app


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="A股全天候工作台后端服务")
    parser.add_argument("--sync-now", action="store_true", help="立即执行一次自动补齐后退出")
    args, _ = parser.parse_known_args()
    if args.sync_now:
        res = auto_sync_mgr.run_once(trigger="cli")
        jid = res.get("job_id")
        if jid:
            while True:
                with JOBS_LOCK:
                    st = JOBS.get(jid, {}).get("status")
                if st in ("done", "error"):
                    break
                time.sleep(0.5)
        print(json.dumps(res, ensure_ascii=False))
    else:
        try:
            uvicorn.run(create_app(enable_auto_sync=True), host="127.0.0.1", port=8765)
        finally:
            auto_sync_mgr.stop()
            intraday_mgr.shutdown_if_managed()
