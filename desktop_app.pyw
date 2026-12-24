#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股全天候工作台 - 独立原生桌面应用入口（pywebview + Edge WebView2 + 内嵌 FastAPI）
特性：
- 白天交易时段(09:15-15:30)默认进入「盘中实时盯盘」，盘后/晚间/休市默认进入「盘后深度复盘」
- 无黑框启动、单实例防多开、关闭窗口自动退出主服务及本壳拉起的盘中服务（保留 Laya 8790 常驻）
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import uvicorn
import webview

from common import ASSETS_DIR, DESKTOP_STATE_PATH, atomic_write_json
from server import auto_sync_mgr, create_app, intraday_mgr

_LOG_FH = None


def _ensure_stdio() -> None:
    """pythonw.exe 无控制台启动时 sys.stdout/stderr 为 None，重定向到日志文件避免 uvicorn 等库报 isatty 异常。"""
    global _LOG_FH
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        _LOG_FH = open(BASE_DIR / ".desktop_app.log", "a", encoding="utf-8", buffering=1)
    except Exception:
        _LOG_FH = open(os.devnull, "a", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _LOG_FH
    if sys.stderr is None:
        sys.stderr = _LOG_FH


def _find_free_port(preferred: int = 8765) -> int:
    for port in [preferred] + list(range(8766, 8820)):
        if port in (8787, 8790):
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _try_focus_existing(tab: str | None, date_iso: str | None, stock: str | None) -> bool:
    if not DESKTOP_STATE_PATH.exists():
        return False
    try:
        st = json.loads(DESKTOP_STATE_PATH.read_text(encoding="utf-8"))
        port = int(st.get("port") or 0)
        if port <= 0:
            return False
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.2) as r:
            if r.status != 200:
                return False
        q = urllib.parse.urlencode({k: v for k, v in [("tab", tab), ("date", date_iso), ("stock", stock)] if v})
        suffix = f"?{q}" if q else ""
        headers = {"X-Local-Token": str(st.get("token") or "")}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/focus{suffix}", data=b"", headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=2.0) as r2:
            return r2.status == 200
    except Exception:
        return False


def main():
    _ensure_stdio()
    parser = argparse.ArgumentParser(description="A股全天候工作台桌面应用")
    parser.add_argument("--tab", default=None, choices=["intraday", "review"], help="初始页签")
    parser.add_argument("--date", default=None, help="初始定位复盘日期 YYYY-MM-DD")
    parser.add_argument("--stock", default=None, help="初始定位盘中股票代码")
    args, _ = parser.parse_known_args()

    if _try_focus_existing(args.tab, args.date, args.stock):
        return

    port = _find_free_port(8765)
    window_ref: list[webview.Window] = []

    def on_focus(tab: str = "", date: str = "", stock: str = ""):
        if not window_ref:
            return
        win = window_ref[0]
        try:
            win.restore()
            win.show()
            payload = json.dumps({k: v for k, v in [("tab", tab), ("date", date), ("stock", stock)] if v})
            win.evaluate_js(f"window.shellFocus && window.shellFocus({payload});")
        except Exception:
            pass

    app = create_app(on_focus=on_focus, enable_auto_sync=True)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", use_colors=False)
    uv_server = uvicorn.Server(config)

    srv_thread = threading.Thread(target=uv_server.run, daemon=True)
    srv_thread.start()

    deadline = time.monotonic() + 8.0
    poll_sleep = 0.02
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.8) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(poll_sleep)
            poll_sleep = min(0.1, poll_sleep * 1.5)

    q = urllib.parse.urlencode({k: v for k, v in [("tab", args.tab), ("date", args.date), ("stock", args.stock)] if v})
    url = f"http://127.0.0.1:{port}/" + (f"?{q}" if q else "")

    atomic_write_json(
        DESKTOP_STATE_PATH,
        {"pid": os.getpid(), "port": port, "url": url, "token": app.state.api_token},
        indent=None,
        trailing_newline=False,
    )

    win = webview.create_window(
        title="A股全天候工作台",
        url=url,
        width=1480,
        height=940,
        min_size=(1100, 720),
        confirm_close=False,
        text_select=True,
        background_color="#070d19",
    )
    window_ref.append(win)

    def on_closed():
        auto_sync_mgr.stop()
        uv_server.should_exit = True
        intraday_mgr.shutdown_if_managed()
        try:
            DESKTOP_STATE_PATH.unlink(missing_ok=True)
        except Exception:
            pass

    win.events.closed += on_closed

    ico_path = ASSETS_DIR / "app.ico"
    icon_arg = str(ico_path) if ico_path.exists() else None
    try:
        webview.start(gui="edgechromium", icon=icon_arg)
    finally:
        on_closed()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        _ensure_stdio()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        sys.stderr.write(f"[{ts}] desktop_app crashed:\n{traceback.format_exc()}\n")
        sys.stderr.flush()
        sys.exit(1)
