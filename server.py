#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股市场每日复盘工作台 - FastAPI 本地后端服务
仅监听 127.0.0.1，为独立桌面容器（desktop_app.pyw）提供数据 API、任务补跑与实时日志流。
"""

from __future__ import annotations

import datetime
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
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
    WATCHLIST_PATH,
    WEB_DIR,
    FileRunLock,
    build_ai_review_prompt,
    check_data_integrity,
    get_recommended_workbench_tab,
    parse_watchlist_entries,
    save_watchlist_entries,
    sync_watchlist_symbol,
)

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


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


def _enrich_historical_charts(date_iso: str, data: dict[str, Any]) -> dict[str, Any]:
    """若历史 JSON 缺少情绪周期或热力图，尝试从 cache/ 截至该日动态拼装"""
    date_compact = date_iso.replace("-", "")
    if not data.get("sentiment_series_20d") and MARKET_DAY_CACHE_DIR.exists():
        files = sorted(p for p in MARKET_DAY_CACHE_DIR.glob("????????.json") if p.stem <= date_compact)[-20:]
        series = []
        for p in files:
            obj = _read_json(p)
            if obj:
                series.append(obj)
        if series:
            data["sentiment_series_20d"] = series

    if not data.get("theme_heatmap_10d") and DC_INDEX_CACHE_DIR.exists():
        files = sorted(p for p in DC_INDEX_CACHE_DIR.glob("????????.json") if p.stem <= date_compact)[-10:]
        if files:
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
            data["theme_heatmap_10d"] = {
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
    mode: str = "fetch_and_render"  # fetch_and_render | backfill_20d | render_only
    force: bool = False


class IntradayProcessManager:
    """按需托管盘中盯盘后端（a-share-workbench），盘后时段不启动以保持 0 显存占用，关窗不杀 Laya(8790)"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._port: int = 8787
        self._managed: bool = False

    def is_available(self) -> bool:
        return (INTRADAY_DIR / "app" / "main.py").exists()

    def is_online(self, port: int | None = None) -> bool:
        p = port or self._port
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{p}/api/channels/status", timeout=1.2) as resp:
                return resp.status == 200
        except Exception:
            return False

    def is_laya_online(self) -> bool:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8790/health", timeout=0.8) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _pick_port(self, preferred: int = 8787) -> int:
        for port in [preferred] + list(range(8788, 8820)):
            if port == 8790:
                continue
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    return port
        return preferred

    def ensure_started(self) -> dict[str, Any]:
        with self._lock:
            if self.is_online(self._port):
                return {
                    "ok": True,
                    "port": self._port,
                    "url": f"http://127.0.0.1:{self._port}",
                    "managed": self._managed,
                    "already_running": True,
                    "laya_online": self.is_laya_online(),
                }
            if not self.is_available():
                raise RuntimeError(f"未找到盘中工作台目录: {INTRADAY_DIR}")

            port = self._pick_port(8787)
            self._port = port
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
                cwd=str(INTRADAY_DIR),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
                env=env,
            )
            self._managed = True

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self.is_online(port):
                return {
                    "ok": True,
                    "port": port,
                    "url": f"http://127.0.0.1:{port}",
                    "managed": True,
                    "already_running": False,
                    "laya_online": self.is_laya_online(),
                }
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(f"盘中工作台后端启动失败（退出码 {self._proc.returncode}）")
            time.sleep(0.25)

        raise RuntimeError("盘中工作台后端启动超时（15s）")

    def status(self) -> dict[str, Any]:
        online = self.is_online(self._port)
        return {
            "intraday_exists": self.is_available(),
            "intraday_online": online,
            "intraday_port": self._port if online else None,
            "intraday_managed": self._managed,
            "laya_online": self.is_laya_online(),
        }

    def shutdown_if_managed(self) -> None:
        """仅停止本壳拉起的盘中 FastAPI（8787），绝不终止 8790 Laya 服务"""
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


def _run_job_thread(job_id: str, date_iso: str, mode: str, force: bool) -> None:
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

    if mode in ("fetch_and_render", "backfill_20d", "render_only"):
        cmds.append([py, str(BASE_DIR / "render_report.py"), "--date", date_iso, "--no-open"])

    def append_log(line: str) -> None:
        with JOBS_LOCK:
            JOBS[job_id]["logs"].append(line)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        for cmd in cmds:
            append_log(f"$ {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            assert proc.stdout is not None
            for raw in proc.stdout:
                append_log(raw.rstrip("\r\n"))
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"命令退出码 {rc}: {' '.join(cmd)}")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    except Exception as exc:
        append_log(f"ERROR: {exc}")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["finished_at"] = datetime.datetime.now().isoformat(timespec="seconds")


def create_app(on_focus: Callable[..., None] | None = None) -> FastAPI:
    app = FastAPI(title="A股全天候工作台 API", version="2.1.0")
    app.state.on_focus = on_focus

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/")
    def index():
        shell = WEB_DIR / "shell.html"
        if shell.exists():
            return FileResponse(str(shell))
        idx = WEB_DIR / "index.html"
        if not idx.exists():
            return JSONResponse({"error": "web/index.html 未找到"}, status_code=404)
        return FileResponse(str(idx))

    @app.get("/review")
    def review_page():
        idx = WEB_DIR / "index.html"
        if not idx.exists():
            return JSONResponse({"error": "web/index.html 未找到"}, status_code=404)
        return FileResponse(str(idx))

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
        return {
            "date_iso": date_iso,
            "has_data": data_obj is not None,
            "has_analysis": ana_obj is not None,
            "data": data_obj,
            "analysis": ana_obj,
            "note": note_txt,
            "ai_prompt": build_ai_review_prompt(date_iso),
        }

    @app.get("/api/search")
    def search_reports(q: str = Query(..., min_length=1)):
        kw = q.strip().lower()
        results: list[dict[str, Any]] = []
        if not DATA_DIR.exists():
            return {"query": q, "results": results}

        data_files = sorted(DATA_DIR.glob("????-??-??.json"), reverse=True)
        for dp in data_files:
            d_iso = dp.stem
            ana_obj = _read_json(DATA_DIR / f"{d_iso}_analysis.json") or {}
            data_obj = _read_json(dp) or {}
            note_p = NOTES_DIR / f"{d_iso}.md"
            note_txt = note_p.read_text(encoding="utf-8") if note_p.exists() else ""

            hl = ana_obj.get("market_headline", "")
            if kw in hl.lower():
                results.append({"date": d_iso, "source": "市场定调", "title": hl, "snippet": hl})

            for n in ana_obj.get("major_news", []):
                blob = f"{n.get('title', '')} {n.get('summary', '')} {n.get('market_impact', '')}"
                if kw in blob.lower():
                    results.append({"date": d_iso, "source": "财经要闻", "title": n.get("title", ""), "snippet": (n.get("summary") or "")[:90]})

            for t in ana_obj.get("monthly_top3_themes", []):
                blob = f"{t.get('name', '')} {t.get('logic', '')} {t.get('strategy', '')}"
                if kw in blob.lower():
                    results.append({"date": d_iso, "source": "核心主线", "title": t.get("name", ""), "snippet": (t.get("logic") or "")[:90]})

            for s in ana_obj.get("potential_stocks", []):
                blob = f"{s.get('name', '')} {s.get('symbol', '')} {s.get('logic', '')}"
                if kw in blob.lower():
                    results.append({"date": d_iso, "source": "潜力精选", "title": f"{s.get('name')} ({s.get('symbol')})", "snippet": (s.get("logic") or "")[:90]})

            for c in data_obj.get("concepts_top10", []):
                blob = f"{c.get('name', '')} {c.get('leading', '')}"
                if kw in blob.lower():
                    results.append({"date": d_iso, "source": "概念前10", "title": f"{c.get('name')} ({c.get('pct_change')}%)", "snippet": f"领涨：{c.get('leading', '-')}"})

            if note_txt and kw in note_txt.lower():
                results.append({"date": d_iso, "source": "复盘日记", "title": f"{d_iso} 日记", "snippet": note_txt.strip()[:90]})

            if len(results) >= 40:
                break

        return {"query": q, "results": results[:40]}

    @app.get("/api/stocks/search")
    def search_stocks(q: str = Query(..., min_length=1)):
        kw = q.strip().lower()
        cache = _read_json(CACHE_DIR / "stock_basic.json") or {}
        rows = cache.get("rows") or []
        matched = []
        for r in rows:
            sym = str(r.get("symbol", "")).lower()
            name = str(r.get("name", "")).lower()
            ind = str(r.get("industry", "")).lower()
            if sym.startswith(kw) or kw in name or kw in ind:
                matched.append(r)
                if len(matched) >= 15:
                    break
        return {"items": matched}

    @app.get("/api/watchlist")
    def get_watchlist():
        entries = parse_watchlist_entries(WATCHLIST_PATH)
        cache = _read_json(CACHE_DIR / "stock_basic.json") or {}
        rows = cache.get("rows") or []
        by_sym = {r.get("symbol"): r for r in rows}
        by_name = {r.get("name"): r for r in rows}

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
        with FileRunLock("save_watchlist"):
            save_watchlist_entries(items_dict, WATCHLIST_PATH)
        return {"ok": True, "count": len(items_dict)}

    @app.post("/api/watchlist/sync-codes")
    def sync_watchlist_codes(body: WatchlistSyncCodeIn):
        try:
            return sync_watchlist_symbol(body.action, body.symbol, body.name, WATCHLIST_PATH)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/notes/{date_iso}")
    def get_note(date_iso: str):
        _validate_date(date_iso)
        p = NOTES_DIR / f"{date_iso}.md"
        return {"date_iso": date_iso, "content": p.read_text(encoding="utf-8") if p.exists() else ""}

    @app.put("/api/notes/{date_iso}")
    def save_note(date_iso: str, body: NoteUpdateIn):
        _validate_date(date_iso)
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        p = NOTES_DIR / f"{date_iso}.md"
        p.write_text(body.content, encoding="utf-8")
        return {"ok": True, "date_iso": date_iso}

    @app.post("/api/notes/{date_iso}/append")
    def append_note(date_iso: str, body: NoteAppendIn):
        _validate_date(date_iso)
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        p = NOTES_DIR / f"{date_iso}.md"
        existing = p.read_text(encoding="utf-8").rstrip() if p.exists() else ""
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        block = f"\n\n---\n<!-- {body.section_title} @ {ts} -->\n{body.content.strip()}\n"
        new_content = (existing + block).lstrip("\n")
        p.write_text(new_content, encoding="utf-8")
        return {"ok": True, "date_iso": date_iso, "content": new_content}

    @app.post("/api/tasks/run")
    def run_task(body: TaskRunIn):
        date_iso = body.date or datetime.datetime.now().strftime("%Y-%m-%d")
        _validate_date(date_iso)
        if body.mode not in ("fetch_and_render", "backfill_20d", "render_only"):
            raise HTTPException(status_code=400, detail="不支持的任务模式")

        job_id = uuid.uuid4().hex[:10]
        with JOBS_LOCK:
            JOBS[job_id] = {
                "job_id": job_id,
                "date_iso": date_iso,
                "mode": body.mode,
                "status": "running",
                "logs": [],
                "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "finished_at": None,
                "error": None,
            }
        t = threading.Thread(target=_run_job_thread, args=(job_id, date_iso, body.mode, body.force), daemon=True)
        t.start()
        return {"job_id": job_id, "status": "running"}

    @app.get("/api/tasks/{job_id}")
    def get_task(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                raise HTTPException(status_code=404, detail="任务不存在")
            return dict(job)

    @app.get("/api/tasks/{job_id}/stream")
    def stream_task(job_id: str):
        def event_gen():
            idx = 0
            while True:
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                    if not job:
                        yield f"data: {json.dumps({'type': 'error', 'message': '任务不存在'}, ensure_ascii=False)}\n\n"
                        return
                    logs = job["logs"][idx:]
                    idx += len(logs)
                    status = job["status"]
                    err = job.get("error")

                for line in logs:
                    yield f"data: {json.dumps({'type': 'log', 'line': line}, ensure_ascii=False)}\n\n"

                if status in ("done", "error"):
                    yield f"data: {json.dumps({'type': 'status', 'status': status, 'error': err}, ensure_ascii=False)}\n\n"
                    return
                time.sleep(0.25)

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
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8765)
