#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地服务安全加固与渲染行为回归测试（全部离线，不修改真实数据/配置）"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from fastapi.testclient import TestClient  # noqa: E402

import render_report  # noqa: E402
import server  # noqa: E402
from test_watchlist_ai import _sample_day_data  # noqa: E402

TOKEN = "unit-test-local-token"


class LocalApiSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(server.create_app(enable_auto_sync=False, api_token=TOKEN))

    def _page(self, headers: dict | None = None):
        return self.client.get("/", headers=headers or {})

    def test_page_html_is_not_cross_origin_readable(self) -> None:
        """首页 meta 含本地令牌：任何外部 Origin 都不得拿到 CORS 头，否则令牌会被读走"""
        for origin in ("http://localhost:3000", "http://127.0.0.1:9999"):
            res = self._page({"Origin": origin})
            self.assertEqual(res.status_code, 200)
            self.assertIsNone(res.headers.get("access-control-allow-origin"))
        # 非本地 Origin 由既有校验直接拒绝
        self.assertEqual(self._page({"Origin": "https://evil.example"}).status_code, 403)

    def test_api_still_allows_local_origin_with_token(self) -> None:
        headers = {"Origin": "http://localhost:3000", "X-Local-Token": TOKEN}
        res = self.client.get("/api/dates", headers=headers)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers.get("access-control-allow-origin"), "http://localhost:3000")
        res2 = self.client.get("/api/dates", headers={"Origin": "http://localhost:3000"})
        self.assertEqual(res2.status_code, 403)

    def test_cross_site_embed_requests_are_blocked(self) -> None:
        """外部网页用 <img>/<iframe>/no-cors 触发本地服务时请求不带 Origin，必须被 Sec-Fetch-* 拦截"""
        cases = [
            ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "image"}, "/"),
            ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "iframe"}, "/"),
            ({"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "empty", "Sec-Fetch-Mode": "no-cors"}, "/api/health"),
            ({"Sec-Fetch-Site": "same-site", "Sec-Fetch-Dest": "image"}, "/"),
        ]
        for headers, path in cases:
            with self.subTest(headers=headers, path=path):
                res = self.client.get(path, headers={**headers, "X-Local-Token": TOKEN})
                self.assertEqual(res.status_code, 403)

    def test_legitimate_page_loads_still_pass(self) -> None:
        allowed = [
            {},
            {"Sec-Fetch-Site": "none", "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate"},
            {"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Dest": "iframe", "Sec-Fetch-Mode": "navigate"},
            {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate"},
            {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Dest": "iframe", "Sec-Fetch-Mode": "navigate"},
            {
                "Sec-Fetch-Site": "cross-site",
                "Sec-Fetch-Dest": "iframe",
                "Sec-Fetch-Mode": "navigate",
                "Referer": "http://localhost:8765/",
            },
            {
                "Sec-Fetch-Site": "cross-site",
                "Sec-Fetch-Dest": "iframe",
                "Sec-Fetch-Mode": "navigate",
                "Referer": "HTTP://LOCALHOST:8765/",
            },
        ]
        for headers in allowed:
            with self.subTest(headers=headers):
                res = self._page(headers)
                self.assertEqual(res.status_code, 200)

    def test_cross_site_iframe_from_unknown_referer_is_blocked(self) -> None:
        res = self._page(
            {
                "Sec-Fetch-Site": "cross-site",
                "Sec-Fetch-Dest": "iframe",
                "Sec-Fetch-Mode": "navigate",
                "Referer": "https://evil.example/",
            }
        )
        self.assertEqual(res.status_code, 403)

    def test_non_ascii_token_is_rejected_not_server_error(self) -> None:
        """compare_digest 直接比较含非 ASCII 的 str 会抛 TypeError（500），必须按字节比较"""
        res = self.client.get("/api/dates", headers={"X-Local-Token": b"caf\xe9", "Origin": "http://127.0.0.1:8765"})
        self.assertEqual(res.status_code, 403)


class AiReviewInFlightGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(server.create_app(enable_auto_sync=False, api_token=TOKEN))
        self._old_sync_id = server.ACTIVE_SYNC_JOB_ID
        self._old_task_id = server.ACTIVE_TASK_JOB_ID

    def tearDown(self) -> None:
        server.ACTIVE_SYNC_JOB_ID = self._old_sync_id
        server.ACTIVE_TASK_JOB_ID = self._old_task_id
        with server.JOBS_LOCK:
            server.JOBS.pop("job-x", None)
        with server._AI_REVIEW_LOCK:
            server._AI_REVIEW_DATES.clear()

    def test_duplicate_review_returns_409_and_lock_is_released(self) -> None:
        started = threading.Event()
        release = threading.Event()
        results: dict[str, int] = {}

        def _slow_review(date_iso: str, **kwargs) -> dict:
            started.set()
            release.wait(timeout=5.0)
            return {"ok": True, "date_iso": date_iso}

        def _call(name: str) -> None:
            res = self.client.post("/api/ai/review/2026-12-17", headers={"X-Local-Token": TOKEN})
            results[name] = res.status_code

        with mock.patch.object(server, "generate_full_review", side_effect=_slow_review):
            first = threading.Thread(target=_call, args=("first",))
            first.start()
            self.assertTrue(started.wait(timeout=5.0))
            _call("second")
            release.set()
            first.join(timeout=5.0)

        self.assertEqual(results, {"first": 200, "second": 409})
        # 首个请求结束后必须释放占用，后续请求可以正常进入
        with mock.patch.object(server, "generate_full_review", return_value={"ok": True}):
            res = self.client.post("/api/ai/review/2026-12-17", headers={"X-Local-Token": TOKEN})
        self.assertEqual(res.status_code, 200)

    def test_review_blocked_while_background_job_handles_same_date(self) -> None:
        with server.JOBS_LOCK:
            server.JOBS["job-x"] = {
                "job_id": "job-x",
                "mode": "sync_missing",
                "status": "running",
                "dates": ["2026-12-17"],
            }
            server.ACTIVE_SYNC_JOB_ID = "job-x"
        called: list[str] = []

        def _review(date_iso: str, **kwargs) -> dict:
            called.append(date_iso)
            return {"ok": True, "date_iso": date_iso}

        with mock.patch.object(server, "generate_full_review", side_effect=_review):
            same = self.client.post("/api/ai/review/2026-12-17", headers={"X-Local-Token": TOKEN})
            other = self.client.post("/api/ai/review/2026-12-16", headers={"X-Local-Token": TOKEN})
        self.assertEqual(same.status_code, 409)
        self.assertEqual(other.status_code, 200)
        self.assertEqual(called, ["2026-12-16"])

    def test_sync_job_without_ai_or_render_only_dates_does_not_block(self) -> None:
        """补齐任务不跑 AI（ai_mode=none）或该日期只需渲染时，不应误报 409"""
        cases = [
            {"mode": "sync_missing", "ai_mode": "none", "dates": ["2026-12-17"], "ai_dates": ["2026-12-17"]},
            {"mode": "sync_missing", "ai_mode": "full", "dates": ["2026-12-17"], "ai_dates": []},
        ]
        for job in cases:
            with self.subTest(job=job):
                with server.JOBS_LOCK:
                    server.JOBS["job-x"] = {"job_id": "job-x", "status": "running", **job}
                    server.ACTIVE_SYNC_JOB_ID = "job-x"
                with mock.patch.object(server, "generate_full_review", return_value={"ok": True}):
                    res = self.client.post("/api/ai/review/2026-12-17", headers={"X-Local-Token": TOKEN})
                self.assertEqual(res.status_code, 200)

    def test_ai_only_task_blocks_ai_review_even_with_ai_mode_none(self) -> None:
        with server.JOBS_LOCK:
            server.JOBS["job-x"] = {
                "job_id": "job-x",
                "status": "running",
                "mode": "ai_only",
                "ai_mode": "none",
                "date_iso": "2026-12-17",
            }
            server.ACTIVE_TASK_JOB_ID = "job-x"
        with mock.patch.object(server, "generate_full_review", return_value={"ok": True}):
            res = self.client.post("/api/ai/review/2026-12-17", headers={"X-Local-Token": TOKEN})
        self.assertEqual(res.status_code, 409)

    def test_in_flight_ai_review_blocks_conflicting_tasks_and_sync(self) -> None:
        """进程内 AI 复盘进行中时，后台单日任务、手动补齐和自动巡检均不得同日撞车"""
        class _DummyThread:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def start(self) -> None:
                return None

        with server._AI_REVIEW_LOCK:
            server._AI_REVIEW_DATES.add("2026-12-17")

        try:
            with mock.patch.object(server.threading, "Thread", _DummyThread):
                # 1) 同日会跑 AI 的单日任务返回 409
                for payload in (
                    {"date": "2026-12-17", "mode": "fetch_and_render", "ai_mode": "full"},
                    {"date": "2026-12-17", "mode": "ai_only", "ai_mode": "none"},
                ):
                    res = self.client.post("/api/tasks/run", json=payload, headers={"X-Local-Token": TOKEN})
                    self.assertEqual(res.status_code, 409, payload)

                # 2) 不跑 AI 的 render_only、ai_mode=none 或其他日期正常启动
                for payload in (
                    {"date": "2026-12-17", "mode": "render_only"},
                    {"date": "2026-12-17", "mode": "fetch_and_render", "ai_mode": "none"},
                    {"date": "2026-12-16", "mode": "fetch_and_render", "ai_mode": "full"},
                ):
                    with server.JOBS_LOCK:
                        server.ACTIVE_TASK_JOB_ID = None
                    res = self.client.post("/api/tasks/run", json=payload, headers={"X-Local-Token": TOKEN})
                    self.assertEqual(res.status_code, 200, payload)
                    jid = res.json()["job_id"]
                    with server.JOBS_LOCK:
                        server.JOBS.pop(jid, None)
                        server.ACTIVE_TASK_JOB_ID = None

                # 3) 手动批量补齐同日含 AI 时返回 409；自动巡检返回 busy 且不污染 _last_fail_job_id
                plan = [{"date": "2026-12-17", "status": "data_only", "action": "ai_render"}]
                with mock.patch.object(server, "_build_sync_missing_plan", return_value=plan):
                    res_sync = self.client.post(
                        "/api/tasks/sync-missing",
                        json={"ai_mode": "full"},
                        headers={"X-Local-Token": TOKEN},
                    )
                    self.assertEqual(res_sync.status_code, 409)

                    with mock.patch.object(
                        server,
                        "load_auto_sync_config",
                        return_value={"enabled": True, "ai_mode": "full", "max_days": 20},
                    ):
                        auto_res = server.auto_sync_mgr.run_once(trigger="auto")
                    self.assertEqual(auto_res["status"], "busy")
        finally:
            with server._AI_REVIEW_LOCK:
                server._AI_REVIEW_DATES.discard("2026-12-17")


class RenderLatestReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.data_dir = base / "data"
        self.reports_dir = base / "reports"
        self.latest_html = base / "最新复盘.html"
        self.data_dir.mkdir()
        self.reports_dir.mkdir()
        for d in ("2026-12-16", "2026-12-17"):
            (self.data_dir / f"{d}.json").write_text(
                json.dumps(_sample_day_data(d), ensure_ascii=False), encoding="utf-8"
            )
        # 今天是非交易日占位文件，不应被当作“最新交易日”
        (self.data_dir / "2026-12-18.json").write_text(
            json.dumps({**_sample_day_data("2026-12-18"), "is_trading_day": False}, ensure_ascii=False),
            encoding="utf-8",
        )

        class _NoLock:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc) -> None:
                return None

        self.patches = [
            mock.patch.object(render_report, "DATA_DIR", self.data_dir),
            mock.patch.object(render_report, "REPORTS_DIR", self.reports_dir),
            mock.patch.object(render_report, "LATEST_HTML_PATH", self.latest_html),
            mock.patch.object(render_report, "PICKS_HISTORY_PATH", base / "picks_history.json"),
            mock.patch.object(render_report, "ARCHIVE_HTML_PATH", base / "历史复盘目录.html"),
            mock.patch.object(render_report, "WATCHLIST_PATH", base / "watchlist.md"),
            mock.patch.object(render_report, "FileRunLock", _NoLock),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self) -> None:
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_historical_rerender_does_not_overwrite_latest(self) -> None:
        res_old = render_report.render_date("2026-12-16", rebuild_archive=False)
        self.assertFalse(res_old["is_latest"])
        self.assertFalse(self.latest_html.exists(), "渲染历史日期不应生成“最新复盘.html”")

        res_new = render_report.render_date("2026-12-17", rebuild_archive=False)
        self.assertTrue(res_new["is_latest"])
        first = self.latest_html.read_text(encoding="utf-8")
        self.assertIn("2026-12-17", first)

        res_old2 = render_report.render_date("2026-12-16", rebuild_archive=False)
        self.assertFalse(res_old2["is_latest"])
        self.assertEqual(self.latest_html.read_text(encoding="utf-8"), first, "重渲历史日期覆盖了最新复盘")
        # 渲染非交易日占位文件同样不得覆盖“最新复盘.html”
        res_holiday = render_report.render_date("2026-12-18", rebuild_archive=False)
        self.assertFalse(res_holiday["is_latest"])
        self.assertEqual(self.latest_html.read_text(encoding="utf-8"), first, "渲染非交易日覆盖了最新复盘")
        # 历史日期自身的报告照常生成
        self.assertTrue((self.reports_dir / "2026-12-16.html").exists())

    def test_open_desktop_workbench_sends_token_and_preserves_state_on_403(self) -> None:
        import urllib.error

        state_file = Path(self.tmp.name) / ".desktop_server.json"
        state_file.write_text(json.dumps({"port": 8765, "token": "secret-tok"}), encoding="utf-8")
        seen_requests: list = []

        class _Resp:
            def __init__(self, status: int = 200) -> None:
                self.status = status

            def __enter__(self):
                return self

            def __exit__(self, *exc) -> None:
                return None

        def _fake_urlopen_ok(req, timeout=2.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            seen_requests.append((url, dict(req.header_items()) if hasattr(req, "header_items") else {}))
            return _Resp(200)

        with mock.patch.object(render_report, "DESKTOP_STATE_PATH", state_file), \
             mock.patch.object(render_report.urllib.request, "urlopen", side_effect=_fake_urlopen_ok), \
             mock.patch.object(render_report.subprocess, "Popen") as mock_popen:
            render_report.open_desktop_workbench("2026-12-17")

        self.assertEqual(len(seen_requests), 2)
        self.assertIn("/api/health", seen_requests[0][0])
        self.assertIn("/api/focus", seen_requests[1][0])
        hdrs_lower = {k.lower(): v for k, v in seen_requests[1][1].items()}
        self.assertEqual(hdrs_lower.get("x-local-token"), "secret-tok")
        mock_popen.assert_not_called()

        # 若实例存活但 /api/focus 返回 403，不得删除状态文件或再拉起新窗口
        def _fake_urlopen_403(req, timeout=2.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/api/health" in url:
                return _Resp(200)
            err = urllib.error.HTTPError(url, 403, "Forbidden", hdrs={}, fp=None)
            raise err

        with mock.patch.object(render_report, "DESKTOP_STATE_PATH", state_file), \
             mock.patch.object(render_report.urllib.request, "urlopen", side_effect=_fake_urlopen_403), \
             mock.patch.object(render_report.subprocess, "Popen") as mock_popen:
            render_report.open_desktop_workbench("2026-12-17")

        self.assertTrue(state_file.exists(), "存活实例遭遇 403 不应删除 .desktop_server.json")
        mock_popen.assert_not_called()

    def test_intraday_process_manager_concurrent_ensure_started_single_popen(self) -> None:
        mgr = server.IntradayProcessManager()
        mgr.set_shared_token("tok-123")
        online_flag = threading.Event()
        popen_count = 0
        popen_lock = threading.Lock()

        class _FakeProc:
            def __init__(self) -> None:
                self.returncode = None

            def poll(self):
                return self.returncode

        def _fake_popen(*args, **kwargs):
            nonlocal popen_count
            with popen_lock:
                popen_count += 1
            threading.Timer(0.15, online_flag.set).start()
            return _FakeProc()

        results: list[dict] = []
        errors: list[Exception] = []

        def _worker():
            try:
                results.append(mgr.ensure_started())
            except Exception as exc:
                errors.append(exc)

        with mock.patch.object(mgr, "is_available", return_value=True), \
             mock.patch.object(mgr, "is_online", side_effect=lambda port=None: online_flag.is_set()), \
             mock.patch.object(mgr, "_pick_port", return_value=8787), \
             mock.patch.object(server.subprocess, "Popen", side_effect=_fake_popen):
            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(popen_count, 1)
        self.assertEqual(len(results), 2)
        self.assertEqual({r["already_running"] for r in results}, {False, True})

    def test_ensure_started_timeout_terminates_orphan_process(self) -> None:
        mgr = server.IntradayProcessManager()
        terminated = {"called": False}

        class _StuckProc:
            def __init__(self) -> None:
                self.returncode = None

            def poll(self):
                return self.returncode

            def terminate(self):
                terminated["called"] = True
                self.returncode = -15

            def wait(self, timeout=None):
                return self.returncode

        mono_vals = iter([0.0, 0.5, 16.0])
        with mock.patch.object(mgr, "is_available", return_value=True), \
             mock.patch.object(mgr, "is_online", return_value=False), \
             mock.patch.object(mgr, "_pick_port", return_value=8787), \
             mock.patch.object(server.subprocess, "Popen", return_value=_StuckProc()), \
             mock.patch.object(server.time, "monotonic", side_effect=lambda: next(mono_vals, 20.0)), \
             mock.patch.object(server.time, "sleep"):
            with self.assertRaises(RuntimeError):
                mgr.ensure_started()

        self.assertTrue(terminated["called"])
        self.assertIsNone(mgr._proc)
        self.assertFalse(mgr._managed)

    def test_weekly_review_llm_concurrency_guard(self) -> None:
        app = server.create_app(api_token="tok-weekly")
        client = TestClient(app)
        with server._WEEKLY_AI_LOCK:
            server._WEEKLY_AI_DATES.add("2026-12-25")
        try:
            res = client.get(
                "/api/review/weekly?date_iso=2026-12-25&use_llm=true",
                headers={"X-Local-Token": "tok-weekly"},
            )
            self.assertEqual(res.status_code, 409)
        finally:
            with server._WEEKLY_AI_LOCK:
                server._WEEKLY_AI_DATES.discard("2026-12-25")


if __name__ == "__main__":
    unittest.main()
