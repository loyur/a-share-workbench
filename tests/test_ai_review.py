#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全市场一体化 AI 复盘与一键批量补齐离线单元测试"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

import ai_review  # noqa: E402
import common  # noqa: E402
import server  # noqa: E402
import watchlist_ai  # noqa: E402
from tests.test_watchlist_ai import _sample_day_data  # noqa: E402


def _rich_day_data(date_iso: str = "2026-12-16") -> dict:
    d = _sample_day_data(date_iso)
    d["indices"] = [
        {"name": nm, "close": 3500.0 + i, "pct_chg": 0.3, "ma5": 3490.0, "ma10": 3480.0, "ma20": 3470.0}
        for i, nm in enumerate(ai_review.CORE_INDEX_NAMES)
    ]
    d["emotion_candidates"] = [
        {
            "name": "电科网安",
            "symbol": "002268",
            "ts_code": "002268.SZ",
            "tag": "2连板",
            "close": 22.51,
            "pct_chg": 10.02,
            "amount_yi": 40.93,
            "total_mv_yi": 190.4,
            "pe_ttm": 326.7,
            "turnover_rate": 21.82,
        },
        {
            "name": "神州信息",
            "symbol": "000555",
            "ts_code": "000555.SZ",
            "tag": "首板",
            "close": 14.76,
            "pct_chg": 9.99,
            "amount_yi": 28.01,
            "total_mv_yi": 144.0,
            "pe_ttm": None,
            "turnover_rate": 20.15,
        },
    ]
    d["trend_candidates"] = [
        {
            "name": "海光信息",
            "symbol": "688041",
            "ts_code": "688041.SH",
            "close": 216.17,
            "pct_chg": 5.72,
            "amount_yi": 90.39,
            "total_mv_yi": 5023.4,
            "pe_ttm": 146.5,
            "turnover_rate": 1.81,
        },
        {
            "name": "中科曙光",
            "symbol": "603019",
            "ts_code": "603019.SH",
            "close": 86.15,
            "pct_chg": 4.23,
            "amount_yi": 50.88,
            "total_mv_yi": 1259.7,
            "pe_ttm": 42.9,
            "turnover_rate": 4.04,
        },
        {
            "name": "中国长城",
            "symbol": "000066",
            "ts_code": "000066.SZ",
            "close": 14.61,
            "pct_chg": 10.02,
            "amount_yi": 52.71,
            "total_mv_yi": 471.3,
            "pe_ttm": 275.8,
            "turnover_rate": 11.92,
        },
    ]
    return d


class FullAiReviewAndSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.data_dir = self.base / "data"
        self.reports_dir = self.base / "reports"
        self.notes_dir = self.base / "notes"
        self.cache_dir = self.data_dir / "cache"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.base / "config.json"
        self.lock_path = self.base / ".run.lock"

        self.patches = [
            mock.patch.object(common, "DATA_DIR", self.data_dir),
            mock.patch.object(common, "REPORTS_DIR", self.reports_dir),
            mock.patch.object(common, "NOTES_DIR", self.notes_dir),
            mock.patch.object(common, "CACHE_DIR", self.cache_dir),
            mock.patch.object(common, "CONFIG_PATH", self.config_path),
            mock.patch.object(common, "LOCK_PATH", self.lock_path),
            mock.patch.object(watchlist_ai, "DATA_DIR", self.data_dir),
            mock.patch.object(watchlist_ai, "CONFIG_PATH", self.config_path),
            mock.patch.object(ai_review, "DATA_DIR", self.data_dir),
            mock.patch.object(server, "DATA_DIR", self.data_dir),
            mock.patch.object(server, "NOTES_DIR", self.notes_dir),
            mock.patch.object(server, "CACHE_DIR", self.cache_dir),
        ]
        for p in self.patches:
            p.start()

        self.orig_lock_init = common.FileRunLock.__init__

        def _patched_lock_init(lock_self, task_name="task", lock_path=None, timeout_seconds=30.0, stale_seconds=900.0):
            return self.orig_lock_init(lock_self, task_name, self.lock_path, timeout_seconds, stale_seconds)

        self.lock_patch = mock.patch.object(common.FileRunLock, "__init__", _patched_lock_init)
        self.lock_patch.start()

    def tearDown(self) -> None:
        with server.JOBS_LOCK:
            server.ACTIVE_SYNC_JOB_ID = None
            server.ACTIVE_TASK_JOB_ID = None
            server.JOBS.clear()
        self.lock_patch.stop()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_generate_full_review_with_mock_llm(self) -> None:
        date_iso = "2026-12-16"
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(_rich_day_data(date_iso), ensure_ascii=False), encoding="utf-8")

        fake_llm_json = {
            "market_headline": "缩量分化中军领涨",
            "sentiment_phase": "结构抱团",
            "prev_prediction_review": "符合缩量整固预期。",
            "major_news": [{"category": "资金", "impact": "偏利好", "title": "光通信流入", "summary": "主力净流入居前", "market_impact": "关注持续性"}],
            "index_forecasts": [{"name": "上证指数", "stance": "震荡", "comment": "守稳均线"}],
            "monthly_top3_themes": [{"name": "光通信", "tag": "主线", "logic": "资金聚焦", "strategy": "低吸"}],
            "potential_stocks": [
                {"name": "错误名字", "symbol": "002268", "tier": "短线龙头", "close": 999.0, "logic": "2连板", "technical_analysis": "连板放量突破", "trend_prob": {"up": 55, "sideways": 25, "down": 20}, "trend_note": "高换手分歧承接"},
                {"name": "海光信息", "symbol": "688041", "tier": "趋势中军", "logic": "放量走强", "technical_analysis": "均线多头推升", "trend_prob": {"up": 60, "sideways": 25, "down": 15}},
            ],
            "watchlist_comments": [
                {"symbol": "600519", "status_tag": "多头", "support_level": 1460.0, "resistance_level": 1540.0, "technical_analysis": "逆势走稳，均线多头排列", "trend_prob": {"up": 58, "sideways": 27, "down": 15}, "trend_note": "站稳1460元看高一线"}
            ],
            "tomorrow_events": ["关注成交量变化"],
        }

        with mock.patch.object(ai_review, "_fetch_today_flash_news", return_value=[]):
            with mock.patch.object(watchlist_ai, "call_configured_llm", return_value=(fake_llm_json, "OpenAI兼容 (deepseek-flash)", None)):
                res = ai_review.generate_full_review(date_iso, rerender=False)

        self.assertTrue(res["ok"])
        self.assertEqual(res["engine"], "OpenAI兼容 (deepseek-flash)")
        ana = json.loads((self.data_dir / f"{date_iso}_analysis.json").read_text(encoding="utf-8"))
        # 候选池精确数值强制回填，且为技术分析+走势概率结构
        p0 = next(x for x in ana["potential_stocks"] if x["symbol"] == "002268")
        self.assertEqual(p0["name"], "电科网安")
        self.assertEqual(p0["close"], 22.51)
        self.assertNotIn("risk", p0)
        self.assertEqual(sum(p0["trend_prob"].values()), 100)
        self.assertIn("连板放量突破", p0["technical_analysis"])
        # 6大指数全部补齐
        self.assertEqual(len(ana["index_forecasts"]), 6)
        # 2只自选股全部补齐（含未被LLM输出的300750）
        self.assertEqual(len(ana["watchlist_comments"]), 2)
        for wc in ana["watchlist_comments"]:
            self.assertNotIn("action_signal", wc)
            self.assertNotIn("suggestion", wc)
            self.assertNotIn("risk_points", wc)
            self.assertEqual(sum(wc["trend_prob"].values()), 100)
            self.assertTrue(wc["technical_analysis"])
        self.assertTrue(common.has_full_market_analysis(ana))

    def test_generate_full_review_non_trading_and_fallback(self) -> None:
        (self.data_dir / "2026-12-13.json").write_text(json.dumps({"is_trading_day": False}), encoding="utf-8")
        res_skip = ai_review.generate_full_review("2026-12-13", rerender=False)
        self.assertTrue(res_skip["skipped"])

        date_iso = "2026-12-16"
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(_rich_day_data(date_iso), ensure_ascii=False), encoding="utf-8")
        with mock.patch.object(ai_review, "_fetch_today_flash_news", return_value=[]):
            with mock.patch.object(watchlist_ai, "call_configured_llm", return_value=(None, "内置量化规则引擎（兜底）", "mock error")):
                res_fb = ai_review.generate_full_review(date_iso, rerender=False)
        self.assertIn("内置量化规则引擎", res_fb["engine"])
        self.assertEqual(res_fb["fallback_reason"], "mock error")

    def test_server_full_ai_and_sync_missing_plan(self) -> None:
        # 构造 trade_cal 含两个交易日：2026-12-15 (missing_all) 和 2026-12-16 (data_only)
        (self.cache_dir / "trade_cal.json").write_text(
            json.dumps({
                "rows": [
                    {"cal_date": "20261215", "is_open": 1},
                    {"cal_date": "20261216", "is_open": 1},
                ]
            }),
            encoding="utf-8",
        )
        (self.data_dir / "2026-12-16.json").write_text(json.dumps(_rich_day_data("2026-12-16"), ensure_ascii=False), encoding="utf-8")

        app = server.create_app()
        client = TestClient(app, headers={"X-Local-Token": app.state.api_token})

        # 1. 测试 POST /api/ai/review/{date_iso}
        with mock.patch.object(ai_review, "_fetch_today_flash_news", return_value=[]):
            with mock.patch.object(watchlist_ai, "call_configured_llm", return_value=(None, "内置量化规则引擎（兜底）", None)):
                with mock.patch.object(ai_review.render_report, "render_date") as mock_render:
                    r_ai = client.post("/api/ai/review/2026-12-16", json={})
        self.assertEqual(r_ai.status_code, 200)
        self.assertTrue(r_ai.json()["ok"])
        self.assertTrue(mock_render.called)

        # 此时 2026-12-16 还缺 html 报告，2026-12-15 为 missing_all
        with mock.patch.object(server, "_run_batch_sync_thread") as mock_batch:
            r_sync = client.post("/api/tasks/sync-missing", json={"ai_mode": "full"})
            self.assertEqual(r_sync.status_code, 200)
            body = r_sync.json()
            self.assertEqual(body["status"], "running")
            self.assertIn("2026-12-15", body["dates"])
            self.assertIn("2026-12-16", body["dates"])
            # 确认按升序排列
            self.assertEqual(body["dates"][:2], ["2026-12-15", "2026-12-16"])
            self.assertTrue(mock_batch.called)

    def test_auto_sync_config_and_dedup(self) -> None:
        self.config_path.write_text(
            json.dumps({"tushare_token": "keep_tok", "ai_review": {"provider": "openai", "openai_model": "deepseek-flash"}}),
            encoding="utf-8",
        )
        default_cfg = common.load_auto_sync_config()
        self.assertTrue(default_cfg["enabled"])
        self.assertEqual(default_cfg["ai_mode"], "full")

        app = server.create_app(enable_auto_sync=False)
        client = TestClient(app, headers={"X-Local-Token": app.state.api_token})

        r_get = client.get("/api/tasks/auto-sync/status")
        self.assertEqual(r_get.status_code, 200)
        self.assertTrue(r_get.json()["enabled"])

        r_put = client.put("/api/tasks/auto-sync/config", json={"enabled": False, "interval_minutes": 30})
        self.assertEqual(r_put.status_code, 200)
        self.assertFalse(r_put.json()["enabled"])
        self.assertEqual(r_put.json()["interval_minutes"], 30)

        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["tushare_token"], "keep_tok")
        self.assertEqual(saved["ai_review"]["openai_model"], "deepseek-flash")

        # 测试并发去重
        (self.cache_dir / "trade_cal.json").write_text(
            json.dumps({"rows": [{"cal_date": "20261215", "is_open": 1}]}),
            encoding="utf-8",
        )
        with mock.patch.object(server, "_run_batch_sync_thread"):
            common.save_auto_sync_config({"enabled": True})
            sched = server.AutoSyncScheduler()
            r1 = sched.run_once(trigger="auto")
            self.assertEqual(r1["status"], "running")
            self.assertFalse(r1.get("already_running"))
            r2 = sched.run_once(trigger="auto")
            self.assertTrue(r2.get("already_running"))
            self.assertEqual(r2["job_id"], r1["job_id"])
            with server.JOBS_LOCK:
                if server.ACTIVE_SYNC_JOB_ID == r1["job_id"]:
                    server.JOBS[r1["job_id"]]["status"] = "done"
                    server.ACTIVE_SYNC_JOB_ID = None

    def test_full_review_respects_configured_timeout(self) -> None:
        date_iso = "2026-12-16"
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(_rich_day_data(date_iso), ensure_ascii=False), encoding="utf-8")
        self.config_path.write_text(json.dumps({"ai_review": {"timeout_sec": 35}}), encoding="utf-8")

        with mock.patch.object(ai_review, "_fetch_today_flash_news", return_value=[]), \
             mock.patch.object(watchlist_ai, "call_configured_llm", return_value=(None, "内置量化规则引擎（兜底）", None)) as mock_llm:
            ai_review.generate_full_review(date_iso, rerender=False)
        self.assertEqual(mock_llm.call_args.kwargs.get("timeout_override"), 35)

    def test_scheduler_cooldown_uses_finish_time(self) -> None:
        import time as pytime
        (self.cache_dir / "trade_cal.json").write_text(
            json.dumps({"rows": [{"cal_date": "20261215", "is_open": 1}]}),
            encoding="utf-8",
        )
        common.save_auto_sync_config({"enabled": True})
        sched = server.AutoSyncScheduler()
        with mock.patch.object(server, "_run_batch_sync_thread"):
            r1 = sched.run_once(trigger="auto")
            jid = r1["job_id"]
        with server.JOBS_LOCK:
            server.JOBS[jid]["status"] = "error"
            server.JOBS[jid]["finished_mono"] = pytime.monotonic()
            if server.ACTIVE_SYNC_JOB_ID == jid:
                server.ACTIVE_SYNC_JOB_ID = None
        sched._last_fail_ts = pytime.monotonic() - 900.0
        r2 = sched.run_once(trigger="auto")
        self.assertEqual(r2["status"], "cooldown")

    def test_tasks_run_dedup_timeout_and_local_security(self) -> None:
        app = server.create_app(enable_auto_sync=False)
        unauth_client = TestClient(app)
        self.assertEqual(unauth_client.get("/api/health").status_code, 200)
        self.assertEqual(unauth_client.post("/api/tasks/run", json={"date": "2026-12-16", "mode": "render_only"}).status_code, 403)
        self.assertEqual(
            unauth_client.get(
                "/api/dates",
                headers={"X-Local-Token": app.state.api_token, "Host": "evil.com"},
            ).status_code,
            403,
        )
        self.assertEqual(
            unauth_client.get(
                "/api/dates",
                headers={"X-Local-Token": app.state.api_token, "Origin": "https://evil.com"},
            ).status_code,
            403,
        )

        client = TestClient(app, headers={"X-Local-Token": app.state.api_token})
        with mock.patch.object(server, "_run_job_thread"):
            r1 = client.post("/api/tasks/run", json={"date": "2026-12-16", "mode": "render_only"})
            self.assertEqual(r1.status_code, 200)
            jid = r1.json()["job_id"]
            r2 = client.post("/api/tasks/run", json={"date": "2026-12-16", "mode": "render_only"})
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["job_id"], jid)
            self.assertTrue(r2.json()["already_running"])
            r3 = client.post("/api/tasks/run", json={"date": "2026-12-15", "mode": "render_only"})
            self.assertEqual(r3.status_code, 409)
        with server.JOBS_LOCK:
            server.JOBS[jid]["status"] = "done"
            server.ACTIVE_TASK_JOB_ID = None

        logs: list[str] = []
        with self.assertRaises(TimeoutError):
            server._run_subprocess_with_timeout(
                [sys.executable, "-c", "import time; time.sleep(5)"],
                cwd=str(self.base),
                env=dict(server.os.environ),
                timeout_sec=0.2,
                append_log=logs.append,
            )
        self.assertTrue(any("TIMEOUT:" in line for line in logs))

    def test_after_close_threshold_consistency(self) -> None:
        import datetime as dt

        cal_path = self.cache_dir / "trade_cal.json"
        cal_path.write_text(
            json.dumps({"rows": [{"cal_date": "20261218", "is_open": 1}]}, ensure_ascii=False),
            encoding="utf-8",
        )
        fake_now = dt.datetime(2026, 12, 18, 16, 10, 0)

        class _FakeDT(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return fake_now

        with mock.patch.object(common.datetime, "datetime", _FakeDT):
            info_early = common.check_data_integrity(20, after_close_hour=18, after_close_minute=5)
            self.assertFalse(info_early["after_close"])
            self.assertNotIn("2026-12-18", info_early["missing_dates"])

            info_after = common.check_data_integrity(20, after_close_hour=16, after_close_minute=5)
            self.assertTrue(info_after["after_close"])
            self.assertIn("2026-12-18", info_after["missing_dates"])

    def test_deepseek_disable_thinking_param(self) -> None:
        import llm_client

        cfg_ds = {
            "openai_api_key": "sk-test",
            "openai_base_url": "https://api.deepseek.com/v1",
            "openai_model": "deepseek-flash",
        }
        _, _, body_off, _ = llm_client.build_openai_request(cfg_ds, "sys", "usr", disable_thinking=True)
        self.assertEqual(body_off.get("thinking"), {"type": "disabled"})

        _, _, body_default, _ = llm_client.build_openai_request(cfg_ds, "sys", "usr", disable_thinking=False)
        self.assertNotIn("thinking", body_default)

        cfg_oai = {
            "openai_api_key": "sk-test",
            "openai_base_url": "https://api.openai.com/v1",
            "openai_model": "gpt-4o-mini",
        }
        _, _, body_oai, _ = llm_client.build_openai_request(cfg_oai, "sys", "usr", disable_thinking=True)
        self.assertNotIn("thinking", body_oai)

    def test_rule_full_analysis_reads_mtd_pct_and_today_leading(self) -> None:
        date_iso = "2026-12-16"
        data = _rich_day_data(date_iso)
        data["concepts_mtd_top15"] = [
            {"name": "光通信", "mtd_pct": 18.65, "today_leading": "中际旭创"},
            {"name": "算力租赁", "mtd_pct": 12.30, "today_leading": "润泽科技"},
        ]
        res = ai_review._generate_rule_full_analysis(date_iso, data, "2026-12-16 17:00:00")
        t0 = res["monthly_top3_themes"][0]
        self.assertEqual(t0["name"], "光通信")
        self.assertIn("18.65%", t0["tag"])
        self.assertIn("中际旭创", t0["logic"])

    def test_fetch_today_flash_news_uses_fuyao_only(self) -> None:
        import datetime as dt
        import httpx

        today_iso = dt.date.today().isoformat()
        ts_ms = int(dt.datetime.now().timestamp() * 1000)
        ai_review._FLASH_NEWS_CACHE.clear()

        # 未配置 fuyao_api_key 时直接返回 []，绝不发 HTTP 请求
        with mock.patch.object(ai_review, "_load_fuyao_api_key", return_value=""), \
             mock.patch.object(watchlist_ai, "_get_http_client", side_effect=AssertionError("should not call http")):
            self.assertEqual(ai_review._fetch_today_flash_news(today_iso), [])

        fake_resp = httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "items": [
                        {
                            "id": "f1",
                            "title": "央行开展逆回购操作",
                            "summary": "保持流动性合理充裕",
                            "create_time_ms": ts_ms,
                            "tags": [{"name": "A股"}],
                        }
                    ]
                },
            },
        )
        fake_client = mock.Mock()
        fake_client.get.return_value = fake_resp
        with mock.patch.object(ai_review, "_load_fuyao_api_key", return_value="fake-fuyao-key"), \
             mock.patch.object(watchlist_ai, "_get_http_client", return_value=fake_client):
            items = ai_review._fetch_today_flash_news(today_iso)
        self.assertEqual(len(items), 1)
        self.assertIn("央行开展逆回购操作", items[0])
        for c in fake_client.get.call_args_list:
            self.assertIn("fuyao.aicubes.cn", c.args[0])
            self.assertNotIn("sina", c.args[0].lower())

    def test_batch_sync_partial_failure_and_log_cap(self) -> None:
        job_id = "test_partial_1"
        with server.JOBS_LOCK:
            server.JOBS[job_id] = {
                "job_id": job_id,
                "date_iso": "2026-12-16",
                "mode": "sync_missing",
                "ai_mode": "none",
                "ai_dates": [],
                "dates": ["2026-12-15", "2026-12-16"],
                "completed_dates": [],
                "failed_dates": [],
                "log_dropped": 0,
                "progress": {"current": 0, "total": 2, "current_date": "2026-12-15", "phase": "准备中", "ok_count": 0, "fail_count": 0},
                "status": "running",
                "logs": [],
                "started_at": "2026-12-16T18:00:00",
                "finished_at": None,
                "error": None,
            }
        plan = [
            {"date": "2026-12-15", "action": "render_only"},
            {"date": "2026-12-16", "action": "render_only"},
        ]
        call_seq = {"n": 0}

        def _fake_subproc(*args, **kwargs):
            call_seq["n"] += 1
            return 0 if call_seq["n"] == 1 else 1

        with mock.patch.object(server, "_run_subprocess_with_timeout", side_effect=_fake_subproc), \
             mock.patch.object(server.render_report, "rebuild_archive_index"):
            server._run_batch_sync_thread(job_id, plan, ai_mode="none", backfill_20d_cache=False)

        with server.JOBS_LOCK:
            job = dict(server.JOBS[job_id])
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["completed_dates"], ["2026-12-15"])
        self.assertEqual(job["failed_dates"], ["2026-12-16"])
        self.assertIn("部分日期处理失败", job["error"] or "")

        for i in range(server._MAX_JOB_LOGS + 50):
            server._append_job_log(job_id, f"line-{i}")
        with server.JOBS_LOCK:
            self.assertEqual(len(server.JOBS[job_id]["logs"]), server._MAX_JOB_LOGS)
            self.assertGreater(server.JOBS[job_id]["log_dropped"], 0)

    def test_normalize_full_analysis_marks_fallback_on_unrecognized_dict(self) -> None:
        day = _rich_day_data("2026-12-16")
        fb = ai_review._generate_rule_full_analysis("2026-12-16", day, "2026-12-16 20:00:00")
        out = ai_review._normalize_full_analysis(
            {"unexpected_key": "value"},
            day,
            "Gemini (gemini-2.5-flash)",
            "2026-12-16 20:00:00",
            fb,
        )
        self.assertEqual(out["ai_engine"], fb["ai_engine"])


if __name__ == "__main__":
    unittest.main()
