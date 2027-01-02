#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for post-market review upgrades (absolute-return only)."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import review_analytics  # noqa: E402
import server  # noqa: E402
import watchlist_ai  # noqa: E402


class ReviewUpgradesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.data_dir = self.base / "data"
        self.notes_dir = self.base / "notes"
        self.db_path = self.base / "intraday_exp.db"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_position_pct_and_portfolio_summary(self) -> None:
        self.assertEqual(review_analytics.parse_position_pct("2成仓"), 20.0)
        self.assertEqual(review_analytics.parse_position_pct("1.5成"), 15.0)
        self.assertEqual(review_analytics.parse_position_pct("50%"), 50.0)
        self.assertEqual(review_analytics.parse_position_pct("30"), 30.0)
        self.assertIsNone(review_analytics.parse_position_pct(""))

        wl = [
            {
                "matched": True,
                "symbol": "300840",
                "name": "酷特智能",
                "industry": "服装",
                "close": 20.0,
                "pct_chg": 2.0,
                "pnl_pct": 10.0,
                "position": "6成仓",
                "alert_status": "take_profit_hit",
                "upcoming_floats": [{"float_date": "20270110", "float_ratio_pct": 5.0}],
            },
            {
                "matched": True,
                "symbol": "600519",
                "name": "贵州茅台",
                "industry": "白酒",
                "close": 1500.0,
                "pct_chg": -1.0,
                "pnl_pct": -5.0,
                "position": "20%",
                "alert_status": "stop_loss_hit",
                "holder_reductions": [{"ann_date": "20261220", "holder_name": "某股东", "change_ratio_pct": 0.5}],
                "latest_forecast": {"ann_date": "20261222", "type": "预减", "is_negative": True},
            },
        ]
        ps = review_analytics.compute_portfolio_summary(wl)
        self.assertEqual(ps["stock_count"], 2)
        self.assertTrue(ps["has_positions"])
        self.assertAlmostEqual(ps["total_position_pct"], 80.0)
        # Weighted day: (60*2 + 20*-1)/80 = 1.25; weighted pnl: (60*10 + 20*-5)/80 = 6.25
        self.assertAlmostEqual(ps["weighted_day_pct"], 1.25)
        self.assertAlmostEqual(ps["weighted_pnl_pct"], 6.25)
        self.assertEqual(ps["profit_count"], 1)
        self.assertEqual(ps["loss_count"], 1)
        self.assertEqual(ps["alert_tp_count"], 1)
        self.assertEqual(ps["alert_sl_count"], 1)
        self.assertEqual(ps["risk_count"], 2)
        self.assertIn("服装", ps["concentration_warning"])

    def test_load_intraday_t0_bridge_missing_and_populated(self) -> None:
        empty = review_analytics.load_intraday_t0_bridge("2026-12-25", db_path=self.db_path)
        self.assertFalse(empty["available"])
        self.assertEqual(empty["summary_30d"]["evaluated"], 0)

        conn = sqlite3.connect(str(self.db_path))
        conn.executescript(
            """
            CREATE TABLE t0_daily_signals (
                dedup_key TEXT PRIMARY KEY,
                trade_date TEXT NOT NULL,
                triggered_at TEXT NOT NULL,
                bar_time TEXT NOT NULL,
                code TEXT NOT NULL,
                name TEXT NOT NULL,
                action TEXT NOT NULL,
                action_type TEXT NOT NULL,
                win_rate INTEGER NOT NULL,
                price REAL NOT NULL,
                advice_text TEXT NOT NULL,
                reasons TEXT DEFAULT '',
                eval_status TEXT DEFAULT '',
                realized_ret_pct REAL,
                mfe_pct REAL,
                mae_pct REAL,
                barrier_outcome TEXT DEFAULT '',
                evaluated_at TEXT DEFAULT ''
            );
            INSERT INTO t0_daily_signals VALUES
                ('k1', '2026-12-25', '10:00:00', '10:00', '300840', '酷特智能', '强低吸信号', 'buy', 58, 20.0, '', '', 'hit', 1.2, 1.5, -0.2, 'tp', '2026-12-25 15:30:00'),
                ('k2', '2026-12-24', '14:00:00', '14:00', '300840', '酷特智能', '强高抛信号', 'sell', 55, 21.0, '', '', 'miss', -0.8, 0.1, -1.0, 'sl', '2026-12-24 15:30:00');
            """
        )
        conn.commit()
        conn.close()

        bridge = review_analytics.load_intraday_t0_bridge("2026-12-25", db_path=self.db_path, days=30)
        self.assertTrue(bridge["available"])
        self.assertEqual(len(bridge["day_signals"]), 1)
        self.assertEqual(bridge["day_summary"]["hits"], 1)
        self.assertAlmostEqual(bridge["summary_30d"]["hit_rate_pct"], 50.0)
        self.assertAlmostEqual(bridge["summary_30d"]["avg_ret_pct"], 0.2)
        self.assertAlmostEqual(bridge["summary_30d"]["by_side"]["buy"]["hit_rate_pct"], 100.0)
        self.assertAlmostEqual(bridge["summary_30d"]["by_side"]["sell"]["hit_rate_pct"], 0.0)

    def test_ai_prediction_backtest_and_weekly_review(self) -> None:
        dates = [
            "2026-12-21",
            "2026-12-22",
            "2026-12-23",
            "2026-12-24",
            "2026-12-25",
            "2026-12-26",
        ]
        prices = [10.0, 10.5, 10.8, 11.0, 11.2, 11.5]
        for idx, d in enumerate(dates):
            p = prices[idx]
            d_obj = {
                "is_trading_day": True,
                "trade_date_iso": d,
                "market_breadth": {"total_amount_yi": 12000.0, "up_count": 3000, "down_count": 2000, "median_pct_chg": 0.5},
                "sentiment": {"limit_up_count": 50, "limit_down_count": 5, "seal_rate_pct": 80.0, "max_board_height": 4},
                "concepts_top10": [{"name": "AI算力", "pct_change": 3.0, "leading": "测试股"}],
                "watchlist": [
                    {
                        "matched": True,
                        "symbol": "300840",
                        "name": "酷特智能",
                        "industry": "服装",
                        "close": p,
                        "low": p - 0.1,
                        "pct_chg": 1.0,
                        "pnl_pct": round((p / 10.0 - 1.0) * 100.0, 2),
                        "position": "50%",
                    }
                ],
                "emotion_candidates": [],
                "trend_candidates": [],
                "picks_backtest": [],
            }
            a_obj = {
                "sentiment_phase": "震荡上行",
                "watchlist_comments": [
                    {
                        "symbol": "300840",
                        "support_level": p - 0.5,
                        "trend_prob": {"up": 60, "sideways": 25, "down": 15},
                    }
                ],
                "potential_stocks": [{"symbol": "300840", "name": "酷特智能"}],
            }
            (self.data_dir / f"{d}.json").write_text(json.dumps(d_obj, ensure_ascii=False), encoding="utf-8")
            (self.data_dir / f"{d}_analysis.json").write_text(json.dumps(a_obj, ensure_ascii=False), encoding="utf-8")
        (self.notes_dir / "2026-12-25.md").write_text("坚持纪律，按计划执行", encoding="utf-8")

        bt = review_analytics.compute_ai_prediction_backtest("2026-12-26", self.data_dir, lookback_days=30)
        self.assertEqual(bt["watchlist_ai"]["t1"]["count"], 5)
        self.assertAlmostEqual(bt["watchlist_ai"]["t1"]["bull_win_rate_pct"], 100.0)
        self.assertAlmostEqual(bt["watchlist_ai"]["t3"]["win_rate_pct"], 100.0)
        self.assertAlmostEqual(bt["watchlist_ai"]["support_hold_rate_pct"], 100.0)
        self.assertEqual(bt["potential_picks"]["t5"]["count"], 1)
        self.assertAlmostEqual(bt["potential_picks"]["t5"]["avg_ret_pct"], 15.0)

        with mock.patch("watchlist_ai.call_configured_llm", return_value=({"summary": "本周稳步盈利"}, "mock-llm", None)):
            wk = review_analytics.build_weekly_review(
                "2026-12-25",
                self.data_dir,
                self.notes_dir,
                intraday_db_path=self.db_path,
                use_llm=True,
            )
        self.assertEqual(wk["week_start"], "2026-12-21")
        self.assertEqual(wk["week_end"], "2026-12-25")
        self.assertEqual(wk["ai_summary"], "本周稳步盈利")
        self.assertIn("周度复盘总结", wk["markdown"])
        self.assertIn("坚持纪律", wk["markdown"])

    def test_watchlist_rule_comment_drops_market_median_comparison(self) -> None:
        stock = {
            "symbol": "300840",
            "name": "酷特智能",
            "close": 20.0,
            "pct_chg": 2.5,
            "pct_5d": 5.0,
            "ma5": 19.5,
            "ma10": 19.2,
            "ma20": 19.0,
            "ma_alignment": "多头排列",
            "alpha_vs_median_pct": 3.5,
            "pnl_pct": 8.2,
        }
        res = watchlist_ai._generate_rule_comment(stock, {"market_breadth": {"median_pct_chg": -1.0}}, "2026-12-26 20:00:00")
        self.assertNotIn("全A中位数", res["technical_analysis"])
        self.assertNotIn("强于大盘", res["status_tag"])
        self.assertIn("绝对盈亏 +8.20%", res["technical_analysis"])

    def test_server_report_and_weekly_endpoints(self) -> None:
        d = "2026-12-25"
        d_obj = {
            "is_trading_day": True,
            "trade_date_iso": d,
            "market_breadth": {"total_amount_yi": 10000.0, "up_count": 2500, "down_count": 2500},
            "sentiment": {"limit_up_count": 40, "limit_down_count": 5, "seal_rate_pct": 78.0, "max_board_height": 3},
            "watchlist": [
                {"matched": True, "symbol": "300840", "name": "酷特智能", "industry": "服装", "close": 20.0, "pct_chg": 1.5, "pnl_pct": 5.0, "position": "50%"}
            ],
        }
        (self.data_dir / f"{d}.json").write_text(json.dumps(d_obj, ensure_ascii=False), encoding="utf-8")

        with mock.patch.object(server, "DATA_DIR", self.data_dir), \
             mock.patch.object(server, "NOTES_DIR", self.notes_dir), \
             mock.patch.object(server, "INTRADAY_DB_PATH", self.db_path), \
             mock.patch.object(common, "DATA_DIR", self.data_dir):
            app = server.create_app(enable_auto_sync=False)
            client = TestClient(app)
            headers = {"X-Local-Token": app.state.api_token}

            r_rep = client.get(f"/api/report/{d}", headers=headers)
            self.assertEqual(r_rep.status_code, 200)
            body = r_rep.json()
            self.assertIn("portfolio_summary", body)
            self.assertIn("intraday_t0", body)
            self.assertIn("ai_backtest", body)
            self.assertAlmostEqual(body["portfolio_summary"]["total_position_pct"], 50.0)

            r_wk = client.get(f"/api/review/weekly?date_iso={d}", headers=headers)
            self.assertEqual(r_wk.status_code, 200)
            wk = r_wk.json()
            self.assertEqual(wk["week_end"], d)
            self.assertIn("markdown", wk)
            self.assertIn("ai_error", wk)

    def test_weekly_review_exposes_ai_error_on_fallback(self) -> None:
        d = "2026-12-25"
        d_obj = {
            "is_trading_day": True,
            "trade_date_iso": d,
            "market_breadth": {"total_amount_yi": 10000.0, "up_count": 2500, "down_count": 2500},
            "sentiment": {"limit_up_count": 40, "limit_down_count": 5, "seal_rate_pct": 78.0, "max_board_height": 3},
            "watchlist": [],
        }
        (self.data_dir / f"{d}.json").write_text(json.dumps(d_obj, ensure_ascii=False), encoding="utf-8")

        with mock.patch(
            "watchlist_ai.call_configured_llm",
            return_value=(None, "内置量化规则引擎（兜底）", "Gemini API Key 未配置"),
        ):
            wk = review_analytics.build_weekly_review(
                d,
                self.data_dir,
                self.notes_dir,
                intraday_db_path=self.db_path,
                use_llm=True,
            )

        self.assertEqual(wk["ai_summary"], "")
        self.assertIn("Gemini API Key 未配置", wk["ai_error"])
        self.assertTrue(wk["rule_summary"])
        self.assertIn("周度复盘总结", wk["markdown"])

    def test_web_app_js_uses_api_helper_for_weekly_review(self) -> None:
        root = Path(__file__).resolve().parent.parent
        app_js = (root / "web" / "app.js").read_text(encoding="utf-8")
        shell_html = (root / "web" / "shell.html").read_text(encoding="utf-8")
        self.assertNotIn("apiFetch(", app_js)
        self.assertNotIn("report.", app_js)
        self.assertIn("await api(", app_js)
        self.assertIn("/api/review/weekly", app_js)
        self.assertNotIn("Laya", shell_html)

    def test_render_report_handles_suspended_watchlist_and_non_trading_day(self) -> None:
        import render_report

        d_obj = {
            "is_trading_day": True,
            "trade_date_iso": "2026-12-25",
            "trade_date_cn": "2026年12月25日",
            "market_breadth": {"total_amount_yi": 10000.0, "up_count": 2500, "down_count": 2500, "median_pct_chg": 0.1},
            "sentiment": {"limit_up_count": 30, "limit_down_count": 3, "seal_rate_pct": 75.0, "max_board_height": 3},
            "watchlist": [
                {"input": "停牌股", "matched": True, "ts_code": "000001.SZ", "symbol": "000001", "name": "停牌测试", "error": "近期无日线数据(可能停牌)"},
                {
                    "input": "预告股",
                    "matched": True,
                    "ts_code": "300840.SZ",
                    "symbol": "300840",
                    "name": "酷特智能",
                    "industry": "服饰",
                    "close": 20.0,
                    "pct_chg": 1.0,
                    "amount_yi": 2.0,
                    "total_mv_yi": 50.0,
                    "ma5": 19.5,
                    "ma10": 19.2,
                    "ma20": 19.0,
                    "latest_forecast": {"ann_date": "20261224", "type": "预减", "p_change_min": None, "p_change_max": None, "is_negative": True},
                },
            ],
        }
        md = render_report.render_markdown(d_obj, {}, has_analysis=False)
        html_out = render_report.render_html(d_obj, {}, has_analysis=False)
        self.assertIn("停牌测试", md)
        self.assertIn("近期无日线数据", md)
        self.assertIn("停牌测试", html_out)
        self.assertNotIn("None%", html_out)
        self.assertIn("--~--", html_out)

        # Non-trading day skipped by render_date
        rest_d = "2026-12-26"
        (self.data_dir / f"{rest_d}.json").write_text(
            json.dumps({"is_trading_day": False, "trade_date_iso": rest_d}),
            encoding="utf-8",
        )
        rep_dir = self.base / "reports"
        with mock.patch.object(render_report, "DATA_DIR", self.data_dir), \
             mock.patch.object(render_report, "REPORTS_DIR", rep_dir), \
             mock.patch.object(render_report, "ARCHIVE_HTML_PATH", self.base / "archive.html"):
            res = render_report.render_date(rest_d, rebuild_archive=True)
            self.assertTrue(res.get("skipped"))
            self.assertFalse((rep_dir / f"{rest_d}.html").exists())

            # Archive index should not mark watchlist-only analysis as full AI review
            d_trade = "2026-12-25"
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / f"{d_trade}.html").write_text("<html></html>", encoding="utf-8")
            (self.data_dir / f"{d_trade}_analysis.json").write_text(
                json.dumps({"watchlist_comments": [{"symbol": "300840"}]}),
                encoding="utf-8",
            )
            render_report.rebuild_archive_index()
            archive_html = (self.base / "archive.html").read_text(encoding="utf-8")
            self.assertIn("纯数据", archive_html)

    def test_weekly_review_skips_holidays_and_uses_pre_close(self) -> None:
        # Monday with pre_close=10.0, close=11.0 => +10.0%
        mon = "2026-12-21"
        (self.data_dir / f"{mon}.json").write_text(
            json.dumps({
                "is_trading_day": True,
                "trade_date_iso": mon,
                "market_breadth": {"total_amount_yi": 9000.0},
                "sentiment": {"seal_rate_pct": 80.0, "max_board_height": 4},
                "watchlist": [{"matched": True, "symbol": "300840", "name": "酷特智能", "pre_close": 10.0, "close": 11.0, "pnl_pct": 10.0, "position": "50%"}],
            }),
            encoding="utf-8",
        )
        # Weekend placeholder must be ignored
        (self.data_dir / "2026-12-26.json").write_text(
            json.dumps({"is_trading_day": False, "trade_date_iso": "2026-12-26"}),
            encoding="utf-8",
        )
        wk = review_analytics.build_weekly_review("2026-12-26", self.data_dir, self.notes_dir, intraday_db_path=self.db_path)
        self.assertEqual(wk["dates"], [mon])
        self.assertEqual(wk["portfolio_summary"]["stock_count"], 1)
        self.assertAlmostEqual(wk["portfolio_weekly"][0]["week_ret_pct"], 10.0)

        bt = review_analytics.compute_ai_prediction_backtest("2026-12-26", self.data_dir, lookback_days=30)
        self.assertEqual(bt["sample_dates"], 0)

    def test_sync_plan_respects_trade_cal_holiday_and_task_deepcopy(self) -> None:
        import datetime as dt

        fake_now = dt.datetime(2026, 10, 1, 17, 0, 0)  # Thursday, National Day holiday
        fake_cal = {"rows": [{"cal_date": "20261001", "is_open": 0}]}
        with mock.patch("server.datetime") as m_dt, \
             mock.patch.object(server, "_load_trade_cal_cached", return_value=fake_cal), \
             mock.patch.object(server, "check_data_integrity", return_value={"items": []}), \
             mock.patch.object(server, "DATA_DIR", self.data_dir):
            m_dt.datetime.now.return_value = fake_now
            plan = server._build_sync_missing_plan(server.SyncMissingIn(), after_close_hour=16, after_close_minute=15)
        self.assertEqual(plan, [])

        with mock.patch.object(server, "DATA_DIR", self.data_dir), \
             mock.patch.object(server, "NOTES_DIR", self.notes_dir), \
             mock.patch.object(server, "INTRADAY_DB_PATH", self.db_path):
            app = server.create_app(enable_auto_sync=False)
            client = TestClient(app)
            headers = {"X-Local-Token": app.state.api_token}
            with server.JOBS_LOCK:
                server.JOBS["test-deepcopy"] = {"status": "done", "logs": ["line1"], "progress": {"current": 1}}
            try:
                r = client.get("/api/tasks/test-deepcopy", headers=headers)
                self.assertEqual(r.status_code, 200)
                data = r.json()
                self.assertEqual(data["logs"], ["line1"])
            finally:
                with server.JOBS_LOCK:
                    server.JOBS.pop("test-deepcopy", None)

    def test_optional_ts_and_null_safe_ai_fallbacks(self) -> None:
        import ai_review
        import fetch_data

        quality = {"status": "ok", "endpoints": {}, "warnings": []}
        with mock.patch.object(fetch_data, "ts_call", side_effect=RuntimeError("no permission")):
            rows, ok = fetch_data._call_optional_ts("tok", "forecast", {}, quality=quality, label="forecast:300840")
        self.assertEqual(rows, [])
        self.assertFalse(ok)
        self.assertEqual(quality["status"], "ok")
        self.assertEqual(quality["warnings"], [])

        # ai_review rule fallback with pct_chg=None
        data_obj = {
            "indices": [{"name": "上证指数", "close": 3300.0, "pct_chg": None, "ma5": 3290.0, "ma20": 3250.0}],
            "market_breadth": {},
            "sentiment": {},
            "concepts_top10": [],
            "concepts_mtd_top15": [],
            "emotion_candidates": [],
            "trend_candidates": [],
        }
        res_ai = ai_review._generate_rule_full_analysis("2026-12-25", data_obj, "2026-12-25 20:00:00")
        self.assertTrue(res_ai["index_forecasts"])

        # watchlist_ai rule fallback with lhb.net_buy_wan=None
        stock = {
            "symbol": "300840",
            "name": "酷特智能",
            "close": 20.0,
            "pct_chg": 2.0,
            "lhb": {"net_buy_wan": None, "reasons": ["日振幅值达到15%"]},
        }
        res_wl = watchlist_ai._generate_rule_comment(stock, {}, "2026-12-25 20:00:00")
        self.assertIn("净买入待更新", res_wl["technical_analysis"])


if __name__ == "__main__":
    unittest.main()
