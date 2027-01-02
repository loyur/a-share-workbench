#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自选股 AI 点评与工作台接口离线单元测试（全部使用临时目录与 Mock，不修改真实数据/配置）"""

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

import common  # noqa: E402
import render_report  # noqa: E402
import server  # noqa: E402
import watchlist_ai  # noqa: E402


def _sample_day_data(date_iso: str = "2026-12-16") -> dict:
    return {
        "is_trading_day": True,
        "trade_date": date_iso.replace("-", ""),
        "trade_date_iso": date_iso,
        "month_trading_days": 12,
        "data_quality": {"status": "ok", "warnings": [], "endpoints": {}},
        "market_breadth": {
            "total_stocks": 5400,
            "up_count": 1500,
            "down_count": 3800,
            "flat_count": 100,
            "median_pct_chg": -0.84,
            "total_amount_yi": 14107.8,
            "prev_total_amount_yi": 13605.0,
            "amount_diff_yi": 502.8,
            "turnover_10d": [],
        },
        "sentiment": {
            "limit_up_count": 45,
            "limit_down_count": 12,
            "broken_limit_count": 15,
            "seal_rate_pct": 75.0,
            "max_board_height": 4,
            "prev_limit_up_count": 41,
            "prev_lu_avg_premium_pct": 1.2,
            "promotion_count": 5,
            "promotion_rate_pct": 12.2,
            "high_board_stocks": [],
        },
        "sentiment_series_20d": [],
        "theme_heatmap_10d": {"dates": [], "full_dates": [], "themes": []},
        "indices": [],
        "concepts_top10": [{"name": "光通信", "pct_change": 3.5, "leading": "源杰科技"}],
        "concepts_bottom5": [],
        "concepts_mtd_top15": [],
        "industries_top5": [{"name": "通信设备", "pct_change": 2.1}],
        "industries_bottom5": [],
        "moneyflow_top5": [{"name": "光通信", "net_amount_yi": 50.0, "pct_change": 3.5, "net_amount_rate": 4.2}],
        "moneyflow_bottom5": [],
        "emotion_candidates": [],
        "trend_candidates": [],
        "picks_backtest": [],
        "watchlist": [
            {
                "input": "贵州茅台 600519 成本1500 50%",
                "matched": True,
                "ts_code": "600519.SH",
                "symbol": "600519",
                "name": "贵州茅台",
                "industry": "白酒",
                "trade_date": date_iso.replace("-", ""),
                "close": 14.57,
                "pct_chg": 0.21,
                "amount_yi": 0.89,
                "total_mv_yi": 35.0,
                "pe_ttm": 132.9,
                "turnover_rate": 3.46,
                "volume_ratio": 0.85,
                "ma5": 14.45,
                "ma10": 14.05,
                "ma20": 13.81,
                "ma_alignment": "多头排列",
                "pct_5d": 6.51,
                "mtd_pct": 1.32,
                "high_20d": 15.15,
                "low_20d": 11.79,
                "pos_20d_pct": 82.7,
                "alpha_vs_median_pct": 1.05,
                "main_net_flow_wan": 320.5,
                "main_net_flow_5d_wan": 810.0,
                "main_net_ratio_pct": 3.6,
                "cost_price": 21.17,
                "position": "100%",
                "pnl_pct": -31.18,
                "take_profit_price": None,
                "stop_loss_price": None,
                "alert_status": "normal",
                "alert_message": "",
                "user_note": "",
                "upcoming_floats": [],
            },
            {
                "input": "宁德时代 300750 止损35",
                "matched": True,
                "ts_code": "300750.SZ",
                "symbol": "300750",
                "name": "宁德时代",
                "industry": "电池",
                "trade_date": date_iso.replace("-", ""),
                "close": 34.2,
                "pct_chg": -3.1,
                "amount_yi": 0.65,
                "total_mv_yi": 23.2,
                "pe_ttm": 31.4,
                "turnover_rate": 2.8,
                "volume_ratio": 1.1,
                "ma5": 35.1,
                "ma10": 35.8,
                "ma20": 36.2,
                "ma_alignment": "空头排列",
                "pct_5d": -4.2,
                "mtd_pct": -5.0,
                "high_20d": 38.0,
                "low_20d": 33.5,
                "pos_20d_pct": 15.6,
                "alpha_vs_median_pct": -2.26,
                "main_net_flow_wan": -640.0,
                "main_net_flow_5d_wan": -1200.0,
                "main_net_ratio_pct": -9.8,
                "cost_price": 37.0,
                "position": "2成仓",
                "pnl_pct": -7.57,
                "take_profit_price": 42.0,
                "stop_loss_price": 35.0,
                "alert_status": "stop_loss_hit",
                "alert_message": "跌破止损线 35.00",
                "user_note": "关注风电通风",
                "upcoming_floats": [{"float_date": "20270115", "float_ratio_pct": 12.5, "share_type": "首发原股东限售"}],
            },
        ],
    }


class WatchlistAiTests(unittest.TestCase):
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
        self.wl_path = self.base / "watchlist.md"
        self.picks_path = self.data_dir / "picks_history.json"
        self.latest_html = self.base / "最新复盘.html"
        self.archive_html = self.base / "历史复盘目录.html"

        self.patches = [
            mock.patch.object(common, "DATA_DIR", self.data_dir),
            mock.patch.object(common, "REPORTS_DIR", self.reports_dir),
            mock.patch.object(common, "NOTES_DIR", self.notes_dir),
            mock.patch.object(common, "CACHE_DIR", self.cache_dir),
            mock.patch.object(common, "CONFIG_PATH", self.config_path),
            mock.patch.object(common, "LOCK_PATH", self.lock_path),
            mock.patch.object(common, "WATCHLIST_PATH", self.wl_path),
            mock.patch.object(watchlist_ai, "DATA_DIR", self.data_dir),
            mock.patch.object(watchlist_ai, "CONFIG_PATH", self.config_path),
            mock.patch.object(render_report, "DATA_DIR", self.data_dir),
            mock.patch.object(render_report, "REPORTS_DIR", self.reports_dir),
            mock.patch.object(render_report, "WATCHLIST_PATH", self.wl_path),
            mock.patch.object(render_report, "PICKS_HISTORY_PATH", self.picks_path),
            mock.patch.object(render_report, "LATEST_HTML_PATH", self.latest_html),
            mock.patch.object(render_report, "ARCHIVE_HTML_PATH", self.archive_html),
            mock.patch.object(server, "DATA_DIR", self.data_dir),
            mock.patch.object(server, "NOTES_DIR", self.notes_dir),
            mock.patch.object(server, "CACHE_DIR", self.cache_dir),
            mock.patch.object(server, "WATCHLIST_PATH", self.wl_path),
        ]
        for p in self.patches:
            p.start()

        # Patch FileRunLock default lock_path
        self.orig_lock_init = common.FileRunLock.__init__

        def _patched_lock_init(lock_self, task_name="task", lock_path=None, timeout_seconds=30.0, stale_seconds=900.0):
            return self.orig_lock_init(lock_self, task_name, self.lock_path, timeout_seconds, stale_seconds)

        self.lock_patch = mock.patch.object(common.FileRunLock, "__init__", _patched_lock_init)
        self.lock_patch.start()

    def tearDown(self) -> None:
        self.lock_patch.stop()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_extract_json_payload(self) -> None:
        raw = '<think>分析中...</think>\n```json\n{"watchlist_comments": [{"symbol": "600519", "status_tag": "多头排列"}]}\n```'
        parsed = watchlist_ai._extract_json_payload(raw)
        self.assertEqual(parsed["watchlist_comments"][0]["symbol"], "600519")

        noisy = '说明：{示例字段} 如下：{"ok": 1, "items": [1, 2]} 结束'
        self.assertEqual(watchlist_ai._extract_json_payload(noisy), {"ok": 1, "items": [1, 2]})

        import llm_client
        url, _hdrs, _body, model = llm_client.build_gemini_request(
            {"gemini_api_key": "k", "gemini_model": "models/gemini-2.5-flash?x=1"},
            "sys",
            "usr",
        )
        self.assertEqual(model, "gemini-2.5-flash?x=1")
        self.assertIn("/v1beta/models/gemini-2.5-flash%3Fx%3D1:generateContent", url)

    def test_normalize_trend_prob(self) -> None:
        fb = {"up": 35, "sideways": 40, "down": 25}
        p1 = watchlist_ai.normalize_trend_prob({"up": 0.5, "sideways": 0.3, "down": 0.2}, fb)
        self.assertEqual(p1, {"up": 50, "sideways": 30, "down": 20})
        p2 = watchlist_ai.normalize_trend_prob({"rise": "60%", "flat": 30, "fall": 30}, fb)
        self.assertEqual(sum(p2.values()), 100)
        self.assertGreater(p2["up"], p2["down"])
        p3 = watchlist_ai.normalize_trend_prob({"up": -1, "sideways": 0, "down": 0}, fb)
        self.assertEqual(p3, fb)

    def test_rule_comment_scenarios(self) -> None:
        day = _sample_day_data()
        c1 = watchlist_ai._generate_rule_comment(day["watchlist"][0], day, "2026-12-16 20:00:00")
        self.assertNotIn("action_signal", c1)
        self.assertNotIn("suggestion", c1)
        self.assertNotIn("risk_points", c1)
        self.assertIsNotNone(c1["support_level"])
        self.assertIsNotNone(c1["resistance_level"])
        self.assertIn("多头排列", c1["technical_analysis"])
        self.assertIn("主力净流入", c1["technical_analysis"])
        self.assertEqual(sum(c1["trend_prob"].values()), 100)
        self.assertTrue(c1["trend_note"])

        c2 = watchlist_ai._generate_rule_comment(day["watchlist"][1], day, "2026-12-16 20:00:00")
        self.assertNotIn("action_signal", c2)
        self.assertNotIn("suggestion", c2)
        self.assertNotIn("risk_points", c2)
        self.assertIn("空头排列", c2["technical_analysis"])
        self.assertEqual(sum(c2["trend_prob"].values()), 100)
        self.assertGreater(c1["trend_prob"]["up"], c2["trend_prob"]["up"])
        self.assertGreater(c2["trend_prob"]["down"], c1["trend_prob"]["down"])

    def test_generate_merge_and_integrity(self) -> None:
        date_iso = "2026-12-16"
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(_sample_day_data(date_iso), ensure_ascii=False), encoding="utf-8")

        # 1. 无 _analysis.json 时生成仅自选股点评
        res = watchlist_ai.generate_watchlist_comments(date_iso, provider_override="rule", rerender=False)
        self.assertEqual(res["count"], 2)
        integrity = common.check_data_integrity(5)
        item = next(x for x in integrity["items"] if x["date"] == date_iso)
        self.assertEqual(item["status"], "data_only")
        self.assertFalse(item["has_analysis"])
        self.assertTrue(item["has_watchlist_ai"])

        # 2. 已有全市场 _analysis.json 时，单股刷新保留大盘字段和另一只自选
        ana_path = self.data_dir / f"{date_iso}_analysis.json"
        ana_obj = json.loads(ana_path.read_text(encoding="utf-8"))
        ana_obj["market_headline"] = "测试大盘定调"
        ana_path.write_text(json.dumps(ana_obj, ensure_ascii=False), encoding="utf-8")

        res_one = watchlist_ai.generate_watchlist_comments(date_iso, symbols=["300750"], provider_override="rule", rerender=False)
        self.assertEqual(res_one["count"], 1)
        ana_after = json.loads(ana_path.read_text(encoding="utf-8"))
        self.assertEqual(ana_after["market_headline"], "测试大盘定调")
        self.assertEqual(len(ana_after["watchlist_comments"]), 2)

        integrity2 = common.check_data_integrity(5)
        item2 = next(x for x in integrity2["items"] if x["date"] == date_iso)
        self.assertTrue(item2["has_analysis"])

    def test_cloud_error_fallback_to_rule(self) -> None:
        date_iso = "2026-12-16"
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(_sample_day_data(date_iso), ensure_ascii=False), encoding="utf-8")
        self.config_path.write_text(
            json.dumps({"ai_review": {"provider": "gemini", "gemini_api_key": "fake-key-123456"}}, ensure_ascii=False),
            encoding="utf-8",
        )
        with mock.patch.object(watchlist_ai, "_call_gemini", side_effect=RuntimeError("mock timeout")):
            res = watchlist_ai.generate_watchlist_comments(date_iso, rerender=False)
        self.assertIn("内置量化规则引擎", res["engine"])
        self.assertIn("mock timeout", res["fallback_reason"])
        self.assertEqual(res["count"], 2)

    def test_render_html_and_markdown_compat(self) -> None:
        day = _sample_day_data()
        # 历史旧版字段 + 新版技术分析/走势概率字段混合测试
        ana = {
            "market_headline": "测试",
            "watchlist_comments": [
                {"symbol": "600519", "status_tag": "均线多头", "comment": "旧版点评", "suggestion": "旧版建议", "risk_points": "旧版风险"},
                watchlist_ai._generate_rule_comment(day["watchlist"][1], day, "2026-12-16 20:00:00"),
            ],
        }
        html_out = render_report.render_html(day, ana, has_analysis=True)
        self.assertIn("旧版点评", html_out)
        self.assertIn("技术分析", html_out)
        self.assertIn("预期走势概率", html_out)
        self.assertIn("参考支撑", html_out)
        self.assertNotIn("操作建议：", html_out)
        self.assertNotIn("风险提示：", html_out)
        self.assertNotIn("旧版建议", html_out)
        self.assertNotIn("旧版风险", html_out)
        md_out = render_report.render_markdown(day, ana, has_analysis=True)
        self.assertIn("主力净流 +320.5万", md_out)
        self.assertIn("**技术分析**：", md_out)
        self.assertIn("**预期走势概率**：", md_out)
        self.assertNotIn("**建议**：", md_out)
        self.assertNotIn("**风险**：", md_out)

    def test_server_ai_endpoints_and_search(self) -> None:
        date_iso = "2026-12-16"
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(_sample_day_data(date_iso), ensure_ascii=False), encoding="utf-8")
        self.config_path.write_text(
            json.dumps({"tushare_token": "keep_me", "ai_review": {"gemini_api_key": "secret-gemini-9876"}}, ensure_ascii=False),
            encoding="utf-8",
        )
        app = server.create_app()
        client = TestClient(app, headers={"X-Local-Token": app.state.api_token})

        with mock.patch.object(watchlist_ai, "probe_ollama", return_value=(False, [], "")):
            r_status = client.get("/api/ai/status")
            self.assertEqual(r_status.status_code, 200)
            st = r_status.json()
            self.assertTrue(st["has_gemini_key"])
            self.assertNotIn("secret-gemini-9876", json.dumps(st))

            r_put = client.put("/api/ai/config", json={"provider": "rule", "gemini_model": "gemini-2.5-pro"})
            self.assertEqual(r_put.status_code, 200)
            self.assertEqual(r_put.json()["provider"], "rule")
            saved_cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["tushare_token"], "keep_me")
            self.assertEqual(saved_cfg["ai_review"]["gemini_api_key"], "secret-gemini-9876")

        with mock.patch.object(watchlist_ai.render_report, "render_date") as mock_render:
            r_ai = client.post(f"/api/watchlist/ai-review/{date_iso}", json={"provider": "rule"})
            self.assertEqual(r_ai.status_code, 200)
            self.assertEqual(r_ai.json()["count"], 2)
            self.assertTrue(mock_render.called)

        r_search = client.get("/api/search?q=宁德时代")
        self.assertEqual(r_search.status_code, 200)
        sources = [x["source"] for x in r_search.json()["results"]]
        self.assertIn("自选点评", sources)

    def test_mtime_caches_refresh_on_update(self) -> None:
        date_iso = "2026-12-16"
        data_p = self.data_dir / f"{date_iso}.json"
        ana_p = self.data_dir / f"{date_iso}_analysis.json"
        sb_p = self.cache_dir / "stock_basic.json"

        data_p.write_text(json.dumps(_sample_day_data(date_iso), ensure_ascii=False), encoding="utf-8")
        res1 = common.check_data_integrity(5)
        item1 = next(x for x in res1["items"] if x["date"] == date_iso)
        self.assertFalse(item1["has_analysis"])

        # 写入 _analysis.json 后应感知文件变化并刷新缓存
        ana_p.write_text(json.dumps({"market_headline": "新大盘定调"}, ensure_ascii=False), encoding="utf-8")
        res2 = common.check_data_integrity(5)
        item2 = next(x for x in res2["items"] if x["date"] == date_iso)
        self.assertTrue(item2["has_analysis"])
        self.assertEqual(item2["headline"], "新大盘定调")

        # 测试 /api/stocks/search 缓存命中及文件更新后刷新
        sb_p.write_text(json.dumps({"rows": [{"symbol": "600519", "name": "贵州茅台", "industry": "白酒"}]}, ensure_ascii=False), encoding="utf-8")
        app = server.create_app()
        client = TestClient(app, headers={"X-Local-Token": app.state.api_token})
        self.assertEqual(len(client.get("/api/stocks/search?q=600519").json()["items"]), 1)
        sb_p.write_text(
            json.dumps(
                {
                    "rows": [
                        {"symbol": "600519", "name": "贵州茅台", "industry": "白酒"},
                        {"symbol": "300750", "name": "宁德时代", "industry": "电池"},
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        self.assertEqual(len(client.get("/api/stocks/search?q=宁德时代").json()["items"]), 1)

    def test_large_watchlist_batches_llm_calls(self) -> None:
        date_iso = "2026-12-16"
        day = _sample_day_data(date_iso)
        base_wl = day["watchlist"][0]
        day["watchlist"] = [
            {**base_wl, "symbol": f"6005{i:02d}", "ts_code": f"6005{i:02d}.SH", "name": f"测试股{i}"}
            for i in range(10)
        ]
        (self.data_dir / f"{date_iso}.json").write_text(json.dumps(day, ensure_ascii=False), encoding="utf-8")

        def _fake_llm(_sys, _usr, provider_override=None):
            return {"watchlist_comments": []}, "OpenAI兼容 (mock)", None

        with mock.patch.object(watchlist_ai, "call_configured_llm", side_effect=_fake_llm) as mock_llm:
            res = watchlist_ai.generate_watchlist_comments(date_iso, rerender=False)
        self.assertEqual(mock_llm.call_count, 2)
        self.assertEqual(res["count"], 10)

    def test_gemini_uses_header_and_sanitizes_levels_and_atomic_write(self) -> None:
        captured: dict = {}

        class _DummyResp:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}

        class _DummyClient:
            def post(self, url, **kwargs):
                captured["url"] = url
                captured["kwargs"] = kwargs
                return _DummyResp()

        with mock.patch.object(watchlist_ai, "_get_http_client", return_value=_DummyClient()):
            txt, _ = watchlist_ai._call_gemini(
                {"gemini_api_key": "gem-secret-123", "gemini_model": "gemini-2.5-flash", "timeout_sec": 30},
                "sys",
                "usr",
            )
        self.assertEqual(txt, '{"ok": true}')
        self.assertNotIn("params", captured["kwargs"])
        self.assertEqual(captured["kwargs"]["headers"]["x-goog-api-key"], "gem-secret-123")

        day = _sample_day_data("2026-12-16")
        stock = day["watchlist"][0]
        fb = watchlist_ai._generate_rule_comment(stock, day, "2026-12-16 20:00:00")
        norm = watchlist_ai._normalize_comment(
            {"support_level": 99.0, "resistance_level": -5.0, "technical_analysis": "ok"},
            stock,
            "Gemini",
            "2026-12-16 20:00:00",
            fb,
        )
        self.assertEqual(norm["support_level"], fb["support_level"])
        self.assertEqual(norm["resistance_level"], fb["resistance_level"])

        (self.cache_dir / "trade_cal.json").write_text(
            json.dumps({"rows": [{"cal_date": "20261217", "is_open": 1}, {"cal_date": "20261218", "is_open": 1}]}),
            encoding="utf-8",
        )
        (self.data_dir / "2026-12-10.json").write_text(json.dumps(_sample_day_data("2026-12-10"), ensure_ascii=False), encoding="utf-8")
        integrity = common.check_data_integrity(max_days=2)
        self.assertNotIn("2026-12-10", integrity["data_only_dates"])

        target_p = self.base / "atomic_test.json"
        common.atomic_write_json(target_p, {"a": 1})
        self.assertEqual(json.loads(target_p.read_text(encoding="utf-8")), {"a": 1})
        self.assertEqual(list(self.base.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
