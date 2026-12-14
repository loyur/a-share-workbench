from __future__ import annotations

import unittest

from app.analytics.sentiment import (
    compute_bull_bear_analysis,
    compute_turnover_forecast,
    get_trading_session_status,
)
from app.main import app
from app.providers.manager import DualChannelManager


class SmokeTests(unittest.TestCase):
    def test_fastapi_routes_registered(self) -> None:
        paths = {route.path for route in app.routes}
        self.assertIn("/", paths)
        self.assertTrue(any(p.startswith("/api/") for p in paths))

    def test_trading_session_status_shape(self) -> None:
        status = get_trading_session_status()
        self.assertIn("code", status)
        self.assertIn("label", status)
        self.assertIn(status["code"], {"closed", "auction", "trading", "noon"})

    def test_compute_turnover_forecast_zero_turnover(self) -> None:
        result = compute_turnover_forecast(
            total_turnover=0.0,
            today_volume=0.0,
            yesterday_volume=1_000_000.0,
        )
        self.assertEqual(result["projected_turnover"], 0.0)
        self.assertIsNone(result["vs_yesterday_pct"])

    def test_compute_bull_bear_analysis_bullish_case(self) -> None:
        indices = [
            {"code": "000001", "pct": 1.2},
            {"code": "399001", "pct": 1.6},
            {"code": "399006", "pct": 2.0},
            {"code": "000300", "pct": 0.9},
            {"code": "000852", "pct": 1.8},
        ]
        breadth = {"up_ratio": 78.0, "limit_up": 85, "limit_down": 3, "estimated": False}
        flow_summary = {"main": 180e8, "super": 120e8, "recent_15m_delta": 25e8}
        industry_flows = {
            "inflow": [{"name": "半导体", "pct": 3.2}, {"name": "算力", "pct": 2.8}],
            "outflow": [{"name": "银行", "pct": -0.4}],
        }
        analysis = compute_bull_bear_analysis(indices, breadth, flow_summary, industry_flows)
        self.assertGreaterEqual(analysis["score"], 70.0)
        self.assertEqual(analysis["regime"], "强势多头")
        self.assertEqual(len(analysis["dimensions"]), 4)
        self.assertEqual(analysis["style"]["label"], "中小盘 / 题材占优")

    def test_dual_channel_manager_init(self) -> None:
        mgr = DualChannelManager(cooldown_seconds=30, fail_threshold=2)
        self.assertIsNotNone(mgr)

    def test_train_scripts_cli_args_colab_compatible(self) -> None:
        from scripts.train_laya import parse_args as parse_laya_args
        from scripts.train_laya_t0 import parse_args as parse_t0_args

        a1 = parse_laya_args(["--data-dir", "/tmp/d", "--models-dir", "/tmp/m", "--micro-batch", "16", "--no-lock"])
        self.assertEqual(str(a1.data_dir).replace("\\", "/"), "/tmp/d")
        self.assertEqual(str(a1.models_dir).replace("\\", "/"), "/tmp/m")
        self.assertEqual(a1.micro_batch, 16)
        self.assertTrue(a1.no_lock)

        a2 = parse_t0_args(
            [
                "--data-dir",
                "/tmp/d",
                "--models-dir",
                "/tmp/m",
                "--skip-sync",
                "--no-reload",
                "--epochs",
                "5",
            ]
        )
        self.assertTrue(a2.skip_sync)
        self.assertTrue(a2.no_reload)
        self.assertEqual(a2.epochs, 5)


if __name__ == "__main__":
    unittest.main()
