from __future__ import annotations

import unittest

from app.analytics.microstructure import analyze_intraday_microstructure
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
        self.assertIn("/api/microstructure", paths)
        self.assertIn("/api/fuyao/pulse", paths)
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

    def test_smart_split_routing_prefers_backup_by_default(self) -> None:
        import time

        mgr = DualChannelManager(cooldown_seconds=180, fail_threshold=2)
        mgr.primary.enabled = True
        self.assertEqual([p.name for p in mgr._get_order("backup")], ["tencent_sina"])
        self.assertEqual([p.name for p in mgr._get_order("primary")], ["fuyao", "tencent_sina"])

        # Simulate Fuyao cooldown or disabled -> prefer='primary' falls back to tencent_sina
        mgr.metrics["fuyao"].cooldown_until = time.time() + 120
        self.assertEqual([p.name for p in mgr._get_order("primary")], ["tencent_sina"])

    def test_fuyao_provider_code_norm_and_offline_graceful(self) -> None:
        import asyncio
        from app.providers.fuyao import FuyaoProvider, to_thscode

        self.assertEqual(to_thscode("600519"), "600519.SH")
        self.assertEqual(to_thscode("300840"), "300840.SZ")
        self.assertEqual(to_thscode("000001"), "000001.SH")
        self.assertEqual(to_thscode("399006"), "399006.SZ")

        prov = FuyaoProvider(api_key="")
        self.assertFalse(prov.enabled)
        hc = asyncio.run(prov.health_check())
        self.assertFalse(hc["ok"])
        asyncio.run(prov.close())

    def test_anti_ban_rate_limits_and_sina_cooldown(self) -> None:
        import asyncio
        import time
        from app.providers.backup import TencentSinaBackupProvider

        prov = TencentSinaBackupProvider()
        self.assertLessEqual(prov.tick_max_init_pages, 35)
        self.assertLessEqual(prov.tick_concurrency, 3)

        # Verify 45s cache hit and cooldown bypass make zero network calls
        prov._sina_flow_cache["sz300840"] = (time.monotonic() + 45.0, {"main_net": 1234.0, "main_ratio": 5.6})
        hit = asyncio.run(prov._fetch_sina_stock_flow("sz300840"))
        self.assertEqual(hit["main_net"], 1234.0)

        prov._sina_cooldown_until = time.monotonic() + 120.0
        miss = asyncio.run(prov._fetch_sina_stock_flow("sh600519"))
        self.assertEqual(miss, {"main_net": 0.0, "main_ratio": 0.0})
        asyncio.run(prov.close())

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

    def test_microstructure_empty_graceful(self) -> None:
        res = analyze_intraday_microstructure([], [], pre_close=15.0)
        self.assertFalse(res["available"])
        self.assertEqual(res["zones"], [])
        self.assertEqual(res["markers"], [])

    def test_microstructure_detects_hidden_buy_and_sell(self) -> None:
        # Simulate two phases:
        # Phase 1 (09:31-09:36): price flat/slightly up, heavy main outflow -> hidden_sell
        # Phase 2 (09:40-09:45): price drifting down with net sell ticks, but L2 large inflow & small outflow -> hidden_buy
        ticks = []
        flow = []
        cum_main = 0.0
        cum_super = 0.0
        cum_large = 0.0
        cum_medium = 0.0
        cum_small = 0.0

        # Phase 1: bull-trap / dump
        for i in range(6):
            hhmm = f"09:{31 + i:02d}"
            price = 15.00 + 0.01 * (i % 2)
            ticks.append({"time": f"{hhmm}:15", "hhmm": hhmm, "price": price, "vol": 260, "trades": 8, "side": 1, "amt": price * 260 * 100})
            ticks.append({"time": f"{hhmm}:45", "hhmm": hhmm, "price": price + 0.01, "vol": 80, "trades": 16, "side": 2, "amt": (price + 0.01) * 80 * 100})
            cum_super -= 40e4
            cum_large -= 20e4
            cum_main = cum_super + cum_large
            cum_medium += 35e4
            cum_small += 25e4
            flow.append({"time": hhmm, "main": cum_main, "super": cum_super, "large": cum_large, "medium": cum_medium, "small": cum_small})

        # Quiet gap (09:37-09:39)
        for i in range(3):
            hhmm = f"09:{37 + i:02d}"
            ticks.append({"time": f"{hhmm}:30", "hhmm": hhmm, "price": 14.95, "vol": 20, "trades": 5, "side": 1, "amt": 14.95 * 20 * 100})
            flow.append({"time": hhmm, "main": cum_main, "super": cum_super, "large": cum_large, "medium": cum_medium, "small": cum_small})

        # Phase 2: price falls with net sell ticks, but L2 large orders absorb retail selling
        for i in range(6):
            hhmm = f"09:{40 + i:02d}"
            price = 14.94 - 0.03 * i
            ticks.append({"time": f"{hhmm}:12", "hhmm": hhmm, "price": price, "vol": 180, "trades": 30, "side": 1, "amt": price * 180 * 100})
            ticks.append({"time": f"{hhmm}:42", "hhmm": hhmm, "price": price, "vol": 40, "trades": 8, "side": 2, "amt": price * 40 * 100})
            cum_large += 45e4
            cum_main = cum_super + cum_large
            cum_medium += 10e4
            cum_small -= 55e4
            flow.append({"time": hhmm, "main": cum_main, "super": cum_super, "large": cum_large, "medium": cum_medium, "small": cum_small})

        # Add one high-concentration sweep buy
        ticks.append({"time": "09:46:15", "hhmm": "09:46", "price": 14.82, "vol": 360, "trades": 3, "side": 2, "amt": 14.82 * 360 * 100})
        flow.append({"time": "09:46", "main": cum_main + 30e4, "super": cum_super, "large": cum_large + 30e4, "medium": cum_medium, "small": cum_small - 30e4})

        res = analyze_intraday_microstructure(ticks, flow, pre_close=15.0)
        self.assertTrue(res["available"])
        zone_types = [z["type"] for z in res["zones"]]
        self.assertIn("hidden_sell", zone_types)
        self.assertIn("hidden_buy", zone_types)
        marker_types = [m["type"] for m in res["markers"]]
        self.assertIn("sweep_buy", marker_types)
        self.assertIn("09:42", res["minute_map"])

    def test_tencent_tick_parser_and_tick_only_mode(self) -> None:
        from app.providers.backup import parse_qq_tick_page

        raw = (
            'v_detail_data_sz300840=[0,"'
            '0/09:25:00/14.93/0.08/877/1309361/B|'
            '1/09:30:03/14.90/-0.03/400/596000/S|'
            '2/09:30:06/14.88/-0.02/250/372000/B|'
            '3/09:31:03/14.86/-0.02/320/475520/B|'
            '4/09:32:06/14.85/-0.01/350/519750/B|'
            '5/09:33:09/14.84/-0.01/380/563920/B"]'
        )
        ticks = parse_qq_tick_page(raw)
        self.assertEqual(len(ticks), 6)
        self.assertEqual(ticks[1]["side"], 1)
        self.assertEqual(ticks[2]["side"], 2)

        res = analyze_intraday_microstructure(ticks, [], pre_close=14.93, tick_source="tencent")
        self.assertTrue(res["available"])
        self.assertEqual(res["summary"]["mode"], "tick_only")
        self.assertEqual(res["summary"]["mode_label"], "腾讯逐笔")
        self.assertFalse(res["summary"]["has_l2"])
        self.assertTrue(any(z["type"] == "hidden_buy" for z in res["zones"]))
        self.assertTrue(any(m["type"] == "sweep_buy" for m in res["markers"]))


if __name__ == "__main__":
    unittest.main()
