from __future__ import annotations

import unittest

from app.analytics.microstructure import analyze_intraday_microstructure
from app.analytics.sentiment import (
    compute_bull_bear_analysis,
    compute_turnover_forecast,
    get_trading_session_status,
)
from app.main import _ApiOnlyCors, app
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
        self.assertEqual([p.name for p in mgr._get_order("backup")], ["tencent"])
        self.assertEqual([p.name for p in mgr._get_order("primary")], ["fuyao", "tencent"])

        # Simulate Fuyao cooldown or disabled -> prefer='primary' falls back to tencent
        mgr.metrics["fuyao"].cooldown_until = time.monotonic() + 120
        self.assertEqual([p.name for p in mgr._get_order("primary")], ["tencent"])

    def test_fuyao_provider_code_norm_and_offline_graceful(self) -> None:
        import asyncio
        from app.providers.fuyao import FuyaoProvider, to_thscode

        self.assertEqual(to_thscode("600519"), "600519.SH")
        self.assertEqual(to_thscode("300750"), "300750.SZ")
        self.assertEqual(to_thscode("000001"), "000001.SH")
        self.assertEqual(to_thscode("399006"), "399006.SZ")

        prov = FuyaoProvider(api_key="")
        self.assertFalse(prov.enabled)
        hc = asyncio.run(prov.health_check())
        self.assertFalse(hc["ok"])
        asyncio.run(prov.close())

    def test_tencent_watchlist_single_batch_outer_inner_estimate(self) -> None:
        import asyncio
        from unittest import mock
        from app.providers.backup import TencentProvider

        prov = TencentProvider()
        self.assertLessEqual(prov.tick_max_init_pages, 35)
        self.assertLessEqual(prov.tick_concurrency, 3)

        fake_parts = [""] * 40
        fake_parts[1] = "贵州茅台"
        fake_parts[3] = "1500.00"
        fake_parts[7] = "12000"  # outer
        fake_parts[8] = "10000"  # inner
        fake_parts[31] = "15.00"
        fake_parts[32] = "1.01"
        fake_parts[37] = "330000"  # amount in 万元
        fake_parts[38] = "0.25"

        with mock.patch.object(prov, "_fetch_qq_quotes", new=mock.AsyncMock(return_value={"sh600519": fake_parts})) as mock_qq:
            rows = asyncio.run(prov.fetch_watchlist(["600519"]))
        mock_qq.assert_awaited_once_with(["sh600519"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["main_net"], 300_000_000.0)
        self.assertAlmostEqual(rows[0]["main_ratio"], 9.09, places=2)
        asyncio.run(prov.close())

    def test_kline_provider_index_5m_and_stale_fallback(self) -> None:
        import asyncio
        import httpx
        from unittest import mock
        from app.providers.futures import FuturesAndKLineProvider

        prov = FuturesAndKLineProvider()
        payload = {
            "data": {
                "sh000852": {
                    "qt": {"sh000852": ["1", "中证1000"]},
                    "m5": [
                        ["202612241455", "6100.0", "6110.0", "6112.0", "6098.0", "12345"],
                        ["202612241500", "6110.0", "6120.0", "6125.0", "6108.0", "23456"],
                    ],
                }
            }
        }
        fake_resp = httpx.Response(200, json=payload)

        async def _run():
            try:
                with mock.patch.object(prov, "_get_with_retry", new=mock.AsyncMock(return_value=fake_resp)):
                    name, bars = await prov.fetch_index_5m_klines("000852", limit=60, force=True)
                self.assertEqual(name, "中证1000")
                self.assertEqual(len(bars), 2)
                self.assertEqual(bars[-1]["time"], "15:00")
                # Force refresh failure -> falls back to stale cache
                with mock.patch.object(prov, "_get_with_retry", new=mock.AsyncMock(side_effect=RuntimeError("boom"))):
                    name2, bars2 = await prov.fetch_index_5m_klines("000852", limit=60, force=True)
                self.assertEqual(name2, "中证1000")
                self.assertEqual(len(bars2), 2)
            finally:
                await prov.close()

        asyncio.run(_run())

    def test_train_scripts_cli_args_compatible(self) -> None:
        from scripts.train_gbdt_t0 import parse_args as parse_gbdt_args

        a2 = parse_gbdt_args(
            [
                "--data-dir",
                "/tmp/d",
                "--models-dir",
                "/tmp/m",
                "--skip-sync",
                "--no-reload",
                "--n-trees",
                "40",
            ]
        )
        self.assertTrue(a2.skip_sync)
        self.assertTrue(a2.no_reload)
        self.assertEqual(a2.n_trees, 40)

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
            'v_detail_data_sh600519=[0,"'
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

    def test_single_flight_and_monotonic_cooldown(self) -> None:
        import asyncio

        mgr = DualChannelManager(cooldown_seconds=60, fail_threshold=2)
        calls = 0

        async def _slow_fetch(_provider):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            return {"ok": True}

        async def _run():
            return await asyncio.gather(
                *[
                    mgr.execute("并发测试", _slow_fetch, cache_key="sf_key", ttl=10.0, prefer="backup")
                    for _ in range(5)
                ]
            )

        results = asyncio.run(_run())
        self.assertEqual(calls, 1)
        self.assertEqual(len(results), 5)

    def test_intraday_t0_atr_includes_prev_close_and_gap_down(self) -> None:
        from app.analytics.intraday_t0 import analyze_5m_t0_signal

        bars = []
        for i in range(25):
            bars.append(
                {
                    "time": f"10:{i:02d}",
                    "open": 20.0,
                    "high": 20.1,
                    "low": 19.9,
                    "close": 20.0,
                    "volume": 1000.0,
                }
            )
        # Sharp gap down on the last bar: pre_close=20.0, bar range=[18.9, 19.0] -> TR=1.1
        bars[-1] = {"time": "10:25", "open": 19.0, "high": 19.0, "low": 18.9, "close": 18.95, "volume": 3000.0}
        sig = analyze_5m_t0_signal("600519", "贵州茅台", bars)
        # Without gap-down term atr5=0.20 (0.65*atr5=0.13); with gap-down TR=1.1, atr5=0.29 (0.65*atr5=0.19)
        self.assertGreaterEqual(sig["levels"]["low_buy_ref"] - sig["levels"]["stop_loss_ref"], 0.18)

    def test_trade_cal_holiday_detection_and_fallback(self) -> None:
        import json
        import tempfile
        from datetime import datetime
        from pathlib import Path
        from app.analytics.sentiment import get_trading_session_status, is_trading_day

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cal_file = Path(tmp) / "trade_cal.json"
            cal_file.write_text(
                json.dumps(
                    {
                        "rows": [
                            {"cal_date": "20261001", "is_open": 0},
                            {"cal_date": "20261009", "is_open": 1},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            # 2026-10-01 is Thursday (weekday=3) but National Day holiday
            hol_dt = datetime(2026, 10, 1, 10, 15, 0)
            self.assertEqual(is_trading_day(hol_dt, cal_path=cal_file), (False, "holiday"))
            sess_hol = get_trading_session_status(hol_dt, cal_path=cal_file)
            self.assertEqual(sess_hol["code"], "closed")
            self.assertIn("法定节假日", sess_hol["label"])

            open_dt = datetime(2026, 10, 9, 10, 15, 0)
            self.assertEqual(is_trading_day(open_dt, cal_path=cal_file), (True, "open"))
            self.assertEqual(get_trading_session_status(open_dt, cal_path=cal_file)["code"], "trading")

            # Missing calendar falls back to weekday
            missing_cal = Path(tmp) / "missing.json"
            self.assertEqual(is_trading_day(hol_dt, cal_path=missing_cal), (True, "open"))

    def test_bull_bear_analysis_fuyao_estimated_breadth_with_exact_limits(self) -> None:
        indices = [{"code": "000001", "pct": 0.0}, {"code": "399001", "pct": 0.0}, {"code": "399006", "pct": 0.0}, {"code": "000852", "pct": 0.0}]
        breadth = {"up_ratio": 70.0, "limit_up": 80, "limit_down": 20, "estimated": True, "limit_exact": True}
        res = compute_bull_bear_analysis(indices, breadth, {"main": 0.0}, {"inflow": []})
        dims = {d["name"]: d["score"] for d in res["dimensions"]}
        # Breadth uses smoothed 0.95 factor: 50 + (70 - 50) * 0.95 = 69.0
        self.assertEqual(dims["市场广度"], 69.0)
        # Exact limit-up/down ratio still used for consensus: 80 / 100 * 100 = 80.0
        self.assertEqual(dims["涨停生态"], 80.0)

    def test_bull_bear_analysis_etf_ratio_and_seal_rate(self) -> None:
        indices = [
            {"code": "000001", "pct": 0.8},
            {"code": "399001", "pct": 1.0},
            {"code": "399006", "pct": 1.2},
            {"code": "000300", "pct": 0.6},
            {"code": "000852", "pct": 1.4},
        ]
        breadth = {"up_ratio": 75.0, "limit_up": 80, "limit_down": 5, "seal_rate_pct": 85.0, "estimated": True, "limit_exact": True}
        flow_summary = {"main": 12e8, "etf_net_ratio": 5.0, "recent_15m_delta": 3e8}
        res = compute_bull_bear_analysis(indices, breadth, flow_summary)
        dims = {d["name"]: d["score"] for d in res["dimensions"]}
        self.assertEqual(dims["宽基资金"], 69.9)
        self.assertGreater(dims["涨停生态"], 85.0)
        self.assertEqual(res["style"]["label"], "中小盘 / 题材占优")

    def test_training_store_t0_daily_signals_dedup_and_query(self) -> None:
        import tempfile
        from pathlib import Path
        from app.analytics.training_store import TrainingStore

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "test.db"
            store = TrainingStore(db_path=db_path)

            sig = {
                "time": "10:15",
                "code": "600519",
                "name": "贵州茅台",
                "action": "强低吸信号",
                "action_type": "buy",
                "win_rate": 93,
                "price": 15.20,
                "advice_text": "建议低吸点位：15.10 ~ 15.25",
                "reasons": ["建议低吸点位：15.10 ~ 15.25", "5m触及布林下轨", "5m RSI6=18 深度超卖"],
            }
            self.assertTrue(store.record_t0_signal(sig))
            self.assertFalse(store.record_t0_signal(sig))

            rows = store.get_today_t0_signals()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["code"], "600519")
            self.assertEqual(rows[0]["action_type"], "buy")
            self.assertEqual(rows[0]["win_rate"], 93)
            self.assertIn("5m触及布林下轨", rows[0]["reasons"])

    def test_main_app_cors_and_lifespan_probes_engines(self) -> None:
        from starlette.middleware.cors import CORSMiddleware
        from unittest import mock
        from fastapi.testclient import TestClient

        cors_mw = [m for m in app.user_middleware if issubclass(m.cls, CORSMiddleware)]
        self.assertTrue(cors_mw)
        # 页面路由（含本地令牌的 HTML）不得输出 CORS 头，仅 /api/* 允许跨域
        self.assertTrue(issubclass(cors_mw[0].cls, _ApiOnlyCors))
        self.assertNotIn("allow_origins", cors_mw[0].kwargs)
        self.assertIn("allow_origin_regex", cors_mw[0].kwargs)

        with mock.patch("app.main.ai_engine.probe", new=mock.AsyncMock(return_value=None)) as mock_ai_probe:
            with TestClient(app):
                mock_ai_probe.assert_awaited_once()

    def test_intraday_page_blocks_cross_site_embed_and_hides_token(self) -> None:
        """盘中首页无需令牌：必须拦截外部网页的图片/iframe 触发，且不得跨域可读"""
        from fastapi.testclient import TestClient

        client = TestClient(app)
        token = app.state.api_token
        # 外部网页 <img src="http://127.0.0.1:8787/"> 不带 Origin，靠 Sec-Fetch-* 拦截
        for headers in (
            {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "image"},
            {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "iframe"},
            {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Dest": "image"},
        ):
            res = client.get("/", headers=headers)
            self.assertEqual(res.status_code, 403, headers)

        # 正常打开 / 外壳同站 iframe 嵌入（含大写 Referer）：放行，且页面不输出 CORS 头（令牌不可被跨域读走）
        for headers in (
            {},
            {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Dest": "iframe"},
            {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "iframe", "Referer": "HTTP://LOCALHOST:8765/"},
            {"Origin": "http://localhost:3000"},
        ):
            res = client.get("/", headers=headers)
            self.assertEqual(res.status_code, 200, headers)
            self.assertIsNone(res.headers.get("access-control-allow-origin"), headers)

        # /api/* 仍允许本地 Origin 跨域携带令牌访问
        res_api = client.get(
            "/api/channels/status",
            headers={"Origin": "http://localhost:3000", "X-Local-Token": token},
        )
        self.assertEqual(res_api.status_code, 200)
        self.assertEqual(res_api.headers.get("access-control-allow-origin"), "http://localhost:3000")
        # 含非 ASCII 字符的令牌返回 403 而不是 500（/api/channels/status 本身免令牌，需换需鉴权的接口）
        res_bad = client.get("/api/ai/status", headers={"X-Local-Token": b"caf\xe9"})
        self.assertEqual(res_bad.status_code, 403)

    def test_fuyao_limit_stats_shared_and_nonempty_timeout_error(self) -> None:
        import asyncio
        import httpx
        from app.providers.fuyao import FuyaoProvider

        prov = FuyaoProvider(timeout=1.5, api_key="test-key")
        call_counts: dict[str, int] = {}

        async def _fake_get(path: str, params=None, retries: int = 2):
            call_counts[path] = call_counts.get(path, 0) + 1
            if path == "/api/a-share-index/prices/snapshot":
                return {"item": [{"thscode": "000001.SH", "last_price": 3400.0, "price_change": 10.0, "price_change_ratio_pct": 0.3, "prev_price": 3390.0, "volume": 1e8, "turnover": 4e11}]}
            if path == "/api/a-share/special-data/limit-up-statistics":
                return {"trade_date": "2026-12-18", "limit_up_stock_count": 55, "open_stock_count": 12, "seal_rate": 0.82, "exact_boards": [{"board_num": 4}]}
            if path == "/api/a-share/special-data/limit-down-pool":
                return {"pagination": {"total": 3}, "item": []}
            if path == "/api/a-share/special-data/limit-up-pool":
                return {"item": []}
            if path == "/api/a-share/special-data/anomaly-analysis-list":
                return {"item": []}
            raise AssertionError(f"Unexpected path: {path}")

        prov._get = _fake_get  # type: ignore[method-assign]
        try:
            async def _run():
                idx_res = await prov.fetch_indices_and_breadth()
                pulse_res = await prov.fetch_market_pulse(force=False)
                return idx_res, pulse_res

            idx_res, pulse_res = asyncio.run(_run())
            self.assertEqual(idx_res["breadth"]["limit_up"], 55)
            self.assertEqual(pulse_res["stats"]["limit_down"], 3)
            self.assertEqual(call_counts.get("/api/a-share/special-data/limit-up-statistics"), 1)
            self.assertEqual(call_counts.get("/api/a-share/special-data/limit-down-pool"), 1)

            mgr = DualChannelManager(cooldown_seconds=60, fail_threshold=2)
            mgr.primary.enabled = True

            async def _raise_timeout(_p):
                raise httpx.ReadTimeout("")

            with self.assertRaises(RuntimeError):
                asyncio.run(mgr.execute("超时测试", _raise_timeout, prefer="primary", allow_fallback=False))
            self.assertIn("ReadTimeout", mgr.metrics["fuyao"].last_error or "")
        finally:
            asyncio.run(prov.close())

    def test_fuyao_504_fails_fast_without_retry(self) -> None:
        import asyncio
        import httpx
        from app.providers.fuyao import FuyaoProvider

        prov = FuyaoProvider(timeout=1.5, api_key="test-key")
        calls = 0

        async def _fake_client_get(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            return httpx.Response(504, text="504 Gateway Time-out")

        prov._client.get = _fake_client_get  # type: ignore[method-assign]
        try:
            with self.assertRaises(RuntimeError) as ctx:
                asyncio.run(prov._get("/api/a-share-index/prices/snapshot"))
            self.assertEqual(calls, 1)
            self.assertIn("504", str(ctx.exception))
        finally:
            asyncio.run(prov.close())

    def test_cooldown_and_backup_mode_skip_pulse_and_news(self) -> None:
        import asyncio
        import time
        from unittest import mock
        from app.main import get_fuyao_pulse, manager
        from app.providers.news import BreakingNewsProvider

        old_mode = manager.mode
        old_enabled = manager.primary.enabled
        old_cooldown = manager.metrics[manager.primary.name].cooldown_until
        old_pulse_cache = manager.primary._pulse_cache
        try:
            manager.primary.enabled = True
            manager.mode = "auto"
            manager.metrics[manager.primary.name].cooldown_until = time.monotonic() + 120.0
            self.assertFalse(manager.is_primary_available())

            cached_payload = {
                "source": "fuyao",
                "stats": {"limit_up": 42, "limit_down": 2, "broken_limit": 8, "seal_rate_pct": 84.0, "max_board": 5},
                "ladder": [],
                "anomalies": [],
            }
            manager.primary._pulse_cache = (time.monotonic() + 30.0, cached_payload)
            manager.primary._pulse_cached_at = time.monotonic() - 125.0

            with mock.patch.object(manager.primary, "fetch_market_pulse", side_effect=AssertionError("should not call fuyao")):
                res_cool = asyncio.run(get_fuyao_pulse(force=True))
            self.assertTrue(res_cool["stale"])
            self.assertIn("冷却", res_cool["paused_reason"])
            self.assertEqual(res_cool["stats"]["limit_up"], 42)
            # 降级缓存必须带缓存时长，前端据此提示“N 分钟前”
            self.assertTrue(120 <= res_cool["cache_age_sec"] <= 130)
            # 若 _pulse_cached_at 未初始化（<=0），应返回 None 而不是开机时长
            manager.primary._pulse_cached_at = 0.0
            _, uninit_age = manager.primary.get_cached_pulse()
            self.assertIsNone(uninit_age)
            manager.primary._pulse_cached_at = time.monotonic() - 125.0

            manager.metrics[manager.primary.name].cooldown_until = 0.0
            manager.mode = "backup"
            self.assertFalse(manager.is_primary_available())
            with mock.patch.object(manager.primary, "fetch_market_pulse", side_effect=AssertionError("should not call fuyao")):
                res_bak = asyncio.run(get_fuyao_pulse(force=False))
            self.assertTrue(res_bak["stale"])
            self.assertIn("仅腾讯财经", res_bak["paused_reason"])

            news_prov = BreakingNewsProvider(fuyao_provider=manager.primary, channel_manager=manager)
            news_prov._last_items = [{"id": "n1", "ai": {"important": True}}]
            try:
                with mock.patch.object(manager.primary, "fetch_flash_news", side_effect=AssertionError("should not call fuyao")):
                    news_items = asyncio.run(news_prov.fetch_latest(limit=5, important_only=True))
                self.assertEqual(len(news_items), 1)
                self.assertEqual(news_items[0]["id"], "n1")
            finally:
                asyncio.run(news_prov.close())
        finally:
            manager.mode = old_mode
            manager.primary.enabled = old_enabled
            manager.metrics[manager.primary.name].cooldown_until = old_cooldown
            manager.primary._pulse_cache = old_pulse_cache

    def test_watchlist_fuyao_no_backup_fallback_error(self) -> None:
        import asyncio
        from unittest import mock
        from app.main import get_watchlist, manager

        old_mode = manager.mode
        old_enabled = manager.primary.enabled
        old_p_metric = dict(manager.metrics[manager.primary.name].__dict__)
        old_b_metric = dict(manager.metrics[manager.backup.name].__dict__)
        try:
            manager.mode = "auto"
            manager.primary.enabled = True
            manager.metrics[manager.primary.name].cooldown_until = 0.0
            before_backup_err = manager.metrics[manager.backup.name].error_count

            with (
                mock.patch.object(manager.primary, "fetch_watchlist_quotes", side_effect=RuntimeError("Fuyao HTTP 504")),
                mock.patch.object(manager.backup, "fetch_watchlist", return_value=[{"code": "600519", "name": "贵州茅台", "price": 1500.0, "pct": 0.5}]),
            ):
                res = asyncio.run(get_watchlist(codes="600519", force=True))
            self.assertEqual(len(res["items"]), 1)
            self.assertEqual(res["channel"], "tencent")
            self.assertEqual(manager.metrics[manager.backup.name].error_count, before_backup_err)
        finally:
            manager.mode = old_mode
            manager.primary.enabled = old_enabled
            for k, v in old_p_metric.items():
                setattr(manager.metrics[manager.primary.name], k, v)
            for k, v in old_b_metric.items():
                setattr(manager.metrics[manager.backup.name], k, v)

    def test_force_refresh_overwrites_cache(self) -> None:
        import asyncio

        mgr = DualChannelManager(cooldown_seconds=60, fail_threshold=2)
        seq = 0

        async def _fetch(_provider):
            nonlocal seq
            seq += 1
            return {"seq": seq}

        async def _run():
            v1, _ = await mgr.execute("测试", _fetch, cache_key="k1", ttl=10.0, prefer="backup", force=False)
            v2, _ = await mgr.execute("测试", _fetch, cache_key="k1", ttl=10.0, prefer="backup", force=True)
            v3, _ = await mgr.execute("测试", _fetch, cache_key="k1", ttl=10.0, prefer="backup", force=False)
            return v1, v2, v3

        v1, v2, v3 = asyncio.run(_run())
        self.assertEqual(v1["seq"], 1)
        self.assertEqual(v2["seq"], 2)
        self.assertEqual(v3["seq"], 2)

    def test_fuyao_news_failure_gracefully_returns_cache_or_empty(self) -> None:
        import asyncio
        from app.providers.news import BreakingNewsProvider

        class _FakeFuyao:
            enabled = True

            async def fetch_flash_news(self, limit: int = 20, important_only: bool = False):
                raise RuntimeError("fuyao down")

        prov = BreakingNewsProvider(fuyao_provider=_FakeFuyao())
        self.assertEqual(asyncio.run(prov.fetch_latest(limit=5, important_only=True)), [])
        prov._last_items = [
            {"id": "1", "ai": {"important": True}},
            {"id": "2", "ai": {"important": False}},
        ]
        self.assertEqual(len(asyncio.run(prov.fetch_latest(limit=5, important_only=True))), 1)
        self.assertEqual(len(asyncio.run(prov.fetch_latest(limit=5, important_only=False))), 2)
        asyncio.run(prov.close())

    def test_intraday_local_token_and_host_guard(self) -> None:
        from unittest import mock
        from fastapi.testclient import TestClient

        with mock.patch("app.main.ai_engine.probe", new=mock.AsyncMock(return_value=None)):
            with TestClient(app) as client:
                self.assertEqual(client.get("/api/channels/status").status_code, 200)
                self.assertEqual(client.get("/api/ai/status").status_code, 403)
                self.assertEqual(
                    client.get("/api/ai/status", headers={"X-Local-Token": app.state.api_token, "Host": "evil.com"}).status_code,
                    403,
                )
                self.assertEqual(
                    client.get("/api/ai/status", headers={"X-Local-Token": app.state.api_token}).status_code,
                    200,
                )

    def test_atomic_io_no_tmp_leak(self) -> None:
        """atomic_write_json 序列化失败不留 .tmp"""
        import tempfile
        from pathlib import Path
        from app.atomic_io import atomic_write_json

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad_target = tmp_dir / "bad.json"
            with self.assertRaises(TypeError):
                atomic_write_json(bad_target, {"bad": object()})
            self.assertFalse(bad_target.exists())
            self.assertEqual(list(tmp_dir.glob("*.tmp")), [])

    def test_manager_swr_returns_stale_and_refreshes_background(self) -> None:
        """SWR 软过期窗口内应立即返回旧缓存并在后台静默刷新。"""
        import asyncio

        mgr = DualChannelManager(cooldown_seconds=60, fail_threshold=2)
        seq = 0

        async def _fetch(_provider):
            nonlocal seq
            seq += 1
            await asyncio.sleep(0.02)
            return {"seq": seq}

        async def _run():
            try:
                v1, _ = await mgr.execute(
                    "SWR测试", _fetch, cache_key="swr1", ttl=0.04, stale_ttl=5.0, prefer="backup"
                )
                await asyncio.sleep(0.06)
                v2, _ = await mgr.execute(
                    "SWR测试", _fetch, cache_key="swr1", ttl=0.04, stale_ttl=5.0, prefer="backup"
                )
                await asyncio.sleep(0.06)
                v3, _ = await mgr.execute(
                    "SWR测试", _fetch, cache_key="swr1", ttl=5.0, stale_ttl=5.0, prefer="backup"
                )
                return v1, v2, v3
            finally:
                await mgr.close()

        v1, v2, v3 = asyncio.run(_run())
        self.assertEqual(v1["seq"], 1)
        self.assertEqual(v2["seq"], 1)
        self.assertEqual(v3["seq"], 2)

    def test_manager_timeout_falls_back_to_stale_cache(self) -> None:
        """单通道刷新超时且存在有效 stale 缓存时应降级返回缓存而不抛错。"""
        import asyncio

        mgr = DualChannelManager(cooldown_seconds=60, fail_threshold=2)
        slow_mode = False

        async def _fetch(_provider):
            if slow_mode:
                await asyncio.sleep(0.3)
                return {"val": "new"}
            return {"val": "cached"}

        async def _run():
            nonlocal slow_mode
            try:
                v1, _ = await mgr.execute(
                    "超时兜底测试", _fetch, cache_key="to1", ttl=0.05, stale_ttl=5.0, prefer="backup", timeout=0.1
                )
                slow_mode = True
                v2, _ = await mgr.execute(
                    "超时兜底测试", _fetch, cache_key="to1", ttl=0.05, stale_ttl=5.0, prefer="backup", force=True, timeout=0.05
                )
                return v1, v2
            finally:
                await mgr.close()

        v1, v2 = asyncio.run(_run())
        self.assertEqual(v1["val"], "cached")
        self.assertEqual(v2["val"], "cached")

    def test_news_endpoint_and_learning_routes_removed(self) -> None:
        """新闻接口不再包含 Laya 字段，且 /api/learning/* 路由已全部移除。"""
        from unittest import mock
        from fastapi.testclient import TestClient

        paths = {route.path for route in app.routes}
        self.assertFalse(any(p.startswith("/api/learning/") for p in paths), paths)

        sample_news = [
            {
                "id": "n100",
                "time": "10:10:00",
                "title": "测试快讯",
                "content": "测试正文",
                "raw_text": "测试正文",
                "ai": {"important": True, "sentiment": "bull", "label": "偏利多", "sectors": [], "reason": "规则"},
            }
        ]
        client = TestClient(app)
        headers = {"X-Local-Token": app.state.api_token}
        with mock.patch("app.main.news_provider.fetch_latest", new=mock.AsyncMock(return_value=sample_news)), \
             mock.patch("app.main.ai_engine.enrich_news_with_llm", new=mock.AsyncMock(return_value=sample_news)) as mock_enrich:
            res = client.get("/api/news?limit=10&important_only=true", headers=headers)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertNotIn("learning_stats", body)
        self.assertNotIn("laya_status", body)
        self.assertNotIn("human_label", body["items"][0])
        mock_enrich.assert_awaited_once()

    def test_t0_scan_uses_gbdt_t0_filter(self) -> None:
        """分时图 5m T+0 扫描接口使用 GBDT 候选过滤，不再调用 Laya 服务。"""
        from unittest import mock
        from fastapi.testclient import TestClient

        bars = [
            {
                "time": f"10:{i:02d}",
                "open": 10.0,
                "high": 10.1,
                "low": 9.9,
                "close": 10.0,
                "volume": 1000.0,
            }
            for i in range(30)
        ]
        mock_gbdt_res = {
            "in_candidate": False,
            "side": "neutral",
            "prob": None,
            "prob_pct": None,
            "passed": False,
            "strong": False,
            "pass_threshold": 0.44,
            "base_rate": 0.36,
            "engine": "GBDT(t0)",
        }
        client = TestClient(app)
        headers = {"X-Local-Token": app.state.api_token}
        with mock.patch("app.main.futures_provider.fetch_index_5m_klines", new=mock.AsyncMock(return_value=("中证1000", bars))), \
             mock.patch("app.main.futures_provider.fetch_stock_5m_klines", new=mock.AsyncMock(return_value=("贵州茅台", bars))), \
             mock.patch("app.main.gbdt_t0_filter.predict", return_value=mock_gbdt_res) as mock_predict, \
             mock.patch("app.main.gbdt_t0_filter.get_status", return_value={"ready": True, "trained_at": "2026-12-26", "pass_threshold": 0.44, "metrics": {}}), \
             mock.patch("app.main.training_store.get_today_t0_signals", return_value=[]):
            res = client.get("/api/t0/scan?index_code=000852&stock_code=600519&watchlist=600519", headers=headers)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["index_code"], "000852")
        self.assertNotIn("laya_status", body)
        self.assertNotIn("learning_stats", body)
        self.assertTrue(body["gbdt_status"]["ready"])
        self.assertGreaterEqual(mock_predict.call_count, 2)
        self.assertIn("GBDT(t0)", body["im"]["engine"])
        self.assertIn("GBDT(t0)", body["focus_stock"]["engine"])

    def test_primary_mode_routes_backup_only_capabilities_to_backup(self) -> None:
        mgr = DualChannelManager(cooldown_seconds=180, fail_threshold=2)
        mgr.primary.enabled = True
        mgr.set_mode("primary")
        self.assertEqual([p.name for p in mgr._get_order("primary")], ["fuyao"])
        self.assertEqual([p.name for p in mgr._get_order("backup")], ["tencent"])

    def test_dashboard_degrades_gracefully_without_sub_channels(self) -> None:
        from unittest import mock
        from fastapi.testclient import TestClient

        idx_breadth = {
            "indices": [
                {"code": "000001", "name": "上证指数", "pct": 1.0, "volume": 100.0},
                {"code": "399001", "name": "深证成指", "pct": 1.2, "volume": 120.0},
                {"code": "000852", "name": "中证1000", "pct": -0.5, "volume": 80.0},
            ],
            "breadth": {"up": 0, "down": 0, "flat": 0, "total": 0, "up_ratio": 50.0, "total_turnover": 1e12, "limit_up": 50, "limit_down": 2, "seal_rate_pct": 82.0, "limit_exact": True},
        }

        async def _fake_exec(action, fn, cache_key=None, **kwargs):
            if cache_key == "indices":
                return idx_breadth, "fuyao"
            raise RuntimeError("transient error")

        client = TestClient(app)
        headers = {"X-Local-Token": app.state.api_token}
        with mock.patch("app.main.manager.execute", side_effect=_fake_exec), \
             mock.patch("app.main._fetch_top_etfs_safe", new=mock.AsyncMock(return_value=([], "none"))), \
             mock.patch("app.main._fetch_trend_safe", new=mock.AsyncMock(return_value=({"code": "000852", "name": "中证1000", "pre_close": 0.0, "points": []}, "none"))), \
             mock.patch("app.main._fetch_stock_ticks_safe", new=mock.AsyncMock(return_value={"ticks": [], "pre_close": 0.0, "source": "none"})), \
             mock.patch("app.main._get_yesterday_volume_cached", new=mock.AsyncMock(return_value=100.0)):
            res = client.get("/api/dashboard?index_code=000852&stock_code=600519", headers=headers)

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["breadth"]["total"], 3)
        self.assertEqual(body["breadth"]["up"], 2)
        self.assertEqual(body["breadth"]["down"], 1)
        self.assertTrue(body["breadth"]["estimated"])
        self.assertNotIn("sub_channels", body["channel_status"])
        self.assertEqual(body["data_sources"]["indices"], "fuyao")

    def test_record_market_flow_series_real_15m_window_and_skip_empty(self) -> None:
        from datetime import datetime as dt_cls
        import app.main as main_mod

        today = dt_cls.now().strftime("%Y-%m-%d")
        old_bucket = main_mod._intraday_flow_points.get(today)
        try:
            main_mod._intraday_flow_points[today] = {
                "10:00": {"time": "10:00", "main": 100.0, "super": 0.0, "large": 0.0, "medium": 0.0, "small": 0.0},
                "10:10": {"time": "10:10", "main": 200.0, "super": 0.0, "large": 0.0, "medium": 0.0, "small": 0.0},
                "10:15": {"time": "10:15", "main": 350.0, "super": 0.0, "large": 0.0, "medium": 0.0, "small": 0.0},
            }
            # allow_record=False 时不得写入 0.0 归零点
            out = main_mod._record_market_flow_series(
                {"summary": {"main": 0.0}, "series": []},
                allow_record=False,
            )
            self.assertEqual(len(out["series"]), 3)
            self.assertEqual(out["summary"]["recent_15m_delta"], 250.0)
            self.assertTrue(out["summary"]["has_intraday_series"])
        finally:
            if old_bucket is None:
                main_mod._intraday_flow_points.pop(today, None)
            else:
                main_mod._intraday_flow_points[today] = old_bucket

    def test_fuyao_limit_exact_false_on_stats_failure_and_skips_missing_index(self) -> None:
        import asyncio
        from app.providers.fuyao import FuyaoProvider

        prov = FuyaoProvider(timeout=1.5, api_key="test-key")

        async def _fake_get(path: str, params=None, retries: int = 2):
            if path == "/api/a-share-index/prices/snapshot":
                return {
                    "item": [
                        {
                            "thscode": "000001.SH",
                            "last_price": 3400.0,
                            "price_change": 10.0,
                            "price_change_ratio_pct": 0.3,
                            "prev_price": 3390.0,
                            "volume": 1e8,
                            "turnover": 4e11,
                        }
                    ]
                }
            raise RuntimeError("stats unavailable")

        prov._get = _fake_get  # type: ignore[method-assign]
        try:
            res = asyncio.run(prov.fetch_indices_and_breadth())
            self.assertEqual([x["code"] for x in res["indices"]], ["000001"])
            self.assertFalse(res["breadth"]["limit_exact"])
            self.assertIn("暂不可用", res["breadth"]["note"])
        finally:
            asyncio.run(prov.close())

    def test_tencent_search_stocks_preserves_utf8_and_decodes_escapes(self) -> None:
        import asyncio
        import httpx
        from unittest import mock
        from app.providers.backup import TencentProvider

        prov = TencentProvider()
        raw_text = 'v_hint="sh~600519~贵州\\u8305\\u53f0~gzmt~GP^sz~300750~宁德时代~ndsd~GP";'
        fake_resp = httpx.Response(200, text=raw_text)
        try:
            with mock.patch.object(prov, "_get_with_retry", new=mock.AsyncMock(return_value=fake_resp)):
                items = asyncio.run(prov.search_stocks("mt", limit=5))
            self.assertEqual([x["name"] for x in items], ["贵州茅台", "宁德时代"])
        finally:
            asyncio.run(prov.close())


if __name__ == "__main__":
    unittest.main()
