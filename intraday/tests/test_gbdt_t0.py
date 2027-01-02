from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.analytics.gbdt_t0 import (
    FEATURE_NAMES,
    GbdtT0Filter,
    extract_5m_features_series,
    extract_5m_features_single,
    resolve_side_calibration,
)
from app.analytics.intraday_t0 import analyze_5m_t0_signal
from app.analytics.training_store import TrainingStore
from app.main import app
from scripts.train_gbdt_t0 import (
    build_candidate_samples,
    fit_platt_calibration,
    fit_side_platt_calibration,
    parse_args as parse_gbdt_args,
    resolve_target_stocks,
    run_walk_forward_cv,
    score_raw_from_model,
    should_promote_gbdt,
    split_chronological_embargo,
    train_bagged_gbdt_binary,
    train_hist_gbdt_binary,
)


def _make_bars(count: int = 40, fmt: str = "csv", drop_tail: bool = False) -> list[dict]:
    bars = []
    day = "2026-12-25"
    day_compact = "20261225"
    for i in range(count):
        hh = 9 + (35 + i * 5) // 60
        mm = (35 + i * 5) % 60
        if hh == 11 and mm > 30:
            hh = 13
            mm -= 30
        elif hh >= 12 and hh < 13:
            hh = 13
        base = 20.0 + (0.04 if i % 2 == 0 else -0.04)
        if drop_tail and i >= count - 3:
            base = 20.0 - (i - (count - 4)) * 0.45
        if fmt == "csv":
            ft = f"{day} {hh:02d}:{mm:02d}:00"
        elif fmt == "qq":
            ft = f"{day_compact}{hh:02d}{mm:02d}"
        else:
            ft = ""
        row = {
            "time": f"{hh:02d}:{mm:02d}",
            "open": base - 0.02,
            "high": base + 0.08,
            "low": base - 0.08,
            "close": base,
            "volume": 1000.0 + (i % 5) * 200.0,
        }
        if ft:
            row["full_time"] = ft
        bars.append(row)
    return bars


class GbdtT0Tests(unittest.TestCase):
    def test_feature_series_and_single_parity_across_timestamp_formats(self) -> None:
        bars_csv = _make_bars(40, fmt="csv", drop_tail=True)
        bars_qq = _make_bars(40, fmt="qq", drop_tail=True)
        series_csv = extract_5m_features_series(bars_csv)
        single_csv = extract_5m_features_single(bars_csv)
        single_qq = extract_5m_features_single(bars_qq)

        self.assertTrue(series_csv)
        self.assertIsNotNone(single_csv)
        self.assertIsNotNone(single_qq)
        self.assertEqual(len(FEATURE_NAMES), 44)
        self.assertEqual(len(single_csv["features"]), len(FEATURE_NAMES))
        for a, b, c in zip(series_csv[-1]["features"], single_csv["features"], single_qq["features"]):
            self.assertLess(abs(a - b), 1e-9)
            self.assertLess(abs(a - c), 1e-9)

        self.assertIsNone(extract_5m_features_single(_make_bars(20)))

    def test_cross_version_subset_feature_projection(self) -> None:
        bars = _make_bars(40, fmt="csv", drop_tail=True)
        row = extract_5m_features_single(bars)
        self.assertIsNotNone(row)
        v1_names = FEATURE_NAMES[:32]
        v1_model = {
            "version": 1,
            "feature_names": v1_names,
            "edges": [[] for _ in v1_names],
            "trees": [{"v": 0.5}],
            "init_score": -0.2,
            "lr": 0.1,
        }
        sc = score_raw_from_model(v1_model, row["features"])
        self.assertAlmostEqual(sc, -0.15, places=6)

    def test_bagged_gbdt_and_walk_forward_cv(self) -> None:
        X = []
        y = []
        for i in range(240):
            val = -1.0 if i % 2 == 0 else 1.0
            row = [0.0] * len(FEATURE_NAMES)
            row[0] = val + (i % 7) * 0.05
            row[34] = val * 0.8
            row[-1] = 1.0
            X.append(row)
            y.append(1 if val > 0 else 0)

        bag = train_bagged_gbdt_binary(
            X[:180], y[:180],
            n_trees=15, max_depth=2, lr=0.1, l2_lambda=2.0, min_leaf=8, min_gain=0.05,
            subsample=0.8, colsample=0.7, n_seeds=2,
            X_val_list=X[180:], y_val_list=y[180:], early_stopping_rounds=5,
        )
        self.assertEqual(bag["n_seeds"], 2)
        self.assertTrue(len(bag["trees"]) >= 2)
        self.assertAlmostEqual(bag["lr"], 0.05, places=6)

        model_dict = {
            "version": 2,
            "feature_names": list(FEATURE_NAMES),
            "edges": bag["edges"],
            "trees": bag["trees"],
            "init_score": bag["init_score"],
            "lr": bag["lr"],
            "platt_a": 1.0,
            "platt_b": 0.0,
            "base_rate": 0.5,
            "pass_threshold": 0.5,
            "strong_threshold": 0.6,
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mp = Path(tmp) / "gbdt_v2.json"
            mp.write_text(json.dumps(model_dict), encoding="utf-8")
            filt = GbdtT0Filter(model_path=mp, mtime_check_interval=0.0)
            pred = filt.predict(_make_bars(40, drop_tail=True))
            self.assertIsNotNone(pred)
            self.assertTrue(pred["in_candidate"])

        samples = [
            {
                "code": "300840",
                "full_time": f"2026-12-{(i // 40) + 10:02d} {10 + (i % 40) // 12:02d}:{(i % 12) * 5:02d}:00",
                "features": X[i],
                "label": y[i],
            }
            for i in range(len(X))
        ]
        args = parse_gbdt_args([
            "--n-trees", "10", "--max-depth", "2", "--min-leaf", "8", "--min-gain", "0.05", "--n-seeds", "2"
        ])
        wf = run_walk_forward_cv(samples, args)
        self.assertTrue(wf["folds"])
        self.assertGreaterEqual(wf["mean_auc"], 0.5)

    def test_build_candidate_samples_same_day_isolation(self) -> None:
        day1 = _make_bars(32, fmt="csv", drop_tail=True)
        day2 = _make_bars(20, fmt="csv", drop_tail=False)
        for b in day2:
            b["full_time"] = b["full_time"].replace("2026-12-25", "2026-12-28")
        combined = day1 + day2
        samples = build_candidate_samples("300840", combined, horizon_bars=6, atr_mult=1.2)
        # Last bars of day1 must not cross overnight into day2
        for s in samples:
            self.assertIn(s["label"], (0, 1))
            self.assertIn(s["cand_side"], (-1.0, 1.0))
        self.assertFalse(any(s["full_time"].startswith("2026-12-25") and s["full_time"] >= day1[-6]["full_time"] for s in samples))

    def test_train_calibrate_roundtrip_and_auto_reload(self) -> None:
        # Synthetic separable binary dataset
        X = []
        y = []
        for i in range(160):
            val = -1.0 if i < 80 else 1.0
            row = [0.0] * len(FEATURE_NAMES)
            row[0] = val + (i % 7) * 0.05
            row[-1] = 1.0
            X.append(row)
            y.append(1 if val > 0 else 0)

        booster = train_hist_gbdt_binary(
            X, y, n_trees=12, max_depth=2, lr=0.15, l2_lambda=2.0, min_leaf=10, n_bins=8
        )
        model_dict = {
            "version": 1,
            "feature_names": list(FEATURE_NAMES),
            "edges": booster["edges"],
            "trees": booster["trees"],
            "init_score": booster["init_score"],
            "lr": booster["lr"],
            "trained_at": "2026-12-26 19:45:00",
        }
        raw_scores = [score_raw_from_model(model_dict, r) for r in X]
        calib = fit_platt_calibration(raw_scores, y)
        model_dict.update(calib)
        model_dict["metrics"] = {"auc": 0.99}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mpath = Path(tmp) / "gbdt_t0.json"
            filt = GbdtT0Filter(model_path=mpath, mtime_check_interval=0.0)
            self.assertIsNone(filt.predict(_make_bars(35, drop_tail=True)))
            self.assertFalse(filt.get_status()["ready"])

            mpath.write_text(json.dumps(model_dict), encoding="utf-8")
            self.assertTrue(filt.reload())
            pred = filt.predict(_make_bars(35, drop_tail=True))
            self.assertIsNotNone(pred)
            self.assertTrue(pred["in_candidate"])
            self.assertEqual(pred["side"], "buy")
            self.assertIsNotNone(pred["prob"])
            self.assertTrue(0.0 <= pred["prob"] <= 1.0)

            # Corrupt file degrades gracefully
            mpath.write_text("{broken json", encoding="utf-8")
            self.assertFalse(filt.reload())
            self.assertIsNone(filt.predict(_make_bars(35, drop_tail=True)))

    def test_analyze_5m_t0_signal_gbdt_gating_and_legacy_compat(self) -> None:
        bars = _make_bars(35, fmt="csv", drop_tail=True)
        # Legacy path unchanged when gbdt_result is None
        legacy = analyze_5m_t0_signal("300840", "酷特智能", bars)
        self.assertEqual(legacy["engine"], "5m量化共振引擎")
        self.assertIn("rule_score", legacy)
        self.assertIn("rule_win_rate", legacy)
        self.assertIsNone(legacy["gbdt"])

        # GBDT blocks low-probability candidate signal
        blocked_gbdt = {
            "in_candidate": True,
            "side": "buy",
            "prob": 0.28,
            "prob_pct": 28,
            "passed": False,
            "strong": False,
            "pass_threshold": 0.48,
            "base_rate": 0.38,
            "engine": "GBDT(t0)",
        }
        sig_block = analyze_5m_t0_signal("300840", "酷特智能", bars, gbdt_result=blocked_gbdt)
        self.assertFalse(sig_block["alert_now"])
        self.assertEqual(sig_block["action_type"], "neutral")
        self.assertEqual(sig_block["win_rate"], 28)
        self.assertIn("GBDT过滤", sig_block["action"])
        self.assertEqual(sig_block["engine"], "5m共振 + GBDT(t0)")

        # GBDT passes & calibrates win_rate
        passed_gbdt = {
            "in_candidate": True,
            "side": "buy",
            "prob": 0.64,
            "prob_pct": 64,
            "passed": True,
            "strong": True,
            "pass_threshold": 0.48,
            "base_rate": 0.38,
            "engine": "GBDT(t0)",
        }
        sig_pass = analyze_5m_t0_signal("300840", "酷特智能", bars, gbdt_result=passed_gbdt)
        self.assertEqual(sig_pass["win_rate"], 64)
        self.assertTrue(sig_pass["rule_win_rate"] >= 70)
        self.assertTrue(sig_pass["alert_now"])
        self.assertEqual(sig_pass["action_type"], "buy")
        self.assertTrue(any("GBDT校准胜率64%" in r for r in sig_pass["reasons"]))

    def test_should_promote_gbdt_gate(self) -> None:
        bad_collapse = {"unique_preds": 1, "auc": 0.65, "base_rate": 0.38, "top20_precision": 0.55}
        self.assertFalse(should_promote_gbdt(None, bad_collapse)[0])

        bad_auc = {"unique_preds": 2, "auc": 0.51, "base_rate": 0.38, "top20_precision": 0.45}
        self.assertFalse(should_promote_gbdt(None, bad_auc)[0])

        bad_lift = {"unique_preds": 2, "auc": 0.55, "base_rate": 0.38, "top20_precision": 0.40}
        self.assertFalse(should_promote_gbdt(None, bad_lift)[0])

        good_new = {
            "unique_preds": 2,
            "auc": 0.61,
            "brier": 0.22,
            "base_rate": 0.38,
            "top20_precision": 0.51,
            "per_code": {"300840": {"count": 100, "auc": 0.61}},
        }
        self.assertTrue(should_promote_gbdt(None, good_new)[0])

        old_m = {
            "unique_preds": 2,
            "auc": 0.60,
            "brier": 0.23,
            "base_rate": 0.38,
            "top20_precision": 0.49,
            "per_code": {"300840": {"count": 100, "auc": 0.68}},
        }
        # Single-symbol regression > 0.05 blocks promotion despite higher overall AUC
        self.assertFalse(should_promote_gbdt(old_m, good_new)[0])

        old_m_ok = dict(old_m, per_code={"300840": {"count": 100, "auc": 0.60}})
        self.assertTrue(should_promote_gbdt(old_m_ok, good_new)[0])

    def test_split_chronological_embargo_respects_gap(self) -> None:
        bars = _make_bars(40, fmt="csv", drop_tail=True)
        samples = [
            {"code": "300840", "full_time": b["full_time"], "features": [], "label": i % 2}
            for i, b in enumerate(bars)
        ]
        tr, va = split_chronological_embargo(samples, train_ratio=0.7, embargo_bars=6)
        self.assertTrue(tr and va)
        self.assertGreater(va[0]["full_time"], tr[-1]["full_time"])

    def test_resolve_target_stocks_from_watchlist_and_cli(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            wl = Path(tmp) / "watchlist.md"
            wl.write_text(
                "# comment\n贵州茅台 600519 成本1500 2成仓\n300750 宁德时代\n830799 北交所\n",
                encoding="utf-8",
            )
            targets = resolve_target_stocks(watchlist_path=wl)
            self.assertEqual([c for c, _, _ in targets], ["600519", "300750"])
            self.assertEqual([m for _, m, _ in targets], ["sh", "sz"])

            cli_targets = resolve_target_stocks("000001:平安银行,600519", watchlist_path=wl)
            self.assertEqual(cli_targets, [("000001", "sz", "平安银行"), ("600519", "sh", "贵州茅台")])

            empty_wl = Path(tmp) / "missing.md"
            self.assertEqual(resolve_target_stocks(watchlist_path=empty_wl), [("600519", "sh", "贵州茅台")])

    def test_side_platt_calibration_and_inference(self) -> None:
        raw_scores = [(-0.8 if i % 2 == 0 else 0.9) for i in range(120)]
        sides = [1.0 if i < 60 else -1.0 for i in range(120)]
        # Buy side has higher win rate than sell side
        y = [
            (1 if (i % 2 == 1 or i % 6 == 0) else 0) if i < 60 else (1 if i % 2 == 1 else 0)
            for i in range(120)
        ]
        cal = fit_side_platt_calibration(raw_scores, y, sides, min_side_samples=30)
        self.assertIn("side_calibration", cal)
        self.assertIn("buy", cal["side_calibration"])
        self.assertIn("sell", cal["side_calibration"])

        model_dict = {
            "version": 3,
            "feature_names": list(FEATURE_NAMES),
            "edges": [[] for _ in FEATURE_NAMES],
            "trees": [{"v": 0.0}],
            "init_score": 0.0,
            "lr": 0.05,
            "platt_a": 1.0,
            "platt_b": 0.0,
            "base_rate": 0.35,
            "pass_threshold": 0.44,
            "strong_threshold": 0.50,
            "side_calibration": {
                "buy": {"platt_a": 1.0, "platt_b": 0.2, "base_rate": 0.40, "pass_threshold": 0.48, "strong_threshold": 0.55},
                "sell": {"platt_a": 1.0, "platt_b": -0.3, "base_rate": 0.30, "pass_threshold": 0.45, "strong_threshold": 0.52},
            },
        }
        self.assertAlmostEqual(resolve_side_calibration(model_dict, "buy")["pass_threshold"], 0.48)
        self.assertAlmostEqual(resolve_side_calibration(model_dict, "sell")["pass_threshold"], 0.45)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mp = Path(tmp) / "gbdt_side.json"
            mp.write_text(json.dumps(model_dict), encoding="utf-8")
            filt = GbdtT0Filter(model_path=mp, mtime_check_interval=0.0)
            pred = filt.predict(_make_bars(40, drop_tail=True))
            self.assertIsNotNone(pred)
            self.assertTrue(pred["in_candidate"])
            self.assertEqual(pred["side"], "buy")
            self.assertAlmostEqual(pred["pass_threshold"], 0.48)
            self.assertAlmostEqual(pred["base_rate"], 0.40)
            st = filt.get_status()
            self.assertEqual(st["side_thresholds"], {"buy": 0.48, "sell": 0.45})

    def test_training_store_live_signal_evaluation_and_summary(self) -> None:
        import sqlite3
        from datetime import date, timedelta

        d = (date.today() - timedelta(days=1)).isoformat()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db_path = Path(tmp) / "exp.db"
            kline_dir = Path(tmp) / "kline_5m"
            kline_dir.mkdir(parents=True, exist_ok=True)

            # Create legacy DB without eval_* columns to verify safe migration
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                f"""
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
                    reasons TEXT DEFAULT ''
                );
                INSERT INTO t0_daily_signals VALUES
                    ('{d}_300840_10:00_buy', '{d}', '10:00:05', '10:00', '300840', '酷特智能', '强低吸信号', 'buy', 55, 20.0, '', ''),
                    ('{d}_300840_10:40_buy', '{d}', '10:40:05', '10:40', '300840', '酷特智能', '强低吸信号', 'buy', 52, 20.0, '', ''),
                    ('{d}_300840_13:30_sell', '{d}', '13:30:05', '13:30', '300840', '酷特智能', '强高抛信号', 'sell', 54, 20.0, '', '');
                """
            )
            conn.commit()
            conn.close()

            # Build CSV where:
            # 10:00 buy -> rallies to 20.60 (+3.0%) -> tp / hit
            # 10:40 buy -> drops to 19.40 (-3.0%) -> sl / miss
            # 13:30 sell -> drops to 19.50 (+2.5% favorable) -> tp / hit
            csv_lines = ["full_time,open,high,low,close,volume"]
            def _add(hhmm: str, p: float, hi: float | None = None, lo: float | None = None) -> None:
                h = p + 0.05 if hi is None else hi
                l = p - 0.05 if lo is None else lo
                csv_lines.append(f"{d} {hhmm}:00,{p:.2f},{h:.2f},{l:.2f},{p:.2f},1000")

            for mm in ("09:50", "09:55", "10:00"):
                _add(mm, 20.0)
            _add("10:05", 20.1, hi=20.2, lo=19.98)
            _add("10:10", 20.5, hi=20.6, lo=20.1)
            for mm in ("10:15", "10:20", "10:25", "10:30", "10:35", "10:40"):
                _add(mm, 20.0)
            _add("10:45", 19.8, hi=20.02, lo=19.7)
            _add("10:50", 19.5, hi=19.8, lo=19.4)
            for mm in ("10:55", "11:00", "11:05", "11:10", "13:20", "13:25", "13:30"):
                _add(mm, 20.0)
            _add("13:35", 19.8, hi=20.02, lo=19.7)
            _add("13:40", 19.6, hi=19.8, lo=19.5)
            for mm in ("13:45", "13:50", "13:55", "14:00"):
                _add(mm, 19.5)
            (kline_dir / "300840.csv").write_text("\n".join(csv_lines), encoding="utf-8")

            store = TrainingStore(db_path=db_path)
            r1 = store.evaluate_pending_signals(kline_dir=kline_dir, horizon_bars=6, atr_mult=1.2)
            self.assertEqual(r1["checked"], 3)
            self.assertEqual(r1["newly_evaluated"], 3)
            self.assertEqual(r1["hits"], 2)
            self.assertEqual(r1["misses"], 1)

            # Second run must be idempotent
            r2 = store.evaluate_pending_signals(kline_dir=kline_dir, horizon_bars=6, atr_mult=1.2)
            self.assertEqual(r2["checked"], 0)
            self.assertEqual(r2["newly_evaluated"], 0)

            summary = store.get_live_eval_summary(days=30)
            self.assertEqual(summary["evaluated"], 3)
            self.assertEqual(summary["hits"], 2)
            self.assertEqual(summary["misses"], 1)
            self.assertAlmostEqual(summary["hit_rate_pct"], 66.7)
            self.assertEqual(summary["by_side"]["buy"]["evaluated"], 2)
            self.assertEqual(summary["by_side"]["sell"]["evaluated"], 1)
            self.assertAlmostEqual(summary["by_side"]["sell"]["hit_rate_pct"], 100.0)

    def test_api_t0_scan_includes_gbdt_status_and_reload_endpoint(self) -> None:
        bars = _make_bars(35, fmt="csv", drop_tail=True)
        client = TestClient(app)
        headers = {"X-Local-Token": app.state.api_token}
        mock_gbdt = {
            "in_candidate": True,
            "side": "buy",
            "prob": 0.31,
            "prob_pct": 31,
            "passed": False,
            "strong": False,
            "pass_threshold": 0.48,
            "base_rate": 0.38,
            "engine": "GBDT(t0)",
        }
        with mock.patch("app.main.futures_provider.fetch_index_5m_klines", new=mock.AsyncMock(return_value=("中证1000", bars))), \
             mock.patch("app.main.futures_provider.fetch_stock_5m_klines", new=mock.AsyncMock(return_value=("酷特智能", bars))), \
             mock.patch("app.main.gbdt_t0_filter.predict", return_value=mock_gbdt), \
             mock.patch("app.main.gbdt_t0_filter.get_status", return_value={"ready": True, "trained_at": "2026-12-26 19:45:00", "pass_threshold": 0.48, "metrics": {}}), \
             mock.patch("app.main.training_store.get_today_t0_signals", return_value=[]):
            res = client.get("/api/t0/scan?index_code=000852&stock_code=300840&watchlist=300840", headers=headers)
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertIn("gbdt_status", body)
        self.assertIn("live_eval", body)
        self.assertTrue(body["gbdt_status"]["ready"])
        self.assertFalse(body["focus_stock"]["alert_now"])
        self.assertEqual(body["focus_stock"]["win_rate"], 31)

        with mock.patch("app.main.gbdt_t0_filter.reload", return_value=True), \
             mock.patch("app.main.gbdt_t0_filter.get_status", return_value={"ready": True}):
            res_reload = client.post("/api/t0/reload", headers=headers)
        self.assertEqual(res_reload.status_code, 200)
        self.assertEqual(res_reload.json()["status"], "reloaded")

    def test_gbdt_hot_reload_preserves_valid_model_and_notify_sends_token(self) -> None:
        import os
        import time
        from scripts.train_gbdt_t0 import _notify_reload, _resolve_reload_token

        model_dict = {
            "version": 3,
            "feature_names": list(FEATURE_NAMES),
            "edges": [[] for _ in FEATURE_NAMES],
            "trees": [{"v": 0.2}],
            "init_score": 0.0,
            "lr": 0.05,
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            mp = Path(tmp) / "gbdt_t0.json"
            mp.write_text(json.dumps(model_dict), encoding="utf-8")
            filt = GbdtT0Filter(model_path=mp, mtime_check_interval=0.0)
            self.assertIsNotNone(filt.predict(_make_bars(35, drop_tail=True)))

            # Write corrupt update with newer mtime -> auto reload keeps previous valid model
            mp.write_text("{corrupt", encoding="utf-8")
            future_ts = time.time() + 10.0
            os.utime(mp, (future_ts, future_ts))
            self.assertIsNotNone(filt.predict(_make_bars(35, drop_tail=True)))

            # Explicit reload still clears & returns False
            self.assertFalse(filt.reload())
            self.assertIsNone(filt.predict(_make_bars(35, drop_tail=True)))

        with mock.patch.dict(os.environ, {"ASHARE_LOCAL_TOKEN": "env-tok"}, clear=False):
            self.assertEqual(_resolve_reload_token("cli-tok"), "cli-tok")
            self.assertEqual(_resolve_reload_token(""), "env-tok")

        class _Resp:
            status_code = 200

        with mock.patch("scripts.train_gbdt_t0.httpx.post", return_value=_Resp()) as mock_post:
            self.assertTrue(_notify_reload("http://127.0.0.1:8787/api/t0/reload", "tok-abc"))
        mock_post.assert_called_once_with(
            "http://127.0.0.1:8787/api/t0/reload",
            headers={"X-Local-Token": "tok-abc"},
            timeout=5.0,
        )

    def test_analyze_5m_t0_signal_gbdt_neutral_text_and_mode_fields(self) -> None:
        bars = _make_bars(35, fmt="csv", drop_tail=False)
        neutral_gbdt = {"in_candidate": False, "side": "neutral", "prob": None, "passed": False}
        sig = analyze_5m_t0_signal("300840", "酷特智能", bars, gbdt_result=neutral_gbdt)
        self.assertEqual(sig["action"], "未入候选区")
        self.assertEqual(sig["signal_mode"], "rule")
        self.assertIsNone(sig["signal_prob"])
        self.assertNotIn(">90%", sig["action"])
        self.assertFalse(any(">90%" in r for r in sig["reasons"]))


if __name__ == "__main__":
    unittest.main()
