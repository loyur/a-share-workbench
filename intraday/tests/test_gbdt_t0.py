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
)
from app.analytics.intraday_t0 import analyze_5m_t0_signal
from app.main import app
from scripts.train_gbdt_t0 import (
    build_candidate_samples,
    fit_platt_calibration,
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
        self.assertTrue(body["gbdt_status"]["ready"])
        self.assertFalse(body["focus_stock"]["alert_now"])
        self.assertEqual(body["focus_stock"]["win_rate"], 31)

        with mock.patch("app.main.gbdt_t0_filter.reload", return_value=True), \
             mock.patch("app.main.gbdt_t0_filter.get_status", return_value={"ready": True}):
            res_reload = client.post("/api/t0/reload", headers=headers)
        self.assertEqual(res_reload.status_code, 200)
        self.assertEqual(res_reload.json()["status"], "reloaded")


if __name__ == "__main__":
    unittest.main()
