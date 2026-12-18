from __future__ import annotations

import unittest
from collections import Counter

from scripts.train_laya import build_incremental_judgment_dataset, parse_args as parse_laya_args
from scripts.train_laya_t0 import (
    build_incremental_dataset,
    parse_args as parse_t0_args,
    resolve_target_stocks,
    should_promote_t0,
    split_with_embargo,
)


class IncrementalTrainingTests(unittest.TestCase):
    def _make_t0_samples(self, day: str, code: str, count: int, labels: list[str]) -> list[dict]:
        rows = []
        for i in range(count):
            hh = 9 + (30 + i * 5) // 60
            mm = (30 + i * 5) % 60
            rows.append(
                {
                    "full_time": f"{day} {hh:02d}:{mm:02d}:00",
                    "code": code,
                    "text": f"state-{code}-{day}-{i}",
                    "label": labels[i % len(labels)],
                }
            )
        return rows

    def test_t0_incremental_skips_without_new_bars(self) -> None:
        hist = self._make_t0_samples("2026-12-14", "IM0", 60, ["Bullish", "Neutral", "Bearish"])
        watermark = {"IM0": "2026-12-14 15:00:00", "300840": "2026-12-14 15:00:00"}
        res = build_incremental_dataset(hist, last_bar_time=watermark, min_new_samples=12)
        self.assertIsNotNone(res["skip_reason"])
        self.assertEqual(res["train_rows"], [])

    def test_t0_incremental_balances_one_sided_new_day_with_replay(self) -> None:
        hist = (
            self._make_t0_samples("2026-12-08", "IM0", 48, ["Bullish", "Neutral", "Bearish"])
            + self._make_t0_samples("2026-12-09", "IM0", 48, ["Bullish", "Neutral", "Bearish"])
            + self._make_t0_samples("2026-12-10", "IM0", 48, ["Bullish", "Neutral", "Bearish"])
            + self._make_t0_samples("2026-12-11", "300840", 48, ["Bullish", "Neutral", "Bearish"])
            + self._make_t0_samples("2026-12-12", "300840", 48, ["Bullish", "Neutral", "Bearish"])
            + self._make_t0_samples("2026-12-14", "IM0", 48, ["Bullish", "Neutral", "Bearish"])
        )
        # One-sided new day: only Bullish samples arrived
        new_day = self._make_t0_samples("2026-12-15", "IM0", 20, ["Bullish"])
        watermark = {"IM0": "2026-12-14 15:00:00", "300840": "2026-12-14 15:00:00"}

        res = build_incremental_dataset(
            hist + new_day,
            last_bar_time=watermark,
            replay_per_class=20,
            val_replay_per_class=10,
            min_new_samples=12,
        )
        self.assertIsNone(res["skip_reason"])
        self.assertEqual(len(res["new_samples"]), 20)
        # Should be much smaller than full 380-sample history
        self.assertLess(len(res["train_rows"]), len(hist))
        # All 3 classes present in incremental training set despite one-sided new day
        cls_counts = Counter(r["label"] for r in res["train_rows"])
        self.assertEqual(set(cls_counts.keys()), {"Bullish", "Neutral", "Bearish"})
        self.assertGreaterEqual(min(cls_counts.values()), 20)

    def test_judgment_incremental_watermark_and_replay(self) -> None:
        labels = ["Bullish", "Neutral", "Bearish"]
        hist = [
            {
                "sample_key": f"trend:{i}",
                "created_ts": float(1000 + i),
                "text": f"hist-{i}",
                "label": labels[i % 3],
            }
            for i in range(180)
        ]
        trained_keys = {r["sample_key"] for r in hist}

        # Fewer than min_new_samples -> skip
        res_skip = build_incremental_judgment_dataset(hist, trained_keys=trained_keys, min_new_samples=10)
        self.assertIsNotNone(res_skip["skip_reason"])

        # Add 15 new judgments
        new_recs = [
            {
                "sample_key": f"news:n{i}",
                "created_ts": float(2000 + i),
                "text": f"new-{i}",
                "label": "Bearish",
            }
            for i in range(15)
        ]
        res = build_incremental_judgment_dataset(
            hist + new_recs,
            trained_keys=trained_keys,
            replay_per_class=20,
            val_replay_per_class=10,
            min_new_samples=10,
        )
        self.assertIsNone(res["skip_reason"])
        self.assertEqual(len(res["new_records"]), 15)
        cls_counts = Counter(r["label"] for r in res["train_recs"])
        self.assertEqual(set(cls_counts.keys()), {"Bullish", "Neutral", "Bearish"})
        self.assertLess(len(res["train_recs"]), len(hist))

    def test_cli_incremental_and_full_flags(self) -> None:
        a1 = parse_laya_args(["--full", "--replay-per-class", "25", "--min-new-samples", "8"])
        self.assertTrue(a1.full)
        self.assertEqual(a1.replay_per_class, 25)
        self.assertEqual(a1.min_new_samples, 8)

        a2 = parse_t0_args(["--full", "--replay-per-class", "30", "--min-new-samples", "15"])
        self.assertTrue(a2.full)
        self.assertEqual(a2.replay_per_class, 30)
        self.assertEqual(a2.min_new_samples, 15)

    def test_t0_resolve_target_stocks_from_watchlist_and_cli(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            wl = Path(tmp) / "watchlist.md"
            wl.write_text(
                "# comment\n贵州茅台 600519 成本1500 2成仓\n300840 酷特智能\n830799 北交所\n",
                encoding="utf-8",
            )
            targets = resolve_target_stocks(watchlist_path=wl)
            self.assertEqual([c for c, _, _ in targets], ["600519", "300840"])
            self.assertEqual([m for _, m, _ in targets], ["sh", "sz"])

            cli_targets = resolve_target_stocks("000001:平安银行,600519", watchlist_path=wl)
            self.assertEqual(cli_targets, [("000001", "sz", "平安银行"), ("600519", "sh", "贵州茅台")])

            empty_wl = Path(tmp) / "missing.md"
            self.assertEqual(resolve_target_stocks(watchlist_path=empty_wl), [("300840", "sz", "酷特智能")])

    def test_t0_split_with_embargo_removes_overlapping_horizon_bars(self) -> None:
        samples = self._make_t0_samples("2026-12-15", "300840", 30, ["Bullish", "Neutral", "Bearish"])
        train_rows, val_rows = split_with_embargo(samples, train_ratio=0.8, embargo_bars=4, bar_minutes=5)
        self.assertTrue(train_rows)
        self.assertTrue(val_rows)
        from datetime import datetime

        last_tr = datetime.strptime(train_rows[-1]["full_time"], "%Y-%m-%d %H:%M:%S")
        first_val = datetime.strptime(val_rows[0]["full_time"], "%Y-%m-%d %H:%M:%S")
        self.assertGreater((first_val - last_tr).total_seconds(), 4 * 5 * 60)

    def test_t0_should_promote_blocks_single_symbol_regression(self) -> None:
        old_m = {
            "macro_f1": 0.60,
            "unique_preds": 3,
            "per_code": {
                "IM0": {"count": 20, "macro_f1": 0.60},
                "300840": {"count": 20, "macro_f1": 0.60},
            },
        }
        new_m_bad = {
            "macro_f1": 0.63,
            "unique_preds": 3,
            "per_code": {
                "IM0": {"count": 20, "macro_f1": 0.80},
                "300840": {"count": 20, "macro_f1": 0.45},
            },
        }
        ok, _ = should_promote_t0(old_m, new_m_bad)
        self.assertFalse(ok)

        new_m_good = {
            "macro_f1": 0.66,
            "unique_preds": 3,
            "per_code": {
                "IM0": {"count": 20, "macro_f1": 0.70},
                "300840": {"count": 20, "macro_f1": 0.62},
            },
        }
        ok2, _ = should_promote_t0(old_m, new_m_good)
        self.assertTrue(ok2)


if __name__ == "__main__":
    unittest.main()
