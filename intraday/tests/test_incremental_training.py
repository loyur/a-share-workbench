from __future__ import annotations

import unittest
from collections import Counter

from scripts.train_laya import build_incremental_judgment_dataset, parse_args as parse_laya_args
from scripts.train_laya_t0 import build_incremental_dataset, parse_args as parse_t0_args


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


if __name__ == "__main__":
    unittest.main()
