from __future__ import annotations

import csv
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional


DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "laya_experience.db"


class TrainingStore:
    """SQLite store for persisting today's qualified (>90%) 5m T+0 high-sell/low-buy chart signals."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS t0_daily_signals (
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

                    CREATE INDEX IF NOT EXISTS idx_t0_trade_date ON t0_daily_signals(trade_date);
                    """
                )
                existing_cols = {
                    str(r["name"])
                    for r in conn.execute("PRAGMA table_info(t0_daily_signals)").fetchall()
                }
                migrations = [
                    ("eval_status", "TEXT DEFAULT ''"),
                    ("realized_ret_pct", "REAL"),
                    ("mfe_pct", "REAL"),
                    ("mae_pct", "REAL"),
                    ("barrier_outcome", "TEXT DEFAULT ''"),
                    ("evaluated_at", "TEXT DEFAULT ''"),
                ]
                for col_name, col_def in migrations:
                    if col_name not in existing_cols:
                        conn.execute(f"ALTER TABLE t0_daily_signals ADD COLUMN {col_name} {col_def}")

    def record_t0_signal(self, sig: Dict[str, Any]) -> bool:
        """Persist a >90% high-confidence 5m T0 signal for today so it never disappears."""
        today = datetime.now().strftime("%Y-%m-%d")
        now_hms = datetime.now().strftime("%H:%M:%S")
        bar_time = str(sig.get("time", now_hms[:5]))
        code = str(sig.get("code", ""))
        action_type = str(sig.get("action_type", ""))
        dedup_key = f"{today}_{code}_{bar_time}_{action_type}"
        reasons_str = "；".join(sig.get("reasons", [])[1:3]) if len(sig.get("reasons", [])) > 1 else ""
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO t0_daily_signals
                    (dedup_key, trade_date, triggered_at, bar_time, code, name, action, action_type, win_rate, price, advice_text, reasons)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dedup_key,
                        today,
                        now_hms,
                        bar_time,
                        code,
                        str(sig.get("name", code)),
                        str(sig.get("action", "")),
                        action_type,
                        int(sig.get("win_rate", 91)),
                        float(sig.get("price", 0.0)),
                        str(sig.get("advice_text", "")),
                        reasons_str,
                    ),
                )
                return cur.rowcount > 0

    def get_today_t0_signals(self) -> List[Dict[str, Any]]:
        """Return all persisted T0 signals triggered today, newest first."""
        today = datetime.now().strftime("%Y-%m-%d")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT dedup_key, triggered_at AS time, bar_time, code, name, action, action_type,
                       win_rate, price, advice_text, reasons,
                       eval_status, realized_ret_pct, mfe_pct, mae_pct, barrier_outcome
                FROM t0_daily_signals
                WHERE trade_date = ?
                ORDER BY triggered_at DESC, rowid DESC
                """,
                (today,),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _load_bars_csv(path: Path) -> List[Dict[str, Any]]:
        if not path.exists():
            return []
        bars: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                ft = str(r.get("full_time") or "")
                if len(ft) < 16:
                    continue
                bars.append(
                    {
                        "full_time": ft,
                        "date": ft[:10],
                        "hhmm": ft[11:16],
                        "open": float(r["open"]),
                        "high": float(r["high"]),
                        "low": float(r["low"]),
                        "close": float(r["close"]),
                    }
                )
        bars.sort(key=lambda x: x["full_time"])
        return bars

    @staticmethod
    def _hhmm_to_min(hhmm: str) -> Optional[int]:
        parts = str(hhmm)[:5].split(":")
        if len(parts) != 2:
            return None
        try:
            return int(parts[0]) * 60 + int(parts[1])
        except ValueError:
            return None

    def evaluate_pending_signals(
        self,
        kline_dir: Path,
        horizon_bars: int = 6,
        atr_mult: float = 1.2,
    ) -> Dict[str, Any]:
        """Backfill absolute-return post-hoc evaluation for unevaluated live T+0 signals."""
        today_str = date.today().isoformat()
        now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn:
            pending = conn.execute(
                """
                SELECT dedup_key, trade_date, bar_time, code, action_type, price
                FROM t0_daily_signals
                WHERE COALESCE(eval_status, '') = ''
                ORDER BY trade_date ASC, bar_time ASC
                """
            ).fetchall()

        bars_cache: Dict[str, List[Dict[str, Any]]] = {}
        updates: List[tuple] = []
        hits = 0
        misses = 0
        flats = 0

        for row in pending:
            code = str(row["code"] or "")
            trade_date = str(row["trade_date"] or "")
            bar_hhmm = str(row["bar_time"] or "")[:5]
            action_type = str(row["action_type"] or "")
            if action_type not in ("buy", "sell"):
                continue

            if code not in bars_cache:
                bars_cache[code] = self._load_bars_csv(Path(kline_dir) / f"{code}.csv")
            bars = bars_cache[code]
            if not bars:
                continue

            day_indices = [idx for idx, b in enumerate(bars) if b["date"] == trade_date]
            if not day_indices:
                continue

            entry_idx: Optional[int] = None
            target_min = self._hhmm_to_min(bar_hhmm)
            for idx in day_indices:
                if bars[idx]["hhmm"] == bar_hhmm:
                    entry_idx = idx
                    break
            if entry_idx is None and target_min is not None:
                for idx in day_indices:
                    bm = self._hhmm_to_min(bars[idx]["hhmm"])
                    if bm is not None and 0 <= bm - target_min <= 5:
                        entry_idx = idx
                        break
            if entry_idx is None:
                continue

            entry_bar = bars[entry_idx]
            entry_price = float(row["price"] or 0.0)
            if entry_price <= 0.0:
                entry_price = float(entry_bar["close"])
            if entry_price <= 0.0:
                continue

            fut_indices = [idx for idx in day_indices if idx > entry_idx][:horizon_bars]
            if not fut_indices:
                continue
            if len(fut_indices) < horizon_bars and trade_date == today_str:
                continue

            # Causal ATR5 ending at entry bar
            tr_start = max(1, entry_idx - 9)
            trs: List[float] = []
            for k in range(tr_start, entry_idx + 1):
                cur = bars[k]
                prev_c = bars[k - 1]["close"]
                trs.append(
                    max(
                        cur["high"] - cur["low"],
                        abs(cur["high"] - prev_c),
                        abs(cur["low"] - prev_c),
                    )
                )
            if not trs:
                trs.append(entry_bar["high"] - entry_bar["low"])
            atr5 = max(sum(trs) / len(trs), entry_price * 1e-4)

            dir_sign = 1.0 if action_type == "buy" else -1.0
            up_b = entry_price + atr_mult * atr5
            dn_b = entry_price - atr_mult * atr5

            barrier_outcome = "timeout"
            for f_idx in fut_indices:
                fb = bars[f_idx]
                hit_up = fb["high"] >= up_b
                hit_dn = fb["low"] <= dn_b
                if hit_up and hit_dn:
                    barrier_outcome = "timeout"
                    break
                if dir_sign > 0.0:
                    if hit_up:
                        barrier_outcome = "tp"
                        break
                    if hit_dn:
                        barrier_outcome = "sl"
                        break
                else:
                    if hit_dn:
                        barrier_outcome = "tp"
                        break
                    if hit_up:
                        barrier_outcome = "sl"
                        break

            fut_close = bars[fut_indices[-1]]["close"]
            realized_ret_pct = dir_sign * (fut_close - entry_price) / entry_price * 100.0
            if dir_sign > 0.0:
                mfe_pct = max((bars[f_idx]["high"] - entry_price) / entry_price * 100.0 for f_idx in fut_indices)
                mae_pct = min((bars[f_idx]["low"] - entry_price) / entry_price * 100.0 for f_idx in fut_indices)
            else:
                mfe_pct = max((entry_price - bars[f_idx]["low"]) / entry_price * 100.0 for f_idx in fut_indices)
                mae_pct = min((entry_price - bars[f_idx]["high"]) / entry_price * 100.0 for f_idx in fut_indices)

            if barrier_outcome == "tp":
                eval_status = "hit"
                hits += 1
            elif barrier_outcome == "sl":
                eval_status = "miss"
                misses += 1
            elif realized_ret_pct > 0.15:
                eval_status = "hit"
                hits += 1
            elif realized_ret_pct < -0.15:
                eval_status = "miss"
                misses += 1
            else:
                eval_status = "flat"
                flats += 1

            updates.append(
                (
                    eval_status,
                    round(realized_ret_pct, 3),
                    round(mfe_pct, 3),
                    round(mae_pct, 3),
                    barrier_outcome,
                    now_ts,
                    str(row["dedup_key"]),
                )
            )

        if updates:
            with closing(self._connect()) as conn:
                with conn:
                    conn.executemany(
                        """
                        UPDATE t0_daily_signals
                        SET eval_status = ?,
                            realized_ret_pct = ?,
                            mfe_pct = ?,
                            mae_pct = ?,
                            barrier_outcome = ?,
                            evaluated_at = ?
                        WHERE dedup_key = ?
                        """,
                        updates,
                    )

        return {
            "checked": len(pending),
            "newly_evaluated": len(updates),
            "hits": hits,
            "misses": misses,
            "flats": flats,
        }

    def get_live_eval_summary(self, days: int = 30) -> Dict[str, Any]:
        """Aggregate post-hoc absolute-return stats for live T+0 signals over recent days."""
        since_date = (date.today() - timedelta(days=days)).isoformat()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT action_type, eval_status, realized_ret_pct, mfe_pct, mae_pct, barrier_outcome
                FROM t0_daily_signals
                WHERE trade_date >= ?
                """,
                (since_date,),
            ).fetchall()

        total_signals = len(rows)
        eval_rows = [r for r in rows if str(r["eval_status"] or "") in ("hit", "miss", "flat")]
        evaluated = len(eval_rows)
        hits = sum(1 for r in eval_rows if r["eval_status"] == "hit")
        misses = sum(1 for r in eval_rows if r["eval_status"] == "miss")
        flats = sum(1 for r in eval_rows if r["eval_status"] == "flat")
        tp_count = sum(1 for r in eval_rows if r["barrier_outcome"] == "tp")
        sl_count = sum(1 for r in eval_rows if r["barrier_outcome"] == "sl")

        def _avg(vals: List[float]) -> Optional[float]:
            return round(sum(vals) / len(vals), 3) if vals else None

        rets = [float(r["realized_ret_pct"]) for r in eval_rows if r["realized_ret_pct"] is not None]
        mfes = [float(r["mfe_pct"]) for r in eval_rows if r["mfe_pct"] is not None]
        maes = [float(r["mae_pct"]) for r in eval_rows if r["mae_pct"] is not None]

        by_side: Dict[str, Dict[str, Any]] = {}
        for side in ("buy", "sell"):
            s_rows = [r for r in eval_rows if str(r["action_type"] or "") == side]
            s_eval = len(s_rows)
            s_hits = sum(1 for r in s_rows if r["eval_status"] == "hit")
            s_rets = [float(r["realized_ret_pct"]) for r in s_rows if r["realized_ret_pct"] is not None]
            by_side[side] = {
                "evaluated": s_eval,
                "hits": s_hits,
                "hit_rate_pct": round(s_hits / s_eval * 100.0, 1) if s_eval else None,
                "avg_ret_pct": _avg(s_rets),
            }

        return {
            "days": int(days),
            "total_signals": total_signals,
            "evaluated": evaluated,
            "pending": total_signals - evaluated,
            "hits": hits,
            "misses": misses,
            "flats": flats,
            "tp_count": tp_count,
            "sl_count": sl_count,
            "hit_rate_pct": round(hits / evaluated * 100.0, 1) if evaluated else None,
            "tp_rate_pct": round(tp_count / evaluated * 100.0, 1) if evaluated else None,
            "avg_ret_pct": _avg(rets),
            "avg_mfe_pct": _avg(mfes),
            "avg_mae_pct": _avg(maes),
            "by_side": by_side,
        }
