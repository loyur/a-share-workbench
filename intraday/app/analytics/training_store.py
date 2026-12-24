from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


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
                        reasons TEXT DEFAULT ''
                    );

                    CREATE INDEX IF NOT EXISTS idx_t0_trade_date ON t0_daily_signals(trade_date);
                    """
                )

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
        """Return all persisted >90% T0 signals triggered today, newest first."""
        today = datetime.now().strftime("%Y-%m-%d")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT dedup_key, triggered_at AS time, bar_time, code, name, action, action_type, win_rate, price, advice_text, reasons
                FROM t0_daily_signals
                WHERE trade_date = ?
                ORDER BY triggered_at DESC, rowid DESC
                """,
                (today,),
            ).fetchall()
        return [dict(r) for r in rows]
