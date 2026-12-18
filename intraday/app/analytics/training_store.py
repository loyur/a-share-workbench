from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DB_PATH = DATA_DIR / "laya_experience.db"
DATASET_DIR = DATA_DIR / "datasets"
VALID_ACTUAL_LABELS = ("bull", "neutral", "bear")


def format_news_prompt(raw_text: str, sectors: str | List[str] | None = None) -> str:
    if isinstance(sectors, (list, tuple)):
        sec_str = ",".join(str(s).strip() for s in sectors if str(s).strip())
    else:
        sec_str = str(sectors or "").strip()
    sec_label = sec_str or "大盘"
    text = str(raw_text or "").strip()[:280]
    return f"[A股突发快讯] 板块:{sec_label} | {text}"


def format_trend_prompt(state_text: str) -> str:
    return f"[A股盘面状态] {str(state_text or '').strip()}"


def _get_trading_half_session(dt: datetime) -> str | None:
    hhmm = dt.strftime("%H:%M")
    if "09:30" <= hhmm <= "11:30":
        return "am"
    if "13:00" <= hhmm <= "15:00":
        return "pm"
    return None


def build_market_state_text(snapshot: Dict[str, Any], news_items: List[Dict[str, Any]]) -> str:
    """Serialize numeric market metrics into a canonical Chinese state sentence for Laya."""
    analysis = snapshot.get("analysis", {})
    breadth = snapshot.get("breadth", {})
    forecast = snapshot.get("turnover_forecast", {})
    flow = snapshot.get("flow", {}).get("summary", {})
    etfs = snapshot.get("top_etfs", [])
    etf_net_yi = sum(float(e.get("net_subscription", 0.0)) for e in etfs) / 1e8
    top_in = "、".join(s["name"] for s in snapshot.get("sectors", {}).get("industry", {}).get("inflow", [])[:3])
    top_out = "、".join(s["name"] for s in snapshot.get("sectors", {}).get("industry", {}).get("outflow", [])[:2])
    imp_news = [n for n in news_items if n.get("ai", {}).get("important")][:5]
    bull_n = sum(1 for n in imp_news if str(n.get("ai", {}).get("sentiment", "")).startswith("bull"))
    bear_n = sum(1 for n in imp_news if str(n.get("ai", {}).get("sentiment", "")).startswith("bear"))

    return (
        f"时段:{snapshot.get('session', {}).get('label', '-')}; "
        f"多空分:{analysis.get('score', 50)}({analysis.get('regime', '-')}); "
        f"广度:涨{breadth.get('up', 0)}/跌{breadth.get('down', 0)}(占比{breadth.get('up_ratio', 50)}%); "
        f"量能:{forecast.get('label', '-')}; "
        f"两市主力:{float(flow.get('main', 0)) / 1e8:+.1f}亿(近15分{float(flow.get('recent_15m_delta', 0)) / 1e8:+.1f}亿); "
        f"五大宽基ETF估算净申购:{etf_net_yi:+.1f}亿; "
        f"风格:{analysis.get('style', {}).get('label', '-')}; "
        f"流入主线:{top_in or '无'}; 流出方向:{top_out or '无'}; "
        f"重要快讯:利多{bull_n}条/利空{bear_n}条"
    )


def normalize_sentiment_3way(raw: str) -> str:
    s = (raw or "").lower()
    if "bull" in s or "多" in s:
        return "bull"
    if "bear" in s or "空" in s:
        return "bear"
    return "neutral"


class TrainingStore:
    """SQLite store for accumulating intraday trend & news samples, auto-backfilling outcomes, and exporting Laya JSONL."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS trend_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_ts REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    state_text TEXT NOT NULL,
                    pred_label TEXT NOT NULL,
                    confidence INTEGER DEFAULT 50,
                    engine TEXT NOT NULL,
                    sh_price_t0 REAL DEFAULT 0,
                    sh_price_t15 REAL,
                    return_15m_pct REAL,
                    actual_label TEXT,
                    human_label TEXT,
                    is_correct INTEGER,
                    backfilled_at TEXT
                );

                CREATE TABLE IF NOT EXISTS news_samples (
                    news_id TEXT PRIMARY KEY,
                    created_ts REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    sectors TEXT DEFAULT '',
                    pred_label TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    sh_price_t0 REAL DEFAULT 0,
                    sh_price_t15 REAL,
                    return_15m_pct REAL,
                    actual_label TEXT,
                    human_label TEXT,
                    is_correct INTEGER,
                    backfilled_at TEXT
                );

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

                CREATE INDEX IF NOT EXISTS idx_trend_created_ts ON trend_samples(created_ts);
                CREATE INDEX IF NOT EXISTS idx_news_created_ts ON news_samples(created_ts);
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
        with self._connect() as conn:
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
        with self._connect() as conn:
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

    def record_trend_sample(
        self,
        state_text: str,
        pred_label: str,
        confidence: int,
        engine: str,
        sh_price: float,
    ) -> int:
        now_ts = time.time()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        norm_pred = normalize_sentiment_3way(pred_label)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trend_samples (created_ts, created_at, state_text, pred_label, confidence, engine, sh_price_t0)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (now_ts, now_str, state_text, norm_pred, int(confidence), engine, float(sh_price or 0.0)),
            )
            return int(cur.lastrowid)

    def record_news_samples(self, news_items: List[Dict[str, Any]], sh_price: float) -> int:
        if not news_items:
            return 0
        now_ts = time.time()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        inserted = 0
        with self._connect() as conn:
            for item in news_items:
                nid = str(item.get("id", "")).strip()
                if not nid:
                    continue
                ai = item.get("ai", {})
                pred = normalize_sentiment_3way(ai.get("sentiment", "neutral"))
                sectors = ",".join(ai.get("sectors", []))
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO news_samples
                    (news_id, created_ts, created_at, title, raw_text, sectors, pred_label, engine, sh_price_t0)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        nid,
                        now_ts,
                        item.get("full_time") or now_str,
                        str(item.get("title", "")),
                        str(item.get("raw_text", "")),
                        sectors,
                        pred,
                        str(ai.get("engine", "local_rule")),
                        float(sh_price or 0.0),
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def backfill_outcomes(
        self,
        current_sh_price: float,
        horizon_seconds: int = 900,
        max_delay_seconds: int = 300,
        now_ts: float | None = None,
    ) -> Dict[str, int]:
        """Auto-label samples within the same trading half-session and valid horizon window."""
        if not current_sh_price or current_sh_price <= 0:
            return {"trend_updated": 0, "news_updated": 0, "trend_expired": 0, "news_expired": 0}

        cur_ts = time.time() if now_ts is None else float(now_ts)
        now_dt = datetime.fromtimestamp(cur_ts)
        now_date = now_dt.strftime("%Y-%m-%d")
        now_half = _get_trading_half_session(now_dt)
        cutoff_ts = cur_ts - horizon_seconds
        max_age = horizon_seconds + max(0, int(max_delay_seconds))
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        trend_updated = 0
        news_updated = 0
        trend_expired = 0
        news_expired = 0

        def classify_return(pct: float) -> str:
            if pct >= 0.12:
                return "bull"
            if pct <= -0.12:
                return "bear"
            return "neutral"

        def evaluate_window(created_ts: float) -> str:
            age = cur_ts - float(created_ts)
            c_dt = datetime.fromtimestamp(float(created_ts))
            c_date = c_dt.strftime("%Y-%m-%d")
            c_half = _get_trading_half_session(c_dt)
            if (
                now_half is not None
                and c_half is not None
                and c_date == now_date
                and c_half == now_half
                and horizon_seconds <= age <= max_age
            ):
                return "valid"
            if (
                age > max_age
                or c_date < now_date
                or c_half is None
                or (c_date == now_date and now_half is not None and c_half != now_half)
            ):
                return "expired"
            return "defer"

        with self._connect() as conn:
            t_rows = conn.execute(
                "SELECT id, created_ts, sh_price_t0, pred_label FROM trend_samples WHERE actual_label IS NULL AND created_ts <= ? AND sh_price_t0 > 0",
                (cutoff_ts,),
            ).fetchall()
            for r in t_rows:
                status = evaluate_window(float(r["created_ts"]))
                if status == "valid":
                    pct = round((current_sh_price - r["sh_price_t0"]) / r["sh_price_t0"] * 100.0, 3)
                    actual = classify_return(pct)
                    is_ok = 1 if actual == r["pred_label"] else 0
                    conn.execute(
                        """
                        UPDATE trend_samples
                        SET sh_price_t15 = ?, return_15m_pct = ?, actual_label = ?, is_correct = ?, backfilled_at = ?
                        WHERE id = ?
                        """,
                        (current_sh_price, pct, actual, is_ok, now_str, r["id"]),
                    )
                    trend_updated += 1
                elif status == "expired":
                    conn.execute(
                        """
                        UPDATE trend_samples
                        SET actual_label = 'expired', backfilled_at = ?
                        WHERE id = ?
                        """,
                        (now_str, r["id"]),
                    )
                    trend_expired += 1

            n_rows = conn.execute(
                "SELECT news_id, created_ts, sh_price_t0, pred_label FROM news_samples WHERE actual_label IS NULL AND created_ts <= ? AND sh_price_t0 > 0",
                (cutoff_ts,),
            ).fetchall()
            for r in n_rows:
                status = evaluate_window(float(r["created_ts"]))
                if status == "valid":
                    pct = round((current_sh_price - r["sh_price_t0"]) / r["sh_price_t0"] * 100.0, 3)
                    actual = classify_return(pct)
                    is_ok = 1 if actual == r["pred_label"] else 0
                    conn.execute(
                        """
                        UPDATE news_samples
                        SET sh_price_t15 = ?, return_15m_pct = ?, actual_label = ?, is_correct = ?, backfilled_at = ?
                        WHERE news_id = ?
                        """,
                        (current_sh_price, pct, actual, is_ok, now_str, r["news_id"]),
                    )
                    news_updated += 1
                elif status == "expired":
                    conn.execute(
                        """
                        UPDATE news_samples
                        SET actual_label = 'expired', backfilled_at = ?
                        WHERE news_id = ?
                        """,
                        (now_str, r["news_id"]),
                    )
                    news_expired += 1

        return {
            "trend_updated": trend_updated,
            "news_updated": news_updated,
            "trend_expired": trend_expired,
            "news_expired": news_expired,
        }

    def submit_feedback(self, kind: str, sample_id: str, human_label: str) -> Dict[str, Any]:
        label = normalize_sentiment_3way(human_label)
        with self._connect() as conn:
            if kind == "news":
                row = conn.execute("SELECT pred_label FROM news_samples WHERE news_id = ?", (sample_id,)).fetchone()
                if not row:
                    raise ValueError(f"News sample not found: {sample_id}")
                is_ok = 1 if row["pred_label"] == label else 0
                conn.execute(
                    "UPDATE news_samples SET human_label = ?, is_correct = ? WHERE news_id = ?",
                    (label, is_ok, sample_id),
                )
            elif kind == "trend":
                row = conn.execute("SELECT pred_label FROM trend_samples WHERE id = ?", (int(sample_id),)).fetchone()
                if not row:
                    raise ValueError(f"Trend sample not found: {sample_id}")
                is_ok = 1 if row["pred_label"] == label else 0
                conn.execute(
                    "UPDATE trend_samples SET human_label = ?, is_correct = ? WHERE id = ?",
                    (label, is_ok, int(sample_id)),
                )
            else:
                raise ValueError(f"Invalid kind: {kind}")
        return {"ok": True, "kind": kind, "sample_id": sample_id, "human_label": label}

    def get_human_labels_map(self, news_ids: List[str]) -> Dict[str, str]:
        if not news_ids:
            return {}
        placeholders = ",".join("?" for _ in news_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT news_id, human_label FROM news_samples WHERE human_label IS NOT NULL AND news_id IN ({placeholders})",
                news_ids,
            ).fetchall()
        return {str(r["news_id"]): str(r["human_label"]) for r in rows}

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            t_total = conn.execute("SELECT COUNT(*) FROM trend_samples").fetchone()[0]
            t_labeled = conn.execute(
                "SELECT COUNT(*) FROM trend_samples WHERE human_label IS NOT NULL OR actual_label IN ('bull', 'neutral', 'bear')"
            ).fetchone()[0]
            t_correct = conn.execute("SELECT COUNT(*) FROM trend_samples WHERE is_correct = 1").fetchone()[0]

            n_total = conn.execute("SELECT COUNT(*) FROM news_samples").fetchone()[0]
            n_labeled = conn.execute(
                "SELECT COUNT(*) FROM news_samples WHERE human_label IS NOT NULL OR actual_label IN ('bull', 'neutral', 'bear')"
            ).fetchone()[0]
            n_human = conn.execute("SELECT COUNT(*) FROM news_samples WHERE human_label IS NOT NULL").fetchone()[0]
            n_correct = conn.execute("SELECT COUNT(*) FROM news_samples WHERE is_correct = 1").fetchone()[0]

        total_labeled = t_labeled + n_labeled
        return {
            "db_path": str(self.db_path),
            "trend": {
                "total": t_total,
                "labeled": t_labeled,
                "win_rate": round(t_correct / t_labeled * 100.0, 1) if t_labeled else None,
            },
            "news": {
                "total": n_total,
                "labeled": n_labeled,
                "human_labeled": n_human,
                "win_rate": round(n_correct / n_labeled * 100.0, 1) if n_labeled else None,
            },
            "total_samples": t_total + n_total,
            "total_labeled": total_labeled,
            "ready_for_train": total_labeled >= 50,
            "min_train_samples": 50,
        }

    def export_laya_jsonl(self, output_path: Path | None = None) -> Dict[str, Any]:
        """Export labeled samples in Laya `laya-train` format (aligned with multilingual English decision head)."""
        label_map = {"bull": "Bullish", "neutral": "Neutral", "bear": "Bearish"}
        records: List[Dict[str, Any]] = []

        with self._connect() as conn:
            t_rows = conn.execute(
                """
                SELECT id, created_ts, state_text,
                       COALESCE(human_label, CASE WHEN actual_label IN ('bull', 'neutral', 'bear') THEN actual_label ELSE NULL END) AS target_label
                FROM trend_samples
                WHERE human_label IS NOT NULL OR actual_label IN ('bull', 'neutral', 'bear')
                ORDER BY id ASC
                """
            ).fetchall()
            for r in t_rows:
                records.append(
                    {
                        "sample_key": f"trend:{r['id']}",
                        "created_ts": float(r["created_ts"] or 0.0),
                        "task": "trend",
                        "text": format_trend_prompt(r["state_text"]),
                        "question": "Classify the short-term A-share stock market sentiment of this Chinese market state or breaking news.",
                        "choices": ["Bullish", "Neutral", "Bearish"],
                        "label": label_map.get(r["target_label"], "Neutral"),
                    }
                )

            n_rows = conn.execute(
                """
                SELECT news_id, created_ts, title, raw_text, sectors,
                       COALESCE(human_label, CASE WHEN actual_label IN ('bull', 'neutral', 'bear') THEN actual_label ELSE NULL END) AS target_label
                FROM news_samples
                WHERE human_label IS NOT NULL OR actual_label IN ('bull', 'neutral', 'bear')
                ORDER BY created_ts ASC
                """
            ).fetchall()
            for r in n_rows:
                records.append(
                    {
                        "sample_key": f"news:{r['news_id']}",
                        "created_ts": float(r["created_ts"] or 0.0),
                        "task": "news",
                        "text": format_news_prompt(r["raw_text"], r["sectors"]),
                        "question": "Classify the short-term A-share stock market sentiment of this Chinese market state or breaking news.",
                        "choices": ["Bullish", "Neutral", "Bearish"],
                        "label": label_map.get(r["target_label"], "Neutral"),
                    }
                )

        out_file = Path(output_path) if output_path is not None else (DATASET_DIR / "laya_train.jsonl")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with out_file.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return {
            "path": str(out_file),
            "count": len(records),
            "trend_count": len(t_rows),
            "news_count": len(n_rows),
        }
