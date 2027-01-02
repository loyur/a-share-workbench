#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Post-market review analytics:
  1. Intraday T+0 live signal & absolute-return bridge (`t0_daily_signals` SQLite)
  2. Watchlist portfolio-level risk & weighted absolute-return summary
  3. Fixed-window T+1 / T+3 / T+5 absolute-return backtest for AI probabilities & picks
  4. Weekly review aggregation (market, themes, portfolio, T+0, AI backtest, notes, optional LLM)
"""
from __future__ import annotations

import datetime
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common import DATA_DIR as DEFAULT_DATA_DIR, INTRADAY_DIR, _load_trade_cal_cached

BASE_DIR = Path(__file__).resolve().parent
INTRADAY_DB_PATH = INTRADAY_DIR / "data" / "laya_experience.db"


def _load_open_calendar_dates(data_dir: Path) -> List[str]:
    """Load ascending open trading dates (YYYY-MM-DD) from trade_cal.json if available."""
    cal_obj: Optional[Dict[str, Any]] = None
    local_cal = data_dir.parent / "cache" / "trade_cal.json"
    if local_cal.exists():
        cal_obj = _read_json_safe(local_cal)
    else:
        try:
            if data_dir.resolve() == DEFAULT_DATA_DIR.resolve():
                cal_obj = _load_trade_cal_cached()
        except Exception:
            cal_obj = None
    if not isinstance(cal_obj, dict) or not isinstance(cal_obj.get("rows"), list):
        return []
    out = []
    for r in cal_obj["rows"]:
        if not isinstance(r, dict):
            continue
        d = str(r.get("cal_date") or "")
        if len(d) == 8 and str(r.get("is_open", 0)) == "1":
            out.append(f"{d[:4]}-{d[4:6]}-{d[6:8]}")
    return sorted(set(out))


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _avg(vals: List[float], digits: int = 2) -> Optional[float]:
    return round(sum(vals) / len(vals), digits) if vals else None


def parse_position_pct(pos_str: Any) -> Optional[float]:
    """Parse position strings like '50%', '2成仓', '1.5成', '100' into 0..100 float."""
    if pos_str is None:
        return None
    s = str(pos_str).strip()
    if not s:
        return None
    m_cheng = re.search(r"(\d+(?:\.\d+)?)\s*成", s)
    if m_cheng:
        val = float(m_cheng.group(1)) * 10.0
        return round(max(0.0, min(100.0, val)), 2)
    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", s)
    if m_pct:
        val = float(m_pct.group(1))
        return round(max(0.0, min(100.0, val)), 2)
    m_num = re.fullmatch(r"\d+(?:\.\d+)?", s)
    if m_num:
        val = float(s)
        return round(max(0.0, min(100.0, val)), 2)
    return None


def _empty_t0_summary(days: int = 30) -> Dict[str, Any]:
    return {
        "days": int(days),
        "total_signals": 0,
        "evaluated": 0,
        "pending": 0,
        "hits": 0,
        "misses": 0,
        "flats": 0,
        "tp_count": 0,
        "sl_count": 0,
        "hit_rate_pct": None,
        "tp_rate_pct": None,
        "avg_ret_pct": None,
        "avg_mfe_pct": None,
        "avg_mae_pct": None,
        "by_side": {
            "buy": {"evaluated": 0, "hits": 0, "hit_rate_pct": None, "avg_ret_pct": None},
            "sell": {"evaluated": 0, "hits": 0, "hit_rate_pct": None, "avg_ret_pct": None},
        },
    }


def _aggregate_t0_rows(rows: List[Dict[str, Any]], days: int = 30) -> Dict[str, Any]:
    total = len(rows)
    eval_rows = [r for r in rows if str(r.get("eval_status") or "") in ("hit", "miss", "flat")]
    evaluated = len(eval_rows)
    hits = sum(1 for r in eval_rows if r.get("eval_status") == "hit")
    misses = sum(1 for r in eval_rows if r.get("eval_status") == "miss")
    flats = sum(1 for r in eval_rows if r.get("eval_status") == "flat")
    tp_count = sum(1 for r in eval_rows if r.get("barrier_outcome") == "tp")
    sl_count = sum(1 for r in eval_rows if r.get("barrier_outcome") == "sl")

    rets = [_to_float(r.get("realized_ret_pct")) for r in eval_rows]
    rets_v = [x for x in rets if x is not None]
    mfes = [_to_float(r.get("mfe_pct")) for r in eval_rows]
    mfes_v = [x for x in mfes if x is not None]
    maes = [_to_float(r.get("mae_pct")) for r in eval_rows]
    maes_v = [x for x in maes if x is not None]

    by_side: Dict[str, Dict[str, Any]] = {}
    for side in ("buy", "sell"):
        sr = [r for r in eval_rows if str(r.get("action_type") or "") == side]
        se = len(sr)
        sh = sum(1 for r in sr if r.get("eval_status") == "hit")
        s_rets = [x for x in (_to_float(r.get("realized_ret_pct")) for r in sr) if x is not None]
        by_side[side] = {
            "evaluated": se,
            "hits": sh,
            "hit_rate_pct": round(sh / se * 100.0, 1) if se else None,
            "avg_ret_pct": _avg(s_rets, 3),
        }

    return {
        "days": int(days),
        "total_signals": total,
        "evaluated": evaluated,
        "pending": total - evaluated,
        "hits": hits,
        "misses": misses,
        "flats": flats,
        "tp_count": tp_count,
        "sl_count": sl_count,
        "hit_rate_pct": round(hits / evaluated * 100.0, 1) if evaluated else None,
        "tp_rate_pct": round(tp_count / evaluated * 100.0, 1) if evaluated else None,
        "avg_ret_pct": _avg(rets_v, 3),
        "avg_mfe_pct": _avg(mfes_v, 3),
        "avg_mae_pct": _avg(maes_v, 3),
        "by_side": by_side,
    }


def _connect_sqlite_ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def load_intraday_t0_bridge(
    date_iso: str,
    db_path: Optional[Path] = None,
    days: int = 30,
) -> Dict[str, Any]:
    """Read-only bridge from intraday `t0_daily_signals` SQLite store into post-market review."""
    path = Path(db_path) if db_path is not None else INTRADAY_DB_PATH
    if not path.exists():
        return {
            "available": False,
            "day_signals": [],
            "day_summary": _empty_t0_summary(days=1),
            "summary_30d": _empty_t0_summary(days=days),
        }
    try:
        anchor_dt = datetime.date.fromisoformat(date_iso)
    except ValueError:
        anchor_dt = datetime.date.today()
    since_iso = (anchor_dt - datetime.timedelta(days=days)).isoformat()

    try:
        with closing(_connect_sqlite_ro(path)) as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='t0_daily_signals'"
            ).fetchone()
            if not tbl:
                return {
                    "available": False,
                    "day_signals": [],
                    "day_summary": _empty_t0_summary(days=1),
                    "summary_30d": _empty_t0_summary(days=days),
                }
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(t0_daily_signals)").fetchall()}
            opt_cols = [
                c if c in cols else f"NULL AS {c}"
                for c in ("eval_status", "realized_ret_pct", "mfe_pct", "mae_pct", "barrier_outcome")
            ]
            sql = (
                f"SELECT trade_date, triggered_at AS time, bar_time, code, name, action, action_type, "
                f"win_rate, price, advice_text, {', '.join(opt_cols)} "
                f"FROM t0_daily_signals WHERE trade_date >= ? AND trade_date <= ? "
                f"ORDER BY trade_date DESC, triggered_at DESC"
            )
            all_rows = [dict(r) for r in conn.execute(sql, (since_iso, date_iso)).fetchall()]
    except Exception:
        return {
            "available": False,
            "day_signals": [],
            "day_summary": _empty_t0_summary(days=1),
            "summary_30d": _empty_t0_summary(days=days),
        }

    day_signals = [r for r in all_rows if r.get("trade_date") == date_iso]
    return {
        "available": True,
        "day_signals": day_signals,
        "day_summary": _aggregate_t0_rows(day_signals, days=1),
        "summary_30d": _aggregate_t0_rows(all_rows, days=days),
    }


def compute_portfolio_summary(watchlist: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute portfolio-level absolute P&L, exposure, risk flags, and industry concentration."""
    matched = [w for w in (watchlist or []) if isinstance(w, dict) and w.get("matched") and w.get("close") is not None]
    if not matched:
        return {
            "stock_count": 0,
            "total_position_pct": 0.0,
            "has_positions": False,
            "weighted_day_pct": None,
            "weighted_pnl_pct": None,
            "profit_count": 0,
            "loss_count": 0,
            "alert_tp_count": 0,
            "alert_sl_count": 0,
            "risk_count": 0,
            "industry_concentration": [],
            "concentration_warning": "",
        }

    pos_items: List[Tuple[float, Dict[str, Any]]] = []
    profit_count = 0
    loss_count = 0
    alert_tp_count = 0
    alert_sl_count = 0
    risk_count = 0
    ind_stats: Dict[str, Dict[str, Any]] = {}

    for w in matched:
        pos = parse_position_pct(w.get("position"))
        w_eff = pos if (pos is not None and pos > 0) else 0.0
        if pos is not None and pos > 0:
            pos_items.append((pos, w))

        pnl = _to_float(w.get("pnl_pct"))
        if pnl is not None:
            if pnl > 0:
                profit_count += 1
            elif pnl < 0:
                loss_count += 1

        ast = str(w.get("alert_status") or "")
        if "take_profit" in ast:
            alert_tp_count += 1
        if "stop_loss" in ast:
            alert_sl_count += 1

        has_risk = bool(w.get("upcoming_floats")) or bool(w.get("holder_reductions"))
        fc = w.get("latest_forecast")
        if isinstance(fc, dict) and fc.get("is_negative"):
            has_risk = True
        if has_risk:
            risk_count += 1

        ind = str(w.get("industry") or "未分类").strip() or "未分类"
        rec = ind_stats.setdefault(ind, {"industry": ind, "count": 0, "position_pct": 0.0})
        rec["count"] += 1
        rec["position_pct"] = round(rec["position_pct"] + w_eff, 2)

    has_positions = len(pos_items) > 0
    total_pos = round(sum(p for p, _ in pos_items), 2)

    # Weight by parsed position if available; otherwise equal-weight across matched items
    day_num, day_den = 0.0, 0.0
    pnl_num, pnl_den = 0.0, 0.0
    for w in matched:
        wt = parse_position_pct(w.get("position")) if has_positions else 1.0
        if wt is None or wt <= 0:
            continue
        dp = _to_float(w.get("pct_chg"))
        if dp is not None:
            day_num += wt * dp
            day_den += wt
        pn = _to_float(w.get("pnl_pct"))
        if pn is not None:
            pnl_num += wt * pn
            pnl_den += wt

    ind_list = sorted(ind_stats.values(), key=lambda x: (x["position_pct"], x["count"]), reverse=True)
    conc_warning = ""
    if ind_list:
        top = ind_list[0]
        if total_pos > 0 and top["position_pct"] / total_pos >= 0.5 and len(matched) >= 2:
            conc_warning = f"行业集中度偏高：{top['industry']} 占总仓位 {round(top['position_pct'] / total_pos * 100)}%"
        elif top["count"] >= 3:
            conc_warning = f"行业集中度偏高：{top['industry']} 持有 {top['count']} 只"

    return {
        "stock_count": len(matched),
        "total_position_pct": total_pos,
        "has_positions": has_positions,
        "weighted_day_pct": round(day_num / day_den, 2) if day_den > 0 else None,
        "weighted_pnl_pct": round(pnl_num / pnl_den, 2) if pnl_den > 0 else None,
        "profit_count": profit_count,
        "loss_count": loss_count,
        "alert_tp_count": alert_tp_count,
        "alert_sl_count": alert_sl_count,
        "risk_count": risk_count,
        "industry_concentration": ind_list,
        "concentration_warning": conc_warning,
    }


def _collect_day_prices(data_obj: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float]]:
    closes: Dict[str, float] = {}
    lows: Dict[str, float] = {}
    for src_key in ("watchlist", "emotion_candidates", "trend_candidates"):
        for item in data_obj.get(src_key) or []:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("symbol") or "").strip()
            c = _to_float(item.get("close"))
            if sym and c is not None and c > 0:
                closes[sym] = c
            l = _to_float(item.get("low"))
            if sym and l is not None and l > 0:
                lows[sym] = l
    for bt in data_obj.get("picks_backtest") or []:
        for s in bt.get("stocks") or []:
            sym = str(s.get("symbol") or "").strip()
            cc = _to_float(s.get("current_close"))
            if sym and cc is not None and cc > 0 and sym not in closes:
                closes[sym] = cc
    return closes, lows


def compute_ai_prediction_backtest(
    date_iso: str,
    data_dir: Path,
    lookback_days: int = 30,
) -> Dict[str, Any]:
    """Fixed-window T+1 / T+3 / T+5 absolute-return backtest for watchlist AI probs & potential picks."""
    if not data_dir.exists():
        return {"lookback_days": lookback_days, "sample_dates": 0, "watchlist_ai": {}, "potential_picks": {}}

    all_files = sorted(data_dir.glob("????-??-??.json"))
    candidate_files = [p for p in all_files if p.stem <= date_iso]
    if not candidate_files:
        return {"lookback_days": lookback_days, "sample_dates": 0, "watchlist_ai": {}, "potential_picks": {}}

    trading_dates: List[str] = []
    data_cache: Dict[str, Dict[str, Any]] = {}
    for p in candidate_files[-(lookback_days + 20) :]:
        d_obj = _read_json_safe(p)
        if not isinstance(d_obj, dict) or d_obj.get("is_trading_day") is False:
            continue
        trading_dates.append(p.stem)
        data_cache[p.stem] = d_obj
    if not trading_dates:
        return {"lookback_days": lookback_days, "sample_dates": 0, "watchlist_ai": {}, "potential_picks": {}}

    window_dates = trading_dates[-(lookback_days + 5) :]
    eval_dates = set(trading_dates[-lookback_days:])
    close_map: Dict[str, Dict[str, float]] = {}
    low_map: Dict[str, Dict[str, float]] = {}
    ana_map: Dict[str, Dict[str, Any]] = {}

    for d in window_dates:
        d_obj = data_cache.get(d) or {}
        cm, lm = _collect_day_prices(d_obj)
        close_map[d] = cm
        low_map[d] = lm
        a_obj = _read_json_safe(data_dir / f"{d}_analysis.json")
        if a_obj:
            ana_map[d] = a_obj

    open_cal = _load_open_calendar_dates(data_dir)
    cal_idx_map = {d: idx for idx, d in enumerate(open_cal)} if (open_cal and open_cal[-1] >= date_iso) else {}

    def _future_trading_date(base_idx: int, base_d: str, step: int) -> Optional[str]:
        if cal_idx_map and base_d in cal_idx_map:
            target_idx = cal_idx_map[base_d] + step
            if 0 <= target_idx < len(open_cal):
                return open_cal[target_idx]
            return None
        if base_idx + step < len(window_dates):
            return window_dates[base_idx + step]
        return None

    horizons = (1, 3, 5)
    wl_stats: Dict[int, List[Dict[str, Any]]] = {h: [] for h in horizons}
    pk_stats: Dict[int, List[float]] = {h: [] for h in horizons}
    sup_checks = 0
    sup_holds = 0

    for i, d in enumerate(window_dates):
        if d not in eval_dates:
            continue
        ana = ana_map.get(d)
        if not ana:
            continue
        c0_map = close_map.get(d, {})

        # Track A: watchlist_comments AI trend probabilities & support levels
        for wc in ana.get("watchlist_comments") or []:
            if not isinstance(wc, dict):
                continue
            sym = str(wc.get("symbol") or "").strip()
            entry = c0_map.get(sym)
            tp = wc.get("trend_prob") if isinstance(wc.get("trend_prob"), dict) else None
            if not sym or not entry or entry <= 0 or not tp:
                continue
            p_up = _to_float(tp.get("up")) or 0.0
            p_dn = _to_float(tp.get("down")) or 0.0

            for h in horizons:
                fut_d = _future_trading_date(i, d, h)
                if fut_d:
                    fut_c = close_map.get(fut_d, {}).get(sym)
                    if fut_c is not None and fut_c > 0:
                        ret_pct = (fut_c / entry - 1.0) * 100.0
                        wl_stats[h].append({"ret": ret_pct, "p_up": p_up, "p_dn": p_dn})

            sup = _to_float(wc.get("support_level"))
            if sup and sup > 0:
                fut_ds = [_future_trading_date(i, d, k) for k in (1, 2, 3)]
                lows_valid = [
                    lv
                    for fd in fut_ds
                    if fd and (lv := low_map.get(fd, {}).get(sym)) is not None and lv > 0
                ]
                if lows_valid:
                    sup_checks += 1
                    if min(lows_valid) >= sup * 0.99:
                        sup_holds += 1

        # Track B: potential_stocks picks
        for ps in ana.get("potential_stocks") or []:
            if not isinstance(ps, dict):
                continue
            sym = str(ps.get("symbol") or "").strip()
            entry = c0_map.get(sym)
            if not sym or not entry or entry <= 0:
                continue
            for h in horizons:
                fut_d = _future_trading_date(i, d, h)
                if fut_d:
                    fut_c = close_map.get(fut_d, {}).get(sym)
                    if fut_c is not None and fut_c > 0:
                        pk_stats[h].append((fut_c / entry - 1.0) * 100.0)

    wl_out: Dict[str, Any] = {}
    for h in horizons:
        rows = wl_stats[h]
        rets = [r["ret"] for r in rows]
        bulls = [r["ret"] for r in rows if r["p_up"] >= 50.0]
        bears = [r["ret"] for r in rows if r["p_dn"] >= 45.0]
        wl_out[f"t{h}"] = {
            "count": len(rows),
            "win_rate_pct": round(sum(1 for x in rets if x > 0) / len(rets) * 100.0, 1) if rets else None,
            "avg_ret_pct": _avg(rets, 2),
            "bull_call_count": len(bulls),
            "bull_win_rate_pct": round(sum(1 for x in bulls if x > 0) / len(bulls) * 100.0, 1) if bulls else None,
            "bull_avg_ret_pct": _avg(bulls, 2),
            "bear_call_count": len(bears),
            "bear_hit_rate_pct": round(sum(1 for x in bears if x < 0) / len(bears) * 100.0, 1) if bears else None,
        }
    wl_out["support_checks"] = sup_checks
    wl_out["support_hold_rate_pct"] = round(sup_holds / sup_checks * 100.0, 1) if sup_checks else None

    pk_out: Dict[str, Any] = {}
    for h in horizons:
        rets = pk_stats[h]
        wins = [x for x in rets if x > 0]
        losses = [abs(x) for x in rets if x < 0]
        plr = round((sum(wins) / len(wins)) / (sum(losses) / len(losses)), 2) if (wins and losses) else None
        pk_out[f"t{h}"] = {
            "count": len(rets),
            "win_rate_pct": round(len(wins) / len(rets) * 100.0, 1) if rets else None,
            "avg_ret_pct": _avg(rets, 2),
            "profit_loss_ratio": plr,
        }

    return {
        "lookback_days": lookback_days,
        "sample_dates": sum(1 for d in eval_dates if d in ana_map),
        "watchlist_ai": wl_out,
        "potential_picks": pk_out,
    }


def build_weekly_review(
    anchor_date_iso: str,
    data_dir: Path,
    notes_dir: Path,
    intraday_db_path: Optional[Path] = None,
    use_llm: bool = False,
    provider_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate Mon-Sun (or latest <=5 trading days) into a structured weekly review report."""
    all_files = sorted(data_dir.glob("????-??-??.json")) if data_dir.exists() else []
    available_dates: List[str] = []
    data_cache: Dict[str, Dict[str, Any]] = {}
    for p in all_files:
        if p.stem > anchor_date_iso:
            continue
        d_obj = _read_json_safe(p)
        if not isinstance(d_obj, dict) or d_obj.get("is_trading_day") is False:
            continue
        available_dates.append(p.stem)
        data_cache[p.stem] = d_obj
    try:
        anchor_dt = datetime.date.fromisoformat(anchor_date_iso)
    except ValueError:
        anchor_dt = datetime.date.today()

    mon = anchor_dt - datetime.timedelta(days=anchor_dt.weekday())
    sun = mon + datetime.timedelta(days=6)
    week_dates = [d for d in available_dates if mon.isoformat() <= d <= sun.isoformat()]
    if not week_dates:
        week_dates = available_dates[-5:]

    week_start = week_dates[0] if week_dates else mon.isoformat()
    week_end = week_dates[-1] if week_dates else anchor_date_iso

    daily_market: List[Dict[str, Any]] = []
    theme_counter: Dict[str, Dict[str, Any]] = {}
    stock_first_close: Dict[str, Dict[str, Any]] = {}
    stock_last_row: Dict[str, Dict[str, Any]] = {}
    notes: List[Dict[str, str]] = []
    last_data: Dict[str, Any] = {}

    for d in week_dates:
        d_obj = data_cache.get(d) or _read_json_safe(data_dir / f"{d}.json") or {}
        a_obj = _read_json_safe(data_dir / f"{d}_analysis.json") or {}
        last_data = d_obj
        mb = d_obj.get("market_breadth") or {}
        sent = d_obj.get("sentiment") or {}
        daily_market.append(
            {
                "date": d,
                "amount_yi": _to_float(mb.get("total_amount_yi")),
                "up_count": mb.get("up_count"),
                "down_count": mb.get("down_count"),
                "median_pct": _to_float(mb.get("median_pct_chg")),
                "limit_up": sent.get("limit_up_count"),
                "limit_down": sent.get("limit_down_count"),
                "seal_rate_pct": _to_float(sent.get("seal_rate_pct")),
                "max_board_height": sent.get("max_board_height"),
                "phase": str(a_obj.get("sentiment_phase") or ""),
            }
        )
        for c in (d_obj.get("concepts_top10") or [])[:10]:
            nm = str(c.get("name") or "").strip()
            if not nm:
                continue
            rec = theme_counter.setdefault(nm, {"name": nm, "hits": 0, "pct_sum": 0.0, "leading": ""})
            rec["hits"] += 1
            rec["pct_sum"] += _to_float(c.get("pct_change")) or 0.0
            if c.get("leading"):
                rec["leading"] = str(c["leading"])

        for w in d_obj.get("watchlist") or []:
            if not isinstance(w, dict) or not w.get("matched") or w.get("close") is None:
                continue
            sym = str(w.get("symbol") or "")
            if sym not in stock_first_close:
                pre_c = _to_float(w.get("pre_close"))
                base_c = pre_c if (pre_c is not None and pre_c > 0) else float(w["close"])
                stock_first_close[sym] = {"close": base_c, "date": d}
            stock_last_row[sym] = w

        np_path = notes_dir / f"{d}.md"
        if np_path.exists():
            txt = np_path.read_text(encoding="utf-8").strip()
            if txt:
                notes.append({"date": d, "content": txt})

    amts = [x["amount_yi"] for x in daily_market if x["amount_yi"] is not None]
    seals = [x["seal_rate_pct"] for x in daily_market if x["seal_rate_pct"] is not None]
    heights = [int(x["max_board_height"]) for x in daily_market if x["max_board_height"] is not None]

    top_themes = sorted(
        [
            {
                "name": v["name"],
                "hits": v["hits"],
                "avg_pct": round(v["pct_sum"] / max(1, v["hits"]), 2),
                "leading": v["leading"],
            }
            for v in theme_counter.values()
        ],
        key=lambda x: (x["hits"], x["avg_pct"]),
        reverse=True,
    )[:8]

    portfolio_weekly: List[Dict[str, Any]] = []
    for sym, last_w in stock_last_row.items():
        first_c = stock_first_close[sym]["close"]
        last_c = float(last_w["close"])
        wk_ret = round((last_c / first_c - 1.0) * 100.0, 2) if first_c > 0 else None
        portfolio_weekly.append(
            {
                "symbol": sym,
                "name": last_w.get("name", sym),
                "start_close": round(first_c, 2),
                "end_close": round(last_c, 2),
                "week_ret_pct": wk_ret,
                "pnl_pct": _to_float(last_w.get("pnl_pct")),
                "position": last_w.get("position") or "",
            }
        )
    portfolio_weekly.sort(key=lambda x: (x["week_ret_pct"] if x["week_ret_pct"] is not None else -999.0), reverse=True)
    portfolio_summary = compute_portfolio_summary(last_data.get("watchlist") or [])

    db_p = Path(intraday_db_path) if intraday_db_path is not None else INTRADAY_DB_PATH
    t0_week_rows: List[Dict[str, Any]] = []
    if db_p.exists() and week_dates:
        try:
            with closing(_connect_sqlite_ro(db_p)) as conn:
                tbl = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='t0_daily_signals'"
                ).fetchone()
                if tbl:
                    cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(t0_daily_signals)").fetchall()}
                    opt_cols = [
                        c if c in cols else f"NULL AS {c}"
                        for c in ("eval_status", "realized_ret_pct", "mfe_pct", "mae_pct", "barrier_outcome")
                    ]
                    sql = (
                        f"SELECT trade_date, bar_time, code, name, action_type, price, {', '.join(opt_cols)} "
                        f"FROM t0_daily_signals WHERE trade_date >= ? AND trade_date <= ?"
                    )
                    t0_week_rows = [dict(r) for r in conn.execute(sql, (week_start, week_end)).fetchall()]
        except Exception:
            t0_week_rows = []
    intraday_t0_weekly = _aggregate_t0_rows(t0_week_rows, days=len(week_dates) or 5)

    ai_backtest = compute_ai_prediction_backtest(week_end, data_dir, lookback_days=30)

    # Build deterministic rule summary & Markdown report
    avg_amt = _avg(amts, 1)
    avg_seal = _avg(seals, 1)
    max_h = max(heights) if heights else None
    t0_hr = f"{intraday_t0_weekly['hit_rate_pct']}%" if intraday_t0_weekly["hit_rate_pct"] is not None else "--"
    t0_ar = f"{intraday_t0_weekly['avg_ret_pct']:+.3f}%" if intraday_t0_weekly["avg_ret_pct"] is not None else "--"

    md_lines = [
        f"# 周度复盘总结（{week_start} ~ {week_end}）",
        "",
        f"覆盖交易日：`{', '.join(week_dates) if week_dates else '无数据'}`",
        "",
        "## 一、市场与情绪概览",
        f"- 日均成交额：**{avg_amt if avg_amt is not None else '--'} 亿元**",
        f"- 平均封板率：**{avg_seal if avg_seal is not None else '--'}%**｜最高连板：**{max_h if max_h is not None else '--'} 板**",
    ]
    if top_themes:
        th_str = "、".join(f"{t['name']}({t['hits']}次/{t['avg_pct']:+.2f}%)" for t in top_themes[:6])
        md_lines.append(f"- 高频领涨题材：{th_str}")

    md_lines.extend(["", "## 二、自选组合绝对收益"])
    if portfolio_weekly:
        for p in portfolio_weekly:
            wr = f"{p['week_ret_pct']:+.2f}%" if p["week_ret_pct"] is not None else "--"
            pn = f"{p['pnl_pct']:+.2f}%" if p["pnl_pct"] is not None else "--"
            pos = p["position"] or "-"
            md_lines.append(f"- **{p['name']} ({p['symbol']})**：本周 {wr}（{p['start_close']:.2f} → {p['end_close']:.2f}）｜持仓 {pos}｜累计浮盈 {pn}")
    else:
        md_lines.append("- 本周无自选股数据")

    md_lines.extend(
        [
            "",
            "## 三、盘中 T+0 实盘绝对收益",
            f"- 触发信号：{intraday_t0_weekly['total_signals']} 笔（已评 {intraday_t0_weekly['evaluated']} 笔）",
            f"- 命中率：**{t0_hr}**｜均值绝对收益：**{t0_ar}**",
        ]
    )

    wl_t3 = (ai_backtest.get("watchlist_ai") or {}).get("t3") or {}
    pk_t3 = (ai_backtest.get("potential_picks") or {}).get("t3") or {}
    md_lines.extend(
        [
            "",
            "## 四、近 30 日 AI 预判 T+3 绝对收益校准",
            f"- 自选股 AI（n={wl_t3.get('count', 0)}）：胜率 {wl_t3.get('win_rate_pct') if wl_t3.get('win_rate_pct') is not None else '--'}%｜均收益 {wl_t3.get('avg_ret_pct') if wl_t3.get('avg_ret_pct') is not None else '--'}%｜看涨(≥50%)胜率 {wl_t3.get('bull_win_rate_pct') if wl_t3.get('bull_win_rate_pct') is not None else '--'}%",
            f"- 潜力精选（n={pk_t3.get('count', 0)}）：胜率 {pk_t3.get('win_rate_pct') if pk_t3.get('win_rate_pct') is not None else '--'}%｜均收益 {pk_t3.get('avg_ret_pct') if pk_t3.get('avg_ret_pct') is not None else '--'}%｜盈亏比 {pk_t3.get('profit_loss_ratio') if pk_t3.get('profit_loss_ratio') is not None else '--'}",
        ]
    )

    if notes:
        md_lines.extend(["", "## 五、本周复盘日记摘录"])
        for n in notes:
            snippet = n["content"].replace("\n", " ")[:180]
            md_lines.append(f"- **{n['date']}**：{snippet}")

    rule_summary = (
        f"本周共 {len(week_dates)} 个交易日，日均成交 {avg_amt if avg_amt is not None else '--'} 亿元，"
        f"平均封板率 {avg_seal if avg_seal is not None else '--'}%；"
        f"盘中 T+0 已评 {intraday_t0_weekly['evaluated']} 笔（命中率 {t0_hr}，均收益 {t0_ar}）。"
    )

    ai_summary = ""
    ai_engine = ""
    ai_error = ""
    if use_llm:
        if not week_dates:
            ai_error = "当前周期暂无交易数据，无法调用 AI 提炼"
        else:
            try:
                from watchlist_ai import call_configured_llm

                sys_p = (
                    "你是一位严谨的 A 股交易复盘教练。请基于提供的本周真实统计数据（只考核绝对收益，不要对比指数），"
                    "输出简洁 JSON：{\"summary\": \"150-260字周度复盘总结，含本周绝对收益归因、做得好的点、需要修正的纪律、下周观察重点\"}"
                )
                usr_p = "\n".join(md_lines)
                parsed, eng, reason = call_configured_llm(sys_p, usr_p, provider_override=provider_override)
                if isinstance(parsed, dict) and parsed.get("summary"):
                    ai_summary = str(parsed["summary"]).strip()
                    ai_engine = eng
                    md_lines.extend(["", "## 六、AI 周度总结", ai_summary])
                else:
                    ai_error = reason or "AI 未返回有效总结内容（请检查 AI 模型配置）"
            except Exception as exc:
                ai_summary = ""
                ai_error = str(exc)[:200]

    return {
        "week_start": week_start,
        "week_end": week_end,
        "dates": week_dates,
        "market_summary": {
            "daily": daily_market,
            "avg_amount_yi": avg_amt,
            "avg_seal_rate_pct": avg_seal,
            "max_board_height": max_h,
        },
        "top_themes": top_themes,
        "portfolio_weekly": portfolio_weekly,
        "portfolio_summary": portfolio_summary,
        "intraday_t0_weekly": intraday_t0_weekly,
        "ai_backtest": ai_backtest,
        "notes": notes,
        "rule_summary": rule_summary,
        "ai_summary": ai_summary,
        "ai_engine": ai_engine,
        "ai_error": ai_error,
        "markdown": "\n".join(md_lines),
    }
