"""Lightweight pure-Python JSON-serialized Histogram GBDT filter for 5m intraday T+0.

Zero third-party dependencies (stdlib only) so `app/` runs identically in bare Python
environments without changing `requirements.txt`.
"""
from __future__ import annotations

import bisect
import json
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GBDT_MODEL_PATH = ROOT / "models" / "gbdt_t0.json"

FEATURE_NAMES: List[str] = [
    "boll_pos",
    "boll_width_pct",
    "rsi6",
    "rsi12",
    "kdj_k",
    "kdj_d",
    "kdj_j",
    "kdj_j_diff",
    "macd_dif_pct",
    "macd_hist_pct",
    "macd_hist_diff_pct",
    "ret_1bar",
    "ret_3bar",
    "ret_6bar",
    "ret_12bar",
    "bar_body_pct",
    "upper_shadow",
    "lower_shadow",
    "atr5_pct",
    "dist_high20_pct",
    "dist_low20_pct",
    "log_vol_ratio",
    "vol_trend3",
    "vwap_dev_pct",
    "vwap_dev_atr",
    "minute_of_day_norm",
    "is_open_30m",
    "is_close_30m",
    "intraday_ret_from_open",
    "buy_pts_norm",
    "sell_pts_norm",
    "cand_side",
    # v2 causal higher-timeframe, volatility-regime, and volume-price features
    "ret_24bar",
    "ret_48bar",
    "ema_spread_18_48_pct",
    "channel_pos_48",
    "trend_align",
    "atr_ratio_5_20",
    "consec_dir_bars",
    "clv",
    "cmf3",
    "cmf6",
    "pv_div3",
    "dist_day_extreme_atr",
]

_FEATURE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}


def _sigmoid(x: float) -> float:
    if x >= 15.0:
        return 1.0 / (1.0 + math.exp(-15.0))
    if x <= -15.0:
        return 1.0 / (1.0 + math.exp(15.0))
    return 1.0 / (1.0 + math.exp(-x))


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        out = float(v)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _parse_bar_date_and_hhmm(bar: Dict[str, Any]) -> Tuple[str, int, int, str]:
    """Parse date, hour, minute, normalized full_time from CSV, Tencent 12-digit, or HH:MM bar dicts."""
    ft = str(bar.get("full_time") or "").strip()
    tm = str(bar.get("time") or "").strip()

    # Format 1: "2026-12-25 14:35:00" (or "2026-12-25 14:35")
    if len(ft) >= 16 and ft[4] == "-" and ft[7] == "-":
        date_s = ft[:10]
        try:
            hh = int(ft[11:13])
            mm = int(ft[14:16])
        except ValueError:
            hh, mm = 10, 0
        norm_ft = f"{date_s} {hh:02d}:{mm:02d}:00" if len(ft) < 19 else ft[:19]
        return date_s, hh, mm, norm_ft

    # Format 2: Tencent mkline "202612251435" (12+ digits)
    if len(ft) >= 12 and ft[:12].isdigit():
        date_s = f"{ft[0:4]}-{ft[4:6]}-{ft[6:8]}"
        hh = int(ft[8:10])
        mm = int(ft[10:12])
        return date_s, hh, mm, f"{date_s} {hh:02d}:{mm:02d}:00"

    # Format 3: fallback using "time": "14:35" (unit tests / incomplete payloads)
    hh, mm = 10, 0
    if len(tm) >= 5 and ":" in tm:
        parts = tm.split(":", 1)
        try:
            hh = int(parts[0])
            mm = int(parts[1][:2])
        except ValueError:
            hh, mm = 10, 0
    date_s = str(bar.get("date") or "1970-01-01")[:10]
    norm_ft = ft if ft else f"{date_s} {hh:02d}:{mm:02d}:00"
    return date_s, hh, mm, norm_ft


def _trading_minute_index(hh: int, mm: int) -> int:
    """Map A-share 5m bar timestamp (09:30-11:30, 13:00-15:00) to 0..240."""
    m = hh * 60 + mm
    if m <= 11 * 60 + 30:
        return max(0, min(120, m - (9 * 60 + 30)))
    return max(120, min(240, 120 + m - (13 * 60)))


def _ema_series(vals: List[float], period: int) -> List[float]:
    n = len(vals)
    if n == 0:
        return []
    k = 2.0 / (period + 1.0)
    out = [vals[0]] * n
    prev = vals[0]
    for i in range(1, n):
        prev = vals[i] * k + prev * (1.0 - k)
        out[i] = prev
    return out


def _rsi_series(closes: List[float], period: int) -> List[float]:
    n = len(closes)
    out = [50.0] * n
    if n < period + 1:
        return out
    gains = [0.0] * (n - 1)
    losses = [0.0] * (n - 1)
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        if diff > 0.0:
            gains[i - 1] = diff
        elif diff < 0.0:
            losses[i - 1] = -diff
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    if avg_loss <= 1e-9:
        out[period] = 100.0 if avg_gain > 0.0 else 50.0
    else:
        out[period] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    pm1 = period - 1
    for i in range(period, n - 1):
        avg_gain = (avg_gain * pm1 + gains[i]) / period
        avg_loss = (avg_loss * pm1 + losses[i]) / period
        if avg_loss <= 1e-9:
            out[i + 1] = 100.0 if avg_gain > 0.0 else 50.0
        else:
            out[i + 1] = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def compute_confluence_points(
    boll_pos: float,
    rsi6: float,
    kdj_j: float,
    kdj_j_prev: float,
    macd_hist: float,
    macd_hist_prev: float,
    lower_shadow: float,
    upper_shadow: float,
    close: float,
    open_p: float,
    vol_ratio: float,
    vwap_dev_pct: float,
) -> Tuple[float, float]:
    """Exact confluence point scoring matching `app/analytics/intraday_t0.py`."""
    buy_pts = 0.0
    if boll_pos <= 0.06:
        buy_pts += 26.0
    elif boll_pos <= 0.16:
        buy_pts += 15.0
    if rsi6 <= 20.0:
        buy_pts += 24.0
    elif rsi6 <= 28.0:
        buy_pts += 13.0
    if kdj_j <= 8.0:
        buy_pts += 20.0
        if kdj_j > kdj_j_prev:
            buy_pts += 6.0
    elif kdj_j <= 18.0 and kdj_j > kdj_j_prev:
        buy_pts += 11.0
    if macd_hist < 0.0 and macd_hist > macd_hist_prev:
        buy_pts += 14.0
    if (lower_shadow >= 0.42 or close > open_p) and vol_ratio >= 1.25 and boll_pos <= 0.25:
        buy_pts += 14.0
    if vwap_dev_pct <= -0.65:
        buy_pts += 8.0

    sell_pts = 0.0
    if boll_pos >= 0.94:
        sell_pts += 26.0
    elif boll_pos >= 0.84:
        sell_pts += 15.0
    if rsi6 >= 80.0:
        sell_pts += 24.0
    elif rsi6 >= 72.0:
        sell_pts += 13.0
    if kdj_j >= 92.0:
        sell_pts += 20.0
        if kdj_j < kdj_j_prev:
            sell_pts += 6.0
    elif kdj_j >= 82.0 and kdj_j < kdj_j_prev:
        sell_pts += 11.0
    if macd_hist > 0.0 and macd_hist < macd_hist_prev:
        sell_pts += 14.0
    if (upper_shadow >= 0.42 or close < open_p) and vol_ratio >= 1.25 and boll_pos >= 0.75:
        sell_pts += 14.0
    if vwap_dev_pct >= 0.65:
        sell_pts += 8.0

    return buy_pts, sell_pts


def _detect_candidate_side(boll_pos: float, rsi6: float, kdj_j: float) -> float:
    is_os = (boll_pos <= 0.25) or (rsi6 <= 30.0) or (kdj_j <= 20.0)
    is_ob = (boll_pos >= 0.75) or (rsi6 >= 70.0) or (kdj_j >= 80.0)
    if is_os and is_ob:
        return 1.0 if boll_pos < 0.5 else -1.0
    if is_os:
        return 1.0
    if is_ob:
        return -1.0
    return 0.0


def extract_5m_features_series(bars: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strictly causal O(N) extraction of the 32 tabular features from bar index 26 onward."""
    n = len(bars)
    if n < 27:
        return []

    opens: List[float] = []
    highs: List[float] = []
    lows: List[float] = []
    closes: List[float] = []
    vols: List[float] = []
    dates: List[str] = []
    hhs: List[int] = []
    mms: List[int] = []
    norm_fts: List[str] = []

    for b in bars:
        opens.append(_safe_float(b.get("open")))
        highs.append(_safe_float(b.get("high")))
        lows.append(_safe_float(b.get("low")))
        closes.append(_safe_float(b.get("close")))
        vols.append(max(0.0, _safe_float(b.get("volume"))))
        ds, hh, mm, nft = _parse_bar_date_and_hhmm(b)
        dates.append(ds)
        hhs.append(hh)
        mms.append(mm)
        norm_fts.append(nft)

    rsi6 = _rsi_series(closes, 6)
    rsi12 = _rsi_series(closes, 12)

    ema12 = _ema_series(closes, 12)
    ema18 = _ema_series(closes, 18)
    ema26 = _ema_series(closes, 26)
    ema48 = _ema_series(closes, 48)
    dif = [ema12[i] - ema26[i] for i in range(n)]
    dea = _ema_series(dif, 9)
    hist = [(dif[i] - dea[i]) * 2.0 for i in range(n)]

    kdj_k = [50.0] * n
    kdj_d = [50.0] * n
    kdj_j = [50.0] * n
    k_val, d_val, j_val = 50.0, 50.0, 50.0
    for i in range(8, n):
        lo = min(lows[i - 8 : i + 1])
        hi = max(highs[i - 8 : i + 1])
        rsv = 50.0 if hi <= lo else (closes[i] - lo) / (hi - lo) * 100.0
        k_val = (2.0 / 3.0) * k_val + (1.0 / 3.0) * rsv
        d_val = (2.0 / 3.0) * d_val + (1.0 / 3.0) * k_val
        j_val = 3.0 * k_val - 2.0 * d_val
        kdj_k[i] = k_val
        kdj_d[i] = d_val
        kdj_j[i] = j_val

    tr = [0.0] * n
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        prev_c = closes[i - 1]
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - prev_c), abs(lows[i] - prev_c))

    typ_vol = [((highs[i] + lows[i] + closes[i]) / 3.0) * vols[i] for i in range(n)]

    day_open = [closes[0]] * n
    day_high = [highs[0]] * n
    day_low = [lows[0]] * n
    cur_day = ""
    cur_open = closes[0]
    cur_high = highs[0]
    cur_low = lows[0]
    for i in range(n):
        if dates[i] != cur_day:
            cur_day = dates[i]
            cur_open = opens[i] if opens[i] > 0.0 else closes[i]
            cur_high = highs[i]
            cur_low = lows[i]
        else:
            if highs[i] > cur_high:
                cur_high = highs[i]
            if lows[i] < cur_low:
                cur_low = lows[i]
        day_open[i] = cur_open
        day_high[i] = cur_high
        day_low[i] = cur_low

    # Signed consecutive up/down 5m close bars (strictly causal)
    consec_dir = [0.0] * n
    cur_streak = 0
    for i in range(1, n):
        if closes[i] > closes[i - 1]:
            cur_streak = cur_streak + 1 if cur_streak > 0 else 1
        elif closes[i] < closes[i - 1]:
            cur_streak = cur_streak - 1 if cur_streak < 0 else -1
        else:
            cur_streak = 0
        if cur_streak > 8:
            consec_dir[i] = 8.0
        elif cur_streak < -8:
            consec_dir[i] = -8.0
        else:
            consec_dir[i] = float(cur_streak)

    # Close Location Value (CLV) per bar in [-1, 1]
    clv_arr = [0.0] * n
    for i in range(n):
        br_i = highs[i] - lows[i]
        if br_i > 1e-6:
            clv_arr[i] = ((closes[i] - lows[i]) - (highs[i] - closes[i])) / br_i

    out: List[Dict[str, Any]] = []
    for i in range(26, n):
        c = closes[i]
        if c <= 0.0 or not math.isfinite(c):
            continue

        # BOLL(20, 2.0) - population variance matching numpy.std and intraday_t0._compute_boll
        w20 = closes[i - 19 : i + 1]
        mid = sum(w20) / 20.0
        var = sum((x - mid) * (x - mid) for x in w20) / 20.0
        std = math.sqrt(var)
        upper = mid + 2.0 * std
        lower = mid - 2.0 * std
        boll_pos = 0.5 if upper <= lower else (c - lower) / (upper - lower)
        boll_width_pct = (upper - lower) / max(1e-6, mid) * 100.0

        # Volume ratio (vs previous 10 bars)
        avg_vol10 = sum(vols[i - 10 : i]) / 10.0
        vol_ratio = vols[i] / max(1.0, avg_vol10)
        log_vol_ratio = math.log1p(max(0.0, vol_ratio))
        avg_vol3 = (vols[i - 2] + vols[i - 1] + vols[i]) / 3.0
        vol_trend3 = avg_vol3 / max(1.0, avg_vol10) - 1.0

        # VWAP (recent 24 bars)
        tv = sum(typ_vol[i - 23 : i + 1])
        vv = sum(vols[i - 23 : i + 1])
        vwap = (tv / vv) if vv > 0.0 else mid
        vwap_dev_pct = (c - vwap) / max(1e-6, vwap) * 100.0

        # ATR5 (10-bar mean TR matching intraday_t0)
        atr5 = sum(tr[i - 9 : i + 1]) / 10.0
        if atr5 < c * 1e-4:
            atr5 = c * 1e-4
        atr5_pct = atr5 / c * 100.0
        vwap_dev_atr = (c - vwap) / atr5

        # Candle geometry
        o = opens[i]
        h = highs[i]
        l = lows[i]
        br = max(1e-6, h - l)
        lower_shadow = (min(o, c) - l) / br
        upper_shadow = (h - max(o, c)) / br
        bar_body_pct = (c - o) / max(1e-6, o) * 100.0

        # Returns & swing distances
        ret_1bar = (c - closes[i - 1]) / max(1e-6, closes[i - 1]) * 100.0
        ret_3bar = (c - closes[i - 3]) / max(1e-6, closes[i - 3]) * 100.0
        ret_6bar = (c - closes[i - 6]) / max(1e-6, closes[i - 6]) * 100.0
        ret_12bar = (c - closes[i - 12]) / max(1e-6, closes[i - 12]) * 100.0

        high20 = max(highs[i - 19 : i + 1])
        low20 = min(lows[i - 19 : i + 1])
        dist_high20_pct = (c - high20) / max(1e-6, c) * 100.0
        dist_low20_pct = (c - low20) / max(1e-6, c) * 100.0

        # Derivatives / diffs
        kdj_j_diff = kdj_j[i] - kdj_j[i - 1]
        macd_dif_pct = dif[i] / c * 100.0
        macd_hist_pct = hist[i] / c * 100.0
        macd_hist_diff_pct = (hist[i] - hist[i - 1]) / c * 100.0

        # Intraday time features
        tmin = _trading_minute_index(hhs[i], mms[i])
        minute_of_day_norm = tmin / 240.0
        is_open_30m = 1.0 if tmin <= 30 else 0.0
        is_close_30m = 1.0 if tmin >= 210 else 0.0
        intraday_ret_from_open = (c - day_open[i]) / max(1e-6, day_open[i]) * 100.0

        r6 = rsi6[i]
        kj = kdj_j[i]
        kj_prev = kdj_j[i - 1]
        mh = hist[i]
        mh_prev = hist[i - 1]

        buy_pts, sell_pts = compute_confluence_points(
            boll_pos=boll_pos,
            rsi6=r6,
            kdj_j=kj,
            kdj_j_prev=kj_prev,
            macd_hist=mh,
            macd_hist_prev=mh_prev,
            lower_shadow=lower_shadow,
            upper_shadow=upper_shadow,
            close=c,
            open_p=o,
            vol_ratio=vol_ratio,
            vwap_dev_pct=vwap_dev_pct,
        )
        cand_side = _detect_candidate_side(boll_pos, r6, kj)

        # v2 causal higher-TF, volatility-regime, and volume-price features
        i24 = max(0, i - 24)
        i48 = max(0, i - 48)
        ret_24bar = (c - closes[i24]) / max(1e-6, closes[i24]) * 100.0
        ret_48bar = (c - closes[i48]) / max(1e-6, closes[i48]) * 100.0
        ema_spread_18_48_pct = (ema18[i] - ema48[i]) / c * 100.0

        w48_start = max(0, i - 47)
        high48 = max(highs[w48_start : i + 1])
        low48 = min(lows[w48_start : i + 1])
        channel_pos_48 = 0.5 if high48 <= low48 else (c - low48) / (high48 - low48)
        trend_align = cand_side * ema_spread_18_48_pct

        w20_start = max(0, i - 19)
        atr20 = sum(tr[w20_start : i + 1]) / max(1, i + 1 - w20_start)
        atr_ratio_5_20 = atr5 / max(atr20, c * 1e-4)

        clv = clv_arr[i]
        v3_sum = sum(vols[i - 2 : i + 1])
        if v3_sum > 0.0:
            cmf3 = sum(clv_arr[k] * vols[k] for k in range(i - 2, i + 1)) / v3_sum
        else:
            cmf3 = sum(clv_arr[i - 2 : i + 1]) / 3.0

        v6_sum = sum(vols[i - 5 : i + 1])
        if v6_sum > 0.0:
            cmf6 = sum(clv_arr[k] * vols[k] for k in range(i - 5, i + 1)) / v6_sum
        else:
            cmf6 = sum(clv_arr[i - 5 : i + 1]) / 6.0

        ret3_norm = max(-1.0, min(1.0, ret_3bar / max(0.2, atr5_pct * 2.0)))
        pv_div3 = cand_side * (cmf3 - ret3_norm)

        if cand_side > 0.0:
            dist_day_extreme_atr = (c - day_low[i]) / atr5
        elif cand_side < 0.0:
            dist_day_extreme_atr = (day_high[i] - c) / atr5
        else:
            dist_day_extreme_atr = 0.0

        feats = [
            boll_pos,
            boll_width_pct,
            r6,
            rsi12[i],
            kdj_k[i],
            kdj_d[i],
            kj,
            kdj_j_diff,
            macd_dif_pct,
            macd_hist_pct,
            macd_hist_diff_pct,
            ret_1bar,
            ret_3bar,
            ret_6bar,
            ret_12bar,
            bar_body_pct,
            upper_shadow,
            lower_shadow,
            atr5_pct,
            dist_high20_pct,
            dist_low20_pct,
            log_vol_ratio,
            vol_trend3,
            vwap_dev_pct,
            vwap_dev_atr,
            minute_of_day_norm,
            is_open_30m,
            is_close_30m,
            intraday_ret_from_open,
            buy_pts / 100.0,
            sell_pts / 100.0,
            cand_side,
            ret_24bar,
            ret_48bar,
            ema_spread_18_48_pct,
            channel_pos_48,
            trend_align,
            atr_ratio_5_20,
            consec_dir[i],
            clv,
            cmf3,
            cmf6,
            pv_div3,
            dist_day_extreme_atr,
        ]

        out.append(
            {
                "idx": i,
                "date": dates[i],
                "full_time": norm_fts[i],
                "close": c,
                "atr5": atr5,
                "cand_side": cand_side,
                "features": feats,
            }
        )

    return out


def extract_5m_features_single(bars: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract causal features for the latest bar, bit-exact with `extract_5m_features_series(bars)[-1]`."""
    series = extract_5m_features_series(bars)
    if not series:
        return None
    return series[-1]


def _eval_tree(node: Dict[str, Any], binned: List[int]) -> float:
    cur = node
    while True:
        feat = cur.get("f")
        if feat is None:
            return float(cur["v"])
        if binned[feat] <= cur["t"]:
            cur = cur["l"]
        else:
            cur = cur["r"]


def score_raw_from_model(model: Dict[str, Any], features: List[float]) -> float:
    """Compute raw log-odds margin from a serialized Histogram GBDT dict.

    Supports name-based feature projection so older subset-feature models (e.g. v1 32-feat)
    can be evaluated apples-to-apples against newer feature vectors (e.g. v2 44-feat).
    """
    edges: List[List[float]] = model["edges"]
    model_names = model.get("feature_names")
    if isinstance(model_names, list) and len(model_names) == len(edges) and len(features) != len(edges):
        proj = [features[_FEATURE_INDEX[name]] for name in model_names]
    else:
        proj = features
    binned = [
        bisect.bisect_right(edges[j], proj[j]) if edges[j] else 0
        for j in range(len(edges))
    ]
    score = float(model.get("init_score", 0.0))
    lr = float(model.get("lr", 0.06))
    for tree in model.get("trees", []):
        score += lr * _eval_tree(tree, binned)
    return score


def resolve_side_calibration(model: Dict[str, Any], side: Optional[str] = None) -> Dict[str, float]:
    """Return Platt calibration & thresholds for a side ('buy'/'sell'), falling back to global."""
    base = {
        "platt_a": float(model.get("platt_a", 1.0)),
        "platt_b": float(model.get("platt_b", 0.0)),
        "base_rate": float(model.get("base_rate", 0.38)),
        "pass_threshold": float(model.get("pass_threshold", 0.50)),
        "strong_threshold": float(model.get("strong_threshold", 0.60)),
    }
    side_map = model.get("side_calibration")
    if side in ("buy", "sell") and isinstance(side_map, dict):
        sc = side_map.get(side)
        if isinstance(sc, dict):
            for k in ("platt_a", "platt_b", "base_rate", "pass_threshold", "strong_threshold"):
                if sc.get(k) is not None:
                    base[k] = float(sc[k])
    return base


def predict_proba_from_model(
    model: Dict[str, Any],
    features: List[float],
    side: Optional[str] = None,
) -> Tuple[float, float]:
    """Return `(calibrated_prob, raw_prob)` from a serialized GBDT model dict."""
    raw_score = score_raw_from_model(model, features)
    raw_prob = _sigmoid(raw_score)
    cal = resolve_side_calibration(model, side)
    calib_prob = _sigmoid(cal["platt_a"] * raw_score + cal["platt_b"])
    return calib_prob, raw_prob


class GbdtT0Filter:
    """Pure-Python runtime loader & predictor for `models/gbdt_t0.json` with throttled mtime auto-reload."""

    def __init__(self, model_path: Path = DEFAULT_GBDT_MODEL_PATH, mtime_check_interval: float = 2.0) -> None:
        self.model_path = Path(model_path)
        self._mtime_check_interval = float(mtime_check_interval)
        self._lock = threading.Lock()
        self._model: Optional[Dict[str, Any]] = None
        self._mtime: Optional[float] = None
        self._last_check_ts: float = 0.0
        self._loaded_once: bool = False

    def _validate_model(self, data: Any) -> bool:
        if not isinstance(data, dict):
            return False
        if "edges" not in data or "trees" not in data or "feature_names" not in data:
            return False
        fnames = data["feature_names"]
        if not isinstance(data["edges"], list) or not isinstance(data["trees"], list) or not isinstance(fnames, list):
            return False
        if len(data["edges"]) != len(fnames) or not fnames:
            return False
        if not all(isinstance(nm, str) and nm in _FEATURE_INDEX for nm in fnames):
            return False
        return True

    def reload(self, preserve_on_error: bool = False) -> bool:
        """Force reload from `self.model_path`. Returns True if a valid model is loaded."""
        with self._lock:
            self._last_check_ts = time.monotonic()
            self._loaded_once = True
            if not self.model_path.exists():
                self._model = None
                self._mtime = None
                return False
            try:
                st = self.model_path.stat()
                data = json.loads(self.model_path.read_text(encoding="utf-8"))
                if not self._validate_model(data):
                    if not (preserve_on_error and self._model is not None):
                        self._model = None
                        self._mtime = None
                    return preserve_on_error and self._model is not None
                self._model = data
                self._mtime = st.st_mtime
                return True
            except Exception:
                if not (preserve_on_error and self._model is not None):
                    self._model = None
                    self._mtime = None
                return preserve_on_error and self._model is not None

    def _ensure_loaded(self) -> bool:
        with self._lock:
            need_init = not self._loaded_once
            now = time.monotonic()
            if not need_init:
                if now - self._last_check_ts < self._mtime_check_interval:
                    return self._model is not None
                self._last_check_ts = now
                if not self.model_path.exists():
                    self._model = None
                    self._mtime = None
                    return False
                try:
                    cur_mtime = self.model_path.stat().st_mtime
                except OSError:
                    return self._model is not None
                if self._mtime == cur_mtime:
                    return self._model is not None
        return self.reload(preserve_on_error=not need_init)

    def predict(self, bars: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not self._ensure_loaded():
            return None
        with self._lock:
            model = self._model
        if model is None:
            return None
        feat_row = extract_5m_features_single(bars)
        if feat_row is None:
            return None
        pass_thr = float(model.get("pass_threshold", 0.50))
        strong_thr = float(model.get("strong_threshold", 0.60))
        base_rate = float(model.get("base_rate", 0.38))
        trained_at = str(model.get("trained_at", ""))

        cand_side = float(feat_row["cand_side"])
        if cand_side == 0.0:
            return {
                "in_candidate": False,
                "side": "neutral",
                "prob": None,
                "prob_pct": None,
                "passed": False,
                "strong": False,
                "pass_threshold": pass_thr,
                "base_rate": base_rate,
                "engine": "GBDT(t0)",
                "trained_at": trained_at,
            }

        side_str = "buy" if cand_side > 0.0 else "sell"
        cal = resolve_side_calibration(model, side_str)
        pass_thr = cal["pass_threshold"]
        strong_thr = cal["strong_threshold"]
        base_rate = cal["base_rate"]

        prob, raw_prob = predict_proba_from_model(model, feat_row["features"], side=side_str)
        prob_pct = int(round(prob * 100.0))
        passed = prob >= pass_thr
        strong = prob >= strong_thr
        lift = round(prob - base_rate, 4)

        return {
            "in_candidate": True,
            "side": side_str,
            "prob": round(prob, 4),
            "prob_pct": prob_pct,
            "raw_prob": round(raw_prob, 4),
            "passed": passed,
            "strong": strong,
            "pass_threshold": pass_thr,
            "strong_threshold": strong_thr,
            "base_rate": base_rate,
            "lift": lift,
            "engine": "GBDT(t0)",
            "trained_at": trained_at,
        }

    def get_status(self) -> Dict[str, Any]:
        ready = self._ensure_loaded()
        with self._lock:
            model = self._model
        if not ready or model is None:
            return {
                "ready": False,
                "model_path": str(self.model_path),
                "trained_at": "",
                "pass_threshold": None,
                "side_thresholds": None,
                "metrics": {},
            }
        side_map = model.get("side_calibration")
        side_thresholds: Optional[Dict[str, float]] = None
        if isinstance(side_map, dict):
            st_buy = resolve_side_calibration(model, "buy")["pass_threshold"]
            st_sell = resolve_side_calibration(model, "sell")["pass_threshold"]
            side_thresholds = {"buy": st_buy, "sell": st_sell}
        return {
            "ready": True,
            "model_path": str(self.model_path),
            "trained_at": str(model.get("trained_at", "")),
            "pass_threshold": model.get("pass_threshold"),
            "side_thresholds": side_thresholds,
            "metrics": dict(model.get("metrics") or {}),
        }
