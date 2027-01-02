from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List


def _ema(vals: List[float], period: int) -> List[float]:
    if not vals:
        return []
    k = 2.0 / (period + 1)
    out = [vals[0]]
    for v in vals[1:]:
        out.append(v * k + out[-1] * (1.0 - k))
    return out


def _compute_rsi(closes: List[float], period: int = 6) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains = []
    losses = []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss <= 1e-9:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - 100.0 / (1.0 + rs), 1)


def _compute_kdj(bars: List[Dict[str, Any]], period: int = 9) -> Dict[str, float]:
    if len(bars) < period:
        return {"k": 50.0, "d": 50.0, "j": 50.0, "j_prev": 50.0}
    k = 50.0
    d = 50.0
    j_prev = 50.0
    j = 50.0
    for i in range(period - 1, len(bars)):
        window = bars[i - period + 1 : i + 1]
        lo = min(b["low"] for b in window)
        hi = max(b["high"] for b in window)
        rsv = 50.0 if hi <= lo else (bars[i]["close"] - lo) / (hi - lo) * 100.0
        j_prev = j
        k = 2.0 / 3.0 * k + 1.0 / 3.0 * rsv
        d = 2.0 / 3.0 * d + 1.0 / 3.0 * k
        j = 3.0 * k - 2.0 * d
    return {"k": round(k, 1), "d": round(d, 1), "j": round(j, 1), "j_prev": round(j_prev, 1)}


def _compute_macd(closes: List[float]) -> Dict[str, float]:
    if len(closes) < 26:
        return {"dif": 0.0, "dea": 0.0, "hist": 0.0, "hist_prev": 0.0}
    ema12 = _ema(closes, 12)
    ema26 = _ema(closes, 26)
    dif = [a - b for a, b in zip(ema12, ema26)]
    dea = _ema(dif, 9)
    hist = [(a - b) * 2.0 for a, b in zip(dif, dea)]
    return {
        "dif": round(dif[-1], 3),
        "dea": round(dea[-1], 3),
        "hist": round(hist[-1], 3),
        "hist_prev": round(hist[-2], 3) if len(hist) >= 2 else 0.0,
    }


def _compute_boll(closes: List[float], period: int = 20, num_std: float = 2.0) -> Dict[str, float]:
    if len(closes) < period:
        mid = closes[-1] if closes else 0.0
        return {"upper": mid, "mid": mid, "lower": mid, "pos": 0.5}
    w = closes[-period:]
    mid = sum(w) / period
    var = sum((x - mid) ** 2 for x in w) / period
    std = math.sqrt(var)
    upper = mid + num_std * std
    lower = mid - num_std * std
    pos = 0.5 if upper <= lower else (closes[-1] - lower) / (upper - lower)
    return {
        "upper": round(upper, 2),
        "mid": round(mid, 2),
        "lower": round(lower, 2),
        "pos": round(pos, 3),
    }


def analyze_5m_t0_signal(
    code: str,
    name: str,
    bars: List[Dict[str, Any]],
    gbdt_result: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Analyze 5-minute K-line multi-factor confluence for intraday High-Sell (高抛) / Low-Buy (低吸).
    When `gbdt_result` is provided for a candidate bar, uses its Platt-calibrated probability
    to gate false signals and replace the heuristic `win_rate` display.
    """
    if len(bars) < 22:
        return {
            "code": code,
            "name": name,
            "time": datetime.now().strftime("%H:%M:%S"),
            "price": bars[-1]["close"] if bars else 0.0,
            "action": "观望等待",
            "action_type": "neutral",
            "win_rate": 50,
            "rule_score": 0,
            "rule_win_rate": 50,
            "gbdt": None,
            "alert_now": False,
            "reasons": ["5分钟K线样本不足22根，暂不触发信号"],
            "indicators": {},
            "levels": {},
            "engine": "5m量化共振引擎",
        }

    closes = [b["close"] for b in bars]
    vols = [b["volume"] for b in bars]
    last = bars[-1]
    prev = bars[-2]
    price = last["close"]

    boll = _compute_boll(closes, 20, 2.0)
    rsi6 = _compute_rsi(closes, 6)
    kdj = _compute_kdj(bars, 9)
    macd = _compute_macd(closes)

    avg_vol10 = sum(vols[-11:-1]) / 10.0 if len(vols) >= 11 else (sum(vols) / max(1, len(vols)))
    vol_ratio = round(last["volume"] / max(1.0, avg_vol10), 2)

    # Approximate intraday VWAP from recent 24 bars (2 hours)
    vwap_bars = bars[-24:]
    tot_v = sum(b["volume"] for b in vwap_bars)
    vwap = (
        sum(((b["high"] + b["low"] + b["close"]) / 3.0) * b["volume"] for b in vwap_bars) / tot_v
        if tot_v > 0
        else boll["mid"]
    )
    vwap_dev_pct = round((price - vwap) / vwap * 100.0, 2) if vwap > 0 else 0.0

    bar_range = max(1e-6, last["high"] - last["low"])
    lower_shadow = (min(last["open"], last["close"]) - last["low"]) / bar_range
    upper_shadow = (last["high"] - max(last["open"], last["close"])) / bar_range

    # --- Score Low-Buy (低吸) confluence (max ~100) ---
    buy_pts = 0.0
    buy_reasons: List[str] = []
    if boll["pos"] <= 0.06:
        buy_pts += 26
        buy_reasons.append(f"5m触及/跌破布林下轨({boll['lower']})")
    elif boll["pos"] <= 0.16:
        buy_pts += 15
        buy_reasons.append(f"5m贴近布林下轨区间")

    if rsi6 <= 20:
        buy_pts += 24
        buy_reasons.append(f"5m RSI6={rsi6} 深度超卖")
    elif rsi6 <= 28:
        buy_pts += 13
        buy_reasons.append(f"5m RSI6={rsi6} 偏超卖")

    if kdj["j"] <= 8:
        buy_pts += 20
        if kdj["j"] > kdj["j_prev"]:
            buy_pts += 6
            buy_reasons.append(f"5m KDJ-J={kdj['j']} 超卖拐头向上")
        else:
            buy_reasons.append(f"5m KDJ-J={kdj['j']} 极值超卖")
    elif kdj["j"] <= 18 and kdj["j"] > kdj["j_prev"]:
        buy_pts += 11
        buy_reasons.append(f"5m KDJ低位拐头")

    if macd["hist"] < 0 and macd["hist"] > macd["hist_prev"]:
        buy_pts += 14
        buy_reasons.append("5m MACD绿柱缩短(空头衰竭)")
    if (lower_shadow >= 0.42 or last["close"] > last["open"]) and vol_ratio >= 1.25 and boll["pos"] <= 0.25:
        buy_pts += 14
        buy_reasons.append(f"低位放量承接(量比{vol_ratio})")
    if vwap_dev_pct <= -0.65:
        buy_pts += 8
        buy_reasons.append(f"低于5m均价线{vwap_dev_pct}%")

    # --- Score High-Sell (高抛) confluence (max ~100) ---
    sell_pts = 0.0
    sell_reasons: List[str] = []
    if boll["pos"] >= 0.94:
        sell_pts += 26
        sell_reasons.append(f"5m触及/突破布林上轨({boll['upper']})")
    elif boll["pos"] >= 0.84:
        sell_pts += 15
        sell_reasons.append("5m贴近布林上轨压力区")

    if rsi6 >= 80:
        sell_pts += 24
        sell_reasons.append(f"5m RSI6={rsi6} 深度超买")
    elif rsi6 >= 72:
        sell_pts += 13
        sell_reasons.append(f"5m RSI6={rsi6} 偏超买")

    if kdj["j"] >= 92:
        sell_pts += 20
        if kdj["j"] < kdj["j_prev"]:
            sell_pts += 6
            sell_reasons.append(f"5m KDJ-J={kdj['j']} 超买拐头向下")
        else:
            sell_reasons.append(f"5m KDJ-J={kdj['j']} 极值超买")
    elif kdj["j"] >= 82 and kdj["j"] < kdj["j_prev"]:
        sell_pts += 11
        sell_reasons.append("5m KDJ高位拐头")

    if macd["hist"] > 0 and macd["hist"] < macd["hist_prev"]:
        sell_pts += 14
        sell_reasons.append("5m MACD红柱缩短(多头衰竭)")
    if (upper_shadow >= 0.42 or last["close"] < last["open"]) and vol_ratio >= 1.25 and boll["pos"] >= 0.75:
        sell_pts += 14
        sell_reasons.append(f"高位放量滞涨(量比{vol_ratio})")
    if vwap_dev_pct >= 0.65:
        sell_pts += 8
        sell_reasons.append(f"高于5m均价线+{vwap_dev_pct}%")

    engine_label = "5m共振 + GBDT(t0)" if gbdt_result else "5m量化共振引擎"

    # Convert confluence score into heuristic win-rate (50 - 97)
    # Require >= 82 confluence points to cross > 90% win-rate alert threshold when GBDT is absent
    def pts_to_winrate(pts: float) -> int:
        if pts >= 82:
            return min(97, int(round(91 + (pts - 82) * 0.35)))
        if pts >= 55:
            return int(round(72 + (pts - 55) * 0.65))
        if pts >= 30:
            return int(round(58 + (pts - 30) * 0.55))
        return int(round(50 + pts * 0.25))

    rule_score = int(round(max(buy_pts, sell_pts)))
    if buy_pts >= sell_pts and buy_pts >= 40:
        rule_win_rate = pts_to_winrate(buy_pts)
        raw_type = "buy"
        reasons = buy_reasons
    elif sell_pts > buy_pts and sell_pts >= 40:
        rule_win_rate = pts_to_winrate(sell_pts)
        raw_type = "sell"
        reasons = sell_reasons
    else:
        rule_win_rate = max(50, pts_to_winrate(max(buy_pts, sell_pts)))
        raw_type = "neutral"
        reasons = []

    win_rate = rule_win_rate
    gbdt_applied = False
    gbdt_blocked = False
    gbdt_block_reason = ""
    gbdt_block_action = ""

    if (
        gbdt_result
        and gbdt_result.get("in_candidate")
        and gbdt_result.get("prob") is not None
        and raw_type in ("buy", "sell")
        and gbdt_result.get("side") == raw_type
    ):
        gbdt_applied = True
        gbdt_pct = int(gbdt_result.get("prob_pct", round(float(gbdt_result["prob"]) * 100.0)))
        thr_pct = int(round(float(gbdt_result.get("pass_threshold", 0.50)) * 100.0))
        base_pct = int(round(float(gbdt_result.get("base_rate", 0.38)) * 100.0))
        win_rate = gbdt_pct
        if gbdt_result.get("passed"):
            is_qualified = (rule_win_rate >= 80) or (bool(gbdt_result.get("strong")) and rule_win_rate >= 70)
            reasons = [f"GBDT校准胜率{gbdt_pct}%（阈值{thr_pct}%，基准{base_pct}%）"] + list(reasons)
        else:
            is_qualified = False
            gbdt_blocked = True
            gbdt_block_action = f"GBDT过滤({gbdt_pct}%)"
            gbdt_block_reason = f"GBDT候选过滤拦截：校准胜率{gbdt_pct}% < 阈值{thr_pct}%（疑似假信号）"
    else:
        # Strictly surface High-Sell / Low-Buy signal ONLY when rule win_rate > 90%
        is_qualified = rule_win_rate > 90 and raw_type in ("buy", "sell")

    action_type = raw_type if is_qualified else "neutral"
    if is_qualified and action_type == "buy":
        action = "强低吸信号"
    elif is_qualified and action_type == "sell":
        action = "强高抛信号"
    elif gbdt_blocked:
        action = gbdt_block_action
    elif gbdt_applied:
        action = f"候选中({win_rate}%)"
    elif gbdt_result:
        action = "未入候选区"
    else:
        action = "暂无 >90% 信号"

    # Compute practical intraday T+0 High-Sell / Low-Buy price zones using BOLL + recent 20-bar swings + 5m ATR
    recent20 = bars[-20:]
    recent_low = min(b["low"] for b in recent20)
    recent_high = max(b["high"] for b in recent20)
    tr_bars = bars[-11:]
    tr_list = [
        max(
            cur["high"] - cur["low"],
            abs(cur["high"] - pre["close"]),
            abs(cur["low"] - pre["close"]),
        )
        for pre, cur in zip(tr_bars[:-1], tr_bars[1:])
    ]
    atr5 = sum(tr_list) / max(1, len(tr_list))

    # Low-buy zone: anchor between lower BOLL & recent swing support
    buy_lo = round(min(boll["lower"], (boll["lower"] + recent_low) / 2.0), 2)
    buy_hi = round(max(boll["lower"], min(boll["mid"] - 0.35 * atr5, boll["lower"] + 0.45 * atr5)), 2)
    if buy_hi < buy_lo:
        buy_lo, buy_hi = buy_hi, buy_lo

    # High-sell zone: anchor between upper BOLL & recent swing resistance
    sell_lo = round(min(boll["upper"], max(boll["mid"] + 0.35 * atr5, boll["upper"] - 0.45 * atr5)), 2)
    sell_hi = round(max(boll["upper"], (boll["upper"] + recent_high) / 2.0), 2)
    if sell_hi < sell_lo:
        sell_lo, sell_hi = sell_hi, sell_lo

    stop_loss_ref = round(max(0.01, buy_lo - 0.65 * atr5), 2)
    buy_dist_pct = round((buy_hi - price) / price * 100.0, 2) if price > 0 else 0.0
    sell_dist_pct = round((sell_lo - price) / price * 100.0, 2) if price > 0 else 0.0

    # Put ONLY the current actionable price zone (no subsequent target prediction)
    advice_text = ""
    if is_qualified and action_type == "buy":
        advice_text = f"建议低吸点位：{buy_lo:.2f} ~ {buy_hi:.2f}"
        reasons = [advice_text] + reasons[:3]
    elif is_qualified and action_type == "sell":
        advice_text = f"建议高抛点位：{sell_lo:.2f} ~ {sell_hi:.2f}"
        reasons = [advice_text] + reasons[:3]
    elif gbdt_blocked:
        reasons = [gbdt_block_reason]
    elif gbdt_result:
        reasons = ["当前未进入 GBDT 候选极值区或未达共振条件，保持静默监控"]
    else:
        reasons = ["当前未触发胜率 >90% 的高抛/低吸信号，保持静默监控"]

    return {
        "code": code,
        "name": name,
        "time": last["time"],
        "price": round(price, 2),
        "bar_pct": round((price - prev["close"]) / prev["close"] * 100.0, 2) if prev["close"] else 0.0,
        "action": action,
        "action_type": action_type,  # "buy" | "sell" | "neutral"
        "win_rate": win_rate,
        "signal_prob": gbdt_result.get("prob") if gbdt_applied else None,
        "signal_mode": "gbdt" if gbdt_applied else "rule",
        "rule_score": rule_score,
        "rule_win_rate": rule_win_rate,
        "gbdt": gbdt_result,
        "alert_now": is_qualified,
        "advice_text": advice_text,
        "reasons": reasons[:4],
        "indicators": {
            "boll_pos_pct": int(round(boll["pos"] * 100)),
            "rsi6": rsi6,
            "kdj_j": kdj["j"],
            "macd_hist": macd["hist"],
            "vol_ratio": vol_ratio,
            "vwap_dev_pct": vwap_dev_pct,
        },
        "levels": {
            "low_buy_ref": boll["lower"],
            "low_buy_zone": f"{buy_lo:.2f}~{buy_hi:.2f}",
            "low_buy_dist_pct": buy_dist_pct,
            "mid_ref": round(vwap, 2),
            "high_sell_ref": boll["upper"],
            "high_sell_zone": f"{sell_lo:.2f}~{sell_hi:.2f}",
            "high_sell_dist_pct": sell_dist_pct,
            "stop_loss_ref": stop_loss_ref,
        },
        "engine": engine_label,
    }
