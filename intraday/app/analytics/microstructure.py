from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def _round(val: float, digits: int = 2) -> float:
    return round(float(val), digits)


def _hhmm_to_idx(hhmm: str) -> int:
    try:
        h, m = hhmm.split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return -1


def analyze_intraday_microstructure(
    ticks: List[Dict[str, Any]],
    flow_series: List[Dict[str, Any]],
    trend_points: Optional[List[Dict[str, Any]]] = None,
    pre_close: float = 0.0,
    tick_source: str = "eastmoney",
    flow_stale: bool = False,
) -> Dict[str, Any]:
    """
    Dual-mode intraday microstructure & split-order divergence engine:
    1. L2 + Tick Fusion mode (when 1m L2 fund-flow series is available):
       Detects passive bid absorption (price falling/flat + net sell ticks, but L2 large/main inflow & small outflow)
       and bull-trap distribution (price holding/up with L2 main/super outflow absorbed by retail).
    2. Pure Tick mode (fallback when using Tencent 3s ticks without L2 flow):
       Detects price-vs-active-order divergence, big-slice sweeps/dumps, and up/down price-impact asymmetry.
    """
    cont_ticks = [
        t
        for t in (ticks or [])
        if str(t.get("time", "")) >= "09:30:00"
        and int(t.get("vol", 0)) > 0
        and float(t.get("price", 0)) > 0
    ]
    all_valid_ticks = [
        t
        for t in (ticks or [])
        if str(t.get("time", "")) >= "09:25:00"
        and int(t.get("vol", 0)) > 0
        and float(t.get("price", 0)) > 0
    ]

    has_l2 = bool(flow_series and len(flow_series) >= 3)
    if not cont_ticks and not has_l2:
        return {
            "available": False,
            "summary": {
                "verdict": "暂无逐笔数据",
                "verdict_type": "neutral",
                "mode": "none",
                "mode_label": "无数据",
                "detail": "暂未获取到分笔成交明细",
            },
            "zones": [],
            "markers": [],
            "minute_map": {},
        }

    if pre_close <= 0:
        if trend_points:
            pre_close = float(trend_points[0].get("price", 0.0) or 0.0)
        elif cont_ticks:
            pre_close = float(cont_ticks[0].get("price", 0.0) or 0.0)
    pre_close = max(pre_close, 0.01)

    has_trade_counts = any(int(t.get("trades", 0)) > 0 for t in cont_ticks)
    if has_l2:
        mode = "l2_fusion"
        if flow_stale:
            mode_label = "腾讯逐笔+L2快照" if tick_source == "tencent" else "逐笔+L2快照"
        else:
            mode_label = "腾讯逐笔+L2" if tick_source == "tencent" else "L2+逐笔"
    else:
        mode = "tick_only"
        mode_label = "腾讯逐笔" if tick_source == "tencent" else "纯逐笔模式"

    # 1. Pre-scan total volume / amount for adaptive thresholds
    total_vol = 0
    total_amt = 0.0
    for t in all_valid_ticks:
        v = int(t.get("vol", 0))
        amt = float(t.get("amt") or float(t.get("price", 0)) * v * 100.0)
        total_vol += v
        total_amt += amt

    # Estimate active minutes from ticks for adaptive big-slice threshold
    tick_minutes = {str(t.get("hhmm") or str(t.get("time", ""))[:5]) for t in cont_ticks}
    active_mins = max(1, len(tick_minutes))
    avg_min_amt_wan = (total_amt / 1e4) / active_mins if total_amt > 0 else 80.0
    flow_thresh = max(35.0, min(1200.0, avg_min_amt_wan * 0.45))
    big_slice_wan = max(18.0, min(400.0, avg_min_amt_wan * 0.28))

    # 2. Aggregate ticks by HH:MM
    min_tick_stats: Dict[str, Dict[str, Any]] = {}
    total_buy_vol = 0
    total_sell_vol = 0
    total_buy_trades = 0
    total_sell_trades = 0
    total_big_buy_wan = 0.0
    total_big_sell_wan = 0.0

    for t in cont_ticks:
        hhmm = str(t.get("hhmm") or str(t.get("time", ""))[:5])
        if hhmm not in min_tick_stats:
            min_tick_stats[hhmm] = {
                "buy_vol": 0,
                "sell_vol": 0,
                "buy_amt_wan": 0.0,
                "sell_amt_wan": 0.0,
                "big_buy_wan": 0.0,
                "big_sell_wan": 0.0,
                "buy_trades": 0,
                "sell_trades": 0,
                "amt": 0.0,
                "open_p": float(t["price"]),
                "close_p": float(t["price"]),
                "high_p": float(t["price"]),
                "low_p": float(t["price"]),
            }
        st = min_tick_stats[hhmm]
        p = float(t["price"])
        v = int(t["vol"])
        n = int(t.get("trades", 0))
        s = int(t.get("side", 0))
        amt = float(t.get("amt") or p * v * 100.0)
        amt_wan = amt / 1e4

        st["close_p"] = p
        st["high_p"] = max(st["high_p"], p)
        st["low_p"] = min(st["low_p"], p)
        st["amt"] += amt

        if s == 2:
            st["buy_vol"] += v
            st["buy_amt_wan"] += amt_wan
            st["buy_trades"] += n
            total_buy_vol += v
            total_buy_trades += n
            if amt_wan >= big_slice_wan:
                st["big_buy_wan"] += amt_wan
                total_big_buy_wan += amt_wan
        elif s == 1:
            st["sell_vol"] += v
            st["sell_amt_wan"] += amt_wan
            st["sell_trades"] += n
            total_sell_vol += v
            total_sell_trades += n
            if amt_wan >= big_slice_wan:
                st["big_sell_wan"] += amt_wan
                total_big_sell_wan += amt_wan

    vwap = (total_amt / (total_vol * 100.0)) if total_vol > 0 else 0.0
    avg_hands_buy = (total_buy_vol / total_buy_trades) if total_buy_trades > 0 else 0.0
    avg_hands_sell = (total_sell_vol / total_sell_trades) if total_sell_trades > 0 else 0.0

    # 3. Price-impact asymmetry (hands needed per 0.01 RMB move)
    up_vol, up_dp = 0, 0.0
    dn_vol, dn_dp = 0, 0.0
    for i in range(1, len(cont_ticks)):
        dp = float(cont_ticks[i]["price"]) - float(cont_ticks[i - 1]["price"])
        v = int(cont_ticks[i]["vol"])
        if dp > 0.001:
            up_vol += v
            up_dp += dp
        elif dp < -0.001:
            dn_vol += v
            dn_dp += abs(dp)

    up_impact = (up_vol / (up_dp * 100.0)) if up_dp > 0.005 else 0.0
    down_impact = (dn_vol / (dn_dp * 100.0)) if dn_dp > 0.005 else 0.0
    impact_ratio = (down_impact / up_impact) if (up_impact > 0 and down_impact > 0) else 1.0

    # 4. Compute 1-minute L2 fund flow deltas (in 万元)
    flow_delta_map: Dict[str, Dict[str, float]] = {}
    prev_f = {"main": 0.0, "super": 0.0, "large": 0.0, "medium": 0.0, "small": 0.0}
    for row in (flow_series or []):
        hhmm = str(row.get("time", ""))[:5]
        if not hhmm:
            continue
        cur = {
            "main": float(row.get("main", 0.0)),
            "super": float(row.get("super", 0.0)),
            "large": float(row.get("large", 0.0)),
            "medium": float(row.get("medium", 0.0)),
            "small": float(row.get("small", 0.0)),
        }
        flow_delta_map[hhmm] = {k: (cur[k] - prev_f[k]) / 1e4 for k in cur}
        prev_f = cur

    trend_price_map: Dict[str, float] = {}
    for pt in (trend_points or []):
        hhmm = str(pt.get("time", ""))[:5]
        if hhmm and pt.get("price") is not None:
            trend_price_map[hhmm] = float(pt["price"])

    all_times = sorted(
        t
        for t in (set(min_tick_stats.keys()) | set(flow_delta_map.keys()) | set(trend_price_map.keys()))
        if t >= "09:30"
    )

    minute_rows: List[Dict[str, Any]] = []
    minute_map: Dict[str, Dict[str, Any]] = {}
    last_price = pre_close
    for hhmm in all_times:
        ts = min_tick_stats.get(hhmm)
        fd = flow_delta_map.get(hhmm, {"main": 0.0, "super": 0.0, "large": 0.0, "medium": 0.0, "small": 0.0})
        if ts:
            p = ts["close_p"]
        elif hhmm in trend_price_map:
            p = trend_price_map[hhmm]
        else:
            p = last_price
        last_price = p

        bv = ts["buy_vol"] if ts else 0
        sv = ts["sell_vol"] if ts else 0
        b_amt = ts["buy_amt_wan"] if ts else 0.0
        s_amt = ts["sell_amt_wan"] if ts else 0.0
        big_b = ts["big_buy_wan"] if ts else 0.0
        big_s = ts["big_sell_wan"] if ts else 0.0
        bt = ts["buy_trades"] if ts else 0
        st_n = ts["sell_trades"] if ts else 0
        ab = (bv / bt) if bt > 0 else 0.0
        a_s = (sv / st_n) if st_n > 0 else 0.0

        minute_rows.append(
            {
                "time": hhmm,
                "price": p,
                "open_p": ts["open_p"] if ts else p,
                "bv": bv,
                "sv": sv,
                "net_bs": bv - sv,
                "net_bs_amt": b_amt - s_amt,
                "big_buy": big_b,
                "big_sell": big_s,
                "big_net": big_b - big_s,
                "ab": ab,
                "as": a_s,
                "d_main": fd["main"],
                "d_super": fd["super"],
                "d_large": fd["large"],
                "d_medium": fd["medium"],
                "d_small": fd["small"],
            }
        )
        minute_map[hhmm] = {
            "b": bv,
            "s": sv,
            "net": bv - sv,
            "bn": _round(big_b - big_s, 1),
            "ab": _round(ab, 1),
            "as": _round(a_s, 1),
            "dm": _round(fd["main"], 1),
            "dl": _round(fd["large"], 1),
            "dsu": _round(fd["super"], 1),
            "dmd": _round(fd["medium"], 1),
            "dsm": _round(fd["small"], 1),
        }

    # 5. Rolling 5-minute window detection (dual mode: L2 fusion vs Pure Tick)
    raw_hits: List[Dict[str, Any]] = []
    win_size = 5
    for idx in range(len(minute_rows)):
        start_idx = max(0, idx - win_size + 1)
        window = minute_rows[start_idx : idx + 1]
        if len(window) < 3:
            continue
        if _hhmm_to_idx(window[-1]["time"]) - _hhmm_to_idx(window[0]["time"]) > 10:
            continue

        p_start = window[0]["open_p"]
        p_end = window[-1]["price"]
        p_chg_pct = (p_end - p_start) / pre_close * 100.0
        w_net_bs = sum(x["net_bs"] for x in window)
        w_net_amt = sum(x["net_bs_amt"] for x in window)
        w_big_buy = sum(x["big_buy"] for x in window)
        w_big_sell = sum(x["big_sell"] for x in window)
        w_big_net = sum(x["big_net"] for x in window)

        hit_type: Optional[str] = None
        sub_label = ""
        score = 0.0

        if has_l2:
            w_d_main = sum(x["d_main"] for x in window)
            w_d_super = sum(x["d_super"] for x in window)
            w_d_large = sum(x["d_large"] for x in window)
            w_d_mid = sum(x["d_medium"] for x in window)
            w_d_small = sum(x["d_small"] for x in window)

            cond_passive_absorb = (
                p_chg_pct <= 0.20
                and w_net_bs < 0
                and (w_d_main >= flow_thresh or w_d_large >= flow_thresh)
                and w_d_small <= -flow_thresh * 0.65
                and w_d_super >= -flow_thresh * 0.50
            )
            cond_split_absorb = (
                p_chg_pct <= -0.15
                and (w_d_large + w_d_mid) >= flow_thresh * 1.60
                and w_d_large >= flow_thresh * 0.45
                and w_d_small <= -flow_thresh * 0.80
                and w_d_super >= -flow_thresh * 0.40
            )
            cond_low_reclaim = (
                p_chg_pct <= 0.55
                and w_d_main >= flow_thresh * 1.35
                and w_d_small <= -flow_thresh * 0.85
                and w_d_super >= -flow_thresh * 0.30
            )
            cond_bull_trap = (
                p_chg_pct >= -0.15
                and w_d_main <= -flow_thresh * 1.15
                and (w_d_small + w_d_mid) >= flow_thresh * 1.00
            )
            cond_heavy_dump = (
                (w_d_super <= -flow_thresh * 1.50 or w_d_main <= -flow_thresh * 2.10)
                and w_net_bs < 0
            )

            if cond_heavy_dump:
                hit_type, sub_label = "hidden_sell", "主力砸盘"
            elif cond_bull_trap:
                hit_type, sub_label = "hidden_sell", "诱多派发"
            elif cond_passive_absorb:
                hit_type, sub_label = "hidden_buy", "隐蔽托吸"
            elif cond_split_absorb:
                hit_type, sub_label = "hidden_buy", "拆单低吸"
            elif cond_low_reclaim:
                hit_type, sub_label = "hidden_buy", "大单承接"
            score = abs(w_d_main) + abs(w_d_large) * 0.5
        else:
            # Pure 3s tick fallback mode (Tencent ticks without L2 order-ID flow)
            cond_tick_absorb = (
                p_chg_pct <= 0.15
                and (w_net_amt >= flow_thresh * 1.0 or (w_big_net >= flow_thresh * 0.8 and w_net_amt >= 0))
            )
            cond_tick_sweep = (
                p_chg_pct <= 0.50
                and w_big_buy >= flow_thresh * 1.6
                and w_big_net >= flow_thresh * 1.1
            )
            cond_tick_trap = (
                p_chg_pct >= -0.10
                and w_net_amt <= -flow_thresh * 1.3
                and w_big_net <= -flow_thresh * 0.9
            )
            cond_tick_dump = (
                w_big_sell >= flow_thresh * 2.2
                and w_big_net <= -flow_thresh * 1.5
                and w_net_bs < 0
            )

            if cond_tick_dump:
                hit_type, sub_label = "hidden_sell", "大单砸盘"
            elif cond_tick_trap:
                hit_type, sub_label = "hidden_sell", "冲高派发"
            elif cond_tick_absorb:
                hit_type, sub_label = "hidden_buy", "外盘低吸"
            elif cond_tick_sweep:
                hit_type, sub_label = "hidden_buy", "大单扫货"
            score = abs(w_big_net) + abs(w_net_amt) * 0.5

        if hit_type:
            raw_hits.append(
                {
                    "type": hit_type,
                    "sub_label": sub_label,
                    "start_idx": start_idx,
                    "end_idx": idx,
                    "score": score,
                }
            )

    # Merge overlapping or adjacent hits of the same type
    zones: List[Dict[str, Any]] = []
    for h in raw_hits:
        if (
            zones
            and zones[-1]["type"] == h["type"]
            and h["start_idx"] <= zones[-1]["_end_idx"] + 2
            and _hhmm_to_idx(minute_rows[h["end_idx"]]["time"])
            - _hhmm_to_idx(minute_rows[zones[-1]["_end_idx"]]["time"])
            <= 10
        ):
            zones[-1]["_end_idx"] = max(zones[-1]["_end_idx"], h["end_idx"])
            if h["score"] > zones[-1]["_best_score"]:
                zones[-1]["_best_score"] = h["score"]
                zones[-1]["label"] = h["sub_label"]
        else:
            zones.append(
                {
                    "type": h["type"],
                    "label": h["sub_label"],
                    "_start_idx": h["start_idx"],
                    "_end_idx": h["end_idx"],
                    "_best_score": h["score"],
                }
            )

    # Prevent overlapping opposite-type zones on the chart markArea
    for i in range(1, len(zones)):
        prev_z = zones[i - 1]
        cur_z = zones[i]
        if prev_z["type"] != cur_z["type"] and cur_z["_start_idx"] <= prev_z["_end_idx"]:
            mid = (prev_z["_end_idx"] + cur_z["_start_idx"]) // 2
            prev_z["_end_idx"] = max(prev_z["_start_idx"], mid)
            cur_z["_start_idx"] = min(cur_z["_end_idx"], mid + 1)

    final_zones: List[Dict[str, Any]] = []
    for z in zones:
        seg = minute_rows[z["_start_idx"] : z["_end_idx"] + 1]
        if not seg:
            continue
        p0 = seg[0]["open_p"]
        p1 = seg[-1]["price"]
        pchg = (p1 - p0) / pre_close * 100.0
        net_bs = sum(x["net_bs"] for x in seg)
        net_amt = sum(x["net_bs_amt"] for x in seg)
        big_buy = sum(x["big_buy"] for x in seg)
        big_sell = sum(x["big_sell"] for x in seg)
        big_net = big_buy - big_sell
        d_main = sum(x["d_main"] for x in seg)
        d_super = sum(x["d_super"] for x in seg)
        d_large = sum(x["d_large"] for x in seg)
        d_mid = sum(x["d_medium"] for x in seg)
        d_small = sum(x["d_small"] for x in seg)

        if has_l2:
            if z["type"] == "hidden_buy" and (d_main < flow_thresh * 0.6 and d_large < flow_thresh * 0.7):
                continue
            if z["type"] == "hidden_sell" and d_main > -flow_thresh * 0.8:
                continue
            if z["type"] == "hidden_buy":
                reason = (
                    f"区间{p0:.2f}→{p1:.2f}({pchg:+.2f}%)，明细净外盘{net_bs:+d}手，"
                    f"但L2大单{d_large:+.1f}万、中单{d_mid:+.1f}万逆势承接，小单流出{d_small:+.1f}万"
                )
            else:
                reason = (
                    f"区间{p0:.2f}→{p1:.2f}({pchg:+.2f}%)，L2主力净流出{d_main:+.1f}万"
                    f"(超大{d_super:+.1f}万/大单{d_large:+.1f}万)，中小单承接{d_mid + d_small:+.1f}万"
                )
        else:
            if z["type"] == "hidden_buy" and (net_amt < flow_thresh * 0.6 and big_net < flow_thresh * 0.6):
                continue
            if z["type"] == "hidden_sell" and (net_amt > -flow_thresh * 0.8 and big_net > -flow_thresh * 0.8):
                continue
            if z["type"] == "hidden_buy":
                reason = (
                    f"区间{p0:.2f}→{p1:.2f}({pchg:+.2f}%)，3秒外盘净流入{net_amt:+.1f}万({net_bs:+d}手)，"
                    f"大额买单{big_buy:.1f}万 vs 大额卖单{big_sell:.1f}万"
                )
            else:
                reason = (
                    f"区间{p0:.2f}→{p1:.2f}({pchg:+.2f}%)，3秒内盘净砸出{net_amt:+.1f}万({net_bs:+d}手)，"
                    f"大额卖单{big_sell:.1f}万 vs 大额买单{big_buy:.1f}万"
                )

        final_zones.append(
            {
                "type": z["type"],
                "label": z["label"],
                "start_time": seg[0]["time"],
                "end_time": seg[-1]["time"],
                "price_start": _round(p0, 2),
                "price_end": _round(p1, 2),
                "price_chg_pct": _round(pchg, 2),
                "net_bs_hands": int(net_bs),
                "d_main_wan": _round(d_main if has_l2 else big_net, 1),
                "d_super_wan": _round(d_super, 1),
                "d_large_wan": _round(d_large, 1),
                "d_medium_wan": _round(d_mid, 1),
                "d_small_wan": _round(d_small, 1),
                "reason": reason,
            }
        )
        for x in seg:
            if x["time"] in minute_map:
                minute_map[x["time"]]["z"] = z["label"]
                minute_map[x["time"]]["zt"] = z["type"]

    # 6. High-concentration slice markers (supports both Eastmoney with trade count and Tencent without)
    buy_candidates: List[Dict[str, Any]] = []
    sell_candidates: List[Dict[str, Any]] = []
    buy_amt_min = max(25.0, avg_min_amt_wan * 0.25)
    sell_amt_min = max(35.0, avg_min_amt_wan * 0.35)
    qq_buy_amt_min = max(35.0, avg_min_amt_wan * 0.55)
    qq_sell_amt_min = max(45.0, avg_min_amt_wan * 0.70)

    for t in cont_ticks:
        n = int(t.get("trades", 0))
        v = int(t["vol"])
        p = float(t["price"])
        s = int(t.get("side", 0))
        amt_wan = float(t.get("amt") or p * v * 100.0) / 1e4
        hhmm = str(t.get("hhmm") or str(t.get("time", ""))[:5])

        if n > 0:
            apt = v / n
            if s == 2 and (
                (apt >= 28.0 and amt_wan >= buy_amt_min)
                or (v >= 200 and apt >= 18.0 and amt_wan >= buy_amt_min * 1.4)
            ):
                buy_candidates.append(
                    {
                        "type": "sweep_buy",
                        "tag": "扫货",
                        "time": str(t["time"]),
                        "hhmm": hhmm,
                        "price": _round(p, 2),
                        "vol": v,
                        "trades": n,
                        "avg_hands": _round(apt, 1),
                        "amt_wan": _round(amt_wan, 1),
                        "score": amt_wan * math.sqrt(apt),
                        "detail": f"{t['time']} 主动大买扫货 {v}手({amt_wan:.1f}万)/{n}笔，单笔均手 {apt:.1f}手",
                    }
                )
            elif s == 1 and (
                (apt >= 28.0 and amt_wan >= sell_amt_min)
                or (amt_wan >= max(100.0, avg_min_amt_wan * 1.1) and apt >= 14.0)
            ):
                sell_candidates.append(
                    {
                        "type": "dump_sell",
                        "tag": "大砸",
                        "time": str(t["time"]),
                        "hhmm": hhmm,
                        "price": _round(p, 2),
                        "vol": v,
                        "trades": n,
                        "avg_hands": _round(apt, 1),
                        "amt_wan": _round(amt_wan, 1),
                        "score": amt_wan * math.sqrt(apt),
                        "detail": f"{t['time']} 大单主动砸盘 {v}手({amt_wan:.1f}万)/{n}笔，单笔均手 {apt:.1f}手",
                    }
                )
        else:
            # Tencent ticks (no trade count per 3s slice): detect by slice amount & hands
            if s == 2 and amt_wan >= qq_buy_amt_min:
                buy_candidates.append(
                    {
                        "type": "sweep_buy",
                        "tag": "扫货",
                        "time": str(t["time"]),
                        "hhmm": hhmm,
                        "price": _round(p, 2),
                        "vol": v,
                        "trades": 0,
                        "avg_hands": 0.0,
                        "amt_wan": _round(amt_wan, 1),
                        "score": amt_wan,
                        "detail": f"{t['time']} 3秒主动大买扫货 {v}手({amt_wan:.1f}万)",
                    }
                )
            elif s == 1 and amt_wan >= qq_sell_amt_min:
                sell_candidates.append(
                    {
                        "type": "dump_sell",
                        "tag": "大砸",
                        "time": str(t["time"]),
                        "hhmm": hhmm,
                        "price": _round(p, 2),
                        "vol": v,
                        "trades": 0,
                        "avg_hands": 0.0,
                        "amt_wan": _round(amt_wan, 1),
                        "score": amt_wan,
                        "detail": f"{t['time']} 3秒大单主动砸盘 {v}手({amt_wan:.1f}万)",
                    }
                )

    def _dedup_top(cands: List[Dict[str, Any]], max_items: int = 5) -> List[Dict[str, Any]]:
        cands.sort(key=lambda x: x["score"], reverse=True)
        picked: List[Dict[str, Any]] = []
        used_buckets: set[int] = set()
        for c in cands:
            b = _hhmm_to_idx(c["hhmm"]) // 5
            if b in used_buckets:
                continue
            used_buckets.add(b)
            picked.append({k: v for k, v in c.items() if k != "score"})
            if len(picked) >= max_items:
                break
        picked.sort(key=lambda x: x["time"])
        return picked

    markers = _dedup_top(buy_candidates, 5) + _dedup_top(sell_candidates, 5)
    markers.sort(key=lambda x: x["time"])

    # 7. Recent 15-minute diagnosis & overall verdict
    recent_seg = minute_rows[-15:] if len(minute_rows) >= 5 else minute_rows
    rec_d_main = sum(x["d_main"] for x in recent_seg)
    rec_d_large = sum(x["d_large"] for x in recent_seg)
    rec_d_small = sum(x["d_small"] for x in recent_seg)
    rec_net_bs = sum(x["net_bs"] for x in recent_seg)
    rec_big_net = sum(x["big_net"] for x in recent_seg)
    rec_pchg = (
        (recent_seg[-1]["price"] - recent_seg[0]["open_p"]) / pre_close * 100.0
        if recent_seg
        else 0.0
    )

    if has_l2:
        if (
            rec_pchg <= 0.15
            and rec_net_bs < 0
            and (rec_d_main >= flow_thresh * 0.7 or rec_d_large >= flow_thresh * 0.8)
            and rec_d_small <= -flow_thresh * 0.5
        ):
            recent_verdict, recent_type = "近15m阴跌托吸", "bull"
        elif rec_d_main >= flow_thresh * 1.0:
            recent_verdict, recent_type = "近15m主力回流", "bull"
        elif rec_d_main <= -flow_thresh * 1.0:
            recent_verdict, recent_type = "近15m主力流出", "bear"
        elif rec_net_bs < 0 and rec_pchg < -0.25:
            recent_verdict, recent_type = "近15m承接偏弱", "bear"
        else:
            recent_verdict, recent_type = "近15m多空均衡", "neutral"
    else:
        if rec_big_net >= flow_thresh * 0.8:
            recent_verdict, recent_type = "近15m大单偏买", "bull"
        elif rec_big_net <= -flow_thresh * 0.8:
            recent_verdict, recent_type = "近15m大单偏卖", "bear"
        elif rec_net_bs < 0 and rec_pchg < -0.25:
            recent_verdict, recent_type = "近15m内盘承压", "bear"
        else:
            recent_verdict, recent_type = "近15m多空均衡", "neutral"

    cum_main_wan = (flow_series[-1]["main"] / 1e4) if has_l2 else (total_big_buy_wan - total_big_sell_wan)
    cum_super_wan = (flow_series[-1]["super"] / 1e4) if has_l2 else 0.0
    cum_large_wan = (flow_series[-1]["large"] / 1e4) if has_l2 else (total_big_buy_wan - total_big_sell_wan)
    cum_medium_wan = (flow_series[-1]["medium"] / 1e4) if has_l2 else 0.0
    cum_small_wan = (flow_series[-1]["small"] / 1e4) if has_l2 else 0.0
    latest_price = minute_rows[-1]["price"] if minute_rows else pre_close
    day_pct = (latest_price - pre_close) / pre_close * 100.0
    net_bs_total = total_buy_vol - total_sell_vol

    hidden_buy_zones = [z for z in final_zones if z["type"] == "hidden_buy"]
    hidden_sell_zones = [z for z in final_zones if z["type"] == "hidden_sell"]

    if has_l2:
        if (
            day_pct <= 0.2
            and (
                cum_main_wan >= flow_thresh
                or (
                    cum_large_wan >= flow_thresh
                    and cum_small_wan <= -flow_thresh
                    and cum_super_wan > -flow_thresh * 2.5
                )
            )
            and impact_ratio >= 1.15
        ):
            verdict, verdict_type = "隐蔽托单吸筹", "bull"
        elif cum_main_wan >= flow_thresh * 1.5:
            verdict, verdict_type = "主力净吸筹主导", "bull"
        elif len(hidden_sell_zones) > 0 and len(hidden_buy_zones) > 0:
            verdict, verdict_type = "派发与托吸博弈", "warn"
        elif day_pct >= -0.2 and cum_main_wan <= -flow_thresh * 1.5 and cum_small_wan + cum_medium_wan >= flow_thresh:
            verdict, verdict_type = "高位/横盘派发", "bear"
        elif cum_main_wan <= -flow_thresh * 1.2:
            verdict, verdict_type = "主力派发主导", "bear"
        else:
            verdict, verdict_type = "筹码温和换手", "neutral"
    else:
        big_net_total = total_big_buy_wan - total_big_sell_wan
        if day_pct <= 0.2 and impact_ratio >= 1.25 and (big_net_total >= -flow_thresh * 0.5):
            verdict, verdict_type = "下方托单承接", "bull"
        elif big_net_total >= flow_thresh * 1.5:
            verdict, verdict_type = "大额买单占优", "bull"
        elif len(hidden_sell_zones) > 0 and len(hidden_buy_zones) > 0:
            verdict, verdict_type = "多空大单博弈", "warn"
        elif big_net_total <= -flow_thresh * 1.5 and impact_ratio >= 1.25:
            verdict, verdict_type = "砸盘下方有托", "warn"
        elif big_net_total <= -flow_thresh * 1.5:
            verdict, verdict_type = "主动砸盘主导", "bear"
        else:
            verdict, verdict_type = "逐笔均衡换手", "neutral"

    if impact_ratio >= 1.25:
        impact_hint = "跌耗>涨耗(下方有托)"
    elif impact_ratio <= 0.80:
        impact_hint = "涨耗>跌耗(上方有压)"
    else:
        impact_hint = "涨跌阻力均衡"

    return {
        "available": True,
        "summary": {
            "mode": mode,
            "mode_label": mode_label,
            "has_l2": has_l2,
            "has_trade_counts": has_trade_counts,
            "flow_stale": flow_stale,
            "verdict": verdict,
            "verdict_type": verdict_type,
            "recent_verdict": recent_verdict,
            "recent_type": recent_type,
            "buy_hands": total_buy_vol,
            "sell_hands": total_sell_vol,
            "net_bs_hands": net_bs_total,
            "avg_hands_buy": _round(avg_hands_buy, 1),
            "avg_hands_sell": _round(avg_hands_sell, 1),
            "big_buy_wan": _round(total_big_buy_wan, 1),
            "big_sell_wan": _round(total_big_sell_wan, 1),
            "up_impact": _round(up_impact, 1),
            "down_impact": _round(down_impact, 1),
            "impact_ratio": _round(impact_ratio, 2),
            "impact_hint": impact_hint,
            "vwap": _round(vwap, 2),
            "cum_main_wan": _round(cum_main_wan, 1),
            "cum_super_wan": _round(cum_super_wan, 1),
            "cum_large_wan": _round(cum_large_wan, 1),
            "cum_medium_wan": _round(cum_medium_wan, 1),
            "cum_small_wan": _round(cum_small_wan, 1),
            "hidden_buy_count": len(hidden_buy_zones),
            "hidden_sell_count": len(hidden_sell_zones),
            "flow_thresh_wan": _round(flow_thresh, 1),
            "tick_count": len(cont_ticks),
        },
        "zones": final_zones,
        "markers": markers,
        "minute_map": minute_map,
    }
