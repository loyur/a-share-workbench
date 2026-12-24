from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_TRADE_CAL_PATH = (
    Path(__file__).resolve().parent.parent.parent.parent / "data" / "cache" / "trade_cal.json"
)
_TRADE_CAL_CACHE: Dict[str, Any] = {"path": "", "mtime": -1.0, "map": {}}


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _load_trade_cal_map(cal_path: Path | None = None) -> Dict[str, int]:
    path = cal_path or DEFAULT_TRADE_CAL_PATH
    try:
        if not path.exists():
            return {}
        mtime = path.stat().st_mtime
        path_str = str(path)
        if _TRADE_CAL_CACHE["path"] == path_str and _TRADE_CAL_CACHE["mtime"] == mtime:
            return _TRADE_CAL_CACHE["map"]
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rows") if isinstance(data, dict) else []
        cal_map: Dict[str, int] = {}
        for row in rows or []:
            d = str(row.get("cal_date") or "").strip()
            if len(d) == 8 and row.get("is_open") is not None:
                cal_map[d] = 1 if int(row["is_open"]) == 1 else 0
        _TRADE_CAL_CACHE["path"] = path_str
        _TRADE_CAL_CACHE["mtime"] = mtime
        _TRADE_CAL_CACHE["map"] = cal_map
        return cal_map
    except Exception:
        return {}


def is_trading_day(now: datetime | None = None, cal_path: Path | None = None) -> tuple[bool, str]:
    dt = now or datetime.now()
    cal_map = _load_trade_cal_map(cal_path)
    key = dt.strftime("%Y%m%d")
    if key in cal_map:
        if cal_map[key] == 1:
            return True, "open"
        return False, ("weekend" if dt.weekday() >= 5 else "holiday")
    if dt.weekday() >= 5:
        return False, "weekend"
    return True, "open"


def get_trading_session_status(
    now: datetime | None = None, cal_path: Path | None = None
) -> Dict[str, str]:
    dt = now or datetime.now()
    is_open, reason = is_trading_day(dt, cal_path=cal_path)
    if not is_open:
        if reason == "holiday":
            return {"code": "closed", "label": "法定节假日休市（展示最近交易日数据）"}
        return {"code": "closed", "label": "周末休市（展示最近交易日数据）"}
    hhmm = dt.strftime("%H:%M")
    if "09:15" <= hhmm < "09:30":
        return {"code": "auction", "label": "集合竞价"}
    if "09:30" <= hhmm <= "11:30":
        return {"code": "trading", "label": "早盘交易中"}
    if "11:30" < hhmm < "13:00":
        return {"code": "noon", "label": "午间休市"}
    if "13:00" <= hhmm <= "15:00":
        return {"code": "trading", "label": "午盘交易中"}
    return {"code": "closed", "label": "已收盘（展示当日收盘数据）"}


def _get_intraday_volume_progress(
    now: datetime | None = None, cal_path: Path | None = None
) -> float:
    """
    Estimate cumulative share (0.0 - 1.0) of full-day A-share volume elapsed so far,
    using a realistic U-shaped intraday distribution:
      09:30-10:00 (30m) -> 23%
      10:00-11:30 (90m) -> 57%
      13:00-14:30 (90m) -> 84%
      14:30-15:00 (30m) -> 100%
    """
    dt = now or datetime.now()
    if not is_trading_day(dt, cal_path=cal_path)[0]:
        return 1.0
    mins = dt.hour * 60 + dt.minute
    if mins < 9 * 60 + 30:
        return 0.0
    if mins <= 10 * 60:
        elapsed = max(1, mins - (9 * 60 + 30))
        return 0.23 * (elapsed / 30.0)
    if mins <= 11 * 60 + 30:
        elapsed = mins - 10 * 60
        return 0.23 + 0.34 * (elapsed / 90.0)
    if mins < 13 * 60:
        return 0.57
    if mins <= 14 * 60 + 30:
        elapsed = mins - 13 * 60
        return 0.57 + 0.27 * (elapsed / 90.0)
    if mins <= 15 * 60:
        elapsed = mins - (14 * 60 + 30)
        return 0.84 + 0.16 * (elapsed / 30.0)
    return 1.0


def compute_turnover_forecast(
    total_turnover: float,
    today_volume: float,
    yesterday_volume: float,
) -> Dict[str, Any]:
    progress = _get_intraday_volume_progress()
    if progress <= 0.02 or total_turnover <= 0:
        return {
            "projected_turnover": total_turnover,
            "progress_pct": round(progress * 100, 1),
            "vs_yesterday_pct": None,
            "label": "等待开盘放量数据",
        }

    projected_turnover = total_turnover / progress
    vs_yest_pct = None
    if yesterday_volume > 0 and today_volume > 0:
        projected_vol = today_volume / progress
        vs_yest_pct = round((projected_vol - yesterday_volume) / yesterday_volume * 100.0, 1)

    if vs_yest_pct is None:
        label = f"预计全天 {projected_turnover / 1e12:.2f}万亿" if projected_turnover >= 1e12 else f"预计全天 {projected_turnover / 1e8:.0f}亿"
    elif vs_yest_pct >= 10:
        label = f"明显放量 +{vs_yest_pct:.1f}%"
    elif vs_yest_pct > 2:
        label = f"温和放量 +{vs_yest_pct:.1f}%"
    elif vs_yest_pct <= -10:
        label = f"明显缩量 {vs_yest_pct:.1f}%"
    elif vs_yest_pct < -2:
        label = f"小幅缩量 {vs_yest_pct:.1f}%"
    else:
        label = f"量能持平 ({vs_yest_pct:+.1f}%)"

    return {
        "projected_turnover": round(projected_turnover, 2),
        "progress_pct": round(progress * 100, 1),
        "vs_yesterday_pct": vs_yest_pct,
        "label": label,
    }


def compute_bull_bear_analysis(
    indices: List[Dict[str, Any]],
    breadth: Dict[str, Any],
    flow_summary: Dict[str, Any],
    industry_flows: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """
    Quantify intraday A-share bull/bear strength (0-100) from 4 dimensions:
      1. Index Momentum (30%)
      2. Market Breadth / Up Ratio (20%)
      3. Broad-ETF / Main Capital Flow (25%)
      4. Limit-Up Ecosystem & Seal Rate (25%)
    """
    idx_map = {item["code"]: item for item in indices}
    ind_flows = industry_flows if isinstance(industry_flows, dict) else {}

    # 1. Index momentum score (0-100): weighted avg of SH, SZ, ChiNext, CSI1000
    weighted_pct = (
        idx_map.get("000001", {}).get("pct", 0.0) * 0.30
        + idx_map.get("399001", {}).get("pct", 0.0) * 0.25
        + idx_map.get("399006", {}).get("pct", 0.0) * 0.25
        + idx_map.get("000852", {}).get("pct", 0.0) * 0.20
    )
    # +/- 2.0% maps to 100 / 0
    index_score = _clamp(50.0 + weighted_pct * 25.0)

    # 2. Breadth score (0-100): smooth slightly on estimated breadth to avoid score jumps
    up_ratio = float(breadth.get("up_ratio", 50.0))
    if breadth.get("estimated"):
        breadth_score = _clamp(50.0 + (up_ratio - 50.0) * 0.95)
    else:
        breadth_score = _clamp(50.0 + (up_ratio - 50.0) * 1.25)

    # 3. Capital flow score (0-100): prefer broad-ETF net ratio when present, else legacy main net (亿)
    main_net_yi = float(flow_summary.get("main", 0.0)) / 1e8
    super_raw = flow_summary.get("super")
    super_net_yi = (float(super_raw) / 1e8) if super_raw is not None else None
    recent_15m_yi = float(flow_summary.get("recent_15m_delta", 0.0)) / 1e8
    etf_net_ratio = flow_summary.get("etf_net_ratio")
    if etf_net_ratio is not None:
        flow_score = _clamp(50.0 + float(etf_net_ratio) * 3.5 + recent_15m_yi * 0.80)
    else:
        flow_score = _clamp(50.0 + main_net_yi * 0.20 + recent_15m_yi * 0.60)

    # 4. Limit-up ecosystem score (0-100): exact limit-up/down + seal rate when available
    limit_up = int(breadth.get("limit_up", 0))
    limit_down = int(breadth.get("limit_down", 0))
    seal_rate_pct = float(breadth.get("seal_rate_pct", 0.0) or 0.0)
    has_exact_limits = bool(breadth.get("limit_exact")) or not breadth.get("estimated")
    if has_exact_limits and (limit_up + limit_down) > 0:
        lu_ratio = limit_up / (limit_up + limit_down)
        if seal_rate_pct > 0:
            consensus_score = _clamp(lu_ratio * 100.0 * 0.70 + seal_rate_pct * 0.30)
        else:
            consensus_score = _clamp(lu_ratio * 100.0)
    else:
        top_in = ind_flows.get("inflow", [])[:5]
        if top_in:
            pos_cnt = sum(1 for s in top_in if float(s.get("pct", 0.0)) > 0)
            consensus_score = _clamp(30.0 + pos_cnt * 14.0)
        else:
            consensus_score = _clamp(50.0 + (up_ratio - 50.0) * 0.8)

    total_score = round(
        index_score * 0.30
        + breadth_score * 0.20
        + flow_score * 0.25
        + consensus_score * 0.25,
        1,
    )

    if total_score >= 70:
        regime, regime_color, summary = "强势多头", "bull-strong", "增量与广度共振，做多情绪占优，顺势跟踪主线领涨板块"
    elif total_score >= 57:
        regime, regime_color, summary = "偏多震荡", "bull", "多方占据主动，结构性行情活跃，关注主力持续净流入方向"
    elif total_score >= 43:
        regime, regime_color, summary = "多空拉锯", "neutral", "多空分歧加剧、板块轮动较快，控制仓位避免追高杀跌"
    elif total_score >= 30:
        regime, regime_color, summary = "偏空震荡", "bear", "空方占优且主力承压，防御为主，留意放量承接与低吸信号"
    else:
        regime, regime_color, summary = "弱势空头", "bear-strong", "普跌与资金流出共振，情绪冰点期，严控风险等待止跌放量"

    # Style radar: Large-cap (CSI 300) vs Small-cap (CSI 1000) & Growth (ChiNext)
    hs300_pct = idx_map.get("000300", {}).get("pct", 0.0)
    zz1000_pct = idx_map.get("000852", {}).get("pct", 0.0)
    cyb_pct = idx_map.get("399006", {}).get("pct", 0.0)
    style_diff = round(zz1000_pct - hs300_pct, 2)
    if style_diff > 0.35:
        style_label = "中小盘 / 题材占优"
    elif style_diff < -0.35:
        style_label = "大盘权重 / 蓝筹占优"
    else:
        style_label = "大小盘均衡分化"

    # Resonance / divergence signals
    signals: List[Dict[str, str]] = []
    sh_pct = idx_map.get("000001", {}).get("pct", 0.0)

    if sh_pct > 0.2 and main_net_yi > (3.0 if etf_net_ratio is not None else 50.0):
        flow_name = "宽基ETF净申购" if etf_net_ratio is not None else "主力净流入"
        signals.append({"type": "bull", "title": "量价资金共振", "detail": f"上证 +{sh_pct:.2f}% 且{flow_name} {main_net_yi:+.1f} 亿，上涨基础较扎实"})
    elif sh_pct > 0.3 and main_net_yi < (-5.0 if etf_net_ratio is not None else -80.0):
        flow_name = "宽基ETF净卖出" if etf_net_ratio is not None else "主力净流出"
        signals.append({"type": "warn", "title": "指数背离警示", "detail": f"上证上涨 {sh_pct:+.2f}% 但{flow_name} {abs(main_net_yi):.1f} 亿，谨防拉权重出货"})
    elif sh_pct < -0.3 and main_net_yi > (3.0 if etf_net_ratio is not None else 30.0):
        flow_name = "宽基ETF逆势净买" if etf_net_ratio is not None else "主力逆势净流入"
        signals.append({"type": "bull", "title": "逆势吸筹信号", "detail": f"指数回调但{flow_name} {main_net_yi:+.1f} 亿，大资金逢低承接"})

    if recent_15m_yi >= (5.0 if etf_net_ratio is not None else 15.0):
        signals.append({"type": "bull", "title": "近15分钟资金急拉", "detail": f"近15分钟资金净流入变化 {recent_15m_yi:+.1f} 亿，短线进攻意愿增强"})
    elif recent_15m_yi <= (-5.0 if etf_net_ratio is not None else -15.0):
        signals.append({"type": "bear", "title": "近15分钟资金撤离", "detail": f"近15分钟资金净流出变化 {abs(recent_15m_yi):.1f} 亿，注意短线回落风险"})

    if has_exact_limits and (limit_up + limit_down) > 0:
        seal_tip = f"，封板率 {seal_rate_pct:.1f}%" if seal_rate_pct > 0 else ""
        if seal_rate_pct >= 80 and limit_up >= 50:
            signals.append({"type": "bull", "title": "涨停生态活跃", "detail": f"涨停 {limit_up} 家 / 跌停 {limit_down} 家{seal_tip}，短线接力情绪强"})
        elif limit_down >= 20 or (seal_rate_pct > 0 and seal_rate_pct < 60):
            signals.append({"type": "bear", "title": "炸板亏钱效应升温", "detail": f"涨停 {limit_up} 家 / 跌停 {limit_down} 家{seal_tip}，警惕高位兑现"})
        else:
            signals.append({"type": "info", "title": "涨停生态跟踪", "detail": f"涨停 {limit_up} 家 / 跌停 {limit_down} 家{seal_tip}"})
    elif up_ratio >= 65:
        signals.append({"type": "bull", "title": "赚钱效应扩散", "detail": f"红盘占比达 {up_ratio:.1f}%，市场普涨格局清晰"})
    elif up_ratio <= 35:
        signals.append({"type": "bear", "title": "亏钱效应蔓延", "detail": f"红盘占比仅 {up_ratio:.1f}%，多数标的承压"})

    if style_diff > 0.35:
        signals.append({"type": "info", "title": "风格偏向中小盘", "detail": f"中证1000({zz1000_pct:+.2f}%)强于沪深300({hs300_pct:+.2f}%) {style_diff:+.2f}%"})
    elif style_diff < -0.35:
        signals.append({"type": "info", "title": "风格偏向大盘蓝筹", "detail": f"沪深300({hs300_pct:+.2f}%)强于中证1000({zz1000_pct:+.2f}%) {-style_diff:+.2f}%"})

    top_in = ind_flows.get("inflow", [])
    top_out = ind_flows.get("outflow", [])
    if top_in:
        leaders = "、".join(s["name"] for s in top_in[:3])
        signals.append({"type": "info", "title": "主力进攻主线", "detail": f"资金净流入居前：{leaders}"})
    if top_out:
        laggards = "、".join(s["name"] for s in top_out[:3])
        signals.append({"type": "info", "title": "主力撤离方向", "detail": f"资金净流出居前：{laggards}"})

    return {
        "score": total_score,
        "regime": regime,
        "regime_color": regime_color,
        "summary": summary,
        "dimensions": [
            {"name": "指数动能", "score": round(index_score, 1), "weight": "30%"},
            {"name": "市场广度", "score": round(breadth_score, 1), "weight": "20%"},
            {"name": "宽基资金", "score": round(flow_score, 1), "weight": "25%"},
            {"name": "涨停生态", "score": round(consensus_score, 1), "weight": "25%"},
        ],
        "style": {
            "label": style_label,
            "hs300_pct": round(hs300_pct, 2),
            "zz1000_pct": round(zz1000_pct, 2),
            "cyb_pct": round(cyb_pct, 2),
            "spread_small_vs_large": style_diff,
        },
        "super_vs_main_yi": {
            "main": round(main_net_yi, 2),
            "super": round(super_net_yi, 2) if super_net_yi is not None else None,
            "recent_15m": round(recent_15m_yi, 2),
        },
        "signals": signals[:6],
    }
