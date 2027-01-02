#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股市场每日复盘 - HTML/Markdown 渲染、SVG 图表与历史归档引擎
纯 Python 标准库实现，零外部 CDN/第三方依赖。
支持纯行情数据降级渲染（缺失 YYYY-MM-DD_analysis.json 时仍正常出报告）。
用法：python render_report.py [--date YYYY-MM-DD] [--no-open]
"""

from __future__ import annotations

import argparse
import datetime
import html
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

from common import (
    ARCHIVE_HTML_PATH,
    BASE_DIR,
    DATA_DIR,
    DESKTOP_STATE_PATH,
    LATEST_HTML_PATH,
    PICKS_HISTORY_PATH,
    REPORTS_DIR,
    WATCHLIST_PATH,
    atomic_write_json,
    atomic_write_text,
    FileRunLock,
    has_full_market_analysis,
)


def esc(val: Any) -> str:
    if val is None:
        return "-"
    return html.escape(str(val))


def fmt_pct(val: Any) -> str:
    if val is None:
        return "-"
    v = float(val)
    return f"+{v:.2f}%" if v > 0 else f"{v:.2f}%"


def fmt_num(val: Any, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val):,.{digits}f}"


def pct_cls(val: Any) -> str:
    if val is None:
        return ""
    v = float(val)
    if v > 0:
        return "up-text"
    if v < 0:
        return "down-text"
    return ""


def card_cls(val: Any) -> str:
    if val is None:
        return ""
    v = float(val)
    if v > 0:
        return "up"
    if v < 0:
        return "down"
    return ""


def svg_sparkline(values: list[float], is_up: bool, width: int = 136, height: int = 34) -> str:
    if not values or len(values) < 2:
        return ""
    mn, mx = min(values), max(values)
    span = (mx - mn) if mx != mn else 1.0
    pad_x, pad_y = 3, 4
    w = width - pad_x * 2
    h = height - pad_y * 2
    pts = []
    for i, v in enumerate(values):
        x = pad_x + (w * i / (len(values) - 1))
        y = pad_y + h - ((v - mn) / span * h)
        pts.append(f"{x:.1f},{y:.1f}")
    stroke = "#dc2626" if is_up else "#16a34a"
    fill = "rgba(220,38,38,0.10)" if is_up else "rgba(22,163,74,0.10)"
    poly_pts = " ".join(pts)
    area_pts = f"{pad_x},{height - pad_y} {poly_pts} {width - pad_x},{height - pad_y}"
    last_x, last_y = pts[-1].split(",")
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" width="{width}" height="{height}" aria-hidden="true">'
        f'<polygon points="{area_pts}" fill="{fill}" />'
        f'<polyline points="{poly_pts}" fill="none" stroke="{stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" />'
        f'<circle cx="{last_x}" cy="{last_y}" r="2.6" fill="{stroke}" />'
        f"</svg>"
    )


def svg_turnover_bars(series: list[dict[str, Any]], width: int = 560, height: int = 126) -> str:
    if not series:
        return ""
    vals = [float(x.get("amount_yi") or 0) for x in series]
    mx = max(vals) if vals and max(vals) > 0 else 1.0
    pad_l, pad_r, pad_t, pad_b = 14, 14, 22, 24
    chart_w = width - pad_l - pad_r
    chart_h = height - pad_t - pad_b
    n = len(series)
    slot = chart_w / max(n, 1)
    bar_w = min(32, slot * 0.58)
    elems = []
    for i, item in enumerate(series):
        v = float(item.get("amount_yi") or 0)
        bh = (v / mx) * chart_h
        x = pad_l + i * slot + (slot - bar_w) / 2
        y = pad_t + chart_h - bh
        is_up = (item.get("pct_chg") or 0) >= 0
        color = "#f87171" if is_up else "#4ade80"
        if i == n - 1:
            color = "#ef4444" if is_up else "#22c55e"
        val_txt = f"{v/10000:.2f}万" if v >= 10000 else f"{v:.0f}"
        elems.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(bh, 2):.1f}" rx="4" fill="{color}" opacity="0.92" />'
            f'<text x="{x + bar_w/2:.1f}" y="{y - 5:.1f}" text-anchor="middle" font-size="10" fill="#cbd5e1">{val_txt}</text>'
            f'<text x="{x + bar_w/2:.1f}" y="{height - 7}" text-anchor="middle" font-size="10" fill="#94a3b8">{esc(item.get("label", ""))}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}" style="width:100%;max-width:{width}px;height:auto;display:block;" aria-label="近10日全A成交额趋势">'
        + "".join(elems)
        + "</svg>"
    )


def update_picks_history(date_iso: str, picks: list[dict[str, Any]]):
    """把当日选出的 5 只潜力股写入 picks_history.json，供后续 5 日回测"""
    if not picks:
        return
    hist = {}
    if PICKS_HISTORY_PATH.exists():
        try:
            hist = json.loads(PICKS_HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            hist = {}
    records = []
    for p in picks:
        symbol = str(p.get("symbol", "")).strip()
        ts_code = p.get("ts_code")
        if not ts_code and symbol:
            if symbol.startswith(("6", "9")):
                ts_code = f"{symbol}.SH"
            elif symbol.startswith(("0", "3")):
                ts_code = f"{symbol}.SZ"
            else:
                ts_code = f"{symbol}.BJ"
        records.append(
            {
                "name": p.get("name"),
                "symbol": symbol,
                "ts_code": ts_code,
                "tier": p.get("tier", ""),
                "entry_close": p.get("close"),
            }
        )
    hist[date_iso] = records
    atomic_write_json(PICKS_HISTORY_PATH, hist, trailing_newline=False)


def _normalize_prob_dict(tp: Any) -> dict[str, int] | None:
    if not isinstance(tp, dict):
        return None
    try:
        u = float(tp.get("up", tp.get("rise", tp.get("bull"))))
        f = float(tp.get("sideways", tp.get("flat", tp.get("oscillate", tp.get("neutral")))))
        d = float(tp.get("down", tp.get("fall", tp.get("bear"))))
    except Exception:
        return None
    total = u + f + d
    if total <= 0:
        return None
    up = max(0, int(round(u / total * 100.0)))
    down = max(0, int(round(d / total * 100.0)))
    sideways = max(0, 100 - up - down)
    return {"up": up, "sideways": sideways, "down": down}


def _prob_badge_html(tp: Any) -> str:
    p = _normalize_prob_dict(tp)
    if not p:
        return ""
    if p["up"] >= p["sideways"] and p["up"] >= p["down"]:
        return f'<span class="badge badge-up">看涨 {p["up"]}%</span> '
    if p["sideways"] >= p["up"] and p["sideways"] >= p["down"]:
        return f'<span class="badge badge-blue">震荡 {p["sideways"]}%</span> '
    return f'<span class="badge badge-down">看跌 {p["down"]}%</span> '


def _trend_prob_html(tp: Any, note: Any = "") -> str:
    p = _normalize_prob_dict(tp)
    if not p:
        return '<div class="trend-prob-box"><div class="prob-head"><span class="prob-title">预期走势概率（3-5日）</span><span class="muted-xs">待刷新 AI 技术分析</span></div></div>'
    note_html = f'<div class="prob-note">{esc(note)}</div>' if note else ""
    return (
        f'<div class="trend-prob-box">'
        f'<div class="prob-head"><span class="prob-title">预期走势概率（3-5日）</span>'
        f'<span class="prob-labels"><span class="prob-up-txt">上涨 {p["up"]}%</span>'
        f'<span class="prob-flat-txt">震荡 {p["sideways"]}%</span>'
        f'<span class="prob-down-txt">下跌 {p["down"]}%</span></span></div>'
        f'<div class="prob-bar" aria-label="预期走势概率条">'
        f'<div class="prob-seg-up" style="width:{p["up"]}%"></div>'
        f'<div class="prob-seg-flat" style="width:{p["sideways"]}%"></div>'
        f'<div class="prob-seg-down" style="width:{p["down"]}%"></div>'
        f'</div>{note_html}</div>'
    )


def _resolve_tech_text(item: dict[str, Any], fallback: str = "待补充技术分析") -> str:
    if item.get("technical_analysis"):
        return str(item["technical_analysis"])
    parts = [str(item.get(k) or "").strip() for k in ("technical_view", "capital_view", "comment")]
    merged = " ".join(p for p in parts if p)
    return merged or fallback


def render_html(data: dict[str, Any], analysis: dict[str, Any], has_analysis: bool = True) -> str:
    date_iso = data["trade_date_iso"]
    dt = datetime.datetime.strptime(date_iso, "%Y-%m-%d")
    weekday_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][dt.weekday()]
    date_cn = f"{dt.year}年{dt.month}月{dt.day}日 · {weekday_cn}"

    mb = data.get("market_breadth", {})
    sent = data.get("sentiment", {})
    indices = data.get("indices", [])
    dq = data.get("data_quality") or {}
    dq_warnings = dq.get("warnings") or []
    idx_forecasts = {f.get("name"): f for f in analysis.get("index_forecasts", [])}

    # Top Alerts
    banners = []
    if not has_analysis:
        banners.append(
            '<div class="banner banner-info"><strong>纯行情数据模式：</strong>当前仅加载 Tushare Pro 客观行情数据，AI 深度点评与财经要闻待补充（可打开桌面工作台一键复制 AI 提示词补全）。</div>'
        )
    if dq_warnings:
        warn_txt = "；".join(esc(w) for w in dq_warnings)
        banners.append(f'<div class="banner banner-warn"><strong>数据质量提示：</strong>{warn_txt}</div>')

    wl_items = data.get("watchlist", [])
    wl_alerts = [w for w in wl_items if w.get("matched") and w.get("alert_status") in ("take_profit_hit", "stop_loss_hit", "near_take_profit", "near_stop_loss")]
    if wl_alerts:
        alert_parts = [f'{esc(w.get("name"))}（{esc(w.get("alert_message"))}）' for w in wl_alerts]
        banners.append(f'<div class="banner banner-alert"><strong>自选股预警触发：</strong>{"；".join(alert_parts)}</div>')

    banners_html = "".join(banners)

    # Index KPI Cards
    idx_cards_html = []
    idx_rows_html = []
    for idx in indices:
        name = idx.get("name", "")
        pct = idx.get("pct_chg")
        c_cls = card_cls(pct)
        p_cls = pct_cls(pct)
        spark = svg_sparkline(idx.get("close_20d") or [], (pct or 0) >= 0)
        fc = idx_forecasts.get(name, {})
        tag_text = fc.get("stance", "待AI点评" if not has_analysis else "震荡整理")
        tag_cls = "badge-up" if "强" in tag_text or "上" in tag_text else ("badge-gold" if "弱" in tag_text or "分" in tag_text or "抑" in tag_text else "badge-blue")

        idx_cards_html.append(
            f"""
        <div class="index-card {c_cls}">
          <div class="index-head-row">
            <div>
              <div class="index-name">{esc(name)}</div>
              <div class="index-point">{fmt_num(idx.get('close'))}</div>
              <div class="index-change {p_cls}">{fmt_pct(pct)}</div>
            </div>
            <div class="spark-wrap">{spark}</div>
          </div>
          <div class="index-sub">MA5 {fmt_num(idx.get('ma5'),1)} · MA20 {fmt_num(idx.get('ma20'),1)}<br>5日 {fmt_pct(idx.get('pct_5d'))} · 本月 {fmt_pct(idx.get('mtd_pct'))}</div>
        </div>"""
        )

        ma_status = "站稳 MA5/MA20" if (idx.get("above_ma5") and idx.get("above_ma20")) else ("守住 MA20" if idx.get("above_ma20") else "受制于均线下方")
        idx_rows_html.append(
            f"""
            <tr>
              <td><strong>{esc(name)}</strong><div class="muted-xs">{esc(idx.get('ts_code'))}</div></td>
              <td>{fmt_num(idx.get('amount_yi'))} 亿<div class="muted-xs {pct_cls(idx.get('amount_chg_pct'))}">量变 {fmt_pct(idx.get('amount_chg_pct'))}</div></td>
              <td>{ma_status}<div class="muted-xs">MA10 {fmt_num(idx.get('ma10'),1)}</div></td>
              <td><span class="badge {tag_cls}">{esc(tag_text)}</span> {esc(fc.get('comment', '等待 AI 补充结构化预判' if not has_analysis else ''))}</td>
            </tr>"""
        )

    # Sentiment High Boards
    hb_pills = [
        f'<span class="hb-pill"><strong>{esc(hb.get("name"))}</strong> ({esc(hb.get("tag"))}) · {esc((hb.get("lu_desc") or "")[:24])}</span>'
        for hb in sent.get("high_board_stocks", [])[:6]
    ]
    hb_html = "".join(hb_pills) if hb_pills else '<span class="muted-xs">今日无高连板梯队</span>'

    # Concepts Top 10 / Bottom 5
    c_top_items = []
    for i, c in enumerate(data.get("concepts_top10", []), 1):
        c_top_items.append(
            f'<li class="rank-item"><div class="rank-left"><span class="rank-num rank-up">{i}</span>'
            f'<div><div class="rank-title">{esc(c["name"])}</div>'
            f'<div class="rank-desc">领涨：{esc(c.get("leading"))} ({fmt_pct(c.get("leading_pct"))}) · {c.get("up_num",0)}涨/{c.get("down_num",0)}跌 · 换手 {fmt_num(c.get("turnover_rate"))}%</div>'
            f'</div></div><span class="rank-pct up-text">{fmt_pct(c.get("pct_change"))}</span></li>'
        )

    c_bot_items = []
    for i, c in enumerate(data.get("concepts_bottom5", []), 1):
        c_bot_items.append(
            f'<li class="rank-item"><div class="rank-left"><span class="rank-num rank-down">{i}</span>'
            f'<div><div class="rank-title">{esc(c["name"])}</div>'
            f'<div class="rank-desc">{c.get("up_num",0)}涨/{c.get("down_num",0)}跌 · 换手 {fmt_num(c.get("turnover_rate"))}%</div>'
            f'</div></div><span class="rank-pct down-text">{fmt_pct(c.get("pct_change"))}</span></li>'
        )

    ind_top_html = "".join(f'<span class="mini-tag up-tag">{esc(x["name"])} {fmt_pct(x["pct_change"])}</span>' for x in data.get("industries_top5", []))
    ind_bot_html = "".join(f'<span class="mini-tag down-tag">{esc(x["name"])} {fmt_pct(x["pct_change"])}</span>' for x in data.get("industries_bottom5", []))

    mf_top_html = "".join(
        f'<tr><td><strong>{esc(x["name"])}</strong></td><td class="{pct_cls(x.get("pct_change"))}">{fmt_pct(x.get("pct_change"))}</td><td class="up-text">+{fmt_num(x.get("net_amount_yi"))} 亿</td><td>{fmt_pct(x.get("net_amount_rate"))}</td></tr>'
        for x in data.get("moneyflow_top5", [])
    )
    mf_bot_html = "".join(
        f'<tr><td><strong>{esc(x["name"])}</strong></td><td class="{pct_cls(x.get("pct_change"))}">{fmt_pct(x.get("pct_change"))}</td><td class="down-text">{fmt_num(x.get("net_amount_yi"))} 亿</td><td>{fmt_pct(x.get("net_amount_rate"))}</td></tr>'
        for x in data.get("moneyflow_bottom5", [])
    )

    mtd_pills = "".join(
        f'<span class="mtd-pill">{esc(c["name"])} {fmt_pct(c["mtd_pct"])}（{c["top20_hits"]}次前20）</span>'
        for c in data.get("concepts_mtd_top15", [])[:10]
    )

    # Monthly Top 3 Themes
    themes_list = analysis.get("monthly_top3_themes", [])[:3]
    if themes_list:
        theme_cards = []
        for i, t in enumerate(themes_list, 1):
            b_cls = "badge-up" if i == 1 else ("badge-blue" if i == 2 else "badge-gold")
            theme_cards.append(
                f"""
            <div class="theme-card rank-{i}">
              <div class="theme-head">
                <div class="theme-name">NO.{i} {esc(t.get('name'))}</div>
                <span class="badge {b_cls}">{esc(t.get('tag', '核心主线'))}</span>
              </div>
              <div class="theme-meta"><strong>核心逻辑：</strong>{esc(t.get('logic'))}</div>
              <div class="theme-meta"><strong>参与节奏：</strong>{esc(t.get('strategy'))}</div>
            </div>"""
            )
        themes_html = f'<div class="theme-grid">{"".join(theme_cards)}</div>'
    else:
        themes_html = '<div class="callout">暂无 AI 主线提炼（待补充 <code>_analysis.json</code>）。可先参考上方「本月累计涨幅领跑概念」判断持续性。</div>'

    # 5 Potential Stocks
    pot_stocks = analysis.get("potential_stocks", [])
    if pot_stocks:
        stock_cards = []
        for s in pot_stocks:
            tier = s.get("tier", "")
            b_cls = "badge-up" if "情绪" in tier or "龙头" in tier else "badge-blue"
            pe_str = f"PE {s['pe_ttm']}" if s.get("pe_ttm") is not None else "PE -"
            mv_str = f"市值 {s['total_mv_yi']}亿" if s.get("total_mv_yi") is not None else ""
            tr_str = f"换手 {s['turnover_rate']}%" if s.get("turnover_rate") is not None else ""
            stock_cards.append(
                f"""
            <div class="stock-card">
              <div class="stock-head">
                <div><span class="stock-name">{esc(s.get('name'))}</span><span class="stock-code">{esc(s.get('symbol'))}</span></div>
                <div>{_prob_badge_html(s.get('trend_prob'))}<span class="badge {b_cls}">{esc(tier)}</span></div>
              </div>
              <div class="stock-metrics">
                <span>收盘 <strong>{fmt_num(s.get('close'))}</strong></span>
                <span class="{pct_cls(s.get('pct_chg'))}">涨幅 <strong>{fmt_pct(s.get('pct_chg'))}</strong></span>
                <span>成交 <strong>{fmt_num(s.get('amount_yi'))}亿</strong></span>
                <span>{esc(mv_str)}</span>
                <span>{esc(pe_str)}</span>
                <span>{esc(tr_str)}</span>
              </div>
              <div class="stock-body"><strong>入选逻辑：</strong>{esc(s.get('logic'))}</div>
              <div class="stock-tech"><strong>技术分析：</strong>{esc(_resolve_tech_text(s, '待刷新技术面拆解'))}</div>
              {_trend_prob_html(s.get('trend_prob'), s.get('trend_note'))}
            </div>"""
            )
        pot_html = f'<div class="stock-grid">{"".join(stock_cards)}</div>'
    else:
        # 纯数据模式下展示客观候选池摘要
        emo = data.get("emotion_candidates", [])[:3]
        trd = data.get("trend_candidates", [])[:3]
        emo_txt = "、".join(f"{esc(x['name'])}({esc(x['tag'])}, {fmt_num(x['amount_yi'])}亿)" for x in emo) or "-"
        trd_txt = "、".join(f"{esc(x['name'])}({fmt_pct(x['pct_chg'])}, {fmt_num(x['amount_yi'])}亿)" for x in trd) or "-"
        pot_html = (
            f'<div class="callout">暂无 AI 精选分层点评（待补充 <code>_analysis.json</code>）。<br>'
            f'<strong>客观情绪高标候选：</strong>{emo_txt}<br>'
            f'<strong>客观趋势中军候选：</strong>{trd_txt}</div>'
        )

    # Watchlist Cards
    wl_comments = {w.get("symbol"): w for w in analysis.get("watchlist_comments", [])}
    if wl_items:
        wl_cards = []
        for w in wl_items:
            if not w.get("matched"):
                wl_cards.append(f'<div class="callout">未能匹配自选股：{esc(w.get("input"))}（{esc(w.get("error"))}）</div>')
                continue
            if w.get("close") is None:
                wl_cards.append(
                    f'<div class="callout"><strong>{esc(w.get("name") or w.get("input"))}</strong>'
                    f'（{esc(w.get("symbol") or w.get("ts_code") or "-")}）：'
                    f'{esc(w.get("error") or "近期无日线数据（可能停牌）")}</div>'
                )
                continue
            sym = w.get("symbol")
            wc = wl_comments.get(sym, {})
            pct = w.get("pct_chg")
            b_cls = "badge-up" if (pct or 0) >= 0 else "badge-down"
            pnl_html = ""
            if w.get("cost_price") is not None:
                pnl_html = (
                    f'<span>成本 <strong>{fmt_num(w.get("cost_price"))}</strong>'
                    f'{(" · " + esc(w.get("position"))) if w.get("position") else ""}'
                    f' · 浮盈 <strong class="{pct_cls(w.get("pnl_pct"))}">{fmt_pct(w.get("pnl_pct"))}</strong></span>'
                )
            tp_sl_parts = []
            if w.get("take_profit_price") is not None:
                tp_sl_parts.append(f"止盈 {fmt_num(w['take_profit_price'])}")
            if w.get("stop_loss_price") is not None:
                tp_sl_parts.append(f"止损 {fmt_num(w['stop_loss_price'])}")
            tp_sl_html = f'<span>{" / ".join(tp_sl_parts)}</span>' if tp_sl_parts else ""

            alert_html = ""
            if w.get("alert_status") in ("take_profit_hit", "stop_loss_hit", "near_take_profit", "near_stop_loss"):
                a_cls = "float-warn" if "stop_loss" in w["alert_status"] else "alert-tp"
                alert_html = f'<div class="{a_cls}">预警提醒：{esc(w.get("alert_message"))}</div>'

            if w.get("upcoming_floats"):
                f0 = w["upcoming_floats"][0]
                float_warn = f'<div class="float-warn">解禁提醒：{esc(f0.get("float_date"))} 预计解禁占总股本 {fmt_num(f0.get("float_ratio_pct"))}%（{esc(f0.get("share_type"))}）</div>'
            else:
                float_warn = '<div class="float-ok">排雷扫描：未来 60 天无限售股解禁计划</div>'
            if w.get("holder_reductions"):
                hr0 = w["holder_reductions"][0]
                float_warn += f'<div class="float-warn">减持提醒：{esc(hr0.get("ann_date"))} {esc(hr0.get("holder_name"))} 减持 {fmt_num(hr0.get("change_ratio_pct"))}%</div>'
            fc = w.get("latest_forecast")
            if isinstance(fc, dict) and fc.get("is_negative"):
                p_min = fc.get("p_change_min")
                p_max = fc.get("p_change_max")
                p_min_txt = f"{p_min}%" if p_min is not None else "--"
                p_max_txt = f"{p_max}%" if p_max is not None else "--"
                float_warn += f'<div class="float-warn">业绩预告：{esc(fc.get("ann_date"))} {esc(fc.get("type"))} ({p_min_txt}~{p_max_txt})</div>'

            def _fmt_flow_html(wan: Any) -> str:
                if wan is None:
                    return ""
                v = float(wan)
                cls = "up-text" if v >= 0 else "down-text"
                txt = f"{abs(v) / 10000:.2f}亿" if abs(v) >= 10000 else f"{abs(v):.1f}万"
                sign = "+" if v >= 0 else "-"
                return f'<strong class="{cls}">{sign}{txt}</strong>'

            extra_m = []
            if w.get("main_net_flow_wan") is not None:
                extra_m.append(f'<span>主力净流 {_fmt_flow_html(w.get("main_net_flow_wan"))}</span>')
            if w.get("main_net_flow_5d_wan") is not None:
                extra_m.append(f'<span>5日主力 {_fmt_flow_html(w.get("main_net_flow_5d_wan"))}</span>')
            if w.get("pos_20d_pct") is not None:
                extra_m.append(f'<span>20日分位 <strong>{fmt_num(w.get("pos_20d_pct"), 1)}%</strong></span>')
            if w.get("vwap_20d") is not None:
                bv = w.get("bias_vwap20_pct")
                bv_html = f' <span class="{pct_cls(bv)}">({fmt_pct(bv)})</span>' if bv is not None else ""
                extra_m.append(f'<span>20日均成本 <strong>{fmt_num(w.get("vwap_20d"))}</strong>{bv_html}</span>')
            if w.get("ma_alignment"):
                extra_m.append(f'<span>均线 <strong>{esc(w.get("ma_alignment"))}</strong></span>')
            if w.get("lhb"):
                extra_m.append('<span class="up-text"><strong>龙虎榜</strong></span>')
            extra_metrics_html = "\n            ".join(extra_m)

            prob_badge = _prob_badge_html(wc.get("trend_prob"))

            levels_html = ""
            if wc.get("support_level") is not None or wc.get("resistance_level") is not None:
                sup_s = fmt_num(wc.get("support_level")) if wc.get("support_level") is not None else "-"
                res_s = fmt_num(wc.get("resistance_level")) if wc.get("resistance_level") is not None else "-"
                levels_html = f'<div class="wl-levels"><span>参考支撑：<strong>{sup_s}</strong></span><span>参考压力：<strong>{res_s}</strong></span></div>'

            tech_html = f'<div class="stock-tech"><strong>技术分析：</strong>{esc(_resolve_tech_text(wc, "待补充 AI 技术分析"))}</div>'
            user_note_html = f'<div class="wl-user-note">备注：{esc(w.get("user_note"))}</div>' if w.get("user_note") else ""
            prob_html = _trend_prob_html(wc.get("trend_prob"), wc.get("trend_note"))
            meta_html = (
                f'<div class="muted-xs" style="display:flex;justify-content:space-between;"><span>引擎：{esc(wc.get("engine") or "AI 复盘")}</span><span>{esc(wc.get("updated_at") or "")}</span></div>'
                if (wc.get("engine") or wc.get("updated_at"))
                else ""
            )

            wl_cards.append(
                f"""
        <div class="stock-card">
          <div class="stock-head">
            <div><span class="stock-name">{esc(w.get('name'))}</span><span class="stock-code">{esc(sym)}</span></div>
            <div>{prob_badge}<span class="badge {b_cls}">{esc(wc.get('status_tag') or w.get('industry'))}</span></div>
          </div>
          <div class="stock-metrics">
            <span>收盘 <strong>{fmt_num(w.get('close'))}</strong></span>
            <span class="{pct_cls(pct)}">日涨跌 <strong>{fmt_pct(pct)}</strong></span>
            <span>成交 <strong>{fmt_num(w.get('amount_yi'))}亿</strong></span>
            <span>市值 <strong>{fmt_num(w.get('total_mv_yi'),1)}亿</strong></span>
            <span>PE <strong>{w.get('pe_ttm') if w.get('pe_ttm') is not None else '-'}</strong></span>
            <span>换手 <strong>{fmt_num(w.get('turnover_rate'))}%</strong></span>
            <span>5日 <strong>{fmt_pct(w.get('pct_5d'))}</strong> / 本月 <strong>{fmt_pct(w.get('mtd_pct'))}</strong></span>
            <span>MA5 <strong>{fmt_num(w.get('ma5'))}</strong> · MA10 <strong>{fmt_num(w.get('ma10'))}</strong> · MA20 <strong>{fmt_num(w.get('ma20'))}</strong></span>
            {extra_metrics_html}
            {pnl_html}
            {tp_sl_html}
          </div>
          {levels_html}
          {alert_html}
          {float_warn}
          {tech_html}
          {user_note_html}
          {prob_html}
          {meta_html}
        </div>"""
            )
        wl_section_html = '<div class="stock-grid">' + "".join(wl_cards) + "</div>"
    else:
        wl_section_html = (
            f'<div class="callout"><strong>当前暂无自选股：</strong>打开 <code>{esc(str(WATCHLIST_PATH))}</code> 或在桌面工作台点击「自选股管理」添加，下次复盘将自动计算盈亏与预警。</div>'
        )

    # Backtest & Prediction Review
    bt = data.get("picks_backtest", [])
    if bt:
        bt_rows = []
        for b in bt:
            st_txt = "、".join(f'{esc(x["name"])}({fmt_pct(x["return_pct"])})' for x in b.get("stocks", []))
            bt_rows.append(
                f'<tr><td>{esc(b["pick_date"])}</td><td class="{pct_cls(b.get("avg_return_pct"))}"><strong>{fmt_pct(b.get("avg_return_pct"))}</strong></td>'
                f'<td>{fmt_num(b.get("win_rate_pct"),1)}%</td><td>{st_txt}</td></tr>'
            )
        bt_html = (
            '<div class="table-wrap"><table><thead><tr><th>推荐日期</th><th>至今平均收益</th><th>胜率</th><th>个股表现明细</th></tr></thead><tbody>'
            + "".join(bt_rows)
            + "</tbody></table></div>"
        )
    else:
        bt_html = '<div class="note-box">暂无历史推荐记录，补充分析后将自动记入 <code>picks_history.json</code> 滚动追踪近 5 日胜率。</div>'

    prev_review_txt = analysis.get("prev_prediction_review", "")
    prev_review_html = f'<div class="note-box" style="margin-bottom:12px;"><strong>前日预判复盘：</strong>{esc(prev_review_txt)}</div>' if prev_review_txt else ""

    # Major News Cards
    news_items = analysis.get("major_news", [])
    if news_items:
        news_cards = []
        for n in news_items:
            imp = n.get("impact", "中性")
            imp_cls = "badge-up" if "利好" in imp else ("badge-down" if "利空" in imp or "警惕" in imp or "风险" in imp else "badge-gold")
            cat = n.get("category", "财经要闻")
            news_cards.append(
                f"""
        <div class="news-card">
          <div class="news-head">
            <span class="badge badge-blue">{esc(cat)}</span>
            <span class="badge {imp_cls}">{esc(imp)}</span>
          </div>
          <div class="news-title">{esc(n.get('title'))}</div>
          <div class="news-summary">{esc(n.get('summary'))}</div>
          <div class="news-impact"><strong>市场影响：</strong>{esc(n.get('market_impact'))}</div>
        </div>"""
            )
        news_section_html = '<div class="news-grid">' + "".join(news_cards) + "</div>"
    else:
        news_section_html = '<div class="callout">暂无重磅财经要闻录入（纯行情数据模式，待补充 <code>_analysis.json</code>）。</div>'

    events = analysis.get("tomorrow_events", [])
    events_html = (
        '<ul class="event-list">' + "".join(f"<li>{esc(e)}</li>" for e in events) + "</ul>"
        if events
        else '<div class="muted-xs">暂无特殊重大日历事件，重点关注量能变化与盘中主线承接。</div>'
    )

    turnover_svg = svg_turnover_bars(mb.get("turnover_10d") or [])
    headline = analysis.get("market_headline") or f"纯行情数据看板 · 全A涨跌幅中位数 {fmt_pct(mb.get('median_pct_chg'))}"
    sent_phase = analysis.get("sentiment_phase") or "纯数据模式"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A股市场每日复盘 · {esc(date_iso)}</title>
  <style>
    :root {{
      --bg: #f4f6f9; --surface: #ffffff; --surface-alt: #f8fafc;
      --text: #1e293b; --text-muted: #64748b; --border: #e2e8f0;
      --up: #dc2626; --up-bg: #fef2f2; --up-border: #fecaca;
      --down: #16a34a; --down-bg: #f0fdf4; --down-border: #bbf7d0;
      --accent: #2563eb; --accent-bg: #eff6ff;
      --gold: #d97706; --gold-bg: #fffbeb;
      --shadow: 0 4px 16px rgba(15, 23, 42, 0.06); --radius: 14px;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.65; padding: 24px 16px 56px; }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    .top-nav {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; font-size: 13px; color: var(--text-muted); }}
    .top-nav a {{ color: var(--accent); text-decoration: none; font-weight: 600; }}
    .top-nav a:hover {{ text-decoration: underline; }}

    .banner {{ border-radius: 10px; padding: 11px 15px; margin-bottom: 12px; font-size: 13.5px; border: 1px solid; }}
    .banner-info {{ background: var(--accent-bg); border-color: #bfdbfe; color: #1e3a8a; }}
    .banner-warn {{ background: var(--gold-bg); border-color: #fde68a; color: #92400e; }}
    .banner-alert {{ background: var(--up-bg); border-color: var(--up-border); color: #991b1b; }}

    .hero {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #1e293b 100%); color: #f8fafc; border-radius: 18px; padding: 26px 30px; margin-bottom: 22px; box-shadow: 0 10px 30px rgba(15, 23, 42, 0.16); }}
    .hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 18px; }}
    .hero h1 {{ font-size: 26px; font-weight: 700; }}
    .hero-subtitle {{ font-size: 14px; color: #cbd5e1; margin-top: 6px; }}
    .date-badge {{ background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22); padding: 6px 14px; border-radius: 999px; font-size: 13px; font-weight: 600; white-space: nowrap; }}
    .hero-grid {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; align-items: center; }}
    @media (max-width: 900px) {{ .hero-grid {{ grid-template-columns: 1fr; }} }}
    .hero-stats {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
    .hero-stat {{ background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.12); border-radius: 10px; padding: 11px 14px; }}
    .hero-stat-label {{ font-size: 12px; color: #94a3b8; }}
    .hero-stat-value {{ font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
    .hero-stat-sub {{ font-size: 11.5px; color: #cbd5e1; margin-top: 2px; }}
    .hero-chart {{ background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); border-radius: 12px; padding: 12px 14px 8px; }}
    .hero-chart-title {{ font-size: 12px; color: #94a3b8; margin-bottom: 4px; }}

    .section {{ background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 22px 24px; margin-bottom: 20px; box-shadow: var(--shadow); }}
    .section-header {{ display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; padding-bottom: 11px; border-bottom: 1px solid var(--border); }}
    .section-title {{ font-size: 18.5px; font-weight: 700; display: flex; align-items: center; gap: 10px; }}
    .section-num {{ display: inline-flex; align-items: center; justify-content: center; width: 25px; height: 25px; border-radius: 8px; background: var(--accent); color: #fff; font-size: 13px; font-weight: 700; }}
    .section-tag {{ font-size: 12px; color: var(--text-muted); background: var(--surface-alt); border: 1px solid var(--border); padding: 3px 10px; border-radius: 999px; }}

    .sentiment-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 14px; }}
    .sent-card {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }}
    .sent-label {{ font-size: 12px; color: var(--text-muted); }}
    .sent-val {{ font-size: 19px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
    .hb-wrap {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .hb-pill {{ font-size: 12.5px; background: var(--up-bg); border: 1px solid var(--up-border); color: #7f1d1d; padding: 5px 10px; border-radius: 8px; }}

    .index-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .index-card {{ border-radius: 12px; padding: 13px 15px; border: 1px solid var(--border); background: var(--surface-alt); }}
    .index-card.up {{ background: var(--up-bg); border-color: var(--up-border); }}
    .index-card.down {{ background: var(--down-bg); border-color: var(--down-border); }}
    .index-head-row {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .index-name {{ font-size: 13px; color: var(--text-muted); font-weight: 600; }}
    .index-point {{ font-size: 20px; font-weight: 700; margin: 2px 0; font-variant-numeric: tabular-nums; }}
    .index-change {{ font-size: 14px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .index-sub {{ font-size: 11.5px; color: var(--text-muted); margin-top: 6px; font-variant-numeric: tabular-nums; }}
    .spark-wrap {{ flex-shrink: 0; }}

    .up-text {{ color: var(--up); }}
    .down-text {{ color: var(--down); }}
    .muted-xs {{ font-size: 12px; color: var(--text-muted); }}

    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ background: var(--surface-alt); color: var(--text-muted); font-weight: 600; font-size: 12.5px; white-space: nowrap; }}
    tr:last-child td {{ border-bottom: none; }}

    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 12px; font-weight: 600; white-space: nowrap; }}
    .badge-up {{ background: var(--up-bg); color: var(--up); border: 1px solid var(--up-border); }}
    .badge-down {{ background: var(--down-bg); color: var(--down); border: 1px solid var(--down-border); }}
    .badge-blue {{ background: var(--accent-bg); color: var(--accent); border: 1px solid #bfdbfe; }}
    .badge-gold {{ background: var(--gold-bg); color: var(--gold); border: 1px solid #fde68a; }}

    .two-col {{ display: grid; grid-template-columns: 1.45fr 1fr; gap: 16px; margin-bottom: 18px; }}
    .two-col-eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 18px; }}
    @media (max-width: 860px) {{ .two-col, .two-col-eq {{ grid-template-columns: 1fr; }} }}

    .panel {{ border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px; background: var(--surface-alt); }}
    .panel h3 {{ font-size: 14.5px; font-weight: 700; margin-bottom: 10px; display: flex; align-items: center; gap: 8px; }}
    .rank-list {{ list-style: none; display: flex; flex-direction: column; gap: 7px; }}
    .rank-item {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; background: var(--surface); border: 1px solid var(--border); border-radius: 9px; padding: 8px 11px; font-size: 13px; }}
    .rank-left {{ display: flex; align-items: flex-start; gap: 9px; }}
    .rank-num {{ flex-shrink: 0; width: 21px; height: 21px; border-radius: 6px; display: inline-flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 700; margin-top: 1px; }}
    .rank-up {{ background: var(--up-bg); color: var(--up); }}
    .rank-down {{ background: var(--down-bg); color: var(--down); }}
    .rank-title {{ font-weight: 700; }}
    .rank-desc {{ color: var(--text-muted); font-size: 12px; margin-top: 1px; }}
    .rank-pct {{ font-weight: 700; font-size: 13.5px; white-space: nowrap; font-variant-numeric: tabular-nums; }}

    .ind-strip {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; align-items: center; }}
    .mini-tag {{ padding: 4px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }}
    .up-tag {{ background: var(--up-bg); color: var(--up); border: 1px solid var(--up-border); }}
    .down-tag {{ background: var(--down-bg); color: var(--down); border: 1px solid var(--down-border); }}

    .mtd-strip {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
    .mtd-pill {{ background: var(--up-bg); border: 1px solid var(--up-border); color: #991b1b; padding: 4px 10px; border-radius: 999px; font-size: 12.5px; font-weight: 600; }}

    .theme-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }}
    .theme-card {{ border: 1px solid var(--border); border-top: 4px solid var(--accent); border-radius: 12px; padding: 15px 17px; background: var(--surface); }}
    .theme-card.rank-1 {{ border-top-color: var(--up); }}
    .theme-card.rank-2 {{ border-top-color: var(--accent); }}
    .theme-card.rank-3 {{ border-top-color: var(--gold); }}
    .theme-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 9px; }}
    .theme-name {{ font-size: 15.5px; font-weight: 700; }}
    .theme-meta {{ font-size: 13px; margin-bottom: 7px; }}

    .stock-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(310px, 1fr)); gap: 14px; }}
    .stock-card {{ border: 1px solid var(--border); border-radius: 12px; padding: 15px 17px; background: var(--surface-alt); display: flex; flex-direction: column; gap: 8px; }}
    .stock-head {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
    .stock-name {{ font-size: 16px; font-weight: 700; }}
    .stock-code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; color: var(--text-muted); margin-left: 6px; font-weight: 600; }}
    .stock-metrics {{ display: flex; gap: 10px; flex-wrap: wrap; font-size: 12.5px; color: var(--text-muted); background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-variant-numeric: tabular-nums; }}
    .stock-body {{ font-size: 13.5px; }}
    .stock-tech {{ font-size: 13px; line-height: 1.55; color: var(--text); background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
    .trend-prob-box {{ margin-top: auto; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; }}
    .prob-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12.5px; }}
    .prob-title {{ font-weight: 700; color: var(--text); }}
    .prob-labels {{ display: flex; gap: 8px; font-variant-numeric: tabular-nums; font-weight: 600; font-size: 12px; }}
    .prob-up-txt {{ color: var(--up); }}
    .prob-flat-txt {{ color: var(--accent); }}
    .prob-down-txt {{ color: var(--down); }}
    .prob-bar {{ display: flex; height: 7px; border-radius: 999px; overflow: hidden; background: var(--surface-alt); border: 1px solid var(--border); }}
    .prob-seg-up {{ background: var(--up); }}
    .prob-seg-flat {{ background: var(--accent); }}
    .prob-seg-down {{ background: var(--down); }}
    .prob-note {{ font-size: 12px; color: var(--text-muted); line-height: 1.45; }}
    .wl-user-note {{ font-size: 12px; color: var(--text-muted); background: var(--surface); border-left: 3px solid var(--accent); padding: 4px 9px; border-radius: 0 6px 6px 0; }}
    .wl-levels {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--text-muted); background: var(--surface); border: 1px dashed var(--border); border-radius: 7px; padding: 5px 9px; font-variant-numeric: tabular-nums; }}
    .float-ok {{ font-size: 12px; color: #15803d; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 7px; padding: 5px 9px; }}
    .float-warn {{ font-size: 12px; color: #b91c1c; background: #fef2f2; border: 1px solid #fecaca; border-radius: 7px; padding: 5px 9px; font-weight: 600; }}
    .alert-tp {{ font-size: 12px; color: #b45309; background: #fffbeb; border: 1px solid #fde68a; border-radius: 7px; padding: 5px 9px; font-weight: 600; }}

    .callout {{ background: var(--accent-bg); border: 1px solid #bfdbfe; border-radius: 12px; padding: 15px 17px; font-size: 13.5px; color: #1e3a8a; }}
    .note-box {{ background: var(--surface-alt); border-left: 4px solid var(--accent); padding: 11px 15px; border-radius: 0 10px 10px 0; font-size: 13.5px; }}
    .event-list {{ padding-left: 20px; font-size: 13.5px; display: flex; flex-direction: column; gap: 6px; }}
    .news-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
    .news-card {{ border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; background: var(--surface-alt); display: flex; flex-direction: column; gap: 7px; }}
    .news-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
    .news-title {{ font-size: 14.5px; font-weight: 700; color: #0f172a; line-height: 1.45; }}
    .news-summary {{ font-size: 13px; color: var(--text); }}
    .news-impact {{ font-size: 12.5px; color: #1e3a8a; background: var(--accent-bg); border: 1px solid #bfdbfe; border-radius: 7px; padding: 6px 9px; margin-top: auto; }}
    code {{ background: rgba(15,23,42,0.06); padding: 2px 5px; border-radius: 4px; font-family: ui-monospace, Consolas, monospace; font-size: 12.5px; }}
    footer {{ text-align: center; font-size: 12.5px; color: var(--text-muted); margin-top: 24px; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="top-nav">
      <span>A股每日复盘 · Tushare Pro 精确数据驱动</span>
      <span><a href="../历史复盘目录.html">查看历史复盘目录</a></span>
    </div>

    {banners_html}

    <header class="hero">
      <div class="hero-top">
        <div>
          <h1>A股市场每日复盘报告</h1>
          <div class="hero-subtitle">{esc(headline)}</div>
        </div>
        <div class="date-badge">{esc(date_cn)}</div>
      </div>
      <div class="hero-grid">
        <div class="hero-stats">
          <div class="hero-stat">
            <div class="hero-stat-label">全市场总成交额</div>
            <div class="hero-stat-value">{fmt_num(mb.get('total_amount_yi'))} 亿</div>
            <div class="hero-stat-sub">较前日 {fmt_num(mb.get('amount_diff_yi'))} 亿</div>
          </div>
          <div class="hero-stat">
            <div class="hero-stat-label">上涨 / 下跌（中位数 {fmt_pct(mb.get('median_pct_chg'))}）</div>
            <div class="hero-stat-value"><span style="color:#fca5a5;">{mb.get('up_count',0)}</span> / <span style="color:#86efac;">{mb.get('down_count',0)}</span></div>
            <div class="hero-stat-sub">平盘 {mb.get('flat_count',0)} 只 · 共 {mb.get('total_stocks',0)} 只</div>
          </div>
          <div class="hero-stat">
            <div class="hero-stat-label">情绪定调</div>
            <div class="hero-stat-value">{esc(sent_phase)}</div>
            <div class="hero-stat-sub">封板率 {fmt_num(sent.get('seal_rate_pct'),1)}% · 最高 {sent.get('max_board_height',0)} 板</div>
          </div>
          <div class="hero-stat">
            <div class="hero-stat-label">昨日涨停今日溢价</div>
            <div class="hero-stat-value" style="color:{'#fca5a5' if (sent.get('prev_lu_avg_premium_pct') or 0) >= 0 else '#86efac'};">{fmt_pct(sent.get('prev_lu_avg_premium_pct'))}</div>
            <div class="hero-stat-sub">连板晋级率 {fmt_num(sent.get('promotion_rate_pct'),1)}%（{sent.get('promotion_count',0)}/{sent.get('prev_limit_up_count',0)}）</div>
          </div>
        </div>
        <div class="hero-chart">
          <div class="hero-chart-title">近 10 个交易日全 A 成交额趋势（红涨绿跌 · 亿元）</div>
          {turnover_svg}
        </div>
      </div>
    </header>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">1</span>六大核心指数走势与未来 5 日预判</h2>
        <span class="section-tag">含近 20 日 SVG 走势 · MA5/MA10/MA20</span>
      </div>
      <div class="index-grid">{''.join(idx_cards_html)}</div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>指数</th><th>成交额 / 量变</th><th>均线状态</th><th>未来 5 个交易日预判</th></tr></thead>
          <tbody>{''.join(idx_rows_html)}</tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">2</span>每日重磅财经政策与板块要闻</h2>
        <span class="section-tag">宏观政策 · 板块催化 · 盘后重磅 · 外围映射</span>
      </div>
      {news_section_html}
    </section>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">3</span>短线情绪周期与主力资金流向</h2>
        <span class="section-tag">同花顺涨跌停池 · 东财主力资金流</span>
      </div>
      <div class="sentiment-grid">
        <div class="sent-card"><div class="sent-label">精准涨停</div><div class="sent-val up-text">{sent.get('limit_up_count',0)}</div></div>
        <div class="sent-card"><div class="sent-label">精准跌停</div><div class="sent-val down-text">{sent.get('limit_down_count',0)}</div></div>
        <div class="sent-card"><div class="sent-label">炸板家数</div><div class="sent-val">{sent.get('broken_limit_count',0)}</div></div>
        <div class="sent-card"><div class="sent-label">封板率</div><div class="sent-val">{fmt_num(sent.get('seal_rate_pct'),1)}%</div></div>
        <div class="sent-card"><div class="sent-label">昨日涨停溢价</div><div class="sent-val {pct_cls(sent.get('prev_lu_avg_premium_pct'))}">{fmt_pct(sent.get('prev_lu_avg_premium_pct'))}</div></div>
        <div class="sent-card"><div class="sent-label">连板晋级率</div><div class="sent-val">{fmt_num(sent.get('promotion_rate_pct'),1)}%</div></div>
      </div>
      <div style="margin-bottom:16px;">
        <div class="muted-xs" style="margin-bottom:6px;"><strong>今日高标连板梯队：</strong></div>
        <div class="hb-wrap">{hb_html}</div>
      </div>
      <div class="two-col-eq">
        <div class="panel">
          <h3><span class="badge badge-up">主力净流入前 5</span> 概念资金风向</h3>
          <table><thead><tr><th>板块</th><th>涨跌幅</th><th>主力净流入</th><th>净占比</th></tr></thead><tbody>{mf_top_html}</tbody></table>
        </div>
        <div class="panel">
          <h3><span class="badge badge-down">主力净流出前 5</span> 资金兑现方向</h3>
          <table><thead><tr><th>板块</th><th>涨跌幅</th><th>主力净流出</th><th>净占比</th></tr></thead><tbody>{mf_bot_html}</tbody></table>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">4</span>题材/行业涨跌榜与本月前三核心主线</h2>
        <span class="section-tag">已过滤成分股 &lt; 10 只的微概念 · 本月 {data.get('month_trading_days',0)} 日量化</span>
      </div>
      <div class="ind-strip"><span class="muted-xs"><strong>行业领涨前 5：</strong></span>{ind_top_html}</div>
      <div class="ind-strip"><span class="muted-xs"><strong>行业领跌前 5：</strong></span>{ind_bot_html}</div>
      <div class="two-col">
        <div class="panel">
          <h3><span class="badge badge-up">涨幅前 10</span> 今日领涨概念指数</h3>
          <ul class="rank-list">{''.join(c_top_items)}</ul>
        </div>
        <div class="panel">
          <h3><span class="badge badge-down">跌幅前 5</span> 今日领跌概念指数</h3>
          <ul class="rank-list">{''.join(c_bot_items)}</ul>
        </div>
      </div>
      <h3 style="font-size:14.5px; margin-bottom:8px;">本月累计涨幅领跑概念（已交易 {data.get('month_trading_days',0)} 日）</h3>
      <div class="mtd-strip">{mtd_pills}</div>
      <h3 style="font-size:15.5px; margin-bottom:10px;">本月核心龙头题材前三选择建议</h3>
      {themes_html}
    </section>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">5</span>本月潜力个股精选（5 只 · 情绪龙头 + 机构中军分层）</h2>
        <span class="section-tag">2 只情绪高弹性 + 3 只趋势中军 · 含估值与市值</span>
      </div>
      {pot_html}
    </section>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">6</span>自选股专项分析（含估值、盈亏与解禁排雷）</h2>
        <span class="section-tag">自动读取 watchlist.md</span>
      </div>
      {wl_section_html}
    </section>

    <section class="section">
      <div class="section-header">
        <h2 class="section-title"><span class="section-num">7</span>历史推荐跟踪与次日事件前瞻</h2>
        <span class="section-tag">胜率闭环 · 盘前日历</span>
      </div>
      {prev_review_html}
      <h3 style="font-size:14.5px; margin-bottom:8px;">近 5 个交易日潜力股推荐回测</h3>
      {bt_html}
      <h3 style="font-size:14.5px; margin:16px 0 8px;">下一交易日重点关注与事件前瞻</h3>
      {events_html}
    </section>

    <footer>
      免责声明：以上数据源自 Tushare Pro 公开行情接口，分析内容仅供参考，不构成任何投资建议。股市有风险，入市需谨慎。
    </footer>
  </div>
</body>
</html>
"""


def render_markdown(data: dict[str, Any], analysis: dict[str, Any], has_analysis: bool = True) -> str:
    date_iso = data["trade_date_iso"]
    mb = data.get("market_breadth", {})
    sent = data.get("sentiment", {})
    dq = data.get("data_quality") or {}
    idx_forecasts = {f.get("name"): f for f in analysis.get("index_forecasts", [])}

    headline = analysis.get("market_headline") or f"纯行情数据看板（AI 深度点评待补充）｜全A涨跌中位数 {fmt_pct(mb.get('median_pct_chg'))}"
    sent_phase = analysis.get("sentiment_phase") or "纯数据模式"

    lines = [
        f"# A股市场每日复盘（{date_iso}）",
        "",
        f"> **市场定调**：{headline}",
        f"> **全市场宽度**：成交额 **{fmt_num(mb.get('total_amount_yi'))} 亿元**（量变 {fmt_num(mb.get('amount_diff_yi'))} 亿）；上涨 **{mb.get('up_count',0)}** / 下跌 **{mb.get('down_count',0)}** / 平盘 {mb.get('flat_count',0)}，涨跌幅中位数 **{fmt_pct(mb.get('median_pct_chg'))}**。",
        f"> **短线情绪**：{sent_phase}｜精准涨停 **{sent.get('limit_up_count',0)}**、跌停 **{sent.get('limit_down_count',0)}**、炸板 **{sent.get('broken_limit_count',0)}**、封板率 **{fmt_num(sent.get('seal_rate_pct'),1)}%**、昨日涨停今日溢价 **{fmt_pct(sent.get('prev_lu_avg_premium_pct'))}**、连板晋级率 **{fmt_num(sent.get('promotion_rate_pct'),1)}%**、最高 **{sent.get('max_board_height',0)} 板**。",
    ]

    if not has_analysis:
        lines.append("> **状态提示**：当前为纯行情数据自动渲染，尚未写入 `YYYY-MM-DD_analysis.json`。")
    if dq.get("warnings"):
        lines.append("> **数据质量告警**：" + "；".join(dq["warnings"]))

    lines += [
        "",
        "## 一、六大核心指数走势与未来 5 日预判",
        "",
        "| 指数 | 收盘 | 日涨跌幅 | 成交额(亿) | MA5 / MA10 / MA20 | 5日 / 本月 | 未来 5 日预判 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx in data.get("indices", []):
        fc = idx_forecasts.get(idx["name"], {})
        lines.append(
            f"| **{idx['name']}** | {fmt_num(idx.get('close'))} | {fmt_pct(idx.get('pct_chg'))} | {fmt_num(idx.get('amount_yi'))} | "
            f"{fmt_num(idx.get('ma5'),1)} / {fmt_num(idx.get('ma10'),1)} / {fmt_num(idx.get('ma20'),1)} | "
            f"{fmt_pct(idx.get('pct_5d'))} / {fmt_pct(idx.get('mtd_pct'))} | **{fc.get('stance','待AI点评')}**：{fc.get('comment','-')} |"
        )

    lines += ["", "## 二、每日重磅财经政策与板块要闻", ""]
    if analysis.get("major_news"):
        for n in analysis["major_news"]:
            lines.append(
                f"- **[{n.get('category','要闻')} · {n.get('impact','中性')}] {n.get('title','')}**：{n.get('summary','')}（**影响**：{n.get('market_impact','')}）"
            )
    else:
        lines.append("- 暂无重磅财经要闻录入（纯数据模式）。")

    lines += [
        "",
        "## 三、主力资金流向与行业/题材涨跌榜",
        "",
        "**主力净流入前 5 概念**：" + "、".join(f"{x['name']}(+{fmt_num(x['net_amount_yi'])}亿)" for x in data.get("moneyflow_top5", [])),
        "**主力净流出前 5 概念**：" + "、".join(f"{x['name']}({fmt_num(x['net_amount_yi'])}亿)" for x in data.get("moneyflow_bottom5", [])),
        "**行业领涨前 5**：" + "、".join(f"{x['name']}({fmt_pct(x['pct_change'])})" for x in data.get("industries_top5", [])),
        "**行业领跌前 5**：" + "、".join(f"{x['name']}({fmt_pct(x['pct_change'])})" for x in data.get("industries_bottom5", [])),
        "",
        "### 概念涨幅前 10（已过滤成分股 < 10 只）",
        "| 排名 | 概念 | 涨跌幅 | 领涨股 | 涨/跌家数 | 换手率 |",
        "| :---: | :--- | :---: | :--- | :---: | :---: |",
    ]
    for i, c in enumerate(data.get("concepts_top10", []), 1):
        lines.append(f"| {i} | **{c['name']}** | {fmt_pct(c['pct_change'])} | {c.get('leading','')} ({fmt_pct(c.get('leading_pct'))}) | {c.get('up_num',0)}/{c.get('down_num',0)} | {fmt_num(c.get('turnover_rate'))}% |")

    lines += [
        "",
        "### 概念跌幅前 5",
        "| 排名 | 概念 | 涨跌幅 | 涨/跌家数 | 换手率 |",
        "| :---: | :--- | :---: | :---: | :---: |",
    ]
    for i, c in enumerate(data.get("concepts_bottom5", []), 1):
        lines.append(f"| {i} | **{c['name']}** | {fmt_pct(c['pct_change'])} | {c.get('up_num',0)}/{c.get('down_num',0)} | {fmt_num(c.get('turnover_rate'))}% |")

    lines += ["", "### 本月核心龙头题材前三建议"]
    if analysis.get("monthly_top3_themes"):
        for i, t in enumerate(analysis.get("monthly_top3_themes", [])[:3], 1):
            lines.append(f"{i}. **{t.get('name')}**（{t.get('tag','')}）：{t.get('logic','')} ｜ **参与节奏**：{t.get('strategy','')}")
    else:
        lines.append("- 待补充 AI 核心主线分析。")

    lines += [
        "",
        "## 四、本月潜力个股精选（5 只）",
        "",
    ]
    if analysis.get("potential_stocks"):
        lines += [
            "| 股票 | 代码 | 分层 | 收盘 | 涨跌幅 | 成交额 | 总市值 / PE | 核心逻辑 | 技术分析 | 预期走势概率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
        ]
        for s in analysis.get("potential_stocks", []):
            p = _normalize_prob_dict(s.get("trend_prob"))
            prob_txt = f"涨{p['up']}% / 震{p['sideways']}% / 跌{p['down']}%" if p else "-"
            if p and s.get("trend_note"):
                prob_txt = f"{prob_txt}（{s['trend_note']}）"
            lines.append(
                f"| **{s.get('name')}** | `{s.get('symbol')}` | {s.get('tier','')} | {fmt_num(s.get('close'))} | {fmt_pct(s.get('pct_chg'))} | "
                f"{fmt_num(s.get('amount_yi'))}亿 | {fmt_num(s.get('total_mv_yi'),1)}亿 / {s.get('pe_ttm','-')} | {s.get('logic','')} | {_resolve_tech_text(s, '-')} | {prob_txt} |"
            )
    else:
        lines.append("- 待补充 AI 精选个股分析。")

    lines += ["", "## 五、自选股专项分析", ""]
    wl_comments = {w.get("symbol"): w for w in analysis.get("watchlist_comments", [])}
    for w in data.get("watchlist", []):
        if not w.get("matched"):
            lines.append(f"- 未匹配：`{w.get('input')}`")
            continue
        if w.get("close") is None:
            lines.append(
                f"- **{w.get('name') or w.get('input')}（`{w.get('symbol') or w.get('ts_code') or '-'}`）**："
                f"{w.get('error') or '近期无日线数据（可能停牌）'}"
            )
            continue
        wc = wl_comments.get(w.get("symbol"), {})
        pnl_part = f"｜成本 {fmt_num(w.get('cost_price'))}，浮盈 {fmt_pct(w.get('pnl_pct'))}" if w.get("cost_price") is not None else ""
        mf_part = f"｜主力净流 {float(w['main_net_flow_wan']):+.1f}万" if w.get("main_net_flow_wan") is not None else ""
        alert_part = f"｜**预警：{w.get('alert_message')}**" if w.get("alert_message") else ""
        tag_part = f"[{wc['status_tag']}] " if wc.get("status_tag") else ""
        lvl_part = (
            f" 支撑 {fmt_num(wc.get('support_level'))} / 压力 {fmt_num(wc.get('resistance_level'))}。"
            if (wc.get("support_level") is not None or wc.get("resistance_level") is not None)
            else ""
        )
        tech_txt = _resolve_tech_text(wc, "待补充技术分析")
        p = _normalize_prob_dict(wc.get("trend_prob"))
        prob_part = f" **预期走势概率**：上涨 {p['up']}% / 震荡 {p['sideways']}% / 下跌 {p['down']}%" if p else ""
        if p and wc.get("trend_note"):
            prob_part += f"（{wc['trend_note']}）"
        vwap_part = (
            f"，20日均成本 {fmt_num(w.get('vwap_20d'))}（{fmt_pct(w.get('bias_vwap20_pct'))}）"
            if w.get("vwap_20d") is not None
            else ""
        )
        lines.append(
            f"- {tag_part}**{w.get('name') or w.get('input')}（`{w.get('symbol') or w.get('ts_code') or '-'}`）**："
            f"收盘 {fmt_num(w.get('close'))}（{fmt_pct(w.get('pct_chg'))}），成交 {fmt_num(w.get('amount_yi'))}亿，"
            f"市值 {fmt_num(w.get('total_mv_yi'),1)}亿，PE {w.get('pe_ttm','-')}，"
            f"MA5/10/20 = {fmt_num(w.get('ma5'))}/{fmt_num(w.get('ma10'))}/{fmt_num(w.get('ma20'))}{vwap_part}{mf_part}{pnl_part}{alert_part}。"
            f"{lvl_part}**技术分析**：{tech_txt}{prob_part}"
        )

    lines += ["", "## 六、历史推荐跟踪与前日预判复盘", ""]
    if analysis.get("prev_prediction_review"):
        lines.append(f"- **前日预判复盘**：{analysis['prev_prediction_review']}")
    bt = data.get("picks_backtest", [])
    if bt:
        lines += [
            "",
            "| 推荐日期 | 至今平均收益 | 胜率 | 个股表现明细 |",
            "| :---: | :---: | :---: | :--- |",
        ]
        for b in bt:
            st_txt = "、".join(f"{x['name']}({fmt_pct(x['return_pct'])})" for x in b.get("stocks", []))
            lines.append(f"| {b['pick_date']} | {fmt_pct(b.get('avg_return_pct'))} | {fmt_num(b.get('win_rate_pct'),1)}% | {st_txt} |")
    else:
        lines.append("- 暂无历史推荐回测记录。")

    lines += ["", "## 七、次日重点事件前瞻", ""]
    if analysis.get("tomorrow_events"):
        for e in analysis["tomorrow_events"]:
            lines.append(f"- {e}")
    else:
        lines.append("- 暂无特殊重大日历事件。")

    lines += ["", "---", "*免责声明：以上数据源自 Tushare Pro 公开行情接口，分析内容仅供参考，不构成任何投资建议。*"]
    return "\n".join(lines) + "\n"


def rebuild_archive_index():
    """扫描 reports/*.html，按月份生成 历史复盘目录.html"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html_files = sorted(REPORTS_DIR.glob("????-??-??.html"), reverse=True)
    grouped: dict[str, list[tuple[str, str, str, bool]]] = {}
    for p in html_files:
        date_iso = p.stem
        ym = date_iso[:7]
        meta_path = DATA_DIR / f"{date_iso}_analysis.json"
        ana_obj = None
        if meta_path.exists():
            try:
                ana_obj = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                ana_obj = None
        has_ana = has_full_market_analysis(ana_obj)
        if has_ana and isinstance(ana_obj, dict):
            headline = str(ana_obj.get("market_headline") or "")
        else:
            headline = "纯行情数据报告（AI 点评待补充）"
        grouped.setdefault(ym, []).append((date_iso, f"reports/{p.name}", headline, has_ana))

    sections = []
    tag_pure = '<span class="tag-pure">纯数据</span>'
    for ym, items in grouped.items():
        rows = "".join(
            f'<li><a href="{esc(href)}"><strong>{esc(d)}</strong></a>'
            f'{"" if has_ana else tag_pure}'
            f'<span>{esc(hl)}</span></li>'
            for d, href, hl, has_ana in items
        )
        sections.append(f'<div class="month-box"><h2>{esc(ym)}（共 {len(items)} 期）</h2><ul>{rows}</ul></div>')

    content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A股每日复盘 · 历史目录</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; background: #f4f6f9; color: #1e293b; padding: 32px 16px; }}
    .wrap {{ max-width: 860px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 22px; flex-wrap: wrap; gap: 12px; }}
    h1 {{ font-size: 24px; }}
    .btn {{ background: #2563eb; color: #fff; text-decoration: none; padding: 8px 16px; border-radius: 10px; font-size: 14px; font-weight: 600; }}
    .month-box {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 18px 22px; margin-bottom: 16px; box-shadow: 0 4px 14px rgba(15,23,42,0.05); }}
    h2 {{ font-size: 16px; margin-bottom: 12px; color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }}
    ul {{ list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 10px; }}
    li {{ display: flex; gap: 10px; align-items: baseline; font-size: 14px; }}
    li a {{ color: #2563eb; text-decoration: none; white-space: nowrap; }}
    li a:hover {{ text-decoration: underline; }}
    li span {{ color: #64748b; font-size: 13px; }}
    .tag-pure {{ background: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe; font-size: 11px; padding: 1px 6px; border-radius: 5px; white-space: nowrap; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <h1>A股市场每日复盘 · 历史归档目录</h1>
      <a class="btn" href="最新复盘.html">打开最新一期复盘</a>
    </div>
    {''.join(sections) if sections else '<p>暂无历史复盘报告。</p>'}
  </div>
</body>
</html>
"""
    atomic_write_text(ARCHIVE_HTML_PATH, content, encoding="utf-8")


def open_in_chrome(html_path: Path):
    """兜底：使用 Chrome 或默认浏览器打开 HTML"""
    uri = html_path.resolve().as_uri()
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    chrome_exe = next((str(p) for p in candidates if p.is_file()), None) or shutil.which("chrome")
    try:
        if chrome_exe:
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen([chrome_exe, uri], creationflags=flags)
        else:
            webbrowser.open(uri)
    except Exception as exc:
        print(f"WARN: failed to open Chrome: {exc}", file=sys.stderr)


def _launch_via_explorer(exe: str, args: list[str], cwd: Path) -> bool:
    """通过 explorer.exe Desktop ShellWindows COM 拉起桌面应用，彻底脱离终端父进程树。"""
    if os.name != "nt":
        return False
    ps_script = (
        "$clsid = [Guid]'{9BA05972-F6A8-11CF-A442-00A0C90A8F39}'; "
        "$sw = [Activator]::CreateInstance([Type]::GetTypeFromCLSID($clsid)); "
        "$hwnd = 0; "
        "$desk = $sw.FindWindowSW(0, $null, 8, [ref]$hwnd, 1); "
        "if ($null -eq $desk) { exit 2 }; "
        "$desk.Document.Application.ShellExecute($env:WB_EXE, $env:WB_ARGS, $env:WB_CWD, '', 1)"
    )
    env = os.environ.copy()
    env["WB_EXE"] = exe
    env["WB_ARGS"] = subprocess.list2cmdline(args)
    env["WB_CWD"] = str(cwd)
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=6,
        )
        return res.returncode == 0
    except Exception:
        return False


def open_desktop_workbench(date_iso: str):
    """优先唤醒或启动独立桌面应用，失败时才回退浏览器"""
    if DESKTOP_STATE_PATH.exists():
        port = 0
        token = ""
        alive = False
        try:
            st = json.loads(DESKTOP_STATE_PATH.read_text(encoding="utf-8"))
            port = int(st.get("port") or 0)
            token = str(st.get("token") or "")
            if port > 0:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.2) as hr:
                    alive = hr.status == 200
        except Exception:
            alive = False

        if alive and port > 0:
            try:
                headers = {"X-Local-Token": token} if token else {}
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/focus?tab=review&date={urllib.parse.quote(date_iso)}",
                    data=b"",
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    if resp.status == 200:
                        print(f"OK: focused desktop workbench (http://127.0.0.1:{port}/?tab=review&date={date_iso})")
                        return
                print(f"WARN: desktop workbench alive on port {port} but /api/focus failed", file=sys.stderr)
                return
            except Exception as exc:
                if hasattr(exc, "close"):
                    try:
                        exc.close()
                    except Exception:
                        pass
                print(f"WARN: desktop workbench alive on port {port} but /api/focus failed: {exc}", file=sys.stderr)
                return

        try:
            DESKTOP_STATE_PATH.unlink(missing_ok=True)
        except Exception:
            pass

    desktop_entry = BASE_DIR / "desktop_app.pyw"
    if desktop_entry.exists():
        try:
            py_exe = Path(sys.executable)
            pythonw = py_exe.with_name("pythonw.exe")
            launcher = str(pythonw if pythonw.exists() else py_exe)
            launch_args = [str(desktop_entry), "--tab", "review", "--date", date_iso]
            proc = None
            if not _launch_via_explorer(launcher, launch_args, BASE_DIR):
                flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                proc = subprocess.Popen(
                    [launcher, *launch_args],
                    cwd=str(BASE_DIR),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    creationflags=flags,
                )
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if proc is not None and proc.poll() is not None:
                    print(
                        f"WARN: desktop workbench exited early (code={proc.returncode}), check .desktop_app.log",
                        file=sys.stderr,
                    )
                    break
                if DESKTOP_STATE_PATH.exists():
                    try:
                        st = json.loads(DESKTOP_STATE_PATH.read_text(encoding="utf-8"))
                        port = int(st.get("port") or 0)
                        if port > 0:
                            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.8) as r:
                                if r.status == 200:
                                    print(
                                        f"OK: launched desktop workbench (http://127.0.0.1:{port}/?tab=review&date={date_iso})"
                                    )
                                    return
                    except Exception:
                        pass
                time.sleep(0.25)
            else:
                print("WARN: desktop workbench launch timed out, falling back to browser", file=sys.stderr)
        except Exception as exc:
            print(f"WARN: failed to launch desktop app: {exc}", file=sys.stderr)
    else:
        print(f"WARN: desktop_app.pyw not found at {desktop_entry}", file=sys.stderr)

    open_in_chrome(LATEST_HTML_PATH)


def _latest_trading_data_date() -> str:
    """返回 data/ 下最新的交易日日期（跳过非交易日占位文件与损坏文件），无数据时返回空串"""
    if not DATA_DIR.exists():
        return ""
    for p in sorted(DATA_DIR.glob("????-??-??.json"), reverse=True):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("is_trading_day") is not False:
            return p.stem
    return ""


def render_date(date_iso: str, rebuild_archive: bool = True) -> dict[str, Any]:
    """进程内渲染指定日期 HTML/Markdown 报告，并按需刷新历史归档目录。"""
    data_path = DATA_DIR / f"{date_iso}.json"
    analysis_path = DATA_DIR / f"{date_iso}_analysis.json"

    if not data_path.exists():
        raise FileNotFoundError(f"未找到行情数据文件: {data_path}")

    with FileRunLock(f"render_report:{date_iso}"):
        data = json.loads(data_path.read_text(encoding="utf-8"))
        if data.get("is_trading_day") is False:
            return {
                "date_iso": date_iso,
                "skipped": True,
                "is_trading_day": False,
                "html_path": None,
                "md_path": None,
                "has_analysis": False,
                "rebuild_archive": False,
                "is_latest": False,
            }
        analysis = json.loads(analysis_path.read_text(encoding="utf-8")) if analysis_path.exists() else {}
        has_analysis = has_full_market_analysis(analysis)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        html_out = render_html(data, analysis, has_analysis=has_analysis)
        md_out = render_markdown(data, analysis, has_analysis=has_analysis)

        report_html_path = REPORTS_DIR / f"{date_iso}.html"
        report_md_path = REPORTS_DIR / f"{date_iso}.md"
        atomic_write_text(report_html_path, html_out, encoding="utf-8")
        atomic_write_text(report_md_path, md_out, encoding="utf-8")

        is_latest = data.get("is_trading_day") is not False and date_iso >= _latest_trading_data_date()
        if is_latest:
            # 仅最新交易日的报告可作为“最新复盘.html”，重渲历史日期不得覆盖它
            latest_html = html_out.replace('href="../历史复盘目录.html"', 'href="历史复盘目录.html"')
            atomic_write_text(LATEST_HTML_PATH, latest_html, encoding="utf-8")

        if has_analysis and analysis.get("potential_stocks"):
            update_picks_history(date_iso, analysis.get("potential_stocks", []))
        if rebuild_archive:
            rebuild_archive_index()
        return {
            "date_iso": date_iso,
            "html_path": report_html_path,
            "md_path": report_md_path,
            "has_analysis": has_analysis,
            "rebuild_archive": rebuild_archive,
            "is_latest": is_latest,
        }


def main():
    parser = argparse.ArgumentParser(description="渲染 A 股每日复盘 HTML/Markdown 并更新归档目录")
    parser.add_argument("--date", help="日期 YYYY-MM-DD，默认为今天", default=None)
    parser.add_argument("--no-open", action="store_true", help="渲染后不自动打开桌面应用")
    parser.add_argument("--skip-archive", action="store_true", help="跳过重建 历史复盘目录.html（批量渲染时使用）")
    parser.add_argument("--rebuild-archive-only", action="store_true", help="仅重建 历史复盘目录.html")
    args = parser.parse_args()

    if args.rebuild_archive_only:
        rebuild_archive_index()
        print(f"OK: rebuilt archive index {ARCHIVE_HTML_PATH}")
        return

    date_iso = args.date or datetime.datetime.now().strftime("%Y-%m-%d")
    res = render_date(date_iso, rebuild_archive=not args.skip_archive)
    if res.get("skipped"):
        print(f"SKIP: {date_iso} 为非交易日/休市，跳过报告渲染")
        return
    latest_desc = str(LATEST_HTML_PATH) if res.get("is_latest") else f"(历史日期，未覆盖 {LATEST_HTML_PATH})"
    print(
        f"OK: rendered {res['html_path']}, {res['md_path']}, {latest_desc}"
        f"{', ' + str(ARCHIVE_HTML_PATH) if res['rebuild_archive'] else ''} "
        f"(has_analysis={res['has_analysis']})"
    )

    if not args.no_open:
        open_desktop_workbench(date_iso)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
