#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股全天候工作台 - 统一云端/本地 LLM 全市场复盘模块
一次调用生成完整的 data/YYYY-MM-DD_analysis.json（含大盘定调、要闻归纳、指数预判、
核心主线、5只分层潜力股、自选股专项点评及次日事件前瞻），并自动刷新离线报告。
支持 CLI 与 API 调用，无可用 LLM 时平滑降级内置全市场量化规则引擎。
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from common import CONFIG_PATH, DATA_DIR, FileRunLock, atomic_write_json, has_full_market_analysis
import render_report
import watchlist_ai

CORE_INDEX_NAMES = (
    "上证指数",
    "沪深300",
    "创业板指",
    "科创50",
    "中证1000",
    "中证全指(全A)",
)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _find_prev_analysis(date_iso: str) -> dict[str, Any] | None:
    """查找最近一个 < date_iso 的全市场分析摘要，供前日预判复盘使用"""
    if not DATA_DIR.exists():
        return None
    files = sorted(DATA_DIR.glob("????-??-??_analysis.json"), reverse=True)
    for p in files:
        d = p.stem.replace("_analysis", "")
        if d >= date_iso:
            continue
        obj = _read_json_safe(p)
        if has_full_market_analysis(obj):
            return {
                "date": d,
                "market_headline": obj.get("market_headline", ""),
                "sentiment_phase": obj.get("sentiment_phase", ""),
                "index_forecasts": [
                    {"name": x.get("name"), "stance": x.get("stance"), "comment": str(x.get("comment") or "")[:90]}
                    for x in (obj.get("index_forecasts") or [])[:6]
                    if isinstance(x, dict)
                ],
                "tomorrow_events": (obj.get("tomorrow_events") or [])[:3],
            }
    return None


_FLASH_NEWS_LOCK = threading.Lock()
_FLASH_NEWS_CACHE: dict[str, tuple[float, list[str]]] = {}


def _load_fuyao_api_key() -> str:
    env_key = (os.environ.get("HITHINK_FINANCE_API_KEY") or "").strip()
    if env_key:
        return env_key
    cfg = _read_json_safe(CONFIG_PATH)
    return str(cfg.get("fuyao_api_key") or "").strip()


def _fetch_today_flash_news(date_iso: str, limit: int = 25) -> list[str]:
    """仅当目标日期距今 <= 1 天时，静默拉取同花顺 Fuyao 官方 7x24 快讯摘要（含 180s 缓存与 5s 预算，零新浪依赖）"""
    now_mono = time.monotonic()
    with _FLASH_NEWS_LOCK:
        cached = _FLASH_NEWS_CACHE.get(date_iso)
        if cached and now_mono < cached[0]:
            return list(cached[1])
    try:
        target_dt = datetime.datetime.strptime(date_iso, "%Y-%m-%d").date()
        if abs((datetime.date.today() - target_dt).days) > 1:
            return []
        api_key = _load_fuyao_api_key()
        if not api_key:
            return []

        headers = {"X-api-key": api_key, "User-Agent": "A-Share-Workbench/2.0"}
        client = watchlist_ai._get_http_client()
        deadline = time.monotonic() + 5.0
        merged: dict[str, dict[str, Any]] = {}
        for tag_id in (21103, 21111):
            remaining = deadline - time.monotonic()
            if remaining <= 0.2:
                break
            resp = client.get(
                "https://fuyao.aicubes.cn/api/news/flash/list",
                params={"tag_id": tag_id, "seq": "0"},
                headers=headers,
                timeout=min(2.5, max(0.8, remaining)),
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
            if payload.get("code") != 0:
                continue
            for row in (payload.get("data") or {}).get("items") or []:
                nid = str(row.get("id") or "")
                if nid and nid not in merged:
                    merged[nid] = row

        important_tags = {"焦点", "重要", "A股", "异动", "宏观", "政策", "央行", "行业", "公司"}
        seen_txt: set[str] = set()
        important_items: list[tuple[int, str]] = []
        normal_items: list[tuple[int, str]] = []

        for r in merged.values():
            try:
                ts_ms = int(float(r.get("create_time_ms") or 0))
            except (TypeError, ValueError):
                ts_ms = 0
            if ts_ms > 0:
                dt_obj = datetime.datetime.fromtimestamp(ts_ms / 1000.0)
                if dt_obj.strftime("%Y-%m-%d") != date_iso:
                    continue
                t_str = dt_obj.strftime("%H:%M:%S")
            else:
                continue

            title = str(r.get("title") or "").strip()
            summary = str(r.get("summary") or "").strip()
            txt = f"【{title}】{summary}" if title else summary
            txt = re.sub(r"<[^>]+>", "", txt).strip()
            txt = re.sub(r"\s+", " ", txt)
            if len(txt) < 10:
                continue
            dedup_key = txt[:48]
            if dedup_key in seen_txt:
                continue
            seen_txt.add(dedup_key)

            tags = r.get("tags") or []
            tag_names = {
                str(t.get("name") or "").strip()
                for t in tags
                if isinstance(t, dict)
            }
            is_imp = bool(tag_names & important_tags)
            line = f"[{t_str}] {txt[:140]}"
            if is_imp:
                important_items.append((ts_ms, line))
            else:
                normal_items.append((ts_ms, line))

        picked = important_items[:limit]
        if len(picked) < limit:
            picked.extend(normal_items[: limit - len(picked)])
        picked.sort(key=lambda x: x[0], reverse=True)
        out = [line for _, line in picked[:limit]]
        with _FLASH_NEWS_LOCK:
            if len(_FLASH_NEWS_CACHE) >= 16:
                expired = [k for k, v in _FLASH_NEWS_CACHE.items() if now_mono >= v[0]]
                for k in expired:
                    _FLASH_NEWS_CACHE.pop(k, None)
                if len(_FLASH_NEWS_CACHE) >= 16:
                    oldest_key = min(_FLASH_NEWS_CACHE, key=lambda k: _FLASH_NEWS_CACHE[k][0])
                    _FLASH_NEWS_CACHE.pop(oldest_key, None)
            _FLASH_NEWS_CACHE[date_iso] = (time.monotonic() + 180.0, list(out))
        return out
    except Exception:
        return []


def _compact_stock_cand(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": s.get("name"),
        "symbol": s.get("symbol"),
        "ts_code": s.get("ts_code"),
        "industry": s.get("industry"),
        "tag": s.get("tag"),
        "close": s.get("close"),
        "pct_chg": s.get("pct_chg"),
        "amount_yi": s.get("amount_yi"),
        "total_mv_yi": s.get("total_mv_yi"),
        "pe_ttm": s.get("pe_ttm"),
        "turnover_rate": s.get("turnover_rate"),
    }


def _build_full_review_prompts(
    date_iso: str,
    data_obj: dict[str, Any],
    prev_ana: dict[str, Any] | None,
    flash_news: list[str],
) -> tuple[str, str]:
    mb = data_obj.get("market_breadth") or {}
    sent = data_obj.get("sentiment") or {}
    dq = data_obj.get("data_quality") or {}
    heatmap_themes = [
        {
            "name": t.get("name"),
            "hits_10d": t.get("hits_10d"),
            "cum_10d_pct": t.get("cum_10d_pct"),
            "today_pct": t.get("today_pct"),
        }
        for t in ((data_obj.get("theme_heatmap_10d") or {}).get("themes") or [])[:8]
    ]
    indices_compact = [
        {
            "name": idx.get("name"),
            "close": idx.get("close"),
            "pct_chg": idx.get("pct_chg"),
            "amount_yi": idx.get("amount_yi"),
            "amount_chg_pct": idx.get("amount_chg_pct"),
            "pct_5d": idx.get("pct_5d"),
            "mtd_pct": idx.get("mtd_pct"),
            "ma5": idx.get("ma5"),
            "ma10": idx.get("ma10"),
            "ma20": idx.get("ma20"),
        }
        for idx in (data_obj.get("indices") or [])
    ]
    wl_matched = [w for w in (data_obj.get("watchlist") or []) if w.get("matched") and w.get("close") is not None]

    context_payload = {
        "trade_date_iso": date_iso,
        "month_trading_days": data_obj.get("month_trading_days"),
        "data_quality_warnings": dq.get("warnings") or [],
        "market_breadth": {
            "total_amount_yi": mb.get("total_amount_yi"),
            "amount_diff_yi": mb.get("amount_diff_yi"),
            "up_count": mb.get("up_count"),
            "down_count": mb.get("down_count"),
            "flat_count": mb.get("flat_count"),
            "median_pct_chg": mb.get("median_pct_chg"),
        },
        "sentiment": {
            "limit_up_count": sent.get("limit_up_count"),
            "limit_down_count": sent.get("limit_down_count"),
            "broken_limit_count": sent.get("broken_limit_count"),
            "seal_rate_pct": sent.get("seal_rate_pct"),
            "max_board_height": sent.get("max_board_height"),
            "prev_limit_up_count": sent.get("prev_limit_up_count"),
            "prev_lu_avg_premium_pct": sent.get("prev_lu_avg_premium_pct"),
            "promotion_count": sent.get("promotion_count"),
            "promotion_rate_pct": sent.get("promotion_rate_pct"),
            "high_board_stocks": (sent.get("high_board_stocks") or [])[:8],
        },
        "indices": indices_compact,
        "industries_top5": (data_obj.get("industries_top5") or [])[:5],
        "industries_bottom5": (data_obj.get("industries_bottom5") or [])[:5],
        "concepts_top10": (data_obj.get("concepts_top10") or [])[:10],
        "concepts_bottom5": (data_obj.get("concepts_bottom5") or [])[:5],
        "concepts_mtd_top10": (data_obj.get("concepts_mtd_top15") or [])[:10],
        "moneyflow_top5": (data_obj.get("moneyflow_top5") or [])[:5],
        "moneyflow_bottom5": (data_obj.get("moneyflow_bottom5") or [])[:5],
        "theme_heatmap_top8": heatmap_themes,
        "emotion_candidates": [_compact_stock_cand(x) for x in (data_obj.get("emotion_candidates") or [])[:8]],
        "trend_candidates": [_compact_stock_cand(x) for x in (data_obj.get("trend_candidates") or [])[:8]],
        "watchlist": wl_matched,
        "picks_backtest": (data_obj.get("picks_backtest") or [])[:3],
        "prev_analysis": prev_ana,
        "today_flash_news": flash_news,
    }

    system_prompt = (
        "你是一位资深 A 股投研复盘总监。请根据提供的精确量化行情数据，生成当日完整复盘结构化 JSON（全程使用简体中文）。\n"
        "铁律：\n"
        "1. 严禁编造或篡改任何行情数字、市值、PE、资金流或未在输入中出现的政策文件/公告。\n"
        "2. 若 `today_flash_news` 为空，`major_news` 必须聚焦于当日真实盘面结构异动、领涨领跌板块、主力资金净流向与高标梯队的客观归纳，绝不虚构消息。\n"
        "3. `potential_stocks` 必须选 5 只（2 只短线情绪 + 3 只机构趋势中军），且必须从 `emotion_candidates` 与 `trend_candidates` 中挑选并准确填写 `symbol`。\n"
        "4. `index_forecasts` 必须覆盖全部 6 大核心指数：上证指数、沪深300、创业板指、科创50、中证1000、中证全指(全A)。\n"
        "5. `watchlist_comments` 必须逐只覆盖 `watchlist` 中的全部已匹配股票（若 `watchlist` 为空则输出空数组 `[]`）；严禁输出任何操作建议或风险提示，只输出客观技术分析与未来 3-5 个交易日预期走势概率；`support_level`/`resistance_level` 必须为数字；`potential_stocks` 与 `watchlist_comments` 的 `trend_prob` 均须包含 `up`/`sideways`/`down` 三个非负整数且严格相加等于 100。\n"
        "6. 若 `data_quality_warnings` 非空，须在 `market_headline` 或 `major_news` 中如实提示。\n\n"
        "严格输出合法 JSON，顶层键如下：\n"
        "{\n"
        '  "market_headline": "一句话市场核心定调（30-55字）",\n'
        '  "sentiment_phase": "4-12字情绪周期阶段（如：缩量轮动 · 抱团分化）",\n'
        '  "prev_prediction_review": "结合 prev_analysis 复盘前日预判兑现度（60-120字；若无 prev_analysis 则简述当日市场承接与切换特征）",\n'
        '  "major_news": [{"category": "板块催化/资金风向/盘面异动/宏观快讯", "impact": "强利好/偏利好/重点关注/分化警惕/偏利空警示", "title": "...", "summary": "...", "market_impact": "..."}],\n'
        '  "index_forecasts": [{"name": "上证指数", "stance": "2-6字定调", "comment": "含关键点位与均线预判（50-90字）"}],\n'
        '  "monthly_top3_themes": [{"name": "...", "tag": "...", "logic": "...", "strategy": "..."}],\n'
        '  "potential_stocks": [{"name": "...", "symbol": "6位代码", "tier": "短线情绪.../机构趋势中军", "logic": "...", "technical_analysis": "量价、换手与形态技术分析(40-90字)", "trend_prob": {"up": 50, "sideways": 30, "down": 20}, "trend_note": "未来3-5日走势推演条件(20-45字)"}],\n'
        '  "watchlist_comments": [{"symbol": "6位代码", "name": "...", "status_tag": "4-10字客观技术状态标签", "support_level": 0.0, "resistance_level": 0.0, "technical_analysis": "综合均线、量价、区间分位与主力资金的技术分析(80-150字)", "trend_prob": {"up": 50, "sideways": 30, "down": 20}, "trend_note": "未来3-5日走势概率依据与演变条件(25-55字)"}],\n'
        '  "tomorrow_events": ["次日重点观察维度或关键事件（3-5条）"]\n'
        "}"
    )
    user_prompt = f"请为 {date_iso} 生成完整复盘 JSON，精确数据如下：\n{json.dumps(context_payload, ensure_ascii=False, separators=(',', ':'))}"
    return system_prompt, user_prompt


def _calc_rule_potential_tech_and_prob(
    cand: dict[str, Any],
    is_emotion: bool,
) -> tuple[str, dict[str, int], str]:
    """为候选潜力股生成客观技术分析与未来 3-5 日预期走势概率。"""
    pct = float(cand.get("pct_chg") or 0.0)
    amt = float(cand.get("amount_yi") or 0.0)
    tr = cand.get("turnover_rate")
    mv = cand.get("total_mv_yi")
    tag = str(cand.get("tag") or "").strip()

    tr_txt = f"、换手 {tr}%" if tr is not None else ""
    mv_txt = f"、总市值 {mv} 亿" if mv is not None else ""
    tag_txt = f"（{tag}）" if tag else ""

    if is_emotion:
        tech = (
            f"短线情绪高标{tag_txt}，当日涨幅 {pct:+.2f}%、成交 {amt:.2f} 亿元{tr_txt}，"
            "量价放量换手活跃，属于短线动量领涨形态。"
        )
        if tr is not None and float(tr) >= 22.0:
            prob = {"up": 45, "sideways": 30, "down": 25}
            note = "高位高换手下分歧概率抬升，次日若能放量承接则有望延续冲高，否则易转震荡回踩。"
        else:
            prob = {"up": 52, "sideways": 28, "down": 20}
            note = "短线动量占优且筹码换手适中，若早盘承接有力则延续强势，断板则步入横盘整固。"
    else:
        tech = (
            f"大盘趋势中军，当日涨跌 {pct:+.2f}%、成交 {amt:.2f} 亿元{tr_txt}{mv_txt}，"
            "量能充沛且大资金承接稳定，呈现中线趋势推升结构。"
        )
        if pct >= 6.0:
            prob = {"up": 48, "sideways": 34, "down": 18}
            note = "单日脉冲放量明显，短期或围绕当日实体中轴震荡消化后延续趋势。"
        else:
            prob = {"up": 54, "sideways": 31, "down": 15}
            note = "量价配合稳健，若成交额维持当前水平有望沿短期均线震荡上行。"
    return tech, prob, note


def _generate_rule_full_analysis(date_iso: str, data_obj: dict[str, Any], now_str: str) -> dict[str, Any]:
    """内置全市场量化规则兜底引擎：在无可用 LLM 时生成完整且数值精确的复盘结构"""
    mb = data_obj.get("market_breadth") or {}
    sent = data_obj.get("sentiment") or {}
    indices = data_obj.get("indices") or []
    concepts_top = data_obj.get("concepts_top10") or []
    concepts_bot = data_obj.get("concepts_bottom5") or []
    mf_top = data_obj.get("moneyflow_top5") or []
    mf_bot = data_obj.get("moneyflow_bottom5") or []
    mtd_top = data_obj.get("concepts_mtd_top15") or []

    amt = mb.get("total_amount_yi") or 0
    diff = mb.get("amount_diff_yi")
    med = mb.get("median_pct_chg")
    up_cnt = mb.get("up_count") or 0
    down_cnt = mb.get("down_count") or 0
    seal = sent.get("seal_rate_pct") or 0
    max_h = sent.get("max_board_height") or 0

    diff_txt = f"放量 {diff:+.0f} 亿" if (diff is not None and diff >= 0) else (f"缩量 {diff:.0f} 亿" if diff is not None else "平量")
    lead_theme = concepts_top[0]["name"] if concepts_top else "主线轮动"
    headline = f"全A成交 {amt:.0f} 亿（{diff_txt}），中位数 {med if med is not None else '-'}%（{up_cnt}涨/{down_cnt}跌），{lead_theme}领涨"
    phase = "放量普涨" if (med or 0) > 1.0 else ("冰点分化" if (med or 0) < -1.0 else "存量轮动 · 结构分化")

    major_news = []
    if mf_top:
        names = "、".join(f"{x.get('name')}({x.get('net_amount_yi')}亿)" for x in mf_top[:3])
        major_news.append({
            "category": "资金风向",
            "impact": "偏利好",
            "title": f"主力资金净流入聚焦 {mf_top[0].get('name')}",
            "summary": f"今日概念主力净流入前三为：{names}，资金向高景气主线集中。",
            "market_impact": "关注领涨方向持续性与次日早盘资金承接力度。",
        })
    if concepts_top:
        names = "、".join(f"{x.get('name')}({x.get('pct_change')}%)" for x in concepts_top[:3])
        major_news.append({
            "category": "板块催化",
            "impact": "重点关注",
            "title": f"今日领涨概念：{concepts_top[0].get('name')}领跑",
            "summary": f"涨幅居前概念包括 {names}，高标最高 {max_h} 板，封板率 {seal:.1f}%。",
            "market_impact": "短线围绕前排核心与主线容量中军观察，回避后排无量跟风。",
        })
    if concepts_bot or mf_bot:
        bot_names = "、".join(f"{x.get('name')}({x.get('pct_change')}%)" for x in concepts_bot[:3])
        major_news.append({
            "category": "分化警惕",
            "impact": "分化警惕",
            "title": "领跌与资金兑现方向回撤居前",
            "summary": f"今日调整居前概念：{bot_names or '-'}；主力净流出前排：{mf_bot[0].get('name') if mf_bot else '-'}。",
            "market_impact": "切忌逆势抄底退潮方向，控制回撤为主。",
        })
    if (data_obj.get("data_quality") or {}).get("warnings"):
        major_news.append({
            "category": "数据提示",
            "impact": "重点关注",
            "title": "部分数据接口存在降级告警",
            "summary": "；".join((data_obj.get("data_quality") or {}).get("warnings") or []),
            "market_impact": "相关衍生指标请结合原始行情交叉核对。",
        })

    idx_map = {str(x.get("name")): x for x in indices}
    index_forecasts = []
    for nm in CORE_INDEX_NAMES:
        x = idx_map.get(nm) or {}
        close = x.get("close")
        pct = x.get("pct_chg")
        ma5 = x.get("ma5")
        ma20 = x.get("ma20")
        if close is not None and ma20 is not None:
            stance = "多头偏强" if close >= ma20 and (pct or 0) >= 0 else ("回踩整固" if close >= ma20 else "偏弱筑底")
            pct_txt = f"{float(pct):+.2f}%" if pct is not None else "-"
            cmt = f"收报 {close} 点（{pct_txt}），MA5={ma5} / MA20={ma20}，短期围绕 MA20 观察量价支撑与突破情况。"
        else:
            stance = "震荡观察"
            cmt = "暂无完整指数均线数据，继续跟踪量能变化。"
        index_forecasts.append({"name": nm, "stance": stance, "comment": cmt})

    monthly_top3_themes = []
    for i, t in enumerate((mtd_top or concepts_top)[:3], 1):
        monthly_top3_themes.append({
            "name": t.get("name") or f"主线{i}",
            "tag": f"本月累计 {t.get('mtd_pct', t.get('cum_pct', t.get('pct_change', '-')))}%",
            "logic": f"本月/当日表现居前（今日领涨股：{t.get('today_leading') or t.get('today_leading_name') or t.get('leading') or '-'}）。",
            "strategy": "聚焦核心前排与大资金容量中军，回踩均线低吸不追高。",
        })

    cands = []
    for c in (data_obj.get("emotion_candidates") or [])[:2]:
        tech, prob, note = _calc_rule_potential_tech_and_prob(c, is_emotion=True)
        cands.append({
            **c,
            "tier": "短线情绪高弹性标",
            "logic": f"涨幅 {c.get('pct_chg')}%，成交 {c.get('amount_yi')} 亿，活跃度居前。",
            "technical_analysis": tech,
            "trend_prob": prob,
            "trend_note": note,
        })
    for c in (data_obj.get("trend_candidates") or [])[:3]:
        tech, prob, note = _calc_rule_potential_tech_and_prob(c, is_emotion=False)
        cands.append({
            **c,
            "tier": "机构趋势中军",
            "logic": f"成交 {c.get('amount_yi')} 亿，市值 {c.get('total_mv_yi')} 亿，趋势承接较好。",
            "technical_analysis": tech,
            "trend_prob": prob,
            "trend_note": note,
        })

    wl_comments = [
        watchlist_ai._generate_rule_comment(w, data_obj, now_str)
        for w in (data_obj.get("watchlist") or [])
        if w.get("matched") and w.get("close") is not None
    ]

    return {
        "market_headline": headline,
        "sentiment_phase": phase,
        "prev_prediction_review": f"{date_iso} 全市场共 {up_cnt} 家上涨、{down_cnt} 家下跌，中位数 {med}%，封板率 {seal:.1f}%。",
        "major_news": major_news,
        "index_forecasts": index_forecasts,
        "monthly_top3_themes": monthly_top3_themes,
        "potential_stocks": cands,
        "watchlist_comments": wl_comments,
        "tomorrow_events": [
            "观察两市成交额能否维持或放量，检验主线持续性。",
            "跟踪自选股关键支撑/压力位与止盈止损预警状态。",
        ],
        "ai_engine": "内置量化规则引擎（兜底）",
        "ai_updated_at": now_str,
    }


def _normalize_full_analysis(
    raw: Any,
    data_obj: dict[str, Any],
    engine_label: str,
    now_str: str,
    fallback: dict[str, Any],
) -> dict[str, Any]:
    obj = raw if isinstance(raw, dict) else {}

    # 1. 候选池精确数值回填（防止 LLM 篡改行情数值）
    cand_map: dict[str, tuple[dict[str, Any], bool]] = {}
    for c in (data_obj.get("emotion_candidates") or []):
        sym = str(c.get("symbol") or "").strip()
        if sym and sym not in cand_map:
            cand_map[sym] = (c, True)
    for c in (data_obj.get("trend_candidates") or []):
        sym = str(c.get("symbol") or "").strip()
        if sym and sym not in cand_map:
            cand_map[sym] = (c, False)

    norm_picks: list[dict[str, Any]] = []
    seen_picks: set[str] = set()
    for p in (obj.get("potential_stocks") or []):
        if not isinstance(p, dict):
            continue
        sym = str(p.get("symbol") or "").strip()
        pair = cand_map.get(sym)
        if not pair:
            continue
        base, is_emo = pair
        if sym in seen_picks:
            continue
        seen_picks.add(sym)
        fb_tech, fb_prob, fb_note = _calc_rule_potential_tech_and_prob(base, is_emotion=is_emo)
        norm_picks.append({
            "name": base.get("name") or p.get("name"),
            "symbol": sym,
            "ts_code": base.get("ts_code") or p.get("ts_code"),
            "tier": str(p.get("tier") or "核心关注").strip(),
            "close": base.get("close"),
            "pct_chg": base.get("pct_chg"),
            "amount_yi": base.get("amount_yi"),
            "total_mv_yi": base.get("total_mv_yi"),
            "pe_ttm": base.get("pe_ttm"),
            "turnover_rate": base.get("turnover_rate"),
            "logic": str(p.get("logic") or "").strip() or f"成交 {base.get('amount_yi')} 亿，涨幅 {base.get('pct_chg')}%。",
            "technical_analysis": str(p.get("technical_analysis") or "").strip() or fb_tech,
            "trend_prob": watchlist_ai.normalize_trend_prob(p.get("trend_prob"), fb_prob),
            "trend_note": str(p.get("trend_note") or "").strip() or fb_note,
        })
    if len(norm_picks) < 3:
        for fb in fallback.get("potential_stocks") or []:
            sym = str(fb.get("symbol") or "")
            if sym and sym not in seen_picks:
                norm_picks.append(fb)
                seen_picks.add(sym)
            if len(norm_picks) >= 5:
                break

    # 2. 六大指数全覆盖校验
    fb_idx_map = {x["name"]: x for x in (fallback.get("index_forecasts") or []) if isinstance(x, dict)}
    raw_idx_map = {str(x.get("name") or "").strip(): x for x in (obj.get("index_forecasts") or []) if isinstance(x, dict)}
    norm_indices: list[dict[str, Any]] = []
    for nm in CORE_INDEX_NAMES:
        item = raw_idx_map.get(nm)
        fb = fb_idx_map.get(nm, {"name": nm, "stance": "震荡观察", "comment": "-"})
        if item and str(item.get("comment") or "").strip():
            norm_indices.append({
                "name": nm,
                "stance": str(item.get("stance") or fb["stance"]).strip(),
                "comment": str(item.get("comment") or "").strip(),
            })
        else:
            norm_indices.append(fb)

    # 3. 自选股逐只校验补齐
    all_wl = [w for w in (data_obj.get("watchlist") or []) if w.get("matched") and w.get("close") is not None]
    raw_wc_map = {
        str(x.get("symbol") or "").strip(): x
        for x in (obj.get("watchlist_comments") or [])
        if isinstance(x, dict) and x.get("symbol")
    }
    fb_wc_map = {x["symbol"]: x for x in (fallback.get("watchlist_comments") or [])}
    norm_wc = [
        watchlist_ai._normalize_comment(raw_wc_map.get(str(w["symbol"])), w, engine_label, now_str, fb_wc_map[str(w["symbol"])])
        for w in all_wl
    ]

    major_news = [x for x in (obj.get("major_news") or []) if isinstance(x, dict) and x.get("title")] or fallback["major_news"]
    themes = [x for x in (obj.get("monthly_top3_themes") or []) if isinstance(x, dict) and x.get("name")] or fallback["monthly_top3_themes"]
    events = [str(x).strip() for x in (obj.get("tomorrow_events") or []) if str(x).strip()] or fallback["tomorrow_events"]

    core_keys = (
        "market_headline",
        "sentiment_phase",
        "prev_prediction_review",
        "major_news",
        "index_forecasts",
        "monthly_top3_themes",
        "potential_stocks",
        "watchlist_comments",
        "tomorrow_events",
    )
    has_recognized_content = any(bool(obj.get(k)) for k in core_keys)

    return {
        "market_headline": str(obj.get("market_headline") or "").strip() or fallback["market_headline"],
        "sentiment_phase": str(obj.get("sentiment_phase") or "").strip() or fallback["sentiment_phase"],
        "prev_prediction_review": str(obj.get("prev_prediction_review") or "").strip() or fallback["prev_prediction_review"],
        "major_news": major_news,
        "index_forecasts": norm_indices,
        "monthly_top3_themes": themes[:3],
        "potential_stocks": norm_picks[:5],
        "watchlist_comments": norm_wc,
        "tomorrow_events": events,
        "ai_engine": engine_label if has_recognized_content else fallback["ai_engine"],
        "ai_updated_at": now_str,
    }


def generate_full_review(
    date_iso: str,
    provider_override: str | None = None,
    rerender: bool = True,
) -> dict[str, Any]:
    """为指定交易日生成全市场 + 自选股一体化 AI 复盘并落盘 _analysis.json"""
    data_path = DATA_DIR / f"{date_iso}.json"
    if not data_path.exists():
        raise FileNotFoundError(f"未找到 {date_iso} 的行情数据文件 ({data_path})，请先拉取该日数据。")

    data_obj = _read_json_safe(data_path)
    if data_obj.get("is_trading_day") is False:
        return {"ok": True, "skipped": True, "reason": "非交易日/休市", "date_iso": date_iso}

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cfg = watchlist_ai.load_ai_config()
    fallback = _generate_rule_full_analysis(date_iso, data_obj, now_str)

    prev_ana = _find_prev_analysis(date_iso)
    flash_news = _fetch_today_flash_news(date_iso)
    sys_prompt, usr_prompt = _build_full_review_prompts(date_iso, data_obj, prev_ana, flash_news)

    full_timeout = cfg.get("full_review_timeout_sec") or cfg.get("timeout_sec") or 45
    parsed, used_engine, fallback_reason = watchlist_ai.call_configured_llm(
        sys_prompt,
        usr_prompt,
        provider_override=provider_override,
        timeout_override=int(full_timeout),
    )

    final_analysis = _normalize_full_analysis(parsed, data_obj, used_engine, now_str, fallback)

    ana_path = DATA_DIR / f"{date_iso}_analysis.json"
    with FileRunLock(f"ai_review:{date_iso}"):
        atomic_write_json(ana_path, final_analysis)

    if rerender:
        render_report.render_date(date_iso, rebuild_archive=True)

    return {
        "ok": True,
        "skipped": False,
        "date_iso": date_iso,
        "engine": final_analysis["ai_engine"],
        "fallback_reason": fallback_reason,
        "watchlist_count": len(final_analysis["watchlist_comments"]),
        "picks_count": len(final_analysis["potential_stocks"]),
    }


def normalize_existing_analysis(date_iso: str, rerender: bool = True) -> dict[str, Any]:
    """对已存在的 YYYY-MM-DD_analysis.json 做精确行情回填与 Schema 归一化校验。"""
    data_path = DATA_DIR / f"{date_iso}.json"
    ana_path = DATA_DIR / f"{date_iso}_analysis.json"
    if not data_path.exists():
        raise FileNotFoundError(f"未找到 {date_iso} 的行情数据文件 ({data_path})")
    if not ana_path.exists():
        raise FileNotFoundError(f"未找到 {date_iso} 的分析文件 ({ana_path})")

    data_obj = _read_json_safe(data_path)
    raw_ana = _read_json_safe(ana_path)
    now_str = str(raw_ana.get("ai_updated_at") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    engine_label = str(raw_ana.get("ai_engine") or "外部深度复盘").strip()
    fallback = _generate_rule_full_analysis(date_iso, data_obj, now_str)
    normalized = _normalize_full_analysis(raw_ana, data_obj, engine_label, now_str, fallback)

    with FileRunLock(f"ai_review_norm:{date_iso}"):
        atomic_write_json(ana_path, normalized)

    if rerender:
        render_report.render_date(date_iso, rebuild_archive=True)

    return {
        "ok": True,
        "date_iso": date_iso,
        "engine": normalized["ai_engine"],
        "watchlist_count": len(normalized["watchlist_comments"]),
        "picks_count": len(normalized["potential_stocks"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="统一云端/本地 LLM 复盘入口（全市场 + 自选股）")
    parser.add_argument("--date", required=True, help="目标日期 YYYY-MM-DD")
    parser.add_argument(
        "--mode",
        default="full",
        choices=["full", "watchlist", "normalize"],
        help="full=全市场+自选股，watchlist=仅自选股，normalize=校验并归一化已有分析文件",
    )
    parser.add_argument("--symbols", default="", help="mode=watchlist 时可选指定逗号分隔代码")
    parser.add_argument("--provider", default="", help="可选：auto|gemini|openai|ollama|rule")
    parser.add_argument("--no-render", action="store_true", help="写盘后不自动重新渲染报告")
    args = parser.parse_args()

    date_iso = args.date.strip()
    if len(date_iso) == 8 and date_iso.isdigit():
        date_iso = f"{date_iso[:4]}-{date_iso[4:6]}-{date_iso[6:8]}"

    if args.mode == "watchlist":
        syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None
        res = watchlist_ai.generate_watchlist_comments(
            date_iso=date_iso,
            symbols=syms,
            provider_override=args.provider or None,
            rerender=not args.no_render,
        )
        print(f"OK: watchlist_ai {date_iso} | engine={res['engine']} | count={res['count']}")
    elif args.mode == "normalize":
        res = normalize_existing_analysis(date_iso=date_iso, rerender=not args.no_render)
        print(
            f"OK: normalize {date_iso} | engine={res['engine']} | "
            f"picks={res['picks_count']} | watchlist={res['watchlist_count']}"
        )
    else:
        res = generate_full_review(
            date_iso=date_iso,
            provider_override=args.provider or None,
            rerender=not args.no_render,
        )
        if res.get("skipped"):
            print(f"SKIP: {date_iso} ({res.get('reason')})")
        else:
            print(
                f"OK: ai_review {date_iso} | engine={res['engine']} | "
                f"picks={res['picks_count']} | watchlist={res['watchlist_count']}"
            )
    if res.get("fallback_reason"):
        print(f"INFO: fallback_reason={res['fallback_reason']}")


if __name__ == "__main__":
    main()
