from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Tuple

import httpx


SINA_NEWS_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}

# Domain lexicon for fast zero-latency A-share news sentiment & sector tagging
BULL_STRONG_KW = (
    "降准", "降息", "LPR下调", "超预期", "重大利好", "回购", "增持", "净买入",
    "业绩大增", "净利同比增", "扭亏为盈", "突破", "政策支持", "补贴", "大基金",
    "放量拉升", "涨停潮", "历史新高", "签大单", "中标", "获批",
)
BULL_KW = (
    "拉升", "涨停", "走强", "翻红", "反弹", "增长", "回暖", "创新高", "净流入",
    "景气", "上调", "扩张", "利好", "加速", "签约", "合作", "扩产", "复苏",
)
BEAR_STRONG_KW = (
    "立案调查", "违规", "ST", "退市", "暴雷", "大幅预亏", "业绩下滑", "减持",
    "加征关税", "制裁", "禁令", "监管函", "警示函", "跳水", "跌停潮", "断崖",
    "违约", "破产", "大幅流出", "流动性危机",
)
BEAR_KW = (
    "下跌", "走弱", "跳水", "回落", "跌停", "翻绿", "净流出", "下滑", "承压",
    "亏损", "下调", "萎缩", "利空", "推迟", "终止", "问询", "风险提示", "降温",
)
HIGH_IMPORTANCE_KW = (
    "央行", "证监会", "国务院", "发改委", "财政部", "政治局", "美联储", "CPI", "PPI",
    "GDP", "社融", "降准", "降息", "关税", "大基金", "涨停", "跌停", "重磅", "突发",
    "A股", "沪指", "创业板", "科创", "北向", "ETF", "半导体", "算力", "AI", "人工智能",
)

SECTOR_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("AI/算力", ("AI", "人工智能", "算力", "大模型", "GPU", "光模块", "CPO", "液冷")),
    ("半导体/芯片", ("芯片", "半导体", "光刻", "晶圆", "存储", "中芯", "科创")),
    ("新能源/电池", ("新能源", "锂电", "光伏", "储能", "宁德", "风电", "固态电池")),
    ("汽车/智驾", ("汽车", "新能源车", "智驾", "无人驾驶", "比亚迪", "赛力斯", "小米汽车")),
    ("大金融/券商", ("券商", "证券", "银行", "保险", "央行", "降准", "降息", "社融")),
    ("消费/医药", ("白酒", "消费", "乳业", "食品", "医药", "创新药", "医疗", "茅台")),
    ("军工/低空", ("军工", "航空", "低空", "无人机", "航天", "卫星")),
    ("顺周期/资源", ("黄金", "有色", "煤炭", "石油", "化工", "钢铁", "铜")),
    ("宏观/大盘", ("A股", "沪指", "深成指", "创业板", "美联储", "国务院", "证监会", "GDP")),
]


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def rule_analyze_news_item(text: str, tags: List[str]) -> Dict[str, Any]:
    """Fast local financial rule classifier for breaking news (zero latency fallback)."""
    bull_score = 0
    bear_score = 0
    matched_bull: List[str] = []
    matched_bear: List[str] = []

    for kw in BULL_STRONG_KW:
        if kw in text:
            bull_score += 2
            matched_bull.append(kw)
    for kw in BULL_KW:
        if kw in text and kw not in matched_bull:
            bull_score += 1
            matched_bull.append(kw)
    for kw in BEAR_STRONG_KW:
        if kw in text:
            bear_score += 2
            matched_bear.append(kw)
    for kw in BEAR_KW:
        if kw in text and kw not in matched_bear:
            bear_score += 1
            matched_bear.append(kw)

    net = bull_score - bear_score
    if net >= 3:
        sentiment, label = "bull_strong", "重大利多"
    elif net >= 1:
        sentiment, label = "bull", "偏利多"
    elif net <= -3:
        sentiment, label = "bear_strong", "重大利空"
    elif net <= -1:
        sentiment, label = "bear", "偏利空"
    else:
        sentiment, label = "neutral", "中性观察"

    sectors = []
    for sec_name, kws in SECTOR_KEYWORDS:
        if any(k in text for k in kws):
            sectors.append(sec_name)
    if not sectors and tags:
        sectors = [tags[0]]

    is_important = (
        abs(net) >= 2
        or any(k in text for k in HIGH_IMPORTANCE_KW)
        or any(t in ("焦点", "央行", "宏观", "市场") for t in tags)
    )

    if sentiment.startswith("bull"):
        reason = f"触发利多因子（{'、'.join(matched_bull[:3])}），短线对{'、'.join(sectors[:2]) or '相关板块'}偏正面催化"
    elif sentiment.startswith("bear"):
        reason = f"触发利空因子（{'、'.join(matched_bear[:3])}），留意{'、'.join(sectors[:2]) or '相关方向'}情绪承压"
    else:
        reason = "偏中性信息或常规播报，暂未形成明确单边催化，持续跟踪盘面反馈"

    return {
        "sentiment": sentiment,
        "label": label,
        "sectors": sectors[:2],
        "important": is_important,
        "reason": reason,
        "engine": "local_rule",
    }


class BreakingNewsProvider:
    """Fetches real-time 7x24 A-share breaking financial news (Fuyao primary -> Sina fallback)."""

    def __init__(
        self,
        timeout: float = 4.0,
        fuyao_provider: Any = None,
        channel_manager: Any = None,
    ) -> None:
        self.timeout = timeout
        self.fuyao_provider = fuyao_provider
        self.channel_manager = channel_manager
        self._client = httpx.AsyncClient(
            headers=SINA_NEWS_HEADERS,
            timeout=timeout,
            limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
        )
        self._cache: Tuple[float, List[Dict[str, Any]]] = (0.0, [])

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_latest(self, limit: int = 20, important_only: bool = False) -> List[Dict[str, Any]]:
        can_use_fuyao = (
            self.channel_manager.is_primary_available()
            if self.channel_manager is not None
            else (self.fuyao_provider is not None and getattr(self.fuyao_provider, "enabled", False))
        )
        if can_use_fuyao and self.fuyao_provider is not None:
            try:
                return await self.fuyao_provider.fetch_flash_news(limit=limit, important_only=important_only)
            except Exception as exc:
                if self.channel_manager is not None:
                    self.channel_manager.record_primary_failure(exc, action_name="突发快讯")
        now = time.monotonic()
        if now < self._cache[0] and self._cache[1]:
            items = self._cache[1]
        else:
            resp = await self._client.get(
                "https://zhibo.sina.com.cn/api/zhibo/feed",
                params={
                    "page": 1,
                    "page_size": max(limit * 2, 30),
                    "zhibo_id": 152,
                    "tag_id": 0,
                    "dire": "f",
                    "dpc": 1,
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            raw_list = resp.json().get("result", {}).get("data", {}).get("feed", {}).get("list", [])
            parsed: List[Dict[str, Any]] = []
            for row in raw_list:
                text = _strip_html(row.get("rich_text", ""))
                if not text:
                    continue
                tags = [str(t.get("name", "")) for t in (row.get("tag") or []) if t.get("name")]
                # Extract bracket title if present
                m = re.match(r"^【([^】]{2,50})】(.*)$", text)
                title = m.group(1) if m else text[:36] + ("..." if len(text) > 36 else "")
                body = m.group(2).strip() if m else text
                analysis = rule_analyze_news_item(text, tags)
                if row.get("top_value") and int(row.get("top_value") or 0) > 0:
                    analysis["important"] = True
                parsed.append(
                    {
                        "id": str(row.get("id", "")),
                        "time": str(row.get("create_time", ""))[-8:],
                        "full_time": str(row.get("create_time", "")),
                        "title": title,
                        "content": body or text,
                        "raw_text": text,
                        "tags": tags[:3],
                        "ai": analysis,
                    }
                )
            self._cache = (now + 45.0, parsed)
            items = parsed

        if important_only:
            filtered = [x for x in items if x["ai"]["important"]]
            return filtered[:limit]
        return items[:limit]
