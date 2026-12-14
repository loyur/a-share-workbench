from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Any, Dict, List

import httpx


def _extract_json_block(text: str) -> Any:
    """Extract first valid JSON object/array from LLM response text."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if not m:
        raise ValueError("No JSON found in LLM output")
    return json.loads(m.group(1))


class LocalAIEngine:
    """
    Hybrid local AI decision engine for A-share intraday workbench:
      - Primary: Local Ollama (or OpenAI-compatible local server) when running
      - Fallback: Built-in zero-latency A-share quantitative & rule advisor
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "",
        enabled: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.enabled = enabled
        self.ollama_online = False
        self.available_models: List[str] = []
        self.last_probe_at: str | None = None
        self.last_error: str | None = None
        self.advice_history: List[Dict[str, Any]] = []
        self._news_ai_cache: Dict[str, Dict[str, Any]] = {}
        self._client = httpx.AsyncClient(timeout=22.0)

    async def close(self) -> None:
        await self._client.aclose()

    def get_status(self) -> Dict[str, Any]:
        active_engine = (
            f"Ollama ({self.model})"
            if (self.enabled and self.ollama_online and self.model)
            else "内置极速金融研判引擎（本地免模型兜底）"
        )
        return {
            "enabled": self.enabled,
            "base_url": self.base_url,
            "model": self.model,
            "ollama_online": self.ollama_online,
            "available_models": self.available_models,
            "active_engine": active_engine,
            "last_probe_at": self.last_probe_at,
            "last_error": self.last_error,
        }

    async def probe(self) -> Dict[str, Any]:
        """Detect local Ollama or OpenAI-compatible server & installed models."""
        self.last_probe_at = datetime.now().strftime("%H:%M:%S")
        try:
            # Try Ollama /api/tags first
            resp = await self._client.get(f"{self.base_url}/api/tags", timeout=2.5)
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
                self.ollama_online = True
                self.available_models = models
                if not self.model and models:
                    self.model = models[0]
                self.last_error = None
                return self.get_status()
        except Exception as exc:
            self.last_error = str(exc)[:120]

        try:
            # Try OpenAI-compatible /v1/models (LM Studio / vLLM / llama.cpp)
            resp2 = await self._client.get(f"{self.base_url}/v1/models", timeout=2.5)
            if resp2.status_code == 200:
                models = [m.get("id", "") for m in resp2.json().get("data", []) if m.get("id")]
                self.ollama_online = True
                self.available_models = models
                if not self.model and models:
                    self.model = models[0]
                self.last_error = None
                return self.get_status()
        except Exception:
            pass

        self.ollama_online = False
        self.available_models = []
        return self.get_status()

    async def update_config(self, base_url: str | None = None, model: str | None = None, enabled: bool | None = None) -> Dict[str, Any]:
        if base_url is not None and base_url.strip():
            self.base_url = base_url.strip().rstrip("/")
        if model is not None:
            self.model = model.strip()
        if enabled is not None:
            self.enabled = bool(enabled)
        return await self.probe()

    async def _call_local_llm(self, system_prompt: str, user_prompt: str) -> str:
        # Prefer Ollama native /api/chat
        try:
            resp = await self._client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "options": {"temperature": 0.2, "num_predict": 420},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=20.0,
            )
            if resp.status_code == 200:
                return resp.json().get("message", {}).get("content", "")
        except Exception:
            pass

        # Fallback to OpenAI-compatible /v1/chat/completions
        resp2 = await self._client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": self.model,
                "temperature": 0.2,
                "max_tokens": 420,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=20.0,
        )
        resp2.raise_for_status()
        return resp2.json()["choices"][0]["message"]["content"]

    def _rule_direction_advice(self, snapshot: Dict[str, Any], news_items: List[Dict[str, Any]]) -> Dict[str, Any]:
        analysis = snapshot.get("analysis", {})
        score = float(analysis.get("score", 50.0))
        forecast = snapshot.get("turnover_forecast", {})
        vs_yest = forecast.get("vs_yesterday_pct")
        flow_sum = snapshot.get("flow", {}).get("summary", {})
        main_yi = float(flow_sum.get("main", 0.0)) / 1e8
        recent15_yi = float(flow_sum.get("recent_15m_delta", 0.0)) / 1e8
        etfs = snapshot.get("top_etfs", [])
        etf_net_yi = sum(float(e.get("net_subscription", 0.0)) for e in etfs) / 1e8
        top_in = [s["name"] for s in snapshot.get("sectors", {}).get("industry", {}).get("inflow", [])[:3]]
        top_out = [s["name"] for s in snapshot.get("sectors", {}).get("industry", {}).get("outflow", [])[:2]]

        imp_news = [n for n in news_items if n.get("ai", {}).get("important")][:5]
        bull_news = sum(1 for n in imp_news if str(n.get("ai", {}).get("sentiment", "")).startswith("bull"))
        bear_news = sum(1 for n in imp_news if str(n.get("ai", {}).get("sentiment", "")).startswith("bear"))

        # Composite bias
        vol_bonus = 6 if (vs_yest is not None and vs_yest >= 10) else (-6 if (vs_yest is not None and vs_yest <= -10) else 0)
        etf_bonus = 4 if etf_net_yi >= 3 else (-4 if etf_net_yi <= -3 else 0)
        news_bonus = (bull_news - bear_news) * 3
        adj_score = max(0.0, min(100.0, score + vol_bonus * 0.5 + etf_bonus * 0.5 + news_bonus))

        if adj_score >= 72:
            stance, stance_type = "偏多进攻（顺势跟随主线）", "bull"
            confidence = min(92, int(68 + (adj_score - 70) * 0.8))
        elif adj_score >= 58:
            stance, stance_type = "温和偏多（回踩低吸为主）", "bull"
            confidence = int(60 + (adj_score - 55))
        elif adj_score >= 44:
            stance, stance_type = "震荡拉锯（控仓高抛低吸）", "neutral"
            confidence = 58
        elif adj_score >= 30:
            stance, stance_type = "偏空防御（逢高减仓观望）", "bear"
            confidence = int(62 + (44 - adj_score))
        else:
            stance, stance_type = "弱势避险（严格控仓等企稳）", "bear"
            confidence = min(90, int(70 + (30 - adj_score) * 0.8))

        vol_desc = forecast.get("label", "量能平稳")
        etf_desc = f"五大宽基ETF估算净申购 {etf_net_yi:+.1f}亿"
        summary = (
            f"多空分 {score:.1f}，{vol_desc}，两市主力 {main_yi:+.1f}亿"
            f"（近15分 {recent15_yi:+.1f}亿），{etf_desc}。"
            f"突发重要快讯利多{bull_news}条/利空{bear_news}条，综合倾向【{stance}】。"
        )
        focus = f"优先跟踪主力净流入主线：{'、'.join(top_in) or '核心宽基权重'}；风格偏向{analysis.get('style', {}).get('label', '均衡')}。"
        risk = (
            f"规避资金撤离方向（{'、'.join(top_out) or '弱势板块'}）"
            + ("，短线涨幅偏大忌盲目追高。" if adj_score >= 72 else "，留意午后量能能否持续承接。")
        )

        return {
            "time": datetime.now().strftime("%H:%M:%S"),
            "stance": stance,
            "stance_type": stance_type,
            "confidence": confidence,
            "summary": summary,
            "focus": focus,
            "risk": risk,
            "engine": "内置极速金融研判引擎",
        }

    async def generate_direction_advice(
        self,
        snapshot: Dict[str, Any],
        news_items: List[Dict[str, Any]],
        force_record: bool = True,
    ) -> Dict[str, Any]:
        # Re-probe quietly if not yet probed
        if self.enabled and self.last_probe_at is None:
            await self.probe()

        advice: Dict[str, Any] | None = None
        if self.enabled and self.ollama_online and self.model:
            try:
                analysis = snapshot.get("analysis", {})
                forecast = snapshot.get("turnover_forecast", {})
                flow = snapshot.get("flow", {}).get("summary", {})
                etf_brief = ", ".join(
                    f"{e.get('category')}({e.get('pct'):+.1f}%,净申购{e.get('net_subscription',0)/1e8:+.1f}亿)"
                    for e in snapshot.get("top_etfs", [])
                )
                top_in = ", ".join(s["name"] for s in snapshot.get("sectors", {}).get("industry", {}).get("inflow", [])[:4])
                top_out = ", ".join(s["name"] for s in snapshot.get("sectors", {}).get("industry", {}).get("outflow", [])[:3])
                news_brief = "\n".join(
                    f"- [{n['time']}] {n['title']} ({n['ai']['label']})"
                    for n in [x for x in news_items if x["ai"]["important"]][:5]
                )
                sys_prompt = (
                    "你是专业A股盘中量化交易员。根据实时盘面与突发新闻，给出简洁客观的5分钟方向建议。"
                    "只输出严格JSON，字段：stance(简短方向如偏多进攻/震荡观望/偏空防御), "
                    "stance_type(bull/neutral/bear), confidence(50-95整数), "
                    "summary(60字内核心判断), focus(40字内关注方向), risk(40字内风险提示)。"
                )
                user_prompt = (
                    f"时间:{snapshot.get('timestamp')} | 状态:{snapshot.get('session',{}).get('label')}\n"
                    f"多空分:{analysis.get('score')}({analysis.get('regime')}) | 风格:{analysis.get('style',{}).get('label')}\n"
                    f"广度:涨{snapshot.get('breadth',{}).get('up')}/跌{snapshot.get('breadth',{}).get('down')} | 量能:{forecast.get('label')}\n"
                    f"两市主力:{flow.get('main',0)/1e8:+.1f}亿(近15分{flow.get('recent_15m_delta',0)/1e8:+.1f}亿)\n"
                    f"五大宽基ETF:{etf_brief}\n"
                    f"主力流入行业:{top_in} | 流出行业:{top_out}\n"
                    f"最新重要快讯:\n{news_brief or '无'}"
                )
                raw = await self._call_local_llm(sys_prompt, user_prompt)
                parsed = _extract_json_block(raw)
                advice = {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "stance": str(parsed.get("stance", "震荡观望")),
                    "stance_type": str(parsed.get("stance_type", "neutral")),
                    "confidence": int(parsed.get("confidence", 70)),
                    "summary": str(parsed.get("summary", "")),
                    "focus": str(parsed.get("focus", "")),
                    "risk": str(parsed.get("risk", "")),
                    "engine": f"Ollama ({self.model})",
                }
            except Exception as exc:
                self.last_error = f"LLM研判回退: {str(exc)[:100]}"
                advice = None

        if advice is None:
            advice = self._rule_direction_advice(snapshot, news_items)

        if force_record:
            self.advice_history.insert(0, advice)
            del self.advice_history[12:]
        return advice

    async def enrich_news_with_llm(self, news_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """When local Ollama is online, refine sentiment/reason for uncached important breaking news."""
        if not (self.enabled and self.ollama_online and self.model):
            return news_items

        to_eval = [
            n for n in news_items
            if n.get("ai", {}).get("important") and n["id"] not in self._news_ai_cache
        ][:5]

        if to_eval:
            try:
                sys_prompt = (
                    "你是A股财经快讯分析师。对以下每条突发新闻判断对A股的利多/利空影响。"
                    "只输出JSON数组，每项包含: id, sentiment(bull_strong/bull/neutral/bear/bear_strong), "
                    "label(重大利多/偏利多/中性观察/偏利空/重大利空), sectors(最多2个板块名数组), reason(25字内理由)。"
                )
                payload_text = "\n".join(f"id={n['id']} | {n['raw_text'][:140]}" for n in to_eval)
                raw = await self._call_local_llm(sys_prompt, payload_text)
                arr = _extract_json_block(raw)
                if isinstance(arr, list):
                    for item in arr:
                        nid = str(item.get("id", ""))
                        if nid:
                            self._news_ai_cache[nid] = {
                                "sentiment": str(item.get("sentiment", "neutral")),
                                "label": str(item.get("label", "中性观察")),
                                "sectors": item.get("sectors", [])[:2] if isinstance(item.get("sectors"), list) else [],
                                "important": True,
                                "reason": str(item.get("reason", "")),
                                "engine": f"Ollama ({self.model})",
                            }
                    # Keep cache bounded
                    if len(self._news_ai_cache) > 150:
                        for k in list(self._news_ai_cache.keys())[:50]:
                            self._news_ai_cache.pop(k, None)
            except Exception:
                pass

        for n in news_items:
            cached = self._news_ai_cache.get(n["id"])
            if cached:
                n["ai"] = cached
        return news_items
