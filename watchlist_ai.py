#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股复盘工作台 - 自选股多引擎 AI 点评模块
支持：
  1. 云端 Gemini API（google generativelanguage）
  2. 云端 OpenAI 兼容接口（OpenAI / DeepSeek / Qwen / 中转站等）
  3. 本地 Ollama / OpenAI-compatible 本地服务
  4. 内置量化规则引擎（零依赖兜底）
支持 CLI 调用与 API 异步/同步调用，并安全合并写入 data/YYYY-MM-DD_analysis.json。
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

from common import BASE_DIR, CONFIG_PATH, DATA_DIR, FileRunLock
import render_report

VALID_PROVIDERS = ("auto", "gemini", "openai", "ollama", "rule")
DEFAULT_TREND_PROB: dict[str, int] = {"up": 35, "sideways": 40, "down": 25}

DEFAULT_AI_CONFIG: dict[str, Any] = {
    "provider": "auto",
    "gemini_api_key": "",
    "gemini_model": "gemini-2.5-flash",
    "gemini_base_url": "https://generativelanguage.googleapis.com",
    "openai_api_key": "",
    "openai_base_url": "https://api.openai.com/v1",
    "openai_model": "gpt-4o-mini",
    "ollama_base_url": "http://127.0.0.1:11434",
    "ollama_model": "",
    "timeout_sec": 45,
}


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _mask_secret(secret: str) -> str:
    s = str(secret or "").strip()
    if not s:
        return ""
    if len(s) > 8:
        return f"{s[:4]}...{s[-4:]}"
    return "已配置"


def load_ai_config() -> dict[str, Any]:
    """读取 config.json 的 ai_review 节并与环境变量合并（config 显式非空优先）"""
    root_cfg = _read_json_safe(CONFIG_PATH)
    raw = root_cfg.get("ai_review")
    ai_cfg = dict(DEFAULT_AI_CONFIG)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is not None and v != "":
                ai_cfg[k] = v

    # 环境变量回退
    if not ai_cfg.get("gemini_api_key"):
        ai_cfg["gemini_api_key"] = os.environ.get("GEMINI_API_KEY", "").strip()
    if not ai_cfg.get("openai_api_key"):
        ai_cfg["openai_api_key"] = os.environ.get("OPENAI_API_KEY", "").strip()
    if not (isinstance(raw, dict) and raw.get("openai_base_url")) and os.environ.get("OPENAI_BASE_URL"):
        ai_cfg["openai_base_url"] = os.environ["OPENAI_BASE_URL"].strip()
    if not (isinstance(raw, dict) and raw.get("ollama_base_url")) and os.environ.get("OLLAMA_BASE_URL"):
        ai_cfg["ollama_base_url"] = os.environ["OLLAMA_BASE_URL"].strip()

    prov = str(ai_cfg.get("provider") or "auto").strip().lower()
    ai_cfg["provider"] = prov if prov in VALID_PROVIDERS else "auto"
    try:
        ai_cfg["timeout_sec"] = max(10, min(180, int(ai_cfg.get("timeout_sec") or 45)))
    except Exception:
        ai_cfg["timeout_sec"] = 45
    return ai_cfg


def save_ai_config(patch: dict[str, Any]) -> dict[str, Any]:
    """原子更新 config.json 中的 ai_review 配置段，保留其他配置与未修改的 API Key"""
    with FileRunLock("save_ai_config"):
        root_cfg = _read_json_safe(CONFIG_PATH)
        current = dict(DEFAULT_AI_CONFIG)
        existing_ai = root_cfg.get("ai_review")
        if isinstance(existing_ai, dict):
            current.update(existing_ai)

        if patch.get("clear_gemini_key"):
            current["gemini_api_key"] = ""
        elif patch.get("gemini_api_key") not in (None, ""):
            current["gemini_api_key"] = str(patch["gemini_api_key"]).strip()

        if patch.get("clear_openai_key"):
            current["openai_api_key"] = ""
        elif patch.get("openai_api_key") not in (None, ""):
            current["openai_api_key"] = str(patch["openai_api_key"]).strip()

        for key in (
            "provider",
            "gemini_model",
            "gemini_base_url",
            "openai_base_url",
            "openai_model",
            "ollama_base_url",
            "ollama_model",
            "timeout_sec",
        ):
            if key in patch and patch[key] is not None:
                val = patch[key]
                if key == "provider":
                    p = str(val).strip().lower()
                    current[key] = p if p in VALID_PROVIDERS else "auto"
                elif key == "timeout_sec":
                    try:
                        current[key] = max(10, min(180, int(val)))
                    except Exception:
                        pass
                else:
                    current[key] = str(val).strip()

        root_cfg["ai_review"] = current
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(root_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_PROBE_CACHE.clear()
    return get_ai_engine_status(probe_local=True)


_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT: httpx.Client | None = None
_OLLAMA_CACHE_LOCK = threading.Lock()
_OLLAMA_PROBE_CACHE: dict[str, tuple[float, tuple[bool, list[str], str]]] = {}


def _get_http_client() -> httpx.Client:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None:
        with _HTTP_CLIENT_LOCK:
            if _HTTP_CLIENT is None:
                _HTTP_CLIENT = httpx.Client(
                    timeout=45.0,
                    limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                )
    return _HTTP_CLIENT


def _is_tcp_port_open(base_url: str, timeout: float = 0.15) -> bool:
    try:
        parsed = urllib.parse.urlparse(base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def probe_ollama(base_url: str, timeout: float = 1.2) -> tuple[bool, list[str], str]:
    """探测本地 Ollama (/api/tags) 或 OpenAI-compatible (/v1/models) 服务（含快速端口预检与 30s TTL 缓存）"""
    url = (base_url or "http://127.0.0.1:11434").rstrip("/")
    now = time.monotonic()
    with _OLLAMA_CACHE_LOCK:
        cached = _OLLAMA_PROBE_CACHE.get(url)
        if cached and now < cached[0]:
            return cached[1]

    res: tuple[bool, list[str], str] = (False, [], "")
    if _is_tcp_port_open(url, timeout=0.15):
        client = _get_http_client()
        try:
            r = client.get(f"{url}/api/tags", timeout=timeout)
            if r.status_code == 200:
                models = [str(m.get("name", "")).strip() for m in r.json().get("models", []) if m.get("name")]
                res = (True, models, "ollama")
        except Exception:
            pass
        if not res[0]:
            try:
                r2 = client.get(f"{url}/v1/models", timeout=timeout)
                if r2.status_code == 200:
                    models = [str(m.get("id", "")).strip() for m in r2.json().get("data", []) if m.get("id")]
                    res = (True, models, "openai_local")
            except Exception:
                pass

    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_PROBE_CACHE[url] = (now + 30.0, res)
    return res


def _resolve_active_engine(cfg: dict[str, Any], ollama_online: bool, ollama_models: list[str]) -> str:
    prov = cfg["provider"]
    has_gemini = bool(cfg.get("gemini_api_key"))
    has_openai = bool(cfg.get("openai_api_key"))
    ollama_model = cfg.get("ollama_model") or (ollama_models[0] if ollama_models else "")

    if prov == "rule":
        return "内置量化规则引擎（兜底）"
    if prov == "gemini":
        return f"Gemini ({cfg['gemini_model']})" if has_gemini else "内置量化规则引擎（未配置 Gemini Key）"
    if prov == "openai":
        return f"OpenAI兼容 ({cfg['openai_model']})" if has_openai else "内置量化规则引擎（未配置 OpenAI Key）"
    if prov == "ollama":
        return f"本地模型 ({ollama_model})" if (ollama_online and ollama_model) else "内置量化规则引擎（本地模型离线）"

    # auto
    if has_gemini:
        return f"Gemini ({cfg['gemini_model']})"
    if has_openai:
        return f"OpenAI兼容 ({cfg['openai_model']})"
    if ollama_online and ollama_model:
        return f"本地模型 ({ollama_model})"
    return "内置量化规则引擎（兜底）"


def get_ai_engine_status(probe_local: bool = True) -> dict[str, Any]:
    """返回脱敏的 AI 引擎配置与可用状态（绝不返回明文 API Key）"""
    cfg = load_ai_config()
    ollama_online = False
    ollama_models: list[str] = []
    if probe_local:
        ollama_online, ollama_models, _ = probe_ollama(cfg.get("ollama_base_url", ""))

    gem_key = str(cfg.get("gemini_api_key") or "")
    oai_key = str(cfg.get("openai_api_key") or "")
    return {
        "provider": cfg["provider"],
        "active_engine": _resolve_active_engine(cfg, ollama_online, ollama_models),
        "has_gemini_key": bool(gem_key),
        "gemini_key_masked": _mask_secret(gem_key),
        "gemini_model": cfg.get("gemini_model", "gemini-2.5-flash"),
        "gemini_base_url": cfg.get("gemini_base_url", "https://generativelanguage.googleapis.com"),
        "has_openai_key": bool(oai_key),
        "openai_key_masked": _mask_secret(oai_key),
        "openai_base_url": cfg.get("openai_base_url", "https://api.openai.com/v1"),
        "openai_model": cfg.get("openai_model", "gpt-4o-mini"),
        "ollama_base_url": cfg.get("ollama_base_url", "http://127.0.0.1:11434"),
        "ollama_model": cfg.get("ollama_model", ""),
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "timeout_sec": cfg.get("timeout_sec", 45),
    }


def _extract_json_payload(text: str) -> Any:
    """从模型输出中提取合法 JSON（兼容 <think> 标签和 Markdown 代码围栏）"""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.S | re.I)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.S)
    if not m:
        raise ValueError("模型输出中未找到合法 JSON")
    return json.loads(m.group(1))


def _call_gemini(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    timeout_override: float | None = None,
) -> tuple[str, str]:
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("未配置 Gemini API Key")
    model = str(cfg.get("gemini_model") or "gemini-2.5-flash").strip()
    base = str(cfg.get("gemini_base_url") or "https://generativelanguage.googleapis.com").rstrip("/")
    url = f"{base}/v1beta/models/{model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.25,
            "responseMimeType": "application/json",
        },
    }
    timeout = float(timeout_override or cfg.get("timeout_sec") or 45)
    client = _get_http_client()
    resp = client.post(url, params={"key": api_key}, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini 未返回有效候选内容: {str(data)[:180]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    if not text:
        raise RuntimeError("Gemini 返回文本为空")
    return text, f"Gemini ({model})"


def _call_openai_compat(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    timeout_override: float | None = None,
) -> tuple[str, str]:
    api_key = str(cfg.get("openai_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("未配置 OpenAI 兼容 API Key")
    model = str(cfg.get("openai_model") or "gpt-4o-mini").strip()
    base = str(cfg.get("openai_base_url") or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0.25,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    timeout = float(timeout_override or cfg.get("timeout_sec") or 45)
    client = _get_http_client()
    resp = client.post(url, headers=headers, json=body, timeout=timeout)
    if resp.status_code == 400 and "response_format" in resp.text:
        body.pop("response_format", None)
        resp = client.post(url, headers=headers, json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    text = str(data["choices"][0]["message"]["content"] or "").strip()
    if not text:
        raise RuntimeError("OpenAI 兼容接口返回为空")
    return text, f"OpenAI兼容 ({model})"


def _call_ollama(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    timeout_override: float | None = None,
) -> tuple[str, str]:
    base = str(cfg.get("ollama_base_url") or "http://127.0.0.1:11434").rstrip("/")
    online, models, kind = probe_ollama(base, timeout=1.5)
    if not online:
        raise RuntimeError(f"本地模型服务离线 ({base})")
    model = str(cfg.get("ollama_model") or "").strip() or (models[0] if models else "")
    if not model:
        raise RuntimeError("本地模型服务未发现可用模型")

    timeout = float(timeout_override or cfg.get("timeout_sec") or 45)
    client = _get_http_client()
    if kind == "ollama":
        resp = client.post(
            f"{base}/api/chat",
            json={
                "model": model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.2},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        text = str((resp.json().get("message") or {}).get("content") or "").strip()
    else:
        resp = client.post(
            f"{base}/v1/chat/completions",
            json={
                "model": model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        text = str(resp.json()["choices"][0]["message"]["content"] or "").strip()
    if not text:
        raise RuntimeError("本地模型返回文本为空")
    return text, f"本地模型 ({model})"


def call_configured_llm(
    system_prompt: str,
    user_prompt: str,
    provider_override: str | None = None,
    timeout_override: float | None = None,
) -> tuple[Any | None, str, str | None]:
    """统一调度已配置的云端/本地 LLM 并解析 JSON，失败时返回 (None, 兜底标签, 原因)"""
    cfg = load_ai_config()
    if provider_override and provider_override.strip().lower() in VALID_PROVIDERS:
        cfg["provider"] = provider_override.strip().lower()

    prov = cfg["provider"]
    if prov == "auto":
        order = ["gemini", "openai", "ollama"]
    elif prov == "rule":
        order = []
    else:
        order = [prov]

    fallback_reasons: list[str] = []
    for p in order:
        try:
            if p == "gemini":
                if not cfg.get("gemini_api_key"):
                    if prov == "gemini":
                        fallback_reasons.append("Gemini API Key 未配置")
                    continue
                text, label = _call_gemini(cfg, system_prompt, user_prompt, timeout_override=timeout_override)
            elif p == "openai":
                if not cfg.get("openai_api_key"):
                    if prov == "openai":
                        fallback_reasons.append("OpenAI 兼容 API Key 未配置")
                    continue
                text, label = _call_openai_compat(cfg, system_prompt, user_prompt, timeout_override=timeout_override)
            elif p == "ollama":
                text, label = _call_ollama(cfg, system_prompt, user_prompt, timeout_override=timeout_override)
            else:
                continue

            parsed = _extract_json_payload(text)
            return parsed, label, None
        except Exception as exc:
            fallback_reasons.append(f"{p}: {str(exc)[:140]}")

    reason = "；".join(fallback_reasons) if fallback_reasons else None
    return None, "内置量化规则引擎（兜底）", reason


def _to_float_or_none(val: Any) -> float | None:
    if val in (None, "", "-", "null"):
        return None
    try:
        return round(float(val), 2)
    except Exception:
        return None


def _pick_support_resistance(stock: dict[str, Any]) -> tuple[float | None, float | None]:
    close = _to_float_or_none(stock.get("close"))
    if close is None or close <= 0:
        return None, None

    ma5 = _to_float_or_none(stock.get("ma5"))
    ma10 = _to_float_or_none(stock.get("ma10"))
    ma20 = _to_float_or_none(stock.get("ma20"))
    low_20d = _to_float_or_none(stock.get("low_20d"))
    high_20d = _to_float_or_none(stock.get("high_20d"))
    sl = _to_float_or_none(stock.get("stop_loss_price"))
    tp = _to_float_or_none(stock.get("take_profit_price"))

    supports = [v for v in (ma5, ma10, ma20, low_20d, sl) if v is not None and v <= close * 1.005]
    resistances = [v for v in (ma5, ma10, ma20, high_20d, tp) if v is not None and v >= close * 1.005]

    support = max(supports) if supports else round(close * 0.95, 2)
    resistance = min(resistances) if resistances else round(close * 1.05, 2)
    if support >= close and low_20d and low_20d < close:
        support = low_20d
    return round(support, 2), round(resistance, 2)


def normalize_trend_prob(raw: Any, fallback: dict[str, int] | None = None) -> dict[str, int]:
    """将模型或规则输出的走势概率归一化为严格求和 100 的非负整数 {up, sideways, down}。"""
    fb = dict(fallback or DEFAULT_TREND_PROB)
    if not isinstance(raw, dict):
        return fb

    def _pick(keys: tuple[str, ...]) -> float | None:
        for k in keys:
            if k in raw and raw[k] is not None:
                v = raw[k]
                if isinstance(v, str):
                    v = v.strip().rstrip("%")
                try:
                    return float(v)
                except Exception:
                    continue
        return None

    u = _pick(("up", "rise", "bull"))
    s = _pick(("sideways", "flat", "oscillate", "neutral"))
    d = _pick(("down", "fall", "bear"))
    if u is None or s is None or d is None:
        return fb

    u = max(0.0, u)
    s = max(0.0, s)
    d = max(0.0, d)
    total = u + s + d
    if total <= 0:
        return fb
    if total <= 1.05:
        u *= 100.0
        s *= 100.0
        d *= 100.0
        total = u + s + d

    vals = [u / total * 100.0, s / total * 100.0, d / total * 100.0]
    ints = [int(round(x)) for x in vals]
    diff = 100 - sum(ints)
    if diff != 0:
        idx = max(range(3), key=lambda i: ints[i])
        ints[idx] = max(0, ints[idx] + diff)
        if sum(ints) != 100:
            return fb
    return {"up": ints[0], "sideways": ints[1], "down": ints[2]}


def _calc_rule_trend_prob(
    stock: dict[str, Any],
    market_ctx: dict[str, Any],
    support: float | None,
    resistance: float | None,
) -> tuple[dict[str, int], str]:
    """基于量价、均线、分位与资金流向计算未来 3-5 日走势概率及客观技术推演条件。"""
    close = _to_float_or_none(stock.get("close"))
    pct_chg = _to_float_or_none(stock.get("pct_chg")) or 0.0
    vol_ratio = _to_float_or_none(stock.get("volume_ratio"))
    ma5 = _to_float_or_none(stock.get("ma5"))
    ma10 = _to_float_or_none(stock.get("ma10"))
    ma20 = _to_float_or_none(stock.get("ma20"))
    ma_align = str(stock.get("ma_alignment") or "")
    pos_20d = _to_float_or_none(stock.get("pos_20d_pct"))
    alpha = _to_float_or_none(stock.get("alpha_vs_median_pct"))
    if alpha is None:
        med = _to_float_or_none((market_ctx.get("market_breadth") or {}).get("median_pct_chg"))
        if med is not None:
            alpha = round(pct_chg - med, 2)
    mf_wan = _to_float_or_none(stock.get("main_net_flow_wan"))
    mf_5d = _to_float_or_none(stock.get("main_net_flow_5d_wan"))
    bias_ma5 = _to_float_or_none(stock.get("bias_ma5_pct"))
    if bias_ma5 is None and close is not None and ma5 and ma5 > 0:
        bias_ma5 = round((close / ma5 - 1.0) * 100.0, 2)

    score = 0.0
    if "多头" in ma_align:
        score += 2.2
    elif "空头" in ma_align:
        score -= 2.2
    elif close is not None and ma20 is not None:
        score += 0.8 if close >= ma20 else -0.8

    if close is not None and ma5 is not None:
        score += 0.7 if close >= ma5 else -0.7
    if close is not None and ma10 is not None:
        score += 0.5 if close >= ma10 else -0.5

    if pct_chg >= 5.0:
        score += 1.0
    elif pct_chg >= 1.5:
        score += 0.6
    elif pct_chg <= -5.0:
        score -= 1.2
    elif pct_chg <= -1.5:
        score -= 0.6

    if alpha is not None:
        score += 0.8 if alpha >= 1.5 else (-0.8 if alpha <= -1.5 else 0.0)
    if mf_wan is not None:
        score += 0.8 if mf_wan > 200 else (-0.8 if mf_wan < -200 else 0.0)
    if mf_5d is not None:
        score += 0.6 if mf_5d > 500 else (-0.6 if mf_5d < -500 else 0.0)
    if vol_ratio is not None and vol_ratio >= 1.4 and pct_chg > 0:
        score += 0.5
    if pos_20d is not None and pos_20d >= 90 and bias_ma5 is not None and bias_ma5 >= 8.0:
        score -= 0.7  # 短线偏离均线过大，均值回归震荡/回踩概率抬升

    # 将 score 映射至合理概率区间（避免极端 0/100）
    score = max(-5.0, min(5.0, score))
    up = int(round(36 + score * 5.2))
    down = int(round(26 - score * 4.0))
    up = max(12, min(70, up))
    down = max(10, min(65, down))
    if up + down > 88:
        scale = 88.0 / (up + down)
        up = int(round(up * scale))
        down = int(round(down * scale))
    sideways = 100 - up - down
    prob = {"up": up, "sideways": sideways, "down": down}

    sup_txt = f"{support:.2f}" if support is not None else "近期低点"
    res_txt = f"{resistance:.2f}" if resistance is not None else "前高"
    if up >= down + 12:
        note = f"均线与动量偏多，若放量突破 {res_txt} 元有望延续上行；回踩 {sup_txt} 元不破则维持强势震荡。"
    elif down >= up + 10:
        note = f"均线结构偏弱，反抽若受阻于 {res_txt} 元仍存惯性下探压力；失守 {sup_txt} 元则弱势延续。"
    else:
        note = f"多空力量暂趋均衡，大概率围绕 {sup_txt}-{res_txt} 元区间震荡消化，放量方向决定后续波段。"
    return prob, note


def _generate_rule_comment(stock: dict[str, Any], market_ctx: dict[str, Any], now_str: str) -> dict[str, Any]:
    """内置量化规则兜底引擎：基于量价、均线、区间分位与资金流生成客观技术分析与走势概率"""
    symbol = str(stock.get("symbol") or "")
    name = str(stock.get("name") or symbol)
    close = _to_float_or_none(stock.get("close"))
    pct_chg = _to_float_or_none(stock.get("pct_chg")) or 0.0
    pct_5d = _to_float_or_none(stock.get("pct_5d"))
    mtd_pct = _to_float_or_none(stock.get("mtd_pct"))
    amount_yi = _to_float_or_none(stock.get("amount_yi"))
    vol_ratio = _to_float_or_none(stock.get("volume_ratio"))
    turnover = _to_float_or_none(stock.get("turnover_rate"))
    ma5 = _to_float_or_none(stock.get("ma5"))
    ma10 = _to_float_or_none(stock.get("ma10"))
    ma20 = _to_float_or_none(stock.get("ma20"))
    ma_align = str(stock.get("ma_alignment") or "")
    if not ma_align and close and ma5 and ma10 and ma20:
        if close > ma5 > ma10 > ma20:
            ma_align = "多头排列"
        elif close < ma5 < ma10 < ma20:
            ma_align = "空头排列"
        else:
            ma_align = "均线震荡"

    pos_20d = _to_float_or_none(stock.get("pos_20d_pct"))
    if pos_20d is None and close is not None:
        h20 = _to_float_or_none(stock.get("high_20d"))
        l20 = _to_float_or_none(stock.get("low_20d"))
        if h20 is not None and l20 is not None and h20 > l20:
            pos_20d = round((close - l20) / (h20 - l20) * 100.0, 1)

    alpha = _to_float_or_none(stock.get("alpha_vs_median_pct"))
    if alpha is None:
        med = _to_float_or_none((market_ctx.get("market_breadth") or {}).get("median_pct_chg"))
        if med is not None:
            alpha = round(pct_chg - med, 2)

    bias_ma5 = _to_float_or_none(stock.get("bias_ma5_pct"))
    if bias_ma5 is None and close is not None and ma5 and ma5 > 0:
        bias_ma5 = round((close / ma5 - 1.0) * 100.0, 2)

    mf_wan = _to_float_or_none(stock.get("main_net_flow_wan"))
    mf_5d = _to_float_or_none(stock.get("main_net_flow_5d_wan"))
    mf_ratio = _to_float_or_none(stock.get("main_net_ratio_pct"))
    lhb = stock.get("lhb")
    support, resistance = _pick_support_resistance(stock)

    # 客观技术状态标签
    tag_parts = []
    if pct_chg >= 9.5:
        tag_parts.append("涨停领涨")
    elif pct_chg >= 3.0:
        tag_parts.append("放量走强" if (vol_ratio and vol_ratio >= 1.3) else "强势上攻")
    elif pct_chg <= -5.0:
        tag_parts.append("大幅回撤")
    elif alpha is not None and alpha >= 1.5:
        tag_parts.append("强于大盘")
    elif alpha is not None and alpha <= -1.5:
        tag_parts.append("弱于大盘")
    else:
        tag_parts.append("窄幅整理")
    if ma_align:
        tag_parts.append(ma_align)
    status_tag = " · ".join(tag_parts[:2])

    # 整合技术分析（量价、均线、分位、乖离与主力资金）
    tech_bits = [f"今日收报 {close:.2f} 元（{pct_chg:+.2f}%）" if close is not None else f"今日涨跌 {pct_chg:+.2f}%"]
    if pct_5d is not None or mtd_pct is not None:
        perf = []
        if pct_5d is not None:
            perf.append(f"5日 {pct_5d:+.2f}%")
        if mtd_pct is not None:
            perf.append(f"本月 {mtd_pct:+.2f}%")
        tech_bits.append("，".join(perf))
    if amount_yi is not None:
        vr_txt = f"、量比 {vol_ratio:.2f}" if vol_ratio is not None else ""
        tr_txt = f"、换手 {turnover:.2f}%" if turnover is not None else ""
        tech_bits.append(f"成交 {amount_yi:.2f} 亿元{vr_txt}{tr_txt}")
    if ma5 is not None and ma20 is not None:
        ma10_txt = f" / MA10 {ma10:.2f}" if ma10 is not None else ""
        bias_txt = f"（MA5乖离 {bias_ma5:+.2f}%）" if bias_ma5 is not None else ""
        tech_bits.append(f"均线呈{ma_align or '均线震荡'}（MA5 {ma5:.2f}{ma10_txt} / MA20 {ma20:.2f}）{bias_txt}")
    if pos_20d is not None:
        tech_bits.append(f"位于近 20 日区间 {pos_20d:.1f}% 分位")
    if alpha is not None:
        tech_bits.append(f"跑赢全A中位数 {alpha:+.2f}%" if alpha >= 0 else f"跑输全A中位数 {alpha:+.2f}%")
    if mf_wan is not None:
        dir_txt = "净流入" if mf_wan >= 0 else "净流出"
        ratio_txt = f"（占成交 {mf_ratio:+.2f}%）" if mf_ratio is not None else ""
        mf5_txt = f"，5日累计{'净流入' if mf_5d >= 0 else '净流出'} {abs(mf_5d):.1f} 万元" if mf_5d is not None else ""
        tech_bits.append(f"当日主力{dir_txt} {abs(mf_wan):.1f} 万元{ratio_txt}{mf5_txt}")
    if lhb:
        rs = "、".join((lhb.get("reasons") or [])[:2])
        tech_bits.append(f"登上龙虎榜（净买入 {lhb.get('net_buy_wan', 0):+.1f} 万元{('，' + rs) if rs else ''}）")
    technical_analysis = "，".join(tech_bits) + "。"

    trend_prob, trend_note = _calc_rule_trend_prob(stock, market_ctx, support, resistance)

    return {
        "symbol": symbol,
        "name": name,
        "status_tag": status_tag,
        "support_level": support,
        "resistance_level": resistance,
        "technical_analysis": technical_analysis,
        "trend_prob": trend_prob,
        "trend_note": trend_note,
        "engine": "内置量化规则引擎（兜底）",
        "updated_at": now_str,
    }


def _build_watchlist_prompts(date_iso: str, stocks: list[dict[str, Any]], market_ctx: dict[str, Any]) -> tuple[str, str]:
    mb = market_ctx.get("market_breadth") or {}
    sent = market_ctx.get("sentiment") or {}
    context_summary = {
        "trade_date": date_iso,
        "market_breadth": {
            "total_amount_yi": mb.get("total_amount_yi"),
            "amount_diff_yi": mb.get("amount_diff_yi"),
            "up_count": mb.get("up_count"),
            "down_count": mb.get("down_count"),
            "median_pct_chg": mb.get("median_pct_chg"),
        },
        "sentiment": {
            "limit_up_count": sent.get("limit_up_count"),
            "limit_down_count": sent.get("limit_down_count"),
            "seal_rate_pct": sent.get("seal_rate_pct"),
            "max_board_height": sent.get("max_board_height"),
            "prev_lu_avg_premium_pct": sent.get("prev_lu_avg_premium_pct"),
        },
        "industries_top3": [x.get("name") for x in (market_ctx.get("industries_top5") or [])[:3]],
        "concepts_top5": [f"{x.get('name')}({x.get('pct_change')}%)" for x in (market_ctx.get("concepts_top10") or [])[:5]],
        "moneyflow_top3": [f"{x.get('name')}({x.get('net_amount_yi')}亿)" for x in (market_ctx.get("moneyflow_top5") or [])[:3]],
        "moneyflow_bottom3": [f"{x.get('name')}({x.get('net_amount_yi')}亿)" for x in (market_ctx.get("moneyflow_bottom5") or [])[:3]],
    }

    system_prompt = (
        "你是一位严谨、客观的 A 股量化技术分析研究员。请全程使用简体中文输出严格合法的 JSON。\n"
        "铁律：\n"
        "1. 只能基于提供的精确行情、均线、量比、换手率、20日分位、乖离率、主力资金流与大盘背景做客观技术分析，严禁编造任何未提供的数字或未证实的公告新闻。\n"
        "2. 必须为传入的每一只自选股生成一条完整记录，不可遗漏。\n"
        "3. 严禁输出任何买卖操作指令（如建议买入/卖出/减仓/低吸/止损）或风险提示语，只做客观技术面拆解与未来 3-5 个交易日走势概率推演。\n"
        "4. `support_level` 和 `resistance_level` 必须输出数字（float，单位元）。\n"
        "5. `trend_prob` 必须包含 `up`、`sideways`、`down` 三个非负整数（代表未来 3-5 个交易日上涨、震荡、下跌的概率百分比），且 `up + sideways + down` 必须严格等于 100。\n"
        '6. 输出格式严格为：{"watchlist_comments": [{"symbol": "6位代码", "name": "股票简称", "status_tag": "4-10字客观技术状态标签", "support_level": 0.0, "resistance_level": 0.0, "technical_analysis": "综合均线排列、量价关系、量比换手、20日分位、乖离率与主力资金流向的技术分析(80-150字)", "trend_prob": {"up": 50, "sideways": 30, "down": 20}, "trend_note": "未来3-5个交易日走势概率依据与关键支撑/压力位演变条件(25-55字)"}]}'
    )
    user_prompt = (
        f"当日市场背景：\n{json.dumps(context_summary, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"待分析自选股精确数据（共 {len(stocks)} 只）：\n{json.dumps(stocks, ensure_ascii=False, separators=(',', ':'))}"
    )
    return system_prompt, user_prompt


def _normalize_comment(
    raw_item: dict[str, Any] | None,
    stock: dict[str, Any],
    engine_label: str,
    now_str: str,
    fallback_item: dict[str, Any],
) -> dict[str, Any]:
    raw = raw_item if isinstance(raw_item, dict) else {}

    sup = _to_float_or_none(raw.get("support_level"))
    res = _to_float_or_none(raw.get("resistance_level"))
    if sup is None:
        sup = fallback_item["support_level"]
    if res is None:
        res = fallback_item["resistance_level"]

    tech = str(raw.get("technical_analysis") or "").strip()
    if not tech:
        legacy_parts = [
            str(raw.get("technical_view") or "").strip(),
            str(raw.get("capital_view") or "").strip(),
            str(raw.get("comment") or "").strip(),
        ]
        tech = " ".join(p for p in legacy_parts if p) or fallback_item["technical_analysis"]

    prob = normalize_trend_prob(raw.get("trend_prob"), fallback_item["trend_prob"])
    trend_note = str(raw.get("trend_note") or "").strip() or fallback_item.get("trend_note", "")

    return {
        "symbol": str(stock.get("symbol") or fallback_item["symbol"]),
        "name": str(stock.get("name") or fallback_item["name"]),
        "status_tag": str(raw.get("status_tag") or "").strip() or fallback_item["status_tag"],
        "support_level": sup,
        "resistance_level": res,
        "technical_analysis": tech,
        "trend_prob": prob,
        "trend_note": trend_note,
        "engine": engine_label if raw_item else fallback_item["engine"],
        "updated_at": now_str,
    }


def generate_watchlist_comments(
    date_iso: str,
    symbols: list[str] | None = None,
    provider_override: str | None = None,
    rerender: bool = True,
) -> dict[str, Any]:
    """为指定交易日的自选股生成（或单股刷新）AI 点评，合并写入 _analysis.json 并刷新渲染"""
    data_path = DATA_DIR / f"{date_iso}.json"
    if not data_path.exists():
        raise FileNotFoundError(f"未找到 {date_iso} 的行情数据文件 ({data_path})，请先拉取该日数据。")

    data_obj = _read_json_safe(data_path)
    all_wl = [w for w in (data_obj.get("watchlist") or []) if w.get("matched") and w.get("close") is not None]
    target_set = {str(s).strip() for s in symbols if str(s).strip()} if symbols else None
    target_stocks = [w for w in all_wl if (target_set is None or w.get("symbol") in target_set)]

    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not target_stocks:
        return {
            "ok": True,
            "date_iso": date_iso,
            "engine": "无目标自选股",
            "fallback_reason": None,
            "count": 0,
            "watchlist_comments": [],
        }

    cfg = load_ai_config()
    if provider_override and provider_override.strip().lower() in VALID_PROVIDERS:
        cfg["provider"] = provider_override.strip().lower()

    fallbacks = {str(w["symbol"]): _generate_rule_comment(w, data_obj, now_str) for w in target_stocks}

    prov = cfg["provider"]
    if prov == "auto":
        order = ["gemini", "openai", "ollama"]
    elif prov == "rule":
        order = []
    else:
        order = [prov]

    raw_by_sym: dict[str, dict[str, Any]] = {}
    used_engine = "内置量化规则引擎（兜底）"
    fallback_reasons: list[str] = []

    if order:
        sys_prompt, usr_prompt = _build_watchlist_prompts(date_iso, target_stocks, data_obj)
        for p in order:
            try:
                if p == "gemini":
                    if not cfg.get("gemini_api_key"):
                        if prov == "gemini":
                            fallback_reasons.append("Gemini API Key 未配置")
                        continue
                    text, label = _call_gemini(cfg, sys_prompt, usr_prompt)
                elif p == "openai":
                    if not cfg.get("openai_api_key"):
                        if prov == "openai":
                            fallback_reasons.append("OpenAI 兼容 API Key 未配置")
                        continue
                    text, label = _call_openai_compat(cfg, sys_prompt, usr_prompt)
                elif p == "ollama":
                    text, label = _call_ollama(cfg, sys_prompt, usr_prompt)
                else:
                    continue

                parsed = _extract_json_payload(text)
                items_list = parsed.get("watchlist_comments") if isinstance(parsed, dict) else parsed
                if not isinstance(items_list, list):
                    raise ValueError("返回 JSON 缺少 watchlist_comments 数组")
                for it in items_list:
                    if isinstance(it, dict) and it.get("symbol"):
                        raw_by_sym[str(it["symbol"]).strip()] = it
                used_engine = label
                break
            except Exception as exc:
                fallback_reasons.append(f"{p}: {str(exc)[:140]}")

    new_comments: list[dict[str, Any]] = []
    for w in target_stocks:
        sym = str(w["symbol"])
        new_comments.append(_normalize_comment(raw_by_sym.get(sym), w, used_engine, now_str, fallbacks[sym]))

    # 仅在合并读写 _analysis.json 时持锁，避免与后续 render_report.py 重入锁死锁
    ana_path = DATA_DIR / f"{date_iso}_analysis.json"
    with FileRunLock(f"watchlist_ai:{date_iso}"):
        ana_obj = _read_json_safe(ana_path)
        existing_map: dict[str, dict[str, Any]] = {}
        for item in ana_obj.get("watchlist_comments") or []:
            if isinstance(item, dict) and item.get("symbol"):
                existing_map[str(item["symbol"])] = item
        for nc in new_comments:
            existing_map[nc["symbol"]] = nc

        ordered_comments: list[dict[str, Any]] = []
        seen: set[str] = set()
        for w in all_wl:
            sym = str(w.get("symbol") or "")
            if sym in existing_map and sym not in seen:
                ordered_comments.append(existing_map[sym])
                seen.add(sym)
        for sym, item in existing_map.items():
            if sym not in seen:
                ordered_comments.append(item)

        ana_obj["watchlist_comments"] = ordered_comments
        ana_path.parent.mkdir(parents=True, exist_ok=True)
        ana_path.write_text(json.dumps(ana_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if rerender:
        render_report.render_date(date_iso, rebuild_archive=True)

    return {
        "ok": True,
        "date_iso": date_iso,
        "engine": used_engine,
        "fallback_reason": "；".join(fallback_reasons) if (fallback_reasons and used_engine.startswith("内置")) else None,
        "count": len(new_comments),
        "watchlist_comments": new_comments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成或刷新指定日期的自选股 AI 点评")
    parser.add_argument("--date", required=True, help="目标日期 YYYY-MM-DD")
    parser.add_argument("--symbols", default="", help="可选：逗号分隔的 6 位股票代码，留空则点评全部自选股")
    parser.add_argument("--provider", default="", help="可选：auto|gemini|openai|ollama|rule")
    parser.add_argument("--no-render", action="store_true", help="写入 _analysis.json 后不自动重新渲染报告")
    args = parser.parse_args()

    date_iso = args.date.strip()
    if len(date_iso) == 8 and date_iso.isdigit():
        date_iso = f"{date_iso[:4]}-{date_iso[4:6]}-{date_iso[6:8]}"
    syms = [s.strip() for s in args.symbols.split(",") if s.strip()] if args.symbols else None

    res = generate_watchlist_comments(
        date_iso=date_iso,
        symbols=syms,
        provider_override=args.provider or None,
        rerender=not args.no_render,
    )
    print(f"OK: watchlist_ai {date_iso} | engine={res['engine']} | count={res['count']}")
    if res.get("fallback_reason"):
        print(f"INFO: fallback_reason={res['fallback_reason']}")


if __name__ == "__main__":
    main()
