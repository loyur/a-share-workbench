#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一 LLM 配置加载、请求构造与响应解析模块（同步/异步共用）。
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any, Sequence

VALID_PROVIDERS = ("auto", "gemini", "openai", "ollama", "rule")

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
    "full_review_timeout_sec": None,
}


def read_ai_section(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict):
            sec = obj.get("ai_review")
            return sec if isinstance(sec, dict) else {}
    except Exception:
        pass
    return {}


def load_ai_config(
    config_paths: Sequence[Path],
    *,
    default_timeout: int = 45,
    cached_section: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """读取首个存在的 config.json 中 ai_review 配置段并与环境变量合并"""
    ai_cfg = dict(DEFAULT_AI_CONFIG)
    ai_cfg["timeout_sec"] = default_timeout

    raw: dict[str, Any] = {}
    if cached_section is not None:
        raw = cached_section
    else:
        for p in config_paths:
            if p.exists():
                raw = read_ai_section(p)
                break

    if isinstance(raw, dict):
        for k, v in raw.items():
            if v is not None and v != "":
                ai_cfg[k] = v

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
        ai_cfg["timeout_sec"] = max(10, min(180, int(ai_cfg.get("timeout_sec") or default_timeout)))
    except Exception:
        ai_cfg["timeout_sec"] = default_timeout
    raw_full_to = ai_cfg.get("full_review_timeout_sec")
    if raw_full_to in (None, ""):
        ai_cfg["full_review_timeout_sec"] = None
    else:
        try:
            ai_cfg["full_review_timeout_sec"] = max(10, min(240, int(raw_full_to)))
        except Exception:
            ai_cfg["full_review_timeout_sec"] = None
    return ai_cfg


def resolve_timeout(
    cfg: dict[str, Any],
    timeout_override: float | None = None,
    *,
    default_sec: float = 45.0,
    max_sec: float | None = None,
) -> float:
    raw = timeout_override if timeout_override is not None else (cfg.get("timeout_sec") or default_sec)
    try:
        val = max(5.0, float(raw))
    except Exception:
        val = float(default_sec)
    if max_sec is not None:
        val = min(val, float(max_sec))
    return val


def extract_json_payload(text: str) -> Any:
    """从模型输出中提取首个合法 JSON 对象/数组（兼容 <think> 标签、Markdown 代码围栏与前后说明文字）"""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.S | re.I)
    candidates = [fence.group(1).strip(), cleaned] if fence else [cleaned]
    decoder = json.JSONDecoder()
    for cand in candidates:
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            pass
        for idx, ch in enumerate(cand):
            if ch not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(cand, idx)
                if isinstance(obj, (dict, list)):
                    return obj
            except Exception:
                continue
    raise ValueError("模型输出中未找到合法 JSON")


def build_gemini_request(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.25,
    max_output_tokens: int | None = None,
) -> tuple[str, dict[str, str], dict[str, Any], str]:
    api_key = str(cfg.get("gemini_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("未配置 Gemini API Key")
    model = str(cfg.get("gemini_model") or "gemini-2.5-flash").strip().removeprefix("models/")
    safe_model = urllib.parse.quote(model, safe="-._")
    base = str(cfg.get("gemini_base_url") or "https://generativelanguage.googleapis.com").rstrip("/")
    url = f"{base}/v1beta/models/{safe_model}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    gen_cfg: dict[str, Any] = {
        "temperature": temperature,
        "responseMimeType": "application/json",
    }
    if max_output_tokens is not None:
        gen_cfg["maxOutputTokens"] = int(max_output_tokens)
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    return url, headers, payload, model


def parse_gemini_response(data: dict[str, Any]) -> str:
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Gemini 未返回有效候选内容: {str(data)[:180]}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(str(p.get("text") or "") for p in parts).strip()
    if not text:
        raise RuntimeError("Gemini 返回文本为空")
    return text


def build_openai_request(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.25,
    max_tokens: int | None = None,
    disable_thinking: bool = False,
) -> tuple[str, dict[str, str], dict[str, Any], str]:
    api_key = str(cfg.get("openai_api_key") or "").strip()
    if not api_key:
        raise RuntimeError("未配置 OpenAI 兼容 API Key")
    model = str(cfg.get("openai_model") or "gpt-4o-mini").strip()
    base = str(cfg.get("openai_base_url") or "https://api.openai.com/v1").rstrip("/")
    url = f"{base}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "response_format": {"type": "json_object"},
    }
    if max_tokens is not None:
        body["max_tokens"] = int(max_tokens)
    if disable_thinking and ("deepseek.com" in base.lower() or model.lower().startswith("deepseek")):
        body["thinking"] = {"type": "disabled"}
    return url, headers, body, model


def parse_openai_response(data: dict[str, Any]) -> str:
    text = str(data["choices"][0]["message"]["content"] or "").strip()
    if not text:
        raise RuntimeError("OpenAI 兼容接口返回为空")
    return text


def build_ollama_chat_payload(
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float = 0.2,
    json_format: bool = True,
    num_predict: int | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {"temperature": temperature}
    if num_predict is not None:
        options["num_predict"] = int(num_predict)
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "options": options,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if json_format:
        payload["format"] = "json"
    return payload
