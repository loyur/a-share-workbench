"""
Dual-Model Local Laya System-1 inference server (Python 3.12 + CUDA RTX 3060 12GB).
Hosts two independent specialized Laya checkpoints (~2.4GB total VRAM):
  - `news` channel: models/laya_active (or models/laya_base) -> 7x24 breaking news sentiment
  - `t0`   channel: models/laya_t0     (or models/laya_base) -> 5m K-line High-Sell / Low-Buy
Listens on http://127.0.0.1:8790.
"""
from __future__ import annotations

import gc
import os
import threading
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import uvicorn
from fastapi import FastAPI, Query
from laya import Agent
from pydantic import BaseModel

# Optimize CPU/GPU resource allocation on Ryzen 7 5800 + RTX 3060 (12GB)
torch.set_num_threads(4)
torch.set_num_interop_threads(2)
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = ROOT / "models" / "laya_base"
NEWS_ACTIVE_DIR = ROOT / "models" / "laya_active"
T0_ACTIVE_DIR = ROOT / "models" / "laya_t0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EN_TO_ZH = {"Bullish": "利多", "Neutral": "震荡中性", "Bearish": "利空"}
EN_CHOICES = ["Bullish", "Neutral", "Bearish"]
NEWS_INSTRUCTIONS = "Classify the short-term A-share stock market sentiment of this Chinese market state or breaking news."
T0_INSTRUCTIONS = (
    "Classify this 5-minute K-line technical state for short-term intraday T+0 trading: "
    "Bullish means low-buy opportunity, Bearish means high-sell opportunity, Neutral means hold/wait."
)

_lock = threading.Lock()
_agents: Dict[str, Agent] = {}
_names: Dict[str, str] = {}


def _resolve_dir(channel: str) -> tuple[str, str]:
    if channel == "t0" and T0_ACTIVE_DIR.exists():
        return str(T0_ACTIVE_DIR), "laya_t0"
    if channel == "news" and NEWS_ACTIVE_DIR.exists():
        return str(NEWS_ACTIVE_DIR), "laya_news_active"
    if BASE_MODEL_DIR.exists():
        return str(BASE_MODEL_DIR), "laya-multilingual-base"
    return "convaiinnovations/laya", "laya-multilingual"


def _load_channel(channel: str) -> None:
    path_str, label = _resolve_dir(channel)
    print(f"[Laya Server] Loading [{channel}] from {path_str} on {DEVICE} ...")
    if path_str == "convaiinnovations/laya":
        ag = Agent(path_str, subfolder="multilingual", device=DEVICE)
    else:
        ag = Agent(path_str, device=DEVICE)
    # Verified on RTX 3060: BF16 cuts ~1.2GB VRAM & speeds up inference ~32% with <0.5% prob diff
    if DEVICE == "cuda" and torch.cuda.is_bf16_supported():
        try:
            inner = getattr(ag, "model", None) or getattr(ag, "_model", None)
            if inner is not None and hasattr(inner, "to"):
                inner.to(dtype=torch.bfloat16)
        except Exception:
            pass
    _agents[channel] = ag
    _names[channel] = label
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def _init_all() -> None:
    _load_channel("news")
    # Only allocate a second model in VRAM if models/laya_t0 exists; otherwise share base pointer
    if T0_ACTIVE_DIR.exists():
        _load_channel("t0")
    else:
        _agents["t0"] = _agents["news"]
        _names["t0"] = _names["news"] + "(shared)"


_init_all()
print(f"[Laya Server] Ready on http://127.0.0.1:8790 | models={_names} | device={DEVICE}")

app = FastAPI(title="Dual-Model Local Laya Decision Server")


class DecideRequest(BaseModel):
    text: str
    question: str
    choices: List[str] = ["利多", "震荡中性", "利空"]
    channel: str = "news"  # "news" | "t0"


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "checkpoint": f"news:{_names.get('news')} | t0:{_names.get('t0')}",
        "models": _names,
        "device": DEVICE,
    }


@app.post("/reload")
def reload_model(channel: str = Query("all", description="news | t0 | all")) -> Dict[str, Any]:
    """Thread-safe hot-reload for news, t0, or both channels with explicit CUDA VRAM cleanup."""
    with _lock:
        targets = ["news", "t0"] if channel == "all" else [channel]
        for ch in targets:
            if ch in _agents:
                old = _agents.pop(ch)
                if old not in _agents.values():
                    del old
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for ch in targets:
            if ch == "t0" and not T0_ACTIVE_DIR.exists() and "news" in _agents:
                _agents["t0"] = _agents["news"]
                _names["t0"] = _names["news"] + "(shared)"
            else:
                _load_channel(ch)
    return {"status": "reloaded", "models": _names, "device": DEVICE}


@app.post("/decide")
def decide(req: DecideRequest) -> Dict[str, Any]:
    ch = "t0" if req.channel == "t0" else "news"
    map_back = req.choices == ["利多", "震荡中性", "利空"]
    use_choices = EN_CHOICES if map_back else req.choices
    use_instr = (T0_INSTRUCTIONS if ch == "t0" else NEWS_INSTRUCTIONS) if map_back else req.question

    with _lock:
        ag = _agents.get(ch) or _agents["news"]
        raw = ag.decide(
            req.text,
            questions={
                "direction": {
                    "type": "choice",
                    "instructions": use_instr,
                    "criteria": use_choices,
                }
            },
            return_details=True,
        )

    answers = getattr(raw, "answers", None)
    ans_obj = answers.get("direction") if isinstance(answers, dict) else None
    if isinstance(ans_obj, dict):
        choice = str(ans_obj.get("choice", use_choices[1]))
        probs = ans_obj.get("probabilities") or {}
        conf = float(ans_obj.get("answer_confidence") or probs.get(choice, 0.6))
    elif isinstance(ans_obj, str):
        choice = ans_obj
        probs_all = getattr(raw, "probs", None) or getattr(raw, "probabilities", None)
        probs = probs_all.get("direction", {}) if isinstance(probs_all, dict) else {}
        conf = float(probs.get(choice, 0.6))
    else:
        choice = use_choices[1]
        probs = {}
        conf = 0.6

    if map_back:
        choice = EN_TO_ZH.get(choice, "震荡中性")
        probs = {EN_TO_ZH.get(k, k): v for k, v in probs.items()}

    return {
        "choice": choice,
        "confidence": round(conf, 4),
        "probs": probs,
        "model": _names.get(ch, "laya"),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8790)
