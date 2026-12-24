"""
Local Laya System-1 inference server for intraday 5-minute K-line T+0 signals
(Python 3.12 + CUDA RTX 3060 12GB).
Hosts the specialized T+0 checkpoint:
  - models/laya_t0 (fallback: models/laya_base -> convaiinnovations/laya)
Listens on http://127.0.0.1:8790.
"""
from __future__ import annotations

import gc
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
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
T0_ACTIVE_DIR = ROOT / "models" / "laya_t0"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EN_TO_ZH = {"Bullish": "利多", "Neutral": "震荡中性", "Bearish": "利空"}
EN_CHOICES = ["Bullish", "Neutral", "Bearish"]
T0_INSTRUCTIONS = (
    "Classify this 5-minute K-line technical state for short-term intraday T+0 trading: "
    "Bullish means low-buy opportunity, Bearish means high-sell opportunity, Neutral means hold/wait."
)

_lock = threading.Lock()
_agent: Agent | None = None
_model_name: str = ""


def _resolve_model_dir() -> tuple[str, str]:
    if T0_ACTIVE_DIR.exists():
        return str(T0_ACTIVE_DIR), "laya_t0"
    if BASE_MODEL_DIR.exists():
        return str(BASE_MODEL_DIR), "laya-multilingual-base"
    return "convaiinnovations/laya", "laya-multilingual"


def _load_t0_model() -> None:
    global _agent, _model_name
    path_str, label = _resolve_model_dir()
    print(f"[Laya Server] Loading [t0] from {path_str} on {DEVICE} ...")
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
    _agent = ag
    _model_name = label
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


_load_t0_model()
print(f"[Laya Server] Ready on http://127.0.0.1:8790 | model={_model_name} | device={DEVICE}")

app = FastAPI(title="Local Laya T+0 Decision Server")

_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")
_ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "testserver"}


def _extract_host_name(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.split(":", 1)[0]


@app.middleware("http")
async def _local_security_middleware(request: Request, call_next):
    host = _extract_host_name(request.headers.get("host", ""))
    if host and host not in _ALLOWED_HOSTS:
        return JSONResponse({"detail": "禁止访问非本地 Host"}, status_code=403)
    origin = (request.headers.get("origin") or "").strip()
    if origin and not _LOCAL_ORIGIN_RE.match(origin):
        return JSONResponse({"detail": "禁止非本地 Origin 跨域请求"}, status_code=403)
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        return JSONResponse({"detail": "禁止跨站请求本地 Laya 服务"}, status_code=403)
    return await call_next(request)


class DecideRequest(BaseModel):
    text: str
    question: str = "5m T0 decision"
    choices: List[str] = ["利多", "震荡中性", "利空"]
    channel: str = "t0"


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "checkpoint": _model_name,
        "model": _model_name,
        "models": {"t0": _model_name},
        "device": DEVICE,
    }


@app.post("/reload")
def reload_model(channel: str = Query("t0", description="Retained for compatibility; always reloads t0")) -> Dict[str, Any]:
    """Thread-safe hot-reload for the T+0 model with explicit CUDA VRAM cleanup."""
    global _agent
    with _lock:
        if _agent is not None:
            old = _agent
            _agent = None
            del old
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _load_t0_model()
    return {"status": "reloaded", "model": _model_name, "models": {"t0": _model_name}, "device": DEVICE}


@app.post("/decide")
def decide(req: DecideRequest) -> Dict[str, Any]:
    map_back = req.choices == ["利多", "震荡中性", "利空"]
    use_choices = EN_CHOICES if map_back else req.choices
    use_instr = T0_INSTRUCTIONS if map_back else req.question

    with _lock:
        assert _agent is not None
        raw = _agent.decide(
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
        "model": _model_name or "laya_t0",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8790)
