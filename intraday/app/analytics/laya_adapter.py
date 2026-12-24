from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import httpx

ROOT = Path(__file__).resolve().parent.parent.parent
VENV_PYTHON = ROOT / ".venv-laya" / "Scripts" / "python.exe"
LAYA_SERVER_SCRIPT = ROOT / "scripts" / "laya_server.py"


class LayaClient:
    """Client adapter for local Laya System-1 T+0 decision server (default http://127.0.0.1:8790)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8790") -> None:
        self.base_url = base_url.rstrip("/")
        self.online = False
        self.checkpoint = ""
        self._last_probe_ts = 0.0
        self._last_spawn_ts = 0.0
        self._client = httpx.AsyncClient(timeout=2.5)

    async def close(self) -> None:
        await self._client.aclose()

    def spawn_if_needed(self) -> bool:
        """On-demand launch local Laya RTX 3060 server in background when user opens the workbench."""
        if self.online:
            return False
        now = time.monotonic()
        if now - self._last_spawn_ts < 45.0:
            return False
        if not (VENV_PYTHON.exists() and LAYA_SERVER_SCRIPT.exists()):
            return False
        self._last_spawn_ts = now
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.Popen(
                [str(VENV_PYTHON), str(LAYA_SERVER_SCRIPT)],
                cwd=str(ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creation_flags,
            )
            return True
        except Exception:
            return False

    async def probe(self) -> Dict[str, Any]:
        self._last_probe_ts = time.monotonic()
        try:
            r = await self._client.get(f"{self.base_url}/health", timeout=1.2)
            if r.status_code == 200:
                payload = r.json()
                self.online = True
                self.checkpoint = str(payload.get("checkpoint", "laya-multilingual"))
                return self.get_status()
        except Exception:
            pass
        self.online = False
        self.checkpoint = ""
        return self.get_status()

    async def ensure_online(self) -> bool:
        """Auto-reconnect: if offline, silently re-probe every 10s so on-demand startup attaches seamlessly."""
        if self.online:
            return True
        if time.monotonic() - self._last_probe_ts >= 10.0:
            await self.probe()
        return self.online

    def get_status(self) -> Dict[str, Any]:
        return {
            "online": self.online,
            "base_url": self.base_url,
            "checkpoint": self.checkpoint,
        }

    async def decide(self, text: str, question: str = "5m T0 decision", channel: str = "t0") -> Dict[str, Any] | None:
        """Ask local Laya T+0 server to classify 5m K-line state into ['利多', '震荡中性', '利空']."""
        if not await self.ensure_online():
            return None
        try:
            r = await self._client.post(
                f"{self.base_url}/decide",
                json={
                    "text": text,
                    "question": question,
                    "choices": ["利多", "震荡中性", "利空"],
                    "channel": channel,
                },
                timeout=2.5,
            )
            r.raise_for_status()
            data = r.json()
            choice = str(data.get("choice", "震荡中性"))
            conf = int(round(float(data.get("confidence", 0.6)) * 100))
            model_tag = str(data.get("model") or self.checkpoint or "laya")
            if choice == "利多":
                sent, label = ("bull_strong" if conf >= 75 else "bull"), ("重大利多" if conf >= 75 else "偏利多")
            elif choice == "利空":
                sent, label = ("bear_strong" if conf >= 75 else "bear"), ("重大利空" if conf >= 75 else "偏利空")
            else:
                sent, label = "neutral", "中性观察"
            return {
                "sentiment": sent,
                "label": label,
                "confidence": conf,
                "probs": data.get("probs", {}),
                "engine": f"Laya ({model_tag})",
            }
        except Exception:
            self.online = False
            return None
