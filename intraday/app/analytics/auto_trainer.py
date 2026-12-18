from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import httpx

from app.analytics.sentiment import is_trading_day


ROOT = Path(__file__).resolve().parent.parent.parent
TRAIN_SCRIPT = ROOT / "scripts" / "train_laya.py"
VENV_PYTHON = ROOT / ".venv-laya" / "Scripts" / "python.exe"
STATE_FILE = ROOT / "data" / "auto_train_state.json"


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class LayaAutoTrainer:
    """
    Automates after-hours Laya RLCD incremental fine-tuning:
      - Daily scheduler (Mon-Fri at 15:15 by default) once >= min_samples labeled and new samples arrived
      - Manual trigger API from the workbench UI
      - Live subprocess log capture + automatic hot-reload notification to laya_server (/reload)
    """

    def __init__(self, training_store: Any, laya_client: Any) -> None:
        self.store = training_store
        self.laya_client = laya_client
        self.enabled: bool = True
        self.schedule_hhmm: str = "15:15"
        self.min_samples: int = 50
        self.min_new_samples: int = 10
        self.running: bool = False
        self.last_run_date: str | None = None
        self.last_run_at: str | None = None
        self.last_status: str = "idle"  # idle | running | promoted | rollback | skipped | error
        self.last_trained_count: int = 0
        self.last_message: str = "等待盘后自动触发（交易日 15:15）"
        self.recent_logs: List[str] = []
        self._load_state()

    def _load_state(self) -> None:
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                self.enabled = bool(data.get("enabled", True))
                self.schedule_hhmm = str(data.get("schedule_hhmm", "15:15"))
                self.last_run_date = data.get("last_run_date")
                self.last_run_at = data.get("last_run_at")
                self.last_status = str(data.get("last_status", "idle"))
                self.last_trained_count = int(data.get("last_trained_count", 0))
                self.last_message = str(data.get("last_message", self.last_message))
            except Exception:
                pass

    def _save_state(self) -> None:
        _atomic_write_json(
            STATE_FILE,
            {
                "enabled": self.enabled,
                "schedule_hhmm": self.schedule_hhmm,
                "last_run_date": self.last_run_date,
                "last_run_at": self.last_run_at,
                "last_status": self.last_status,
                "last_trained_count": self.last_trained_count,
                "last_message": self.last_message,
            },
        )

    def _resolve_python(self) -> str:
        if VENV_PYTHON.exists():
            return str(VENV_PYTHON)
        return sys.executable

    def set_config(self, enabled: bool | None = None, schedule_hhmm: str | None = None) -> Dict[str, Any]:
        if enabled is not None:
            self.enabled = bool(enabled)
        if schedule_hhmm is not None and len(schedule_hhmm) == 5 and ":" in schedule_hhmm:
            self.schedule_hhmm = schedule_hhmm
        self._save_state()
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "schedule_hhmm": self.schedule_hhmm,
            "min_samples": self.min_samples,
            "venv_ready": VENV_PYTHON.exists(),
            "running": self.running,
            "last_run_date": self.last_run_date,
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
            "last_trained_count": self.last_trained_count,
            "last_message": self.last_message,
            "recent_logs": self.recent_logs[-12:],
        }

    async def trigger_train(self, manual: bool = False) -> Dict[str, Any]:
        if self.running:
            return {"started": False, "message": "微调任务正在运行中，请稍候", "status": self.get_status()}

        stats = self.store.get_stats()
        labeled = int(stats.get("total_labeled", 0))
        if labeled < self.min_samples:
            msg = f"当前已标注样本 {labeled} 条（需满 {self.min_samples} 条才启动微调，避免过拟合）"
            self.last_status = "skipped"
            self.last_message = msg
            self._save_state()
            return {"started": False, "message": msg, "status": self.get_status()}

        if not manual and (labeled - self.last_trained_count) < self.min_new_samples:
            msg = f"较上次训练新增标注样本不足 {self.min_new_samples} 条，跳过本次自动微调"
            self.last_status = "skipped"
            self.last_message = msg
            self._save_state()
            return {"started": False, "message": msg, "status": self.get_status()}

        asyncio.create_task(self._run_subprocess(labeled))
        return {"started": True, "message": "已启动后台 RTX 3060 增量微调任务", "status": self.get_status()}

    async def _run_subprocess(self, labeled_count: int) -> None:
        self.running = True
        self.last_status = "running"
        self.last_run_date = datetime.now().strftime("%Y-%m-%d")
        self.last_run_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.last_message = "正在执行 Laya RLCD 增量微调与验证集 PK..."
        self.recent_logs = [f"[{self.last_run_at}] 启动脚本: {TRAIN_SCRIPT.name}"]
        self._save_state()

        py_exe = self._resolve_python()
        try:
            proc = await asyncio.create_subprocess_exec(
                py_exe,
                str(TRAIN_SCRIPT),
                cwd=str(ROOT),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            assert proc.stdout is not None
            output_lines: List[str] = []
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    output_lines.append(line)
                    self.recent_logs.append(line)
                    del self.recent_logs[:-20]

            rc = await proc.wait()
            joined = "\n".join(output_lines)
            if rc != 0:
                self.last_status = "error"
                self.last_message = f"微调脚本退出异常 (code={rc})"
            elif "[PROMOTED]" in joined:
                self.last_status = "promoted"
                self.last_trained_count = labeled_count
                self.last_message = "新权重验证胜率更高，已自动晋级上线并通知热重载"
                await self._notify_hot_reload()
            elif "[ROLLBACK]" in joined:
                self.last_status = "rollback"
                self.last_trained_count = labeled_count
                self.last_message = "新权重未超过旧版本，已自动回滚保留原模型"
            elif "[ERR]" in joined:
                self.last_status = "error"
                self.last_message = output_lines[-1] if output_lines else "未安装 laya CUDA 环境"
            else:
                self.last_status = "skipped"
                self.last_message = output_lines[-1] if output_lines else "微调流程结束"
        except Exception as exc:
            self.last_status = "error"
            self.last_message = f"启动微调失败: {str(exc)[:120]}"
        finally:
            self.running = False
            self._save_state()

    async def _notify_hot_reload(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(f"{self.laya_client.base_url}/reload")
            await self.laya_client.probe()
        except Exception:
            pass

    async def scheduler_loop(self) -> None:
        """Check every 60s whether it is after-hours (Mon-Fri >= schedule_hhmm) to trigger daily auto-train."""
        while True:
            try:
                await asyncio.sleep(60)
                if not self.enabled or self.running:
                    continue
                now = datetime.now()
                if not is_trading_day(now)[0]:
                    continue
                today = now.strftime("%Y-%m-%d")
                hhmm = now.strftime("%H:%M")
                if self.last_run_date == today:
                    continue
                if hhmm >= self.schedule_hhmm:
                    await self.trigger_train(manual=False)
            except asyncio.CancelledError:
                break
            except Exception:
                pass
