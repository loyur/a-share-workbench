from __future__ import annotations

"""无第三方依赖的原子写入工具（服务端与训练脚本共用）。"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2, trailing_newline: bool = True) -> None:
    """同目录临时文件 + fsync + os.replace 原子写入 JSON，避免崩溃或断电留下半截文件"""
    text = json.dumps(obj, ensure_ascii=False, indent=indent)
    if trailing_newline:
        text += "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
