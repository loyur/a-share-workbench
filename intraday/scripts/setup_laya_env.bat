@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================================
echo   初始化本地 Laya (RTX 3060 CUDA) 独立推理与微调环境
echo ============================================================
echo.
echo [说明] 推荐使用 Python 3.11 或 3.12 创建独立环境 .venv-laya
echo        安装完成后运行: .venv-laya\Scripts\python scripts\laya_server.py
echo        盘后微调运行:   .venv-laya\Scripts\python scripts\train_laya_t0.py
echo.
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo [提示] 未检测到 Python 3.12，请先安装 Python 3.12 后重试，或手动指定你的 3.11/3.12 解释器。
    pause
    exit /b 1
)
if not exist ".venv-laya" (
    echo [1/3] 创建虚拟环境 .venv-laya ...
    py -3.12 -m venv .venv-laya
)
echo [2/3] 安装 PyTorch CUDA (适配 RTX 3060) 与 laya ...
.venv-laya\Scripts\pip install --upgrade pip
.venv-laya\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv-laya\Scripts\pip install laya fastapi uvicorn
echo [3/3] 环境就绪！现在可以运行:
echo       .venv-laya\Scripts\python scripts\laya_server.py
pause
