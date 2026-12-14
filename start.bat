@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================
echo   A股当日多空走势与资金方向工作台 (主备双通道)
echo ====================================================
echo.
python -c "import fastapi, uvicorn, httpx" 2>nul
if errorlevel 1 (
    echo [1/2] 正在安装依赖包...
    pip install -r requirements.txt
)
if exist ".venv-laya\Scripts\python.exe" (
    echo [1/3] 启动本地 Laya (RTX 3060) 推理服务: http://127.0.0.1:8790
    start "Laya-Server" /min .venv-laya\Scripts\python.exe scripts\laya_server.py
)
echo [2/3] 启动本地工作台服务: http://127.0.0.1:8787
start "" "http://127.0.0.1:8787"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8787
pause
