@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================================
echo   打包本地 5 分钟 K 线供 Google Colab 微调 laya_t0 使用
echo ============================================================
echo.
python -c "import zipfile; from pathlib import Path; root=Path('.'); out=root/'data'/'colab_data_bundle.zip'; out.parent.mkdir(parents=True, exist_ok=True); zf=zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED); [zf.write(p, f'kline_5m/{p.name}') for p in sorted((root/'data'/'kline_5m').glob('*.csv'))] if (root/'data'/'kline_5m').exists() else None; names=zf.namelist(); zf.close(); print(f'[OK] 已生成 {out} ({out.stat().st_size/1024/1024:.2f} MB) | 包含 {len(names)} 个文件: {names}')"
echo.
echo 请将 data\colab_data_bundle.zip 上传到 Google Drive 的 MyDrive/a-share-workbench/ 目录，Colab 会自动解压。
pause
