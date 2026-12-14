@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================================
echo   安全热备并打包本地 A股经验库与 5 分钟 K 线供 Google Colab 使用
echo ============================================================
echo.
python -c "import sqlite3, tempfile, zipfile; from pathlib import Path; root=Path('.'); out=root/'data'/'colab_data_bundle.zip'; tmp=Path(tempfile.mkdtemp()); db_src=root/'data'/'laya_experience.db'; db_bak=tmp/'laya_experience.db'; src_conn=sqlite3.connect(f'file:{db_src}?mode=ro', uri=True) if db_src.exists() else None; dst_conn=sqlite3.connect(db_bak) if src_conn else None; (src_conn.backup(dst_conn), dst_conn.close(), src_conn.close()) if src_conn else None; zf=zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED); (zf.write(db_bak, 'laya_experience.db') if db_bak.exists() else None); [zf.write(p, f'kline_5m/{p.name}') for p in sorted((root/'data'/'kline_5m').glob('*.csv'))] if (root/'data'/'kline_5m').exists() else None; names=zf.namelist(); zf.close(); print(f'[OK] 已生成 {out} ({out.stat().st_size/1024/1024:.2f} MB) | 包含 {len(names)} 个文件: {names}')"
echo.
echo 请将 data\colab_data_bundle.zip 上传到 Google Drive 的 MyDrive/a-share-workbench/ 目录，Colab 会自动解压。
pause
