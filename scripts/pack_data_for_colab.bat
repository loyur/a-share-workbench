@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo ============================================================
echo   打包本地 A股经验库与 5 分钟 K 线数据供 Google Colab 使用
echo ============================================================
echo.
powershell -NoProfile -Command ^
  "$items = @(); " ^
  "if (Test-Path 'data\laya_experience.db') { $items += 'data\laya_experience.db' }; " ^
  "if (Test-Path 'data\kline_5m') { $items += 'data\kline_5m' }; " ^
  "if ($items.Count -eq 0) { Write-Error '未找到可打包的 data 文件'; exit 1 }; " ^
  "$out = 'data\colab_data_bundle.zip'; " ^
  "if (Test-Path $out) { Remove-Item $out -Force }; " ^
  "Compress-Archive -Path $items -DestinationPath $out -Force; " ^
  "$mb = [math]::Round((Get-Item $out).Length / 1MB, 2); " ^
  "Write-Host \"[OK] 已生成 $out ($mb MB)\" -ForegroundColor Green; " ^
  "Write-Host '请将该 zip 上传到 Google Drive 的 MyDrive/a-share-workbench/ 目录，在 Colab 运行时会自动解压。'"
pause
