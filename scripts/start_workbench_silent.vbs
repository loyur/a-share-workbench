Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = "c:\Users\ruanz\Desktop\a-share-workbench"
' Silently launch lightweight FastAPI workbench (0 GPU VRAM; Laya wakes up automatically when Chrome opens the URL)
WshShell.Run "python -m uvicorn app.main:app --host 127.0.0.1 --port 8787", 0, False
