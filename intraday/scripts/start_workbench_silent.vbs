Set fso = CreateObject("Scripting.FileSystemObject")
Set WshShell = CreateObject("WScript.Shell")
WshShell.CurrentDirectory = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
' Silently launch lightweight FastAPI workbench (0 GPU VRAM; Laya wakes up automatically when opened)
WshShell.Run "python -m uvicorn app.main:app --host 127.0.0.1 --port 8787", 0, False
