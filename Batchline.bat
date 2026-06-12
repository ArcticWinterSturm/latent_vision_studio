@echo off
REM Batchline GUI launcher (Windows)
cd /d "C:\combined_directory"
start "" "C:\combined_directory\venv\Scripts\pythonw.exe" "C:\combined_directory\batchline_gui.py" %*
