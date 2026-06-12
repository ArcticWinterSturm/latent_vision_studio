@echo off
setlocal EnableExtensions
title Batchline v4 -- CUDA Mode
cd /d "%~dp0"

REM Verify system Python exists
if not exist "C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe" (
    echo CUDA Python not found.
    echo Falling back to CPU mode...
    call Batchline.bat
    exit /b
)

if not exist "batchline_gui.py" (
    echo batchline_gui.py not found.
    pause
    exit /b 1
)

"C:\Users\User\AppData\Local\Programs\Python\Python310\python.exe" batchline_gui.py %*
if %ERRORLEVEL% neq 0 (
    echo CUDA launch failed (exit code %ERRORLEVEL%).
    echo Falling back to CPU mode...
    pause
    call Batchline.bat
)
exit /b %ERRORLEVEL%
