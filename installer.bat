@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM Batchline v4 installer wrapper.
REM
REM Job is small and specific:
REM   1. Find a Python interpreter (py launcher, then PATH python).
REM   2. If none, point at the Microsoft Store Python page and exit.
REM   3. Hand off to installer.py with the same args.
REM
REM installer.py prints its own banner, owns its own prompts, and has
REM its own final pause via the trailing pause below -- so this script
REM does NOT print intro text and does NOT add a second pause.

title Batchline v4 -- Setup
cd /d "%~dp0"

set "PYEXE="

where py >nul 2>nul
if not errorlevel 1 (
  for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
)

if not defined PYEXE (
  where python >nul 2>nul
  if not errorlevel 1 (
    for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "PYEXE=%%P"
  )
)

if not defined PYEXE (
  echo Python for Windows not found on PATH or via the py launcher.
  echo Install Python 3.11+ then re-run installer.bat.
  echo   Store:  ms-windows-store://pdp/?productid=9NCVDN91XZQP
  echo   Web  :  https://www.python.org/downloads/windows/
  start "" "ms-windows-store://pdp/?productid=9NCVDN91XZQP"
  pause
  exit /b 1
)

"%PYEXE%" "%~dp0installer.py" %*
set "RC=%ERRORLEVEL%"

REM Single pause so a double-click run leaves the final installer
REM output visible. installer.py does not call pause itself.
pause
exit /b %RC%
