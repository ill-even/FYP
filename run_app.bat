@echo off
rem Double-click to start the PAKGEO desktop app (run setup_env.bat once first).
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo .venv not found -- run setup_env.bat first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m desktop %*
