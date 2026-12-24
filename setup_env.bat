@echo off
rem Double-click to set up the Python environment (see setup_env.ps1).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_env.ps1" %*
pause
