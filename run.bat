@echo off
REM ---------------------------------------------------------------
REM  Wildlife Poaching Alert System - launcher (Windows)
REM  Starts the FastAPI backend which also serves the dashboard.
REM  Open http://localhost:8000 in your browser.
REM ---------------------------------------------------------------
setlocal

REM Default to simulation mode (works without ML model / torch).
REM For real detection:  set ALERT_MODE=inference
if "%ALERT_MODE%"=="" set ALERT_MODE=simulation
if "%ALERT_INTERVAL%"=="" set ALERT_INTERVAL=4

echo.
echo  Wildlife Poaching Alert System
echo  Mode: %ALERT_MODE%   Interval: %ALERT_INTERVAL%s
echo  Open http://localhost:8000
echo.

REM Try the project's venv first, then fall back to system python.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
) else (
    python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
)

endlocal
