@echo off
cd /d "%~dp0"
echo Starting TrafficAI at http://127.0.0.1:8001
echo Keep this window open while using the dashboard.
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8001
pause
