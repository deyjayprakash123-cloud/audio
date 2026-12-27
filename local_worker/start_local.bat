@echo off
cd /d "%~dp0\.."
echo Starting local GPU worker on port 8000...
start "IndicF5 GPU Worker" cmd /k "local_worker\.venv\Scripts\python.exe -m uvicorn worker:app --app-dir local_worker --host 0.0.0.0 --port 8000"
timeout /t 3 /nobreak >nul
echo Starting Cloudflare Tunnel (copy the https://*.trycloudflare.com URL into Render TTS_WORKER_URL)...
where cloudflared >nul 2>&1
if %errorlevel%==0 (
    start "Cloudflare Tunnel" cmd /k "cloudflared tunnel --url http://localhost:8000"
) else (
    start "Cloudflare Tunnel" cmd /k ""C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://localhost:8000"
)
