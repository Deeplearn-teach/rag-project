@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON=%~dp0portable_python\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"

set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

set ANONYMIZED_TELEMETRY=False
set CHROMA_TELEMETRY_IMPL=chromadb.telemetry.product.posthog.Posthog
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

REM set DEEPSEEK_API_KEY=sk-xxxx
REM set DEEPSEEK_MODEL=deepseek-chat

echo ==============================================
echo Markdown Offline RAG Knowledge Base
echo Python : %PYTHON%
echo URL    : http://127.0.0.1:8501
echo ==============================================

start "" cmd /c timeout /t 3 /nobreak >nul ^& start http://127.0.0.1:8501

"%PYTHON%" -m streamlit run "%~dp0web_ui.py" --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false

echo.
echo [App exited] If it failed, run install_deps.bat first.
pause
endlocal

