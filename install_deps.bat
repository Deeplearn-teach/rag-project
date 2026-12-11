@echo off
REM ============================================================
REM  install_deps.bat  --  install all Python dependencies
REM  (does NOT download Python / models; they are bundled)
REM
REM  - Self-healing: bootstraps pip if the portable Python lacks it
REM  - GPU-aware: auto picks CPU / CUDA torch based on nvidia-smi
REM ============================================================
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

set "PY=%~dp0portable_python\python.exe"
if not exist "%PY%" (
  echo [ERROR] portable_python\python.exe not found.
  echo Please keep the "portable_python" folder beside this script.
  pause
  exit /b 1
)

set "MIRROR=https://pypi.tuna.tsinghua.edu.cn/simple"

REM ---------- 0) ensure pip ----------
"%PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
  echo [0/4] pip not found -- bootstrapping pip ...
  if not exist "%~dp0_get-pip.py" (
    echo       downloading get-pip.py ...
    powershell -NoProfile -Command "try{Invoke-WebRequest -Uri 'https://bootstrap.pypa.io/get-pip.py' -OutFile '%~dp0_get-pip.py' -UseBasicParsing -TimeoutSec 90}catch{Invoke-WebRequest -Uri 'https://mirrors.aliyun.com/pypi/get-pip.py' -OutFile '%~dp0_get-pip.py' -UseBasicParsing -TimeoutSec 90}"
  )
  "%PY%" "%~dp0_get-pip.py" --no-warn-script-location -i %MIRROR%
  if errorlevel 1 ( echo [ERROR] pip bootstrap failed. & pause & exit /b 1 )
) else (
  echo [0/4] pip OK.
)
"%PY%" -m pip install --upgrade pip -i %MIRROR%

REM ---------- 1) detect NVIDIA GPU -> choose torch flavor ----------
set "TORCH_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
set "TORCH_FLAVOR=CPU (no NVIDIA GPU detected)"
where nvidia-smi >nul 2>&1
if not errorlevel 1 (
  nvidia-smi >nul 2>&1
  if not errorlevel 1 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu121"
    set "TORCH_FLAVOR=CUDA 12.1 (NVIDIA GPU detected)"
  )
)

echo.
echo [1/4] Installing torch -- %TORCH_FLAVOR% ...
"%PY%" -m pip install torch -i %TORCH_INDEX%
if errorlevel 1 ( echo [ERROR] torch install failed. & pause & exit /b 1 )

REM ---------- 2) other dependencies ----------
echo.
echo [2/4] Installing dependencies from requirements.txt ...
"%PY%" -m pip install -r "%~dp0requirements.txt" -i %MIRROR% --timeout 120
if errorlevel 1 ( echo [ERROR] dependency install failed. & pause & exit /b 1 )

REM ---------- 3) verify ----------
echo.
echo [3/4] Verifying key packages ...
"%PY%" -c "import streamlit, chromadb, torch, openai, numpy; from FlagEmbedding import BGEM3FlagModel, FlagReranker; import mistune; from langchain_text_splitters import MarkdownHeaderTextSplitter; print('OK: core deps importable'); print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"

echo.
echo ============================================================
echo  Done. Next: set your DeepSeek key, then run start_app.bat
echo ============================================================
pause
endlocal
