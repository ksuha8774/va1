@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_DATASETS_OFFLINE=1"
set "ANONYMIZED_TELEMETRY=False"
set "PYTHON_CMD=.venv\Scripts\python.exe"
if exist "%PYTHON_CMD%" goto setup
echo Создание окружения Python 3.10...
py -3.10 -m venv .venv 2>nul
if errorlevel 1 (
    python -c "import sys; sys.exit(sys.version_info[:2] != (3,10))" >nul 2>&1
    if errorlevel 1 (
        echo Нужен Python 3.10.11 x64. При установке добавьте Python в PATH.
        goto failed
    )
    python -m venv .venv
    if errorlevel 1 goto failed
)
:setup
echo ========================================================
echo  NLU Ticket System
echo ========================================================
echo.

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" > nul
        echo [OK] Created .env from .env.example
    ) else (
        echo [ERROR] .env.example not found.
        goto failed
    )
)
echo [OK] .env found

echo.
"%PYTHON_CMD%" -B -u scripts\open_web.py --setup-only
if errorlevel 1 goto failed

echo Checking Elasticsearch...
if exist "scripts\start_elasticsearch.ps1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\start_elasticsearch.ps1"
)
"%PYTHON_CMD%" -c "import urllib.request; urllib.request.urlopen('http://localhost:9200', timeout=3)" > nul 2>&1
if errorlevel 1 (
    echo [WARNING] Elasticsearch not available at localhost:9200
) else (
    echo [OK] Elasticsearch available
)

echo.
echo Starting NLU Ticket System...
"%PYTHON_CMD%" -B -u web_app.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo Запуск прерван. Проверьте сообщения выше.
if not defined NLU_NO_PAUSE pause
exit /b 1
