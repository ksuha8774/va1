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
"%PYTHON_CMD%" -B -u scripts\open_web.py %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo Запуск прерван. Проверьте сообщения выше.
if not defined NLU_NO_PAUSE pause
exit /b 1
