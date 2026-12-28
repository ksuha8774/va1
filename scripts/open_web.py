"""Запуск сервера и открытие браузера после готовности сайта."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys
from importlib.metadata import PackageNotFoundError, version
import subprocess
import time
from urllib.error import URLError
from urllib.request import build_opener, ProxyHandler
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    from config import cfg
    PORT = int(os.getenv("NLU_PANEL_PORT", "5001"))
except ValueError as exc:
    raise SystemExit(f"Проверьте числовые настройки в va1/.env. {exc}") from exc

URL = f"http://127.0.0.1:{PORT}/"
HTTP = build_opener(ProxyHandler({}))


def panel_status():
    try:
        with HTTP.open(URL + "api/status", timeout=2) as response:
            data = json.load(response)
        if (isinstance(data, dict) and data.get("project") == "schema-assistant"
                and data.get("format") == "domain/schema.py-v1" and data.get("ready") is True):
            return data
    except (URLError, OSError, ValueError):
        pass
    return None


def ready(status):
    return status is not None and status.get("training_device_selection") is True


def open_site(no_browser):
    print(f"Сайт готов: {URL}", flush=True)
    if not no_browser and not webbrowser.open(URL, new=2):
        print("Откройте адрес выше в браузере вручную.", flush=True)


def ensure_dependencies():
    if sys.version_info[:2] != (3, 10) or sys.maxsize < 2**32:
        raise RuntimeError("Нужен 64-разрядный Python 3.10.11. Проверьте окружение va1/.venv.")
    requirements = ROOT / "requirements.txt"
    for line in requirements.read_text(encoding="utf-8-sig").splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, expected = line.partition("==")
        if " @ " in name:
            name, url = name.split(" @ ", 1)
            expected = url.rsplit("/", 1)[-1].split("-")[1]
        try:
            if version(name).split("+")[0] == expected:
                continue
        except PackageNotFoundError:
            pass
        print("Установка зависимостей. При первом запуске нужен интернет.", flush=True)
        for args in (["install", "--upgrade", "pip==25.3", "setuptools==80.9.0", "wheel==0.45.1"],
                     ["install", "-r", str(requirements)], ["check"]):
            subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args],
                           cwd=ROOT, check=True)
        break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Только запустить сервер")
    parser.add_argument("--setup-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.setup_only:
        ensure_dependencies()
        return 0
    if not 1 <= PORT <= 65535 or PORT == cfg.PORT:
        raise RuntimeError("Укажите другой NLU_PANEL_PORT в va1/.env. Стандартные порты 5001 и 5000.")
    status = panel_status()
    if ready(status):
        open_site(args.no_browser)
        return 0
    if status is not None:
        print("Сейчас работает прежняя версия сервера без выбора GPU. "
              "Дождитесь окончания обучения и остановите сервер через Ctrl+C. "
              "Затем снова запустите «Открыть сайт.bat».", flush=True)
        return 1
    with socket.socket() as connection:
        connection.settimeout(2)
        if connection.connect_ex(("127.0.0.1", PORT)) == 0:
            for _ in range(10):
                if ready(panel_status()):
                    open_site(args.no_browser)
                    return 0
                time.sleep(0.5)
            print(f"Порт {PORT} занят. Освободите его или измените NLU_PANEL_PORT в va1/.env.")
            return 1

    ensure_dependencies()
    print("Запускаю панель. Для остановки нажмите Ctrl+C.", flush=True)
    process = subprocess.Popen([sys.executable, "-B", "-u", "eco_web_app.py"], cwd=ROOT)
    try:
        deadline = time.monotonic() + 180
        while not ready(panel_status()):
            if time.monotonic() >= deadline:
                print("Сервер не ответил за три минуты. Проверьте сообщения выше.")
                return 1
            if process.poll() is not None:
                # Второй запуск мог уступить порт уже загружающемуся серверу.
                if ready(panel_status()):
                    open_site(args.no_browser)
                    return 0
                print("Не удалось запустить сайт. Сообщение об ошибке находится выше.", flush=True)
                return process.returncode or 1
            time.sleep(1)
        open_site(args.no_browser)
        return process.wait()
    except KeyboardInterrupt:
        # Сервер получает Ctrl+C вместе с остальными процессами этого окна.
        print("\nОстановка сайта…", flush=True)
        return 0

    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError:
        sys.exit("Установка не завершена. Проверьте подключение к интернету и сообщения pip выше.")
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Ошибка запуска панели: {exc}")
