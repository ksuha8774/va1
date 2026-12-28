"""Локальная панель активной предметной области."""
import os
from config import cfg
from schema_web_app import app
if __name__ == '__main__':
    import uvicorn
    if int(os.getenv('NLU_PANEL_PORT','5001')) == cfg.PORT:
        raise SystemExit('Для панели и исходного приложения нужны разные порты.')
    uvicorn.run(app,host='127.0.0.1',port=int(os.getenv('NLU_PANEL_PORT','5001')))
