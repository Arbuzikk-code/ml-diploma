"""HTTP API (FastAPI): POST /classify, GET /health, GET /model.

Запуск из каталога service/:  uvicorn nids_service.api:app --host 127.0.0.1 --port 8000
Настройки — переменные окружения NIDS_MANIFEST (путь к manifest) и NIDS_MAX_RECORDS (наибольший размер пачки, 100 000).
Модели грузятся при старте. Ошибки входа — 422 с перечнем проблем: {"detail": {"error": ..., "problems": [...]}}.
"""
import os
from contextlib import asynccontextmanager
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .core import ERROR_VERDICT, classify
from .model import load_model, model_summary
from .schema import InputSchemaError

DEFAULT_MAX_RECORDS = 100_000


class ClassifyRequest(BaseModel):
    records: list[dict[str, Any]] = Field(..., description='записи NetFlow-v2: обязательны признаки manifest["features"]')
    alpha: Optional[float] = Field(None, description='уровень FPR порога τ1; по умолчанию — основной из manifest')
    passthrough: Optional[list[str]] = Field(None, description='дополнительные сквозные столбцы')


def to_records(frame):
    """DataFrame → список словарей JSON (NaN → null, типы numpy → типы Python)."""
    clean = frame.astype(object).where(frame.notna(), None)
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()} for row in clean.to_dict(orient='records')]


def create_app(manifest_path=None, max_records=None):
    manifest_path = manifest_path or os.environ.get('NIDS_MANIFEST') or None
    max_records = int(max_records or os.environ.get('NIDS_MAX_RECORDS', DEFAULT_MAX_RECORDS))

    @asynccontextmanager
    async def lifespan(app):
        load_model(manifest_path)                  # модели — один раз при старте
        yield

    app = FastAPI(title='NIDS: классификатор сетевых потоков', version='1.0', lifespan=lifespan)

    def problem(problems, status=422):
        raise HTTPException(status_code=status, detail={'error': 'ошибка входных данных', 'problems': list(problems)})

    @app.post('/classify')
    def classify_endpoint(request: ClassifyRequest):
        if not request.records:
            problem(['пустая пачка: нужна хотя бы одна запись'])
        if len(request.records) > max_records:
            problem([f'в пачке {len(request.records)} записей, допустимо не больше {max_records}'])
        frame = pd.DataFrame.from_records(request.records)
        try:
            result = classify(frame, alpha=request.alpha, manifest_path=manifest_path, passthrough=request.passthrough)
        except InputSchemaError as error:
            problem(error.problems)
        model = load_model(manifest_path)
        return {'results': to_records(result), 'model_version': model.version, 'alpha': float(result['alpha'].iloc[0]),
                'n_errors': int((result['verdict'] == ERROR_VERDICT).sum())}

    @app.get('/health')
    def health():
        model = load_model(manifest_path)
        return {'status': 'ok', 'model_version': model.version}

    @app.get('/model')
    def model_info():
        return model_summary(manifest_path)

    app.state.max_records = max_records
    return app


app = create_app()
