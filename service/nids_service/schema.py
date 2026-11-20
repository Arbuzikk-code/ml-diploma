"""Схема входа: записи NetFlow-v2 (имена столбцов как в NF-CSE-CIC-IDS2018-v2).

Обязательны признаки manifest['features']; любые другие столбцы допускаются и в ответ не попадают, кроме сквозных полей
(PASSTHROUGH и параметр passthrough), которые возвращаются без изменений. Проверки:
- нет обязательного признака — ошибка всей пачки (InputSchemaError);
- пропуск (NaN), не число, бесконечность, отрицательное значение, нецелое значение в целом поле, выход за диапазон типа
  (preprocessing.FEATURE_DTYPES) — ошибка записи: она получает verdict «ошибка входных данных» и причину, остальные записи
  обрабатываются.
"""
import numpy as np
import pandas as pd

import preprocessing as prep

PASSTHROUGH = ['flow_id', 'IPV4_SRC_ADDR', 'L4_SRC_PORT', 'IPV4_DST_ADDR', 'L4_DST_PORT']


class InputSchemaError(ValueError):
    """Ошибка всей пачки; problems — перечень проблем (для ответа 422)."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__('; '.join(self.problems))


def check_columns(frame, features):
    if not isinstance(frame, pd.DataFrame):
        raise InputSchemaError(['вход должен быть таблицей записей'])
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise InputSchemaError([f'нет обязательного признака {c}' for c in missing])


def passthrough_columns(frame, extra=None):
    names = list(dict.fromkeys([*PASSTHROUGH, *(extra or [])]))
    return [c for c in names if c in frame.columns]


def validate_records(frame, features):
    """(числовые признаки как float64, причины ошибок по записям: '' — запись корректна). Индекс — позиционный 0…n−1."""
    n = len(frame)
    reasons = [[] for _ in range(n)]
    numeric = {}
    for column in features:
        raw = frame[column].reset_index(drop=True)
        if pd.api.types.is_bool_dtype(raw) or (raw.dtype == object and raw.map(lambda v: isinstance(v, bool)).any()):
            values = pd.to_numeric(raw.map(lambda v: np.nan if isinstance(v, bool) else v), errors='coerce')
            not_number = raw.map(lambda v: isinstance(v, bool)).to_numpy()
        else:
            values = pd.to_numeric(raw, errors='coerce')
            not_number = (raw.notna() & values.isna()).to_numpy()
        values = values.astype('float64')
        v = values.to_numpy()
        missing = raw.isna().to_numpy()
        checks = [(missing, 'пропуск'), (not_number, 'не число'), (np.isinf(v), 'бесконечность'), (v < 0, 'отрицательное значение')]
        dtype = np.dtype(prep.FEATURE_DTYPES.get(column, 'float64'))
        finite = np.isfinite(v)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            checks += [(finite & (v != np.floor(np.where(finite, v, 0))), f'нецелое значение в целом поле {dtype}'),
                       (finite & ((v > info.max) | (v < info.min)), f'значение вне диапазона {dtype}')]
        else:
            checks += [(finite & (np.abs(v) > np.finfo(dtype).max), f'значение вне диапазона {dtype}')]
        for mask, text in checks:
            for i in np.flatnonzero(mask):
                reasons[i].append(f'{column}: {text}')
        numeric[column] = values
    clean = pd.DataFrame(numeric)
    return clean, np.array(['; '.join(r) for r in reasons], dtype=object)
