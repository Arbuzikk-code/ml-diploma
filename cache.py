"""Кеш обученных моделей и тяжёлых таблиц: повторный запуск не пересчитывает то, что не изменилось.

    cache = ModelCache(recompute=RECOMPUTE)
    model, fit_seconds = cache.fit({'name': ..., 'params': ..., 'data': data_fingerprint(X, y)}, lambda: make().fit(X, y))
    table = table_cached('valid_learning_curve', lambda: compute(), recompute=RECOMPUTE, key_parts={'data': data_fingerprint(X, y)})

recompute=True — всё считается заново и перезаписывает кеш; False — берётся сохранённое.
Время обучения при попадании в кеш берётся из .json, а не из загрузки модели: таблицы с «Обучение, с» остаются прежними.

Отпечаток данных (data_fingerprint) — SHA-1 от: формы и имён/типов столбцов, содержимого y целиком,
значений около 5 000 строк X, выбранных детерминированно (равномерно по позициям), и сумм по всем
числовым столбцам X. Хеш всего файла parquet не годится: он меняется при перепаковке файла без смены данных,
а хеш всей матрицы X медленный. Выборка строк плюс суммы столбцов ловят любое осмысленное изменение
данных (другая фильтрация, другой порядок строк, другой препроцессор).
"""
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from config import MODELS_DIR, TABLES_DIR


# ---------------------------------------------------------------------------
# Отпечаток данных
# ---------------------------------------------------------------------------
def hash_array(values):
    values = np.asarray(values)
    if values.dtype.kind in 'OUS':
        return pd.util.hash_array(values.astype(str).astype(object)).tobytes()
    return np.ascontiguousarray(values).tobytes()


def data_fingerprint(X, y=None, n_sample=5000):
    h = hashlib.sha1()
    h.update(repr(tuple(X.shape)).encode())
    n = X.shape[0]
    idx = np.unique(np.linspace(0, max(n - 1, 0), min(n, n_sample)).astype(np.int64))
    if sparse.issparse(X):
        X = X.tocsr()
        sub = X[idx]
        for part in (sub.data, sub.indices, sub.indptr):
            h.update(np.ascontiguousarray(part).tobytes())
        h.update(repr((X.nnz, float(np.sum(X.data, dtype='float64')))).encode())
    elif isinstance(X, pd.DataFrame):
        h.update('|'.join(f'{c}:{t}' for c, t in zip(X.columns, X.dtypes)).encode())
        h.update(pd.util.hash_pandas_object(X.iloc[idx], index=False).to_numpy().tobytes())
        sums = [np.sum(X[c].to_numpy(), dtype='float64') for c in X.columns if X[c].dtype.kind in 'fiub']
        h.update(np.asarray(sums, dtype='float64').tobytes())
    else:
        arr = np.asarray(X)
        h.update(np.ascontiguousarray(arr[idx]).tobytes())
        if arr.dtype.kind in 'fiub':
            h.update(repr(float(np.sum(arr, dtype='float64'))).encode())
    if y is not None:
        h.update(hash_array(y))
    return h.hexdigest()


def _slug(text):
    return re.sub(r'[^0-9A-Za-zА-Яа-я]+', '_', str(text)).strip('_')[:60] or 'model'


def _stable(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr)


# ---------------------------------------------------------------------------
# Кеш моделей
# ---------------------------------------------------------------------------
class Entry:
    """Запись кеша: models/<имя>__<хеш12>.joblib (модель), .json (ключ, время обучения, дата, замеры), __*.npz (предсказания)."""

    def __init__(self, stem, key_parts, models_dir):
        self.stem, self.key_parts, self.dir = stem, key_parts, Path(models_dir)
        self.model_path = self.dir / f'{stem}.joblib'
        self.meta_path = self.dir / f'{stem}.json'

    @property
    def meta(self):
        return json.loads(self.meta_path.read_text(encoding='utf-8')) if self.meta_path.exists() else None

    def write_meta(self, meta):
        self.meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=repr), encoding='utf-8')

    def update_meta(self, **fields):
        meta = self.meta or {}
        meta.update(fields)
        self.write_meta(meta)

    def arrays_path(self, tag):
        return self.dir / f'{self.stem}__{tag}.npz'

    def load_model(self):
        model = joblib.load(self.model_path)
        model._cache_stem = self.stem
        return model


class ModelCache:
    def __init__(self, recompute=False, models_dir=MODELS_DIR):
        self.recompute, self.models_dir = recompute, Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._fresh = set()          # записи, пересчитанные в этом запуске: при recompute=True второй раз не пересчитываются

    def entry(self, key_parts, name=None):
        digest = hashlib.sha1(_stable(key_parts).encode('utf-8')).hexdigest()[:12]
        return Entry(f'{_slug(name or key_parts.get("name", "model"))}__{digest}', key_parts, self.models_dir)

    def entry_for(self, model):
        stem = getattr(model, '_cache_stem', None)
        return None if stem is None else Entry(stem, None, self.models_dir)

    def is_hit(self, entry, need_model=True):
        if self.recompute and entry.stem not in self._fresh:
            return False
        meta = entry.meta
        return meta is not None and 'fit_seconds' in meta and (not need_model or entry.model_path.exists())

    def fit(self, key_parts, make_and_fit, name=None, store_model=True):
        """(модель, время обучения). make_and_fit() возвращает обученную модель; при попадании модель грузится из файла
        (store_model=False — модель не хранится и не грузится: в кеше только метаданные и предсказания)."""
        entry = self.entry(key_parts, name)
        if self.is_hit(entry, need_model=store_model):
            return (entry.load_model() if store_model else None), entry.meta['fit_seconds']
        for old in entry.dir.glob(f'{entry.stem}__*.npz'):
            old.unlink()                                       # предсказания старой модели недействительны
        start = time.perf_counter()
        model = make_and_fit()
        seconds = time.perf_counter() - start
        entry.write_meta({'key_parts': key_parts, 'fit_seconds': seconds, 'created': datetime.now().isoformat(timespec='seconds'),
                          'params': re.sub(r'\s+', ' ', repr(model)), 'predict': {}})
        if store_model:
            joblib.dump(model, entry.model_path)
        self._fresh.add(entry.stem)
        model._cache_stem = entry.stem
        return model, seconds


def fit_cached(key_parts, make_and_fit, *, recompute=False, models_dir=MODELS_DIR, name=None):
    """Одноразовый вариант без объекта ModelCache."""
    return ModelCache(recompute, models_dir).fit(key_parts, make_and_fit, name)


# ---------------------------------------------------------------------------
# Кеш таблиц и массивов
# ---------------------------------------------------------------------------
CACHE_LOG = []           # события кеша таблиц в этом процессе: (имя, событие) — для проверки «что пересчиталось»


def _log(name, event):
    CACHE_LOG.append((name, event))
    print(f'[кеш] {name}: {event}')


def key_digest(key_parts):
    """SHA-1 ключа кеша (отпечатки данных, моделей, параметров) — тот же способ, что у моделей и массивов."""
    return hashlib.sha1(_stable(key_parts).encode('utf-8')).hexdigest()


def table_cached(name, compute, *, recompute=False, index_col=None, key_parts=None, tables_dir=TABLES_DIR):
    """results/tables/<name>.csv есть и recompute=False — читаем; иначе считаем и сохраняем (как save_table).
    index_col — как в pd.read_csv: для таблиц с MultiIndex, например [0, 1].

    key_parts — от чего зависит таблица (отпечатки данных через data_fingerprint, _cache_stem моделей, параметры).
    Если задан, рядом с CSV хранится <name>.key.json с SHA-1 ключа: ключ не совпал — таблица пересчитывается.
    CSV, сохранённый до появления ключей (файла .key.json нет), принимается один раз как действительный, и ключ дописывается:
    так текущий кеш не пересчитывается при переходе на ключи. Без key_parts поведение прежнее (только по имени файла)."""
    path = Path(tables_dir) / f'{name}.csv'
    key_path = Path(tables_dir) / f'{name}.key.json'
    digest = None if key_parts is None else key_digest(key_parts)
    if path.exists() and not recompute:
        if digest is None:
            return pd.read_csv(path, encoding='utf-8-sig', index_col=index_col)
        if not key_path.exists():
            key_path.write_text(json.dumps({'sha1': digest, 'key_parts': json.loads(_stable(key_parts))}, ensure_ascii=False, indent=1),
                                encoding='utf-8')
            _log(name, 'CSV без ключа принят как действительный, ключ дописан')
            return pd.read_csv(path, encoding='utf-8-sig', index_col=index_col)
        if json.loads(key_path.read_text(encoding='utf-8')).get('sha1') == digest:
            return pd.read_csv(path, encoding='utf-8-sig', index_col=index_col)
        _log(name, 'ключ не совпал (изменились данные или модели) — пересчёт')
    elif recompute:
        _log(name, 'RECOMPUTE — пересчёт')
    else:
        _log(name, 'CSV нет — расчёт')
    table = compute()
    table.to_csv(path, encoding='utf-8-sig')
    if digest is not None:
        key_path.write_text(json.dumps({'sha1': digest, 'key_parts': json.loads(_stable(key_parts))}, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    return table


def arrays_cached(name, compute, *, key_parts=None, recompute=False, models_dir=MODELS_DIR):
    """Словарь массивов (npz) для промежуточных результатов: расстояния до соседей, бутстреп-выборки.
    key_parts (например, отпечатки данных) входят в имя файла: данные изменились — старый файл не подойдёт."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(_stable(key_parts or {}).encode('utf-8')).hexdigest()[:12]
    path = models_dir / f'{_slug(name)}__{digest}.npz'
    if path.exists() and not recompute:
        with np.load(path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    arrays = {k: np.asarray(v) for k, v in compute().items()}
    np.savez(path, **arrays)
    return arrays
