"""Общие данные испытаний сервиса. Запуск из корня репозитория или из service/:  python -m pytest service/tests -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SERVICE_DIR = Path(__file__).resolve().parents[1]
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

import nids_service  # noqa: E402

REPO = nids_service.REPO_ROOT
REFERENCE = REPO / 'models' / 'system' / 'reference_test.parquet'       # строки и ответы 10.5 (создаёт ноутбук 05, раздел 10.8)
RAW_FILE = REPO / 'data' / 'raw' / 'NF-CSE-CIC-IDS2018-V2.parquet'
RAW_SAMPLE = 50_000


def answer_codes(result, classes, unknown_label):
    """Коды ответа (как в разделе 10): 0 — норма, 1…9 — тип атаки, len(classes) — «тип не определён»; −1 — ошибка входа."""
    codes = np.full(len(result), -1, dtype='int64')
    codes[result['verdict'].to_numpy() == 'норма'] = 0
    unknown = result['type_status'].to_numpy() == unknown_label
    codes[unknown] = len(classes)
    typed = result['type_status'].to_numpy() == 'тип определён'
    codes[typed] = [classes.index(t) for t in result.loc[typed, 'attack_type']]
    return codes


@pytest.fixture(scope='session')
def model():
    return nids_service.load_model()


@pytest.fixture(scope='session')
def reference():
    if not REFERENCE.exists():
        pytest.skip('нет models/system/reference_test.parquet: выполните ноутбук 05 (раздел 10.8)')
    return pd.read_parquet(REFERENCE)


@pytest.fixture(scope='session')
def features(model):
    return model.manifest['features']


@pytest.fixture(scope='session')
def sample(reference):
    """5 000 строк test с атаками и нормой — для быстрых проверок."""
    return reference.sample(5_000, random_state=42).reset_index(drop=True)


@pytest.fixture(scope='session')
def raw_sample():
    """50 000 случайных записей сырого файла: чтение потоком пачками по 1 млн строк, без загрузки всего файла (в файле одна
    группа строк на 17,1 млн записей, поэтому чтение по группам строк сводится к чтению пачками)."""
    if not RAW_FILE.exists():
        pytest.skip('нет сырого файла data/raw/NF-CSE-CIC-IDS2018-V2.parquet')
    import pyarrow.parquet as pq
    f = pq.ParquetFile(RAW_FILE)
    rows = np.sort(np.random.default_rng(42).choice(f.metadata.num_rows, RAW_SAMPLE, replace=False))
    parts, start = [], 0
    for batch in f.iter_batches(batch_size=1_000_000):
        take = rows[(rows >= start) & (rows < start + len(batch))] - start
        if len(take):
            parts.append(batch.take(take).to_pandas())
        start += len(batch)
    return pd.concat(parts, ignore_index=True)
