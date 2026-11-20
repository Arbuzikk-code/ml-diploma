"""Производительность сервиса (глава 4 ВКР): пропускная способность classify и задержка POST /classify.

    python service/benchmarks/perf.py            (из корня репозитория)

- classify: пачки 1, 100, 10 000, 100 000 записей; потоки процессора «все» и «1» (evaluation.limit_threads);
- POST /classify (fastapi.testclient — без сети, с сериализацией JSON): пачки 1, 1 000, 10 000;
- 7 повторов после прогрева, медиана / минимум / максимум; пиковая память процесса;
- записи — строки test раздела 10.5 (models/system/reference_test.parquet), выборка с возвращением;
- результат и окружение (процессор, ОЗУ, версии) — results/tables/service_perf.csv.
"""
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

SERVICE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_DIR))

import nids_service  # noqa: E402
from nids_service import classify, load_model  # noqa: E402
from nids_service.api import create_app, to_records  # noqa: E402

from evaluation import limit_threads, time_calls  # noqa: E402

REPEATS = 7
CLASSIFY_SIZES = [1, 100, 10_000, 100_000]
API_SIZES = [1, 1_000, 10_000]
MODES = {'все потоки': None, '1 поток': 1}
OUT = nids_service.REPO_ROOT / 'results' / 'tables' / 'service_perf.csv'


def cpu_name():
    if platform.system() == 'Windows':
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def peak_memory_mb():
    info = psutil.Process().memory_info()
    return getattr(info, 'peak_wset', info.rss) / 2 ** 20


def main():
    model = load_model()
    ref = pd.read_parquet(nids_service.REPO_ROOT / 'models' / 'system' / 'reference_test.parquet')
    ref = ref.drop(columns=[c for c in ref.columns if c.startswith('code_') or c in ('score_l1', 'Attack')])
    rng = np.random.default_rng(42)
    batches = {n: ref.iloc[rng.integers(0, len(ref), n)].reset_index(drop=True) for n in sorted(set(CLASSIFY_SIZES + API_SIZES))}
    rows = []
    memory_before = peak_memory_mb()
    for mode, n_threads in MODES.items():
        with limit_threads(list(model.models.values()), n_threads):
            for n in CLASSIFY_SIZES:
                times = time_calls(lambda: classify(batches[n]), REPEATS, warmup=1)
                rows.append({'Испытание': 'classify', 'Режим потоков': mode, 'Записей в пачке': n, 'Повторов': REPEATS,
                             'Медиана, с': np.median(times), 'Мин., с': times.min(), 'Макс., с': times.max(),
                             'Записей в секунду (медиана)': n / np.median(times)})
                print(f'classify {mode:<10} {n:>7}: {np.median(times):.4f} с, {n / np.median(times):,.0f} записей/с')
    memory_classify = peak_memory_mb()
    from fastapi.testclient import TestClient
    with TestClient(create_app(max_records=100_000)) as client:
        for n in API_SIZES:
            payload = {'records': to_records(batches[n])}
            response = client.post('/classify', json=payload)
            assert response.status_code == 200 and len(response.json()['results']) == n
            times = time_calls(lambda: client.post('/classify', json=payload), REPEATS, warmup=1)
            rows.append({'Испытание': 'POST /classify (TestClient, JSON)', 'Режим потоков': 'все потоки', 'Записей в пачке': n,
                         'Повторов': REPEATS, 'Медиана, с': np.median(times), 'Мин., с': times.min(), 'Макс., с': times.max(),
                         'Записей в секунду (медиана)': n / np.median(times)})
            print(f'POST /classify {n:>7}: {np.median(times) * 1000:.1f} мс')
    memory_total = peak_memory_mb()
    env = {'Процессор': cpu_name(), 'Логических потоков': os.cpu_count(), 'ОЗУ, ГБ': round(psutil.virtual_memory().total / 2 ** 30, 1),
           'ОС': platform.platform(), 'Python': platform.python_version(),
           **{f'{k}': v for k, v in nids_service.model.installed_versions(['numpy', 'pandas', 'sklearn', 'lightgbm', 'fastapi']).items()},
           'Пиковая память до испытаний, МБ': round(memory_before, 1), 'Пиковая память после classify, МБ': round(memory_classify, 1),
           'Пиковая память процесса, МБ': round(memory_total, 1), 'Версия модели': model.version}
    table = pd.DataFrame(rows)
    for key, value in env.items():
        table[key] = value
    table.to_csv(OUT, index=False, encoding='utf-8-sig')
    print(f'сохранено: {OUT}; пиковая память {memory_total:.0f} МБ')


if __name__ == '__main__':
    main()
