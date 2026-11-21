"""Запуск конвейера ВКР без Jupyter: ноутбуки 01 → 05 по порядку.

    python run_pipeline.py                 # 01→05, флаг RECOMPUTE остаётся таким, как задан в ноутбуках (обычно False)
    python run_pipeline.py --recompute     # полный пересчёт: на время прогона RECOMPUTE = True, после — прежнее значение
    python run_pipeline.py --from 03       # начиная с 03_multiclass.ipynb
    python run_pipeline.py --only 05       # только один ноутбук
    python run_pipeline.py --dry-run       # показать план и ничего не запускать

Каждый ноутбук выполняется целиком (nbconvert --execute --inplace) в том же интерпретаторе, из которого запущен скрипт,
и сохраняет выходы в файл. Первый же упавший этап останавливает конвейер: код возврата 1, в консоль печатается хвост
сообщения об ошибке. Успешный прогон всех этапов — код возврата 0.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ['01_eda_preprocessing.ipynb', '02_binary.ipynb', '03_multiclass.ipynb',
             '04_interpretation_transfer.ipynb', '05_cascade_conclusions.ipynb']
FLAG = 'RECOMPUTE ='


def set_recompute(path, value):
    """Поставить RECOMPUTE = value во всех ячейках ноутбука. Возвращает прежнее значение (None — флага не было)."""
    notebook = json.loads(path.read_text(encoding='utf-8'))
    previous = None
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for index, line in enumerate(cell['source']):
            stripped = line.strip()
            if stripped.startswith(FLAG):
                previous = stripped.split('=')[1].strip()
                indent = line[:len(line) - len(line.lstrip())]
                cell['source'][index] = f'{indent}{FLAG} {value}\n'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    return previous


def select(names, only=None, start=None):
    """Отбор ноутбуков: --only оставляет один, --from отбрасывает всё до указанного."""
    if only:
        matched = [name for name in names if name.startswith(only)]
        if not matched:
            raise SystemExit(f'нет ноутбука, начинающегося с {only!r}; есть: {", ".join(names)}')
        return matched[:1]
    if start:
        index = next((i for i, name in enumerate(names) if name.startswith(start)), None)
        if index is None:
            raise SystemExit(f'нет ноутбука, начинающегося с {start!r}; есть: {", ".join(names)}')
        return names[index:]
    return names


def run_notebook(name, timeout, recompute):
    """Выполнить ноутбук. recompute: None — не трогать флаг, или True/False — выставить на время прогона."""
    path = ROOT / name
    previous = set_recompute(path, recompute) if recompute is not None else None
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, '-m', 'jupyter', 'nbconvert', '--to', 'notebook', '--execute', '--inplace',
             f'--ExecutePreprocessor.timeout={timeout}', name],
            cwd=str(ROOT), capture_output=True, text=True, encoding='utf-8', errors='replace')
    finally:
        if previous is not None:
            set_recompute(path, previous)
    return result, time.perf_counter() - started


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='python run_pipeline.py',
        description='Последовательный запуск ноутбуков ВКР (01 → 05) с остановкой на первой ошибке.')
    parser.add_argument('--recompute', dest='recompute', action='store_true',
                        help='полный пересчёт: RECOMPUTE = True на время прогона (после — прежнее значение)')
    parser.add_argument('--no-recompute', dest='recompute', action='store_false',
                        help='брать результаты из кеша: RECOMPUTE = False на время прогона')
    parser.set_defaults(recompute=None)
    parser.add_argument('--only', metavar='НОМЕР', help='выполнить один ноутбук, например 05 или 05_cascade')
    parser.add_argument('--from', dest='start', metavar='НОМЕР', help='начать с ноутбука, например 03')
    parser.add_argument('--timeout', type=int, default=28800, metavar='СЕК',
                        help='таймаут на один ноутбук, по умолчанию 28800 с (8 ч)')
    parser.add_argument('--dry-run', action='store_true', help='показать план и не запускать')
    args = parser.parse_args(argv)

    try:
        names = select(NOTEBOOKS, args.only, args.start)
    except SystemExit as error:
        print(error)
        return 2

    mode = {None: 'как задано в ноутбуках', True: 'RECOMPUTE = True (полный пересчёт)',
            False: 'RECOMPUTE = False (из кеша)'}[args.recompute]
    print(f'Python: {sys.version.split()[0]} ({sys.executable})')
    print(f'Флаг: {mode}; таймаут на ноутбук: {args.timeout} с')
    print('План: ' + ' → '.join(name.split("_")[0] for name in names))

    if args.dry_run:
        for name in names:
            print(f'  {name}')
        print('Проверка режима --dry-run: ничего не запущено')
        return 0

    total_started = time.perf_counter()
    results = []
    for position, name in enumerate(names, start=1):
        print(f'\n[{position}/{len(names)}] {name} — старт', flush=True)
        result, seconds = run_notebook(name, args.timeout, args.recompute)
        ok = result.returncode == 0
        results.append((name, ok, seconds))
        print(f'[{position}/{len(names)}] {name} — {"готово" if ok else "ОШИБКА"}, {_duration(seconds)}', flush=True)
        if not ok:
            tail = (result.stderr or result.stdout or '').strip().splitlines()[-25:]
            print('\n'.join(tail) if tail else 'вывод пуст: проверьте, установлен ли nbconvert и ipykernel')
            print(f'\nКонвейер остановлен на {name}. Предыдущие этапы сохранены.')
            return 1

    total = time.perf_counter() - total_started
    print('\nИтог:')
    for name, ok, seconds in results:
        print(f'  {"ok" if ok else "fail"}  {name:38s} {_duration(seconds):>10}')
    print(f'  всего {"":38s} {_duration(total):>10}')
    return 0


def _duration(seconds):
    seconds = int(round(seconds))
    if seconds < 60:
        return f'{seconds} с'
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f'{minutes} мин {seconds:02d} с'
    hours, minutes = divmod(minutes, 60)
    return f'{hours} ч {minutes:02d} мин'


if __name__ == '__main__':
    sys.exit(main())
