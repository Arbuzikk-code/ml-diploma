"""Общие настройки проекта: пути, seed, цвета, сохранение таблиц и рисунков.

Флага RECOMPUTE здесь нет намеренно: его задаёт первая ячейка каждого ноутбука и передаёт явно
в cache.ModelCache / cache.table_cached (скрытых глобальных переменных в модулях нет).
"""
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap

RANDOM_STATE = 42
RAW_DIR = Path('data/raw')
PROCESSED_DIR = Path('data/processed')
FIGURES_DIR = Path('results/figures')
TABLES_DIR = Path('results/tables')
MODELS_DIR = Path('models')
DATA_FILE = RAW_DIR / 'NF-CSE-CIC-IDS2018-V2.parquet'
UNSW_FILE = RAW_DIR / 'NF-UNSW-NB15-V2.parquet'
CIC_NAME, UNSW_NAME = 'CSE-CIC-2018', 'UNSW-NB15'
REGISTRY_FILE = MODELS_DIR / 'final_registry.json'

COLOR_BENIGN = '#2a78d6'
COLOR_ATTACK = '#eb6834'
CMAP_DIVERGING = LinearSegmentedColormap.from_list('blue_orange', [COLOR_BENIGN, '#f2f1ed', COLOR_ATTACK])

# Каталоги создаются в корне репозитория (рядом с config.py), а не в текущем каталоге процесса: модули импортирует и сервис
_ROOT = Path(__file__).resolve().parent
for _path in (PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR):
    (_ROOT / _path).mkdir(parents=True, exist_ok=True)


def save_table(table, name):
    table.to_csv(TABLES_DIR / f'{name}.csv', encoding='utf-8-sig')


def save_figure(fig, name):
    fig.savefig(FIGURES_DIR / f'{name}.png', bbox_inches='tight')
