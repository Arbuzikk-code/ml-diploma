"""Обучение моделей раздела 6: реестр алгоритмов, подбор гиперпараметров на validation, балансировка классов.

    specs = model_specs()                                     # шесть алгоритмов: фабрика, данные, пространство поиска
    trials, best = random_search(specs['LightGBM'], X_train, y_train, X_val, y_val, strata=attack_train,
                                 cache=TABLES_DIR / 'tuning_lightgbm.csv')
    model = specs['LightGBM'].make(**best)                    # дальше — ev.evaluate(model, ...) на полном train

Правила (раздел 2): всё, что учится на данных, — только на train; гиперпараметры выбираются по validation;
test в подборе не участвует. Подбор идёт на стратифицированной подвыборке train: полный перебор на 1,4 млн
строк занял бы часы, а для сравнения настроек подвыборки достаточно. Лучшая настройка затем обучается на всём train.
"""
import ast
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from evaluation import attack_scores, binary_metrics

RANDOM_STATE = 42


@dataclass
class ModelSpec:
    """Описание алгоритма для обучения и подбора.

    make(**params) — новая модель с заданными гиперпараметрами поверх фиксированных;
    data — какое представление признаков нужно: 'tree' (как есть) или 'linear' (log1p, scaler, one-hot);
    space — распределения гиперпараметров для случайного поиска;
    n_iter, sample_size — бюджет подбора: число попыток и размер подвыборки train (None — весь train).
    """
    name: str
    make: Callable
    data: str
    space: dict = field(default_factory=dict)
    n_iter: int = 20
    sample_size: int | None = 300_000


def _mlp(**params):
    if 'hidden_layer_sizes' in params:
        params['hidden_layer_sizes'] = tuple(params['hidden_layer_sizes'])
    return MLPClassifier(early_stopping=True, random_state=RANDOM_STATE, **params)


def _lightgbm(device='cpu', **params):
    return LGBMClassifier(device_type=device, random_state=RANDOM_STATE, verbose=-1, n_jobs=-1, **params)


def _xgboost(device='cpu', **params):
    """XGBoost с теми же именами гиперпараметров, что у LightGBM.

    Рост по листьям (grow_policy='lossguide') — как у LightGBM, поэтому num_leaves → max_leaves, а глубина не ограничена.
    min_child_samples → min_child_weight: у XGBoost это сумма гессианов в листе, а не число строк. Для логистической
    потери гессиан строки не больше 0,25, поэтому то же числовое значение у XGBoost ограничивает лист строже.
    Точного соответствия нет, это приближение.
    subsample_freq у XGBoost нет: подвыборка строк берётся на каждой итерации (у LightGBM freq = 1 — то же самое).
    """
    params = dict(params)
    params.pop('subsample_freq', None)
    if 'num_leaves' in params:
        params['max_leaves'] = params.pop('num_leaves')
    if 'min_child_samples' in params:
        params['min_child_weight'] = params.pop('min_child_samples')
    return XGBClassifier(tree_method='hist', device=device, grow_policy='lossguide', max_depth=0, max_bin=255,
                         enable_categorical=True, n_jobs=-1, random_state=RANDOM_STATE, **params)


def boosting_specs(device='cpu'):
    """LightGBM и XGBoost для честного сравнения: одно пространство поиска, один бюджет, один seed случайного поиска.

    Пространство и бюджет берутся из model_specs()['LightGBM'], поэтому ParameterSampler выдаёт обоим одни и те же
    наборы значений. device — 'cpu' или 'cuda' (LightGBM из pip-сборки CUDA не поддерживает).
    """
    base = model_specs()['LightGBM']
    return {
        'LightGBM': ModelSpec('LightGBM', lambda **p: _lightgbm(device, **p), 'tree', base.space, base.n_iter, base.sample_size),
        'XGBoost': ModelSpec('XGBoost', lambda **p: _xgboost(device, **p), 'tree', base.space, base.n_iter, base.sample_size),
    }


def model_specs(random_state=RANDOM_STATE):
    """Шесть алгоритмов плана в порядке от быстрых к медленным."""
    rs = random_state
    return {
        'Logistic Regression': ModelSpec(
            'Logistic Regression', lambda **p: LogisticRegression(max_iter=2000, random_state=rs, **p), 'linear',
            # F1 почти не зависит от C (первый перебор: одинаков при C = 1 и C = 18) — хватает 6 попыток
            {'C': loguniform(1e-3, 1e3)}, n_iter=6, sample_size=None),
        'Decision Tree': ModelSpec(
            'Decision Tree', lambda **p: DecisionTreeClassifier(random_state=rs, **p), 'tree',
            {'max_depth': [8, 12, 16, 20, 25, 30, None], 'min_samples_leaf': [1, 2, 5, 10, 20, 50],
             'criterion': ['gini', 'entropy'], 'max_features': [None, 0.5, 'sqrt']},
            n_iter=25, sample_size=None),
        'Random Forest': ModelSpec(
            'Random Forest', lambda **p: RandomForestClassifier(n_jobs=-1, random_state=rs, **p), 'tree',
            {'n_estimators': [100, 200, 300], 'max_depth': [None, 20, 30], 'min_samples_leaf': [1, 2, 5],
             'max_features': ['sqrt', 0.3, 0.5], 'criterion': ['gini', 'entropy']},
            n_iter=15, sample_size=300_000),
        'LightGBM': ModelSpec(
            'LightGBM', lambda **p: LGBMClassifier(random_state=rs, verbose=-1, n_jobs=-1, **p), 'tree',
            {'n_estimators': randint(200, 1200), 'learning_rate': loguniform(0.02, 0.3), 'num_leaves': randint(15, 256),
             'min_child_samples': randint(5, 200), 'subsample': uniform(0.6, 0.4), 'subsample_freq': [1],
             'colsample_bytree': uniform(0.5, 0.5), 'reg_lambda': loguniform(1e-3, 10)},
            # Поверхность качества плоская (раздел 6.3): для сравнения настроек хватает подвыборки,
            # лучшая настройка затем обучается на всём train
            n_iter=25, sample_size=300_000),
        'Linear SVM': ModelSpec(
            'Linear SVM', lambda **p: LinearSVC(random_state=rs, **p), 'linear',
            {'C': loguniform(1e-3, 1e2)}, n_iter=6, sample_size=None),
        'MLP': ModelSpec(
            'MLP', _mlp, 'linear',
            {'hidden_layer_sizes': [(64,), (128,), (64, 32), (128, 64), (128, 64, 32)],
             'alpha': loguniform(1e-6, 1e-2), 'learning_rate_init': loguniform(1e-4, 1e-2), 'batch_size': [256, 512, 1024]},
            n_iter=10, sample_size=300_000),
    }


def multiclass_specs(random_state=RANDOM_STATE, stabilize_lgbm=True):
    """Те же шесть алгоритмов для многоклассовой задачи (раздел 7): фабрики и пространства поиска как в model_specs(), кроме LightGBM.

    Все шесть работают с несколькими классами без изменений: логистическая регрессия — мультиномиальная, LinearSVC — «один против
    остальных», LightGBM строит по дереву на класс на каждой итерации (поэтому обучается заметно медленнее бинарного).
    stabilize_lgbm=True (по умолчанию) меняет пространство LightGBM из-за расхождения, найденного в 7.2: в softmax-потере листья с
    крошечной суммой гессианов при reg_lambda ≈ 0 дают значения до 1e7. Добавлен min_child_weight (0,001–10), нижняя граница
    reg_lambda поднята с 0,001 до 0,1. Бинарное пространство model_specs() не меняется."""
    specs = model_specs(random_state)
    if stabilize_lgbm:
        specs['LightGBM'].space = {**specs['LightGBM'].space, 'min_child_weight': loguniform(1e-3, 10), 'reg_lambda': loguniform(0.1, 10)}
    return specs


# ---------------------------------------------------------------------------
# Подвыборки и балансировка
# ---------------------------------------------------------------------------
def take(X, rows):
    """Строки по позициям для DataFrame, ndarray и разреженной матрицы."""
    return X.iloc[rows] if hasattr(X, 'iloc') else X[rows]


def stratified_rows(strata, size, random_state=RANDOM_STATE):
    """Позиции стратифицированной подвыборки (по Attack, чтобы редкие атаки не пропали). None — все строки."""
    positions = np.arange(len(strata))
    if size is None or size >= len(strata):
        return positions
    rows, _ = train_test_split(positions, train_size=size, stratify=np.asarray(strata), random_state=random_state)
    return np.sort(rows)


def capped_rows(strata, cap_per_class, random_state=RANDOM_STATE):
    """Позиции подвыборки для многоклассового подбора: все строки классов, у которых их не больше cap_per_class,
    и случайные cap_per_class строк остальных. Стратификация по доле оставила бы у редких классов десятки строк."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(random_state)
    parts = []
    for cls in np.unique(strata):
        rows = np.flatnonzero(strata == cls)
        parts.append(rows if len(rows) <= cap_per_class else rng.choice(rows, size=cap_per_class, replace=False))
    return np.sort(np.concatenate(parts))


def undersample_rows(y, ratio=1.0, random_state=RANDOM_STATE):
    """Все атаки и случайная часть нормы: нормы в ratio раз больше, чем атак."""
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)
    attacks, benign = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = rng.choice(benign, size=min(len(benign), int(len(attacks) * ratio)), replace=False)
    return np.sort(np.concatenate([attacks, keep]))


def smote(X, y, ratio=1.0, random_state=RANDOM_STATE):
    """SMOTE: синтетические атаки до доли ratio от нормы. Только для train — в оценку синтетика попасть не должна."""
    return SMOTE(sampling_strategy=ratio, random_state=random_state).fit_resample(X, np.asarray(y))


# ---------------------------------------------------------------------------
# Подбор гиперпараметров
# ---------------------------------------------------------------------------
def _plain(value):
    """numpy-скаляры → обычные числа, чтобы параметры читались и сохранялись в CSV."""
    return value.item() if isinstance(value, np.generic) else value


FINGERPRINT_COLUMN = 'Отпечаток подбора'


def _space_repr(space):
    """Устойчивое описание пространства поиска: у распределений scipy repr содержит адрес в памяти, поэтому — имя и параметры."""
    def one(value):
        if hasattr(value, 'dist') and hasattr(value, 'args'):
            return f'{value.dist.name}{tuple(value.args)}{dict(sorted(value.kwds.items()))}'
        return repr(list(value)) if isinstance(value, (list, tuple, range)) else repr(value)
    return repr({key: one(value) for key, value in sorted(space.items())})


def search_fingerprint(X_fit, y_fit, X_val, y_val, space, n_iter, random_state):
    """SHA-1 условий подбора: подвыборка train, validation, пространство поиска, число попыток и seed."""
    from cache import data_fingerprint, key_digest
    return key_digest({'fit': data_fingerprint(X_fit, y_fit), 'val': data_fingerprint(X_val, y_val), 'space': _space_repr(space),
                       'n_iter': int(n_iter), 'random_state': random_state})


def random_search(spec, X_train, y_train, X_val, y_val, strata=None, n_iter=None, sample_size=None,
                  scoring='F1', random_state=RANDOM_STATE, cache=None, refresh=False, scorer=None, sort_by=None, sample_rows=None):
    """Случайный поиск: каждая настройка обучается на подвыборке train и оценивается на всём validation.

    Возвращает (trials, best_params): таблицу попыток, отсортированную по scoring, и лучшие параметры.
    cache — CSV с попытками и столбцом «Отпечаток подбора» (SHA-1 подвыборки train, validation, пространства поиска, n_iter и seed).
    Файл есть, refresh=False и отпечаток совпал — подбор не повторяется (полный перебор долгий); отпечаток не совпал —
    предупреждение и подбор заново. CSV, сохранённый до появления отпечатка, принимается один раз как действительный,
    и отпечаток дописывается в файл.
    scorer(y_true, y_pred) -> dict метрик и sort_by (список столбцов, по убыванию) — для других задач, например многоклассовой:
    без них считаются бинарные метрики. sample_rows — готовые позиции подвыборки train (вместо стратифицированной).
    """
    n_iter = n_iter or spec.n_iter
    sample_size = spec.sample_size if sample_size is None else sample_size
    y_train, y_val = np.asarray(y_train), np.asarray(y_val)
    rows = (stratified_rows(y_train if strata is None else strata, sample_size, random_state) if sample_rows is None
            else np.asarray(sample_rows))
    X_fit, y_fit = take(X_train, rows), y_train[rows]
    fingerprint = search_fingerprint(X_fit, y_fit, X_val, y_val, spec.space, n_iter, random_state)

    if cache is not None and Path(cache).exists() and not refresh:
        trials = pd.read_csv(cache, encoding='utf-8-sig')
        if FINGERPRINT_COLUMN not in trials.columns:
            trials[FINGERPRINT_COLUMN] = fingerprint
            trials.to_csv(cache, index=False, encoding='utf-8-sig')
            print(f'[кеш] {Path(cache).name}: подбор без отпечатка принят как действительный, отпечаток дописан')
            return trials, ast.literal_eval(trials.iloc[0]['Параметры'])
        if (trials[FINGERPRINT_COLUMN] == fingerprint).all():
            return trials, ast.literal_eval(trials.iloc[0]['Параметры'])
        warnings.warn(f'{Path(cache).name}: отпечаток подбора не совпал (изменились данные, пространство поиска или n_iter) — подбор заново')

    records = []
    for trial, params in enumerate(ParameterSampler(spec.space, n_iter=n_iter, random_state=random_state)):
        params = {key: _plain(value) for key, value in params.items()}
        model = spec.make(**params)
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            model.fit(X_fit, y_fit)
        fit_time = time.perf_counter() - start
        if scorer is None:
            metrics = binary_metrics(y_val, model.predict(X_val), attack_scores(model, X_val))
            records.append({'Попытка': trial, **{m: metrics[m] for m in ['F1', 'Recall', 'Precision', 'FPR', 'PR-AUC']},
                            'Обучение, с': fit_time, 'Параметры': repr(params)})
        else:
            records.append({'Попытка': trial, **scorer(y_val, np.asarray(model.predict(X_val))),
                            'Обучение, с': fit_time, 'Параметры': repr(params)})

    # При равном F1 выше та настройка, что лучше ранжирует (PR-AUC)
    trials = pd.DataFrame(records).sort_values(sort_by or [scoring, 'PR-AUC'], ascending=False).reset_index(drop=True)
    trials.insert(1, 'Строк train в подборе', len(rows))
    trials[FINGERPRINT_COLUMN] = fingerprint
    if cache is not None:
        trials.to_csv(cache, index=False, encoding='utf-8-sig')
    return trials, ast.literal_eval(trials.iloc[0]['Параметры'])


def benchmark_fit_predict(make, params, X_train, y_train, X_val, fit_repeats=2, predict_repeats=3, predict_threads=(None, 1)):
    """Время обучения и предсказания при одинаковых параметрах. Берётся лучшее из повторов — меньше шума от фоновых задач.

    predict_threads — числа потоков для предсказания (None — все); для потокового применения важен и один поток.
    Возвращает словарь: обучение (с), предсказание на 100 тыс. потоков (с) для каждого числа потоков, обученную модель.
    """
    y_train = np.asarray(y_train)
    fit_times = []
    for _ in range(fit_repeats):
        model = make(**params)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_times.append(time.perf_counter() - start)
    result = {'Обучение, с': min(fit_times)}
    for threads in predict_threads:
        if threads is not None:
            model.set_params(n_jobs=threads)
        times = []
        for _ in range(predict_repeats):
            start = time.perf_counter()
            model.predict_proba(X_val)
            times.append(time.perf_counter() - start)
        label = 'все потоки' if threads is None else f'{threads} поток'
        result[f'Предсказание на 100 тыс., с ({label})'] = min(times) / X_val.shape[0] * 100_000
    return result, model


def params_table(trials, top=5):
    """Лучшие попытки с параметрами в отдельных столбцах — для отчёта."""
    head = trials.head(top).copy()
    expanded = pd.DataFrame([ast.literal_eval(p) for p in head['Параметры']], index=head.index)
    return pd.concat([head.drop(columns=['Параметры', FINGERPRINT_COLUMN], errors='ignore'), expanded], axis=1)
