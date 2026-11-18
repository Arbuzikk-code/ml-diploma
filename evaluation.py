"""Оценка моделей бинарной задачи «норма / атака».

Evaluator хранит train / val и журнал результатов:
    ev = Evaluator(X_train, y_train, X_val, y_val, attack_val)
    ev.evaluate(model, 'Decision Tree')                  # обучение, предсказание, метрики, время
    ev.table()                                           # сравнение всех оценённых моделей
    ev.recall_by_attack()                                # доля обнаруженных потоков по типам атак
    ev.save(TABLES_DIR / 'experiments.csv')              # журнал экспериментов (раздел 6.8)

Метрики считаются по уникальным потокам после свёртки повторов (столбец n в метриках не участвует).
"""
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cache import data_fingerprint
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

TIME_UNIT = 100_000                 # время предсказания приводим к 100 тыс. потоков
LABELS = ['Норма', 'Атака']
COLOR_BENIGN = '#2a78d6'
COLOR_ATTACK = '#eb6834'

# Порядок столбцов в сравнении: сначала то, по чему выбираем модель
MAIN_METRICS = ['F1', 'Recall', 'Precision', 'FPR', 'PR-AUC']
EXTRA_METRICS = ['macro-F1', 'ROC-AUC', 'Accuracy', 'F1 (train)']
COUNTS = ['Пропущено атак', 'Ложных тревог']
TIMES = ['Обучение, с', 'Предсказание на 100 тыс., с']


def attack_scores(model, X):
    """Непрерывная оценка «насколько это атака»: вероятность или расстояние до границы. None, если её нет."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, 'decision_function'):
        return model.decision_function(X)
    return None


def binary_metrics(y_true, y_pred, y_score=None, sample_weight=None):
    """Метрики бинарной задачи. Атака — положительный класс.

    sample_weight — вес каждой строки (например, столбец n: сколько исходных потоков свёрнуто в строку).
    Без веса считается по строкам, как раньше. С весом счётчики «Пропущено атак» и «Ложных тревог» — взвешенные.
    """
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype='float64')
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1], sample_weight=sw).ravel()
    # У константного предсказания (например, у DummyClassifier) ранговые метрики не имеют смысла
    has_ranking = y_score is not None and np.unique(y_score).size > 1
    return {
        'F1': f1_score(y_true, y_pred, zero_division=0, sample_weight=sw),
        'Recall': recall_score(y_true, y_pred, zero_division=0, sample_weight=sw),
        'Precision': precision_score(y_true, y_pred, zero_division=0, sample_weight=sw),
        'FPR': fp / (fp + tn) if fp + tn else np.nan,
        'PR-AUC': average_precision_score(y_true, y_score, sample_weight=sw) if has_ranking else np.nan,
        'macro-F1': f1_score(y_true, y_pred, average='macro', zero_division=0, sample_weight=sw),
        'ROC-AUC': roc_auc_score(y_true, y_score, sample_weight=sw) if has_ranking else np.nan,
        'Accuracy': accuracy_score(y_true, y_pred, sample_weight=sw),
        'Пропущено атак': int(fn) if sw is None else float(fn),
        'Ложных тревог': int(fp) if sw is None else float(fp),
    }


def short_params(model):
    """Параметры, отличные от значений по умолчанию, одной строкой (sklearn печатает только их)."""
    return re.sub(r'\s+', ' ', repr(model))


class Result:
    """Строка журнала и предсказания модели. Модель может загружаться лениво (кеш моделей): гигабайтный Random Forest
    не читается с диска, пока к ней не обратились."""

    def __init__(self, record, y_pred, y_score, model=None, loader=None):
        self.record = record          # строка журнала: метрики, время, описание эксперимента
        self.y_pred = y_pred
        self.y_score = y_score
        self._model, self._loader = model, loader

    @property
    def model(self):
        if self._model is None and self._loader is not None:
            self._model = self._loader()
        return self._model

    @model.setter
    def model(self, value):
        self._model, self._loader = value, None


class Evaluator:
    """Обучает модели на одном train, проверяет на одном val и копит результаты для сравнения."""

    def __init__(self, X_train, y_train, X_val, y_val, attack_val, split_name='validation', cache=None):
        self.cache = cache                        # cache.ModelCache: модели и предсказания хранятся на диске; None — без кеша
        self.X_train, self.y_train = X_train, np.asarray(y_train)
        self.X_val, self.y_val = X_val, np.asarray(y_val)
        self.attack_val = pd.Series(np.asarray(attack_val, dtype=str), name='Attack')
        self.split_name = split_name          # подпись выборки на графиках: validation или test
        self.results = {}

    def evaluate(self, model, name, X_train=None, X_val=None, fit_params=None, train_metrics=True, cache_model=True, **info):
        """Обучает model, считает метрики на val. Возвращает строку результата (pd.Series).

        X_train / X_val — другое представление тех же строк (например, после log1p и one-hot для линейных моделей).
        info — описание эксперимента для журнала: Признаки, Балансировка и т. п.
        train_metrics=False — не считать F1 на train (для медленных моделей).
        cache_model=False — с кешем: модель на диск не сохраняется (хранятся только предсказания и замеры).
        """
        X_train = self.X_train if X_train is None else X_train
        X_val = self.X_val if X_val is None else X_val
        assert X_train.shape[0] == len(self.y_train) and X_val.shape[0] == len(self.y_val), 'строки X и y не совпадают'
        if self.cache is not None:
            return self._evaluate_cached(model, name, X_train, X_val, fit_params, train_metrics, cache_model, info)

        start = time.perf_counter()
        model.fit(X_train, self.y_train, **(fit_params or {}))
        train_time = time.perf_counter() - start

        start = time.perf_counter()
        y_pred = np.asarray(model.predict(X_val))
        predict_time = time.perf_counter() - start
        y_score = attack_scores(model, X_val)

        train_f1 = f1_score(self.y_train, model.predict(X_train), zero_division=0) if train_metrics else np.nan
        return self._record(model, name, y_pred, y_score, train_time, predict_time, train_f1, info)

    def _evaluate_cached(self, model, name, X_train, X_val, fit_params, train_metrics, cache_model, info):
        parts = {'kind': 'evaluate', 'model': short_params(model), 'fit_params': repr(sorted((fit_params or {}).items())),
                 'train': data_fingerprint(X_train, self.y_train)}
        entry = self.cache.entry(parts, name)
        tag = 'pred_' + data_fingerprint(X_val)[:12]
        meta = entry.meta
        if (self.cache.is_hit(entry, need_model=False) and entry.arrays_path(tag).exists() and tag in meta['predict']
                and (not train_metrics or 'train_f1' in meta)):
            y_pred, y_score = self._load_predictions(entry, tag)
            train_f1 = meta['train_f1'] if train_metrics else np.nan
            return self._record(None, name, y_pred, y_score, meta['fit_seconds'], meta['predict'][tag], train_f1, info,
                                params=meta['params'], loader=entry.load_model if entry.model_path.exists() else None)

        def fit():
            model.fit(X_train, self.y_train, **(fit_params or {}))
            return model
        fitted, train_time = self.cache.fit(parts, fit, name, store_model=cache_model)
        if fitted is None:                          # метаданные есть, а модели нет (cache_model=False): обучаем снова
            fitted = fit()
        start = time.perf_counter()
        y_pred = np.asarray(fitted.predict(X_val))
        predict_time = time.perf_counter() - start
        y_score = attack_scores(fitted, X_val)
        train_f1 = f1_score(self.y_train, fitted.predict(X_train), zero_division=0) if train_metrics else np.nan
        self._save_predictions(entry, tag, y_pred, y_score, predict_time, **({'train_f1': train_f1} if train_metrics else {}))
        return self._record(fitted, name, y_pred, y_score, train_time, predict_time, train_f1, info)

    def _load_predictions(self, entry, tag):
        with np.load(entry.arrays_path(tag), allow_pickle=False) as data:
            return data['y_pred'], (data['y_score'] if 'y_score' in data.files else None)

    def _save_predictions(self, entry, tag, y_pred, y_score, predict_time, **meta_fields):
        arrays = {'y_pred': y_pred} if y_score is None else {'y_pred': y_pred, 'y_score': y_score}
        np.savez(entry.arrays_path(tag), **arrays)
        meta = entry.meta
        meta['predict'][tag] = predict_time
        meta.update(meta_fields)
        entry.write_meta(meta)

    def score(self, model, name, X_val=None, train_time=np.nan, **info):
        """Оценивает уже обученную модель без повторного обучения (например, финальный замер на test)."""
        X_val = self.X_val if X_val is None else X_val
        assert X_val.shape[0] == len(self.y_val), 'строки X и y не совпадают'
        entry = self.cache.entry_for(model) if self.cache is not None else None
        if entry is not None and entry.meta is not None:
            tag = 'pred_' + data_fingerprint(X_val)[:12]
            meta = entry.meta
            if entry.arrays_path(tag).exists() and tag in meta['predict']:
                y_pred, y_score = self._load_predictions(entry, tag)
                return self._record(model, name, y_pred, y_score, train_time, meta['predict'][tag], np.nan, info,
                                    params=meta['params'], loader=(lambda: model))
            start = time.perf_counter()
            y_pred = np.asarray(model.predict(X_val))
            predict_time = time.perf_counter() - start
            y_score = attack_scores(model, X_val)
            self._save_predictions(entry, tag, y_pred, y_score, predict_time)
            return self._record(model, name, y_pred, y_score, train_time, predict_time, np.nan, info)
        start = time.perf_counter()
        y_pred = np.asarray(model.predict(X_val))
        predict_time = time.perf_counter() - start
        return self._record(model, name, y_pred, attack_scores(model, X_val), train_time, predict_time, np.nan, info)

    def _record(self, model, name, y_pred, y_score, train_time, predict_time, train_f1, info, params=None, loader=None):
        metrics = binary_metrics(self.y_val, y_pred, y_score)
        metrics['F1 (train)'] = train_f1
        record = {
            'Модель': name,
            **metrics,
            'Обучение, с': train_time,
            'Предсказание на 100 тыс., с': predict_time / len(self.y_val) * TIME_UNIT,
            'Задача': 'бинарная',
            **info,
            'Параметры': params if params is not None else short_params(model),
        }
        self.results[name] = Result(record, y_pred, y_score, model, loader)
        return pd.Series(record)

    # ----------------------------------------------------------------- таблицы
    def table(self, names=None, columns=None):
        """Сравнение моделей: строка — модель, столбцы — метрики, ошибки и время."""
        names = names or list(self.results)
        columns = columns or MAIN_METRICS + EXTRA_METRICS + COUNTS + TIMES
        return pd.DataFrame([self.results[n].record for n in names]).set_index('Модель')[columns]

    def table_without(self, attacks, names=None, columns=None):
        """Те же метрики, но без потоков указанных классов Attack (например, без Infilteration с его шумной разметкой)."""
        names = names or list(self.results)
        keep = ~self.attack_val.isin(attacks).to_numpy()
        rows = {}
        for name in names:
            result = self.results[name]
            score = None if result.y_score is None else result.y_score[keep]
            rows[name] = binary_metrics(self.y_val[keep], result.y_pred[keep], score)
        columns = columns or MAIN_METRICS + COUNTS
        return pd.DataFrame(rows).T.rename_axis('Модель')[columns]

    def recall_by_attack(self, names=None):
        """Доля потоков каждого класса, отнесённых к правильной метке.
        Для атак это доля обнаруженных потоков, для Benign — доля нормы без ложной тревоги (1 − FPR).
        """
        names = names or list(self.results)
        is_attack = (self.attack_val != 'Benign').to_numpy()
        table = pd.DataFrame({
            name: pd.Series(self.results[name].y_pred == is_attack).groupby(self.attack_val).mean()
            for name in names
        })
        table.insert(0, 'Потоков в выборке', self.attack_val.value_counts())
        return table.sort_values('Потоков в выборке', ascending=False)

    def save(self, path):
        """Журнал всех экспериментов в CSV (перезаписывается целиком, чтобы повторный запуск не дублировал строки)."""
        pd.DataFrame([r.record for r in self.results.values()]).to_csv(path, index=False, encoding='utf-8-sig')

    # ----------------------------------------------------------------- графики
    def plot_confusion(self, names=None):
        """Матрицы ошибок: число потоков и доля от истинного класса."""
        names = names or list(self.results)
        fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8), squeeze=False)
        for ax, name in zip(axes[0], names):
            matrix = confusion_matrix(self.y_val, self.results[name].y_pred, labels=[0, 1])
            shares = matrix / matrix.sum(axis=1, keepdims=True)
            ax.imshow(shares, cmap='Blues', vmin=0, vmax=1)
            for (i, j), count in np.ndenumerate(matrix):
                ax.text(j, i, f'{count:,}\n{shares[i, j]:.2%}'.replace(',', ' '), ha='center', va='center',
                        color='white' if shares[i, j] > 0.5 else 'black', fontsize=9)
            ax.set_xticks([0, 1], LABELS)
            ax.set_yticks([0, 1], LABELS)
            ax.set_xlabel('Предсказание')
            ax.set_ylabel('Истина')
            ax.set_title(name, loc='left', fontsize=10)
            ax.grid(False)
        fig.tight_layout()
        return fig

    def plot_metrics(self, names=None, metrics=('F1', 'Recall', 'Precision', 'PR-AUC')):
        """Основные метрики моделей рядом; FPR — на отдельной оси, у него другой масштаб."""
        table = self.table(names)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.5 * len(table) + 1.8), gridspec_kw={'width_ratios': [3, 1]})
        y = np.arange(len(table))[::-1]
        height = 0.8 / len(metrics)
        palette = plt.get_cmap('Blues')(np.linspace(0.35, 0.9, len(metrics)))
        for k, metric in enumerate(metrics):
            ax1.barh(y + (len(metrics) / 2 - k - 0.5) * height, table[metric].fillna(0), height=height,
                     color=palette[k], label=metric)
        ax1.set_yticks(y, table.index)
        ax1.set_xlim(0, 1)
        ax1.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=len(metrics), fontsize=8)
        ax1.set_title(f'Качество на {self.split_name}', loc='left')
        ax2.barh(y, table['FPR'] * 100, color=COLOR_ATTACK, height=0.6)
        ax2.set_yticks(y, [])
        ax2.set_xlabel('FPR, %')
        ax2.set_title('Ложные тревоги', loc='left')
        for ax in (ax1, ax2):
            ax.grid(axis='y', visible=False)
        fig.tight_layout()
        return fig

    def plot_pr_curves(self, names=None):
        """Precision–recall кривые моделей с непрерывной оценкой; точка — порог по умолчанию."""
        names = [n for n in (names or list(self.results)) if self.results[n].y_score is not None
                 and np.unique(self.results[n].y_score).size > 1]
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for name in names:
            result = self.results[name]
            precision, recall, _ = precision_recall_curve(self.y_val, result.y_score)
            line, = ax.plot(recall, precision, label=f"{name} (PR-AUC {result.record['PR-AUC']:.3f})")
            ax.scatter(result.record['Recall'], result.record['Precision'], color=line.get_color(), zorder=3)
        ax.axhline(self.y_val.mean(), color='grey', linewidth=0.8, linestyle='--', label='случайный классификатор')
        ax.set_xlabel('Recall (доля обнаруженных атак)')
        ax.set_ylabel('Precision')
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.01)
        ax.legend(frameon=False, loc='lower left', fontsize=8)
        ax.set_title(f'Precision–recall на {self.split_name}', loc='left')
        return fig
