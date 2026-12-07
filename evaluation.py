"""Оценка моделей бинарной задачи «норма / атака».

Evaluator хранит train / val и журнал результатов:
    ev = Evaluator(X_train, y_train, X_val, y_val, attack_val)
    ev.evaluate(model, 'Decision Tree')                  # обучение, предсказание, метрики, время
    ev.table()                                           # сравнение всех оценённых моделей
    ev.recall_by_attack()                                # доля обнаруженных строк по типам атак
    ev.save(TABLES_DIR / 'experiments.csv')              # журнал экспериментов (раздел 6.8)

Метрики считаются по строкам — уникальным векторам признаков после свёртки повторов (столбец n в метриках не участвует).
Поток — исходная запись NetFlow; столбец n показывает, сколько потоков свёрнуто в строку. Метрики по потокам считаются
отдельно: binary_metrics(..., sample_weight=n).
"""
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cache import data_fingerprint
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

TIME_UNIT = 100_000                 # время предсказания приводим к 100 тыс. строк
LABELS = ['Норма', 'Атака']
COLOR_BENIGN = '#2a78d6'
COLOR_ATTACK = '#eb6834'

# Порядок столбцов в сравнении: сначала то, по чему выбираем модель
MAIN_METRICS = ['F1', 'Recall', 'Precision', 'FPR', 'PR-AUC']
EXTRA_METRICS = ['macro-F1', 'ROC-AUC', 'Accuracy', 'F1 (train)']
COUNTS = ['Пропущено атак', 'Ложных тревог']
TIMES = ['Обучение, с', 'Предсказание на 100 тыс., с']


def attack_scores(model, X, benign=0):
    """Непрерывная оценка «насколько это атака»: вероятность или расстояние до границы. None, если её нет.

    Бинарная модель — вероятность атаки или decision_function, как раньше. Многоклассовая (больше двух столбцов оценок) —
    оценка multiclass_attack_score; benign — метка нормы в model.classes_."""
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X)
        return proba[:, 1] if proba.shape[1] == 2 else multiclass_attack_score(proba, 'proba', _benign_column(model, benign))
    if hasattr(model, 'decision_function'):
        values = model.decision_function(X)
        return values if np.ndim(values) == 1 else multiclass_attack_score(values, 'decision', _benign_column(model, benign))
    return None


def _benign_column(model, benign=0):
    return list(model.classes_).index(benign)


def multiclass_attack_score(scores, kind, benign=0):
    """Оценка атаки многоклассовой модели по оценкам классов (строки × классы), benign — номер столбца нормы.

    kind='proba': s(x) = 1 − p(Benign | x); kind='decision' (LinearSVC): s(x) = max_{k ≠ Benign} f_k(x) − f_Benign(x).
    В обоих случаях s растёт с уверенностью «это атака», и argmax-правило соответствует s > 0 (decision) или p(Benign) < max p_k."""
    scores = np.asarray(scores, dtype='float64')
    if kind == 'proba':
        return 1.0 - scores[:, benign]
    if kind == 'decision':
        return np.delete(scores, benign, axis=1).max(axis=1) - scores[:, benign]
    raise ValueError(kind)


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

    def __init__(self, X_train, y_train, X_val, y_val, attack_val, split_name='validation', cache=None, weights=None):
        self.cache = cache                        # cache.ModelCache: модели и предсказания хранятся на диске; None — без кеша
        # weights — число исходных потоков в строке val (столбец n); None — веса неизвестны, метрики только по строкам
        self.weights = None if weights is None else np.asarray(weights, dtype='float64')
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
        if (self.cache.is_hit(entry, need_model=cache_model) and entry.arrays_path(tag).exists() and tag in meta['predict']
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
        """Те же метрики, но без строк указанных классов Attack (например, без Infilteration с его шумной разметкой)."""
        names = names or list(self.results)
        keep = ~self.attack_val.isin(attacks).to_numpy()
        rows = {}
        for name in names:
            result = self.results[name]
            score = None if result.y_score is None else result.y_score[keep]
            rows[name] = binary_metrics(self.y_val[keep], result.y_pred[keep], score)
        columns = columns or MAIN_METRICS + COUNTS
        return pd.DataFrame(rows).T.rename_axis('Модель')[columns]

    def recall_by_attack(self, names=None, labels=None):
        """Доля строк (уникальных векторов) каждого класса, отнесённых к правильной метке.
        Для атак это доля обнаруженных строк, для Benign — доля нормы без ложной тревоги (1 − FPR).
        Если заданы weights, добавляется столбец «Потоков (сумма n)» — сколько исходных потоков за этими строками.
        labels — подписи столбцов моделей вместо имён прогонов (в том же порядке, что names).
        """
        names = names or list(self.results)
        labels = list(names) if labels is None else list(labels)
        assert len(labels) == len(names), 'labels и names разной длины'
        is_attack = (self.attack_val != 'Benign').to_numpy()
        table = pd.DataFrame({
            label: pd.Series(self.results[name].y_pred == is_attack).groupby(self.attack_val).mean()
            for name, label in zip(names, labels)
        })
        if self.weights is not None:
            table.insert(0, 'Потоков (сумма n)', pd.Series(self.weights).groupby(self.attack_val).sum().astype('int64'))
        table.insert(0, 'Строк (векторов) в выборке', self.attack_val.value_counts())
        return table.sort_values('Строк (векторов) в выборке', ascending=False)

    def save(self, path):
        """Журнал всех экспериментов в CSV (перезаписывается целиком, чтобы повторный запуск не дублировал строки)."""
        pd.DataFrame([r.record for r in self.results.values()]).to_csv(path, index=False, encoding='utf-8-sig')

    # ----------------------------------------------------------------- графики
    def plot_confusion(self, names=None):
        """Матрицы ошибок: число строк и доля от истинного класса."""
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


# ---------------------------------------------------------------------------
# Многоклассовая задача (раздел 7)
# ---------------------------------------------------------------------------
def multiclass_metrics(y_true, y_pred, labels, sample_weight=None, benign=0):
    """Метрики многоклассовой задачи. y_true / y_pred — коды классов (индексы в labels), benign — код нормы.

    macro-F1 — среднее F1 по всем классам из labels (класс без верных ответов даёт 0), weighted-F1 — взвешенное по числу
    объектов класса. Бинарная проекция: всё, что не benign, — атака; Recall и F1 считаются по атаке, FPR — доля нормы,
    предсказанной как атака. sample_weight — вес строки (столбец n: потоки)."""
    sw = None if sample_weight is None else np.asarray(sample_weight, dtype='float64')
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    codes = list(range(len(labels)))
    projected = binary_metrics((y_true != benign).astype(int), (y_pred != benign).astype(int), sample_weight=sw)
    return {
        'macro-F1': f1_score(y_true, y_pred, labels=codes, average='macro', zero_division=0, sample_weight=sw),
        'weighted-F1': f1_score(y_true, y_pred, labels=codes, average='weighted', zero_division=0, sample_weight=sw),
        'Accuracy': accuracy_score(y_true, y_pred, sample_weight=sw),
        'Recall (бин.)': projected['Recall'], 'FPR (бин.)': projected['FPR'], 'F1 (бин.)': projected['F1'],
    }


class MulticlassEvaluator:
    """Обучает модели на train, проверяет на одной выборке и копит результаты (аналог Evaluator для «тип атаки»).

    y — коды классов (индексы в labels, benign — 0). weights — число исходных потоков в строке выборки (столбец n),
    separable — маска строк, чей вектор признаков встречается в выборке только в одном классе (conflict == False).
    Вся оценка идёт по строкам; «по потокам» — те же метрики с sample_weight = n."""

    def __init__(self, X_train, y_train, X_val, y_val, labels, weights, separable, split_name='validation', cache=None,
                 short_names=None):
        self.X_train, self.y_train = X_train, np.asarray(y_train)
        self.X_val, self.y_val = X_val, np.asarray(y_val)
        self.labels, self.weights, self.separable = list(labels), np.asarray(weights, dtype='float64'), np.asarray(separable, dtype=bool)
        self.split_name, self.cache = split_name, cache
        self.short = [short_names.get(c, c) for c in self.labels] if short_names else self.labels
        self.results = {}

    # ------------------------------------------------------------------ обучение и оценка
    def evaluate(self, model, name, X_train=None, X_val=None, fit_params=None, sample_weight=None, cache_model=True, **info):
        """Обучает model (sample_weight — вес строк train, если нужен), считает метрики на выборке. Возвращает строку результата."""
        X_train = self.X_train if X_train is None else X_train
        X_val = self.X_val if X_val is None else X_val
        assert X_train.shape[0] == len(self.y_train) and X_val.shape[0] == len(self.y_val), 'строки X и y не совпадают'
        fit_kwargs = dict(fit_params or {})
        if sample_weight is not None:
            fit_kwargs['sample_weight'] = np.asarray(sample_weight)

        def fit():
            model.fit(X_train, self.y_train, **fit_kwargs)
            return model

        if self.cache is None:
            start = time.perf_counter()
            fitted, train_time = fit(), None
            train_time = time.perf_counter() - start
            return self._predict_and_record(fitted, name, X_val, train_time, info, entry=None, tag=None)

        parts = {'kind': 'mc_evaluate', 'model': short_params(model), 'fit_kwargs': repr(sorted((k, v if k != 'sample_weight' else data_fingerprint(v))
                                                                                               for k, v in fit_kwargs.items())),
                 'train': data_fingerprint(X_train, self.y_train)}
        entry = self.cache.entry(parts, name)
        tag = 'pred_' + data_fingerprint(X_val)[:12]
        meta = entry.meta
        if self.cache.is_hit(entry, need_model=cache_model) and entry.arrays_path(tag).exists() and tag in meta['predict']:
            y_pred, scores = self._load(entry, tag)
            return self._record(None, name, y_pred, scores, meta['fit_seconds'], meta['predict'][tag], info, params=meta['params'],
                                loader=entry.load_model if entry.model_path.exists() else None)
        fitted, train_time = self.cache.fit(parts, fit, name, store_model=cache_model)
        if fitted is None:
            fitted = fit()
        return self._predict_and_record(fitted, name, X_val, train_time, info, entry, tag)

    def score(self, model, name, X_val=None, train_time=np.nan, **info):
        """Оценивает уже обученную модель (например, финальный замер на test)."""
        X_val = self.X_val if X_val is None else X_val
        entry = self.cache.entry_for(model) if self.cache is not None else None
        if entry is not None and entry.meta is not None:
            tag = 'pred_' + data_fingerprint(X_val)[:12]
            meta = entry.meta
            if entry.arrays_path(tag).exists() and tag in meta['predict']:
                y_pred, scores = self._load(entry, tag)
                return self._record(model, name, y_pred, scores, train_time, meta['predict'][tag], info, params=meta['params'],
                                    loader=(lambda: model))
            return self._predict_and_record(model, name, X_val, train_time, info, entry, tag)
        return self._predict_and_record(model, name, X_val, train_time, info, None, None)

    def _predict_and_record(self, model, name, X_val, train_time, info, entry, tag):
        start = time.perf_counter()
        y_pred = np.asarray(model.predict(X_val))
        predict_time = time.perf_counter() - start
        scores = _class_scores(model, X_val)
        if entry is not None:
            arrays = {'y_pred': y_pred} if scores is None else {'y_pred': y_pred, 'scores': scores}
            np.savez(entry.arrays_path(tag), **arrays)
            meta = entry.meta
            meta['predict'][tag] = predict_time
            entry.write_meta(meta)
        return self._record(model, name, y_pred, scores, train_time, predict_time, info)

    @staticmethod
    def _load(entry, tag):
        with np.load(entry.arrays_path(tag), allow_pickle=False) as data:
            return data['y_pred'], (data['scores'] if 'scores' in data.files else None)

    def _record(self, model, name, y_pred, scores, train_time, predict_time, info, params=None, loader=None):
        rows = multiclass_metrics(self.y_val, y_pred, self.labels)
        flows = multiclass_metrics(self.y_val, y_pred, self.labels, self.weights)
        sep = multiclass_metrics(self.y_val[self.separable], y_pred[self.separable], self.labels)
        record = {
            'Модель': name, 'macro-F1 (строки)': rows['macro-F1'], 'macro-F1 (потоки)': flows['macro-F1'],
            'macro-F1 (разделимая часть)': sep['macro-F1'], 'weighted-F1 (строки)': rows['weighted-F1'], 'Accuracy (строки)': rows['Accuracy'],
            'Recall (бин.)': rows['Recall (бин.)'], 'FPR (бин.)': rows['FPR (бин.)'], 'F1 (бин.)': rows['F1 (бин.)'],
            'Обучение, с': train_time, 'Предсказание на 100 тыс., с': predict_time / len(self.y_val) * TIME_UNIT,
            'Задача': 'многоклассовая', **info,
            'Параметры': params if params is not None else short_params(model),
        }
        self.results[name] = MulticlassResult(record, y_pred, scores, model, loader)
        return pd.Series(record)

    # ------------------------------------------------------------------ таблицы
    MAIN = ['macro-F1 (строки)', 'macro-F1 (потоки)', 'macro-F1 (разделимая часть)', 'weighted-F1 (строки)', 'Accuracy (строки)',
            'Recall (бин.)', 'FPR (бин.)', 'F1 (бин.)', 'Обучение, с', 'Предсказание на 100 тыс., с']

    def table(self, names=None, columns=None):
        names = names or list(self.results)
        return pd.DataFrame([self.results[n].record for n in names]).set_index('Модель')[columns or self.MAIN]

    def table_on(self, mask, names=None):
        """Метрики на подмножестве строк (mask — булев массив длины выборки): macro-F1 по строкам и потокам и бинарная проекция."""
        names, mask = names or list(self.results), np.asarray(mask, dtype=bool)
        rows = {}
        for name in names:
            pred = self.results[name].y_pred
            r = multiclass_metrics(self.y_val[mask], pred[mask], self.labels)
            f = multiclass_metrics(self.y_val[mask], pred[mask], self.labels, self.weights[mask])
            rows[name] = {'macro-F1 (строки)': r['macro-F1'], 'macro-F1 (потоки)': f['macro-F1'], 'Accuracy (строки)': r['Accuracy'],
                          'Recall (бин.)': r['Recall (бин.)'], 'FPR (бин.)': r['FPR (бин.)'], 'F1 (бин.)': r['F1 (бин.)']}
        return pd.DataFrame(rows).T.rename_axis('Модель')

    def per_class(self, names=None, weight='rows', metric='F1', mask=None):
        """Метрика по каждому классу: таблица «класс × модель». weight — 'rows' или 'flows'; metric — F1, Recall или Precision.
        Класс, которого нет ни в истине, ни в ответах (на mask), даёт NaN."""
        names = names or list(self.results)
        mask = np.ones(len(self.y_val), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        sw = self.weights[mask] if weight == 'flows' else None
        codes = list(range(len(self.labels)))
        out = {}
        for name in names:
            pred = self.results[name].y_pred[mask]
            precision, recall, f1, _ = precision_recall_fscore_support(self.y_val[mask], pred, labels=codes, zero_division=0, sample_weight=sw)
            present = np.isin(codes, self.y_val[mask]) | np.isin(codes, pred)
            values = {'F1': f1, 'Recall': recall, 'Precision': precision}[metric]
            out[name] = pd.Series(np.where(present, values, np.nan), index=self.labels)
        return pd.DataFrame(out).rename_axis('Класс')

    def confusion(self, name, weight='rows', normalize=False):
        """Матрица ошибок «истинный класс × предсказанный». normalize=True — доли от истинного класса."""
        codes = list(range(len(self.labels)))
        sw = self.weights if weight == 'flows' else None
        matrix = confusion_matrix(self.y_val, self.results[name].y_pred, labels=codes, sample_weight=sw).astype('float64')
        if normalize:
            matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        return pd.DataFrame(matrix, index=self.labels, columns=self.labels)

    def top_confusions(self, name, k=10, weight='rows'):
        """k самых частых ошибок «истина → предсказание» (вне диагонали): число строк или потоков и доля истинного класса."""
        counts = self.confusion(name, weight)
        totals = counts.sum(axis=1)
        pairs = [(t, p, counts.loc[t, p]) for t in counts.index for p in counts.columns if t != p and counts.loc[t, p] > 0]
        pairs.sort(key=lambda x: -x[2])
        unit = 'Потоков' if weight == 'flows' else 'Строк'
        return pd.DataFrame([{'Истина': t, 'Предсказано': p, unit: c, 'Доля истинного класса, %': c / totals[t] * 100}
                             for t, p, c in pairs[:k]])

    def plot_confusion(self, name, weight='rows'):
        """Матрица ошибок, нормированная по истинному классу (доля строк или потоков класса); подписи — короткие имена классов."""
        share = self.confusion(name, weight, normalize=True)
        counts = self.confusion(name, weight)
        share.index, share.columns, counts.index, counts.columns = self.short, self.short, self.short, self.short
        annot = share.astype(object).copy()
        for t in share.index:
            for p in share.columns:
                annot.loc[t, p] = '' if counts.loc[t, p] == 0 else f'{share.loc[t, p]:.1%}\n({counts.loc[t, p]:,.0f})'.replace(',', ' ').replace('.', ',')
        fig, ax = plt.subplots(figsize=(9.5, 7.2))
        import seaborn as sns
        sns.heatmap(share, cmap='Blues', vmin=0, vmax=1, annot=annot, fmt='', annot_kws={'fontsize': 6.5}, linewidths=0.5,
                    linecolor='white', cbar=False, ax=ax)
        ax.set_xlabel('Предсказание')
        ax.set_ylabel('Истинный класс')
        ax.set_title(f'{name}: {"потоки" if weight == "flows" else "строки"}, {self.split_name} (доля истинного класса)', loc='left')
        ax.grid(False)
        return fig


class MulticlassResult:
    """Предсказания модели и строка журнала; модель загружается лениво (см. Result)."""

    def __init__(self, record, y_pred, scores, model=None, loader=None):
        self.record, self.y_pred, self.scores = record, y_pred, scores
        self._model, self._loader = model, loader

    @property
    def model(self):
        if self._model is None and self._loader is not None:
            self._model = self._loader()
        return self._model

    @model.setter
    def model(self, value):
        self._model, self._loader = value, None


def _class_scores(model, X):
    """Оценки по классам: вероятности или расстояния до границ; None, если модель их не даёт."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)
    if hasattr(model, 'decision_function'):
        return model.decision_function(X)
    return None


# ---------------------------------------------------------------------------
# Сравнение постановок (раздел 7.8): порог по FPR, парный бутстреп, замер времени
# ---------------------------------------------------------------------------
def threshold_at_fpr(score_benign, alpha, sample_weight=None):
    """Порог τ_α = min{t : FPR(t) ≤ α} для правила «атака, если s ≥ t»; score_benign — оценки строк нормы (validation).

    При m = ⌊α·N⌋ допустимых ложных тревог порог — ближайшее число, большее (m + 1)-й по величине оценки нормы:
    тогда оценку не ниже порога имеют не больше m строк нормы (связанные значения учитываются целиком).
    sample_weight — вес строки нормы (n: FPR по потокам); без него — по строкам, как раньше. С весами порог — ближайшее число,
    большее первого (по убыванию) значения оценки, на котором накопленный вес нормы превышает α·Σw."""
    if sample_weight is None:
        s = np.sort(np.asarray(score_benign, dtype='float64'))[::-1]
        m = int(np.floor(alpha * len(s) + 1e-9))
        return -np.inf if m >= len(s) else float(np.nextafter(s[m], np.inf))
    values, inv = np.unique(-np.asarray(score_benign, dtype='float64'), return_inverse=True)      # группы равных оценок по убыванию
    cum = np.cumsum(np.bincount(inv, weights=np.asarray(sample_weight, dtype='float64'), minlength=len(values)))
    over = np.flatnonzero(cum > alpha * cum[-1] * (1 + 1e-12))
    return -np.inf if len(over) == 0 else float(np.nextafter(-values[over[0]], np.inf))


def bootstrap_hits(n, n_boot=1000, seed=42):
    """Повторы бутстрепа: в повторе b — сколько раз каждая из n строк попала в выборку с возвращением.
    Последовательность та же, что в 6.7 (ноутбук 02) и 7.6 при том же seed: rng.integers(0, n, n) на каждом повторе."""
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.bincount(rng.integers(0, n, n), minlength=n).astype('float64')


def bootstrap_binary_counts(y_true, preds, units, n_boot=1000, seed=42):
    """Парный бутстреп бинарных счётчиков для нескольких моделей сразу: в повторе одна выборка строк для всех моделей.

    preds — {имя: предсказание 0/1}; units — {единица: вес строки}, None — по строкам, n — по потокам.
    Возвращает {(единица, имя): массив (n_boot, 4)} со столбцами TP, FP, FN, TN."""
    y = np.asarray(y_true).astype(bool)
    names = list(preds)
    rows = [y.astype('float64'), (~y).astype('float64')]                      # P и N: общие для всех моделей
    for name in names:
        p = np.asarray(preds[name]).astype(bool)
        rows += [(y & p).astype('float64'), (~y & p).astype('float64')]       # TP и FP; FN = P − TP, TN = N − FP
    M = np.vstack(rows)
    out = {(unit, name): np.empty((n_boot, 4)) for unit in units for name in names}
    for b, hits in enumerate(bootstrap_hits(len(y), n_boot, seed)):
        for unit, weight in units.items():
            sums = M @ (hits if weight is None else hits * weight)
            P, N = sums[0], sums[1]
            for i, name in enumerate(names):
                tp, fp = sums[2 + 2 * i], sums[3 + 2 * i]
                out[(unit, name)][b] = (tp, fp, P - tp, N - fp)
    return out


def rates_from_counts(counts):
    """Recall, FPR, F1, Precision, пропущено атак и ложных тревог из массива (..., 4) счётчиков TP, FP, FN, TN."""
    tp, fp, fn, tn = (counts[..., k] for k in range(4))
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'Recall': tp / (tp + fn), 'FPR': fp / (fp + tn), 'F1': 2 * tp / (2 * tp + fp + fn), 'Precision': tp / (tp + fp),
                'Пропущено атак': fn, 'Ложных тревог': fp}


def _ranking(pos, neg):
    """ROC-AUC и average precision по весам положительных и отрицательных строк в группах равных оценок (по убыванию оценки)."""
    P, N = pos.sum(), neg.sum()
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    roc = np.sum(neg * (tp - pos / 2)) / (P * N)
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    return roc, np.sum(pos / P * precision)


def bootstrap_ranking(y_true, scores, units, n_boot=1000, seed=42):
    """Парный бутстреп ROC-AUC и PR-AUC (average precision, как в sklearn: ступенчатая сумма по различным порогам).

    scores — {имя: непрерывная оценка атаки}; units — как в bootstrap_binary_counts. Строки с равной оценкой объединяются
    в группу, поэтому повтор сводится к двум bincount на модель. Возвращает {(единица, имя): массив (n_boot, 2)} — ROC-AUC, PR-AUC."""
    y = np.asarray(y_true).astype(bool)
    groups = {}
    for name, s in scores.items():
        _, inv = np.unique(-np.asarray(s, dtype='float64'), return_inverse=True)
        groups[name] = (inv[y], inv[~y], inv.max() + 1)
    out = {(unit, name): np.empty((n_boot, 2)) for unit in units for name in scores}
    for b, hits in enumerate(bootstrap_hits(len(y), n_boot, seed)):
        for unit, weight in units.items():
            v = hits if weight is None else hits * weight
            v_pos, v_neg = v[y], v[~y]
            for name, (g_pos, g_neg, G) in groups.items():
                out[(unit, name)][b] = _ranking(np.bincount(g_pos, v_pos, G), np.bincount(g_neg, v_neg, G))
    return out


def ranking_point(y_true, score, sample_weight=None):
    """ROC-AUC и PR-AUC на всей выборке той же формулой, что в bootstrap_ranking (для сверки с sklearn)."""
    y = np.asarray(y_true).astype(bool)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype='float64')
    _, inv = np.unique(-np.asarray(score, dtype='float64'), return_inverse=True)
    G = inv.max() + 1
    return _ranking(np.bincount(inv[y], w[y], G), np.bincount(inv[~y], w[~y], G))


def interval(values, level=0.95):
    """Перцентильный интервал бутстрепа."""
    tail = (1 - level) / 2 * 100
    return tuple(np.percentile(values, [tail, 100 - tail]))


# Правило 1 (раздел 7.8.0, ноутбук 03; раздел 10, ноутбук 05): вердикт по 95 %-ному интервалу разности двух систем
LOWER_BETTER = {'FPR', 'Пропущено атак', 'Ложных тревог'}                                 # метрики, у которых меньше — лучше
DELTA = {'Recall': 0.1, 'Precision': 0.1, 'F1': 0.1, 'PR-AUC': 0.1, 'FPR': 0.01}        # практическая граница δ, п. п.
VERDICT_SHORT = {'статистически различимо, практически несущественно': 'разл., несущ.', 'практически несущественно': 'несущ.',
                 'не установлено': 'не уст.'}


def rule1(lo, hi, metric, first='мк', lower_better=None, use_delta=True):
    """Вердикт правила 1 по 95 %-ному интервалу разности «first − вторая система» (в п. п. для долей; δ — DELTA[metric])."""
    lower_better = (metric in LOWER_BETTER) if lower_better is None else lower_better
    delta = DELTA.get(metric) if use_delta else None
    significant = lo > 0 or hi < 0
    inside = delta is not None and -delta <= lo and hi <= delta
    if significant and inside:
        return 'статистически различимо, практически несущественно'
    if significant:
        first_better = (hi < 0) if lower_better else (lo > 0)
        return f'{first} лучше' if first_better else f'{first} хуже'
    return 'практически несущественно' if inside else 'не установлено'


def fmt_diff(table, metric, digits):
    """«Δ [2,5 %; 97,5 %] вердикт» одной строкой (вердикт правила 1 сокращённо); table — столбцы (metric, 'Δ' / '2,5 %' / '97,5 %' / 'Вывод')."""
    def one(r):
        short = VERDICT_SHORT.get(r[(metric, 'Вывод')], r[(metric, 'Вывод')])
        return (f"{r[(metric, 'Δ')]:+.{digits}f} [{r[(metric, '2,5 %')]:+.{digits}f}; {r[(metric, '97,5 %')]:+.{digits}f}]".replace('.', ',')
                + f' {short}')
    return table.apply(one, axis=1)


def time_calls(fn, repeats=7, warmup=1):
    """Время вызова fn(): warmup вызовов без замера, затем repeats замеров time.perf_counter (секунды, массив)."""
    for _ in range(warmup):
        fn()
    times = np.empty(repeats)
    for k in range(repeats):
        start = time.perf_counter()
        fn()
        times[k] = time.perf_counter() - start
    return times


def thread_control(model):
    """Чем ограничивается число потоков модели при предсказании: параметр n_jobs или только потоки BLAS."""
    params = model.get_params() if hasattr(model, 'get_params') else {}
    if 'n_jobs' in params and type(model).__name__.startswith('LGBM'):
        return 'n_jobs → num_threads'
    if 'n_jobs' in params and hasattr(model, 'estimators_'):
        return 'n_jobs'
    if hasattr(model, 'coefs_') or hasattr(model, 'coef_'):
        return 'потоки BLAS (threadpoolctl)'
    return 'не меняется (однопоточный алгоритм)'


class limit_threads:
    """Контекст «один поток»: n_jobs=1 у моделей с этим параметром (у LightGBM он передаётся в num_threads) и один поток
    BLAS / OpenMP через threadpoolctl. n_threads=None — без изменений (все потоки, как в работе). Исходные n_jobs
    возвращаются при выходе, даже при ошибке."""

    def __init__(self, models, n_threads):
        self.models, self.n_threads = [m for m in models if m is not None], n_threads

    def __enter__(self):
        self._saved, self._limits = [], None
        if self.n_threads is None:
            return self
        from threadpoolctl import threadpool_limits
        for model in self.models:
            if hasattr(model, 'get_params') and 'n_jobs' in model.get_params():
                self._saved.append((model, model.get_params()['n_jobs']))
                model.set_params(n_jobs=self.n_threads)
        self._limits = threadpool_limits(limits=self.n_threads)
        return self

    def __exit__(self, *exc):
        for model, value in self._saved:
            model.set_params(n_jobs=value)
        if self._limits is not None:
            self._limits.restore_original_limits()
        return False
