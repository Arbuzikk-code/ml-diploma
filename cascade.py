"""Двухуровневая система «обнаружение → тип атаки» (раздел 10, ноутбук 05) и её конфигурация для сервиса.

Решающее правило системы (уровень 1 — бинарная модель, уровень 2 — классификатор типа, обученный только на атаках):

    s1(x) < τ1                         → норма (Benign);
    s1(x) ≥ τ1 и max_k p2(k|x) < τ3    → атака, «тип не определён»;
    иначе                              → атака типа argmax_k p2(k|x).

Коды ответов — коды классов многоклассовой схемы (0 — Benign, 1…K−1 — типы атак, prep.MULTICLASS_CLASSES); код K — «тип не
определён» (UNKNOWN). Одиночная многоклассовая модель приводится к тому же виду правилом single_codes: атака при
s(x) = 1 − p(Benign|x) ≥ τ, тип — argmax по классам атак.

Для сервиса: save_manifest() пишет models/system/manifest.json и копирует файлы моделей, predict(frame) читает только их.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

UNKNOWN_LABEL = 'тип не определён'
SYSTEM_DIR = Path('models/system')
MANIFEST_FILE = SYSTEM_DIR / 'manifest.json'


# ---------------------------------------------------------------------------
# Решающие правила
# ---------------------------------------------------------------------------
def soft_class_weights(y, power, n_classes=None):
    """Вес строки класса k: (N / (K · n_k)) ** power — как в 7.4 (power = 1 — balanced, 0,5 — мягкие веса). K — число классов в y."""
    y = np.asarray(y)
    codes, counts = np.unique(y, return_counts=True)
    k = len(codes) if n_classes is None else n_classes
    base = dict(zip(codes, len(y) / (k * counts)))
    return np.array([base[c] for c in y]) ** power


def system_codes(score1, tau1, proba2, classes2, tau3, unknown):
    """Ответы системы в кодах схемы. score1 — оценка атаки уровня 1, proba2 — вероятности уровня 2 (строки × классы атак),
    classes2 — код схемы для каждого столбца proba2, tau3 = 0 — без метки «тип не определён», unknown — её код."""
    alarm = np.asarray(score1) >= tau1
    proba2 = np.asarray(proba2, dtype='float64')
    top = proba2.argmax(axis=1)
    codes = np.asarray(classes2)[top]
    sure = proba2[np.arange(len(top)), top] >= tau3
    return np.where(~alarm, 0, np.where(sure, codes, unknown)).astype('int64')


def single_codes(proba, tau, tau3=0.0, unknown=None, benign=0):
    """Одиночная многоклассовая модель при сопоставимом правиле: атака при s = 1 − p(Benign) ≥ τ, тип — argmax по классам атак.
    tau3 > 0 — справочное правило «тип не определён»: условная вероятность типа среди атак max_k p_k / s ниже tau3."""
    proba = np.asarray(proba, dtype='float64')
    s = 1.0 - proba[:, benign]
    attack = np.delete(proba, benign, axis=1)
    attack_codes = np.delete(np.arange(proba.shape[1]), benign)
    top = attack.argmax(axis=1)
    codes = attack_codes[top]
    if tau3 > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            conditional = np.where(s > 0, attack[np.arange(len(top)), top] / s, 0.0)
        codes = np.where(conditional >= tau3, codes, unknown)
    return np.where(s >= tau, codes, benign).astype('int64')


def max_conditional(proba, benign=0):
    """max_k p(k | x, атака) одиночной модели: наибольшая вероятность класса атаки, делённая на s(x) = 1 − p(Benign)."""
    proba = np.asarray(proba, dtype='float64')
    s = 1.0 - proba[:, benign]
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(s > 0, np.delete(proba, benign, axis=1).max(axis=1) / s, 0.0)


# ---------------------------------------------------------------------------
# Метрики системы: K классов истины (Benign + типы) × K + 1 столбец ответа (последний — «тип не определён»)
# ---------------------------------------------------------------------------
def confusion(y, pred, n_classes, weight=None):
    """Матрица «истинный класс × ответ» размера K × (K + 1); weight — вес строки (n — потоки)."""
    w = None if weight is None else np.asarray(weight, dtype='float64')
    cells = np.asarray(y) * (n_classes + 1) + np.asarray(pred)
    return np.bincount(cells, weights=w, minlength=n_classes * (n_classes + 1)).reshape(n_classes, n_classes + 1)


def confusion_rates(conf):
    """Показатели из матрицы K × (K + 1) (или из стопки матриц ... × K × (K + 1)): macro-F1 по K классам («тип не определён»
    для строки известного класса — ошибка: FN её класса и не FP ни одного класса), Recall и FPR бинарной проекции (атака — любой
    ответ, кроме Benign), точность типа среди обнаруженных атак и доля известных атак с «тип не определён»."""
    conf = np.asarray(conf, dtype='float64')
    k = conf.shape[-2]
    diag = np.diagonal(conf[..., :, :k], axis1=-2, axis2=-1)
    denom = conf.sum(axis=-1) + conf[..., :, :k].sum(axis=-2)                     # (TP + FN) + (TP + FP) = 2·TP + FP + FN
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where(denom > 0, 2 * diag / denom, 0.0)
        attacks = conf[..., 1:, :]
        detected = attacks[..., 1:].sum(axis=(-2, -1))
        typed = attacks[..., 1:k].sum(axis=(-2, -1))          # строки атак, отнесённые к какому-либо типу (столбцы 1…K−1)
        # macro-F1 по K−1 классам атак только на строках атак, отмеченных атакой: ложные тревоги (строка Benign) и пропуски
        # (столбец Benign) не участвуют; «тип не определён» — ошибка (FN класса)
        det = attacks[..., 1:]                                 # истина — атаки, ответ — типы и «тип не определён»
        tp_a = np.diagonal(det[..., :, :k - 1], axis1=-2, axis2=-1)
        denom_a = det.sum(axis=-1) + det[..., :, :k - 1].sum(axis=-2)
        f1_attacks = np.where(denom_a > 0, 2 * tp_a / denom_a, 0.0)
        return {'macro-F1': f1.mean(axis=-1),
                'macro-F1 атак (обнаруженные)': f1_attacks.mean(axis=-1),
                'Recall': detected / attacks.sum(axis=(-2, -1)),
                'FPR': conf[..., 0, 1:].sum(axis=-1) / conf[..., 0, :].sum(axis=-1),
                'Точность типа среди обнаруженных': diag[..., 1:].sum(axis=-1) / detected,
                'Точность типа среди отнесённых к типу': diag[..., 1:].sum(axis=-1) / typed,
                'Доля атак с «тип не определён»': attacks[..., k].sum(axis=-1) / attacks.sum(axis=(-2, -1)),
                'F1 по классам': f1}


def system_metrics(y, pred, n_classes, weight=None):
    """Точечные показатели confusion_rates на всей выборке (без перевыборки)."""
    rates = confusion_rates(confusion(y, pred, n_classes, weight))
    return {key: float(value) for key, value in rates.items() if key != 'F1 по классам'}


def bootstrap_confusions(y, preds, units, hits_iter, n_classes):
    """Парный бутстреп матриц ошибок: в повторе одна выборка строк для всех систем (hits — число попаданий строки).
    preds — {имя: ответ в кодах}, units — {единица: вес строки или None}. Возвращает {(единица, имя): (n_boot, K, K + 1)}."""
    y = np.asarray(y)
    cells = {name: y * (n_classes + 1) + np.asarray(p) for name, p in preds.items()}
    size = n_classes * (n_classes + 1)
    out = {}
    for b, hits in enumerate(hits_iter):
        for unit, weight in units.items():
            wt = hits if weight is None else hits * weight
            for name, cell in cells.items():
                out.setdefault((unit, name), []).append(np.bincount(cell, weights=wt, minlength=size).reshape(n_classes, n_classes + 1))
    return {key: np.stack(value) for key, value in out.items()}


# ---------------------------------------------------------------------------
# Контроль ложных тревог (K1) и разбор ложных тревог
# ---------------------------------------------------------------------------
def split_half_fpr_ratio(score_benign, weight_benign, alpha, threshold_at_fpr, n_splits=50, seed=42):
    """K1: норма делится пополам по строкам (seed + k, k = 0…n_splits−1); порог τ_α — по потокам первой половины, FPR по потокам —
    на второй. Возвращает массив отношений FPR / α (по одному на разбиение)."""
    s, w = np.asarray(score_benign, dtype='float64'), np.asarray(weight_benign, dtype='float64')
    ratios = np.empty(n_splits)
    for k in range(n_splits):
        order = np.random.default_rng(seed + k).permutation(len(s))
        first, second = order[: len(s) // 2], order[len(s) // 2:]
        tau = threshold_at_fpr(s[first], alpha, w[first])
        ratios[k] = np.average(s[second] >= tau, weights=w[second]) / alpha
    return ratios


def heavy_false_alarms(alarm, benign, n, top=3):
    """Ложные тревоги по строкам нормы: число строк и потоков, n трёх самых тяжёлых строк, доля потоков самой тяжёлой строки,
    число строк, дающих 90 % ложных потоков (как thr_test_false_alarm_rows, ноутбук 02)."""
    n = np.asarray(n, dtype='float64')
    false = np.sort(n[np.asarray(alarm, dtype=bool) & np.asarray(benign, dtype=bool)])[::-1]
    total = false.sum()
    return {'Ложных строк': int(len(false)), 'Ложных потоков': int(total),
            f'n {top} самых тяжёлых строк': ', '.join(str(int(v)) for v in false[:top]),
            'Доля потоков самой тяжёлой строки, %': false[0] / total * 100 if total else np.nan,
            'Строк, дающих 90 % ложных потоков': int(np.searchsorted(np.cumsum(false), 0.9 * total) + 1) if total else 0,
            'FPR (потоки), %': total / n[np.asarray(benign, dtype=bool)].sum() * 100}


# ---------------------------------------------------------------------------
# Незнакомые атаки (leave-one-attack-out)
# ---------------------------------------------------------------------------
def unseen_outcomes(pred, rows, weight, n_classes):
    """Исходы строк исключённого класса: доля, отмеченная атакой, доля с «тип не определён» и доли по ответам
    (Benign, каждый тип, «тип не определён»), %. weight — вес строки (1 или n)."""
    pred, rows = np.asarray(pred), np.asarray(rows, dtype=bool)
    w = np.ones(rows.sum()) if weight is None else np.asarray(weight, dtype='float64')[rows]
    share = np.bincount(pred[rows], weights=w, minlength=n_classes + 1) / w.sum() * 100
    return {'Обнаружено, %': 100 - share[0], 'Тип не определён, %': share[n_classes], 'shares': share}


# ---------------------------------------------------------------------------
# Конфигурация системы для сервиса
# ---------------------------------------------------------------------------
def save_manifest(manifest, model_files, system_dir=SYSTEM_DIR):
    """Копирует файлы моделей в system_dir и пишет manifest.json. model_files — {роль: путь к .joblib}; в manifest
    пути к копиям записываются в manifest['models'][роль]['file'] (относительно корня проекта)."""
    system_dir = Path(system_dir)
    system_dir.mkdir(parents=True, exist_ok=True)
    for role, src in model_files.items():
        dst = system_dir / f'{role}.joblib'
        shutil.copyfile(src, dst)
        manifest['models'][role]['file'] = dst.as_posix()
        manifest['models'][role]['source_file'] = Path(src).as_posix()
    manifest['created'] = datetime.now().isoformat(timespec='seconds')
    path = system_dir / 'manifest.json'
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf-8')
    return path


_LOADED = {}
REPO_ROOT = Path(__file__).resolve().parent


def resolve_path(path):
    """Путь из manifest: относительный — от корня репозитория (не от текущего каталога)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _load(manifest_path):
    """manifest.json и модели (загружаются один раз на процесс)."""
    key = str(resolve_path(manifest_path).resolve())
    if key not in _LOADED:
        import joblib
        manifest = json.loads(resolve_path(manifest_path).read_text(encoding='utf-8'))
        models = {role: joblib.load(resolve_path(entry['file'])) for role, entry in manifest['models'].items()}
        _LOADED[key] = (manifest, models)
    return _LOADED[key]


def predict(frame, manifest_path=MANIFEST_FILE, alpha=None):
    """Ответ системы на записи NetFlow: DataFrame (verdict, attack_type, type_status, score_l1, confidence_l2).

    Читает только manifest.json и модели. frame — записи NetFlow-v2 с признаками manifest['features'] (лишние столбцы,
    IP-адреса и идентификаторы допускаются); подготовка признаков — preprocessing.prepare_features, те же шаги, что при
    обучении (типы, l7_family, clean_columns, model_frame). alpha — уровень FPR порога (по умолчанию основной).
    verdict — 'норма' / 'атака'; attack_type — тип атаки или None; type_status — 'норма', 'тип определён' или «тип не определён»;
    score_l1 — оценка атаки уровня 1 (у одиночной модели — 1 − p(Benign)); confidence_l2 — наибольшая вероятность типа (у системы —
    p2 уровня 2, у одиночной модели — условная вероятность среди атак), у нормы — NaN."""
    import preprocessing as prep
    manifest, models = _load(manifest_path)
    alpha = manifest['alpha_main'] if alpha is None else alpha
    X = prep.prepare_features(frame, manifest['features'])
    classes = manifest['classes']
    unknown = len(classes)
    tau1 = manifest['thresholds']['tau1'][repr(alpha)]
    if manifest['architecture'] == 'system':
        l1, l2 = models['level1'], models['level2']
        score = l1.predict_proba(X)[:, list(l1.classes_).index(1)]
        proba2 = np.full((len(X), len(manifest['level2_classes'])), np.nan)
        alarm = score >= tau1
        if alarm.any():
            proba2[alarm] = l2.predict_proba(X[alarm])
        classes2 = [classes.index(c) for c in manifest['level2_classes']]
        codes = system_codes(score, tau1, np.nan_to_num(proba2, nan=0.0), classes2, manifest['thresholds']['tau3'], unknown)
        confidence = np.where(alarm, np.nan_to_num(proba2, nan=0.0).max(axis=1), np.nan)
    else:
        model = models['single']
        proba = model.predict_proba(X)
        score = 1.0 - proba[:, 0]
        codes = single_codes(proba, tau1, manifest['thresholds']['tau3'], unknown)
        confidence = np.where(codes != 0, max_conditional(proba), np.nan)
    names = np.array([*classes, UNKNOWN_LABEL], dtype=object)
    return pd.DataFrame({
        'verdict': np.where(codes == 0, 'норма', 'атака'),
        'attack_type': np.where((codes == 0) | (codes == unknown), None, names[codes]),
        'type_status': np.where(codes == 0, 'норма', np.where(codes == unknown, UNKNOWN_LABEL, 'тип определён')),
        'score_l1': score, 'confidence_l2': confidence, 'code': codes}, index=frame.index)
