"""classify — ответ системы на пачку записей; calibrate — новый порог τ1 по норме целевой сети."""
import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import cascade
from evaluation import threshold_at_fpr

from .model import load_model
from .schema import InputSchemaError, check_columns, passthrough_columns, validate_records

ERROR_VERDICT = 'ошибка входных данных'
RESULT_COLUMNS = ['verdict', 'attack_type', 'type_status', 'score_l1', 'confidence_l2', 'alpha', 'model_version', 'error']


def resolve_alpha(manifest, alpha):
    alpha = manifest['alpha_main'] if alpha is None else float(alpha)
    available = manifest['thresholds']['tau1']
    if repr(alpha) not in available:
        raise InputSchemaError([f'для α = {alpha} в manifest нет порога τ1 (есть: {", ".join(available)}); '
                                'порог для другого α задаётся калибровкой (calibrate)'])
    return alpha


def classify(frame, alpha=None, manifest_path=None, passthrough=None):
    """Ответ системы на записи NetFlow-v2: сквозные поля + verdict (норма / атака / ошибка входных данных), attack_type,
    type_status (норма / тип определён / тип не определён), score_l1, confidence_l2, alpha, model_version, error.
    Порядок записей сохраняется; индекс ответа — 0…n−1."""
    model = load_model(manifest_path)
    features = model.manifest['features']
    check_columns(frame, features)
    alpha = resolve_alpha(model.manifest, alpha)
    out = frame[passthrough_columns(frame, passthrough)].reset_index(drop=True).copy()
    clean, reasons = validate_records(frame, features)
    ok = reasons == ''
    result = pd.DataFrame({'verdict': ERROR_VERDICT, 'attack_type': None, 'type_status': None, 'score_l1': np.nan,
                           'confidence_l2': np.nan}, index=out.index).astype({'attack_type': object, 'type_status': object})
    if ok.any():
        answer = cascade.predict(clean.loc[ok], model.path, alpha=alpha)
        for column in ('verdict', 'attack_type', 'type_status', 'score_l1', 'confidence_l2'):
            result.loc[ok, column] = answer[column].to_numpy()
    result['alpha'] = alpha
    result['model_version'] = model.version
    result['error'] = np.where(ok, None, reasons)
    return pd.concat([out, result], axis=1)


def calibrate(benign_frame, alpha, weight_col=None, manifest_path=None, out_path=None):
    """Новый τ1 по норме целевой сети: τ1 = evaluation.threshold_at_fpr(s1 нормы, α, вес); вес — weight_col (записи свёрнуты,
    вес — число потоков), иначе 1 на запись (поток). Пишет копию manifest (по умолчанию manifest.calibrated.json рядом с
    исходным) с τ1, α, датой и числом записей нормы; исходный manifest не перезаписывается."""
    model = load_model(manifest_path)
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise InputSchemaError([f'α должна быть в (0, 1), получено {alpha}'])
    features = model.manifest['features']
    check_columns(benign_frame, features)
    if weight_col is not None and weight_col not in benign_frame.columns:
        raise InputSchemaError([f'нет столбца веса {weight_col}'])
    clean, reasons = validate_records(benign_frame, features)
    ok = reasons == ''
    if not ok.any():
        raise InputSchemaError(['нет корректных записей нормы для калибровки'])
    weight = (np.ones(int(ok.sum())) if weight_col is None
              else benign_frame[weight_col].reset_index(drop=True).to_numpy('float64')[ok])
    score = cascade.predict(clean.loc[ok], model.path)['score_l1'].to_numpy()
    tau = threshold_at_fpr(score, alpha, weight)
    out_path = Path(out_path) if out_path else model.path.with_name('manifest.calibrated.json')
    if out_path.resolve() == model.path:
        raise InputSchemaError(['калибровка не перезаписывает исходный manifest: укажите другой путь'])
    new = copy.deepcopy(model.manifest)
    new['thresholds']['tau1_source_network'] = model.manifest['thresholds']['tau1']
    new['thresholds']['tau1'] = {repr(alpha): tau}
    new['thresholds']['unit'] = (f'потоки нормы целевой сети (вес {weight_col})' if weight_col else 'записи (потоки) нормы целевой сети, вес 1')
    new['alpha_main'] = alpha
    fpr = float(np.average(score >= tau, weights=weight))
    new['calibration'] = {'alpha': alpha, 'tau1': tau, 'date': datetime.now().isoformat(timespec='seconds'),
                          'n_benign_records': int(ok.sum()), 'n_benign_flows': float(weight.sum()), 'n_invalid_records': int((~ok).sum()),
                          'weight_col': weight_col, 'fpr_on_calibration_data': fpr, 'source_manifest': str(model.path)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding='utf-8')
    return {'manifest': str(out_path), **new['calibration']}
