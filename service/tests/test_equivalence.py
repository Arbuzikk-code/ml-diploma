"""Эквивалентность сервиса и раздела 10: (а) ответы на test 10.5; (б) сырые записи → те же ответы, что после шагов ноутбука 01."""
import numpy as np

import preprocessing as prep
from conftest import answer_codes
from nids_service import classify


def test_reference_test_rows_match_section_10_5(reference, model):
    """(а) Строки многоклассового test 10.5: коды ответов совпадают по каждой строке, score_l1 — с точностью 1e-12 (оба α)."""
    man = model.manifest
    for alpha in (man['alpha_main'], man['alpha_strict']):
        result = classify(reference, alpha=alpha)
        assert len(result) == len(reference)
        codes = answer_codes(result, man['classes'], man['unknown_label'])
        mismatch = np.flatnonzero(codes != reference[f'code_{alpha!r}'].to_numpy())
        assert len(mismatch) == 0, f'α = {alpha}: расхождение в {len(mismatch)} строках, первые {mismatch[:5]}'
        assert np.allclose(result['score_l1'].to_numpy(), reference['score_l1'].to_numpy(), rtol=0, atol=1e-12)


def notebook_steps(raw):
    """Шаги ноутбука 01 (раздел 4) для обучающих данных: unify_schema → clean_columns → l7_family (без дедупликации)."""
    df = raw.copy()
    prep.unify_schema(df)
    prep.clean_columns(df)
    df['L7_PROTO'] = prep.l7_family(df['L7_PROTO'])
    return df


def test_raw_records_match_training_preprocessing(raw_sample, model):
    """(б) 50 000 сырых записей: classify(сырые) == classify(после шагов ноутбука 01) — коды и score_l1."""
    man = model.manifest
    assert (raw_sample['L7_PROTO'] != np.floor(raw_sample['L7_PROTO'])).any()        # в сырых данных есть дробные коды L7_PROTO
    raw_result = classify(raw_sample)
    nb_result = classify(notebook_steps(raw_sample))
    assert (raw_result['verdict'] != 'ошибка входных данных').all()
    assert np.array_equal(answer_codes(raw_result, man['classes'], man['unknown_label']),
                          answer_codes(nb_result, man['classes'], man['unknown_label']))
    assert np.allclose(raw_result['score_l1'].to_numpy(), nb_result['score_l1'].to_numpy(), rtol=0, atol=1e-12)


def test_prepare_features_equals_notebook_matrix(raw_sample, features):
    """Матрица признаков сервиса из сырых записей совпадает с model_frame после шагов ноутбука 01 (значения и типы)."""
    import pandas as pd
    pd.testing.assert_frame_equal(prep.prepare_features(raw_sample, features), prep.model_frame(notebook_steps(raw_sample), features))
