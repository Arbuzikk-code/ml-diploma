"""Некорректный вход: ошибка всей пачки или пометка записи, без падения сервиса."""
import numpy as np
import pandas as pd
import pytest

from nids_service import ERROR_VERDICT, InputSchemaError, classify


def test_missing_feature_rejects_batch(sample):
    with pytest.raises(InputSchemaError, match='нет обязательного признака IN_BYTES'):
        classify(sample.drop(columns='IN_BYTES'))


@pytest.mark.parametrize('column, value, reason', [
    ('IN_BYTES', np.nan, 'пропуск'),
    ('IN_PKTS', -3, 'отрицательное значение'),
    ('TCP_FLAGS', 2.5, 'нецелое значение'),
    ('OUT_BYTES', 'abc', 'не число'),
    ('PROTOCOL', 70_000, 'вне диапазона'),
    ('DURATION_IN', np.inf, 'бесконечность'),
])
def test_bad_value_marks_only_its_record(sample, column, value, reason):
    batch = sample.head(20).copy()
    batch[column] = batch[column].astype(object)
    batch.loc[3, column] = value
    result = classify(batch)
    assert len(result) == 20
    assert result.loc[3, 'verdict'] == ERROR_VERDICT and reason in result.loc[3, 'error'] and column in result.loc[3, 'error']
    assert np.isnan(result.loc[3, 'score_l1'])
    ok = result.drop(index=3)
    assert ok['verdict'].isin(['норма', 'атака']).all() and ok['error'].isna().all()
    # остальные записи получают тот же ответ, что без испорченной
    clean = classify(sample.head(20)).drop(index=3)
    pd.testing.assert_series_equal(ok['score_l1'], clean['score_l1'])


def test_several_problems_in_one_record(sample):
    batch = sample.head(2).copy().astype({'IN_BYTES': object, 'IN_PKTS': object})
    batch.loc[0, ['IN_BYTES', 'IN_PKTS']] = [-1, np.nan]
    error = classify(batch).loc[0, 'error']
    assert 'IN_BYTES: отрицательное значение' in error and 'IN_PKTS: пропуск' in error


def test_empty_batch(sample):
    result = classify(sample.head(0))
    assert len(result) == 0 and 'verdict' in result.columns


def test_single_record(sample):
    result = classify(sample.head(1))
    assert len(result) == 1 and result.loc[0, 'verdict'] in ('норма', 'атака')


def test_unknown_alpha_rejected(sample):
    with pytest.raises(InputSchemaError, match='нет порога'):
        classify(sample.head(5), alpha=0.05)


def test_all_records_invalid(sample):
    batch = sample.head(3).copy()
    batch['IN_BYTES'] = -1
    result = classify(batch)
    assert (result['verdict'] == ERROR_VERDICT).all()
