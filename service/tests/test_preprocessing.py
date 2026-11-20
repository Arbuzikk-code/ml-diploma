"""Подготовка признаков: l7_family, удаление признаков, приведение типов, идемпотентность, независимость от лишних столбцов."""
import numpy as np
import pandas as pd
import pytest

import preprocessing as prep
from nids_service import classify


def test_l7_family_values():
    out = prep.l7_family(pd.Series([5.126, 130.0, 131.0, 7.0, 7.178, 91.0], dtype='float32'))
    assert out.tolist() == [5, 7, 7, 7, 7, 91]
    assert out.dtype == 'int16'


def test_clean_columns_removes_drop_reasons_and_ip():
    frame = pd.DataFrame({c: [1] for c in [*prep.DROP_REASONS, *prep.IP_COLUMNS, 'IN_BYTES']})
    prep.clean_columns(frame)
    assert list(frame.columns) == ['IN_BYTES']


def test_prepare_features_output_columns_and_types(sample, features):
    extra = sample.assign(**{c: 1 for c in prep.DROP_REASONS}, IPV4_SRC_ADDR='10.0.0.1')
    X = prep.prepare_features(extra, features)
    assert list(X.columns) == features
    for c in features:
        expected = 'float64' if c == 'L7_PROTO' else prep.FEATURE_DTYPES[c]
        assert X[c].dtype == expected, c


def test_type_cast_checks():
    assert prep.cast_column(np.array([1.0, 2.0]), 'int16', 'x').dtype == 'int16'
    with pytest.raises(ValueError, match='дробные'):
        prep.cast_column(np.array([1.5]), 'int16', 'x')
    with pytest.raises(ValueError, match='вне диапазона'):
        prep.cast_column(np.array([40_000]), 'int16', 'x')


def test_idempotent_on_processed_data(sample, features):
    """На уже обработанных данных prepare_features = model_frame; повторное применение ничего не меняет."""
    once = prep.prepare_features(sample, features)
    pd.testing.assert_frame_equal(once, prep.model_frame(sample, features))
    pd.testing.assert_frame_equal(prep.prepare_features(once, features), once)


def test_processed_test_part_unchanged(features):
    """Идемпотентность на data/processed/test.parquet (все строки)."""
    test = pd.read_parquet(_processed('test'))
    pd.testing.assert_frame_equal(prep.prepare_features(test, features), prep.model_frame(test, features))


def _processed(name):
    from conftest import REPO
    return REPO / 'data' / 'processed' / f'{name}.parquet'


def test_extra_columns_and_order_do_not_change_answer(sample, features):
    base = classify(sample)
    shuffled = sample[list(reversed(sample.columns))].assign(junk='x', IN_BYTES_COPY=sample['IN_BYTES'])
    other = classify(shuffled)
    cols = ['verdict', 'attack_type', 'type_status', 'score_l1', 'confidence_l2']
    pd.testing.assert_frame_equal(base[cols], other[cols])
