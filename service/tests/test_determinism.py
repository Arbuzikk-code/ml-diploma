"""Детерминированность: повторные вызовы на одних данных дают одинаковый ответ."""
import pandas as pd

from nids_service import classify


def test_two_calls_identical(sample):
    pd.testing.assert_frame_equal(classify(sample), classify(sample))


def test_batch_split_does_not_change_answer(sample):
    """Ответ записи не зависит от того, в какой пачке она пришла."""
    whole = classify(sample)
    parts = pd.concat([classify(sample.iloc[i:i + 700]) for i in range(0, len(sample), 700)], ignore_index=True)
    pd.testing.assert_frame_equal(whole, parts)
