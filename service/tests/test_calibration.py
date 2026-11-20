"""Калибровка порога τ1: по норме validation воспроизводит manifest; FPR на калибровочных данных ≤ α; исходный manifest цел."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from conftest import REPO
from nids_service import calibrate, classify


@pytest.fixture(scope='module')
def benign_val():
    val = pd.read_parquet(REPO / 'data' / 'processed' / 'val.parquet')
    return val[val['Label'] == 0].reset_index(drop=True)


@pytest.mark.parametrize('alpha', [1e-3, 1e-4])
def test_calibration_reproduces_manifest(benign_val, model, tmp_path, alpha):
    manifest_bytes = model.path.read_bytes()
    out = tmp_path / f'manifest.calibrated.{alpha}.json'
    info = calibrate(benign_val, alpha, weight_col='n', out_path=out)
    assert info['tau1'] == pytest.approx(model.manifest['thresholds']['tau1'][repr(alpha)], abs=1e-12)
    assert info['fpr_on_calibration_data'] <= alpha * (1 + 1e-9)
    assert info['n_benign_records'] == len(benign_val) and info['n_benign_flows'] == benign_val['n'].sum()
    assert hashlib.sha1(model.path.read_bytes()).digest() == hashlib.sha1(manifest_bytes).digest()   # исходный manifest не тронут
    new = json.loads(out.read_text(encoding='utf-8'))
    assert new['alpha_main'] == alpha and list(new['thresholds']['tau1']) == [repr(alpha)] and new['calibration']['alpha'] == alpha


def test_calibrated_manifest_is_used_by_classify(benign_val, tmp_path):
    """classify с калиброванным manifest: доля тревог по потокам на норме калибровки ≤ α."""
    alpha = 0.01
    out = tmp_path / 'manifest.calibrated.json'
    calibrate(benign_val, alpha, weight_col='n', out_path=out)
    result = classify(benign_val, manifest_path=out)
    assert (result['alpha'] == alpha).all()
    assert np.average(result['verdict'] == 'атака', weights=benign_val['n']) <= alpha * (1 + 1e-9)


def test_calibration_never_overwrites_source(benign_val, model):
    from nids_service import InputSchemaError
    with pytest.raises(InputSchemaError, match='не перезаписывает'):
        calibrate(benign_val.head(1000), 1e-3, out_path=model.path)


def test_unweighted_calibration(benign_val, tmp_path):
    info = calibrate(benign_val.head(20_000), 1e-3, out_path=tmp_path / 'm.json')
    assert info['n_benign_flows'] == 20_000 and info['weight_col'] is None
