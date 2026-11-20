"""Командная строка: classify (parquet → jsonl / csv / parquet пачками), calibrate, info."""
import json

import pandas as pd

from nids_service.cli import main


def test_classify_formats_and_batches(sample, tmp_path, capsys):
    src = tmp_path / 'in.parquet'
    sample.drop(columns=[c for c in sample.columns if c.startswith('code_')]).to_parquet(src, index=False)
    ref = None
    for suffix in ('jsonl', 'csv', 'parquet'):
        out = tmp_path / f'out.{suffix}'
        assert main(['classify', str(src), '-o', str(out), '--batch-size', '1234']) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary['records'] == len(sample) and summary['errors'] == 0
        frame = {'jsonl': lambda p: pd.read_json(p, lines=True), 'csv': pd.read_csv, 'parquet': pd.read_parquet}[suffix](out)
        assert len(frame) == len(sample)
        ref = frame['verdict'].tolist() if ref is None else ref
        assert frame['verdict'].tolist() == ref


def test_info_and_calibrate(sample, tmp_path, capsys):
    assert main(['info']) == 0
    assert json.loads(capsys.readouterr().out)['architecture'] == 'system'
    benign = sample[sample['Attack'] == 'Benign']
    src = tmp_path / 'benign.csv'
    benign.to_csv(src, index=False)
    out = tmp_path / 'm.json'
    assert main(['calibrate', str(src), '--alpha', '0.001', '--weight-col', 'n', '-o', str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['n_benign_records'] == len(benign) and out.exists()


def test_missing_feature_exit_code(sample, tmp_path, capsys):
    src = tmp_path / 'bad.csv'
    sample.drop(columns='IN_BYTES').head(10).to_csv(src, index=False)
    assert main(['classify', str(src), '-o', str(tmp_path / 'o.jsonl')]) == 2
    assert 'IN_BYTES' in capsys.readouterr().err
