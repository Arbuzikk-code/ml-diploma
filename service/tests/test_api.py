"""Контракт HTTP API: /classify, /health, /model; ошибки 422; размер пачки; сквозные поля; порядок записей."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from nids_service.api import create_app, to_records


@pytest.fixture(scope='module')
def client():
    with TestClient(create_app(max_records=1_000)) as c:
        yield c


def records(frame, n):
    part = frame.head(n).copy()
    part['IPV4_SRC_ADDR'] = [f'10.0.0.{i % 250}' for i in range(n)]
    part['L4_DST_PORT'] = np.arange(n) + 1000
    part['flow_id'] = [f'f{i}' for i in range(n)]
    return to_records(part.drop(columns=[c for c in part.columns if c.startswith('code_') or c in ('score_l1', 'Attack')]))


def test_health(client):
    body = client.get('/health').json()
    assert body['status'] == 'ok' and '#' in body['model_version']


def test_model_summary(client, model):
    body = client.get('/model').json()
    assert body['architecture'] == 'system' and body['features'] == model.manifest['features']
    assert body['tau3'] == model.manifest['thresholds']['tau3'] and set(body['tau1']) == {'0.001', '0.0001'}
    assert body['classes'] == model.manifest['classes'] and 'sklearn' in body['versions']


def test_classify_contract_order_passthrough(client, sample, reference):
    recs = records(sample, 50)
    response = client.post('/classify', json={'records': recs})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {'results', 'model_version', 'alpha', 'n_errors'} and body['alpha'] == 0.001 and body['n_errors'] == 0
    results = body['results']
    assert [r['flow_id'] for r in results] == [f'f{i}' for i in range(50)]              # порядок сохраняется
    assert [r['IPV4_SRC_ADDR'] for r in results] == [r['IPV4_SRC_ADDR'] for r in recs]  # сквозные поля без изменений
    assert [r['L4_DST_PORT'] for r in results] == [r['L4_DST_PORT'] for r in recs]
    expected = {'verdict', 'attack_type', 'type_status', 'score_l1', 'confidence_l2', 'alpha', 'model_version', 'error'}
    assert expected <= set(results[0])
    assert np.allclose([r['score_l1'] for r in results], sample['score_l1'].head(50).to_numpy(), rtol=0, atol=1e-12)


def test_classify_alpha_strict(client, sample):
    body = client.post('/classify', json={'records': records(sample, 5), 'alpha': 0.0001}).json()
    assert body['alpha'] == 0.0001 and all(r['alpha'] == 0.0001 for r in body['results'])


def test_record_error_is_reported_not_raised(client, sample):
    recs = records(sample, 3)
    recs[1]['IN_BYTES'] = -5
    body = client.post('/classify', json={'records': recs}).json()
    assert body['n_errors'] == 1 and body['results'][1]['verdict'] == 'ошибка входных данных'
    assert 'IN_BYTES' in body['results'][1]['error'] and body['results'][1]['score_l1'] is None


@pytest.mark.parametrize('payload, text', [
    ({'records': []}, 'пустая пачка'),
    ({'records': [{'IN_BYTES': 1}]}, 'нет обязательного признака'),
    ({'records': 'не список'}, None),
])
def test_422(client, payload, text):
    response = client.post('/classify', json=payload)
    assert response.status_code == 422
    if text:
        assert any(text in p for p in response.json()['detail']['problems'])


def test_batch_size_limit(client, sample, reference):
    recs = records(reference, 1_001)
    response = client.post('/classify', json={'records': recs})
    assert response.status_code == 422 and 'допустимо не больше 1000' in response.json()['detail']['problems'][0]


def test_unknown_alpha_422(client, sample):
    response = client.post('/classify', json={'records': records(sample, 2), 'alpha': 0.5})
    assert response.status_code == 422 and 'нет порога' in response.json()['detail']['problems'][0]
