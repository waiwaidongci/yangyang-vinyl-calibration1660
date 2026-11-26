import pytest
from fastapi.testclient import TestClient

from src.config.database import Base, Session, engine


@pytest.fixture()
def client(accounts):
    from src.main import app
    return TestClient(app)


def _headers(client, email):
    response = client.post('/api/auth/login', json={'email': email, 'password': 'Demo-2611!'})
    assert response.status_code == 200
    return {'Authorization': 'Bearer ' + response.json()['access_token']}


def _counts(relistens):
    return {'0.2': {'samples': 10, 'relistens': relistens}, '0.8': {'samples': 10, 'relistens': 9}}


def test_batch_lifecycle_and_access_control(client):
    analyst = _headers(client, 'analyst@demo.local')
    admin = _headers(client, 'admin@demo.local')
    viewer = _headers(client, 'viewer@demo.local')

    created = client.post('/api/calibration-batches', headers=analyst, json={
        'label': '十一月共享曲线', 'cutoff_on': '2026-11-18', 'branches': ['北馆', '南馆'],
    })
    assert created.status_code == 201
    batch_id = created.json()['id']
    assert created.json()['pending_branches'] == ['北馆', '南馆']

    assert client.post('/api/calibration-batches', headers=viewer, json={
        'label': '越权批次', 'cutoff_on': '2026-11-18', 'branches': ['北馆'],
    }).status_code == 403

    submitted = client.post(f'/api/calibration-batches/{batch_id}/submissions', headers=analyst,
                            json={'branch': '北馆', 'counts': _counts(3)})
    assert submitted.status_code == 201
    assert submitted.json()['batch']['status'] == 'collecting'

    retried = client.post(f'/api/calibration-batches/{batch_id}/submissions', headers=admin,
                          json={'branch': '北馆', 'counts': _counts(3)})
    assert retried.status_code == 201
    assert retried.json()['submission']['replayed'] is True
    assert retried.json()['batch']['submitted_samples'] == 20

    changed = client.post(f'/api/calibration-batches/{batch_id}/submissions', headers=analyst,
                          json={'branch': '北馆', 'counts': _counts(4)})
    assert changed.status_code == 409
    assert '另开一批' in changed.json()['detail']

    assert client.post(f'/api/calibration-batches/{batch_id}/finalize', headers=analyst).status_code == 409
    assert client.get('/api/calibration-batches/active-curve', headers=viewer).status_code == 404

    final = client.post(f'/api/calibration-batches/{batch_id}/submissions', headers=analyst,
                        json={'branch': '南馆', 'counts': _counts(2)})
    assert final.status_code == 201
    assert final.json()['batch']['status'] == 'active'

    curve = client.get('/api/calibration-batches/active-curve', headers=viewer)
    assert curve.status_code == 200
    assert curve.json()['batch_id'] == batch_id
    assert curve.json()['curve']['scores'] == [0.2, 0.8]


def test_validation_errors_are_422(client):
    analyst = _headers(client, 'analyst@demo.local')
    assert client.post('/api/calibration-batches', headers=analyst, json={
        'label': '坏截止日', 'cutoff_on': '2026-11-31', 'branches': ['北馆'],
    }).status_code == 422
    assert client.post('/api/calibration-batches', headers=analyst, json={
        'label': '空分馆', 'cutoff_on': '2026-11-18', 'branches': [],
    }).status_code == 422
    batch = client.post('/api/calibration-batches', headers=analyst, json={
        'label': '计数校验', 'cutoff_on': '2026-11-18', 'branches': ['北馆'],
    }).json()
    bad = client.post(f"/api/calibration-batches/{batch['id']}/submissions", headers=analyst,
                      json={'branch': '北馆', 'counts': {'0.2': {'samples': 0, 'relistens': 0}}})
    assert bad.status_code == 422
    outsider = client.post(f"/api/calibration-batches/{batch['id']}/submissions", headers=analyst,
                           json={'branch': '馆外', 'counts': _counts(1)})
    assert outsider.status_code == 409


def test_handoff_endpoint_freezes_curve_and_exports(client):
    analyst = _headers(client, 'analyst@demo.local')
    viewer = _headers(client, 'viewer@demo.local')
    batch = client.post('/api/calibration-batches', headers=analyst, json={
        'label': '交班批', 'cutoff_on': '2026-11-18', 'branches': ['北馆'],
    }).json()
    client.post(f"/api/calibration-batches/{batch['id']}/submissions", headers=analyst,
                json={'branch': '北馆', 'counts': _counts(1)})

    clips = [
        {'id': 'X1', 'record_ref': 'R1', 'side': 'A', 'start_seconds': 1, 'end_seconds': 5,
         'scored_on': '2026-12-02', 'raw_score': 0.8},
        {'id': 'X2', 'record_ref': 'R2', 'side': 'B', 'start_seconds': 6, 'end_seconds': 9,
         'scored_on': '2026-12-02', 'raw_score': 0.2},
    ]
    created = client.post('/api/calibration-batches/handoffs', headers=analyst,
                          json={'clips': clips, 'threshold': 0.65})
    assert created.status_code == 201
    body = created.json()
    assert body['curve_batch_id'] == batch['id']
    assert [row['action'] for row in body['rows']] == ['优先返听', '暂缓']

    exported = client.get(f"/api/calibration-batches/handoffs/{body['id']}/export", headers=viewer)
    assert exported.status_code == 200
    text = exported.text.lstrip('﻿')
    assert text.splitlines()[0].startswith('返听顺序,片段编号,唱片档号')
    assert len(text.splitlines()) == 3

    listed = client.get('/api/calibration-batches/handoffs', headers=viewer)
    assert listed.json()[0]['id'] == body['id']
    assert client.get('/api/calibration-batches/handoffs/999999', headers=viewer).status_code == 404
