from collections import defaultdict

import pytest
from fastapi import HTTPException

from src.domain.calibration import fit_calibration, fit_counts
from src.domain.consortium import curve_checksum, fit_pooled
from src.domain.project import demo_rows
from src.domain.records import normalize_rows
from src.services import consortium as service


def _branch_counts(rows, branches):
    """Aggregate confirmed clips per branch exactly as branches would report them."""
    grouped = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for index, row in enumerate(sorted(rows, key=lambda item: item['id'])):
        pair = grouped[branches[index % len(branches)]][repr(row['raw_score'])]
        pair[0] += 1
        pair[1] += row['needs_relisten']
    return {branch: dict(scores) for branch, scores in grouped.items()}


def _clips(score_rows):
    return [
        {'id': f'X{index}', 'record_ref': f'R{index}', 'side': 'A', 'start_seconds': index,
         'end_seconds': index + 5, 'scored_on': '2026-12-02', 'raw_score': score}
        for index, score in enumerate(score_rows, start=1)
    ]


def test_demo_aggregates_reproduce_direct_fit(db, accounts):
    rows = normalize_rows(demo_rows())
    confirmed = [row for row in rows if row['needs_relisten'] is not None]
    direct = fit_calibration((row['raw_score'], row['needs_relisten']) for row in confirmed)
    aggregates = _branch_counts(confirmed, ['北馆', '南馆', '东馆'])
    assert fit_pooled(list(aggregates.values())) == direct

    analyst = accounts['analyst']
    batch = service.create_batch(db, '演示分批', '2026-11-18', list(aggregates), analyst)
    for name, counts in aggregates.items():
        service.submit(db, batch['id'], name, counts, analyst)
    active = service.active_curve(db)
    assert active['batch_id'] == batch['id']
    assert active['curve_checksum'] == curve_checksum(direct)
    assert active['curve'] == direct.as_dict()


def test_retry_is_idempotent_and_change_requires_new_batch(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '重试批', '2026-11-18', ['北馆', '南馆'], analyst)
    counts = {'0.2': {'samples': 10, 'relistens': 4}, '0.6': {'samples': 10, 'relistens': 1}}
    first, info = service.submit(db, batch['id'], '北馆', counts, analyst)
    again, info = service.submit(db, batch['id'], '北馆', counts, analyst)
    assert again['replayed'] is True and first['counts_checksum'] == again['counts_checksum']
    assert info['submitted_samples'] == 20 and info['status'] == 'collecting'

    with pytest.raises(HTTPException) as conflict:
        service.submit(db, batch['id'], '北馆', {'0.2': {'samples': 11, 'relistens': 4}}, analyst)
    assert conflict.value.status_code == 409
    assert '另开一批' in conflict.value.detail

    with pytest.raises(HTTPException):
        service.submit(db, batch['id'], '馆外', counts, analyst)
    with pytest.raises(ValueError, match='返听数'):
        service.submit(db, batch['id'], '南馆', {'0.2': {'samples': 2, 'relistens': 3}}, analyst)


def test_activation_waits_for_every_branch(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '收齐批', '2026-11-18', ['甲', '乙'], analyst)
    service.submit(db, batch['id'], '甲', {'0.4': {'samples': 5, 'relistens': 1},
                                          '0.8': {'samples': 5, 'relistens': 4}}, analyst)
    assert service.get_batch(db, batch['id'])['status'] == 'collecting'
    with pytest.raises(HTTPException) as missing:
        service.finalize(db, batch['id'], analyst)
    assert '乙' in missing.value.detail
    with pytest.raises(LookupError):
        service.active_curve(db)

    service.submit(db, batch['id'], '乙', {'0.4': {'samples': 3, 'relistens': 1},
                                          '0.8': {'samples': 3, 'relistens': 2}}, analyst)
    assert service.get_batch(db, batch['id'])['status'] == 'active'
    assert service.active_curve(db)['batch_id'] == batch['id']


def test_failed_fit_does_not_switch_curve(db, accounts):
    analyst = accounts['analyst']
    good = service.create_batch(db, '合格批', '2026-11-18', ['北馆'], analyst)
    service.submit(db, good['id'], '北馆', {'0.2': {'samples': 5, 'relistens': 1},
                                           '0.9': {'samples': 5, 'relistens': 4}}, analyst)
    before = service.active_curve(db)

    broken = service.create_batch(db, '单一结论批', '2026-11-19', ['南馆'], analyst)
    service.submit(db, broken['id'], '南馆', {'0.5': {'samples': 6, 'relistens': 0}}, analyst)
    info = service.get_batch(db, broken['id'])
    assert info['status'] == 'failed' and '两种不同' in info['error']
    after = service.active_curve(db)
    assert after['batch_id'] == before['batch_id'] and after['generation'] == before['generation']


def test_late_older_batch_never_rolls_curve_back(db, accounts):
    analyst = accounts['analyst']
    old = service.create_batch(db, '旧批', '2026-11-18', ['北馆', '南馆'], analyst)
    service.submit(db, old['id'], '北馆', {'0.3': {'samples': 4, 'relistens': 1},
                                         '0.7': {'samples': 4, 'relistens': 3}}, analyst)

    newer = service.create_batch(db, '新批', '2026-11-20', ['北馆'], analyst)
    service.submit(db, newer['id'], '北馆', {'0.3': {'samples': 8, 'relistens': 3},
                                           '0.7': {'samples': 8, 'relistens': 7}}, analyst)
    active_new = service.active_curve(db)
    assert active_new['batch_id'] == newer['id']

    # The older batch's final branch arrives after the newer batch already switched.
    info = service.submit(db, old['id'], '南馆', {'0.3': {'samples': 6, 'relistens': 2},
                                                '0.7': {'samples': 6, 'relistens': 5}}, analyst)[1]
    assert info['status'] == 'superseded'
    current = service.active_curve(db)
    assert current['batch_id'] == newer['id']
    assert current['generation'] == active_new['generation']
    assert current['curve'] == active_new['curve']

    with pytest.raises(HTTPException):
        service.submit(db, old['id'], '南馆', {'0.3': {'samples': 6, 'relistens': 3}}, analyst)


def test_finalize_resumes_interrupted_activation(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '续跑批', '2026-12-01', ['甲', '乙'], analyst)
    service.submit(db, batch['id'], '甲', {'0.4': {'samples': 6, 'relistens': 2},
                                         '0.8': {'samples': 6, 'relistens': 5}}, analyst)
    # Simulate a crash after storing the last submission but before switching.
    from src.domain.consortium import counts_checksum, counts_payload, normalize_counts
    from src.models.consortium import BranchSubmission
    counts = normalize_counts({'0.4': {'samples': 4, 'relistens': 1}, '0.8': {'samples': 4, 'relistens': 3}})
    db.add(BranchSubmission(batch_id=batch['id'], branch='乙', counts=counts_payload(counts),
                            samples=10, relistens=4, counts_checksum=counts_checksum(counts),
                            submitted_by=analyst.id, submitted_at='2026-12-01T00:00:00+00:00'))
    db.commit()
    assert service.get_batch(db, batch['id'])['status'] == 'collecting'

    resumed = service.finalize(db, batch['id'], analyst)
    assert resumed['status'] == 'active'
    assert service.active_curve(db)['batch_id'] == batch['id']
    with pytest.raises(HTTPException):
        service.finalize(db, batch['id'], analyst)


def test_submission_rejects_cutoff_mismatch(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '截止日批', '2026-11-18', ['北馆'], analyst)
    with pytest.raises(HTTPException) as mismatch:
        service.submit(db, batch['id'], '北馆', {'0.3': {'samples': 2, 'relistens': 1}},
                       analyst, cutoff_on='2026-11-20')
    assert mismatch.value.status_code == 409
    assert '2026-11-18' in mismatch.value.detail
    service.submit(db, batch['id'], '北馆', {'0.3': {'samples': 2, 'relistens': 1},
                                           '0.9': {'samples': 2, 'relistens': 2}},
                   analyst, cutoff_on='2026-11-18')
    assert service.get_batch(db, batch['id'])['status'] == 'active'


def test_batch_detail_exposes_merged_counts_for_audit(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '审计批', '2026-11-18', ['北馆', '南馆'], analyst)
    service.submit(db, batch['id'], '北馆', {'0.3': {'samples': 4, 'relistens': 1},
                                           '0.7': {'samples': 2, 'relistens': 1}}, analyst)
    info = service.submit(db, batch['id'], '南馆', {'0.3': {'samples': 6, 'relistens': 3},
                                                  '0.7': {'samples': 2, 'relistens': 2}}, analyst)[1]
    assert info['merged_counts'] == {'0.3': [10, 4], '0.7': [4, 3]}
    rebuilt = fit_counts({float(score): tuple(pair) for score, pair in info['merged_counts'].items()})
    active = service.active_curve(db)
    assert active['curve'] == rebuilt.as_dict()


def test_settle_is_idempotent_when_same_batch_settles_twice(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '并发收齐批', '2026-11-18', ['北馆', '南馆'], analyst)
    service.submit(db, batch['id'], '北馆', {'0.3': {'samples': 4, 'relistens': 1},
                                           '0.7': {'samples': 4, 'relistens': 3}}, analyst)
    service.submit(db, batch['id'], '南馆', {'0.3': {'samples': 2, 'relistens': 1},
                                           '0.7': {'samples': 2, 'relistens': 2}}, analyst)
    first = service.active_curve(db)
    assert first['batch_id'] == batch['id']

    # A racing settle for the same batch must neither bump the generation nor supersede it.
    from src.models.consortium import CalibrationBatch
    service._settle(db, db.get(CalibrationBatch, batch['id']))
    db.commit()
    again = service.active_curve(db)
    assert again['batch_id'] == batch['id']
    assert again['generation'] == first['generation']
    assert service.get_batch(db, batch['id'])['status'] == 'active'


def test_handoff_scores_against_active_curve_and_is_immutable(db, accounts):
    analyst = accounts['analyst']
    first = service.create_batch(db, '第一代', '2026-11-18', ['北馆'], analyst)
    service.submit(db, first['id'], '北馆', {'0.2': {'samples': 6, 'relistens': 1},
                                           '0.8': {'samples': 6, 'relistens': 5}}, analyst)
    clips = _clips([0.2, 0.8, 0.99])
    handoff = service.create_handoff(db, clips, 0.65, analyst)
    assert handoff['curve_batch_id'] == first['id'] and handoff['curve_generation'] == 1
    assert handoff['action_count'] == 2
    positions = [row['queue_position'] for row in handoff['rows'] if row['queue_position']]
    assert positions == [1, 2]

    # A newer batch switches the active curve; the old handoff keeps its snapshot.
    second = service.create_batch(db, '第二代', '2026-11-20', ['南馆'], analyst)
    service.submit(db, second['id'], '南馆', {'0.2': {'samples': 9, 'relistens': 8},
                                            '0.8': {'samples': 9, 'relistens': 9}}, analyst)
    stored = service.get_handoff(db, handoff['id'])
    assert stored['curve_batch_id'] == first['id']
    assert stored['curve_generation'] == 1
    assert stored['rows'] == handoff['rows']

    fresh = service.create_handoff(db, clips, 0.65, analyst)
    assert fresh['curve_batch_id'] == second['id'] and fresh['curve_generation'] == 2
    assert fresh['rows'][0]['probability'] != handoff['rows'][0]['probability']


def test_handoff_requires_active_curve(db, accounts):
    with pytest.raises(HTTPException) as missing:
        service.create_handoff(db, _clips([0.3]), 0.65, accounts['analyst'])
    assert missing.value.status_code == 409


def test_handoff_rejects_bad_threshold_and_clips(db, accounts):
    analyst = accounts['analyst']
    batch = service.create_batch(db, '交点批', '2026-11-18', ['北馆'], analyst)
    service.submit(db, batch['id'], '北馆', {'0.2': {'samples': 5, 'relistens': 1},
                                           '0.8': {'samples': 5, 'relistens': 4}}, analyst)
    with pytest.raises(ValueError):
        service.create_handoff(db, _clips([0.3]), 1.5, analyst)
    bad = _clips([0.3])
    bad[0]['end_seconds'] = bad[0]['start_seconds']
    with pytest.raises(ValueError, match='终点'):
        service.create_handoff(db, bad, 0.65, analyst)
    duplicated = _clips([0.3, 0.4])
    duplicated[1]['id'] = duplicated[0]['id']
    with pytest.raises(ValueError, match='重复'):
        service.create_handoff(db, duplicated, 0.65, analyst)
