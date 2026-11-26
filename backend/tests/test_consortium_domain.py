import pytest

from src.domain.calibration import Calibration, fit_calibration, fit_counts
from src.domain.consortium import (
    counts_checksum,
    curve_checksum,
    fit_pooled,
    merge_counts,
    normalize_batch,
    normalize_counts,
)


def test_pooled_counts_match_per_clip_fit_exactly():
    clips = [
        (0.10, 0), (0.10, 0), (0.10, 1),
        (0.20, 1), (0.20, 0),
        (0.30, 0), (0.30, 0), (0.30, 1), (0.30, 1),
        (0.40, 1), (0.40, 1), (0.40, 1),
        (0.55, 0), (0.55, 1),
    ]
    direct = fit_calibration(clips)
    # Split into three branch aggregates the way each branch would count locally.
    left = [(0.10, 0), (0.10, 0), (0.10, 1), (0.20, 1)]
    right = [(0.20, 0), (0.30, 0), (0.30, 0), (0.30, 1), (0.30, 1), (0.40, 1), (0.40, 1)]
    tail = [(0.40, 1), (0.55, 0), (0.55, 1)]
    pooled = fit_pooled([_counts(left), _counts(right), _counts(tail)])
    assert direct == pooled
    assert direct.as_dict() == pooled.as_dict()
    assert curve_checksum(direct) == curve_checksum(pooled)


def _counts(samples):
    counts = {}
    for score, label in samples:
        pair = counts.setdefault(repr(score), [0, 0])
        pair[0] += 1
        pair[1] += label
    return counts


def test_merge_counts_is_order_independent():
    a = {repr(0.2): [3, 1], repr(0.5): [2, 2]}
    b = {repr(0.2): [4, 0], repr(0.8): [5, 4]}
    assert merge_counts([a, b]) == merge_counts([b, a])
    assert merge_counts([a, b]) == {0.2: (7, 1), 0.5: (2, 2), 0.8: (5, 4)}
    assert counts_checksum(normalize_counts(a)) == counts_checksum(normalize_counts(a))


def test_fit_counts_rejects_degenerate_sets():
    with pytest.raises(ValueError, match='两种不同'):
        fit_counts({0.5: (4, 2)})
    with pytest.raises(ValueError, match='同时包含'):
        fit_counts({0.1: (3, 0), 0.9: (3, 0)})
    with pytest.raises(ValueError, match='同时包含'):
        fit_counts({0.1: (3, 3), 0.9: (3, 3)})
    with pytest.raises(ValueError, match='返听数'):
        fit_counts({0.1: (3, 4), 0.9: (3, 3)})


def test_curve_round_trip_and_tamper_detection():
    original = fit_calibration([(0.1, 0), (0.2, 1), (0.3, 0), (0.3, 1), (0.4, 1)])
    restored = Calibration.from_dict(original.as_dict())
    assert restored == original
    for score in (0.05, 0.15, 0.25, 0.35, 0.5):
        assert restored.predict(score) == pytest.approx(original.predict(score))

    payload = original.as_dict()
    payload['probabilities'][0] += 0.1
    with pytest.raises(ValueError, match='单调|一致'):
        Calibration.from_dict(payload)

    payload = original.as_dict()
    payload['pools'][0]['last'] += 99
    with pytest.raises(ValueError, match='分段'):
        Calibration.from_dict(payload)


def test_normalize_batch_and_counts_validation():
    definition = normalize_batch('十一月共享曲线', '2026-11-18', ['北馆', '南馆'])
    assert definition.branches == ('北馆', '南馆')
    with pytest.raises(ValueError, match='重复'):
        normalize_batch('批次', '2026-11-18', ['北馆', '北馆'])
    with pytest.raises(ValueError, match='截止日'):
        normalize_batch('批次', '2026-13-01', ['北馆'])

    assert normalize_counts({'0.3': {'samples': 4, 'relistens': 1}}) == {0.3: (4, 1)}
    assert normalize_counts([{'raw_score': 0.3, 'samples': 4, 'relistens': 1}]) == {0.3: (4, 1)}
    with pytest.raises(ValueError, match='样本数'):
        normalize_counts({'0.3': {'samples': 0, 'relistens': 0}})
    with pytest.raises(ValueError, match='返听数'):
        normalize_counts({'0.3': {'samples': 2, 'relistens': 3}})
    with pytest.raises(ValueError, match='重复'):
        normalize_counts([{'raw_score': 0.3, 'samples': 1, 'relistens': 0},
                          {'raw_score': 0.3, 'samples': 1, 'relistens': 1}])
