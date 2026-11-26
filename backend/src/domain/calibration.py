"""Weighted isotonic fit and interpolation on observed score knots."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import repeat
from math import isfinite


@dataclass(frozen=True)
class Pool:
    first: int
    last: int
    count: int
    positives: int

    @property
    def probability(self):
        return self.positives / self.count


@dataclass(frozen=True)
class Calibration:
    scores: tuple[float, ...]
    probabilities: tuple[float, ...]
    pools: tuple[Pool, ...]

    def predict(self, score):
        right = bisect_left(self.scores, score)
        if right == 0:
            return self.probabilities[0]
        if right == len(self.scores):
            return self.probabilities[-1]
        if score == self.scores[right]:
            return self.probabilities[right]
        left = right - 1
        fraction = (score - self.scores[left]) / (self.scores[right] - self.scores[left])
        low, high = self.probabilities[left], self.probabilities[right]
        return low + fraction * (high - low)

    def outside_support(self, score):
        return score < self.scores[0] or score > self.scores[-1]

    def as_dict(self):
        return {
            'scores': list(self.scores),
            'probabilities': list(self.probabilities),
            'pools': [
                {'first': pool.first, 'last': pool.last, 'count': pool.count, 'positives': pool.positives}
                for pool in self.pools
            ],
        }

    @classmethod
    def from_dict(cls, payload):
        """Rebuild a curve persisted by ``as_dict`` and reject damaged payloads."""
        if not isinstance(payload, dict):
            raise ValueError('校准曲线格式有误')
        scores, probabilities, pools = payload.get('scores'), payload.get('probabilities'), payload.get('pools')
        if not isinstance(scores, list) or not isinstance(probabilities, list) or not isinstance(pools, list):
            raise ValueError('校准曲线缺少分值或概率')
        if not scores or len(scores) != len(probabilities):
            raise ValueError('校准曲线分值、概率和分段数量不一致')
        checked_scores = tuple(_finite_score(score) for score in scores)
        if any(left >= right for left, right in zip(checked_scores, checked_scores[1:])):
            raise ValueError('校准曲线分值必须严格递增')
        checked_probabilities = tuple(_probability(probability) for probability in probabilities)
        if any(left > right for left, right in zip(checked_probabilities, checked_probabilities[1:])):
            raise ValueError('校准概率必须随风险分单调不减')
        checked_pools = []
        cursor = 0
        for pool in pools:
            if not isinstance(pool, dict):
                raise ValueError('校准曲线分段格式有误')
            first, last = pool.get('first'), pool.get('last')
            count, positives = pool.get('count'), pool.get('positives')
            if type(first) is not int or type(last) is not int or first != cursor or last < first:
                raise ValueError('校准曲线分段边界不连续')
            if type(count) is not int or type(positives) is not int or count < 1 or not 0 <= positives <= count:
                raise ValueError('校准曲线分段计数有误')
            if last >= len(checked_scores):
                raise ValueError('校准曲线分段超出分值数量')
            expected = positives / count
            if any(abs(probability - expected) > 1e-12 for probability in checked_probabilities[first:last + 1]):
                raise ValueError('校准曲线分段概率与计数不一致')
            checked_pools.append(Pool(first, last, count, positives))
            cursor = last + 1
        if cursor != len(checked_scores):
            raise ValueError('校准曲线分段未覆盖全部分值')
        return cls(checked_scores, checked_probabilities, tuple(checked_pools))


def fit_calibration(samples):
    """Each sample has one vote, including samples with the same raw score."""
    counts = defaultdict(int)
    positives = defaultdict(int)
    for score, label in samples:
        counts[score] += 1
        positives[score] += label
    return fit_counts({score: (counts[score], positives[score]) for score in counts})


def fit_counts(counts):
    """Weighted PAVA from per-score ``(sample count, relisten count)`` pairs.

    Pooling branch submissions first and running this function is identical to
    running :func:`fit_calibration` on every underlying clip: both paths group
    equal raw scores before the same weighted pooling loop.
    """
    if not isinstance(counts, dict) or not counts:
        raise ValueError('训练集至少需要两种不同原始风险分')
    for score, pair in counts.items():
        if type(score) not in (int, float) or isinstance(score, bool) or not isfinite(score):
            raise ValueError('原始风险分须为有限数字')
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('原始分计数须包含样本数和返听数')
        sample_count, positives = pair
        if type(sample_count) is not int or type(positives) is not int or sample_count < 1 or not 0 <= positives <= sample_count:
            raise ValueError('原始分计数须为非负整数，且返听数不超过样本数')

    scores = tuple(sorted(counts))
    if len(scores) < 2:
        raise ValueError('训练集至少需要两种不同原始风险分')
    total = sum(counts[score][0] for score in scores)
    total_positives = sum(counts[score][1] for score in scores)
    if total_positives in (0, total):
        raise ValueError('训练集须同时包含需要返听和无需返听的人工确认结论')

    pools = []
    for index, score in enumerate(scores):
        sample_count, positives = counts[score]
        right = Pool(index, index, sample_count, positives)
        while pools:
            left = pools[-1]
            # Integer comparisons preserve ties exactly and combine equal plateaus.
            if left.positives * right.count < right.positives * left.count:
                break
            pools.pop()
            right = Pool(left.first, right.last, left.count + right.count, left.positives + right.positives)
        pools.append(right)

    probabilities = tuple(
        probability
        for pool in pools
        for probability in repeat(pool.probability, pool.last - pool.first + 1)
    )
    return Calibration(scores, probabilities, tuple(pools))


def _finite_score(score):
    if type(score) not in (int, float) or isinstance(score, bool) or not isfinite(score) or not 0 <= score <= 1:
        raise ValueError('校准曲线分值须在 0 至 1 之间')
    return float(score)


def _probability(probability):
    if type(probability) not in (int, float) or isinstance(probability, bool) or not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('校准概率须在 0 至 1 之间')
    return float(probability)
