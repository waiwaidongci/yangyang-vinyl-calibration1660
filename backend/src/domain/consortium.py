"""Branch batches that pool per-score counts into one shared calibration curve.

Each branch keeps its clips at home and submits only ``(raw_score, samples,
relistens)`` aggregates for confirmed clips before the batch cutoff.  Summing
those aggregates per score and running :func:`fit_counts` is exactly the same
computation as fitting every pooled clip one by one, because the weighted PAVA
groups equal scores before pooling.
"""

import hashlib
import json
from dataclasses import dataclass
from math import isfinite

from .calibration import Calibration, fit_counts
from .queue import PendingClip
from .records import MAX_SIDE_SECONDS, _day, _number, _text


MAX_BRANCHES = 200
MAX_SCORE_KNOTS = 2000
MAX_SAMPLES_PER_SCORE = 10_000_000
MAX_PENDING_CLIPS = 5000
DEFAULT_THRESHOLD = 0.65
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95


@dataclass(frozen=True)
class BatchDefinition:
    label: str
    cutoff_on: str
    branches: tuple[str, ...]


def normalize_batch(label, cutoff_on, branches):
    checked_label = _text(label, '批次名称')
    if len(checked_label) > 140:
        raise ValueError('批次名称最多 140 个可打印字符')
    checked_cutoff = _day(cutoff_on, '确认截止日')
    if not isinstance(branches, (list, tuple)) or not branches:
        raise ValueError('至少需要一个参与分馆')
    if len(branches) > MAX_BRANCHES:
        raise ValueError(f'参与分馆最多 {MAX_BRANCHES} 个')
    checked = []
    for branch in branches:
        name = _text(branch, '分馆名称')
        if name in checked:
            raise ValueError(f'参与分馆重复（{name}）')
        checked.append(name)
    return BatchDefinition(checked_label, checked_cutoff, tuple(checked))


def normalize_counts(raw):
    """Validate a branch aggregate and return ``{score: (samples, relistens)}``.

    Accepts either ``{"0.24": {"samples": 10, "relistens": 2}}`` or a list of
    ``{"raw_score": 0.24, "samples": 10, "relistens": 2}`` entries.
    """
    if isinstance(raw, dict):
        entries = [
            (_score(key), _pair(value, key))
            for key, value in raw.items()
        ]
    elif isinstance(raw, list):
        entries = []
        for index, entry in enumerate(raw, start=1):
            if not isinstance(entry, dict):
                raise ValueError(f'第 {index} 个原始分计数格式有误')
            score = _score(entry.get('raw_score'))
            entries.append((score, _pair(entry, score, named=True)))
    else:
        raise ValueError('原始分计数须为按分值索引的对象或条目列表')

    if not entries:
        raise ValueError('分馆计数不能为空')
    if len(entries) > MAX_SCORE_KNOTS:
        raise ValueError(f'单个分馆最多提交 {MAX_SCORE_KNOTS} 种原始分')
    counts = {}
    for score, pair in entries:
        if score in counts:
            raise ValueError(f'同一原始分重复提交（{score!r}）')
        counts[score] = pair
    return dict(sorted(counts.items()))


def merge_counts(submissions):
    """Sum branch aggregates by raw score.  Order does not affect the result."""
    merged = {}
    for counts in submissions:
        for score, (samples, relistens) in normalize_counts(counts).items():
            previous_samples, previous_relistens = merged.get(score, (0, 0))
            merged[score] = (previous_samples + samples, previous_relistens + relistens)
    if not merged:
        raise ValueError('没有可用于拟合的分馆计数')
    return merged


def fit_pooled(submissions):
    """Fit the shared curve from branch aggregates.

    Equivalent to ``fit_calibration`` over every pooled clip, as long as the
    branch aggregates were built from those same clips.
    """
    return fit_counts(merge_counts(submissions))


def counts_payload(counts):
    """Canonical JSON-friendly copy of a validated aggregate."""
    checked = normalize_counts(
        {repr(score): [samples, relistens] for score, (samples, relistens) in counts.items()}
    )
    return {repr(score): [samples, relistens] for score, (samples, relistens) in checked.items()}


def counts_checksum(counts):
    encoded = json.dumps(
        counts_payload(counts), ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def curve_checksum(curve):
    payload = curve.as_dict() if isinstance(curve, Calibration) else curve
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(',', ':')
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalize_pending_clips(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError('交班至少需要一条待判片段')
    if len(rows) > MAX_PENDING_CLIPS:
        raise ValueError(f'单次交班最多 {MAX_PENDING_CLIPS} 条待判片段')
    clips = []
    seen = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f'第 {index} 条待判片段格式有误')
        try:
            record_id = _text(row.get('id'), '片段编号')
            if record_id in seen:
                raise ValueError(f'片段编号重复（{record_id}）')
            side = _text(row.get('side'), '盘面').upper()
            if side not in ('A', 'B'):
                raise ValueError('盘面必须是 A 或 B')
            start = _number(row.get('start_seconds'), '片段起点', MAX_SIDE_SECONDS)
            end = _number(row.get('end_seconds'), '片段终点', MAX_SIDE_SECONDS)
            if end <= start:
                raise ValueError('片段终点必须大于起点')
            scored_on = _day(row.get('scored_on'), '质控打分日')
            raw_score = _number(row.get('raw_score'), '原始风险分', 1)
        except ValueError as error:
            raise ValueError(f'第 {index} 条待判片段：{error}') from error
        seen.add(record_id)
        clips.append(PendingClip(record_id, _text(row.get('record_ref'), '唱片档号'), side,
                                 start, end, scored_on, raw_score))
    return clips


def normalize_threshold(value):
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError('优先返听概率阈值须为数字')
    threshold = float(value)
    if not isfinite(threshold) or not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
        raise ValueError(f'优先返听概率阈值须在 {MIN_THRESHOLD} 至 {MAX_THRESHOLD} 之间')
    return threshold


def _score(value):
    if type(value) not in (int, float, str) or isinstance(value, bool):
        raise ValueError('原始风险分须为 0 至 1 的有限数字')
    try:
        score = float(value)
    except (ValueError, OverflowError):
        raise ValueError('原始风险分须为 0 至 1 的有限数字') from None
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError('原始风险分须为 0 至 1 的有限数字')
    return score


def _pair(value, score, named=False):
    if named:
        if not isinstance(value, dict):
            raise ValueError('原始分计数格式有误')
        if 'samples' not in value or 'relistens' not in value:
            raise ValueError(f'原始分 {score!r} 须同时填写样本数和返听数')
        samples, relistens = value['samples'], value['relistens']
    elif isinstance(value, dict):
        if 'samples' not in value or 'relistens' not in value:
            raise ValueError(f'原始分 {score!r} 须同时填写样本数和返听数')
        samples, relistens = value['samples'], value['relistens']
    elif isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f'原始分 {score!r} 的样本数和返听数须成对填写')
        samples, relistens = value
    else:
        raise ValueError(f'原始分 {score!r} 的计数格式有误')

    if type(samples) is not int or type(relistens) is not int:
        raise ValueError(f'原始分 {score!r} 的样本数和返听数须为整数')
    if samples < 1 or samples > MAX_SAMPLES_PER_SCORE:
        raise ValueError(f'原始分 {score!r} 的样本数须在 1 至 {MAX_SAMPLES_PER_SCORE} 之间')
    if not 0 <= relistens <= samples:
        raise ValueError(f'原始分 {score!r} 的返听数须在 0 至样本数之间')
    return samples, relistens
