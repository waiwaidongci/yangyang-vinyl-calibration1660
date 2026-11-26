"""Shared calibration batches: collection, idempotent intake, atomic activation."""

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import BatchStatus
from src.domain.calibration import Calibration
from src.domain.consortium import (
    curve_checksum,
    counts_checksum,
    counts_payload,
    fit_pooled,
    merge_counts,
    normalize_batch,
    normalize_counts,
    normalize_pending_clips,
    normalize_threshold,
)
from src.domain.queue import build_queue
from src.models.consortium import ActiveCurve, BranchSubmission, CalibrationBatch, Handoff
from src.utils.time import utc_stamp


ACTIVE_CURVE_ID = 1


def _batch_info(batch, submissions, include_counts=False):
    by_branch = {submission.branch: submission for submission in submissions}
    submitted = [branch for branch in batch.branches if branch in by_branch]
    info = {
        'id': batch.id,
        'label': batch.label,
        'cutoff_on': batch.cutoff_on,
        'branches': list(batch.branches),
        'status': batch.status,
        'created_at': batch.created_at,
        'activated_at': batch.activated_at,
        'submitted_branches': submitted,
        'pending_branches': [branch for branch in batch.branches if branch not in by_branch],
        'submitted_samples': sum(submission.samples for submission in submissions),
        'submitted_relistens': sum(submission.relistens for submission in submissions),
        'curve_checksum': batch.curve_checksum,
        'error': batch.error,
    }
    if include_counts:
        info['merged_counts'] = _merged_payload(submissions)
    return info


def _merged_payload(submissions):
    """Per-score totals as branches reported them, for audit against a pooled clip fit."""
    if not submissions:
        return {}
    merged = merge_counts([submission.counts for submission in submissions])
    return {repr(score): [samples, relistens] for score, (samples, relistens) in merged.items()}


def _submissions(session, batch_id):
    return list(session.scalars(
        select(BranchSubmission).where(BranchSubmission.batch_id == batch_id).order_by(BranchSubmission.id)
    ))


def _submission_info(submission, replayed=False):
    return {
        'batch_id': submission.batch_id,
        'branch': submission.branch,
        'samples': submission.samples,
        'relistens': submission.relistens,
        'counts': submission.counts,
        'counts_checksum': submission.counts_checksum,
        'submitted_at': submission.submitted_at,
        'replayed': replayed,
    }


def _get_batch(session, batch_id):
    batch = session.get(CalibrationBatch, batch_id)
    if batch is None:
        raise LookupError('找不到校准批次')
    return batch


def list_batches(session):
    batches = list(session.scalars(select(CalibrationBatch).order_by(CalibrationBatch.id.desc()).limit(100)))
    return [_batch_info(batch, _submissions(session, batch.id)) for batch in batches]


def get_batch(session, batch_id):
    batch = _get_batch(session, batch_id)
    return _batch_info(batch, _submissions(session, batch.id), include_counts=True)


def create_batch(session, label, cutoff_on, branches, actor):
    definition = normalize_batch(label, cutoff_on, branches)
    batch = CalibrationBatch(
        label=definition.label, cutoff_on=definition.cutoff_on, branches=list(definition.branches),
        status=BatchStatus.COLLECTING, created_by=actor.id, created_at=utc_stamp(),
    )
    session.add(batch)
    session.commit()
    return _batch_info(batch, [])


def submit(session, batch_id, branch, raw_counts, actor, cutoff_on=None):
    """Record one branch aggregate once per batch, then activate when all arrived.

    A retry with the same numbers returns the stored submission unchanged, so an
    interrupted intake never double counts.  Different numbers for a branch that
    already reported belong to a new batch and are rejected here.  When the
    branch echoes the cutoff it counted to, a mismatch is refused so clips
    confirmed after the cutoff never slip into the shared curve.
    """
    batch = _get_batch(session, batch_id)
    if not isinstance(branch, str) or branch.strip() not in batch.branches:
        raise HTTPException(409, '该分馆不在本批参与名单内')
    branch = branch.strip()
    if cutoff_on is not None and cutoff_on != batch.cutoff_on:
        raise HTTPException(409, f'本批确认截止日为 {batch.cutoff_on}，与提交声明的 {cutoff_on} 不符')
    counts = normalize_counts(raw_counts)
    checksum = counts_checksum(counts)
    existing = session.scalar(select(BranchSubmission).where(
        BranchSubmission.batch_id == batch.id, BranchSubmission.branch == branch
    ))
    if existing is not None:
        if existing.counts_checksum != checksum:
            raise HTTPException(409, '该分馆本批已提交不同计数，改数请另开一批')
        # Same numbers after an interrupted or repeated intake: never add again.
        return _submission_info(existing, replayed=True), get_batch(session, batch.id)
    if batch.status != BatchStatus.COLLECTING:
        raise HTTPException(409, '该批次已结束收数，改数请另开一批')

    samples = sum(pair[0] for pair in counts.values())
    relistens = sum(pair[1] for pair in counts.values())
    submission = BranchSubmission(
        batch_id=batch.id, branch=branch, counts=counts_payload(counts), samples=samples, relistens=relistens,
        counts_checksum=checksum, submitted_by=actor.id, submitted_at=utc_stamp(),
    )
    session.add(submission)
    try:
        session.flush()
    except IntegrityError:
        # A concurrent retry won the unique (batch, branch) slot: replay it.
        session.rollback()
        existing = session.scalar(select(BranchSubmission).where(
            BranchSubmission.batch_id == batch_id, BranchSubmission.branch == branch
        ))
        if existing is None:
            raise
        if existing.counts_checksum != checksum:
            raise HTTPException(409, '该分馆本批已提交不同计数，改数请另开一批') from None
        return _submission_info(existing, replayed=True), get_batch(session, batch_id)
    _settle(session, batch)
    session.commit()
    return _submission_info(submission), get_batch(session, batch.id)


def finalize(session, batch_id, actor):
    """Resume an interrupted batch: fit and switch if every branch has reported."""
    batch = _get_batch(session, batch_id)
    if batch.status != BatchStatus.COLLECTING:
        raise HTTPException(409, '只有收数中的批次可以续跑')
    submissions = _submissions(session, batch.id)
    missing = [branch for branch in batch.branches if branch not in {item.branch for item in submissions}]
    if missing:
        raise HTTPException(409, '仍有分馆未提交：' + '、'.join(missing))
    _settle(session, batch)
    session.commit()
    return get_batch(session, batch.id)


def _settle(session, batch):
    """Fit once all branches reported and switch atomically, never backwards."""
    submissions = [item for item in _submissions(session, batch.id)]
    if {item.branch for item in submissions} != set(batch.branches):
        return
    try:
        curve = fit_pooled([item.counts for item in submissions])
    except ValueError as error:
        batch.status = BatchStatus.FAILED
        batch.error = str(error)
        return

    snapshot = curve.as_dict()
    checksum = curve_checksum(curve)
    active = session.get(ActiveCurve, ACTIVE_CURVE_ID)
    if active is not None and active.batch_id == batch.id:
        # Concurrent settle already switched this batch; stay idempotent.
        batch.status = BatchStatus.ACTIVE
        batch.activated_at = batch.activated_at or active.activated_at
        batch.curve = snapshot
        batch.curve_checksum = checksum
        batch.error = None
        return
    if active is not None and batch.id < active.batch_id:
        # A late older batch is kept for audit but must not roll the curve back.
        batch.status = BatchStatus.SUPERSEDED
        batch.curve = snapshot
        batch.curve_checksum = checksum
        return

    if active is not None:
        previous = session.get(CalibrationBatch, active.batch_id)
        if previous is not None:
            previous.status = BatchStatus.SUPERSEDED
        active.batch_id = batch.id
        active.generation += 1
        active.curve = snapshot
        active.curve_checksum = checksum
        active.activated_at = utc_stamp()
    else:
        session.add(ActiveCurve(
            id=ACTIVE_CURVE_ID, batch_id=batch.id, generation=1, curve=snapshot,
            curve_checksum=checksum, activated_at=utc_stamp(),
        ))
    batch.status = BatchStatus.ACTIVE
    batch.activated_at = utc_stamp()
    batch.curve = snapshot
    batch.curve_checksum = checksum
    batch.error = None


def active_curve(session):
    active = session.get(ActiveCurve, ACTIVE_CURVE_ID)
    if active is None:
        raise LookupError('尚无生效的共享校准曲线')
    batch = session.get(CalibrationBatch, active.batch_id)
    return {
        'batch_id': active.batch_id,
        'batch_label': batch.label if batch else None,
        'generation': active.generation,
        'activated_at': active.activated_at,
        'curve_checksum': active.curve_checksum,
        'curve': active.curve,
    }


def create_handoff(session, clips, threshold, actor):
    """Score a queue against the curve effective right now and freeze the result."""
    active = session.get(ActiveCurve, ACTIVE_CURVE_ID)
    if active is None:
        raise HTTPException(409, '尚无生效的共享校准曲线，请先完成一批校准')
    threshold = normalize_threshold(threshold)
    pending = normalize_pending_clips(clips)
    model = Calibration.from_dict(active.curve)
    queue, action_count = build_queue(pending, model, threshold)
    handoff = Handoff(
        curve_batch_id=active.batch_id, curve_generation=active.generation, curve_checksum=active.curve_checksum,
        curve=active.curve, threshold=threshold, pending_count=len(queue), action_count=action_count,
        rows=queue, created_by=actor.id, created_at=utc_stamp(),
    )
    session.add(handoff)
    session.commit()
    return handoff_info(handoff)


def handoff_info(handoff):
    return {
        'id': handoff.id,
        'curve_batch_id': handoff.curve_batch_id,
        'curve_generation': handoff.curve_generation,
        'curve_checksum': handoff.curve_checksum,
        'threshold': handoff.threshold,
        'pending_count': handoff.pending_count,
        'action_count': handoff.action_count,
        'created_at': handoff.created_at,
        'rows': handoff.rows,
    }


def list_handoffs(session):
    handoffs = list(session.scalars(select(Handoff).order_by(Handoff.id.desc()).limit(100)))
    return [
        {
            'id': handoff.id, 'curve_batch_id': handoff.curve_batch_id,
            'curve_generation': handoff.curve_generation, 'curve_checksum': handoff.curve_checksum,
            'threshold': handoff.threshold, 'pending_count': handoff.pending_count,
            'action_count': handoff.action_count, 'created_at': handoff.created_at,
        }
        for handoff in handoffs
    ]


def get_handoff(session, handoff_id):
    handoff = session.get(Handoff, handoff_id)
    if handoff is None:
        raise LookupError('找不到交班记录')
    return handoff_info(handoff)
