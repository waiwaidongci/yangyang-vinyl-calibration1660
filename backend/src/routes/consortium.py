from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Db, Writer
from src.domain.reporting import HANDOFF_FIELDS
from src.schemas.consortium import (
    BatchCreate,
    BatchInfo,
    CurveInfo,
    HandoffCreate,
    HandoffInfo,
    HandoffSummary,
    SubmissionCreate,
    SubmissionResult,
)
from src.services import consortium
from src.utils.csv_files import write_rows


router = APIRouter(prefix='/calibration-batches')


@router.get('', response_model=list[BatchInfo])
def list_all(session: Db, actor: Actor):
    return consortium.list_batches(session)


@router.post('', response_model=BatchInfo, status_code=201)
def create(payload: BatchCreate, session: Db, actor: Writer):
    return consortium.create_batch(session, payload.label, payload.cutoff_on, payload.branches, actor)


@router.get('/active-curve', response_model=CurveInfo)
def active_curve(session: Db, actor: Actor):
    return consortium.active_curve(session)


@router.get('/handoffs', response_model=list[HandoffSummary])
def handoffs(session: Db, actor: Actor):
    return consortium.list_handoffs(session)


@router.post('/handoffs', response_model=HandoffInfo, status_code=201)
def create_handoff(payload: HandoffCreate, session: Db, actor: Writer):
    return consortium.create_handoff(session, payload.clips, payload.threshold, actor)


@router.get('/handoffs/{handoff_id}', response_model=HandoffInfo)
def handoff(handoff_id: int, session: Db, actor: Actor):
    return consortium.get_handoff(session, handoff_id)


@router.get('/handoffs/{handoff_id}/export')
def export_handoff(handoff_id: int, session: Db, actor: Actor):
    record = consortium.get_handoff(session, handoff_id)
    rows = [
        {HANDOFF_FIELDS[key]: value for key, value in row.items() if key in HANDOFF_FIELDS}
        for row in record['rows']
    ]
    return Response(
        write_rows(list(HANDOFF_FIELDS.values()), rows), media_type='text/csv',
        headers={'Content-Disposition': f'attachment; filename="handoff-{handoff_id}-queue.csv"'},
    )


@router.get('/{batch_id}', response_model=BatchInfo)
def detail(batch_id: int, session: Db, actor: Actor):
    return consortium.get_batch(session, batch_id)


@router.post('/{batch_id}/submissions', response_model=SubmissionResult, status_code=201)
def submit(batch_id: int, payload: SubmissionCreate, session: Db, actor: Writer):
    submission, batch = consortium.submit(
        session, batch_id, payload.branch, payload.counts, actor, payload.cutoff_on
    )
    return {'submission': submission, 'batch': batch}


@router.post('/{batch_id}/finalize', response_model=BatchInfo)
def finalize(batch_id: int, session: Db, actor: Writer):
    return consortium.finalize(session, batch_id, actor)
