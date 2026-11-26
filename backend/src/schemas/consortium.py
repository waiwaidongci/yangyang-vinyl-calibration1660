from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BatchCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    cutoff_on: str = Field(pattern=r'^\d{4}-\d{2}-\d{2}$')
    branches: list[str] = Field(min_length=1, max_length=200)


class BatchInfo(BaseModel):
    id: int
    label: str
    cutoff_on: str
    branches: list[str]
    status: str
    created_at: str
    activated_at: str | None
    submitted_branches: list[str]
    pending_branches: list[str]
    submitted_samples: int
    submitted_relistens: int
    curve_checksum: str | None
    error: str | None
    merged_counts: dict | None = None


class SubmissionCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    branch: str = Field(min_length=1, max_length=80)
    counts: Any
    cutoff_on: str | None = Field(default=None, pattern=r'^\d{4}-\d{2}-\d{2}$')


class SubmissionInfo(BaseModel):
    batch_id: int
    branch: str
    samples: int
    relistens: int
    counts: dict
    counts_checksum: str
    submitted_at: str
    replayed: bool


class SubmissionResult(BaseModel):
    submission: SubmissionInfo
    batch: BatchInfo


class CurveInfo(BaseModel):
    batch_id: int
    batch_label: str | None
    generation: int
    activated_at: str
    curve_checksum: str
    curve: dict


class HandoffCreate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    clips: list[dict] = Field(min_length=1, max_length=5000)
    threshold: float = 0.65


class HandoffSummary(BaseModel):
    id: int
    curve_batch_id: int
    curve_generation: int
    curve_checksum: str
    threshold: float
    pending_count: int
    action_count: int
    created_at: str


class HandoffInfo(HandoffSummary):
    rows: list[dict]
