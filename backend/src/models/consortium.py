from sqlalchemy import JSON, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class CalibrationBatch(Base):
    """One collection round over an explicit branch list and cutoff date."""

    __tablename__ = 'calibration_batches'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(String(140))
    cutoff_on: Mapped[str] = mapped_column(String(10), index=True)
    branches: Mapped[list] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    activated_at: Mapped[str | None] = mapped_column(String(32), nullable=True)
    curve: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    curve_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class BranchSubmission(Base):
    """A branch's per-score aggregate; unique per batch so retries never double count."""

    __tablename__ = 'branch_submissions'
    __table_args__ = (UniqueConstraint('batch_id', 'branch', name='uq_branch_submission'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey('calibration_batches.id'), index=True)
    branch: Mapped[str] = mapped_column(String(80))
    counts: Mapped[dict] = mapped_column(JSON)
    samples: Mapped[int] = mapped_column(Integer)
    relistens: Mapped[int] = mapped_column(Integer)
    counts_checksum: Mapped[str] = mapped_column(String(64))
    submitted_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    submitted_at: Mapped[str] = mapped_column(String(32))


class ActiveCurve(Base):
    """Singleton pointer to the one curve new handoffs must use."""

    __tablename__ = 'active_curve'

    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey('calibration_batches.id'), unique=True)
    generation: Mapped[int] = mapped_column(Integer)
    curve: Mapped[dict] = mapped_column(JSON)
    curve_checksum: Mapped[str] = mapped_column(String(64))
    activated_at: Mapped[str] = mapped_column(String(32))


class Handoff(Base):
    """An immutable scored handoff queue captured against one frozen curve."""

    __tablename__ = 'handoffs'

    id: Mapped[int] = mapped_column(primary_key=True)
    curve_batch_id: Mapped[int] = mapped_column(ForeignKey('calibration_batches.id'), index=True)
    curve_generation: Mapped[int] = mapped_column(Integer)
    curve_checksum: Mapped[str] = mapped_column(String(64))
    curve: Mapped[dict] = mapped_column(JSON)
    threshold: Mapped[float] = mapped_column()
    pending_count: Mapped[int] = mapped_column(Integer)
    action_count: Mapped[int] = mapped_column(Integer)
    rows: Mapped[list] = mapped_column(JSON)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
