"""SQLAlchemy persistence layer for runs, live telemetry events, and check results."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    select,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from agentsphere.models import CheckResult, Event, EventType, Run, RunStatus


class Base(DeclarativeBase):
    """Declarative base for AgentSphere SQLAlchemy ORM tables."""


class RunRow(Base):
    """Persisted summary record for one evaluation run."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(128), index=True)
    config_name: Mapped[str] = mapped_column(String(128), index=True)
    trial: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(32), index=True)
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    steps: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    git_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    image_digest: Mapped[str | None] = mapped_column(String(256), nullable=True)


class EventRow(Base):
    """Persisted live telemetry event belonging to a run."""

    __tablename__ = "events"
    __table_args__ = (UniqueConstraint("run_id", "seq", name="uq_events_run_seq"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("runs.id", ondelete="CASCADE"),
        index=True,
    )
    seq: Mapped[int] = mapped_column(Integer)
    type: Mapped[str] = mapped_column(String(32), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class CheckResultRow(Base):
    """Persisted grader check result belonging to a run."""

    __tablename__ = "check_results"
    __table_args__ = (UniqueConstraint("run_id", "check_index", name="uq_check_results_run_index"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("runs.id", ondelete="CASCADE"),
        index=True,
    )
    check_index: Mapped[int] = mapped_column(Integer)
    passed: Mapped[bool] = mapped_column(Boolean)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output: Mapped[str] = mapped_column(Text, default="")


def _ensure_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _configure_sqlite_connection(dbapi_conn: Any, _connection_record: Any) -> None:
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=5000")
    finally:
        cursor.close()


def _row_to_run(row: RunRow) -> Run:
    return Run(
        id=row.id,
        task_id=row.task_id,
        config_name=row.config_name,
        trial=row.trial,
        status=RunStatus(row.status),
        passed=row.passed,
        started_at=_ensure_utc(row.started_at),
        ended_at=_ensure_utc(row.ended_at),
        steps=row.steps,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cost_usd=row.cost_usd,
        git_sha=row.git_sha,
        image_digest=row.image_digest,
    )


def _row_to_event(row: EventRow) -> Event:
    ts = _ensure_utc(row.timestamp)
    assert ts is not None
    payload = json.loads(row.payload_json) if row.payload_json else {}
    return Event(
        run_id=row.run_id,
        seq=row.seq,
        type=EventType(row.type),
        timestamp=ts,
        duration_ms=row.duration_ms,
        payload=payload,
        error=row.error,
    )


def _row_to_check_result(row: CheckResultRow) -> CheckResult:
    return CheckResult(
        run_id=row.run_id,
        check_index=row.check_index,
        passed=row.passed,
        exit_code=row.exit_code,
        output=row.output,
    )


class ResultsStore:
    """SQLAlchemy-backed store for runs, live events, and check results."""

    def __init__(self, database_url: str = "sqlite:///agentsphere.db") -> None:
        self.database_url = database_url
        connect_args: dict[str, Any] = {}
        if database_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False

        self._engine: Engine = create_engine(
            database_url,
            connect_args=connect_args,
            future=True,
        )
        if self._engine.dialect.name == "sqlite":
            event.listen(self._engine, "connect", _configure_sqlite_connection)

        self._session_factory: sessionmaker[Session] = sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
        )
        Base.metadata.create_all(self._engine)

    @property
    def engine(self) -> Engine:
        """Expose underlying SQLAlchemy Engine for diagnostics or migrations."""
        return self._engine

    def close(self) -> None:
        """Dispose connection pools and release database file handles."""
        self._engine.dispose()

    def create_run(self, run: Run) -> None:
        """Insert a new Run row immediately."""
        row = RunRow(
            id=run.id,
            task_id=run.task_id,
            config_name=run.config_name,
            trial=run.trial,
            status=run.status.value,
            passed=run.passed,
            started_at=_ensure_utc(run.started_at),
            ended_at=_ensure_utc(run.ended_at),
            steps=run.steps,
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            cost_usd=run.cost_usd,
            git_sha=run.git_sha,
            image_digest=run.image_digest,
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()

    def save_run(self, run: Run) -> None:
        """Insert or update a Run row."""
        row = RunRow(
            id=run.id,
            task_id=run.task_id,
            config_name=run.config_name,
            trial=run.trial,
            status=run.status.value,
            passed=run.passed,
            started_at=_ensure_utc(run.started_at),
            ended_at=_ensure_utc(run.ended_at),
            steps=run.steps,
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            cost_usd=run.cost_usd,
            git_sha=run.git_sha,
            image_digest=run.image_digest,
        )
        with self._session_factory() as session:
            session.merge(row)
            session.commit()

    def get_run(self, run_id: str) -> Run | None:
        """Fetch a single Run by ID, or None if not found."""
        with self._session_factory() as session:
            row = session.get(RunRow, run_id)
            return _row_to_run(row) if row is not None else None

    def list_runs(
        self,
        *,
        task_id: str | None = None,
        config_name: str | None = None,
        status: RunStatus | None = None,
    ) -> list[Run]:
        """List runs filtered by optional task_id, config_name, and status."""
        stmt = select(RunRow)
        if task_id is not None:
            stmt = stmt.where(RunRow.task_id == task_id)
        if config_name is not None:
            stmt = stmt.where(RunRow.config_name == config_name)
        if status is not None:
            stmt = stmt.where(RunRow.status == status.value)
        stmt = stmt.order_by(RunRow.started_at.asc(), RunRow.id.asc())

        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
            return [_row_to_run(r) for r in rows]

    def append_event(self, ev: Event) -> None:
        """Persist a single telemetry event in its own committed transaction."""
        row = EventRow(
            run_id=ev.run_id,
            seq=ev.seq,
            type=ev.type.value,
            timestamp=_ensure_utc(ev.timestamp) or datetime.now(UTC),
            duration_ms=ev.duration_ms,
            payload_json=json.dumps(ev.payload, default=str),
            error=ev.error,
        )
        with self._session_factory() as session:
            session.add(row)
            session.commit()

    def get_events(self, run_id: str) -> list[Event]:
        """Return all telemetry events for a run ordered by seq."""
        stmt = select(EventRow).where(EventRow.run_id == run_id).order_by(EventRow.seq.asc())
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
            return [_row_to_event(r) for r in rows]

    def save_check_result(self, result: CheckResult) -> None:
        """Persist a single CheckResult row."""
        self.save_check_results([result])

    def save_check_results(self, results: Sequence[CheckResult]) -> None:
        """Persist one or more CheckResult rows."""
        if not results:
            return
        with self._session_factory() as session:
            for item in results:
                session.add(
                    CheckResultRow(
                        run_id=item.run_id,
                        check_index=item.check_index,
                        passed=item.passed,
                        exit_code=item.exit_code,
                        output=item.output,
                    )
                )
            session.commit()

    def get_check_results(self, run_id: str) -> list[CheckResult]:
        """Return all grader check results for a run ordered by check_index."""
        stmt = (
            select(CheckResultRow)
            .where(CheckResultRow.run_id == run_id)
            .order_by(CheckResultRow.check_index.asc())
        )
        with self._session_factory() as session:
            rows = session.scalars(stmt).all()
            return [_row_to_check_result(r) for r in rows]
