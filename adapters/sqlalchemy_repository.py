"""
SQLAlchemy tabanlı kalıcı repository.

DATABASE_URL ayarı SQLite veya PostgreSQL'e işaret edebilir; bu sınıf
hangisi olduğunu bilmek zorunda değildir (SQLAlchemy abstraction'ı sayesinde).
"""
from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select, distinct
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from core.domain.ports import RunResultRepositoryPort
from core.domain.entities import (
    RunResult, Model, Task, InferenceBudget, QualityScore,
)
from core.domain.value_objects import TokenCount, Cost, Duration, RetryCount
from infrastructure.db import RunResultORM


class SQLAlchemyRunResultRepository(RunResultRepositoryPort):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]):
        self._session_factory = session_factory

    async def save(self, result: RunResult) -> None:
        orm = RunResultORM(
            id=result.id,
            task_id=result.task.id,
            task_prompt=result.task.prompt,
            model_name=result.model.name,
            provider=result.model.provider,
            input_tokens=result.budget.input_tokens.value,
            output_tokens=result.budget.output_tokens.value,
            duration_seconds=result.budget.duration.seconds,
            retries=result.budget.retries.count,
            tool_calls=result.budget.tool_calls,
            agent_count=result.budget.agent_count,
            search_calls=result.budget.search_calls,
            gpu_seconds=result.budget.gpu_seconds,
            api_cost=result.budget.api_cost.amount,
            quality_score=result.quality.score,
            judge_rationale=result.judge_rationale,
            output=result.output,
            success=result.success,
            error_message=result.error_message,
            created_at=result.created_at,
        )
        async with self._session_factory() as session:
            session.add(orm)
            await session.commit()

    async def get_by_id(self, result_id: str) -> Optional[RunResult]:
        async with self._session_factory() as session:
            orm = await session.get(RunResultORM, result_id)
            return self._to_entity(orm) if orm else None

    async def get_by_task_model(self, task_id: str, model_name: str) -> List[RunResult]:
        async with self._session_factory() as session:
            stmt = select(RunResultORM).where(
                RunResultORM.task_id == task_id,
                RunResultORM.model_name == model_name,
            ).order_by(RunResultORM.created_at)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_entity(r) for r in rows]

    async def get_all_models(self) -> List[str]:
        async with self._session_factory() as session:
            stmt = select(distinct(RunResultORM.model_name))
            rows = (await session.execute(stmt)).scalars().all()
            return list(rows)

    async def get_all_tasks(self) -> List[str]:
        async with self._session_factory() as session:
            stmt = select(distinct(RunResultORM.task_id))
            rows = (await session.execute(stmt)).scalars().all()
            return list(rows)

    async def list_recent(self, limit: int = 50) -> List[RunResult]:
        async with self._session_factory() as session:
            stmt = select(RunResultORM).order_by(RunResultORM.created_at.desc()).limit(limit)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_entity(r) for r in rows]

    @staticmethod
    def _to_entity(orm: RunResultORM) -> RunResult:
        return RunResult(
            id=orm.id,
            model=Model(name=orm.model_name, provider=orm.provider),
            task=Task(id=orm.task_id, prompt=orm.task_prompt),
            budget=InferenceBudget(
                input_tokens=TokenCount(orm.input_tokens),
                output_tokens=TokenCount(orm.output_tokens),
                duration=Duration(orm.duration_seconds),
                retries=RetryCount(orm.retries),
                tool_calls=orm.tool_calls,
                agent_count=orm.agent_count,
                search_calls=orm.search_calls,
                gpu_seconds=orm.gpu_seconds,
                api_cost=Cost(orm.api_cost),
            ),
            quality=QualityScore(orm.quality_score),
            output=orm.output,
            success=orm.success,
            error_message=orm.error_message,
            judge_rationale=orm.judge_rationale,
            created_at=orm.created_at,
        )
