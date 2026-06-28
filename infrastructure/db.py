"""
Veritabanı altyapısı - SQLAlchemy 2.0 async.

DATABASE_URL değiştirilerek SQLite <-> PostgreSQL arasında geçiş yapılabilir:
  SQLite:     sqlite+aiosqlite:///./ibe.db
  PostgreSQL: postgresql+asyncpg://user:pass@host:5432/dbname

ORM modelleri burada; domain entity <-> ORM dönüşümü adapters/sqlalchemy_repository.py'de.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import String, Float, Integer, Boolean, DateTime, Text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
    AsyncEngine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from infrastructure.config import settings


class Base(DeclarativeBase):
    pass


class RunResultORM(Base):
    __tablename__ = "run_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    task_id: Mapped[str] = mapped_column(String(255), index=True)
    task_prompt: Mapped[str] = mapped_column(Text)
    model_name: Mapped[str] = mapped_column(String(255), index=True)
    provider: Mapped[str] = mapped_column(String(64))

    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    duration_seconds: Mapped[float] = mapped_column(Float)
    retries: Mapped[int] = mapped_column(Integer)
    tool_calls: Mapped[int] = mapped_column(Integer)
    agent_count: Mapped[int] = mapped_column(Integer)
    search_calls: Mapped[int] = mapped_column(Integer)
    gpu_seconds: Mapped[float] = mapped_column(Float)
    api_cost: Mapped[float] = mapped_column(Float)

    quality_score: Mapped[float] = mapped_column(Float)
    judge_rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    output: Mapped[str] = mapped_column(Text)
    success: Mapped[bool] = mapped_column(Boolean, default=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


def _engine_kwargs() -> dict:
    kwargs: dict = {"echo": settings.database_echo, "future": True}
    # SQLite (özellikle dosya tabanlı) için thread-pool kısıtlarına gerek yok;
    # ancak çoklu yazımlarda kilitlenmeyi azaltmak için pool_pre_ping faydalı.
    if not settings.database_url.startswith("sqlite"):
        kwargs["pool_pre_ping"] = True
        kwargs["pool_size"] = 10
        kwargs["max_overflow"] = 20
    return kwargs


engine: AsyncEngine = create_async_engine(settings.database_url, **_engine_kwargs())

AsyncSessionFactory = async_sessionmaker(
    bind=engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


async def init_db() -> None:
    """Tabloları oluşturur. Üretimde Alembic migration'ları tercih edilmelidir."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def dispose_db() -> None:
    await engine.dispose()


async def get_session() -> AsyncSession:
    """FastAPI Depends ile kullanılacak session üretici (generator)."""
    async with AsyncSessionFactory() as session:
        yield session
