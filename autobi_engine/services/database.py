"""
AutoBI Engine — Database Service
Async SQLAlchemy engine, session factory, and dependency injection.
"""

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config import settings
from models.database import Base


# ── Async Engine (for FastAPI endpoints) ─────────────────────────────────

async_engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.APP_DEBUG,
    pool_size=20,
    max_overflow=10,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── Sync Engine (for ML training pipeline & migrations) ─────────────────

sync_engine = create_engine(
    settings.DATABASE_URL_SYNC,
    echo=settings.APP_DEBUG,
    pool_size=5,
    max_overflow=5,
    pool_pre_ping=True,
)

SyncSessionLocal = sessionmaker(bind=sync_engine)


# ── Dependency: get async DB session ─────────────────────────────────────

async def get_db() -> AsyncSession:
    """FastAPI dependency that yields an async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ── Table creation helper ────────────────────────────────────────────────

async def init_db() -> None:
    """Create all tables if they don't exist (for development/startup)."""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def drop_db() -> None:
    """Drop all tables (use with caution — development only)."""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
