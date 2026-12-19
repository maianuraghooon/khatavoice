"""LangGraph checkpointer and per-shopkeeper long-term memory."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from ledger import get_database_url


pg_checkpointer: Optional[BaseCheckpointSaver] = None
pg_store: Optional[BaseStore] = None
sqlite_conn: Optional[sqlite3.Connection] = None
pg_pool: Optional[Any] = None


def postgres_memory_url() -> Optional[str]:
    """Return the PostgreSQL connection URL if Postgres memory is enabled, else None."""
    db_url = get_database_url()
    if not db_url.startswith("postgres") or os.getenv("USE_POSTGRES_CHECKPOINTER", "true").lower() != "true":
        return None
    return db_url.replace("postgresql+psycopg://", "postgresql://", 1)


def init_pg_pool(pg_url: str):
    """Create or reuse a psycopg ConnectionPool shared by LangGraph Postgres memory."""
    global pg_pool
    if pg_pool is None:
        from psycopg_pool import ConnectionPool

        pg_pool = ConnectionPool(
            conninfo=pg_url,
            min_size=1,
            max_size=5,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
    return pg_pool


def get_checkpointer(checkpoint_path: Optional[str] = None) -> BaseCheckpointSaver:
    """Short-term per-thread memory (`PostgresSaver` on Postgres, `SqliteSaver` locally)."""
    global pg_checkpointer, sqlite_conn

    if pg_checkpointer is not None and checkpoint_path is None:
        return pg_checkpointer

    pg_url = postgres_memory_url() if checkpoint_path is None else None
    if pg_url:
        from langgraph.checkpoint.postgres import PostgresSaver

        saver = PostgresSaver(init_pg_pool(pg_url))
        saver.setup()
        pg_checkpointer = saver
        return pg_checkpointer

    target_path = checkpoint_path or os.getenv("CHECKPOINT_DB_PATH", "./data/checkpoints.db")
    if target_path != ":memory:":
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    saver = SqliteSaver(conn)
    saver.setup()
    if checkpoint_path is None:
        sqlite_conn = conn
        pg_checkpointer = saver
    return saver


def get_long_term_store() -> BaseStore:
    """Cross-thread Long-Term Memory (`PostgresStore` on Postgres, `InMemoryStore` locally)."""
    global pg_store
    if pg_store is not None:
        return pg_store

    pg_url = postgres_memory_url()
    if pg_url:
        from langgraph.store.postgres import PostgresStore

        store = PostgresStore(init_pg_pool(pg_url))
        store.setup()
        pg_store = store
        return pg_store

    pg_store = InMemoryStore()
    return pg_store


def reset_memory() -> None:
    """Close open DB pools/connections and reset the checkpointer and store."""
    global pg_checkpointer, sqlite_conn, pg_pool, pg_store
    for handle in (sqlite_conn, pg_pool):
        if handle is not None:
            handle.close()
    sqlite_conn = None
    pg_pool = None
    pg_checkpointer = None
    pg_store = None


def remember_shopkeeper_fact(
    shopkeeper_id: str,
    key: str,
    value: dict[str, Any],
    store: Optional[BaseStore] = None,
) -> None:
    """Store a cross-session fact under `('shopkeeper', shopkeeper_id)` in LangGraph Store."""
    active_store = store or get_long_term_store()
    active_store.put(("shopkeeper", shopkeeper_id), key, value)


def recall_shopkeeper_context(
    shopkeeper_id: str,
    store: Optional[BaseStore] = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Load saved cross-session facts for the current shopkeeper."""
    active_store = store or get_long_term_store()
    items = active_store.search(("shopkeeper", shopkeeper_id), limit=limit)
    return [{"key": item.key, "value": dict(item.value or {})} for item in items]


