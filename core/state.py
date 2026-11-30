"""Crash-resilient SQLite checkpoint and watermark engine."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp suitable for SQLite TIMESTAMP columns."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StateManager:
    """Thread-safe SQLite-backed checkpoint store.

    Every mutating operation is serialized with a ``threading.Lock`` and
    committed inside a transaction before returning, so an interrupted process
    never leaves a half-written checkpoint.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
            isolation_level="DEFERRED",
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    symbol TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    row_count INT NOT NULL DEFAULT 0,
                    updated_at TIMESTAMP NOT NULL,
                    PRIMARY KEY (symbol, chunk_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS symbol_watermarks (
                    symbol TEXT PRIMARY KEY,
                    last_timestamp INTEGER NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                )
                """
            )
            self._conn.commit()

    def is_chunk_done(self, symbol: str, chunk_id: str) -> bool:
        """Return True when a chunk finished with DONE or NO_DATA status."""

        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM checkpoints WHERE symbol = ? AND chunk_id = ?",
                (symbol, chunk_id),
            ).fetchone()
        return bool(row and row["status"] in {"DONE", "NO_DATA"})

    def mark_chunk_done(
        self,
        symbol: str,
        chunk_id: str,
        count: int,
        status: str = "DONE",
        last_timestamp: int | None = None,
    ) -> None:
        """Atomically upsert a checkpoint and monotonically advance the watermark."""

        if status not in {"DONE", "NO_DATA"}:
            raise ValueError(f"Unsupported checkpoint status: {status!r}")
        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO checkpoints (symbol, chunk_id, status, row_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, chunk_id) DO UPDATE SET
                    status = excluded.status,
                    row_count = excluded.row_count,
                    updated_at = excluded.updated_at
                """,
                (symbol, chunk_id, status, int(count), now),
            )
            if last_timestamp is not None:
                self._conn.execute(
                    """
                    INSERT INTO symbol_watermarks (symbol, last_timestamp, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(symbol) DO UPDATE SET
                        last_timestamp = MAX(symbol_watermarks.last_timestamp, excluded.last_timestamp),
                        updated_at = excluded.updated_at
                    """,
                    (symbol, int(last_timestamp), now),
                )

    def get_last_timestamp(self, symbol: str) -> int | None:
        """Return the highest committed watermark for ``symbol``, if any."""

        with self._lock:
            row = self._conn.execute(
                "SELECT last_timestamp FROM symbol_watermarks WHERE symbol = ?",
                (symbol,),
            ).fetchone()
        return None if row is None else int(row["last_timestamp"])

    def update_last_timestamp(self, symbol: str, last_timestamp: int) -> None:
        """Monotonically advance a watermark (used for CSV-tail recovery)."""

        now = _utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO symbol_watermarks (symbol, last_timestamp, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    last_timestamp = MAX(symbol_watermarks.last_timestamp, excluded.last_timestamp),
                    updated_at = excluded.updated_at
                """,
                (symbol, int(last_timestamp), now),
            )

    def close(self) -> None:
        """Close the SQLite connection. Safe to call more than once."""

        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    def __enter__(self) -> StateManager:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["StateManager"]
