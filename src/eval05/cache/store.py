"""BLAKE3 content-addressed embedded ACID cache backed by SQLite WAL."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from pydantic import BaseModel, ConfigDict

from eval05.core.errors import CacheError
from eval05.core.hashing import blake3_hex
from eval05.core.models import LlmRequest, LlmResponse


class CacheStats(BaseModel):
    """Runtime statistics for the content-addressed cache."""

    model_config = ConfigDict(frozen=True)

    hits: int
    misses: int
    total_entries: int


class ContentAddressedCache:
    """Thread-safe, embedded ACID key-value cache keyed by BLAKE3 digests.

    Stores canonical JSON payloads with payload digest verification so repeated
    model and judge invocations replay deterministically without external services.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        try:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ca_entries (
                    cache_key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    value_sha TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """,
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            msg = f"Failed to initialize content-addressed cache at {self._db_path!r}: {exc}"
            raise CacheError(msg) from exc

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> ContentAddressedCache:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def get_raw(self, cache_key: str) -> str | None:
        """Fetch raw JSON payload by BLAKE3 key, verifying integrity on read."""
        with self._lock:
            try:
                row = self._conn.execute(
                    "SELECT value_json, value_sha FROM ca_entries WHERE cache_key = ?",
                    (cache_key,),
                ).fetchone()
            except sqlite3.Error as exc:
                msg = f"Cache read failed for key {cache_key}: {exc}"
                raise CacheError(msg) from exc

            if row is None:
                self._misses += 1
                return None

            value_json, value_sha = str(row[0]), str(row[1])
            computed_sha = blake3_hex(value_json)
            if computed_sha != value_sha:
                msg = (
                    f"Cache corruption detected for key {cache_key}: "
                    f"expected digest {value_sha}, got {computed_sha}"
                )
                raise CacheError(msg)

            self._hits += 1
            return value_json

    def put_raw(self, cache_key: str, value_json: str) -> None:
        """Persist raw JSON payload keyed by its BLAKE3 key with digest checksum."""
        value_sha = blake3_hex(value_json)
        created_at = datetime.now(tz=UTC).isoformat()
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO ca_entries
                        (cache_key, value_json, value_sha, created_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cache_key, value_json, value_sha, created_at),
                )
                self._conn.commit()
            except sqlite3.Error as exc:
                msg = f"Cache write failed for key {cache_key}: {exc}"
                raise CacheError(msg) from exc

    def get_response(self, request: LlmRequest) -> LlmResponse | None:
        """Retrieve a cached LlmResponse for the canonical request key."""
        raw = self.get_raw(request.cache_key())
        if raw is None:
            return None
        try:
            response = LlmResponse.model_validate_json(raw)
        except ValueError as exc:
            msg = f"Corrupt cached LlmResponse for key {request.cache_key()}: {exc}"
            raise CacheError(msg) from exc
        return response.model_copy(update={"cached": True})

    def put_response(self, request: LlmRequest, response: LlmResponse) -> str:
        """Store an LlmResponse under the request's canonical BLAKE3 key."""
        key = request.cache_key()
        stored = response.model_copy(update={"cached": False})
        self.put_raw(key, stored.model_dump_json())
        return key

    def stats(self) -> CacheStats:
        """Return current cache hits, misses, and entry count."""
        with self._lock:
            try:
                row = self._conn.execute("SELECT COUNT(*) FROM ca_entries").fetchone()
            except sqlite3.Error as exc:
                msg = f"Failed to query cache stats: {exc}"
                raise CacheError(msg) from exc
            total_entries = int(row[0]) if row is not None else 0
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                total_entries=total_entries,
            )

    def reset_counters(self) -> None:
        """Reset runtime hit/miss counters without deleting cached entries."""
        with self._lock:
            self._hits = 0
            self._misses = 0
