"""Unit tests for eval05.cache BLAKE3 content-addressed embedded store."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from eval05.cache import ContentAddressedCache
from eval05.core import CacheError, LlmRequest, LlmResponse, ModelFamily, ModelSpec


def _make_req_resp() -> tuple[LlmRequest, LlmResponse]:
    spec = ModelSpec(
        family=ModelFamily.GEMINI,
        provider="mock",
        model_id="gemini-2.5-pro",
        version="001",
    )
    req = LlmRequest(
        model=spec,
        system_prompt="Binary rubric judge",
        user_prompt="Output: hello world",
    )
    resp = LlmResponse(
        model=spec,
        content='{"pass": true}',
        parsed_pass=True,
        confidence=0.92,
        rationale="Meets criterion",
    )
    return req, resp


def test_cache_persists_across_reopen_and_tracks_hits_misses(tmp_path: Path) -> None:
    db_file = tmp_path / "cache.sqlite3"
    req, resp = _make_req_resp()

    with ContentAddressedCache(db_file) as cache:
        assert cache.get_response(req) is None
        assert cache.stats().misses == 1
        assert cache.stats().hits == 0

        key = cache.put_response(req, resp)
        assert key == req.cache_key()
        assert cache.stats().total_entries == 1

    # Reopen from disk to prove ACID persistence
    with ContentAddressedCache(db_file) as cache2:
        hit = cache2.get_response(req)
        assert hit is not None
        assert hit.cached is True
        assert hit.parsed_pass is True
        assert hit.rationale == "Meets criterion"
        assert cache2.stats().hits == 1
        assert cache2.stats().total_entries == 1


def test_cache_detects_corrupted_payload(tmp_path: Path) -> None:
    db_file = tmp_path / "corrupt.sqlite3"
    req, resp = _make_req_resp()

    with ContentAddressedCache(db_file) as cache:
        key = cache.put_response(req, resp)

    # Corrupt stored JSON without updating value_sha
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "UPDATE ca_entries SET value_json = ? WHERE cache_key = ?",
        ('{"tampered": true}', key),
    )
    conn.commit()
    conn.close()

    with ContentAddressedCache(db_file) as cache, pytest.raises(CacheError, match="corruption"):
        cache.get_response(req)
