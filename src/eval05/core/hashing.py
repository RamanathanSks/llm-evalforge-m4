"""Deterministic canonical JSON serialization and BLAKE3 content addressing."""

from __future__ import annotations

import json
from typing import Any

from blake3 import blake3


def canonical_json(data: Any) -> str:
    """Serialize arbitrary JSON-compatible data to canonical deterministic UTF-8 JSON."""
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def blake3_hex(payload: bytes | str) -> str:
    """Compute a 64-character lowercase hexadecimal BLAKE3 digest."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    return str(blake3(raw).hexdigest())


def hash_canonical_json(data: Any) -> str:
    """Compute deterministic BLAKE3 hex digest of canonical JSON representation."""
    return blake3_hex(canonical_json(data))
