"""Unit tests for eval05.core domain models, canonical hashing, and RunManifest."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from eval05.core import (
    AtomicCriterion,
    AtomicRubric,
    LlmRequest,
    ModelFamily,
    ModelSpec,
    RunManifest,
    SpanKind,
    TraceSpan,
    blake3_hex,
    hash_canonical_json,
)


def _sample_spec(family: ModelFamily = ModelFamily.OPENAI) -> ModelSpec:
    return ModelSpec(
        family=family,
        provider="mock",
        model_id=f"{family.value.lower()}-test-1",
        version="2026-01",
    )


def test_canonical_hashing_key_order_invariant() -> None:
    d1 = {"b": 2, "a": [1, {"z": True, "y": "hello"}]}
    d2 = {"a": [1, {"y": "hello", "z": True}], "b": 2}
    assert hash_canonical_json(d1) == hash_canonical_json(d2)
    assert len(blake3_hex("eval05")) == 64


def test_rubric_duplicate_criterion_rejected_and_sha_deterministic() -> None:
    c1 = AtomicCriterion(id="grounded", description="Grounded in context", check_prompt="Check?")
    c2 = AtomicCriterion(id="concise", description="Concise answer", check_prompt="Concise?")

    r1 = AtomicRubric(name="rag", version="1.0", criteria=(c1, c2))
    r2 = AtomicRubric(name="rag", version="1.0", criteria=(c1, c2))
    assert r1.canonical_sha() == r2.canonical_sha()

    with pytest.raises(ValidationError, match="Duplicate atomic criterion id"):
        AtomicRubric(name="bad", version="1.0", criteria=(c1, c1))


def test_trace_span_rejects_inverted_timestamps() -> None:
    valid = TraceSpan(
        trace_id="t1",
        span_id="s1",
        kind=SpanKind.RETRIEVE,
        name="vector_search",
        start_ms=10,
        end_ms=25,
        retrieved_chunks=("chunk-1",),
    )
    assert valid.end_ms - valid.start_ms == 15

    with pytest.raises(ValidationError, match="end_ms"):
        TraceSpan(
            trace_id="t1",
            span_id="s2",
            kind=SpanKind.LLM_CALL,
            name="bad",
            start_ms=50,
            end_ms=10,
        )


def test_llm_request_cache_key_ignores_metadata() -> None:
    spec = _sample_spec(ModelFamily.ANTHROPIC)
    req1 = LlmRequest(
        model=spec,
        system_prompt="You are a binary grader.",
        user_prompt="Grade this output.",
        metadata={"trace_id": "trace-a"},
    )
    req2 = LlmRequest(
        model=spec,
        system_prompt="You are a binary grader.",
        user_prompt="Grade this output.",
        metadata={"trace_id": "trace-b"},
    )
    req3 = LlmRequest(
        model=spec,
        system_prompt="You are a binary grader.",
        user_prompt="Grade another output.",
    )
    assert req1.cache_key() == req2.cache_key()
    assert req1.cache_key() != req3.cache_key()


def test_run_manifest_locks_and_detects_tampering() -> None:
    manifest = RunManifest(
        run_id="run-fixed-001",
        pipeline_name="m4_cascade",
        dataset_sha=blake3_hex("dataset-v1"),
        rubric_sha=blake3_hex("rubric-v1"),
        generator=_sample_spec(ModelFamily.OPENAI),
        judges=(
            _sample_spec(ModelFamily.ANTHROPIC),
            _sample_spec(ModelFamily.GEMINI),
            _sample_spec(ModelFamily.LLAMA),
        ),
        calibration_weights_sha=blake3_hex("weights-v1"),
        created_at_utc="2026-12-20T00:00:00+00:00",
    )
    assert len(manifest.manifest_sha) == 64

    # Round-trip JSON keeps identical verified digest
    reloaded = RunManifest.model_validate_json(manifest.model_dump_json())
    assert reloaded.manifest_sha == manifest.manifest_sha

    # Tampered dataset_sha with original manifest_sha fails integrity check
    tampered = manifest.model_dump(mode="json")
    tampered["dataset_sha"] = blake3_hex("tampered-dataset")
    with pytest.raises(ValidationError, match="integrity violation"):
        RunManifest.model_validate(tampered)
