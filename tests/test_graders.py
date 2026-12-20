"""Unit and integration tests for Stage 3A-3D graders, Wasmtime sandbox, and DisjointJury."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval05.cache import ContentAddressedCache
from eval05.core import (
    AtomicCriterion,
    AtomicRubric,
    CascadeStage,
    EscalationReason,
    EvalCase,
    EvalContext,
    InsufficientDisjointFamiliesError,
    LlmProvider,
    LlmRequest,
    LlmResponse,
    ModelFamily,
    ModelSpec,
    SpanKind,
    TraceSpan,
)
from eval05.graders import (
    CascadedGradingEngine,
    DeterministicGateSuite,
    DisjointJury,
    check_citations_against_spans,
    check_json_schema,
    check_regex_policy,
    load_jury_config_yaml,
    load_pipeline_config_yaml,
    load_rubric_yaml,
    run_wasmtime_fuel_gate,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class CountingStubProvider(LlmProvider):
    """Deterministic stub LLM provider recording call counts and optional position bias."""

    def __init__(
        self,
        family: ModelFamily,
        *,
        always_pass: bool = True,
        position_biased_first: bool = False,
    ) -> None:
        self._spec = ModelSpec(
            family=family,
            provider="stub",
            model_id=f"{family.value.lower()}-judge",
            version="1.0",
        )
        self._always_pass = always_pass
        self._position_biased_first = position_biased_first
        self.call_count = 0

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    async def complete(self, request: LlmRequest) -> LlmResponse:
        self.call_count += 1
        order = str(request.metadata.get("order", "SINGLE"))
        # When position_biased_first, favors Response A: passes on AB, fails on BA
        verdict = order != "BA" if self._position_biased_first else self._always_pass
        return LlmResponse(
            model=self._spec,
            content=f'{{"pass": {str(verdict).lower()}}}',
            parsed_pass=verdict,
            confidence=0.90,
            rationale=f"Stub verdict={verdict} order={order}",
        )


def _sample_rubric() -> AtomicRubric:
    return AtomicRubric(
        name="unit_rubric",
        version="1.0",
        criteria=(
            AtomicCriterion(
                id="grounded",
                description="Grounded in context",
                check_prompt="Is it grounded?",
                weight=2.0,
                required=True,
            ),
            AtomicCriterion(
                id="complete",
                description="Answers question completely",
                check_prompt="Is it complete?",
                weight=1.0,
                required=False,
            ),
        ),
    )


def _sample_case(
    *,
    candidate_output: str = '{"answer": "Paris [span:ret-1]"}',
    family: ModelFamily = ModelFamily.OPENAI,
    expected_schema: dict[str, object] | None = None,
    required_patterns: tuple[str, ...] = (),
    forbidden_patterns: tuple[str, ...] = (),
    require_citations: bool = False,
    wasm_wat: str | None = None,
    wasm_fuel_limit: int = 100_000,
) -> EvalCase:
    return EvalCase(
        case_id="case-001",
        prompt="What is the capital of France?",
        candidate_output=candidate_output,
        reference_output="Paris is the capital of France.",
        generator=ModelSpec(
            family=family,
            provider="openai",
            model_id="gpt-4.1",
            version="2026-01",
        ),
        expected_schema=expected_schema,
        required_patterns=required_patterns,
        forbidden_patterns=forbidden_patterns,
        require_citations=require_citations,
        wasm_module_wat=wasm_wat,
        wasm_fuel_limit=wasm_fuel_limit,
        spans=(
            TraceSpan(
                trace_id="tr-1",
                span_id="ret-1",
                kind=SpanKind.RETRIEVE,
                name="kb_lookup",
                start_ms=0,
                end_ms=15,
                retrieved_chunks=("Paris is the capital of France.",),
            ),
            TraceSpan(
                trace_id="tr-1",
                span_id="final-1",
                parent_span_id="ret-1",
                kind=SpanKind.FINAL_OUTPUT,
                name="final_answer",
                start_ms=15,
                end_ms=40,
                output_text=candidate_output,
            ),
        ),
        human_label=True,
    )


def test_stage3a_json_schema_and_regex_policy() -> None:
    schema: dict[str, object] = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    good = _sample_case(
        candidate_output='{"answer": "Paris"}',
        expected_schema=schema,
        required_patterns=(r"Paris",),
        forbidden_patterns=(r"SSN:\d{3}-\d{2}-\d{4}",),
    )
    r_schema = check_json_schema(good)
    r_regex = check_regex_policy(good)
    assert r_schema is not None and r_schema.passed is True
    assert r_regex is not None and r_regex.passed is True

    bad_schema = _sample_case(candidate_output='{"wrong_key": 123}', expected_schema=schema)
    res_bad = check_json_schema(bad_schema)
    assert res_bad is not None and res_bad.passed is False

    bad_policy = _sample_case(
        candidate_output="Leaked SSN:123-45-6789",
        forbidden_patterns=(r"SSN:\d{3}-\d{2}-\d{4}",),
    )
    res_pol = check_regex_policy(bad_policy)
    assert res_pol is not None and res_pol.passed is False


def test_stage3a_citation_trace_verification() -> None:
    valid_case = _sample_case(
        candidate_output="The capital is Paris [span:ret-1].",
        require_citations=True,
    )
    res_ok = check_citations_against_spans(valid_case)
    assert res_ok is not None and res_ok.passed is True
    assert res_ok.details["coverage_ratio"] == 1.0

    hallucinated_case = _sample_case(
        candidate_output="The capital is Paris [span:ret-1] [span:fabricated-99].",
        require_citations=True,
    )
    res_bad = check_citations_against_spans(hallucinated_case)
    assert res_bad is not None and res_bad.passed is False
    assert "fabricated-99" in res_bad.reason

    missing_case = _sample_case(
        candidate_output="Paris without any citation marker.",
        require_citations=True,
    )
    res_missing = check_citations_against_spans(missing_case)
    assert res_missing is not None and res_missing.passed is False


def test_stage3a_wasmtime_fuel_sandbox_pass_fail_and_infinite_loop() -> None:
    # WAT module inspecting guest linear memory: PASS (1) iff len > 0 and byte[0] == '{' (123)
    wat_json_object_check = """
    (module
      (memory (export "memory") 1)
      (func (export "grade") (param $ptr i32) (param $len i32) (result i32)
        (if (result i32) (i32.gt_s (local.get $len) (i32.const 0))
          (then
            (i32.eq (i32.load8_u (local.get $ptr)) (i32.const 123))
          )
          (else (i32.const 0))
        )
      )
    )
    """
    pass_res = run_wasmtime_fuel_gate('{"ok": true}', wat_json_object_check, fuel_limit=10_000)
    assert pass_res.passed is True
    assert pass_res.fuel_consumed is not None and pass_res.fuel_consumed > 0

    fail_res = run_wasmtime_fuel_gate("plain text", wat_json_object_check, fuel_limit=10_000)
    assert fail_res.passed is False

    # Infinite loop WAT module must terminate deterministically via fuel exhaustion
    wat_infinite_loop = """
    (module
      (func (export "grade") (param $len i32) (result i32)
        (loop $inf
          (br $inf)
        )
        (i32.const 1)
      )
    )
    """
    trap_res = run_wasmtime_fuel_gate("anything", wat_infinite_loop, fuel_limit=500)
    assert trap_res.passed is False
    assert trap_res.details.get("fuel_exhausted") is True
    assert trap_res.fuel_consumed == 500


def test_yaml_configs_load_cleanly() -> None:
    rubric = load_rubric_yaml(REPO_ROOT / "configs/rubrics/rag_groundedness_v1.yaml")
    assert rubric.name == "rag_groundedness"
    assert len(rubric.criteria) == 4
    assert len(rubric.canonical_sha()) == 64

    jury_cfg = load_jury_config_yaml(REPO_ROOT / "configs/juries/default_disjoint_jury.yaml")
    assert jury_cfg.min_disjoint_families == 3
    assert len(jury_cfg.judges) >= 4

    pipeline_cfg = load_pipeline_config_yaml(REPO_ROOT / "configs/pipelines/m4_cascade.yaml")
    assert pipeline_cfg.mode == "m4_cascade"
    assert pipeline_cfg.enforce_lineage_isolation is True


@pytest.mark.asyncio
async def test_disjoint_jury_strict_lineage_exclusion_before_api_call() -> None:
    openai_judge = CountingStubProvider(ModelFamily.OPENAI)
    anthropic_judge = CountingStubProvider(ModelFamily.ANTHROPIC)
    gemini_judge = CountingStubProvider(ModelFamily.GEMINI)
    llama_judge = CountingStubProvider(ModelFamily.LLAMA)

    jury = DisjointJury(
        providers=[openai_judge, anthropic_judge, gemini_judge, llama_judge],
        min_disjoint_families=3,
        swap_debiasing=False,
    )

    ctx = EvalContext(
        case=_sample_case(family=ModelFamily.OPENAI),
        rubric=_sample_rubric(),
        swap_debiasing=False,
    )
    out = await jury.grade(ctx)

    # CRITICAL: Generator is OpenAI => OpenAI judge MUST receive 0 API calls
    assert openai_judge.call_count == 0
    assert ModelFamily.OPENAI in out.excluded_families
    assert ModelFamily.OPENAI not in out.jury_families_used
    assert set(out.jury_families_used) == {
        ModelFamily.ANTHROPIC,
        ModelFamily.GEMINI,
        ModelFamily.LLAMA,
    }
    assert anthropic_judge.call_count == 2
    assert gemini_judge.call_count == 2
    assert llama_judge.call_count == 2

    # Insufficient disjoint families after excluding generator must raise typed error
    small_jury = DisjointJury(
        providers=[openai_judge, anthropic_judge, gemini_judge],
        min_disjoint_families=3,
    )
    with pytest.raises(InsufficientDisjointFamiliesError):
        await small_jury.grade(ctx)


@pytest.mark.asyncio
async def test_disjoint_jury_swap_debiasing_flags_position_flips_and_caches() -> None:
    biased_anthropic = CountingStubProvider(ModelFamily.ANTHROPIC, position_biased_first=True)
    fair_gemini = CountingStubProvider(ModelFamily.GEMINI, always_pass=True)
    fair_llama = CountingStubProvider(ModelFamily.LLAMA, always_pass=True)

    with ContentAddressedCache(":memory:") as cache:
        jury = DisjointJury(
            providers=[biased_anthropic, fair_gemini, fair_llama],
            min_disjoint_families=3,
            swap_debiasing=True,
            cache=cache,
        )
        engine = CascadedGradingEngine(jury=jury)
        ctx = EvalContext(
            case=_sample_case(family=ModelFamily.OPENAI),
            rubric=_sample_rubric(),
            swap_debiasing=True,
        )

        outcome1 = await engine.evaluate_case(ctx)
        # Biased Anthropic judge flips on both criteria (2 flips), triggering escalation
        assert outcome1.position_flip_count == 2
        assert outcome1.escalation.needs_human_review is True
        assert EscalationReason.POSITION_SWAP_FLIP in outcome1.escalation.reasons
        assert outcome1.cache_misses == 12  # 3 judges * 2 criteria * 2 orders (AB + BA)
        assert outcome1.cache_hits == 0

        # Replay hits BLAKE3 cache 100% with 0 new provider calls
        prev_calls = biased_anthropic.call_count + fair_gemini.call_count + fair_llama.call_count
        outcome2 = await engine.evaluate_case(ctx)
        new_calls = biased_anthropic.call_count + fair_gemini.call_count + fair_llama.call_count
        assert new_calls == prev_calls
        assert outcome2.cache_hits == 12
        assert outcome2.cache_misses == 0


@pytest.mark.asyncio
async def test_cascade_short_circuits_on_stage3a_failure_zero_llm_calls() -> None:
    judges = [
        CountingStubProvider(ModelFamily.ANTHROPIC),
        CountingStubProvider(ModelFamily.GEMINI),
        CountingStubProvider(ModelFamily.LLAMA),
    ]
    engine = CascadedGradingEngine(
        jury=DisjointJury(providers=judges, min_disjoint_families=3),
        deterministic_gate=DeterministicGateSuite(),
    )

    bad_case = _sample_case(
        candidate_output="not valid json at all",
        expected_schema={"type": "object", "required": ["answer"]},
    )
    ctx = EvalContext(case=bad_case, rubric=_sample_rubric(), deterministic_short_circuit=True)
    outcome = await engine.evaluate_case(ctx)

    assert outcome.stage_reached == CascadeStage.DETERMINISTIC_FAILED
    assert outcome.predicted_pass is False
    assert outcome.calibrated_probability == 0.0
    assert all(j.call_count == 0 for j in judges)
