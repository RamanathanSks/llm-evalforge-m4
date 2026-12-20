"""Core immutable domain models for eval05."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from eval05.core.hashing import hash_canonical_json


class ModelFamily(StrEnum):
    """Disjoint LLM model families enforced for PoLL lineage isolation."""

    OPENAI = "OpenAI"
    ANTHROPIC = "Anthropic"
    GEMINI = "Gemini"
    LLAMA = "Llama"
    QWEN = "Qwen"
    MISTRAL = "Mistral"
    DEEPSEEK = "DeepSeek"


class ModelSpec(BaseModel):
    """Exact immutable specification of a generator or judge model."""

    model_config = ConfigDict(frozen=True)

    family: ModelFamily
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    version: str = Field(default="latest", min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)


class SpanKind(StrEnum):
    """OpenTelemetry-aligned execution span kinds for RAG and agent runs."""

    RETRIEVE = "Retrieve"
    TOOL_CALL = "ToolCall"
    LLM_CALL = "LlmCall"
    FINAL_OUTPUT = "FinalOutput"


class TraceSpan(BaseModel):
    """OpenTelemetry-aligned span node capturing one step of a multi-step run."""

    model_config = ConfigDict(frozen=True)

    trace_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    kind: SpanKind
    name: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    retrieved_chunks: tuple[str, ...] = Field(default_factory=tuple)
    output_text: str = ""

    @model_validator(mode="after")
    def validate_timestamps(self) -> TraceSpan:
        if self.end_ms < self.start_ms:
            msg = f"TraceSpan {self.span_id}: end_ms ({self.end_ms}) < start_ms ({self.start_ms})"
            raise ValueError(msg)
        return self


class AtomicCriterion(BaseModel):
    """Single independent binary PASS/FAIL rubric criterion."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    check_prompt: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0.0)
    required: bool = False


class AtomicRubric(BaseModel):
    """Versioned YAML rubric decomposing quality into independent binary criteria."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    description: str = ""
    criteria: tuple[AtomicCriterion, ...] = Field(min_length=1)

    @field_validator("criteria")
    @classmethod
    def validate_unique_ids(cls, value: tuple[AtomicCriterion, ...]) -> tuple[AtomicCriterion, ...]:
        seen: set[str] = set()
        for criterion in value:
            if criterion.id in seen:
                msg = f"Duplicate atomic criterion id: {criterion.id!r}"
                raise ValueError(msg)
            seen.add(criterion.id)
        return value

    def canonical_sha(self) -> str:
        """Compute canonical BLAKE3 digest of this rubric."""
        return hash_canonical_json(self.model_dump(mode="json"))


class DeterministicCheckResult(BaseModel):
    """Outcome of a single Stage 3A zero-variance deterministic gate."""

    model_config = ConfigDict(frozen=True)

    gate_name: str = Field(min_length=1)
    passed: bool
    reason: str
    fuel_consumed: int | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class AtomicVerdict(BaseModel):
    """Binary PASS/FAIL verdict emitted by a judge for one atomic criterion."""

    model_config = ConfigDict(frozen=True)

    criterion_id: str = Field(min_length=1)
    passed: bool
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""
    evidence_span_ids: tuple[str, ...] = Field(default_factory=tuple)
    judge: ModelSpec
    position_consistent: bool | None = None
    order_ab_passed: bool | None = None
    order_ba_passed: bool | None = None


class EscalationReason(StrEnum):
    """Reasons why a graded case is routed to human review."""

    UNCERTAIN_CALIBRATION_BAND = "uncertain_calibration_band"
    SPLIT_JURY_VOTE = "split_jury_vote"
    POSITION_SWAP_FLIP = "position_swap_flip"


class EscalationStatus(BaseModel):
    """Human-in-the-loop escalation state for Stage 3D."""

    model_config = ConfigDict(frozen=True)

    needs_human_review: bool = False
    reasons: tuple[EscalationReason, ...] = Field(default_factory=tuple)
    human_override: bool | None = None
    reviewer_notes: str | None = None


class CascadeStage(StrEnum):
    """Final stage reached by a case in the 4-stage grading cascade."""

    DETERMINISTIC_FAILED = "Stage3A_DeterministicFailed"
    JURY_EVALUATED = "Stage3C_JuryEvaluated"
    CALIBRATED = "Stage3D_Calibrated"


class CalibrationFeatures(BaseModel):
    """Fixed 6-feature numeric vector passed into Stage 3D Platt/logistic calibration."""

    model_config = ConfigDict(frozen=True)

    det_pass_ratio: float = Field(ge=0.0, le=1.0)
    jury_weighted_pass_rate: float = Field(ge=0.0, le=1.0)
    jury_agreement: float = Field(ge=0.0, le=1.0)
    required_criteria_pass: float = Field(ge=0.0, le=1.0)
    position_consistency_rate: float = Field(ge=0.0, le=1.0)
    citation_coverage_ratio: float = Field(ge=0.0, le=1.0)

    def to_vector(self) -> list[float]:
        """Return ordered numeric feature vector for sklearn/numpy."""
        return [
            self.det_pass_ratio,
            self.jury_weighted_pass_rate,
            self.jury_agreement,
            self.required_criteria_pass,
            self.position_consistency_rate,
            self.citation_coverage_ratio,
        ]


class EvalCase(BaseModel):
    """Single evaluation example with optional trace spans, deterministic rules, and gold label."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    candidate_output: str
    generator: ModelSpec
    reference_output: str | None = None
    baseline_output: str | None = None
    expected_schema: dict[str, Any] | None = None
    required_patterns: tuple[str, ...] = Field(default_factory=tuple)
    forbidden_patterns: tuple[str, ...] = Field(default_factory=tuple)
    require_citations: bool = False
    wasm_module_wat: str | None = None
    wasm_fuel_limit: int = Field(default=100_000, ge=1)
    spans: tuple[TraceSpan, ...] = Field(default_factory=tuple)
    human_label: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalContext(BaseModel):
    """Complete execution context passed to any Grader implementation."""

    model_config = ConfigDict(frozen=True)

    case: EvalCase
    rubric: AtomicRubric
    swap_debiasing: bool = True
    deterministic_short_circuit: bool = True


class CascadeOutcome(BaseModel):
    """Complete auditable result of running one EvalCase through the 4-stage cascade."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    stage_reached: CascadeStage
    deterministic_results: tuple[DeterministicCheckResult, ...] = Field(default_factory=tuple)
    atomic_verdicts: tuple[AtomicVerdict, ...] = Field(default_factory=tuple)
    jury_families_used: tuple[ModelFamily, ...] = Field(default_factory=tuple)
    excluded_families: tuple[ModelFamily, ...] = Field(default_factory=tuple)
    raw_jury_pass_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    position_flip_count: int = Field(default=0, ge=0)
    features: CalibrationFeatures
    calibrated_probability: float = Field(ge=0.0, le=1.0)
    predicted_pass: bool
    escalation: EscalationStatus = Field(default_factory=EscalationStatus)
    human_label: bool | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    spans: tuple[TraceSpan, ...] = Field(default_factory=tuple)


class LlmRequest(BaseModel):
    """Canonical provider-agnostic LLM request used as cache key material."""

    model_config = ConfigDict(frozen=True)

    model: ModelSpec
    system_prompt: str
    user_prompt: str
    response_format_json: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    def cache_key(self) -> str:
        """Content-addressed BLAKE3 key excluding non-semantic metadata."""
        payload = {
            "model": self.model.model_dump(mode="json"),
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "response_format_json": self.response_format_json,
        }
        return hash_canonical_json(payload)


class LlmResponse(BaseModel):
    """Canonical provider-agnostic LLM response stored in content-addressed cache."""

    model_config = ConfigDict(frozen=True)

    model: ModelSpec
    content: str
    parsed_pass: bool | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""
    evidence_span_ids: tuple[str, ...] = Field(default_factory=tuple)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cached: bool = False


class RunManifest(BaseModel):
    """Immutable cryptographic lockfile for an evaluation run."""

    model_config = ConfigDict(frozen=True)

    run_id: str = Field(default_factory=lambda: f"run-{uuid4().hex[:12]}")
    pipeline_name: str = Field(min_length=1)
    dataset_sha: str = Field(min_length=16)
    rubric_sha: str = Field(min_length=16)
    generator: ModelSpec
    judges: tuple[ModelSpec, ...]
    calibration_weights_sha: str = Field(default="uncalibrated")
    harness_version: str = Field(default="0.1.0")
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(tz=UTC).isoformat(),
    )
    manifest_sha: str = ""

    @model_validator(mode="after")
    def compute_or_verify_manifest_sha(self) -> RunManifest:
        body = {
            "run_id": self.run_id,
            "pipeline_name": self.pipeline_name,
            "dataset_sha": self.dataset_sha,
            "rubric_sha": self.rubric_sha,
            "generator": self.generator.model_dump(mode="json"),
            "judges": [j.model_dump(mode="json") for j in self.judges],
            "calibration_weights_sha": self.calibration_weights_sha,
            "harness_version": self.harness_version,
            "created_at_utc": self.created_at_utc,
        }
        expected = hash_canonical_json(body)
        if not self.manifest_sha:
            object.__setattr__(self, "manifest_sha", expected)
        elif self.manifest_sha != expected:
            msg = (
                f"RunManifest integrity violation: manifest_sha={self.manifest_sha} "
                f"does not match computed digest {expected}"
            )
            raise ValueError(msg)
        return self
