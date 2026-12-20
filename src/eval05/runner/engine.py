"""Async evaluation runner with bounded concurrency, manifest locking, and JSONL I/O."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from eval05.core.errors import ConfigError
from eval05.core.hashing import hash_canonical_json
from eval05.core.models import (
    AtomicRubric,
    CascadeOutcome,
    EvalCase,
    EvalContext,
    ModelSpec,
    RunManifest,
    SpanKind,
)
from eval05.runner.tracer import SpanRecorder


class GradingEngineProtocol(Protocol):
    """Protocol implemented by CascadedGradingEngine and SingleJudgeBaselineEngine."""

    async def evaluate_case(self, ctx: EvalContext) -> CascadeOutcome: ...


class EvalRunResult(BaseModel):
    """Complete immutable output of a batch evaluation run."""

    model_config = ConfigDict(frozen=True)

    manifest: RunManifest
    outcomes: tuple[CascadeOutcome, ...]


def compute_dataset_sha(cases: Sequence[EvalCase]) -> str:
    """Compute canonical BLAKE3 digest across all evaluation cases."""
    payload = [case.model_dump(mode="json") for case in cases]
    return hash_canonical_json(payload)


def load_cases_jsonl(path: str | Path) -> list[EvalCase]:
    """Load EvalCase records from a UTF-8 JSONL file."""
    src = Path(path)
    if not src.exists():
        msg = f"Dataset JSONL file not found: {src}"
        raise ConfigError(msg)

    cases: list[EvalCase] = []
    for lineno, raw_line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValueError as exc:
            msg = f"Invalid EvalCase on line {lineno} of {src}: {exc}"
            raise ConfigError(msg) from exc

    if not cases:
        msg = f"Dataset JSONL file {src} contains zero cases"
        raise ConfigError(msg)
    return cases


def save_cases_jsonl(cases: Sequence[EvalCase], path: str | Path) -> Path:
    """Persist EvalCase records to a UTF-8 JSONL file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [case.model_dump_json() for case in cases]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


class EvalRunner:
    """Async evaluation harness executing cases with bounded concurrency and manifest locking."""

    def __init__(
        self,
        engine: GradingEngineProtocol,
        *,
        pipeline_name: str,
        judges: Sequence[ModelSpec],
        calibration_weights_sha: str = "uncalibrated",
        max_concurrency: int = 16,
        swap_debiasing: bool = True,
        deterministic_short_circuit: bool = True,
    ) -> None:
        self._engine = engine
        self._pipeline_name = pipeline_name
        self._judges = tuple(judges)
        self._calibration_weights_sha = calibration_weights_sha
        self._max_concurrency = max(1, max_concurrency)
        self._swap_debiasing = swap_debiasing
        self._deterministic_short_circuit = deterministic_short_circuit

    async def run(
        self,
        cases: Sequence[EvalCase],
        rubric: AtomicRubric,
        *,
        run_id: str | None = None,
    ) -> EvalRunResult:
        """Evaluate all cases concurrently while preserving input order and locking manifest."""
        if not cases:
            msg = "EvalRunner.run() requires at least one EvalCase"
            raise ConfigError(msg)

        dataset_sha = compute_dataset_sha(cases)
        manifest_kwargs: dict[str, object] = {
            "pipeline_name": self._pipeline_name,
            "dataset_sha": dataset_sha,
            "rubric_sha": rubric.canonical_sha(),
            "generator": cases[0].generator,
            "judges": self._judges,
            "calibration_weights_sha": self._calibration_weights_sha,
        }
        if run_id is not None:
            manifest_kwargs["run_id"] = run_id

        manifest = RunManifest.model_validate(manifest_kwargs)
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def _eval_one(case: EvalCase) -> CascadeOutcome:
            async with semaphore:
                recorder = SpanRecorder(
                    trace_id=case.spans[0].trace_id if case.spans else None,
                )
                ctx = EvalContext(
                    case=case,
                    rubric=rubric,
                    swap_debiasing=self._swap_debiasing,
                    deterministic_short_circuit=self._deterministic_short_circuit,
                )
                with recorder.span(
                    SpanKind.LLM_CALL,
                    f"eval05.grade.{self._pipeline_name}",
                    attributes={"case_id": case.case_id, "run_id": manifest.run_id},
                ) as bag:
                    outcome = await self._engine.evaluate_case(ctx)
                    bag["output_text"] = f"predicted_pass={outcome.predicted_pass}"
                    bag["attributes"]["stage_reached"] = outcome.stage_reached.value
                    bag["attributes"]["calibrated_probability"] = outcome.calibrated_probability

                combined_spans = (*outcome.spans, *recorder.spans())
                return outcome.model_copy(update={"spans": combined_spans})

        outcomes = await asyncio.gather(*(_eval_one(c) for c in cases))
        return EvalRunResult(manifest=manifest, outcomes=tuple(outcomes))
