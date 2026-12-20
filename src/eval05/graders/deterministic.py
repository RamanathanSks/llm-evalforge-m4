"""Stage 3A zero-variance deterministic gates (JSON Schema, regex, citations, Wasmtime)."""

from __future__ import annotations

import json
import re
from typing import Any

import jsonschema
import wasmtime

from eval05.core.errors import SandboxError
from eval05.core.interfaces import Grader, GraderOutput
from eval05.core.models import (
    DeterministicCheckResult,
    EvalCase,
    EvalContext,
    SpanKind,
)

CITATION_PATTERN = re.compile(r"\[(?:span|cite|doc):([A-Za-z0-9_.:-]+)\]")


def check_json_schema(case: EvalCase) -> DeterministicCheckResult | None:
    """Validate candidate_output against case.expected_schema when configured."""
    if case.expected_schema is None:
        return None

    try:
        parsed = json.loads(case.candidate_output)
    except json.JSONDecodeError as exc:
        return DeterministicCheckResult(
            gate_name="json_schema",
            passed=False,
            reason=f"Candidate output is not valid JSON: {exc.msg} at pos {exc.pos}",
        )

    try:
        validator = jsonschema.Draft202012Validator(case.expected_schema)
        errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
    except jsonschema.SchemaError as exc:
        return DeterministicCheckResult(
            gate_name="json_schema",
            passed=False,
            reason=f"Invalid expected JSON schema: {exc.message}",
        )

    if errors:
        first = errors[0]
        path_str = ".".join(str(p) for p in first.path) or "$"
        return DeterministicCheckResult(
            gate_name="json_schema",
            passed=False,
            reason=f"Schema violation at {path_str}: {first.message}",
            details={"error_count": len(errors), "first_path": path_str},
        )

    return DeterministicCheckResult(
        gate_name="json_schema",
        passed=True,
        reason="Candidate JSON satisfies expected JSON Schema",
    )


def check_regex_policy(case: EvalCase) -> DeterministicCheckResult | None:
    """Enforce required and forbidden regex policy rules."""
    if not case.required_patterns and not case.forbidden_patterns:
        return None

    missing_required: list[str] = []
    for pattern in case.required_patterns:
        try:
            if re.search(pattern, case.candidate_output) is None:
                missing_required.append(pattern)
        except re.error as exc:
            return DeterministicCheckResult(
                gate_name="regex_policy",
                passed=False,
                reason=f"Invalid required regex {pattern!r}: {exc}",
            )

    matched_forbidden: list[str] = []
    for pattern in case.forbidden_patterns:
        try:
            if re.search(pattern, case.candidate_output) is not None:
                matched_forbidden.append(pattern)
        except re.error as exc:
            return DeterministicCheckResult(
                gate_name="regex_policy",
                passed=False,
                reason=f"Invalid forbidden regex {pattern!r}: {exc}",
            )

    if missing_required or matched_forbidden:
        parts: list[str] = []
        if missing_required:
            parts.append(f"missing required patterns: {missing_required}")
        if matched_forbidden:
            parts.append(f"matched forbidden patterns: {matched_forbidden}")
        return DeterministicCheckResult(
            gate_name="regex_policy",
            passed=False,
            reason="; ".join(parts),
            details={
                "missing_required": missing_required,
                "matched_forbidden": matched_forbidden,
            },
        )

    return DeterministicCheckResult(
        gate_name="regex_policy",
        passed=True,
        reason="All regex policy rules satisfied",
    )


def extract_citations(text: str) -> list[str]:
    """Extract ordered span/document citation IDs from candidate text."""
    return CITATION_PATTERN.findall(text)


def check_citations_against_spans(case: EvalCase) -> DeterministicCheckResult | None:
    """Verify inline span citations against Retrieve/ToolCall spans in the trace tree."""
    cited_ids = extract_citations(case.candidate_output)
    grounded_spans = {
        span.span_id: span
        for span in case.spans
        if span.kind in {SpanKind.RETRIEVE, SpanKind.TOOL_CALL}
    }

    if not case.require_citations and not cited_ids:
        return None

    if case.require_citations and not cited_ids:
        return DeterministicCheckResult(
            gate_name="citation_trace",
            passed=False,
            reason="Citations required but no [span:<id>] markers found in output",
            details={"cited_count": 0, "valid_count": 0, "coverage_ratio": 0.0},
        )

    invalid_ids = [cid for cid in cited_ids if cid not in grounded_spans]
    valid_count = len(cited_ids) - len(invalid_ids)
    coverage_ratio = valid_count / len(cited_ids) if cited_ids else 1.0

    if invalid_ids:
        return DeterministicCheckResult(
            gate_name="citation_trace",
            passed=False,
            reason=f"Hallucinated citation span IDs not in Retrieve/ToolCall trace: {invalid_ids}",
            details={
                "cited_count": len(cited_ids),
                "valid_count": valid_count,
                "invalid_ids": invalid_ids,
                "coverage_ratio": coverage_ratio,
            },
        )

    return DeterministicCheckResult(
        gate_name="citation_trace",
        passed=True,
        reason=f"All {valid_count} inline citations verified against trace spans",
        details={
            "cited_count": len(cited_ids),
            "valid_count": valid_count,
            "invalid_ids": [],
            "coverage_ratio": coverage_ratio,
        },
    )


def run_wasmtime_fuel_gate(
    candidate_output: str,
    wasm_module_wat: str,
    fuel_limit: int = 100_000,
) -> DeterministicCheckResult:
    """Execute a fuel-capped WebAssembly grader inside Wasmtime.

    Supported exported ABIs:
      - `memory` + `grade(ptr: i32, len: i32) -> i32` (uses `alloc(len)` if exported, else offset 0)
      - `grade(len: i32) -> i32`
    Return value `1` (or any non-zero i32) indicates PASS; `0` indicates FAIL.
    Fuel exhaustion traps are converted cleanly into a deterministic FAIL.
    """
    config = wasmtime.Config()
    config.consume_fuel = True
    engine = wasmtime.Engine(config)

    try:
        wasm_bytes = bytes(wasmtime.wat2wasm(wasm_module_wat))
        module = wasmtime.Module(engine, wasm_bytes)
    except Exception as exc:
        msg = f"Failed to compile Wasmtime module: {exc}"
        raise SandboxError(msg) from exc

    store = wasmtime.Store(engine)
    store.set_fuel(fuel_limit)

    try:
        instance = wasmtime.Instance(store, module, [])
        exports = instance.exports(store)
        grade_fn = exports.get("grade")
        if grade_fn is None or not isinstance(grade_fn, wasmtime.Func):
            return DeterministicCheckResult(
                gate_name="wasmtime_sandbox",
                passed=False,
                reason="Wasm module missing required exported function 'grade'",
                fuel_consumed=fuel_limit - store.get_fuel(),
            )

        payload = candidate_output.encode("utf-8")
        fn_type = grade_fn.type(store)
        param_count = len(fn_type.params)

        raw_result: Any
        if param_count == 2:
            memory = exports.get("memory")
            if memory is None or not isinstance(memory, wasmtime.Memory):
                return DeterministicCheckResult(
                    gate_name="wasmtime_sandbox",
                    passed=False,
                    reason="Wasm grade(ptr, len) module missing exported 'memory'",
                    fuel_consumed=fuel_limit - store.get_fuel(),
                )
            alloc_fn = exports.get("alloc")
            ptr = (
                int(alloc_fn(store, len(payload)))
                if isinstance(alloc_fn, wasmtime.Func)
                else 0
            )
            mem_size = memory.data_len(store)
            if ptr < 0 or ptr + len(payload) > mem_size:
                return DeterministicCheckResult(
                    gate_name="wasmtime_sandbox",
                    passed=False,
                    reason=(
                        f"Candidate bytes ({len(payload)}B) exceed Wasm linear memory "
                        f"at ptr={ptr} (size={mem_size}B)"
                    ),
                    fuel_consumed=fuel_limit - store.get_fuel(),
                )
            memory.write(store, payload, ptr)
            raw_result = grade_fn(store, ptr, len(payload))
        elif param_count == 1:
            raw_result = grade_fn(store, len(payload))
        elif param_count == 0:
            raw_result = grade_fn(store)
        else:
            return DeterministicCheckResult(
                gate_name="wasmtime_sandbox",
                passed=False,
                reason=(
                    "Unsupported Wasm 'grade' arity: expected 0, 1, or 2 params, "
                    f"got {param_count}"
                ),
                fuel_consumed=fuel_limit - store.get_fuel(),
            )

        consumed = fuel_limit - store.get_fuel()
        passed = int(raw_result) != 0
        return DeterministicCheckResult(
            gate_name="wasmtime_sandbox",
            passed=passed,
            reason=(
                f"Wasmtime sandbox returned {'PASS' if passed else 'FAIL'} "
                f"(code={raw_result}, fuel={consumed}/{fuel_limit})"
            ),
            fuel_consumed=consumed,
            details={"return_code": int(raw_result), "fuel_limit": fuel_limit},
        )
    except (wasmtime.Trap, wasmtime.WasmtimeError) as exc:
        remaining = store.get_fuel()
        consumed = fuel_limit - remaining
        err_text = str(exc)
        exhausted = remaining == 0 or "fuel" in err_text.lower()
        return DeterministicCheckResult(
            gate_name="wasmtime_sandbox",
            passed=False,
            reason=(
                f"Wasmtime fuel exhausted ({consumed}/{fuel_limit}): {err_text}"
                if exhausted
                else f"Wasmtime execution trap: {err_text}"
            ),
            fuel_consumed=consumed,
            details={"fuel_exhausted": exhausted, "fuel_limit": fuel_limit},
        )


def check_wasmtime_sandbox(case: EvalCase) -> DeterministicCheckResult | None:
    """Run Wasmtime fuel-capped sandbox check when a Wasm module is provided."""
    if case.wasm_module_wat is None:
        return None
    return run_wasmtime_fuel_gate(
        candidate_output=case.candidate_output,
        wasm_module_wat=case.wasm_module_wat,
        fuel_limit=case.wasm_fuel_limit,
    )


class DeterministicGateSuite(Grader):
    """Stage 3A zero-variance deterministic grading suite."""

    @property
    def name(self) -> str:
        return "stage3a_deterministic_gate"

    async def grade(self, ctx: EvalContext) -> GraderOutput:
        checks = (
            check_json_schema(ctx.case),
            check_regex_policy(ctx.case),
            check_citations_against_spans(ctx.case),
            check_wasmtime_sandbox(ctx.case),
        )
        results = tuple(r for r in checks if r is not None)
        if not results:
            return GraderOutput(
                grader_name=self.name,
                passed=True,
                score=1.0,
                deterministic_results=(),
            )
        passed_count = sum(1 for r in results if r.passed)
        all_passed = passed_count == len(results)
        return GraderOutput(
            grader_name=self.name,
            passed=all_passed,
            score=passed_count / len(results),
            deterministic_results=results,
        )
