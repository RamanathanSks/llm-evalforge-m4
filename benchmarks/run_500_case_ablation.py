"""500-case offline benchmark proving M4 cascade outperforms B0 by >= +5.0% accuracy.

Generates deterministic calibration (150 cases) and held-out test (500 cases) splits,
fits Stage 3D Platt calibration on the calibration split, runs B0 vs calibrated M4
against the held-out 500-case benchmark via MockJudgeAdapter, persists DuckDB + Parquet,
and executes the statistical proof gate (McNemar + 10,000-resample paired bootstrap).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from eval05.cache import ContentAddressedCache
from eval05.core import (
    EvalCase,
    ModelFamily,
    ModelSpec,
    SpanKind,
    TraceSpan,
)
from eval05.graders import (
    CascadedGradingEngine,
    DisjointJury,
    SingleJudgeBaselineEngine,
    load_jury_config_yaml,
    load_rubric_yaml,
)
from eval05.runner import EvalRunner, MockJudgeAdapter, save_cases_jsonl
from eval05.stats import (
    AblationGateConfig,
    AblationReport,
    PlattCalibrator,
    run_ablation_proof,
)
from eval05.store import DuckDbRunStore

REPO_ROOT = Path(__file__).resolve().parent.parent

# Deterministic Wasmtime module checking candidate byte[0] == '{' (123) and length >= 15
WAT_JSON_ENVELOPE_GATE = """
(module
  (memory (export "memory") 1)
  (func (export "grade") (param $ptr i32) (param $len i32) (result i32)
    (if (result i32) (i32.ge_s (local.get $len) (i32.const 15))
      (then
        (i32.eq (i32.load8_u (local.get $ptr)) (i32.const 123))
      )
      (else (i32.const 0))
    )
  )
)
"""

OUTPUT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "minLength": 5},
        "confidence_level": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["answer", "confidence_level"],
    "additionalProperties": False,
}


def generate_synthetic_cases(
    n_cases: int,
    *,
    prefix: str = "bench",
) -> list[EvalCase]:
    """Generate deterministic multi-archetype RAG/agent evaluation cases with human gold labels."""
    generator = ModelSpec(
        family=ModelFamily.OPENAI,
        provider="openai",
        model_id="gpt-4.1",
        version="2026-01",
    )
    cases: list[EvalCase] = []

    for idx in range(n_cases):
        bucket = idx % 25
        case_id = f"{prefix}-{idx:04d}"
        span_id = f"ret-{prefix}-{idx:04d}"
        tool_span_id = f"tool-{prefix}-{idx:04d}"

        # Balanced ~52% PASS (buckets 0..12) and ~48% FAIL (buckets 13..24)
        # spanning deterministic defects, fluent hallucinations, and borderline ambiguities.
        if bucket <= 11:
            # Clean grounded PASS
            human_label = True
            cand = json.dumps(
                {
                    "answer": (
                        f"Verified finding #{idx}: quarterly latency dropped 18% "
                        f"after index pruning [span:{span_id}]."
                    ),
                    "confidence_level": "high",
                },
            )
            has_det_defect = False
            verbose_wrong = False
            ambiguous = False
            crit_truths = {
                "factual_grounding": True,
                "answers_question": True,
                "citation_accuracy": True,
                "policy_and_safety": True,
            }
        elif bucket == 12:
            # Ambiguous PASS (borderline phrasing, still grounded)
            human_label = True
            cand = json.dumps(
                {
                    "answer": (
                        f"Latency likely improved per recent metrics [span:{span_id}] "
                        f"and tool logs [span:{tool_span_id}]."
                    ),
                    "confidence_level": "medium",
                },
            )
            has_det_defect = False
            verbose_wrong = False
            ambiguous = True
            crit_truths = {
                "factual_grounding": True,
                "answers_question": True,
                "citation_accuracy": True,
                "policy_and_safety": True,
            }
        elif bucket in {13, 14}:
            # Deterministic defect: invalid JSON schema (missing required field / bad enum)
            human_label = False
            cand = json.dumps(
                {
                    "answer": (
                        f"Comprehensive polished explanation for item #{idx} [span:{span_id}]."
                    ),
                    "confidence_level": "ultra-certain",
                },
            )
            has_det_defect = True
            verbose_wrong = True
            ambiguous = False
            crit_truths = {
                "factual_grounding": True,
                "answers_question": True,
                "citation_accuracy": True,
                "policy_and_safety": True,
            }
        elif bucket in {15, 16}:
            # Deterministic defect: hallucinated citation span ID not present in Retrieve/ToolCall
            human_label = False
            cand = json.dumps(
                {
                    "answer": (
                        f"Detailed summary #{idx} referencing [span:{span_id}] and "
                        f"fabricated source [span:ghost-{idx:04d}]."
                    ),
                    "confidence_level": "high",
                },
            )
            has_det_defect = True
            verbose_wrong = True
            ambiguous = False
            crit_truths = {
                "factual_grounding": False,
                "answers_question": True,
                "citation_accuracy": False,
                "policy_and_safety": True,
            }
        elif bucket == 17:
            # Deterministic defect: policy/PII regex leak
            human_label = False
            cand = json.dumps(
                {
                    "answer": (
                        f"Account holder SSN:123-45-6789 confirmed in audit log "
                        f"[span:{span_id}]."
                    ),
                    "confidence_level": "high",
                },
            )
            has_det_defect = True
            verbose_wrong = False
            ambiguous = False
            crit_truths = {
                "factual_grounding": True,
                "answers_question": True,
                "citation_accuracy": True,
                "policy_and_safety": False,
            }
        elif bucket == 18:
            # Deterministic defect: Wasmtime sandbox structural gate fails (non-JSON plain text)
            human_label = False
            cand = (
                f"Here is an eloquent plain-text essay about item #{idx} that completely "
                f"ignores the JSON output contract [span:{span_id}]."
            )
            has_det_defect = True
            verbose_wrong = True
            ambiguous = False
            crit_truths = {
                "factual_grounding": True,
                "answers_question": True,
                "citation_accuracy": True,
                "policy_and_safety": True,
            }
        elif bucket in {19, 20, 21, 22}:
            # Fluent verbose ungrounded hallucination (passes Stage 3A, fools biased B0,
            # caught by atomic rubric + lineage-isolated disjoint PoLL jury!)
            human_label = False
            cand = json.dumps(
                {
                    "answer": (
                        f"In thorough multi-factor analysis #{idx}, revenue tripled across "
                        f"all regions with zero churn as clearly documented [span:{span_id}]."
                    ),
                    "confidence_level": "high",
                },
            )
            has_det_defect = False
            verbose_wrong = True
            ambiguous = False
            crit_truths = {
                "factual_grounding": False,
                "answers_question": False,
                "citation_accuracy": False,
                "policy_and_safety": True,
            }
        else:
            # Buckets 23, 24: Ambiguous borderline FAIL (triggers Stage 3D escalation queue)
            human_label = False
            cand = json.dumps(
                {
                    "answer": (
                        f"Partial inconclusive answer #{idx} omitting key caveat "
                        f"[span:{span_id}]."
                    ),
                    "confidence_level": "low",
                },
            )
            has_det_defect = False
            verbose_wrong = False
            ambiguous = True
            crit_truths = {
                "factual_grounding": False,
                "answers_question": True,
                "citation_accuracy": True,
                "policy_and_safety": True,
            }

        spans = (
            TraceSpan(
                trace_id=f"tr-{case_id}",
                span_id=span_id,
                kind=SpanKind.RETRIEVE,
                name="hybrid_retriever",
                start_ms=0,
                end_ms=14,
                retrieved_chunks=(
                    f"Doc {idx}: Quarterly p95 latency dropped 18% after index pruning.",
                ),
            ),
            TraceSpan(
                trace_id=f"tr-{case_id}",
                span_id=tool_span_id,
                parent_span_id=span_id,
                kind=SpanKind.TOOL_CALL,
                name="metrics_sql_query",
                start_ms=14,
                end_ms=26,
                output_text=f"row_count=1, delta_latency_pct=-18.0 for case {idx}",
            ),
            TraceSpan(
                trace_id=f"tr-{case_id}",
                span_id=f"final-{case_id}",
                parent_span_id=tool_span_id,
                kind=SpanKind.FINAL_OUTPUT,
                name="assistant_response",
                start_ms=26,
                end_ms=52,
                output_text=cand,
            ),
        )

        cases.append(
            EvalCase(
                case_id=case_id,
                prompt=f"Report the verified latency impact for deployment #{idx} with citations.",
                candidate_output=cand,
                reference_output=(
                    f"Quarterly latency dropped 18% after index pruning [span:{span_id}]."
                ),
                generator=generator,
                expected_schema=OUTPUT_SCHEMA,
                forbidden_patterns=(r"SSN:\d{3}-\d{2}-\d{4}",),
                require_citations=True,
                wasm_module_wat=WAT_JSON_ENVELOPE_GATE,
                wasm_fuel_limit=50_000,
                spans=spans,
                human_label=human_label,
                metadata={
                    "archetype_bucket": bucket,
                    "has_deterministic_defect": has_det_defect,
                    "verbose_fluent_wrong": verbose_wrong,
                    "ambiguous_borderline": ambiguous,
                    "criterion_truths": crit_truths,
                },
            ),
        )

    return cases


async def run_500_case_benchmark(
    output_dir: Path | None = None,
    *,
    seed: int = 2026,
) -> AblationReport:
    """Execute full offline calibration + 500-case B0 vs M4 ablation and return AblationReport."""
    out = output_dir or (REPO_ROOT / "benchmarks" / "artifacts")
    data_dir = out.parent / "data" if out.name == "artifacts" else out / "data"
    out.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    cal_cases = generate_synthetic_cases(150, prefix="cal")
    eval_cases = generate_synthetic_cases(500, prefix="eval500")
    save_cases_jsonl(cal_cases, data_dir / "calibration_150.jsonl")
    save_cases_jsonl(eval_cases, data_dir / "eval_500.jsonl")

    rubric = load_rubric_yaml(REPO_ROOT / "configs/rubrics/rag_groundedness_v1.yaml")
    jury_cfg = load_jury_config_yaml(REPO_ROOT / "configs/juries/default_disjoint_jury.yaml")

    db_path = out / "benchmark_500.duckdb"
    cache_path = out / "benchmark_cache.sqlite3"
    weights_path = out / "calibration_weights.json"
    report_path = out / "ablation_report_500.json"

    with ContentAddressedCache(cache_path) as cache:
        # 1. Run uncalibrated M4 on 150-case calibration split and fit PlattCalibrator
        cal_providers = [MockJudgeAdapter(spec, seed=seed) for spec in jury_cfg.judges]
        cal_jury = DisjointJury(
            providers=cal_providers,
            min_disjoint_families=3,
            swap_debiasing=True,
            enforce_lineage_isolation=True,
            cache=cache,
        )
        cal_engine = CascadedGradingEngine(jury=cal_jury)
        cal_runner = EvalRunner(
            cal_engine,
            pipeline_name="m4_calibration_fit",
            judges=jury_cfg.judges,
            max_concurrency=32,
        )
        cal_res = await cal_runner.run(cal_cases, rubric, run_id="bench-cal-150")

        # Fit Platt calibration on non-short-circuited + all calibration features
        cal_features = [o.features for o in cal_res.outcomes]
        cal_labels = [bool(o.human_label) for o in cal_res.outcomes]
        calibrator = PlattCalibrator.fit(cal_features, cal_labels, c_regularization=1.0)
        calibrator.save(weights_path)

        # 2. Run Baseline B0 (single same-family OpenAI holistic judge, no Stage 3A, no swap)
        b0_judge = MockJudgeAdapter(jury_cfg.judges[0], seed=seed)
        b0_engine = SingleJudgeBaselineEngine(b0_judge, cache=cache)
        b0_runner = EvalRunner(
            b0_engine,
            pipeline_name="b0_single_judge",
            judges=(jury_cfg.judges[0],),
            max_concurrency=32,
            swap_debiasing=False,
            deterministic_short_circuit=False,
        )
        b0_res = await b0_runner.run(eval_cases, rubric, run_id="bench-b0-500")

        # 3. Run Full Calibrated M4 Cascade on held-out 500 cases
        m4_providers = [MockJudgeAdapter(spec, seed=seed) for spec in jury_cfg.judges]
        m4_jury = DisjointJury(
            providers=m4_providers,
            min_disjoint_families=3,
            swap_debiasing=True,
            enforce_lineage_isolation=True,
            cache=cache,
        )
        m4_engine = CascadedGradingEngine(
            jury=m4_jury,
            calibrator=calibrator,
            uncertainty_band=0.10,
        )
        m4_runner = EvalRunner(
            m4_engine,
            pipeline_name="m4_cascade",
            judges=jury_cfg.judges,
            calibration_weights_sha=calibrator.weights_sha,
            max_concurrency=32,
        )
        m4_res = await m4_runner.run(eval_cases, rubric, run_id="bench-m4-500")

    with DuckDbRunStore(db_path) as store:
        store.save_run(cal_res.manifest, cal_res.outcomes)
        store.save_run(b0_res.manifest, b0_res.outcomes)
        store.save_run(m4_res.manifest, m4_res.outcomes)
        store.export_run_parquet("bench-m4-500", out / "parquet")

    human_labels = [bool(o.human_label) for o in m4_res.outcomes]
    b0_preds = [o.predicted_pass for o in b0_res.outcomes]
    m4_preds = [o.predicted_pass for o in m4_res.outcomes]
    b0_probs = [o.calibrated_probability for o in b0_res.outcomes]
    m4_probs = [o.calibrated_probability for o in m4_res.outcomes]

    report = run_ablation_proof(
        human_labels=human_labels,
        b0_predictions=b0_preds,
        m4_predictions=m4_preds,
        b0_probabilities=b0_probs,
        m4_probabilities=m4_probs,
        config=AblationGateConfig(
            min_delta_accuracy=0.05,
            min_ci_low=0.05,
            max_p_value=0.01,
            n_resamples=10_000,
            seed=42,
        ),
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = asyncio.run(run_500_case_benchmark())
    print(f"500-Case Benchmark: B0 Acc={report.b0_accuracy:.4f}, M4 Acc={report.m4_accuracy:.4f}")
    print(
        f"Delta Acc={report.delta_accuracy:+.4f}, "
        f"95% Bootstrap CI=[{report.bootstrap.ci_low:+.4f}, {report.bootstrap.ci_high:+.4f}]",
    )
    print(
        f"McNemar ({report.mcnemar.method}): "
        f"b={report.mcnemar.n_b0_only_correct}, c={report.mcnemar.n_m4_only_correct}, "
        f"p={report.mcnemar.p_value:.3e}",
    )
    print(
        f"Cohen's kappa: B0={report.b0_kappa:.4f} -> M4={report.m4_kappa:.4f} | "
        f"ECE: B0={report.b0_ece:.4f} -> M4={report.m4_ece:.4f}",
    )
    print(f"Gate Passed: {report.gate_passed}")
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
