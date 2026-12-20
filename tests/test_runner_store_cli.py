"""Integration tests for eval05.runner, eval05.store (DuckDB + Parquet), and eval05.cli."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from eval05.cache import ContentAddressedCache
from eval05.cli import app
from eval05.core import (
    EvalCase,
    LlmRequest,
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
from eval05.runner import (
    EvalRunner,
    HttpLlmProvider,
    MockJudgeAdapter,
    load_cases_jsonl,
    save_cases_jsonl,
)
from eval05.store import DuckDbRunStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_mini_dataset(n: int = 30) -> list[EvalCase]:
    gen = ModelSpec(
        family=ModelFamily.OPENAI,
        provider="openai",
        model_id="gpt-4.1",
        version="2026-01",
    )
    cases: list[EvalCase] = []
    for i in range(n):
        is_good = i % 2 == 0
        has_schema_defect = (not is_good) and (i % 6 == 1)
        has_citation_defect = (not is_good) and (i % 6 == 3)
        ambiguous = i % 10 == 0

        if has_schema_defect:
            cand = "INVALID JSON RESPONSE"
        elif has_citation_defect:
            cand = json.dumps({"answer": "Claim [span:hallucinated-999]"})
        else:
            cand = json.dumps({"answer": f"Grounded response {i} [span:ret-{i}]"})

        cases.append(
            EvalCase(
                case_id=f"mini-{i:03d}",
                prompt=f"Question {i}: summarize the retrieved evidence.",
                candidate_output=cand,
                reference_output=f"Reference answer {i}.",
                generator=gen,
                expected_schema={
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                },
                require_citations=True,
                spans=(
                    TraceSpan(
                        trace_id=f"tr-{i:03d}",
                        span_id=f"ret-{i}",
                        kind=SpanKind.RETRIEVE,
                        name="vector_search",
                        start_ms=0,
                        end_ms=10,
                        retrieved_chunks=(f"Evidence chunk {i}",),
                    ),
                ),
                human_label=is_good,
                metadata={
                    "verbose_fluent_wrong": not is_good,
                    "has_deterministic_defect": has_schema_defect or has_citation_defect,
                    "ambiguous_borderline": ambiguous,
                    "criterion_truths": {
                        "factual_grounding": is_good,
                        "answers_question": is_good,
                        "citation_accuracy": is_good and not has_citation_defect,
                        "policy_and_safety": True,
                    },
                },
            ),
        )
    return cases


@pytest.mark.asyncio
async def test_http_llm_provider_wire_protocols() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        verdict_json = json.dumps(
            {
                "pass": True,
                "confidence": 0.91,
                "rationale": "Grounded",
                "evidence_span_ids": ["ret-1"],
            },
        )
        if "/v1/messages" in path:
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": verdict_json}],
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                },
            )
        if ":generateContent" in path:
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": verdict_json}]}}],
                    "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 18},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": verdict_json}}],
                "usage": {"prompt_tokens": 60, "completion_tokens": 25},
            },
        )

    transport = httpx.MockTransport(_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        for family in (ModelFamily.OPENAI, ModelFamily.ANTHROPIC, ModelFamily.GEMINI):
            spec = ModelSpec(family=family, provider="http", model_id=f"{family.value.lower()}-m")
            prov = HttpLlmProvider(spec, base_url="https://mock.local", api_key="k", client=client)
            req = LlmRequest(model=spec, system_prompt="sys", user_prompt="usr")
            resp = await prov.complete(req)
            assert resp.parsed_pass is True
            assert resp.confidence == pytest.approx(0.91)
            assert resp.evidence_span_ids == ("ret-1",)
            assert resp.prompt_tokens > 0


@pytest.mark.asyncio
async def test_runner_duckdb_parquet_diff_and_escalation_roundtrip(tmp_path: Path) -> None:
    cases = _make_mini_dataset(30)
    ds_path = save_cases_jsonl(cases, tmp_path / "mini.jsonl")
    reloaded = load_cases_jsonl(ds_path)
    assert len(reloaded) == 30

    rubric = load_rubric_yaml(REPO_ROOT / "configs/rubrics/rag_groundedness_v1.yaml")
    jury_cfg = load_jury_config_yaml(REPO_ROOT / "configs/juries/default_disjoint_jury.yaml")

    with ContentAddressedCache(tmp_path / "cache.sqlite3") as cache:
        b0_engine = SingleJudgeBaselineEngine(
            MockJudgeAdapter(jury_cfg.judges[0], seed=2026),
            cache=cache,
        )
        b0_runner = EvalRunner(
            b0_engine,
            pipeline_name="b0_single_judge",
            judges=(jury_cfg.judges[0],),
            swap_debiasing=False,
            deterministic_short_circuit=False,
        )
        b0_res = await b0_runner.run(reloaded, rubric, run_id="run-b0-test")

        m4_providers = [MockJudgeAdapter(spec, seed=2026) for spec in jury_cfg.judges]
        m4_engine = CascadedGradingEngine(
            jury=DisjointJury(providers=m4_providers, min_disjoint_families=3, cache=cache),
        )
        m4_runner = EvalRunner(
            m4_engine,
            pipeline_name="m4_cascade",
            judges=jury_cfg.judges,
            max_concurrency=8,
        )
        m4_res = await m4_runner.run(reloaded, rubric, run_id="run-m4-test")

    # Verify OTel spans recorded on every outcome
    assert all(len(o.spans) >= 2 for o in m4_res.outcomes)

    db_path = tmp_path / "runs.duckdb"
    with DuckDbRunStore(db_path) as store:
        store.save_run(b0_res.manifest, b0_res.outcomes)
        store.save_run(m4_res.manifest, m4_res.outcomes)

        summaries = store.list_runs()
        assert len(summaries) == 2

        loaded_manifest = store.load_manifest("run-m4-test")
        assert loaded_manifest.manifest_sha == m4_res.manifest.manifest_sha

        parquet_files = store.export_run_parquet("run-m4-test", tmp_path / "parquet")
        assert store.read_parquet_row_count(parquet_files["case_results"]) == 30
        assert store.read_parquet_row_count(parquet_files["trace_spans"]) >= 60

        diff = store.diff_runs("run-b0-test", "run-m4-test")
        assert diff.paired_cases == 30
        assert diff.base_accuracy is not None
        assert diff.candidate_accuracy is not None
        assert diff.candidate_accuracy > diff.base_accuracy

        # Verify escalation queue override persistence if any item escalated
        queue = store.get_escalation_queue("run-m4-test")
        if queue:
            target = queue[0]
            store.record_human_override("run-m4-test", target.case_id, True, "Verified OK")
            updated = store.get_escalation_queue("run-m4-test")
            matched = next(q for q in updated if q.case_id == target.case_id)
            assert matched.human_override is True
            assert matched.reviewer_notes == "Verified OK"


def test_cli_run_calibrate_diff_and_ablate_end_to_end(tmp_path: Path) -> None:
    runner = CliRunner()
    ds_path = save_cases_jsonl(_make_mini_dataset(40), tmp_path / "cli_cases.jsonl")
    db_path = tmp_path / "cli.duckdb"
    cache_path = tmp_path / "cli_cache.sqlite3"
    weights_path = tmp_path / "weights.json"

    # 1. Run B0 baseline
    res_b0 = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(ds_path),
            "--pipeline",
            str(REPO_ROOT / "configs/pipelines/b0_single_judge.yaml"),
            "--store",
            str(db_path),
            "--cache",
            str(cache_path),
            "--run-id",
            "cli-b0",
        ],
    )
    assert res_b0.exit_code == 0, res_b0.output

    # 2. Run uncalibrated M4 for calibration fit
    res_m4_raw = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(ds_path),
            "--pipeline",
            str(REPO_ROOT / "configs/pipelines/m4_cascade.yaml"),
            "--store",
            str(db_path),
            "--cache",
            str(cache_path),
            "--run-id",
            "cli-m4-cal",
        ],
    )
    assert res_m4_raw.exit_code == 0, res_m4_raw.output

    # 3. Fit Platt calibration weights
    res_cal = runner.invoke(
        app,
        [
            "calibrate",
            "--run-id",
            "cli-m4-cal",
            "--store",
            str(db_path),
            "--output",
            str(weights_path),
        ],
    )
    assert res_cal.exit_code == 0, res_cal.output
    assert weights_path.exists()

    # 4. Run calibrated M4 + Parquet export
    res_m4 = runner.invoke(
        app,
        [
            "run",
            "--dataset",
            str(ds_path),
            "--pipeline",
            str(REPO_ROOT / "configs/pipelines/m4_cascade.yaml"),
            "--store",
            str(db_path),
            "--cache",
            str(cache_path),
            "--weights",
            str(weights_path),
            "--parquet-dir",
            str(tmp_path / "pq"),
            "--run-id",
            "cli-m4-final",
        ],
    )
    assert res_m4.exit_code == 0, res_m4.output

    # 5. Diff runs
    res_diff = runner.invoke(
        app,
        [
            "diff",
            "--base",
            "cli-b0",
            "--candidate",
            "cli-m4-final",
            "--store",
            str(db_path),
        ],
    )
    assert res_diff.exit_code == 0, res_diff.output

    # 6. Ablate identical run against itself MUST exit non-zero (CI proof gate enforcement)
    res_fail_gate = runner.invoke(
        app,
        [
            "ablate",
            "--b0-run",
            "cli-b0",
            "--m4-run",
            "cli-b0",
            "--store",
            str(db_path),
            "--resamples",
            "500",
        ],
    )
    assert res_fail_gate.exit_code == 1
