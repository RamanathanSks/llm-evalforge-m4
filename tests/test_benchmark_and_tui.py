"""Phase 4 verification: 500-case B0 vs M4 ablation proof and Textual TUI escalation viewer."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from textual.widgets import DataTable
from typer.testing import CliRunner

from eval05.cli import EscalationTuiApp, app
from eval05.core import CascadeStage, ModelFamily
from eval05.store import DuckDbRunStore

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_500_case_ablation import run_500_case_benchmark  # noqa: E402


@pytest.mark.asyncio
async def test_500_case_benchmark_proves_m4_beats_b0_and_cli_ablate_passes(
    tmp_path: Path,
) -> None:
    report = await run_500_case_benchmark(output_dir=tmp_path, seed=2026)

    # Non-negotiable statistical proof gate
    assert report.n_cases == 500
    assert report.gate_passed is True, f"Ablation gate failed: {report.failure_reasons}"
    assert report.delta_accuracy >= 0.05
    assert report.bootstrap.ci_low >= 0.05
    assert report.mcnemar.p_value < 0.01
    assert report.m4_kappa > report.b0_kappa
    assert report.m4_ece < report.b0_ece

    # Verify architectural invariants on stored 500-case M4 run
    db_path = tmp_path / "benchmark_500.duckdb"
    with DuckDbRunStore(db_path) as store:
        m4_outcomes = store.load_outcomes("bench-m4-500")
        assert len(m4_outcomes) == 500

        # Stage 3A short-circuits deterministic defects (buckets 13..18 = 6/25 * 500 = 120 cases)
        det_failed = [
            o for o in m4_outcomes if o.stage_reached == CascadeStage.DETERMINISTIC_FAILED
        ]
        assert len(det_failed) == 120
        assert all(len(o.atomic_verdicts) == 0 for o in det_failed)

        # Strict lineage isolation: generator is OpenAI => OpenAI never appears in M4 jury
        jury_evaluated = [
            o for o in m4_outcomes if o.stage_reached != CascadeStage.DETERMINISTIC_FAILED
        ]
        assert len(jury_evaluated) == 380
        for outcome in jury_evaluated:
            assert ModelFamily.OPENAI not in outcome.jury_families_used
            assert ModelFamily.OPENAI in outcome.excluded_families
            assert len(outcome.jury_families_used) >= 3

        # Escalation queue populated for borderline/split/flipped cases
        queue = store.get_escalation_queue("bench-m4-500")
        assert len(queue) > 0

        # Parquet export verified directly via DuckDB
        pq_case_path = tmp_path / "parquet" / "bench-m4-500_case_results.parquet"
        assert store.read_parquet_row_count(pq_case_path) == 500

    # Verify `eval05 ablate` CLI passes with exit code 0 on the 500-case benchmark DB
    cli_runner = CliRunner()
    res = cli_runner.invoke(
        app,
        [
            "ablate",
            "--b0-run",
            "bench-b0-500",
            "--m4-run",
            "bench-m4-500",
            "--store",
            str(db_path),
            "--resamples",
            "10000",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "CI PROOF GATE: PASSED" in res.output

    # Verify `eval05 tui` Textual escalation viewer renders & records human overrides
    tui_app = EscalationTuiApp(store_path=db_path, run_id="bench-m4-500")
    async with tui_app.run_test() as pilot:
        table = tui_app.query_one("#queue-table", DataTable)
        assert table.row_count > 0
        first_case_id = str(table.get_row_at(0)[0])

        # Press 'p' to mark first escalated case as human PASS
        await pilot.press("p")
        await pilot.pause()

    with DuckDbRunStore(db_path) as store:
        updated_queue = store.get_escalation_queue("bench-m4-500")
        reviewed = next(item for item in updated_queue if item.case_id == first_case_id)
        assert reviewed.human_override is True
        assert reviewed.reviewer_notes == "Reviewed in eval05 tui"
