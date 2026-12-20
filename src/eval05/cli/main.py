"""Typer CLI entry point for eval05 (`run`, `calibrate`, `ablate`, `diff`, `tui`)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from eval05.cache import ContentAddressedCache
from eval05.cli.tui import EscalationTuiApp
from eval05.core import Eval05Error, LlmProvider, ModelFamily, ModelSpec
from eval05.graders import (
    CascadedGradingEngine,
    DisjointJury,
    PipelineConfig,
    SingleJudgeBaselineEngine,
    load_jury_config_yaml,
    load_pipeline_config_yaml,
    load_rubric_yaml,
)
from eval05.runner import (
    EvalRunner,
    GradingEngineProtocol,
    HttpLlmProvider,
    MockJudgeAdapter,
    load_cases_jsonl,
)
from eval05.stats import (
    AblationGateConfig,
    PlattCalibrator,
    expected_calibration_error,
    run_ablation_proof,
)
from eval05.store import DuckDbRunStore

app = typer.Typer(
    name="eval05",
    help="05 LLM Eval Harness (eval05) — High-Accuracy 4-Stage Cascaded Evaluation Engine.",
    no_args_is_help=True,
)
console = Console()


def _resolve_config_path(raw_path: str, pipeline_file: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    rel_to_pipeline = pipeline_file.parent / raw_path
    if rel_to_pipeline.exists():
        return rel_to_pipeline
    # Search upward from pipeline_file for repo root containing configs/
    for parent in pipeline_file.resolve().parents:
        rooted = parent / raw_path
        if rooted.exists():
            return rooted
    return candidate


def _build_providers(
    judges: tuple[ModelSpec, ...],
    *,
    use_mock: bool,
    seed: int,
) -> list[LlmProvider]:
    if use_mock:
        return [MockJudgeAdapter(spec, seed=seed) for spec in judges]

    env_map: dict[ModelFamily, tuple[str, str]] = {
        ModelFamily.OPENAI: ("https://api.openai.com", "OPENAI_API_KEY"),
        ModelFamily.ANTHROPIC: ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
        ModelFamily.GEMINI: ("https://generativelanguage.googleapis.com", "GEMINI_API_KEY"),
        ModelFamily.LLAMA: ("https://api.together.xyz", "TOGETHER_API_KEY"),
        ModelFamily.QWEN: ("https://api.fireworks.ai/inference", "FIREWORKS_API_KEY"),
        ModelFamily.MISTRAL: ("https://api.mistral.ai", "MISTRAL_API_KEY"),
        ModelFamily.DEEPSEEK: ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    }
    providers: list[LlmProvider] = []
    for spec in judges:
        default_url, key_env = env_map[spec.family]
        base_url = os.environ.get(f"EVAL05_{spec.family.value.upper()}_BASE_URL", default_url)
        providers.append(HttpLlmProvider(spec, base_url=base_url, api_key_env=key_env))
    return providers


def _build_engine(
    pipeline: PipelineConfig,
    providers: list[LlmProvider],
    *,
    cache: ContentAddressedCache,
    calibrator: PlattCalibrator | None,
    generator_family: ModelFamily,
) -> GradingEngineProtocol:
    if pipeline.mode == "b0_single_judge":
        # Prefer same-family judge if present to reproduce naive self-preference baseline B0
        chosen = next(
            (p for p in providers if p.spec.family == generator_family),
            providers[0],
        )
        return SingleJudgeBaselineEngine(chosen, cache=cache)

    jury = DisjointJury(
        providers=providers,
        min_disjoint_families=pipeline.min_disjoint_families,
        swap_debiasing=pipeline.swap_debiasing,
        enforce_lineage_isolation=pipeline.enforce_lineage_isolation,
        cache=cache,
        rate_limit_per_second=pipeline.rate_limit_per_second,
    )
    return CascadedGradingEngine(
        jury=jury,
        calibrator=calibrator,
        uncertainty_band=pipeline.uncertainty_band,
    )


@app.command()
def run(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", help="Path to EvalCase JSONL file.")],
    pipeline: Annotated[Path, typer.Option("--pipeline", "-p", help="Path to pipeline YAML.")],
    store: Annotated[
        Path,
        typer.Option("--store", "-s", help="DuckDB run store path."),
    ] = Path("artifacts/eval05.duckdb"),
    cache_path: Annotated[
        Path,
        typer.Option("--cache", "-c", help="BLAKE3 content-addressed cache SQLite path."),
    ] = Path("artifacts/eval05_cache.sqlite3"),
    weights: Annotated[
        Path | None,
        typer.Option("--weights", "-w", help="Optional fitted Platt calibration weights JSON."),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Optional deterministic run identifier."),
    ] = None,
    parquet_dir: Annotated[
        Path | None,
        typer.Option("--parquet-dir", help="Optional directory to export Parquet run tables."),
    ] = None,
    mock: Annotated[
        bool,
        typer.Option("--mock/--live", help="Use deterministic offline MockJudgeAdapter."),
    ] = True,
    seed: Annotated[int, typer.Option("--seed", help="Seed for MockJudgeAdapter.")] = 2026,
) -> None:
    """Execute an evaluation run through the 4-stage cascade (or B0 baseline) and lock manifest."""
    try:
        pipe_cfg = load_pipeline_config_yaml(pipeline)
        rubric_path = _resolve_config_path(pipe_cfg.rubric_path, pipeline)
        jury_path = _resolve_config_path(pipe_cfg.jury_path, pipeline)
        rubric = load_rubric_yaml(rubric_path)
        jury_cfg = load_jury_config_yaml(jury_path)
        cases = load_cases_jsonl(dataset)

        calibrator = PlattCalibrator.load(weights) if weights is not None else None
        providers = _build_providers(jury_cfg.judges, use_mock=mock, seed=seed)

        with ContentAddressedCache(cache_path) as ca_cache:
            engine = _build_engine(
                pipe_cfg,
                providers,
                cache=ca_cache,
                calibrator=calibrator,
                generator_family=cases[0].generator.family,
            )
            runner = EvalRunner(
                engine,
                pipeline_name=pipe_cfg.name,
                judges=jury_cfg.judges,
                calibration_weights_sha=calibrator.weights_sha if calibrator else "uncalibrated",
                max_concurrency=pipe_cfg.max_concurrency,
                swap_debiasing=pipe_cfg.swap_debiasing,
                deterministic_short_circuit=pipe_cfg.deterministic_short_circuit,
            )
            result = asyncio.run(runner.run(cases, rubric, run_id=run_id))

        with DuckDbRunStore(store) as db:
            db.save_run(result.manifest, result.outcomes)
            if parquet_dir is not None:
                db.export_run_parquet(result.manifest.run_id, parquet_dir)

        total = len(result.outcomes)
        passed = sum(1 for o in result.outcomes if o.predicted_pass)
        det_failed = sum(
            1 for o in result.outcomes if o.stage_reached.value == "Stage3A_DeterministicFailed"
        )
        escalated = sum(1 for o in result.outcomes if o.escalation.needs_human_review)
        hits = sum(o.cache_hits for o in result.outcomes)
        misses = sum(o.cache_misses for o in result.outcomes)
        labeled = [o for o in result.outcomes if o.human_label is not None]
        acc_str = (
            f"{sum(1 for o in labeled if o.predicted_pass == o.human_label) / len(labeled):.4f}"
            if labeled
            else "N/A"
        )

        table = Table(title=f"eval05 Run Completed — {result.manifest.run_id}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="bold white")
        table.add_row("Pipeline", result.manifest.pipeline_name)
        table.add_row("Manifest SHA", result.manifest.manifest_sha[:16] + "...")
        table.add_row("Dataset SHA", result.manifest.dataset_sha[:16] + "...")
        table.add_row("Rubric SHA", result.manifest.rubric_sha[:16] + "...")
        table.add_row("Calibration SHA", result.manifest.calibration_weights_sha[:16])
        table.add_row("Cases Evaluated", str(total))
        table.add_row("Stage 3A Short-Circuits", str(det_failed))
        table.add_row("Predicted PASS", f"{passed}/{total} ({passed / total:.1%})")
        table.add_row("Accuracy vs Human", acc_str)
        table.add_row("Escalated to Human Queue", str(escalated))
        table.add_row("BLAKE3 Cache Hits / Misses", f"{hits} / {misses}")
        console.print(table)
    except Eval05Error as exc:
        console.print(f"[bold red]eval05 run error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def calibrate(
    run_id: Annotated[str, typer.Option("--run-id", help="Labeled run ID in DuckDB.")],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output path for fitted calibration weights JSON."),
    ],
    store: Annotated[
        Path,
        typer.Option("--store", "-s", help="DuckDB run store path."),
    ] = Path("artifacts/eval05.duckdb"),
    c_reg: Annotated[
        float,
        typer.Option("--c-reg", help="Inverse L2 regularization strength C."),
    ] = 1.0,
) -> None:
    """Fit Stage 3D Platt/logistic calibration weights on a human-labeled evaluation run."""
    try:
        with DuckDbRunStore(store) as db:
            outcomes = db.load_outcomes(run_id)

        labeled = [o for o in outcomes if o.human_label is not None]
        if not labeled:
            console.print("[bold red]No human_label ground-truth annotations found.[/bold red]")
            raise typer.Exit(code=1)

        feats = [o.features for o in labeled]
        labels = [bool(o.human_label) for o in labeled]
        raw_probs = [o.calibrated_probability for o in labeled]

        calibrator = PlattCalibrator.fit(feats, labels, c_regularization=c_reg)
        cal_probs = calibrator.predict_proba_batch(feats)
        calibrator.save(output)

        pre_ece = expected_calibration_error(labels, raw_probs)
        post_ece = expected_calibration_error(labels, cal_probs)

        console.print(
            Panel(
                f"Fitted PlattCalibrator on {len(labeled)} labeled cases from {run_id}\n"
                f"Weights Path: {output}\n"
                f"Weights SHA:  {calibrator.weights_sha}\n"
                f"Pre-Cal ECE:  {pre_ece:.4f}\n"
                f"Post-Cal ECE: {post_ece:.4f}",
                title="eval05 Calibration Complete",
                border_style="green",
            ),
        )
    except Eval05Error as exc:
        console.print(f"[bold red]eval05 calibrate error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def ablate(
    b0_run: Annotated[str, typer.Option("--b0-run", help="Baseline B0 run ID in DuckDB.")],
    m4_run: Annotated[str, typer.Option("--m4-run", help="Candidate M4 cascade run ID in DuckDB.")],
    store: Annotated[
        Path,
        typer.Option("--store", "-s", help="DuckDB run store path."),
    ] = Path("artifacts/eval05.duckdb"),
    min_delta: Annotated[float, typer.Option("--min-delta", help="Min Delta Acc gate.")] = 0.05,
    min_ci_low: Annotated[float, typer.Option("--min-ci-low", help="Min 95% CI low gate.")] = 0.05,
    max_p_value: Annotated[
        float,
        typer.Option("--max-p-value", help="Max McNemar p-value."),
    ] = 0.01,
    resamples: Annotated[
        int,
        typer.Option("--resamples", help="Bootstrap resample count."),
    ] = 10_000,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic bootstrap seed.")] = 42,
    json_out: Annotated[
        Path | None,
        typer.Option("--json-out", help="Optional path to save AblationReport JSON."),
    ] = None,
) -> None:
    """Run paired statistical proof gate (McNemar + 10k bootstrap + kappa + ECE)."""
    try:
        with DuckDbRunStore(store) as db:
            b0_outcomes = db.load_outcomes(b0_run)
            m4_outcomes = db.load_outcomes(m4_run)

        b0_map = {o.case_id: o for o in b0_outcomes if o.human_label is not None}
        m4_map = {o.case_id: o for o in m4_outcomes if o.human_label is not None}
        shared_ids = [o.case_id for o in m4_outcomes if o.case_id in b0_map and o.case_id in m4_map]

        if not shared_ids:
            console.print("[bold red]No shared human-labeled cases found between runs.[/bold red]")
            raise typer.Exit(code=1)

        human_labels = [bool(m4_map[cid].human_label) for cid in shared_ids]
        b0_preds = [b0_map[cid].predicted_pass for cid in shared_ids]
        m4_preds = [m4_map[cid].predicted_pass for cid in shared_ids]
        b0_probs = [b0_map[cid].calibrated_probability for cid in shared_ids]
        m4_probs = [m4_map[cid].calibrated_probability for cid in shared_ids]

        gate_cfg = AblationGateConfig(
            min_delta_accuracy=min_delta,
            min_ci_low=min_ci_low,
            max_p_value=max_p_value,
            n_resamples=resamples,
            seed=seed,
        )
        report = run_ablation_proof(
            human_labels=human_labels,
            b0_predictions=b0_preds,
            m4_predictions=m4_preds,
            b0_probabilities=b0_probs,
            m4_probabilities=m4_probs,
            config=gate_cfg,
        )
        if json_out is not None:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")

        table = Table(title=f"eval05 Statistical Proof Gate — {b0_run} vs {m4_run}")
        table.add_column("Metric", style="cyan")
        table.add_column("B0 (Baseline)", style="yellow")
        table.add_column("M4 (Cascade)", style="green")
        table.add_column("Delta / Proof", style="bold white")

        table.add_row(
            "Accuracy vs Human",
            f"{report.b0_accuracy:.4f}",
            f"{report.m4_accuracy:.4f}",
            f"{report.delta_accuracy:+.4f} (gate >= +{min_delta:.2f})",
        )
        table.add_row(
            "Cohen's kappa",
            f"{report.b0_kappa:.4f}",
            f"{report.m4_kappa:.4f}",
            f"{report.m4_kappa - report.b0_kappa:+.4f}",
        )
        table.add_row(
            "ECE (10-bin)",
            f"{report.b0_ece:.4f}",
            f"{report.m4_ece:.4f}",
            f"{report.m4_ece - report.b0_ece:+.4f}",
        )
        table.add_row(
            f"Bootstrap 95% CI ({resamples:,}x)",
            "-",
            "-",
            f"[{report.bootstrap.ci_low:+.4f}, {report.bootstrap.ci_high:+.4f}] "
            f"(gate low >= +{min_ci_low:.2f})",
        )
        table.add_row(
            f"McNemar ({report.mcnemar.method})",
            f"b={report.mcnemar.n_b0_only_correct}",
            f"c={report.mcnemar.n_m4_only_correct}",
            f"chi2={report.mcnemar.chi2_statistic:.3f}, p={report.mcnemar.p_value:.3e} "
            f"(gate < {max_p_value})",
        )
        console.print(table)

        if report.gate_passed:
            console.print("[bold green]CI PROOF GATE: PASSED[/bold green]")
        else:
            console.print("[bold red]CI PROOF GATE: FAILED[/bold red]")
            for reason in report.failure_reasons:
                console.print(f"  - [red]{reason}[/red]")
            raise typer.Exit(code=1)
    except Eval05Error as exc:
        console.print(f"[bold red]eval05 ablate error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def diff(
    base: Annotated[str, typer.Option("--base", help="Base run ID.")],
    candidate: Annotated[str, typer.Option("--candidate", help="Candidate run ID.")],
    store: Annotated[
        Path,
        typer.Option("--store", "-s", help="DuckDB run store path."),
    ] = Path("artifacts/eval05.duckdb"),
) -> None:
    """Run SQL regression diff between two stored evaluation runs."""
    try:
        with DuckDbRunStore(store) as db:
            report = db.diff_runs(base, candidate)

        summary = Table(title=f"eval05 SQL Regression Diff: {base} -> {candidate}")
        summary.add_column("Metric", style="cyan")
        summary.add_column("Base", style="yellow")
        summary.add_column("Candidate", style="green")
        summary.add_column("Delta", style="bold white")
        summary.add_row("Paired Cases", str(report.paired_cases), str(report.paired_cases), "0")
        summary.add_row(
            "Pass Rate",
            f"{report.base_pass_rate:.4f}",
            f"{report.candidate_pass_rate:.4f}",
            f"{report.delta_pass_rate:+.4f}",
        )
        if report.base_accuracy is not None and report.candidate_accuracy is not None:
            summary.add_row(
                "Accuracy",
                f"{report.base_accuracy:.4f}",
                f"{report.candidate_accuracy:.4f}",
                f"{(report.delta_accuracy or 0.0):+.4f}",
            )
        summary.add_row(
            "Escalations",
            str(report.base_escalations),
            str(report.candidate_escalations),
            f"{report.candidate_escalations - report.base_escalations:+d}",
        )
        summary.add_row(
            "Improvements / Regressions",
            "-",
            "-",
            f"+{len(report.improvements)} / -{len(report.regressions)}",
        )
        console.print(summary)

        if report.criterion_diffs:
            ctable = Table(title="Per-Criterion Pass Rate Diff")
            ctable.add_column("Criterion", style="cyan")
            ctable.add_column("Base")
            ctable.add_column("Candidate")
            ctable.add_column("Delta")
            for cd in report.criterion_diffs:
                ctable.add_row(
                    cd.criterion_id,
                    f"{cd.base_pass_rate:.4f}",
                    f"{cd.candidate_pass_rate:.4f}",
                    f"{cd.delta_pass_rate:+.4f}",
                )
            console.print(ctable)
    except Eval05Error as exc:
        console.print(f"[bold red]eval05 diff error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def tui(
    store: Annotated[
        Path,
        typer.Option("--store", "-s", help="DuckDB run store path."),
    ] = Path("artifacts/eval05.duckdb"),
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Optional run ID filter."),
    ] = None,
) -> None:
    """Launch the interactive Textual human-escalation queue inspector."""
    if not store.exists():
        console.print(f"[bold red]DuckDB store not found:[/bold red] {store}")
        raise typer.Exit(code=1)
    EscalationTuiApp(store_path=store, run_id=run_id).run()
