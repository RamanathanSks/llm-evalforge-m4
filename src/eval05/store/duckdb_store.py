"""Embedded DuckDB + Parquet run store and SQL regression differ."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

import duckdb
from pydantic import BaseModel, ConfigDict, Field

from eval05.core.errors import StoreError
from eval05.core.models import CascadeOutcome, RunManifest


class RunSummary(BaseModel):
    """High-level summary row for a stored evaluation run."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    pipeline_name: str
    manifest_sha: str
    generator_family: str
    generator_model: str
    created_at_utc: str
    total_cases: int
    predicted_pass_rate: float
    accuracy: float | None
    escalation_count: int


class EscalationQueueItem(BaseModel):
    """Single item awaiting or resolved in the Stage 3D human-escalation queue."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    case_id: str
    stage_reached: str
    calibrated_probability: float
    raw_jury_pass_rate: float
    position_flip_count: int
    predicted_pass: bool
    human_label: bool | None
    reasons: tuple[str, ...]
    human_override: bool | None
    reviewer_notes: str | None


class CriterionDiff(BaseModel):
    """SQL-computed pass-rate delta for one atomic rubric criterion."""

    model_config = ConfigDict(frozen=True)

    criterion_id: str
    base_pass_rate: float
    candidate_pass_rate: float
    delta_pass_rate: float


class CaseRegression(BaseModel):
    """Individual case whose predicted pass or correctness changed between runs."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    base_predicted_pass: bool
    candidate_predicted_pass: bool
    base_prob: float
    candidate_prob: float
    human_label: bool | None


class RunDiffReport(BaseModel):
    """SQL regression diff comparing a base run against a candidate run."""

    model_config = ConfigDict(frozen=True)

    base_run_id: str
    candidate_run_id: str
    paired_cases: int = Field(ge=0)
    base_pass_rate: float
    candidate_pass_rate: float
    delta_pass_rate: float
    base_accuracy: float | None
    candidate_accuracy: float | None
    delta_accuracy: float | None
    base_escalations: int
    candidate_escalations: int
    regressions: tuple[CaseRegression, ...]
    improvements: tuple[CaseRegression, ...]
    criterion_diffs: tuple[CriterionDiff, ...]


class DuckDbRunStore:
    """Embedded DuckDB analytical store with native Parquet export and SQL regression diffing."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self._conn = duckdb.connect(self._db_path)
            self._init_schema()
        except duckdb.Error as exc:
            msg = f"Failed to initialize DuckDB store at {self._db_path!r}: {exc}"
            raise StoreError(msg) from exc

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id VARCHAR PRIMARY KEY,
                pipeline_name VARCHAR NOT NULL,
                manifest_sha VARCHAR NOT NULL,
                dataset_sha VARCHAR NOT NULL,
                rubric_sha VARCHAR NOT NULL,
                calibration_weights_sha VARCHAR NOT NULL,
                generator_family VARCHAR NOT NULL,
                generator_model VARCHAR NOT NULL,
                created_at_utc VARCHAR NOT NULL,
                manifest_json VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS case_results (
                run_id VARCHAR NOT NULL,
                case_id VARCHAR NOT NULL,
                case_index INTEGER NOT NULL,
                stage_reached VARCHAR NOT NULL,
                raw_jury_pass_rate DOUBLE NOT NULL,
                position_flip_count INTEGER NOT NULL,
                calibrated_probability DOUBLE NOT NULL,
                predicted_pass BOOLEAN NOT NULL,
                human_label BOOLEAN,
                needs_human_review BOOLEAN NOT NULL,
                escalation_reasons_json VARCHAR NOT NULL,
                human_override BOOLEAN,
                reviewer_notes VARCHAR,
                latency_ms DOUBLE NOT NULL,
                cache_hits INTEGER NOT NULL,
                cache_misses INTEGER NOT NULL,
                features_json VARCHAR NOT NULL,
                outcome_json VARCHAR NOT NULL,
                PRIMARY KEY (run_id, case_id)
            );

            CREATE TABLE IF NOT EXISTS atomic_verdicts (
                run_id VARCHAR NOT NULL,
                case_id VARCHAR NOT NULL,
                criterion_id VARCHAR NOT NULL,
                judge_family VARCHAR NOT NULL,
                judge_model VARCHAR NOT NULL,
                passed BOOLEAN NOT NULL,
                confidence DOUBLE NOT NULL,
                position_consistent BOOLEAN,
                rationale VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trace_spans (
                run_id VARCHAR NOT NULL,
                case_id VARCHAR NOT NULL,
                trace_id VARCHAR NOT NULL,
                span_id VARCHAR NOT NULL,
                parent_span_id VARCHAR,
                kind VARCHAR NOT NULL,
                name VARCHAR NOT NULL,
                start_ms BIGINT NOT NULL,
                end_ms BIGINT NOT NULL,
                attributes_json VARCHAR NOT NULL
            );
            """,
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> DuckDbRunStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def save_run(self, manifest: RunManifest, outcomes: Sequence[CascadeOutcome]) -> None:
        """Persist a locked RunManifest, case results, atomic verdicts, and trace spans."""
        try:
            self._conn.execute("BEGIN TRANSACTION;")
            # Clean any prior rows with the same run_id for idempotent re-save
            for table in ("trace_spans", "atomic_verdicts", "case_results", "runs"):
                self._conn.execute(f"DELETE FROM {table} WHERE run_id = ?", [manifest.run_id])

            self._conn.execute(
                """
                INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    manifest.run_id,
                    manifest.pipeline_name,
                    manifest.manifest_sha,
                    manifest.dataset_sha,
                    manifest.rubric_sha,
                    manifest.calibration_weights_sha,
                    manifest.generator.family.value,
                    manifest.generator.model_id,
                    manifest.created_at_utc,
                    manifest.model_dump_json(),
                ],
            )

            case_rows = []
            verdict_rows = []
            span_rows = []

            for idx, outcome in enumerate(outcomes):
                reasons = [r.value for r in outcome.escalation.reasons]
                case_rows.append(
                    (
                        manifest.run_id,
                        outcome.case_id,
                        idx,
                        outcome.stage_reached.value,
                        outcome.raw_jury_pass_rate,
                        outcome.position_flip_count,
                        outcome.calibrated_probability,
                        outcome.predicted_pass,
                        outcome.human_label,
                        outcome.escalation.needs_human_review,
                        json.dumps(reasons),
                        outcome.escalation.human_override,
                        outcome.escalation.reviewer_notes,
                        outcome.latency_ms,
                        outcome.cache_hits,
                        outcome.cache_misses,
                        outcome.features.model_dump_json(),
                        outcome.model_dump_json(),
                    ),
                )

                for v in outcome.atomic_verdicts:
                    verdict_rows.append(
                        (
                            manifest.run_id,
                            outcome.case_id,
                            v.criterion_id,
                            v.judge.family.value,
                            v.judge.model_id,
                            v.passed,
                            v.confidence,
                            v.position_consistent,
                            v.rationale,
                        ),
                    )

                for sp in outcome.spans:
                    span_rows.append(
                        (
                            manifest.run_id,
                            outcome.case_id,
                            sp.trace_id,
                            sp.span_id,
                            sp.parent_span_id,
                            sp.kind.value,
                            sp.name,
                            sp.start_ms,
                            sp.end_ms,
                            json.dumps(sp.attributes, sort_keys=True),
                        ),
                    )

            if case_rows:
                self._conn.executemany(
                    "INSERT INTO case_results VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    case_rows,
                )
            if verdict_rows:
                self._conn.executemany(
                    "INSERT INTO atomic_verdicts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    verdict_rows,
                )
            if span_rows:
                self._conn.executemany(
                    "INSERT INTO trace_spans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    span_rows,
                )
            self._conn.execute("COMMIT;")
        except duckdb.Error as exc:
            self._conn.execute("ROLLBACK;")
            msg = f"Failed to persist run {manifest.run_id}: {exc}"
            raise StoreError(msg) from exc

    def load_manifest(self, run_id: str) -> RunManifest:
        """Load and integrity-verify a RunManifest by run_id."""
        row = self._conn.execute(
            "SELECT manifest_json FROM runs WHERE run_id = ?",
            [run_id],
        ).fetchone()
        if row is None:
            msg = f"Run not found in DuckDB store: {run_id!r}"
            raise StoreError(msg)
        return RunManifest.model_validate_json(str(row[0]))

    def load_outcomes(self, run_id: str) -> list[CascadeOutcome]:
        """Load all CascadeOutcome rows for a run in original dataset order."""
        rows = self._conn.execute(
            """
            SELECT outcome_json, human_override, reviewer_notes
            FROM case_results
            WHERE run_id = ?
            ORDER BY case_index ASC
            """,
            [run_id],
        ).fetchall()
        if not rows:
            msg = f"No case_results found for run_id={run_id!r}"
            raise StoreError(msg)

        outcomes: list[CascadeOutcome] = []
        for raw_json, override, notes in rows:
            outcome = CascadeOutcome.model_validate_json(str(raw_json))
            if override is not None or notes is not None:
                esc = outcome.escalation.model_copy(
                    update={"human_override": override, "reviewer_notes": notes},
                )
                outcome = outcome.model_copy(update={"escalation": esc})
            outcomes.append(outcome)
        return outcomes

    def list_runs(self) -> list[RunSummary]:
        """List all persisted runs with aggregate SQL accuracy and escalation counts."""
        rows = self._conn.execute(
            """
            SELECT
                r.run_id,
                r.pipeline_name,
                r.manifest_sha,
                r.generator_family,
                r.generator_model,
                r.created_at_utc,
                COUNT(c.case_id) AS total_cases,
                COALESCE(AVG(CAST(c.predicted_pass AS DOUBLE)), 0.0) AS pass_rate,
                AVG(
                    CASE
                        WHEN c.human_label IS NULL THEN NULL
                        WHEN c.predicted_pass = c.human_label THEN 1.0
                        ELSE 0.0
                    END
                ) AS accuracy,
                COALESCE(SUM(CASE WHEN c.needs_human_review THEN 1 ELSE 0 END), 0) AS escalations
            FROM runs r
            LEFT JOIN case_results c ON r.run_id = c.run_id
            GROUP BY
                r.run_id,
                r.pipeline_name,
                r.manifest_sha,
                r.generator_family,
                r.generator_model,
                r.created_at_utc
            ORDER BY r.created_at_utc DESC
            """,
        ).fetchall()
        return [
            RunSummary(
                run_id=str(r[0]),
                pipeline_name=str(r[1]),
                manifest_sha=str(r[2]),
                generator_family=str(r[3]),
                generator_model=str(r[4]),
                created_at_utc=str(r[5]),
                total_cases=int(r[6]),
                predicted_pass_rate=float(r[7]),
                accuracy=float(r[8]) if r[8] is not None else None,
                escalation_count=int(r[9]),
            )
            for r in rows
        ]

    def export_run_parquet(self, run_id: str, output_dir: str | Path) -> dict[str, Path]:
        """Export run tables to columnar Parquet files using native DuckDB COPY."""
        # Ensure run exists
        _ = self.load_manifest(run_id)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        escaped_run_id = run_id.replace("'", "''")

        exports: dict[str, Path] = {}
        table_specs = {
            "runs": f"SELECT * FROM runs WHERE run_id = '{escaped_run_id}'",
            "case_results": (
                f"SELECT * FROM case_results WHERE run_id = '{escaped_run_id}' "
                "ORDER BY case_index ASC"
            ),
            "atomic_verdicts": (
                f"SELECT * FROM atomic_verdicts WHERE run_id = '{escaped_run_id}'"
            ),
            "trace_spans": f"SELECT * FROM trace_spans WHERE run_id = '{escaped_run_id}'",
        }
        try:
            for name, query in table_specs.items():
                target = out / f"{run_id}_{name}.parquet"
                posix_target = target.resolve().as_posix().replace("'", "''")
                self._conn.execute(
                    f"COPY ({query}) TO '{posix_target}' (FORMAT PARQUET)",
                )
                exports[name] = target
        except duckdb.Error as exc:
            msg = f"Failed to export Parquet for run {run_id}: {exc}"
            raise StoreError(msg) from exc
        return exports

    def read_parquet_row_count(self, parquet_path: str | Path) -> int:
        """Query a Parquet file directly using DuckDB's native Parquet reader."""
        target = Path(parquet_path).resolve().as_posix().replace("'", "''")
        row = self._conn.execute(f"SELECT COUNT(*) FROM read_parquet('{target}')").fetchone()
        return int(row[0]) if row is not None else 0

    def get_escalation_queue(
        self,
        run_id: str | None = None,
        *,
        only_unresolved: bool = False,
    ) -> list[EscalationQueueItem]:
        """Fetch cases flagged for Stage 3D human review."""
        clauses = ["needs_human_review = TRUE"]
        params: list[object] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if only_unresolved:
            clauses.append("human_override IS NULL")

        where_sql = " AND ".join(clauses)
        rows = self._conn.execute(
            f"""
            SELECT
                run_id,
                case_id,
                stage_reached,
                calibrated_probability,
                raw_jury_pass_rate,
                position_flip_count,
                predicted_pass,
                human_label,
                escalation_reasons_json,
                human_override,
                reviewer_notes
            FROM case_results
            WHERE {where_sql}
            ORDER BY ABS(calibrated_probability - 0.50) ASC, case_index ASC
            """,
            params,
        ).fetchall()

        items: list[EscalationQueueItem] = []
        for r in rows:
            reasons_raw = json.loads(str(r[8]))
            items.append(
                EscalationQueueItem(
                    run_id=str(r[0]),
                    case_id=str(r[1]),
                    stage_reached=str(r[2]),
                    calibrated_probability=float(r[3]),
                    raw_jury_pass_rate=float(r[4]),
                    position_flip_count=int(r[5]),
                    predicted_pass=bool(r[6]),
                    human_label=bool(r[7]) if r[7] is not None else None,
                    reasons=tuple(str(x) for x in reasons_raw),
                    human_override=bool(r[9]) if r[9] is not None else None,
                    reviewer_notes=str(r[10]) if r[10] is not None else None,
                ),
            )
        return items

    def record_human_override(
        self,
        run_id: str,
        case_id: str,
        human_override: bool,
        reviewer_notes: str = "",
    ) -> None:
        """Record a human reviewer's PASS/FAIL override for an escalated case."""
        res = self._conn.execute(
            """
            UPDATE case_results
            SET human_override = ?, reviewer_notes = ?
            WHERE run_id = ? AND case_id = ?
            RETURNING case_id
            """,
            [human_override, reviewer_notes, run_id, case_id],
        ).fetchone()
        if res is None:
            msg = f"Case {case_id!r} in run {run_id!r} not found"
            raise StoreError(msg)

    def diff_runs(self, base_run_id: str, candidate_run_id: str) -> RunDiffReport:
        """Compute SQL regression diff between two stored runs."""
        summary_row = self._conn.execute(
            """
            SELECT
                COUNT(*) AS paired_cases,
                AVG(CAST(b.predicted_pass AS DOUBLE)) AS base_pass_rate,
                AVG(CAST(c.predicted_pass AS DOUBLE)) AS cand_pass_rate,
                AVG(
                    CASE WHEN b.human_label IS NULL THEN NULL
                         WHEN b.predicted_pass = b.human_label THEN 1.0 ELSE 0.0 END
                ) AS base_acc,
                AVG(
                    CASE WHEN c.human_label IS NULL THEN NULL
                         WHEN c.predicted_pass = c.human_label THEN 1.0 ELSE 0.0 END
                ) AS cand_acc,
                SUM(CASE WHEN b.needs_human_review THEN 1 ELSE 0 END) AS base_esc,
                SUM(CASE WHEN c.needs_human_review THEN 1 ELSE 0 END) AS cand_esc
            FROM case_results b
            INNER JOIN case_results c
                ON b.case_id = c.case_id
            WHERE b.run_id = ? AND c.run_id = ?
            """,
            [base_run_id, candidate_run_id],
        ).fetchone()

        if summary_row is None or int(summary_row[0]) == 0:
            msg = f"No paired cases found between runs {base_run_id!r} and {candidate_run_id!r}"
            raise StoreError(msg)

        paired_cases = int(summary_row[0])
        base_pass = float(summary_row[1])
        cand_pass = float(summary_row[2])
        base_acc = float(summary_row[3]) if summary_row[3] is not None else None
        cand_acc = float(summary_row[4]) if summary_row[4] is not None else None
        delta_acc = (
            (cand_acc - base_acc)
            if (base_acc is not None and cand_acc is not None)
            else None
        )

        # Regressions & improvements: if human_label exists, compare correctness flips;
        # otherwise compare predicted_pass flips.
        diff_rows = self._conn.execute(
            """
            SELECT
                b.case_id,
                b.predicted_pass,
                c.predicted_pass,
                b.calibrated_probability,
                c.calibrated_probability,
                COALESCE(c.human_label, b.human_label) AS gold
            FROM case_results b
            INNER JOIN case_results c ON b.case_id = c.case_id
            WHERE b.run_id = ? AND c.run_id = ?
              AND b.predicted_pass != c.predicted_pass
            ORDER BY b.case_index ASC
            """,
            [base_run_id, candidate_run_id],
        ).fetchall()

        regressions: list[CaseRegression] = []
        improvements: list[CaseRegression] = []
        for r in diff_rows:
            entry = CaseRegression(
                case_id=str(r[0]),
                base_predicted_pass=bool(r[1]),
                candidate_predicted_pass=bool(r[2]),
                base_prob=float(r[3]),
                candidate_prob=float(r[4]),
                human_label=bool(r[5]) if r[5] is not None else None,
            )
            if entry.human_label is not None:
                base_ok = entry.base_predicted_pass == entry.human_label
                cand_ok = entry.candidate_predicted_pass == entry.human_label
                if base_ok and not cand_ok:
                    regressions.append(entry)
                elif not base_ok and cand_ok:
                    improvements.append(entry)
            elif entry.base_predicted_pass and not entry.candidate_predicted_pass:
                regressions.append(entry)
            else:
                improvements.append(entry)

        crit_rows = self._conn.execute(
            """
            WITH b_crit AS (
                SELECT criterion_id, AVG(CAST(passed AS DOUBLE)) AS pass_rate
                FROM atomic_verdicts
                WHERE run_id = ?
                GROUP BY criterion_id
            ),
            c_crit AS (
                SELECT criterion_id, AVG(CAST(passed AS DOUBLE)) AS pass_rate
                FROM atomic_verdicts
                WHERE run_id = ?
                GROUP BY criterion_id
            )
            SELECT
                COALESCE(b.criterion_id, c.criterion_id) AS criterion_id,
                COALESCE(b.pass_rate, 0.0) AS base_rate,
                COALESCE(c.pass_rate, 0.0) AS cand_rate
            FROM b_crit b
            FULL OUTER JOIN c_crit c ON b.criterion_id = c.criterion_id
            ORDER BY criterion_id ASC
            """,
            [base_run_id, candidate_run_id],
        ).fetchall()

        criterion_diffs = tuple(
            CriterionDiff(
                criterion_id=str(cr[0]),
                base_pass_rate=float(cr[1]),
                candidate_pass_rate=float(cr[2]),
                delta_pass_rate=float(cr[2]) - float(cr[1]),
            )
            for cr in crit_rows
        )

        return RunDiffReport(
            base_run_id=base_run_id,
            candidate_run_id=candidate_run_id,
            paired_cases=paired_cases,
            base_pass_rate=base_pass,
            candidate_pass_rate=cand_pass,
            delta_pass_rate=cand_pass - base_pass,
            base_accuracy=base_acc,
            candidate_accuracy=cand_acc,
            delta_accuracy=delta_acc,
            base_escalations=int(summary_row[5]),
            candidate_escalations=int(summary_row[6]),
            regressions=tuple(regressions),
            improvements=tuple(improvements),
            criterion_diffs=criterion_diffs,
        )
