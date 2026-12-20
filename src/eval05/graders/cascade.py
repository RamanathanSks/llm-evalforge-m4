"""4-Stage Cascaded Grading Engine (Stages 3A -> 3B -> 3C -> 3D) and B0 baseline."""

from __future__ import annotations

import time
from collections import defaultdict

from eval05.cache.store import ContentAddressedCache
from eval05.core.interfaces import LlmProvider
from eval05.core.models import (
    AtomicVerdict,
    CalibrationFeatures,
    CascadeOutcome,
    CascadeStage,
    DeterministicCheckResult,
    EscalationStatus,
    EvalContext,
    LlmRequest,
)
from eval05.graders.deterministic import DeterministicGateSuite
from eval05.graders.jury import DisjointJury
from eval05.stats.calibration import PlattCalibrator, evaluate_escalation_policy


def extract_calibration_features(
    ctx: EvalContext,
    det_results: tuple[DeterministicCheckResult, ...],
    verdicts: tuple[AtomicVerdict, ...],
) -> CalibrationFeatures:
    """Extract the fixed 6-feature calibration vector from Stage 3A-3C signals."""
    if det_results:
        det_pass_ratio = sum(1 for r in det_results if r.passed) / len(det_results)
    else:
        det_pass_ratio = 1.0

    citation_coverage = 1.0
    for r in det_results:
        if r.gate_name == "citation_trace" and "coverage_ratio" in r.details:
            citation_coverage = float(r.details["coverage_ratio"])
            break

    if not verdicts:
        return CalibrationFeatures(
            det_pass_ratio=det_pass_ratio,
            jury_weighted_pass_rate=0.0,
            jury_agreement=1.0,
            required_criteria_pass=0.0,
            position_consistency_rate=1.0,
            citation_coverage_ratio=citation_coverage,
        )

    weight_map = {c.id: c.weight for c in ctx.rubric.criteria}
    total_w = sum(weight_map[v.criterion_id] for v in verdicts)
    pass_w = sum(weight_map[v.criterion_id] for v in verdicts if v.passed)
    jury_weighted_pass_rate = pass_w / total_w if total_w > 0.0 else 0.0

    # Per-criterion agreement strength across judges: 1.0 when unanimous, 0.0 when 50/50 split
    by_criterion: dict[str, list[AtomicVerdict]] = defaultdict(list)
    for v in verdicts:
        by_criterion[v.criterion_id].append(v)

    agreement_scores: list[float] = []
    for crit_verdicts in by_criterion.values():
        p_rate = sum(1 for v in crit_verdicts if v.passed) / len(crit_verdicts)
        agreement_scores.append(abs(2.0 * p_rate - 1.0))
    jury_agreement = sum(agreement_scores) / len(agreement_scores)

    # Fraction of required criteria passing majority vote
    required_ids = [c.id for c in ctx.rubric.criteria if c.required]
    if required_ids:
        req_passed = 0
        for cid in required_ids:
            c_votes = by_criterion.get(cid, [])
            if c_votes and (sum(1 for v in c_votes if v.passed) / len(c_votes)) > 0.5:
                req_passed += 1
        required_criteria_pass = req_passed / len(required_ids)
    else:
        required_criteria_pass = 1.0

    # Position consistency rate over swap-evaluated verdicts
    swap_verdicts = [v for v in verdicts if v.position_consistent is not None]
    if swap_verdicts:
        position_consistency_rate = sum(
            1 for v in swap_verdicts if v.position_consistent
        ) / len(swap_verdicts)
    else:
        position_consistency_rate = 1.0

    return CalibrationFeatures(
        det_pass_ratio=det_pass_ratio,
        jury_weighted_pass_rate=jury_weighted_pass_rate,
        jury_agreement=jury_agreement,
        required_criteria_pass=required_criteria_pass,
        position_consistency_rate=position_consistency_rate,
        citation_coverage_ratio=citation_coverage,
    )


def _compute_case_jury_votes(
    ctx: EvalContext,
    verdicts: tuple[AtomicVerdict, ...],
) -> tuple[int, int]:
    """Count per-judge case-level PASS votes across disjoint jury members."""
    by_judge: dict[str, list[AtomicVerdict]] = defaultdict(list)
    for v in verdicts:
        by_judge[v.judge.family.value].append(v)

    weight_map = {c.id: c.weight for c in ctx.rubric.criteria}
    required_ids = {c.id for c in ctx.rubric.criteria if c.required}

    pass_judges = 0
    for judge_verdicts in by_judge.values():
        req_ok = all(v.passed for v in judge_verdicts if v.criterion_id in required_ids)
        tot_w = sum(weight_map[v.criterion_id] for v in judge_verdicts)
        pass_w = sum(weight_map[v.criterion_id] for v in judge_verdicts if v.passed)
        if req_ok and (tot_w > 0.0 and pass_w / tot_w >= 0.5):
            pass_judges += 1
    return pass_judges, len(by_judge)


class CascadedGradingEngine:
    """Full 4-stage grading cascade (M4): 3A Det -> 3B Rubrics -> 3C DisjointJury -> 3D Platt."""

    def __init__(
        self,
        jury: DisjointJury,
        *,
        deterministic_gate: DeterministicGateSuite | None = None,
        calibrator: PlattCalibrator | None = None,
        uncertainty_band: float = 0.10,
    ) -> None:
        self._det_gate = deterministic_gate or DeterministicGateSuite()
        self._jury = jury
        self._calibrator = calibrator
        self._uncertainty_band = uncertainty_band

    @property
    def calibrator(self) -> PlattCalibrator | None:
        return self._calibrator

    async def evaluate_case(self, ctx: EvalContext) -> CascadeOutcome:
        """Run one EvalContext through Stages 3A -> 3B -> 3C -> 3D."""
        t0 = time.perf_counter()

        # Stage 3A: Zero-variance deterministic gate
        det_out = await self._det_gate.grade(ctx)
        if not det_out.passed and ctx.deterministic_short_circuit:
            features = extract_calibration_features(ctx, det_out.deterministic_results, ())
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CascadeOutcome(
                case_id=ctx.case.case_id,
                stage_reached=CascadeStage.DETERMINISTIC_FAILED,
                deterministic_results=det_out.deterministic_results,
                atomic_verdicts=(),
                jury_families_used=(),
                excluded_families=(),
                raw_jury_pass_rate=0.0,
                position_flip_count=0,
                features=features,
                calibrated_probability=0.0,
                predicted_pass=False,
                escalation=EscalationStatus(needs_human_review=False),
                human_label=ctx.case.human_label,
                latency_ms=elapsed_ms,
                cache_hits=0,
                cache_misses=0,
                spans=ctx.case.spans,
            )

        # Stage 3B & 3C: Atomic binary rubrics across lineage-isolated swap-debiased PoLL jury
        jury_out = await self._jury.grade(ctx)
        features = extract_calibration_features(
            ctx,
            det_out.deterministic_results,
            jury_out.atomic_verdicts,
        )

        # Stage 3D: Calibrated fusion + human escalation queue
        if self._calibrator is not None:
            prob = self._calibrator.predict_proba(features)
            stage = CascadeStage.CALIBRATED
        else:
            # Deterministic uncalibrated fusion prior to fitting PlattCalibrator
            raw_fusion = (
                0.55 * features.jury_weighted_pass_rate
                + 0.25 * features.required_criteria_pass
                + 0.10 * features.det_pass_ratio
                + 0.10 * features.position_consistency_rate
            )
            prob = max(0.0, min(1.0, raw_fusion))
            stage = CascadeStage.JURY_EVALUATED

        pass_votes, total_votes = _compute_case_jury_votes(ctx, jury_out.atomic_verdicts)
        escalation = evaluate_escalation_policy(
            calibrated_probability=prob,
            jury_pass_votes=pass_votes,
            jury_total_votes=total_votes,
            position_flip_count=jury_out.position_flip_count,
            uncertainty_band=self._uncertainty_band,
        )

        predicted_pass = prob >= 0.50 if det_out.passed else False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CascadeOutcome(
            case_id=ctx.case.case_id,
            stage_reached=stage,
            deterministic_results=det_out.deterministic_results,
            atomic_verdicts=jury_out.atomic_verdicts,
            jury_families_used=jury_out.jury_families_used,
            excluded_families=jury_out.excluded_families,
            raw_jury_pass_rate=jury_out.score,
            position_flip_count=jury_out.position_flip_count,
            features=features,
            calibrated_probability=prob,
            predicted_pass=predicted_pass,
            escalation=escalation,
            human_label=ctx.case.human_label,
            latency_ms=elapsed_ms,
            cache_hits=jury_out.cache_hits,
            cache_misses=jury_out.cache_misses,
            spans=ctx.case.spans,
        )


class SingleJudgeBaselineEngine:
    """Baseline B0 single-judge holistic evaluator (no Stage 3A, no lineage isolation, no swap)."""

    def __init__(
        self,
        judge_provider: LlmProvider,
        *,
        cache: ContentAddressedCache | None = None,
    ) -> None:
        self._provider = judge_provider
        self._cache = cache

    async def evaluate_case(self, ctx: EvalContext) -> CascadeOutcome:
        """Evaluate with a single holistic judge prone to self-preference and position bias."""
        t0 = time.perf_counter()
        req = LlmRequest(
            model=self._provider.spec,
            system_prompt=(
                "Rate overall response quality holistically from 1-10 and emit pass/fail."
            ),
            user_prompt=(
                f"Case ID: {ctx.case.case_id}\n"
                f"Prompt: {ctx.case.prompt}\n"
                f"Candidate Output: {ctx.case.candidate_output}\n"
            ),
            metadata={
                "mode": "b0_holistic",
                "case_id": ctx.case.case_id,
                "order": "SINGLE",
                "generator_family": ctx.case.generator.family.value,
                "case_metadata": ctx.case.metadata,
                "human_label": ctx.case.human_label,
            },
        )

        cache_hits = 0
        cache_misses = 0
        resp = self._cache.get_response(req) if self._cache is not None else None
        if resp is not None:
            cache_hits = 1
        else:
            resp = await self._provider.complete(req)
            cache_misses = 1
            if self._cache is not None:
                self._cache.put_response(req, resp)

        passed = bool(resp.parsed_pass)
        prob = resp.confidence if passed else (1.0 - resp.confidence)
        verdict = AtomicVerdict(
            criterion_id="holistic_b0",
            passed=passed,
            confidence=resp.confidence,
            rationale=resp.rationale,
            judge=self._provider.spec,
            position_consistent=None,
        )
        features = CalibrationFeatures(
            det_pass_ratio=1.0,
            jury_weighted_pass_rate=1.0 if passed else 0.0,
            jury_agreement=1.0,
            required_criteria_pass=1.0 if passed else 0.0,
            position_consistency_rate=1.0,
            citation_coverage_ratio=1.0,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CascadeOutcome(
            case_id=ctx.case.case_id,
            stage_reached=CascadeStage.JURY_EVALUATED,
            deterministic_results=(),
            atomic_verdicts=(verdict,),
            jury_families_used=(self._provider.spec.family,),
            excluded_families=(),
            raw_jury_pass_rate=1.0 if passed else 0.0,
            position_flip_count=0,
            features=features,
            calibrated_probability=max(0.0, min(1.0, prob)),
            predicted_pass=passed,
            escalation=EscalationStatus(needs_human_review=False),
            human_label=ctx.case.human_label,
            latency_ms=elapsed_ms,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            spans=ctx.case.spans,
        )
