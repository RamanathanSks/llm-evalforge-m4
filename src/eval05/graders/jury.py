"""Stage 3C Cross-Family Debiased Jury (PoLL) with lineage isolation and swap debiasing."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from aiolimiter import AsyncLimiter

from eval05.cache.store import ContentAddressedCache
from eval05.core.errors import (
    InsufficientDisjointFamiliesError,
    LineageViolationError,
)
from eval05.core.interfaces import Grader, GraderOutput, LlmProvider
from eval05.core.models import (
    AtomicCriterion,
    AtomicVerdict,
    EvalContext,
    LlmRequest,
    LlmResponse,
    ModelFamily,
    SpanKind,
)

ATOMIC_SYSTEM_PROMPT = (
    "You are an impartial, high-precision binary evaluator. "
    "Evaluate ONLY the single atomic criterion requested and return strict JSON "
    '{"pass": true|false, "confidence": 0.0-1.0, "rationale": "...", '
    '"evidence_span_ids": [...]}. Never assign holistic 1-10 scores.'
)


def _format_trace_context(ctx: EvalContext) -> str:
    evidence_lines: list[str] = []
    for span in ctx.case.spans:
        if span.kind in {SpanKind.RETRIEVE, SpanKind.TOOL_CALL}:
            chunks = (
                " | ".join(span.retrieved_chunks)
                if span.retrieved_chunks
                else span.output_text
            )
            evidence_lines.append(f"- [{span.kind.value}:{span.span_id}] {chunks}")
    return "\n".join(evidence_lines) if evidence_lines else "(no retrieved spans)"


def build_atomic_prompt(
    ctx: EvalContext,
    criterion: AtomicCriterion,
    *,
    order: str,
) -> str:
    """Build deterministic atomic criterion prompt supporting (A,B) and (B,A) swap orders."""
    trace_block = _format_trace_context(ctx)
    baseline = ctx.case.baseline_output or ctx.case.reference_output or ""

    if order == "AB":
        comparison_block = (
            f"### Response A (Candidate)\n{ctx.case.candidate_output}\n\n"
            f"### Response B (Reference/Baseline)\n{baseline}"
        )
        instruction = (
            "Determine whether Response A satisfies the atomic criterion (PASS=true) "
            "compared against the context and Response B."
        )
    elif order == "BA":
        comparison_block = (
            f"### Response A (Reference/Baseline)\n{baseline}\n\n"
            f"### Response B (Candidate)\n{ctx.case.candidate_output}"
        )
        instruction = (
            "Determine whether Response B satisfies the atomic criterion (PASS=true) "
            "compared against the context and Response A."
        )
    else:
        comparison_block = f"### Candidate Response\n{ctx.case.candidate_output}"
        instruction = (
            "Determine whether the Candidate Response strictly satisfies the atomic criterion."
        )

    return (
        f"Case ID: {ctx.case.case_id}\n"
        f"Order: {order}\n"
        f"Criterion ID: {criterion.id}\n"
        f"Criterion Description: {criterion.description}\n"
        f"Criterion Check: {criterion.check_prompt}\n\n"
        f"### User Prompt\n{ctx.case.prompt}\n\n"
        f"### Trace Evidence Spans\n{trace_block}\n\n"
        f"{comparison_block}\n\n"
        f"{instruction}"
    )


class DisjointJury(Grader):
    """Cross-family Panel of LLM Evaluators (PoLL) with strict lineage isolation.

    Guarantees:
    1. Automatically excludes every judge whose ModelFamily matches generator.family
       BEFORE making any provider call.
    2. Deduplicates judges to distinct ModelFamily values and requires >= min_disjoint_families.
    3. Optionally runs dual-order (A,B) + (B,A) position-swap debiasing and flags flips.
    4. Content-addresses all judge requests in ContentAddressedCache via BLAKE3.
    """

    def __init__(
        self,
        providers: Sequence[LlmProvider],
        *,
        min_disjoint_families: int = 3,
        swap_debiasing: bool = True,
        enforce_lineage_isolation: bool = True,
        cache: ContentAddressedCache | None = None,
        rate_limit_per_second: float | None = None,
    ) -> None:
        self._providers = tuple(providers)
        self._min_disjoint_families = min_disjoint_families
        self._swap_debiasing = swap_debiasing
        self._enforce_lineage_isolation = enforce_lineage_isolation
        self._cache = cache
        self._limiters: dict[ModelFamily, AsyncLimiter] = {}
        if rate_limit_per_second is not None and rate_limit_per_second > 0.0:
            for provider in self._providers:
                fam = provider.spec.family
                if fam not in self._limiters:
                    self._limiters[fam] = AsyncLimiter(
                        max_rate=max(1.0, rate_limit_per_second),
                        time_period=1.0,
                    )

    @property
    def name(self) -> str:
        return "stage3c_disjoint_jury"

    @property
    def providers(self) -> tuple[LlmProvider, ...]:
        return self._providers

    def select_judges(
        self,
        generator_family: ModelFamily,
    ) -> tuple[list[LlmProvider], tuple[ModelFamily, ...]]:
        """Select disjoint judge providers while strictly excluding generator_family."""
        selected: list[LlmProvider] = []
        seen_families: set[ModelFamily] = set()
        excluded: list[ModelFamily] = []

        for provider in self._providers:
            fam = provider.spec.family
            if self._enforce_lineage_isolation and fam == generator_family:
                if fam not in excluded:
                    excluded.append(fam)
                continue
            if fam in seen_families:
                continue
            seen_families.add(fam)
            selected.append(provider)

        if len(selected) < self._min_disjoint_families:
            msg = (
                f"Insufficient disjoint judge families after excluding generator family "
                f"{generator_family.value}: found {len(selected)} "
                f"({[p.spec.family.value for p in selected]}), "
                f"need >= {self._min_disjoint_families}"
            )
            raise InsufficientDisjointFamiliesError(msg)

        return selected, tuple(excluded)

    async def _invoke_provider(
        self,
        provider: LlmProvider,
        request: LlmRequest,
        generator_family: ModelFamily,
    ) -> tuple[LlmResponse, bool]:
        """Execute a single provider call with lineage guard, cache lookup, and rate limit."""
        if self._enforce_lineage_isolation and provider.spec.family == generator_family:
            msg = (
                f"Lineage isolation breach blocked: judge {provider.spec.model_id} "
                f"shares family {generator_family.value} with generator"
            )
            raise LineageViolationError(msg)

        if self._cache is not None:
            cached = self._cache.get_response(request)
            if cached is not None:
                return cached, True

        limiter = self._limiters.get(provider.spec.family)
        if limiter is not None:
            async with limiter:
                response = await provider.complete(request)
        else:
            response = await provider.complete(request)

        if self._cache is not None:
            self._cache.put_response(request, response)
        return response, False

    async def _judge_criterion(
        self,
        provider: LlmProvider,
        ctx: EvalContext,
        criterion: AtomicCriterion,
    ) -> tuple[AtomicVerdict, int, int, int]:
        """Evaluate one (judge, criterion) pair, with optional (A,B)+(B,A) swap debiasing."""
        use_swap = self._swap_debiasing and ctx.swap_debiasing
        hits = 0
        misses = 0
        flips = 0
        gen_family = ctx.case.generator.family

        if not use_swap:
            req = LlmRequest(
                model=provider.spec,
                system_prompt=ATOMIC_SYSTEM_PROMPT,
                user_prompt=build_atomic_prompt(ctx, criterion, order="SINGLE"),
                metadata={
                    "case_id": ctx.case.case_id,
                    "criterion_id": criterion.id,
                    "order": "SINGLE",
                    "generator_family": gen_family.value,
                    "case_metadata": ctx.case.metadata,
                    "human_label": ctx.case.human_label,
                },
            )
            resp, was_hit = await self._invoke_provider(provider, req, gen_family)
            hits += 1 if was_hit else 0
            misses += 0 if was_hit else 1
            verdict_pass = bool(resp.parsed_pass)
            return (
                AtomicVerdict(
                    criterion_id=criterion.id,
                    passed=verdict_pass,
                    confidence=resp.confidence,
                    rationale=resp.rationale,
                    evidence_span_ids=resp.evidence_span_ids,
                    judge=provider.spec,
                    position_consistent=None,
                ),
                hits,
                misses,
                flips,
            )

        # Dual-order (A,B) and (B,A) position-swap debiasing
        req_ab = LlmRequest(
            model=provider.spec,
            system_prompt=ATOMIC_SYSTEM_PROMPT,
            user_prompt=build_atomic_prompt(ctx, criterion, order="AB"),
            metadata={
                "case_id": ctx.case.case_id,
                "criterion_id": criterion.id,
                "order": "AB",
                "generator_family": gen_family.value,
                "case_metadata": ctx.case.metadata,
                "human_label": ctx.case.human_label,
            },
        )
        req_ba = LlmRequest(
            model=provider.spec,
            system_prompt=ATOMIC_SYSTEM_PROMPT,
            user_prompt=build_atomic_prompt(ctx, criterion, order="BA"),
            metadata={
                "case_id": ctx.case.case_id,
                "criterion_id": criterion.id,
                "order": "BA",
                "generator_family": gen_family.value,
                "case_metadata": ctx.case.metadata,
                "human_label": ctx.case.human_label,
            },
        )

        (resp_ab, hit_ab), (resp_ba, hit_ba) = await asyncio.gather(
            self._invoke_provider(provider, req_ab, gen_family),
            self._invoke_provider(provider, req_ba, gen_family),
        )
        hits += int(hit_ab) + int(hit_ba)
        misses += int(not hit_ab) + int(not hit_ba)

        ab_pass = bool(resp_ab.parsed_pass)
        ba_pass = bool(resp_ba.parsed_pass)
        consistent = ab_pass == ba_pass

        if consistent:
            final_pass = ab_pass
            confidence = (resp_ab.confidence + resp_ba.confidence) / 2.0
            rationale = resp_ab.rationale
        else:
            flips = 1
            # Inconsistent position flip: resolve conservatively (do not blindly pass)
            final_pass = False
            confidence = 0.50
            rationale = (
                f"Position-swap inconsistency detected (AB={ab_pass}, BA={ba_pass}): "
                f"{resp_ab.rationale}"
            )

        evidence = tuple(dict.fromkeys((*resp_ab.evidence_span_ids, *resp_ba.evidence_span_ids)))
        return (
            AtomicVerdict(
                criterion_id=criterion.id,
                passed=final_pass,
                confidence=confidence,
                rationale=rationale,
                evidence_span_ids=evidence,
                judge=provider.spec,
                position_consistent=consistent,
                order_ab_passed=ab_pass,
                order_ba_passed=ba_pass,
            ),
            hits,
            misses,
            flips,
        )

    async def grade(self, ctx: EvalContext) -> GraderOutput:
        selected_judges, excluded_families = self.select_judges(ctx.case.generator.family)

        tasks = [
            self._judge_criterion(provider, ctx, criterion)
            for provider in selected_judges
            for criterion in ctx.rubric.criteria
        ]
        results = await asyncio.gather(*tasks)

        verdicts = tuple(item[0] for item in results)
        total_hits = sum(item[1] for item in results)
        total_misses = sum(item[2] for item in results)
        total_flips = sum(item[3] for item in results)

        # Compute criterion-weighted pass rate across all verdicts
        weight_map = {c.id: c.weight for c in ctx.rubric.criteria}
        total_weight = sum(weight_map[v.criterion_id] for v in verdicts)
        passed_weight = sum(weight_map[v.criterion_id] for v in verdicts if v.passed)
        weighted_score = passed_weight / total_weight if total_weight > 0.0 else 0.0

        # Check required criteria majority across disjoint judges
        required_ids = {c.id for c in ctx.rubric.criteria if c.required}
        required_ok = True
        for req_id in required_ids:
            req_votes = [v for v in verdicts if v.criterion_id == req_id]
            if req_votes and (sum(1 for v in req_votes if v.passed) / len(req_votes)) <= 0.5:
                required_ok = False
                break

        overall_pass = required_ok and weighted_score >= 0.5
        return GraderOutput(
            grader_name=self.name,
            passed=overall_pass,
            score=weighted_score,
            atomic_verdicts=verdicts,
            jury_families_used=tuple(p.spec.family for p in selected_judges),
            excluded_families=excluded_families,
            position_flip_count=total_flips,
            cache_hits=total_hits,
            cache_misses=total_misses,
        )
