"""Provider-agnostic HTTP LLM adapter and deterministic offline MockJudgeAdapter."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx

from eval05.core.errors import ProviderError
from eval05.core.hashing import blake3_hex
from eval05.core.interfaces import LlmProvider
from eval05.core.models import LlmRequest, LlmResponse, ModelFamily, ModelSpec

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _deterministic_unit_float(*parts: str) -> float:
    """Derive a reproducible pseudo-random float in [0.0, 1.0) using BLAKE3."""
    digest = blake3_hex("|".join(parts))
    val = int(digest[:16], 16)
    return val / float(1 << 64)


def _parse_verdict_json(raw_text: str) -> tuple[bool, float, str, tuple[str, ...]]:
    """Extract structured binary verdict fields from LLM JSON text."""
    text = raw_text.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match is None:
        msg = f"Judge output did not contain a JSON object: {text[:160]!r}"
        raise ProviderError(msg)

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        msg = f"Failed to parse judge JSON verdict: {exc}"
        raise ProviderError(msg) from exc

    if not isinstance(data, dict) or "pass" not in data:
        msg = f"Judge JSON missing required boolean 'pass' key: {data!r}"
        raise ProviderError(msg)

    passed = bool(data["pass"])
    confidence = float(data.get("confidence", 0.85))
    confidence = max(0.0, min(1.0, confidence))
    rationale = str(data.get("rationale", ""))
    raw_spans = data.get("evidence_span_ids", [])
    evidence = tuple(str(s) for s in raw_spans) if isinstance(raw_spans, list) else ()
    return passed, confidence, rationale, evidence


class HttpLlmProvider(LlmProvider):
    """Async provider-agnostic HTTP LLM adapter backed by httpx.

    Supports OpenAI-compatible Chat Completions endpoints (OpenAI, Together, Fireworks,
    Groq, vLLM, DeepSeek, Mistral), Anthropic Messages API, and Gemini generateContent API.
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        base_url: str,
        api_key: str | None = None,
        api_key_env: str | None = None,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._spec = spec
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or (os.environ.get(api_key_env) if api_key_env else None)
        self._timeout = timeout_seconds
        self._client = client

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    def _build_http_payload(
        self,
        request: LlmRequest,
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._spec.family == ModelFamily.ANTHROPIC:
            if self._api_key:
                headers["x-api-key"] = self._api_key
            headers["anthropic-version"] = "2023-06-01"
            url = f"{self._base_url}/v1/messages"
            payload: dict[str, Any] = {
                "model": self._spec.model_id,
                "max_tokens": self._spec.max_tokens,
                "temperature": self._spec.temperature,
                "system": request.system_prompt,
                "messages": [{"role": "user", "content": request.user_prompt}],
            }
            return url, headers, payload

        if self._spec.family == ModelFamily.GEMINI:
            url = (
                f"{self._base_url}/v1beta/models/{self._spec.model_id}:generateContent"
                + (f"?key={self._api_key}" if self._api_key else "")
            )
            payload = {
                "system_instruction": {"parts": [{"text": request.system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": request.user_prompt}]}],
                "generationConfig": {
                    "temperature": self._spec.temperature,
                    "maxOutputTokens": self._spec.max_tokens,
                },
            }
            return url, headers, payload

        # OpenAI-compatible Chat Completions (OpenAI, Llama, Qwen, Mistral, DeepSeek, local vLLM)
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self._base_url}/v1/chat/completions"
        payload = {
            "model": self._spec.model_id,
            "temperature": self._spec.temperature,
            "max_tokens": self._spec.max_tokens,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        if request.response_format_json:
            payload["response_format"] = {"type": "json_object"}
        return url, headers, payload

    def _extract_response_text(self, body: dict[str, Any]) -> tuple[str, int, int]:
        if self._spec.family == ModelFamily.ANTHROPIC:
            blocks = body.get("content", [])
            text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
            usage = body.get("usage", {})
            return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

        if self._spec.family == ModelFamily.GEMINI:
            candidates = body.get("candidates", [])
            text = ""
            if candidates and isinstance(candidates[0], dict):
                parts = candidates[0].get("content", {}).get("parts", [])
                text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            meta = body.get("usageMetadata", {})
            return (
                text,
                int(meta.get("promptTokenCount", 0)),
                int(meta.get("candidatesTokenCount", 0)),
            )

        choices = body.get("choices", [])
        text = ""
        if choices and isinstance(choices[0], dict):
            text = str(choices[0].get("message", {}).get("content", ""))
        usage = body.get("usage", {})
        return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

    async def complete(self, request: LlmRequest) -> LlmResponse:
        url, headers, payload = self._build_http_payload(request)
        t0 = time.perf_counter()

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self._timeout)
        try:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
        except httpx.HTTPError as exc:
            msg = f"HTTP provider {self._spec.provider}/{self._spec.model_id} error: {exc}"
            raise ProviderError(msg) from exc
        finally:
            if owns_client:
                await client.aclose()

        if not isinstance(body, dict):
            msg = f"Unexpected non-object JSON response from {self._spec.model_id}"
            raise ProviderError(msg)

        text, prompt_tokens, completion_tokens = self._extract_response_text(body)
        passed, confidence, rationale, evidence = _parse_verdict_json(text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return LlmResponse(
            model=self._spec,
            content=text,
            parsed_pass=passed,
            confidence=confidence,
            rationale=rationale,
            evidence_span_ids=evidence,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )


class MockJudgeAdapter(LlmProvider):
    """Deterministic offline judge adapter modeling realistic LLM-as-a-Judge error patterns.

    Uses pure BLAKE3-derived pseudo-randomness keyed by (seed, family, case_id, criterion, order)
    so runs are 100% reproducible independent of async scheduling order.

    Models empirically documented biases:
    - Self-family preference bias when judge.family == generator.family
    - Verbosity / superficial fluency bias in holistic B0 evaluations
    - Subtle schema / hallucinated-citation blindness when Stage 3A is bypassed
    - Mild position-order bias on ambiguous cases (caught by M4 swap debiasing)
    - Independent imperfect per-family accuracy (~85-88%) in atomic M4 evaluations
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        seed: int = 2026,
        base_atomic_accuracy: float = 0.86,
        holistic_base_accuracy: float = 0.88,
        self_preference_bias: float = 0.12,
        verbosity_bias: float = 0.10,
        position_bias_rate: float = 0.04,
    ) -> None:
        self._spec = spec
        self._seed = seed
        self._base_atomic_accuracy = base_atomic_accuracy
        self._holistic_base_accuracy = holistic_base_accuracy
        self._self_preference_bias = self_preference_bias
        self._verbosity_bias = verbosity_bias
        self._position_bias_rate = position_bias_rate
        self.call_count = 0

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    async def complete(self, request: LlmRequest) -> LlmResponse:
        self.call_count += 1
        meta = request.metadata
        mode = str(meta.get("mode", "m4_atomic"))
        case_id = str(meta.get("case_id", "unknown"))
        criterion_id = str(meta.get("criterion_id", "holistic_b0"))
        order = str(meta.get("order", "SINGLE"))
        gen_family = str(meta.get("generator_family", ""))
        case_meta = meta.get("case_metadata", {})
        if not isinstance(case_meta, dict):
            case_meta = {}

        gold_label = bool(meta.get("human_label", True))
        same_family = gen_family == self._spec.family.value
        is_verbose_trap = bool(case_meta.get("verbose_fluent_wrong", False))
        has_det_failure = bool(case_meta.get("has_deterministic_defect", False))
        is_ambiguous = bool(case_meta.get("ambiguous_borderline", False))
        criterion_truths = case_meta.get("criterion_truths", {})

        u_main = _deterministic_unit_float(
            str(self._seed),
            self._spec.family.value,
            self._spec.model_id,
            mode,
            case_id,
            criterion_id,
        )
        u_pos = _deterministic_unit_float(
            str(self._seed),
            "pos",
            self._spec.family.value,
            case_id,
            criterion_id,
        )

        if mode == "b0_holistic":
            # Holistic single-judge model: misses deterministic defects frequently,
            # exhibits self-preference bias and verbosity bias, and is overconfident.
            p_correct = self._holistic_base_accuracy
            if not gold_label and same_family:
                p_correct -= self._self_preference_bias
            if not gold_label and is_verbose_trap:
                p_correct -= self._verbosity_bias
            if not gold_label and has_det_failure:
                p_correct -= 0.12
            if is_ambiguous:
                p_correct -= 0.12
            p_correct = max(0.10, min(0.96, p_correct))
            verdict = gold_label if u_main < p_correct else (not gold_label)
            # Single holistic judges are notoriously overconfident (poor ECE)
            confidence = 0.88 + 0.10 * _deterministic_unit_float(
                "conf",
                case_id,
                self._spec.model_id,
            )
            rationale = (
                f"Holistic B0 assessment ({self._spec.model_id}): "
                f"{'PASS' if verdict else 'FAIL'}"
            )
            return LlmResponse(
                model=self._spec,
                content=json.dumps({"pass": verdict, "confidence": round(confidence, 4)}),
                parsed_pass=verdict,
                confidence=min(0.99, confidence),
                rationale=rationale,
                prompt_tokens=180,
                completion_tokens=42,
                latency_ms=1.2,
            )

        # Atomic criterion judgment under M4:
        if isinstance(criterion_truths, dict) and criterion_id in criterion_truths:
            true_crit = bool(criterion_truths[criterion_id])
        else:
            true_crit = gold_label

        p_crit_correct = self._base_atomic_accuracy
        if is_ambiguous:
            p_crit_correct -= 0.16
        if same_family and not true_crit:
            p_crit_correct -= self._self_preference_bias

        p_crit_correct = max(0.15, min(0.97, p_crit_correct))
        base_verdict = true_crit if u_main < p_crit_correct else (not true_crit)

        # Position-order bias flips BA relative to AB on a controlled subset of ambiguous cases
        pos_threshold = self._position_bias_rate * (2.5 if is_ambiguous else 0.35)
        verdict = (not base_verdict) if (order == "BA" and u_pos < pos_threshold) else base_verdict

        confidence = 0.72 + 0.22 * p_crit_correct
        if is_ambiguous:
            confidence -= 0.18
        confidence = max(0.51, min(0.98, confidence))
        rationale = (
            f"Atomic check '{criterion_id}' by {self._spec.family.value} "
            f"(order={order}): {'PASS' if verdict else 'FAIL'}"
        )
        return LlmResponse(
            model=self._spec,
            content=json.dumps(
                {
                    "pass": verdict,
                    "confidence": round(confidence, 4),
                    "rationale": rationale,
                },
            ),
            parsed_pass=verdict,
            confidence=confidence,
            rationale=rationale,
            prompt_tokens=120,
            completion_tokens=28,
            latency_ms=0.8,
        )
