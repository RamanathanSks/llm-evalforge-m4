"""Abstract async interfaces for graders and provider-agnostic LLM adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from eval05.core.models import (
    AtomicVerdict,
    DeterministicCheckResult,
    EvalContext,
    LlmRequest,
    LlmResponse,
    ModelFamily,
    ModelSpec,
)


class GraderOutput(BaseModel):
    """Structured output returned by any Grader implementation."""

    model_config = ConfigDict(frozen=True)

    grader_name: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    deterministic_results: tuple[DeterministicCheckResult, ...] = Field(default_factory=tuple)
    atomic_verdicts: tuple[AtomicVerdict, ...] = Field(default_factory=tuple)
    jury_families_used: tuple[ModelFamily, ...] = Field(default_factory=tuple)
    excluded_families: tuple[ModelFamily, ...] = Field(default_factory=tuple)
    position_flip_count: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)


class Grader(ABC):
    """Provider- and stage-agnostic asynchronous grader interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this grader."""

    @abstractmethod
    async def grade(self, ctx: EvalContext) -> GraderOutput:
        """Evaluate a case under the given rubric and context."""


class LlmProvider(ABC):
    """Provider-agnostic asynchronous LLM adapter interface."""

    @property
    @abstractmethod
    def spec(self) -> ModelSpec:
        """Immutable model specification for this provider instance."""

    @abstractmethod
    async def complete(self, request: LlmRequest) -> LlmResponse:
        """Execute a completion request and return a canonical LlmResponse."""
