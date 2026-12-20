"""Typed domain error hierarchy for eval05."""

from __future__ import annotations


class Eval05Error(Exception):
    """Base error for all eval05 library failures."""


class ConfigError(Eval05Error):
    """Invalid configuration, rubric YAML, or pipeline specification."""


class ManifestError(Eval05Error):
    """RunManifest validation or integrity check failure."""


class CacheError(Eval05Error):
    """Content-addressed cache read/write/serialization failure."""


class GraderError(Eval05Error):
    """Base error for grading stage failures."""


class LineageViolationError(GraderError):
    """Raised when a judge violates generator family lineage isolation."""


class InsufficientDisjointFamiliesError(GraderError):
    """Raised when fewer than the required disjoint judge families remain after exclusion."""


class SandboxError(GraderError):
    """Raised when Wasmtime sandbox compilation or execution fails unexpectedly."""


class ProviderError(Eval05Error):
    """Raised when an LLM provider call fails."""


class CalibrationError(Eval05Error):
    """Raised when Platt/logistic calibration fitting or inference fails."""


class StatsError(Eval05Error):
    """Raised when statistical test or bootstrap inputs are invalid."""


class StoreError(Eval05Error):
    """Raised when DuckDB / Parquet persistence or diffing fails."""
