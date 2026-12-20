"""Stage 3B YAML atomic rubric, jury roster, and pipeline configuration loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval05.core.errors import ConfigError
from eval05.core.models import AtomicRubric, ModelSpec


class JuryConfig(BaseModel):
    """Versioned YAML configuration defining the candidate judge pool."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    min_disjoint_families: int = Field(default=3, ge=1)
    swap_debiasing: bool = True
    judges: tuple[ModelSpec, ...] = Field(min_length=1)


class PipelineConfig(BaseModel):
    """End-to-end YAML configuration for a grading pipeline run."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    mode: Literal["m4_cascade", "b0_single_judge"] = "m4_cascade"
    rubric_path: str = Field(min_length=1)
    jury_path: str = Field(min_length=1)
    deterministic_short_circuit: bool = True
    swap_debiasing: bool = True
    enforce_lineage_isolation: bool = True
    min_disjoint_families: int = Field(default=3, ge=1)
    uncertainty_band: float = Field(default=0.10, ge=0.0, le=0.50)
    max_concurrency: int = Field(default=16, ge=1)
    rate_limit_per_second: float = Field(default=50.0, gt=0.0)


def _load_yaml_dict(path: str | Path, label: str) -> dict[str, Any]:
    src = Path(path)
    if not src.exists():
        msg = f"{label} YAML file not found: {src}"
        raise ConfigError(msg)
    try:
        raw = yaml.safe_load(src.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        msg = f"Malformed YAML in {label} ({src}): {exc}"
        raise ConfigError(msg) from exc
    if not isinstance(raw, dict):
        msg = f"{label} YAML ({src}) must be a mapping at top level"
        raise ConfigError(msg)
    return raw


def load_rubric_yaml(path: str | Path) -> AtomicRubric:
    """Load and strictly validate a versioned YAML AtomicRubric."""
    raw = _load_yaml_dict(path, "rubric")
    try:
        return AtomicRubric.model_validate(raw)
    except ValidationError as exc:
        msg = f"Invalid AtomicRubric schema in {path}: {exc}"
        raise ConfigError(msg) from exc


def load_jury_config_yaml(path: str | Path) -> JuryConfig:
    """Load and validate a YAML JuryConfig."""
    raw = _load_yaml_dict(path, "jury config")
    try:
        return JuryConfig.model_validate(raw)
    except ValidationError as exc:
        msg = f"Invalid JuryConfig schema in {path}: {exc}"
        raise ConfigError(msg) from exc


def load_pipeline_config_yaml(path: str | Path) -> PipelineConfig:
    """Load and validate a YAML PipelineConfig."""
    raw = _load_yaml_dict(path, "pipeline config")
    try:
        return PipelineConfig.model_validate(raw)
    except ValidationError as exc:
        msg = f"Invalid PipelineConfig schema in {path}: {exc}"
        raise ConfigError(msg) from exc
