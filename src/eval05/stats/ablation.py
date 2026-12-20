"""Statistical proof gate (`eval05 ablate`) comparing baseline B0 against M4 cascade."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from eval05.core.errors import StatsError
from eval05.stats.metrics import (
    BootstrapResult,
    McNemarResult,
    accuracy,
    cohens_kappa,
    expected_calibration_error,
    mcnemar_test,
    paired_bootstrap_delta_accuracy,
)


class AblationGateConfig(BaseModel):
    """Non-negotiable CI thresholds for proving M4 beats B0 by >= +5.0% accuracy."""

    model_config = ConfigDict(frozen=True)

    min_delta_accuracy: float = Field(default=0.05, ge=0.0)
    min_ci_low: float = Field(default=0.05)
    max_p_value: float = Field(default=0.01, gt=0.0, lt=1.0)
    n_resamples: int = Field(default=10_000, ge=100)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    seed: int = 42
    ece_bins: int = Field(default=10, ge=1)


class AblationReport(BaseModel):
    """Complete statistical proof report comparing baseline B0 vs full M4 cascade."""

    model_config = ConfigDict(frozen=True)

    n_cases: int = Field(ge=1)
    b0_accuracy: float = Field(ge=0.0, le=1.0)
    m4_accuracy: float = Field(ge=0.0, le=1.0)
    delta_accuracy: float
    b0_kappa: float
    m4_kappa: float
    b0_ece: float = Field(ge=0.0, le=1.0)
    m4_ece: float = Field(ge=0.0, le=1.0)
    mcnemar: McNemarResult
    bootstrap: BootstrapResult
    gate_config: AblationGateConfig
    gate_passed: bool
    failure_reasons: tuple[str, ...] = Field(default_factory=tuple)


def run_ablation_proof(
    human_labels: Sequence[bool],
    b0_predictions: Sequence[bool],
    m4_predictions: Sequence[bool],
    b0_probabilities: Sequence[float] | None = None,
    m4_probabilities: Sequence[float] | None = None,
    config: AblationGateConfig | None = None,
) -> AblationReport:
    """Verify whether M4 outperforms B0 on paired cases against human ground truth."""
    cfg = config or AblationGateConfig()
    n = len(human_labels)
    if n == 0:
        msg = "Cannot run ablation proof on empty evaluation set"
        raise StatsError(msg)
    if len(b0_predictions) != n or len(m4_predictions) != n:
        msg = (
            f"Paired prediction length mismatch: human={n}, "
            f"b0={len(b0_predictions)}, m4={len(m4_predictions)}"
        )
        raise StatsError(msg)

    b0_probs = (
        list(b0_probabilities)
        if b0_probabilities is not None
        else [1.0 if p else 0.0 for p in b0_predictions]
    )
    m4_probs = (
        list(m4_probabilities)
        if m4_probabilities is not None
        else [1.0 if p else 0.0 for p in m4_predictions]
    )

    b0_correct = [pred == gold for pred, gold in zip(b0_predictions, human_labels, strict=True)]
    m4_correct = [pred == gold for pred, gold in zip(m4_predictions, human_labels, strict=True)]

    b0_acc = accuracy(human_labels, b0_predictions)
    m4_acc = accuracy(human_labels, m4_predictions)
    delta_acc = m4_acc - b0_acc

    b0_k = cohens_kappa(human_labels, b0_predictions)
    m4_k = cohens_kappa(human_labels, m4_predictions)

    b0_ece_val = expected_calibration_error(human_labels, b0_probs, n_bins=cfg.ece_bins)
    m4_ece_val = expected_calibration_error(human_labels, m4_probs, n_bins=cfg.ece_bins)

    mc = mcnemar_test(b0_correct, m4_correct)
    boot = paired_bootstrap_delta_accuracy(
        b0_correct,
        m4_correct,
        n_resamples=cfg.n_resamples,
        alpha=cfg.alpha,
        seed=cfg.seed,
    )

    failures: list[str] = []
    if delta_acc < cfg.min_delta_accuracy:
        failures.append(
            f"Delta Acc {delta_acc:+.4f} < required {cfg.min_delta_accuracy:+.4f}",
        )
    if boot.ci_low < cfg.min_ci_low:
        failures.append(
            f"Bootstrap 95% CI low {boot.ci_low:+.4f} < required {cfg.min_ci_low:+.4f}",
        )
    if mc.p_value >= cfg.max_p_value:
        failures.append(
            f"McNemar p-value {mc.p_value:.6g} >= required {cfg.max_p_value}",
        )

    return AblationReport(
        n_cases=n,
        b0_accuracy=b0_acc,
        m4_accuracy=m4_acc,
        delta_accuracy=delta_acc,
        b0_kappa=b0_k,
        m4_kappa=m4_k,
        b0_ece=b0_ece_val,
        m4_ece=m4_ece_val,
        mcnemar=mc,
        bootstrap=boot,
        gate_config=cfg,
        gate_passed=len(failures) == 0,
        failure_reasons=tuple(failures),
    )
