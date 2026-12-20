"""Statistical metrics, McNemar's test, and deterministic paired bootstrap."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from eval05.core.errors import StatsError


class McNemarResult(BaseModel):
    """Result of paired McNemar's test comparing baseline B0 against candidate M4."""

    model_config = ConfigDict(frozen=True)

    n_both_correct: int = Field(ge=0)
    n_b0_only_correct: int = Field(ge=0)
    n_m4_only_correct: int = Field(ge=0)
    n_both_wrong: int = Field(ge=0)
    chi2_statistic: float = Field(ge=0.0)
    chi2_p_value: float = Field(ge=0.0, le=1.0)
    exact_p_value: float = Field(ge=0.0, le=1.0)
    p_value: float = Field(ge=0.0, le=1.0)
    method: str


class BootstrapResult(BaseModel):
    """Result of paired bootstrap confidence interval on Delta Accuracy."""

    model_config = ConfigDict(frozen=True)

    n_resamples: int = Field(ge=1)
    seed: int
    observed_delta: float
    mean_delta: float
    std_error: float = Field(ge=0.0)
    ci_low: float
    ci_high: float
    alpha: float = Field(gt=0.0, lt=1.0)


def _to_bool_array(values: Sequence[bool], name: str) -> NDArray[np.bool_]:
    if len(values) == 0:
        msg = f"{name} must be non-empty"
        raise StatsError(msg)
    return np.asarray([bool(v) for v in values], dtype=np.bool_)


def accuracy(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Compute binary classification accuracy."""
    t = _to_bool_array(y_true, "y_true")
    p = _to_bool_array(y_pred, "y_pred")
    if t.shape != p.shape:
        msg = f"Length mismatch: y_true ({len(t)}) != y_pred ({len(p)})"
        raise StatsError(msg)
    return float(np.mean(t == p))


def cohens_kappa(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Compute Cohen's kappa agreement coefficient between human gold and evaluator labels."""
    t = _to_bool_array(y_true, "y_true")
    p = _to_bool_array(y_pred, "y_pred")
    if t.shape != p.shape:
        msg = f"Length mismatch: y_true ({len(t)}) != y_pred ({len(p)})"
        raise StatsError(msg)

    n = float(len(t))
    tp = float(np.sum(t & p))
    tn = float(np.sum((~t) & (~p)))
    fp = float(np.sum((~t) & p))
    fn = float(np.sum(t & (~p)))

    p_o = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    p_e = p_yes + p_no

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return float((p_o - p_e) / (1.0 - p_e))


def expected_calibration_error(
    y_true: Sequence[bool],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    if n_bins < 1:
        msg = f"n_bins must be >= 1, got {n_bins}"
        raise StatsError(msg)

    t = _to_bool_array(y_true, "y_true").astype(np.float64)
    if len(y_prob) != len(t):
        msg = f"Length mismatch: y_true ({len(t)}) != y_prob ({len(y_prob)})"
        raise StatsError(msg)

    probs = np.asarray(y_prob, dtype=np.float64)
    if np.any(np.isnan(probs)) or np.any(probs < 0.0) or np.any(probs > 1.0):
        msg = "y_prob values must all lie within [0.0, 1.0]"
        raise StatsError(msg)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = float(len(t))
    ece = 0.0

    for idx in range(n_bins):
        low = float(bin_edges[idx])
        high = float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(t[mask]))
        bin_conf = float(np.mean(probs[mask]))
        ece += (count / n_total) * abs(bin_acc - bin_conf)

    return float(ece)


def mcnemar_test(
    b0_correct: Sequence[bool],
    m4_correct: Sequence[bool],
    exact_threshold: int = 25,
) -> McNemarResult:
    """Compute exact binomial and Edwards continuity-corrected McNemar's test.

    Uses exact two-sided binomial p-value when discordant count (b + c) <= exact_threshold,
    and continuity-corrected chi-squared p-value otherwise (always returning both).
    """
    b0 = _to_bool_array(b0_correct, "b0_correct")
    m4 = _to_bool_array(m4_correct, "m4_correct")
    if b0.shape != m4.shape:
        msg = f"Length mismatch: b0_correct ({len(b0)}) != m4_correct ({len(m4)})"
        raise StatsError(msg)

    n_both_correct = int(np.sum(b0 & m4))
    b = int(np.sum(b0 & (~m4)))  # B0 correct, M4 wrong
    c = int(np.sum((~b0) & m4))  # B0 wrong, M4 correct
    n_both_wrong = int(np.sum((~b0) & (~m4)))
    discordant = b + c

    if discordant == 0:
        return McNemarResult(
            n_both_correct=n_both_correct,
            n_b0_only_correct=0,
            n_m4_only_correct=0,
            n_both_wrong=n_both_wrong,
            chi2_statistic=0.0,
            chi2_p_value=1.0,
            exact_p_value=1.0,
            p_value=1.0,
            method="exact_binomial",
        )

    # Edwards continuity-corrected McNemar statistic: (max(0, |b - c| - 1))^2 / (b + c)
    num = max(0.0, abs(b - c) - 1.0)
    chi2_stat = float((num * num) / discordant)
    chi2_p = float(scipy_stats.chi2.sf(chi2_stat, df=1))

    # Exact two-sided binomial test under H0: p = 0.5
    k = min(b, c)
    exact_p = min(1.0, float(2.0 * scipy_stats.binom.cdf(k, discordant, 0.5)))

    if discordant <= exact_threshold:
        p_value = exact_p
        method = "exact_binomial"
    else:
        p_value = chi2_p
        method = "continuity_corrected_chi2"

    return McNemarResult(
        n_both_correct=n_both_correct,
        n_b0_only_correct=b,
        n_m4_only_correct=c,
        n_both_wrong=n_both_wrong,
        chi2_statistic=chi2_stat,
        chi2_p_value=chi2_p,
        exact_p_value=exact_p,
        p_value=p_value,
        method=method,
    )


def paired_bootstrap_delta_accuracy(
    b0_correct: Sequence[bool],
    m4_correct: Sequence[bool],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    """Compute deterministic paired bootstrap CI on Delta Acc = Acc(M4) - Acc(B0)."""
    if n_resamples < 1:
        msg = f"n_resamples must be >= 1, got {n_resamples}"
        raise StatsError(msg)
    if not (0.0 < alpha < 1.0):
        msg = f"alpha must lie in (0, 1), got {alpha}"
        raise StatsError(msg)

    b0 = _to_bool_array(b0_correct, "b0_correct").astype(np.int8)
    m4 = _to_bool_array(m4_correct, "m4_correct").astype(np.int8)
    if b0.shape != m4.shape:
        msg = f"Length mismatch: b0_correct ({len(b0)}) != m4_correct ({len(m4)})"
        raise StatsError(msg)

    # Paired per-case accuracy delta in {-1, 0, +1}
    paired_diff = (m4 - b0).astype(np.float64)
    n = len(paired_diff)
    observed_delta = float(np.mean(paired_diff))

    rng = np.random.Generator(np.random.PCG64(seed))
    deltas = np.empty(n_resamples, dtype=np.float64)

    # Chunk resamples so peak memory stays small even for large N
    chunk_size = 1_000
    offset = 0
    while offset < n_resamples:
        batch = min(chunk_size, n_resamples - offset)
        indices = rng.integers(0, n, size=(batch, n), dtype=np.int64)
        deltas[offset : offset + batch] = np.mean(paired_diff[indices], axis=1)
        offset += batch

    ci_low, ci_high = np.quantile(deltas, [alpha / 2.0, 1.0 - alpha / 2.0])
    return BootstrapResult(
        n_resamples=n_resamples,
        seed=seed,
        observed_delta=observed_delta,
        mean_delta=float(np.mean(deltas)),
        std_error=float(np.std(deltas, ddof=1)) if n_resamples > 1 else 0.0,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        alpha=alpha,
    )
