"""Unit tests proving exact math for eval05.stats (McNemar, kappa, ECE, bootstrap, Platt)."""

from __future__ import annotations

from pathlib import Path

import pytest
from scipy import stats as scipy_stats

from eval05.core import CalibrationError, CalibrationFeatures, EscalationReason
from eval05.stats import (
    AblationGateConfig,
    PlattCalibrator,
    cohens_kappa,
    evaluate_escalation_policy,
    expected_calibration_error,
    mcnemar_test,
    paired_bootstrap_delta_accuracy,
    run_ablation_proof,
)


def test_mcnemar_exact_binomial_small_discordant() -> None:
    # 80 both right, 2 B0-only right (b=2), 15 M4-only right (c=15), 3 both wrong
    b0 = [True] * 80 + [True] * 2 + [False] * 15 + [False] * 3
    m4 = [True] * 80 + [False] * 2 + [True] * 15 + [False] * 3

    res = mcnemar_test(b0, m4)
    assert res.n_both_correct == 80
    assert res.n_b0_only_correct == 2
    assert res.n_m4_only_correct == 15
    assert res.n_both_wrong == 3
    assert res.method == "exact_binomial"

    expected_exact = float(2.0 * scipy_stats.binom.cdf(2, 17, 0.5))
    expected_chi2 = ((abs(2 - 15) - 1) ** 2) / 17.0
    assert res.exact_p_value == pytest.approx(expected_exact, rel=1e-9)
    assert res.p_value == pytest.approx(expected_exact, rel=1e-9)
    assert res.chi2_statistic == pytest.approx(expected_chi2, rel=1e-9)
    assert res.p_value < 0.01


def test_mcnemar_continuity_corrected_large_discordant() -> None:
    # b=10, c=45 => discordant=55 > 25 => continuity-corrected chi-squared
    b0 = [True] * 200 + [True] * 10 + [False] * 45 + [False] * 45
    m4 = [True] * 200 + [False] * 10 + [True] * 45 + [False] * 45

    res = mcnemar_test(b0, m4)
    expected_chi2 = ((abs(10 - 45) - 1) ** 2) / 55.0
    expected_p = float(scipy_stats.chi2.sf(expected_chi2, df=1))
    assert res.method == "continuity_corrected_chi2"
    assert res.chi2_statistic == pytest.approx(expected_chi2, rel=1e-9)
    assert res.chi2_p_value == pytest.approx(expected_p, rel=1e-9)
    assert res.p_value == pytest.approx(expected_p, rel=1e-9)
    assert res.p_value < 1e-5


def test_mcnemar_zero_discordant() -> None:
    seq = [True, False, True, True]
    res = mcnemar_test(seq, seq)
    assert res.n_b0_only_correct == 0
    assert res.n_m4_only_correct == 0
    assert res.p_value == 1.0
    assert res.chi2_statistic == 0.0


def test_cohens_kappa_known_values() -> None:
    # Perfect agreement
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(
        1.0,
    )
    # Complete disagreement on balanced set => kappa = -1.0
    assert cohens_kappa([True, True, False, False], [False, False, True, True]) == pytest.approx(
        -1.0,
    )
    # Textbook 2x2 table: tp=40, fn=10, fp=10, tn=40 => p_o=0.80, p_e=0.50 => kappa=0.60
    y_true = [True] * 50 + [False] * 50
    y_pred = [True] * 40 + [False] * 10 + [True] * 10 + [False] * 40
    assert cohens_kappa(y_true, y_pred) == pytest.approx(0.60, rel=1e-9)

    # Degenerate all-True identical => 1.0
    assert cohens_kappa([True, True, True], [True, True, True]) == 1.0


def test_expected_calibration_error_known_values() -> None:
    # Perfectly calibrated: bin [0.8, 0.9) has 8/10 true at prob 0.8 -> |0.8 - 0.8| = 0
    y_true = [True] * 8 + [False] * 2
    y_prob = [0.8] * 10
    assert expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    # Maximally miscalibrated: all False predicted at 1.0 => ECE = 1.0
    assert expected_calibration_error([False, False], [1.0, 1.0], n_bins=10) == pytest.approx(1.0)

    # Two bins: 4 items at 0.25 (acc=0.50 -> err=0.25), 6 items at 0.85 (acc=0.50 -> err=0.35)
    # Weighted ECE = 0.4 * 0.25 + 0.6 * 0.35 = 0.10 + 0.21 = 0.31
    y_t = [True, True, False, False, True, True, True, False, False, False]
    y_p = [0.25] * 4 + [0.85] * 6
    assert expected_calibration_error(y_t, y_p, n_bins=10) == pytest.approx(0.31, rel=1e-9)


def test_paired_bootstrap_deterministic_and_accurate() -> None:
    # 500 paired cases: B0 acc = 0.78, M4 acc = 0.90 (delta = +0.12)
    b0 = [True] * 380 + [True] * 10 + [False] * 70 + [False] * 40
    m4 = [True] * 380 + [False] * 10 + [True] * 70 + [False] * 40

    r1 = paired_bootstrap_delta_accuracy(b0, m4, n_resamples=10_000, seed=1234)
    r2 = paired_bootstrap_delta_accuracy(b0, m4, n_resamples=10_000, seed=1234)

    assert r1 == r2
    assert r1.observed_delta == pytest.approx(0.12, abs=1e-12)
    assert r1.ci_low < r1.observed_delta < r1.ci_high
    assert r1.ci_low > 0.08


def test_platt_calibrator_fit_save_load_and_escalation(tmp_path: Path) -> None:
    pos = CalibrationFeatures(
        det_pass_ratio=1.0,
        jury_weighted_pass_rate=0.95,
        jury_agreement=0.95,
        required_criteria_pass=1.0,
        position_consistency_rate=1.0,
        citation_coverage_ratio=1.0,
    )
    neg = CalibrationFeatures(
        det_pass_ratio=0.5,
        jury_weighted_pass_rate=0.10,
        jury_agreement=0.90,
        required_criteria_pass=0.0,
        position_consistency_rate=0.60,
        citation_coverage_ratio=0.20,
    )

    feats = [pos] * 40 + [neg] * 40
    labels = [True] * 40 + [False] * 40

    cal = PlattCalibrator.fit(feats, labels)
    p_pos = cal.predict_proba(pos)
    p_neg = cal.predict_proba(neg)
    assert p_pos > 0.90
    assert p_neg < 0.10

    weights_path = tmp_path / "weights.json"
    cal.save(weights_path)
    loaded = PlattCalibrator.load(weights_path)
    assert loaded.weights_sha == cal.weights_sha
    assert loaded.predict_proba(pos) == pytest.approx(p_pos, abs=1e-9)

    # Single-class fit raises CalibrationError
    with pytest.raises(CalibrationError, match="both PASS"):
        PlattCalibrator.fit([pos, pos], [True, True])

    # Escalation policy triggers on +/-0.10 band, split jury, and position flips
    esc_band = evaluate_escalation_policy(0.55, jury_pass_votes=3, jury_total_votes=3)
    assert esc_band.needs_human_review is True
    assert EscalationReason.UNCERTAIN_CALIBRATION_BAND in esc_band.reasons

    esc_split = evaluate_escalation_policy(0.85, jury_pass_votes=2, jury_total_votes=4)
    assert esc_split.needs_human_review is True
    assert EscalationReason.SPLIT_JURY_VOTE in esc_split.reasons

    esc_flip = evaluate_escalation_policy(
        0.90,
        jury_pass_votes=3,
        jury_total_votes=3,
        position_flip_count=1,
    )
    assert esc_flip.needs_human_review is True
    assert EscalationReason.POSITION_SWAP_FLIP in esc_flip.reasons

    esc_clean = evaluate_escalation_policy(0.92, jury_pass_votes=3, jury_total_votes=3)
    assert esc_clean.needs_human_review is False


def test_ablation_proof_gate_pass_and_fail() -> None:
    gold = [True] * 250 + [False] * 250
    # B0 gets 390/500 = 0.78; M4 gets 455/500 = 0.91 (+13%)
    b0_pred = [True] * 195 + [False] * 55 + [False] * 195 + [True] * 55
    m4_pred = [True] * 230 + [False] * 20 + [False] * 225 + [True] * 25

    passing = run_ablation_proof(gold, b0_pred, m4_pred, config=AblationGateConfig(seed=7))
    assert passing.gate_passed is True
    assert passing.delta_accuracy == pytest.approx(0.13, abs=1e-9)
    assert passing.bootstrap.ci_low >= 0.05
    assert passing.mcnemar.p_value < 0.01
    assert passing.m4_kappa > passing.b0_kappa

    # Small +2% improvement must fail the >= +5% CI gate
    m4_weak = [True] * 200 + [False] * 50 + [False] * 200 + [True] * 50
    failing = run_ablation_proof(gold, b0_pred, m4_weak, config=AblationGateConfig(seed=7))
    assert failing.gate_passed is False
    assert len(failing.failure_reasons) >= 2
