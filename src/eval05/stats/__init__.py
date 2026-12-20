"""Statistical proof gate, metrics, and Stage 3D Platt calibration."""

from eval05.stats.ablation import AblationGateConfig, AblationReport, run_ablation_proof
from eval05.stats.calibration import (
    FEATURE_NAMES,
    CalibrationWeights,
    PlattCalibrator,
    evaluate_escalation_policy,
)
from eval05.stats.metrics import (
    BootstrapResult,
    McNemarResult,
    accuracy,
    cohens_kappa,
    expected_calibration_error,
    mcnemar_test,
    paired_bootstrap_delta_accuracy,
)

__all__ = [
    "FEATURE_NAMES",
    "AblationGateConfig",
    "AblationReport",
    "BootstrapResult",
    "CalibrationWeights",
    "McNemarResult",
    "PlattCalibrator",
    "accuracy",
    "cohens_kappa",
    "evaluate_escalation_policy",
    "expected_calibration_error",
    "mcnemar_test",
    "paired_bootstrap_delta_accuracy",
    "run_ablation_proof",
]
