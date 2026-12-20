"""Stage 3D Platt/logistic regression probability calibration and human escalation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.linear_model import LogisticRegression

from eval05.core.errors import CalibrationError
from eval05.core.hashing import hash_canonical_json
from eval05.core.models import (
    CalibrationFeatures,
    EscalationReason,
    EscalationStatus,
)

FEATURE_NAMES: tuple[str, ...] = (
    "det_pass_ratio",
    "jury_weighted_pass_rate",
    "jury_agreement",
    "required_criteria_pass",
    "position_consistency_rate",
    "citation_coverage_ratio",
)


class CalibrationWeights(BaseModel):
    """Serializable, BLAKE3-hashed logistic calibration weights for RunManifest locking."""

    model_config = ConfigDict(frozen=True)

    feature_names: tuple[str, ...] = FEATURE_NAMES
    coefficients: tuple[float, ...]
    intercept: float
    c_regularization: float = Field(default=1.0, gt=0.0)
    trained_samples: int = Field(ge=1)
    weights_sha: str = ""

    @model_validator(mode="after")
    def validate_and_hash(self) -> CalibrationWeights:
        if len(self.coefficients) != len(self.feature_names):
            msg = (
                f"Expected {len(self.feature_names)} coefficients, "
                f"got {len(self.coefficients)}"
            )
            raise ValueError(msg)
        payload = {
            "feature_names": list(self.feature_names),
            "coefficients": [round(c, 12) for c in self.coefficients],
            "intercept": round(self.intercept, 12),
            "c_regularization": round(self.c_regularization, 12),
            "trained_samples": self.trained_samples,
        }
        expected = hash_canonical_json(payload)
        if not self.weights_sha:
            object.__setattr__(self, "weights_sha", expected)
        elif self.weights_sha != expected:
            msg = (
                f"CalibrationWeights integrity mismatch: {self.weights_sha} != {expected}"
            )
            raise ValueError(msg)
        return self


class PlattCalibrator:
    """Logistic/Platt probability calibrator backed by scikit-learn LogisticRegression."""

    def __init__(self, weights: CalibrationWeights | None = None) -> None:
        self._weights = weights

    @property
    def weights(self) -> CalibrationWeights:
        if self._weights is None:
            msg = "PlattCalibrator has not been fitted or loaded with weights"
            raise CalibrationError(msg)
        return self._weights

    @property
    def weights_sha(self) -> str:
        if self._weights is None:
            return "uncalibrated"
        return self._weights.weights_sha

    @classmethod
    def fit(
        cls,
        features: Sequence[CalibrationFeatures],
        labels: Sequence[bool],
        c_regularization: float = 1.0,
    ) -> PlattCalibrator:
        """Fit L2-regularized logistic calibration model against human ground-truth labels."""
        if len(features) == 0 or len(features) != len(labels):
            msg = (
                f"Invalid calibration dataset: {len(features)} features vs "
                f"{len(labels)} labels"
            )
            raise CalibrationError(msg)

        y = np.asarray([1 if label else 0 for label in labels], dtype=np.int64)
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            msg = "Calibration labels must contain both PASS (True) and FAIL (False) examples"
            raise CalibrationError(msg)

        x = np.asarray([f.to_vector() for f in features], dtype=np.float64)
        model = LogisticRegression(
            alpha=1.0 / c_regularization,
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
        )
        model.fit(x, y)

        coef_list = tuple(float(v) for v in model.coef_[0])
        intercept = float(model.intercept_[0])
        weights = CalibrationWeights(
            coefficients=coef_list,
            intercept=intercept,
            c_regularization=c_regularization,
            trained_samples=len(features),
        )
        return cls(weights=weights)

    def predict_proba(self, features: CalibrationFeatures) -> float:
        """Compute calibrated PASS probability in [0.0, 1.0]."""
        w = self.weights
        x = np.asarray(features.to_vector(), dtype=np.float64)
        coef = np.asarray(w.coefficients, dtype=np.float64)
        logit = float(np.dot(x, coef) + w.intercept)
        # Numerically stable sigmoid
        if logit >= 0.0:
            z = float(np.exp(-logit))
            return 1.0 / (1.0 + z)
        z = float(np.exp(logit))
        return z / (1.0 + z)

    def predict_proba_batch(self, features: Sequence[CalibrationFeatures]) -> list[float]:
        """Compute calibrated PASS probabilities for a batch of feature vectors."""
        return [self.predict_proba(item) for item in features]

    def save(self, path: str | Path) -> Path:
        """Persist weights JSON with canonical BLAKE3 digest."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.weights.model_dump_json(indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> PlattCalibrator:
        """Load and integrity-verify saved calibration weights."""
        src = Path(path)
        if not src.exists():
            msg = f"Calibration weights file not found: {src}"
            raise CalibrationError(msg)
        try:
            weights = CalibrationWeights.model_validate_json(src.read_text(encoding="utf-8"))
        except ValueError as exc:
            msg = f"Failed to load calibration weights from {src}: {exc}"
            raise CalibrationError(msg) from exc
        return cls(weights=weights)


def evaluate_escalation_policy(
    calibrated_probability: float,
    jury_pass_votes: int,
    jury_total_votes: int,
    position_flip_count: int = 0,
    uncertainty_band: float = 0.10,
) -> EscalationStatus:
    """Route borderline calibrated probabilities or split/flipped juries to human review.

    Escalates when:
    - |calibrated_probability - 0.50| <= uncertainty_band (default [0.40, 0.60])
    - Jury votes are split (neither unanimous nor >= 2/3 supermajority)
    - Position-swap debiasing observed at least one inconsistent flip
    """
    reasons: list[EscalationReason] = []

    if abs(calibrated_probability - 0.50) <= uncertainty_band + 1e-12:
        reasons.append(EscalationReason.UNCERTAIN_CALIBRATION_BAND)

    if jury_total_votes > 0:
        majority_votes = max(jury_pass_votes, jury_total_votes - jury_pass_votes)
        if majority_votes / jury_total_votes < (2.0 / 3.0) - 1e-12:
            reasons.append(EscalationReason.SPLIT_JURY_VOTE)

    if position_flip_count > 0:
        reasons.append(EscalationReason.POSITION_SWAP_FLIP)

    return EscalationStatus(
        needs_human_review=len(reasons) > 0,
        reasons=tuple(reasons),
    )
