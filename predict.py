"""Prediction helper that loads the saved water quality pipeline and scores inputs."""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_water_quality_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"

FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]


class InputValidationError(ValueError):
    """Raised when incoming prediction data is missing, non-numeric, or out of range."""


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained Scikit-learn pipeline from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. Run src/train_model.py first."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_metrics() -> dict[str, Any]:
    """Load and cache the saved model evaluation metrics and dataset summary."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics file not found at {METRICS_PATH}. Run src/train_model.py first."
        )
    with open(METRICS_PATH, encoding="utf-8") as fp:
        return json.load(fp)


def validate_features(raw_input: dict[str, Any]) -> dict[str, float]:
    """Validate and convert the 9 water quality inputs into finite floats."""
    if not isinstance(raw_input, dict):
        raise InputValidationError("Request body must be a JSON object.")

    cleaned: dict[str, float] = {}
    for col in FEATURE_COLUMNS:
        if col not in raw_input or raw_input[col] in (None, ""):
            raise InputValidationError(f"Missing required measurement: '{col}'.")

        try:
            value = float(raw_input[col])
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"'{col}' must be a valid number.") from exc

        if not math.isfinite(value):
            raise InputValidationError(f"'{col}' must be a finite number.")

        if col == "ph" and not (0.0 <= value <= 14.0):
            raise InputValidationError("'ph' must be between 0 and 14.")

        if col != "ph" and value < 0.0:
            raise InputValidationError(f"'{col}' cannot be negative.")

        cleaned[col] = value

    return cleaned


def predict_water_quality(raw_input: dict[str, Any]) -> dict[str, Any]:
    """Run potability prediction on validated water measurements."""
    cleaned = validate_features(raw_input)
    model = load_model()
    metrics = load_metrics()

    sample_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(sample_df)[0])
    probabilities = model.predict_proba(sample_df)[0]

    prob_non_potable = round(float(probabilities[0]) * 100, 2)
    prob_potable = round(float(probabilities[1]) * 100, 2)

    return {
        "prediction": prediction,
        "label": "Potable" if prediction == 1 else "Non-Potable",
        "confidence_non_potable": prob_non_potable,
        "confidence_potable": prob_potable,
        "best_model": metrics.get("best_model", "Random Forest"),
        "inputs": cleaned,
        "disclaimer": (
            "Screening estimate only. Model predictions cannot replace certified "
            "laboratory water testing for drinking safety."
        ),
    }
