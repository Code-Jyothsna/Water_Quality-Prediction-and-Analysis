"""Train and evaluate water potability classification models without data leakage."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "water_potability.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_OUTPUT_PATH = MODELS_DIR / "best_water_quality_model.joblib"
METRICS_OUTPUT_PATH = MODELS_DIR / "model_metrics.json"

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
TARGET_COLUMN = "Potability"
RANDOM_STATE = 42


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the water quality CSV dataset and drop exact duplicate rows if any."""
    df = pd.read_csv(data_path)
    return df.drop_duplicates().reset_index(drop=True)


def build_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create Scikit-learn pipelines with median imputation inside each pipeline."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=8,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=14,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification metrics and confusion matrix on the held-out test set."""
    y_pred = pipeline.predict(x_test)
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),
    }


def extract_feature_importance(pipeline: Pipeline) -> dict[str, float]:
    """Extract normalized feature importance or absolute coefficient weights."""
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        raw_values = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        abs_coef = abs(classifier.coef_[0])
        total = float(abs_coef.sum()) or 1.0
        raw_values = abs_coef / total
    else:
        return {}

    pairs = sorted(
        zip(FEATURE_COLUMNS, raw_values),
        key=lambda item: item[1],
        reverse=True,
    )
    return {name: round(float(score), 4) for name, score in pairs}


def build_feature_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute per-feature summary stats and sample readings for the web interface."""
    stats = {}
    for col in FEATURE_COLUMNS:
        series = df[col].dropna()
        stats[col] = {
            "min": round(float(series.min()), 2),
            "median": round(float(series.median()), 2),
            "mean": round(float(series.mean()), 2),
            "max": round(float(series.max()), 2),
            "missing_count": int(df[col].isnull().sum()),
        }
    return stats


def train_and_save() -> dict:
    """Train all candidate pipelines, compare them, and persist the best model."""
    df = load_dataset()
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pipelines = build_pipelines()
    model_results = {}
    trained_pipelines = {}

    for name, pipeline in pipelines.items():
        pipeline.fit(x_train, y_train)
        trained_pipelines[name] = pipeline
        metrics = evaluate_model(pipeline, x_test, y_test)
        metrics["feature_importance"] = extract_feature_importance(pipeline)
        model_results[name] = metrics

    best_model_name = max(
        model_results,
        key=lambda name: (model_results[name]["f1_score"], model_results[name]["accuracy"]),
    )
    best_pipeline = trained_pipelines[best_model_name]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_OUTPUT_PATH)

    # Pick one real potable and one non-potable row (without NaNs) as UI test presets
    complete_rows = df.dropna(subset=FEATURE_COLUMNS)
    potable_sample = complete_rows[complete_rows[TARGET_COLUMN] == 1].iloc[0][FEATURE_COLUMNS].round(2).to_dict()
    non_potable_sample = complete_rows[complete_rows[TARGET_COLUMN] == 0].iloc[0][FEATURE_COLUMNS].round(2).to_dict()

    summary_payload = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "features_count": len(FEATURE_COLUMNS),
            "class_counts": {
                "non_potable_0": int((y == 0).sum()),
                "potable_1": int((y == 1).sum()),
            },
        },
        "feature_columns": FEATURE_COLUMNS,
        "feature_stats": build_feature_stats(df),
        "sample_presets": {
            "potable_sample": {k: float(v) for k, v in potable_sample.items()},
            "non_potable_sample": {k: float(v) for k, v in non_potable_sample.items()},
        },
        "best_model": best_model_name,
        "selection_metric": "f1_score",
        "models": model_results,
    }

    with open(METRICS_OUTPUT_PATH, "w", encoding="utf-8") as fp:
        json.dump(summary_payload, fp, indent=2)

    return summary_payload


if __name__ == "__main__":
    results = train_and_save()
    print(f"Best model selected: {results['best_model']}")
    for model_name, m in results["models"].items():
        print(
            f" - {model_name}: Accuracy={m['accuracy']:.4f}, "
            f"Precision={m['precision']:.4f}, Recall={m['recall']:.4f}, "
            f"F1={m['f1_score']:.4f}, CM={m['confusion_matrix']}"
        )
    print(f"Saved model to: {MODEL_OUTPUT_PATH}")
    print(f"Saved metrics to: {METRICS_OUTPUT_PATH}")
