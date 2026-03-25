from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import ARTIFACT_DIR, FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH, RANDOM_STATE, TARGET_COLUMN
from .data import load_or_create_dataset
from .preprocessing import build_preprocessor

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier

    XGBOOST_AVAILABLE = False


@dataclass
class ModelScore:
    model_name: str
    accuracy: float
    f1_macro: float


def _build_models() -> dict[str, object]:
    models: dict[str, object] = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "decision_tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=280, min_samples_leaf=2, random_state=RANDOM_STATE),
    }

    if XGBOOST_AVAILABLE:
        models["xgboost"] = XGBClassifier(
            n_estimators=260,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
        )
    else:
        models["gradient_boosting_fallback"] = HistGradientBoostingClassifier(random_state=RANDOM_STATE)

    return models


def _fit_and_score(model_name: str, model, x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )
    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_test)

    score = ModelScore(
        model_name=model_name,
        accuracy=float(accuracy_score(y_test, preds)),
        f1_macro=float(f1_score(y_test, preds, average="macro")),
    )

    report = classification_report(y_test, preds, output_dict=True)
    return pipeline, score, report


def train_and_save_model() -> dict:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_or_create_dataset()
    x = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    class_labels = sorted(y.unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(class_labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    y_encoded = y.map(label_to_id)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y_encoded,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )

    candidates = _build_models()
    scored_models = []
    reports = {}
    fitted_pipelines = {}

    for name, model in candidates.items():
        pipeline, score, report = _fit_and_score(name, model, x_train, x_test, y_train, y_test)
        scored_models.append(score)
        reports[name] = report
        fitted_pipelines[name] = pipeline

    scored_models.sort(key=lambda s: (s.f1_macro, s.accuracy), reverse=True)
    best = scored_models[0]

    best_pipeline = fitted_pipelines[best.model_name]
    joblib.dump(best_pipeline, MODEL_PATH)

    metrics = {
        "best_model": best.model_name,
        "xgboost_available": XGBOOST_AVAILABLE,
        "scores": [asdict(s) for s in scored_models],
        "reports": reports,
        "class_labels": class_labels,
        "class_mapping": {str(k): v for k, v in id_to_label.items()},
        "dataset_shape": list(df.shape),
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    output = train_and_save_model()
    print(json.dumps(output["scores"], indent=2))
    print(f"Best model saved to: {MODEL_PATH}")
