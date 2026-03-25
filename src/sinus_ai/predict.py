from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, METRICS_PATH, MODEL_PATH

RECOMMENDATIONS = {
    "sinusitis": "Hydration, steam inhalation, and ENT consultation if symptoms persist more than 10 days.",
    "allergic_rhinitis": "Avoid allergen triggers, use mask in dusty areas, and consult a doctor for antihistamine guidance.",
    "common_cold": "Rest, fluids, and symptomatic treatment. Seek care if high fever or breathing issues occur.",
    "deviated_septum": "Schedule ENT assessment for structural evaluation and discuss non-surgical vs surgical options.",
    "nasal_polyps": "Consult ENT specialist for endoscopic assessment and long-term inflammation management.",
}

PROFILE_CLUES = {
    "sinusitis": ["facial_pain", "nasal_congestion", "loss_of_smell", "duration_days"],
    "allergic_rhinitis": ["sneezing", "itchy_eyes", "runny_nose", "season_trigger"],
    "common_cold": ["cough", "runny_nose", "fever", "duration_days"],
    "deviated_septum": ["nasal_congestion", "duration_days", "facial_pain"],
    "nasal_polyps": ["loss_of_smell", "nasal_congestion", "duration_days"],
}


def _risk_from_probability(probability: float) -> str:
    if probability >= 0.8:
        return "High"
    if probability >= 0.55:
        return "Moderate"
    return "Low"


def _severity_from_input(payload: dict[str, Any]) -> str:
    symptom_sum = sum(int(payload.get(name, 0)) for name in FEATURE_COLUMNS if name not in {"age", "duration_days"})
    duration = int(payload.get("duration_days", 0))

    score = symptom_sum + (2 if duration >= 14 else 0)
    if score >= 10:
        return "Severe"
    if score >= 6:
        return "Moderate"
    return "Mild"


def _build_local_explanation(payload: dict[str, Any], disease: str) -> list[str]:
    clues = PROFILE_CLUES.get(disease, [])
    explanation = []
    for clue in clues:
        value = payload.get(clue, 0)
        if clue == "duration_days":
            if int(value) >= 10:
                explanation.append(f"Long symptom duration ({value} days)")
        elif int(value) == 1:
            explanation.append(clue.replace("_", " ").title())

    if not explanation:
        explanation.append("Current symptom profile has partial overlap with disease pattern")

    return explanation[:4]


def _global_importance(model_pipeline) -> list[dict[str, float]]:
    model = model_pipeline.named_steps["model"]
    preprocessor = model_pipeline.named_steps["preprocessor"]

    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = FEATURE_COLUMNS

    importances = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        importances = np.mean(np.abs(coef), axis=0)

    if importances is None:
        return []

    pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:6]
    return [{"feature": f, "importance": float(v)} for f, v in pairs]


def load_metrics() -> dict[str, Any]:
    if Path(METRICS_PATH).exists():
        return json.loads(Path(METRICS_PATH).read_text(encoding="utf-8"))
    return {}


def predict(payload: dict[str, Any]) -> dict[str, Any]:
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError("Trained model not found. Run training first.")

    metrics = load_metrics()
    class_mapping = metrics.get("class_mapping", {})

    model_pipeline = joblib.load(MODEL_PATH)

    ordered_payload = {k: payload.get(k, 0) for k in FEATURE_COLUMNS}
    input_df = pd.DataFrame([ordered_payload])

    pred = model_pipeline.predict(input_df)[0]
    proba = model_pipeline.predict_proba(input_df)[0]
    classes = model_pipeline.classes_

    pred_idx = int(np.where(classes == pred)[0][0])
    confidence = float(proba[pred_idx])

    pred_label = class_mapping.get(str(int(pred)), str(pred)) if isinstance(pred, (int, np.integer)) else str(pred)

    top_probs = []
    for c, p in sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)[:3]:
        if isinstance(c, (int, np.integer)):
            disease_label = class_mapping.get(str(int(c)), str(int(c)))
        else:
            disease_label = str(c)
        top_probs.append({"disease": disease_label, "probability": float(p)})

    result = {
        "predicted_disease": pred_label,
        "probability": round(confidence, 4),
        "risk_level": _risk_from_probability(confidence),
        "severity": _severity_from_input(payload),
        "recommendation": RECOMMENDATIONS.get(pred_label, "Consult a certified clinician for medical advice."),
        "top_other_probabilities": top_probs,
        "local_explanation": _build_local_explanation(payload, pred_label),
        "global_feature_importance": _global_importance(model_pipeline),
    }
    return result
