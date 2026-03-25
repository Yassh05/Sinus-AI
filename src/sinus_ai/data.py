from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA_DIR, DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN


@dataclass
class DiseaseProfile:
    fever_p: float
    headache_p: float
    facial_pain_p: float
    nasal_congestion_p: float
    runny_nose_p: float
    sneezing_p: float
    itchy_eyes_p: float
    loss_of_smell_p: float
    cough_p: float
    season_trigger_p: float
    dust_exposure_p: float
    smoking_history_p: float
    duration_range: tuple[int, int]


PROFILES = {
    "sinusitis": DiseaseProfile(0.55, 0.72, 0.84, 0.90, 0.52, 0.20, 0.18, 0.67, 0.35, 0.30, 0.42, 0.25, (7, 28)),
    "allergic_rhinitis": DiseaseProfile(0.12, 0.30, 0.20, 0.80, 0.86, 0.88, 0.83, 0.15, 0.18, 0.86, 0.74, 0.10, (2, 14)),
    "common_cold": DiseaseProfile(0.42, 0.38, 0.22, 0.70, 0.82, 0.55, 0.27, 0.09, 0.74, 0.24, 0.34, 0.14, (2, 10)),
    "deviated_septum": DiseaseProfile(0.04, 0.18, 0.26, 0.87, 0.22, 0.12, 0.08, 0.30, 0.16, 0.12, 0.18, 0.32, (30, 180)),
    "nasal_polyps": DiseaseProfile(0.06, 0.26, 0.40, 0.82, 0.38, 0.24, 0.22, 0.74, 0.24, 0.26, 0.29, 0.20, (30, 240)),
}


def _sample_binary(rng: np.random.Generator, p: float) -> int:
    return int(rng.random() < p)


def generate_synthetic_dataset(n_samples: int = 2500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    diseases = list(PROFILES.keys())
    labels = rng.choice(diseases, size=n_samples, p=[0.26, 0.24, 0.25, 0.12, 0.13])
    rows: list[dict[str, int | float | str]] = []

    for disease in labels:
        profile = PROFILES[disease]
        duration = int(rng.integers(profile.duration_range[0], profile.duration_range[1] + 1))
        age = int(np.clip(rng.normal(33, 14), 8, 80))

        row = {
            "age": age,
            "fever": _sample_binary(rng, profile.fever_p),
            "headache": _sample_binary(rng, profile.headache_p),
            "facial_pain": _sample_binary(rng, profile.facial_pain_p),
            "nasal_congestion": _sample_binary(rng, profile.nasal_congestion_p),
            "runny_nose": _sample_binary(rng, profile.runny_nose_p),
            "sneezing": _sample_binary(rng, profile.sneezing_p),
            "itchy_eyes": _sample_binary(rng, profile.itchy_eyes_p),
            "loss_of_smell": _sample_binary(rng, profile.loss_of_smell_p),
            "cough": _sample_binary(rng, profile.cough_p),
            "duration_days": duration,
            "season_trigger": _sample_binary(rng, profile.season_trigger_p),
            "dust_exposure": _sample_binary(rng, profile.dust_exposure_p),
            "smoking_history": _sample_binary(rng, profile.smoking_history_p),
            TARGET_COLUMN: disease,
        }

        if row["smoking_history"] and disease in {"sinusitis", "nasal_polyps"}:
            row["cough"] = min(1, row["cough"] + _sample_binary(rng, 0.35))

        if disease == "allergic_rhinitis" and row["sneezing"]:
            row["runny_nose"] = 1

        rows.append(row)

    df = pd.DataFrame(rows)
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]]


def load_or_create_dataset(path=DATA_PATH, n_samples: int = 2500) -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return pd.read_csv(path)

    df = generate_synthetic_dataset(n_samples=n_samples)
    df.to_csv(path, index=False)
    return df
