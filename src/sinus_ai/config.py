from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

DATA_PATH = DATA_DIR / "sinus_nasal_dataset.csv"
MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

TARGET_COLUMN = "disease"
RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "age",
    "fever",
    "headache",
    "facial_pain",
    "nasal_congestion",
    "runny_nose",
    "sneezing",
    "itchy_eyes",
    "loss_of_smell",
    "cough",
    "duration_days",
    "season_trigger",
    "dust_exposure",
    "smoking_history",
]

NUMERIC_FEATURES = [
    "age",
    "duration_days",
]

BINARY_FEATURES = [
    "fever",
    "headache",
    "facial_pain",
    "nasal_congestion",
    "runny_nose",
    "sneezing",
    "itchy_eyes",
    "loss_of_smell",
    "cough",
    "season_trigger",
    "dust_exposure",
    "smoking_history",
]
