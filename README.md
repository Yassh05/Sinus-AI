# AI-Based Sinus and Nasal Disease Prediction System

This project implements an end-to-end AI healthcare decision-support system based on your synopsis.

## What it does

- Predicts sinus and nasal diseases from symptoms.
- Compares multiple ML algorithms:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - XGBoost (or Gradient Boosting fallback)
- Returns:
  - Predicted disease
  - Probability score
  - Risk level
  - Severity estimate
  - Recommendations
  - Explainability signals

## Project structure

- `app.py`: Streamlit web interface
- `src/sinus_ai/data.py`: dataset loading and synthetic dataset generation
- `src/sinus_ai/preprocessing.py`: preprocessing pipeline
- `src/sinus_ai/train.py`: model training + comparison + artifact saving
- `src/sinus_ai/predict.py`: inference engine + recommendations + explainability
- `data/sinus_nasal_dataset.csv`: dataset (auto-created on first training)
- `artifacts/best_model.joblib`: trained model pipeline
- `artifacts/metrics.json`: model scores and metadata

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Train model

```bash
python -m src.sinus_ai.train
```

## Run app

```bash
streamlit run app.py
```

## Input features

- age
- fever
- headache
- facial_pain
- nasal_congestion
- runny_nose
- sneezing
- itchy_eyes
- loss_of_smell
- cough
- duration_days
- season_trigger
- dust_exposure
- smoking_history

## Important note

This application is intended for educational and preliminary screening support only. It does not replace professional medical diagnosis.
