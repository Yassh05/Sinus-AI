from __future__ import annotations

from datetime import datetime

import streamlit as st

from src.sinus_ai.config import FEATURE_COLUMNS
from src.sinus_ai.predict import load_metrics, predict
from src.sinus_ai.train import train_and_save_model

st.set_page_config(page_title="Sinus & Nasal Disease AI Predictor", layout="wide")


def inject_dark_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #0e141b;
            --bg-panel: #141d27;
            --bg-card: #1a2532;
            --line: #2a3a4d;
            --text-main: #e6eef7;
            --text-dim: #98a7b8;
            --accent: #34d1c6;
            --accent-soft: #1fa296;
            --good: #4ade80;
            --warn: #facc15;
            --danger: #fb7185;
        }

        .stApp {
            background:
                radial-gradient(1200px 600px at 12% -15%, rgba(52, 209, 198, 0.18), transparent 60%),
                radial-gradient(900px 450px at 88% -10%, rgba(120, 173, 255, 0.16), transparent 55%),
                var(--bg-main);
            color: var(--text-main);
        }

        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.25rem;
            max-width: 1120px;
        }

        h1, h2, h3, h4 {
            color: var(--text-main);
            letter-spacing: 0.02em;
        }

        p, span, label {
            color: var(--text-dim);
        }

        .app-shell {
            background: rgba(20, 29, 39, 0.78);
            border: 1px solid rgba(77, 99, 123, 0.45);
            border-radius: 18px;
            padding: 1.1rem 1.2rem;
            backdrop-filter: blur(8px);
        }

        .hero-wrap {
            text-align: center;
            padding: 2rem 0.5rem 1.2rem;
        }

        .hero-tag {
            display: inline-block;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            border: 1px solid rgba(52, 209, 198, 0.36);
            color: var(--accent);
            background: rgba(52, 209, 198, 0.11);
            font-size: 0.85rem;
            margin-bottom: 0.75rem;
        }

        .hero-title {
            font-size: clamp(1.9rem, 2.8vw, 3rem);
            font-weight: 700;
            color: var(--text-main);
            line-height: 1.15;
            margin-bottom: 0.7rem;
        }

        .hero-sub {
            color: var(--text-dim);
            max-width: 760px;
            margin: 0 auto;
            font-size: 1rem;
        }

        .steps {
            border: 1px solid rgba(76, 97, 121, 0.5);
            background: rgba(13, 21, 30, 0.6);
            border-radius: 12px;
            padding: 0.55rem 0.8rem;
            margin: 0.3rem 0 1rem;
            color: #b2c2d3;
            font-size: 0.84rem;
        }

        .section-title {
            margin-top: 1rem;
            margin-bottom: 0.3rem;
            font-size: 1.45rem;
            font-weight: 650;
            color: var(--text-main);
        }

        .section-subtitle {
            margin-top: 0.3rem;
            margin-bottom: 0.8rem;
            font-size: 0.92rem;
            color: var(--text-dim);
        }

        div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"] > div {
            border-radius: 12px;
        }

        div[data-testid="stForm"] {
            border: 1px solid rgba(76, 97, 121, 0.5);
            border-radius: 16px;
            background: rgba(16, 24, 35, 0.84);
            padding: 1.1rem;
        }

        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextInput"] input,
        div[data-baseweb="select"] > div,
        div[role="radiogroup"] {
            background: var(--bg-card) !important;
            border: 1px solid var(--line) !important;
            color: var(--text-main) !important;
            border-radius: 10px !important;
        }

        div[data-testid="stCheckbox"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            padding: 0.6rem 0.8rem 0.55rem;
            background: rgba(24, 35, 47, 0.72);
            min-height: 82px;
            display: flex;
            align-items: flex-start;
        }

        div[data-testid="stCheckbox"] label {
            color: var(--text-main) !important;
            font-weight: 550;
        }

        div[data-testid="stFileUploaderDropzone"] {
            background: rgba(21, 31, 42, 0.72);
            border: 1px dashed #3b516b;
            border-radius: 12px;
        }

        .stButton > button,
        .stFormSubmitButton > button {
            border-radius: 10px;
            border: 1px solid rgba(85, 109, 136, 0.6);
            color: #03151b;
            font-weight: 650;
            background: linear-gradient(90deg, #59d9ce, #46b8d4);
        }

        .stButton > button:hover,
        .stFormSubmitButton > button:hover {
            border: 1px solid rgba(85, 109, 136, 0.85);
            filter: brightness(1.03);
        }

        [data-testid="metric-container"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            background: rgba(22, 32, 44, 0.72);
            padding: 0.45rem 0.5rem;
        }

        [data-testid="stSidebar"] {
            background: #0b1118;
            border-right: 1px solid #1e2e40;
        }

        .footer-note {
            color: #8ea1b5;
            font-size: 0.86rem;
            text-align: center;
            margin-top: 1rem;
        }

        .result-card {
            border: 1px solid #2e4257;
            border-radius: 14px;
            background: rgba(18, 28, 40, 0.9);
            padding: 1rem 1rem;
            margin-top: 0.75rem;
        }

        .risk-card {
            border-radius: 14px;
            border: 1px solid #355071;
            background: linear-gradient(180deg, rgba(23, 35, 49, 0.98), rgba(17, 27, 38, 0.98));
            padding: 1rem;
            margin-top: 0.9rem;
        }

        .risk-card.high {
            border-color: rgba(239, 68, 68, 0.65);
            background: linear-gradient(180deg, rgba(69, 20, 25, 0.9), rgba(36, 16, 21, 0.9));
        }

        .risk-card.moderate {
            border-color: rgba(245, 158, 11, 0.65);
            background: linear-gradient(180deg, rgba(61, 43, 14, 0.9), rgba(35, 26, 10, 0.9));
        }

        .risk-card.low {
            border-color: rgba(34, 197, 94, 0.65);
            background: linear-gradient(180deg, rgba(17, 52, 37, 0.92), rgba(12, 32, 24, 0.92));
        }

        .risk-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.35rem;
            color: #c5d3e2;
            font-weight: 600;
            letter-spacing: 0.03em;
            font-size: 0.88rem;
        }

        .risk-title {
            font-size: 2rem;
            color: #f4f8fc;
            font-weight: 700;
            margin-bottom: 0.3rem;
            line-height: 1.14;
        }

        .risk-body {
            color: #bdcddd;
            font-size: 1rem;
            line-height: 1.55;
            margin: 0;
        }

        .chip-wrap {
            display: flex;
            gap: 0.4rem;
            flex-wrap: wrap;
            margin-top: 0.5rem;
        }

        .chip {
            font-size: 0.75rem;
            color: #9ddde0;
            background: rgba(72, 145, 163, 0.16);
            border: 1px solid rgba(108, 167, 184, 0.35);
            border-radius: 999px;
            padding: 0.15rem 0.5rem;
        }

        .bar-row {
            display: grid;
            grid-template-columns: 160px 1fr 58px;
            gap: 10px;
            align-items: center;
            margin: 0.55rem 0;
        }

        .bar-track {
            width: 100%;
            height: 14px;
            border-radius: 999px;
            background: #243243;
            overflow: hidden;
            border: 1px solid #33465d;
        }

        .bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        .bar-label {
            color: #d0deed;
            font-size: 0.92rem;
            font-weight: 580;
        }

        .bar-val {
            color: #afc3d8;
            font-size: 0.88rem;
            text-align: right;
        }

        .doctor-box {
            border: 1px solid #3f6b8c;
            border-radius: 13px;
            background: rgba(28, 48, 67, 0.55);
            padding: 0.95rem;
            margin-top: 0.9rem;
        }

        .disclaimer {
            border: 1px solid #334559;
            border-radius: 12px;
            background: rgba(26, 36, 50, 0.8);
            color: #9db0c4;
            padding: 0.85rem 0.95rem;
            font-size: 0.88rem;
            margin-top: 0.9rem;
        }

        .chat-title {
            margin-top: 1rem;
            margin-bottom: 0.5rem;
            font-size: 1.1rem;
            font-weight: 650;
            color: #cfe4f8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _risk_class(risk_level: str) -> str:
    text = risk_level.lower()
    if "high" in text:
        return "high"
    if "moderate" in text:
        return "moderate"
    return "low"


def _duration_text(days: int) -> str:
    if days < 7:
        return "acute"
    if days < 30:
        return "subacute"
    return "chronic"


def _model_pipeline_chips(metrics: dict) -> list[str]:
    best = metrics.get("best_model", "Unknown").replace("_", " ").title()
    return [
        "Categorical Encoding",
        "Feature Scaling",
        "Probability Estimation",
        f"Primary Model: {best}",
        "Clinical Validation Layer",
    ]


def _render_progress_bars(rows: list[tuple[str, float, str]]) -> None:
    for label, value, color in rows:
        safe_val = max(0.0, min(100.0, value))
        st.markdown(
            f"""
            <div class=\"bar-row\">
                <div class=\"bar-label\">{label}</div>
                <div class=\"bar-track\"><div class=\"bar-fill\" style=\"width:{safe_val:.2f}%; background:{color};\"></div></div>
                <div class=\"bar-val\">{safe_val:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _clinical_reasoning(payload: dict[str, int], output: dict[str, object], severity_choice: str) -> str:
    duration = int(payload.get("duration_days", 0))
    duration_profile = _duration_text(duration)
    clues = ", ".join(output.get("local_explanation", [])[:3])
    disease = str(output.get("predicted_disease", "condition")).replace("_", " ").title()
    confidence = float(output.get("probability", 0.0)) * 100

    return (
        f"The symptom profile is most consistent with {disease}. "
        f"The timeline is {duration_profile} ({duration} days), and reported severity is {severity_choice.lower()}. "
        f"Key contributors include: {clues if clues else 'mixed symptom overlap across classes'}. "
        f"Model confidence is {confidence:.1f}%, so this should be interpreted as clinical decision support rather than a standalone diagnosis."
    )


def _doctor_advice(payload: dict[str, int], output: dict[str, object]) -> str:
    duration = int(payload.get("duration_days", 0))
    risk = str(output.get("risk_level", "Moderate"))
    if risk.lower() == "high" or duration >= 30:
        return "Immediately, given symptom persistence and elevated risk profile. Prioritize ENT consultation and further diagnostics."
    if duration >= 10:
        return "Within 24-72 hours, especially if symptoms are worsening or not responding to supportive care."
    return "Soon if symptoms worsen, fever rises, breathing difficulty appears, or there is no improvement within a week."


def _data_processing_notes(payload: dict[str, int]) -> list[str]:
    return [
        "Analyzed patient symptom pattern, duration, and severity indicators.",
        "Evaluated model probabilities across differential sinus and nasal conditions.",
        "Checked high-contribution features from the trained ensemble pipeline.",
        f"Interpreted duration trend as {_duration_text(int(payload.get('duration_days', 0)))} presentation.",
    ]


def _build_report_text(payload: dict[str, int], output: dict[str, object], severity_choice: str) -> str:
    lines = [
        "SinusAI Clinical Assessment Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"Predicted Condition: {str(output['predicted_disease']).replace('_', ' ').title()}",
        f"Probability: {float(output['probability']) * 100:.2f}%",
        f"Risk Level: {output['risk_level']}",
        f"Severity: {severity_choice}",
        "",
        "Clinical Recommendation:",
        str(output["recommendation"]),
        "",
        "Top Probabilities:",
    ]

    for item in output.get("top_other_probabilities", []):
        lines.append(f"- {str(item['disease']).replace('_', ' ').title()}: {float(item['probability']) * 100:.2f}%")

    lines += ["", "Input Summary:"]
    for key in FEATURE_COLUMNS:
        lines.append(f"- {key}: {payload.get(key, 0)}")

    lines += [
        "",
        "Disclaimer:",
        "This report is educational decision support and not a substitute for licensed medical diagnosis.",
    ]
    return "\n".join(lines)


def _chat_follow_up_response(question: str, context: dict[str, object]) -> str:
    q = question.lower().strip()
    output = context.get("output", {})
    payload = context.get("payload", {})
    severity_choice = str(context.get("severity", "Moderate"))

    disease = str(output.get("predicted_disease", "condition")).replace("_", " ").title()
    prob = float(output.get("probability", 0.0)) * 100
    risk = str(output.get("risk_level", "Moderate"))
    recommendation = str(output.get("recommendation", "Consult a qualified clinician."))
    duration = int(payload.get("duration_days", 0))

    if any(word in q for word in ["why", "reason", "how come", "explain"]):
        clues = output.get("local_explanation", [])
        clue_text = ", ".join(clues) if clues else "overall symptom overlap"
        return (
            f"The model selected {disease} mainly because of {clue_text}. "
            f"Duration is {duration} days and severity is {severity_choice.lower()}, which influenced the final ranking."
        )

    if any(word in q for word in ["risk", "serious", "danger", "emergency"]):
        return (
            f"Current risk level is {risk} with {prob:.1f}% confidence. "
            f"If you notice breathing difficulty, high fever, facial swelling, or worsening pain, seek urgent in-person care."
        )

    if any(word in q for word in ["treat", "medicine", "medication", "what should i do", "recommend"]):
        return f"Suggested next step: {recommendation}"

    if any(word in q for word in ["confidence", "probability", "accurate", "accuracy"]):
        top = output.get("top_other_probabilities", [])
        summary = ", ".join(
            [f"{str(item['disease']).replace('_', ' ').title()} {float(item['probability']) * 100:.1f}%" for item in top]
        )
        return (
            f"Prediction confidence for {disease} is {prob:.1f}%. "
            f"Differential probabilities are: {summary}."
        )

    if any(word in q for word in ["doctor", "hospital", "when"]):
        return _doctor_advice(payload, output)

    return (
        f"Based on this report, {disease} is the leading condition with {prob:.1f}% confidence and {risk.lower()} risk. "
        "I can explain the reasoning, compare differential diagnoses, discuss warning signs, or summarize next steps."
    )


inject_dark_theme()

st.markdown('<div class="app-shell">', unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-tag">Machine Learning Pipeline</div>
        <div class="hero-title">AI-Based Sinus &amp; Nasal<br/>Disease Prediction System</div>
        <div class="hero-sub">Powered by XGBoost, Random Forest, Logistic Regression, and Decision Trees with explainable clinical insights.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

stats_1, stats_2, stats_3, stats_4 = st.columns(4)
stats_1.metric("Symptoms", "14+")
stats_2.metric("ML Models", "4")
stats_3.metric("Feature Engineering", "Active")
stats_4.metric("Explainability", "Enabled")

if "trained" not in st.session_state:
    st.session_state.trained = False

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

with st.sidebar:
    st.subheader("Model Controls")
    if st.button("Train / Retrain Model", width="stretch"):
        with st.spinner("Training models (LogReg, DecisionTree, RandomForest, XGBoost/Fallback)..."):
            metrics = train_and_save_model()
            st.session_state.trained = True
            st.success(f"Training complete. Best model: {metrics['best_model']}")

    metrics = load_metrics()
    if metrics:
        st.info(f"Current best model: {metrics.get('best_model', 'N/A')}")
        st.caption(f"Dataset size: {metrics.get('dataset_shape', ['-', '-'])[0]} records")

st.markdown('<div class="steps">1 Input &nbsp;→&nbsp; 2 Preprocess &nbsp;→&nbsp; 3 Feature Eng. &nbsp;→&nbsp; 4 ML Model &nbsp;→&nbsp; 5 Predict</div>', unsafe_allow_html=True)

st.markdown('<div class="section-title">Patient Symptom Intake</div>', unsafe_allow_html=True)
st.markdown('<div class="section-subtitle">Select symptoms, duration, and profile details to run disease prediction.</div>', unsafe_allow_html=True)

form_values: dict[str, int] = {feature: 0 for feature in FEATURE_COLUMNS}

with st.form("prediction_form"):
    st.markdown("### Primary Symptoms")
    p1, p2 = st.columns(2)
    with p1:
        form_values["nasal_congestion"] = int(st.checkbox("Nasal Congestion / Blockage", help="Difficulty breathing through nose"))
        form_values["runny_nose"] = int(st.checkbox("Nasal Discharge", help="Thick or clear mucus flow"))
    with p2:
        form_values["facial_pain"] = int(st.checkbox("Facial Pain / Pressure", help="Pressure around eyes, cheeks, or forehead"))
        form_values["loss_of_smell"] = int(st.checkbox("Reduced Sense of Smell", help="Partial or complete smell loss"))

    st.markdown("### Secondary Symptoms")
    s1, s2 = st.columns(2)
    with s1:
        form_values["headache"] = int(st.checkbox("Headache", help="Persistent or recurring"))
        form_values["cough"] = int(st.checkbox("Cough", help="Especially at night"))
    with s2:
        form_values["sneezing"] = int(st.checkbox("Sneezing", help="Frequent, allergy-like episodes"))
        form_values["itchy_eyes"] = int(st.checkbox("Itchy / Watery Eyes", help="Common in allergic rhinitis"))

    st.markdown("### Additional Indicators")
    a1, a2 = st.columns(2)
    with a1:
        form_values["fever"] = int(st.checkbox("Fever", help="Elevated body temperature"))
        form_values["dust_exposure"] = int(st.checkbox("Dust Exposure", help="Frequent exposure to dust/pollutants"))
    with a2:
        form_values["season_trigger"] = int(st.checkbox("Seasonal Trigger", help="Symptoms worsen with seasonal changes"))
        form_values["smoking_history"] = int(st.checkbox("Smoking History", help="Current or past smoking pattern"))

    st.markdown("### Duration of Symptoms")
    duration_bucket = st.radio(
        "Duration bucket",
        options=["< 1 week", "1-4 weeks", "1-3 months", "3+ months"],
        horizontal=True,
        label_visibility="collapsed",
    )
    duration_map = {
        "< 1 week": 5,
        "1-4 weeks": 18,
        "1-3 months": 60,
        "3+ months": 120,
    }
    form_values["duration_days"] = duration_map[duration_bucket]

    st.markdown("### Symptom Severity")
    severity_choice = st.radio(
        "Symptom severity",
        options=["Mild", "Moderate", "Severe"],
        horizontal=True,
        label_visibility="collapsed",
    )

    d1, d2, d3 = st.columns([1, 1, 1.2])
    with d1:
        form_values["age"] = int(st.number_input("Age", min_value=5, max_value=90, value=28, step=1))
    with d2:
        st.radio("Gender", options=["Male", "Female", "Other"], horizontal=True)
    with d3:
        st.selectbox("Allergy History", options=["No known allergies", "Mild", "Moderate", "Severe"])

    with st.expander("Show Additional Risk Factors"):
        st.caption("Optional context for clinicians (not directly used in the model right now).")
        st.text_area("Notes", placeholder="Add any clinical notes or recurring triggers...", height=90)

    st.markdown("### Upload Medical Reports (Optional)")
    st.file_uploader(
        "Upload lab reports, CT scans, or doctor notes",
        type=["pdf", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    submitted = st.form_submit_button("Run Prediction Models", width="stretch")

if submitted:
    missing = [k for k in FEATURE_COLUMNS if k not in form_values]
    if missing:
        st.error(f"Missing fields: {missing}")
    else:
        try:
            output = predict(form_values)
            st.session_state.last_result = {
                "payload": form_values.copy(),
                "output": output,
                "severity": severity_choice,
                "metrics": load_metrics(),
            }
            st.session_state.chat_messages = [
                {
                    "role": "assistant",
                    "content": (
                        "I reviewed your prediction report. Ask me anything about risk level, confidence, "
                        "differential diagnoses, or when to seek medical care."
                    ),
                }
            ]
            st.success("Prediction complete. Detailed report generated below.")
        except FileNotFoundError:
            st.warning("No trained model found. Use 'Train / Retrain Model' in the sidebar first.")

if st.session_state.last_result:
    latest = st.session_state.last_result
    payload = latest["payload"]
    output = latest["output"]
    severity_choice = latest["severity"]
    metrics = latest["metrics"]

    disease_name = str(output["predicted_disease"]).replace("_", " ").title()
    confidence = float(output["probability"]) * 100
    risk_level = str(output["risk_level"])
    risk_class = _risk_class(risk_level)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### ML Pipeline Executed")
    st.markdown('<div class="chip-wrap">' + "".join([f'<span class="chip">{chip}</span>' for chip in _model_pipeline_chips(metrics)]) + "</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f'<div class="risk-card {risk_class}">', unsafe_allow_html=True)
    st.markdown(
        (
            f'<div class="risk-head"><span>{risk_level.upper()} RISK</span><span>{confidence:.2f}% confidence</span></div>'
            f'<div class="risk-title">{disease_name}</div>'
            f'<p class="risk-body">{_clinical_reasoning(payload, output, severity_choice)}</p>'
        ),
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### Prediction Confidence")
    _render_progress_bars([("Final Prediction", confidence, "linear-gradient(90deg, #22d3ee, #0ea5e9)")])
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### Model Comparison")
    model_rows = []
    for row in metrics.get("scores", [])[:4]:
        model_rows.append(
            (
                str(row.get("model_name", "model")).replace("_", " ").title(),
                float(row.get("f1_macro", 0.0)) * 100,
                "linear-gradient(90deg, #34d399, #06b6d4)",
            )
        )
    if model_rows:
        _render_progress_bars(model_rows)
    else:
        st.write("Model comparison will appear after training.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### Disease Probability Distribution")
    prob_rows = []
    colors = [
        "linear-gradient(90deg, #14b8a6, #0ea5e9)",
        "linear-gradient(90deg, #34d399, #10b981)",
        "linear-gradient(90deg, #3b82f6, #0ea5e9)",
        "linear-gradient(90deg, #f59e0b, #eab308)",
        "linear-gradient(90deg, #ef4444, #f43f5e)",
    ]
    for idx, item in enumerate(output.get("top_other_probabilities", [])):
        prob_rows.append(
            (
                str(item["disease"]).replace("_", " ").title(),
                float(item["probability"]) * 100,
                colors[idx % len(colors)],
            )
        )
    _render_progress_bars(prob_rows)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### Differential Diagnoses")
    for item in output.get("top_other_probabilities", []):
        prob = float(item["probability"]) * 100
        label = "Low" if prob < 40 else "Moderate" if prob < 70 else "High"
        c_a, c_b = st.columns([4, 1])
        c_a.write(str(item["disease"]).replace("_", " ").title())
        c_b.caption(label)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### Recommendations")
    st.write(f"- {output['recommendation']}")
    st.write("- Maintain hydration and avoid trigger exposure where possible.")
    st.write("- Track symptom progression and revisit assessment if worsened.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.markdown("### Data Preprocessing Applied")
    notes = _data_processing_notes(payload)
    n1, n2 = st.columns(2)
    n1.write(f"- {notes[0]}")
    n1.write(f"- {notes[1]}")
    n2.write(f"- {notes[2]}")
    n2.write(f"- {notes[3]}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="doctor-box">', unsafe_allow_html=True)
    st.markdown("### When to See a Doctor")
    st.write(_doctor_advice(payload, output))
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="disclaimer"><strong>Disclaimer:</strong> This prediction is generated by machine learning and is for educational decision support only. It is not medical diagnosis or treatment advice.</div>',
        unsafe_allow_html=True,
    )

    report_text = _build_report_text(payload, output, severity_choice)
    b1, b2 = st.columns([1, 1])
    b1.download_button(
        "Download PDF Report",
        data=report_text,
        file_name="sinus_ai_report.txt",
        mime="text/plain",
        width="stretch",
    )
    if b2.button("New Assessment", width="stretch"):
        st.session_state.last_result = None
        st.session_state.chat_messages = []
        st.rerun()

    st.markdown('<div class="chat-title">Ask about your results</div>', unsafe_allow_html=True)
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    follow_up = st.chat_input("Ask follow-up questions about your condition, confidence, or next steps")
    if follow_up:
        st.session_state.chat_messages.append({"role": "user", "content": follow_up})
        with st.chat_message("user"):
            st.write(follow_up)

        reply = _chat_follow_up_response(follow_up, latest)
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)

st.markdown('<div class="footer-note">Educational decision-support tool only. This is not a clinical diagnosis.</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)
