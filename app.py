import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="EcoGov Analytics | Malaysian SME Performance Predictor",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------
# 2. Load Model, Metadata & 57 Survey Questions (Cached)
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("champion_classifier.joblib")
    with open("model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open("survey_questions.json", "r", encoding="utf-8") as f:
        questions = json.load(f)
    return model, meta, questions

try:
    model, meta, QUESTIONS = load_artifacts()
    FEATURE_ORDER = meta["feature_order"]
    CLASSIFIER_NAME = meta.get("classifier", "XGBoost")
except Exception as e:
    st.error(
        f"Error loading required files (`champion_classifier.joblib`, "
        f"`model_metadata.json`, `survey_questions.json`): {e}"
    )
    st.stop()

# Group 14 constructs under 4 ESG-aligned tabs
TABS_CONFIG = [
    (
        "1. HRM (Social — 27 items)",
        [
            ("HJD", "Job Design (HJD)", ["HJD1", "HJD2", "HJD3"]),
            ("HSE", "Selection & Hiring (HSE)", ["HSE1", "HSE2", "HSE3", "HSE4", "HSE5", "HSE6"]),
            ("HTR", "Training & Development (HTR)", ["HTR1", "HTR2", "HTR3", "HTR4"]),
            ("HPA", "Performance Appraisal (HPA)", ["HPA1", "HPA2", "HPA3", "HPA4"]),
            ("HCO", "Compensation & Rewards (HCO)", ["HCO1", "HCO2", "HCO3", "HCO4"]),
            ("HCIS", "Communication & Info Sharing (HCIS)", ["HCIS1", "HCIS2", "HCIS3", "HCIS4", "HCIS5", "HCIS6"]),
        ],
    ),
    (
        "2. Entrepreneurial Orientation (Gov. — 9 items)",
        [
            ("EINN", "Innovativeness (EINN)", ["EINN1", "EINN2", "EINN3"]),
            ("EPRO", "Proactiveness (EPRO)", ["EPRO1", "EPRO2", "EPRO3"]),
            ("ERT", "Risk-Taking (ERT)", ["ERT1", "ERT2", "ERT3"]),
        ],
    ),
    (
        "3. Organizational Innovation (Gov. — 15 items)",
        [
            ("OIMI", "Managerial Innovation (OIMI)", ["OIMI1", "OIMI2", "OIMI3", "OIMI4", "OIMI5"]),
            ("OIDI", "Product Innovation (OIDI)", ["OIDI1", "OIDI2", "OIDI3", "OIDI4"]),
            ("OICI", "Process Innovation (OICI)", ["OICI1", "OICI2", "OICI3", "OICI4", "OICI5", "OICI6"]),
        ],
    ),
    (
        "4. Managerial Ties (Gov. — 6 items)",
        [
            ("MTM", "Ties with Business Managers (MTM)", ["MTM1", "MTM2", "MTM3"]),
            ("MTG", "Ties with Government/Institutions (MTG)", ["MTG1", "MTG2", "MTG3"]),
        ],
    ),
]

TOP_DRIVERS = {
    "MTG": ("Managerial Ties with Government (MTG)", "Governance"),
    "MTM": ("Managerial Ties with Business Managers (MTM)", "Governance"),
    "EPRO": ("Proactiveness (EPRO)", "Governance"),
    "OIDI": ("Product Innovation (OIDI)", "Governance"),
    "HSE": ("HR Selection & Hiring (HSE)", "Social"),
}

LIKERT_LABELS = {
    1: "1 - Very Low",
    2: "2 - Low",
    3: "3 - Moderate",
    4: "4 - High",
    5: "5 - Very High",
}

# ---------------------------------------------------------
# 3. Session State & One-Click Presets (For Fast Demo)
# ---------------------------------------------------------
for q_code in QUESTIONS:
    if q_code not in st.session_state:
        st.session_state[q_code] = 3

def set_all_answers(val: int):
    for q_code in QUESTIONS:
        st.session_state[q_code] = val

# ---------------------------------------------------------
# 4. Header & Sidebar
# ---------------------------------------------------------
st.title("📊 EcoGov Analytics: Malaysian SME Performance Predictor")
st.markdown(
    "Answer the **57 organizational survey questions** (1–5 Likert scale) below. The system "
    "automatically aggregates your responses into **14 ESG-aligned construct scores** and "
    "predicts **High** vs. **Low/Moderate Organizational Performance (`OP_Class`)**."
)

with st.sidebar:
    st.header("About the Model")
    st.info(
        f"**Champion Model:** {CLASSIFIER_NAME} (Set B — 14 Constructs)\n\n"
        "**Test Accuracy:** 83.1% (95% CI: 73.8%–90.8%)\n\n"
        "**ROC-AUC:** 0.905 (Excellent)\n\n"
        "**Precision:** 91.7% | **F1-Score:** 0.800"
    )
    st.subheader("Quick Demo Presets")
    st.caption("Auto-fill all 57 questions to verify saved pipeline behavior:")
    if st.button("🔴 Weak SME (All 2 - Low)", use_container_width=True):
        set_all_answers(2)
    if st.button("🟡 Neutral SME (All 3 - Moderate)", use_container_width=True):
        set_all_answers(3)
    if st.button("🟢 Strong SME (All 4 - High)", use_container_width=True):
        set_all_answers(4)

    st.divider()
    st.caption(
        "Source Instrument: Zakaria (2017); Zakaria et al. (2021)\n\n"
        "BSD3523 ML Group Project | EcoGov Analytics (Aiman, Mimi, Aqiel, Ajwad, Kezya)"
    )

# ---------------------------------------------------------
# 5. 57-Item Likert Questionnaire (4 Clean Tabs)
# ---------------------------------------------------------
st.subheader("1. SME Organizational Assessment Questionnaire (1–5 Likert Scale)")
tabs = st.tabs([t[0] for t in TABS_CONFIG])

construct_means = {}

for tab, (_, constructs) in zip(tabs, TABS_CONFIG):
    with tab:
        for code, title, item_codes in constructs:
            with st.expander(f"{title} ({len(item_codes)} items)", expanded=True):
                cols = st.columns(2)
                for idx, item_code in enumerate(item_codes):
                    q_text = QUESTIONS.get(item_code, item_code)
                    q_display = q_text[0].upper() + q_text[1:] if q_text else item_code
                    with cols[idx % 2]:
                        st.select_slider(
                            label=f"**{item_code}:** {q_display}",
                            options=[1, 2, 3, 4, 5],
                            format_func=lambda x: LIKERT_LABELS[x],
                            key=item_code,
                        )
                # Auto-calculate construct mean (mirrors Chapter 7.1)
                construct_means[code] = float(
                    np.mean([st.session_state[c] for c in item_codes])
                )

# Build input DataFrame in exact training feature order
input_df = pd.DataFrame(
    [[construct_means[feat] for feat in FEATURE_ORDER]],
    columns=FEATURE_ORDER,
)

# ---------------------------------------------------------
# 6. Prediction Results & ESG Recommendations
# ---------------------------------------------------------
st.divider()
st.subheader("2. Prediction Results & Actionable ESG Insights")

pred_class = int(model.predict(input_df)[0])
prob_high = float(model.predict_proba(input_df)[0, 1])

res_col1, res_col2 = st.columns([1.2, 1.8])

with res_col1:
    if pred_class == 1:
        st.success("### Predicted Class: **High OP (1)**")
    else:
        st.warning("### Predicted Class: **Low / Moderate OP (0)**")

    st.metric(
        label="Probability of High Organizational Performance",
        value=f"{prob_high * 100:.1f}%",
        delta="Above 50% threshold" if prob_high >= 0.5 else "Below 50% threshold",
    )
    st.progress(min(max(prob_high, 0.0), 1.0))

with res_col2:
    st.markdown("**Priority Improvement Areas (Top XGBoost Drivers):**")
    low_drivers = [
        (code, TOP_DRIVERS[code][0], TOP_DRIVERS[code][1], construct_means[code])
        for code in TOP_DRIVERS
        if construct_means[code] < 3.5
    ]
    if low_drivers:
        low_drivers.sort(key=lambda x: x[3])
        for _, name, pillar, score in low_drivers[:3]:
            st.markdown(
                f"- **{name}** (*{pillar} Pillar*) averaged **{score:.2f}/5.00** — "
                "strengthening this capability offers high predictive impact on SME performance."
            )
    else:
        st.markdown(
            "All top five predictive drivers (**MTG, MTM, EPRO, OIDI, HSE**) average at or above "
            "**3.50/5.00**. Maintain strong institutional networking, proactive strategy, and HR selection."
        )

    st.caption(
        "*Note: Predictions reflect statistical associations from cross-sectional survey data "
        "(N = 321 Malaysian manufacturing SMEs; Zakaria et al., 2021) and do not imply causality.*"
    )

with st.expander("View Auto-Calculated 14 Construct Mean Scores (Model Inputs)"):
    summary_df = pd.DataFrame(
        {
            "Construct": FEATURE_ORDER,
            "Auto-Calculated Mean (1.0–5.0)": [round(construct_means[f], 2) for f in FEATURE_ORDER],
        }
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
