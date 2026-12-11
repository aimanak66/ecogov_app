import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# 1. Page Configuration & Compact Dashboard CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="EcoGov Analytics | Malaysian SME Performance Predictor",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.0rem; padding-bottom: 0.5rem; }
    h1 { font-size: 1.75rem !important; margin-bottom: 0.2rem !important; }
    h3 { font-size: 1.15rem !important; margin-bottom: 0.4rem !important; }
    .construct-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 6px;
        margin-top: 4px;
        margin-bottom: 8px;
    }
    .c-card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 6px;
        padding: 6px 4px;
        text-align: center;
    }
    .c-code { font-size: 0.72rem; opacity: 0.8; font-weight: 600; }
    .c-val  { font-size: 0.95rem; font-weight: 700; margin-top: 2px; }
    </style>
    """,
    unsafe_allow_html=True,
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

TABS_CONFIG = [
    (
        "1. HRM (27)",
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
        "2. EO (9)",
        [
            ("EINN", "Innovativeness (EINN)", ["EINN1", "EINN2", "EINN3"]),
            ("EPRO", "Proactiveness (EPRO)", ["EPRO1", "EPRO2", "EPRO3"]),
            ("ERT", "Risk-Taking (ERT)", ["ERT1", "ERT2", "ERT3"]),
        ],
    ),
    (
        "3. OI (15)",
        [
            ("OIMI", "Managerial Innovation (OIMI)", ["OIMI1", "OIMI2", "OIMI3", "OIMI4", "OIMI5"]),
            ("OIDI", "Product Innovation (OIDI)", ["OIDI1", "OIDI2", "OIDI3", "OIDI4"]),
            ("OICI", "Process Innovation (OICI)", ["OICI1", "OICI2", "OICI3", "OICI4", "OICI5", "OICI6"]),
        ],
    ),
    (
        "4. MT (6)",
        [
            ("MTM", "Ties with Business Managers (MTM)", ["MTM1", "MTM2", "MTM3"]),
            ("MTG", "Ties with Government/Institutions (MTG)", ["MTG1", "MTG2", "MTG3"]),
        ],
    ),
]

TOP_DRIVERS = {
    "MTG": ("Ties w/ Government (MTG)", "Gov"),
    "MTM": ("Ties w/ Managers (MTM)", "Gov"),
    "EPRO": ("Proactiveness (EPRO)", "Gov"),
    "OIDI": ("Product Innovation (OIDI)", "Gov"),
    "HSE": ("HR Selection (HSE)", "Soc"),
}

LIKERT_LABELS = {
    1: "1 - Very Low",
    2: "2 - Low",
    3: "3 - Moderate",
    4: "4 - High",
    5: "5 - Very High",
}

# ---------------------------------------------------------
# 3. Session State & One-Click Presets
# ---------------------------------------------------------
for q_code in QUESTIONS:
    if q_code not in st.session_state:
        st.session_state[q_code] = 3

def set_all_answers(val: int):
    for q_code in QUESTIONS:
        st.session_state[q_code] = val

# ---------------------------------------------------------
# 4. Compact Header & Sidebar
# ---------------------------------------------------------
st.title("📊 EcoGov Analytics: Malaysian SME Performance Predictor")

with st.sidebar:
    st.header("About the Model")
    st.info(
        f"**Champion Model:** {CLASSIFIER_NAME} (Set B — 14 Constructs)\n\n"
        "**Test Accuracy:** 83.1% (95% CI: 73.8%–90.8%)\n\n"
        "**ROC-AUC:** 0.905 (Excellent)\n\n"
        "**Precision:** 91.7% | **F1-Score:** 0.800"
    )
    st.subheader("Quick Demo Presets")
    if st.button("🔴 Weak SME (All 2 - Low)", use_container_width=True):
        set_all_answers(2)
    if st.button("🟡 Neutral SME (All 3 - Moderate)", use_container_width=True):
        set_all_answers(3)
    if st.button("🟢 Strong SME (All 4 - High)", use_container_width=True):
        set_all_answers(4)

    st.divider()
    st.caption(
        "Source: Zakaria (2017); Zakaria et al. (2021)\n\n"
        "BSD3523 ML Project | EcoGov Analytics (Aiman, Mimi, Aqiel, Ajwad, Kezya)"
    )

# ---------------------------------------------------------
# 5. One-Screen Aligned Side-by-Side Dashboard
# ---------------------------------------------------------
left_panel, right_panel = st.columns([1.25, 1.35], gap="medium")

construct_means = {}

with left_panel:
    st.markdown("### 1. SME Assessment (57 Questions)")
    tabs = st.tabs([t[0] for t in TABS_CONFIG])

    for tab, (_, constructs) in zip(tabs, TABS_CONFIG):
        with tab:
            # Height tuned to align cleanly with the right dashboard column
            with st.container(height=550, border=True):
                for idx_c, (code, title, item_codes) in enumerate(constructs):
                    with st.expander(f"{title} ({len(item_codes)} items)", expanded=(idx_c == 0)):
                        for item_code in item_codes:
                            q_text = QUESTIONS.get(item_code, item_code)
                            q_display = q_text[0].upper() + q_text[1:] if q_text else item_code
                            st.select_slider(
                                label=f"**{item_code}:** {q_display}",
                                options=[1, 2, 3, 4, 5],
                                format_func=lambda x: LIKERT_LABELS[x],
                                key=item_code,
                            )
                    construct_means[code] = float(
                        np.mean([st.session_state[c] for c in item_codes])
                    )

# Predict using exact training feature order
input_df = pd.DataFrame(
    [[construct_means[feat] for feat in FEATURE_ORDER]],
    columns=FEATURE_ORDER,
)
pred_class = int(model.predict(input_df)[0])
prob_high = float(model.predict_proba(input_df)[0, 1])

with right_panel:
    st.markdown("### 2. Live Prediction & ESG Dashboard")

    # Top row: Matched height cards + taller 4-Domain Bar Chart
    r_top1, r_top2 = st.columns([0.95, 1.20], gap="small")

    with r_top1:
        with st.container(height=255, border=True):
            if pred_class == 1:
                st.success("**Predicted: High OP (1)**")
            else:
                st.warning("**Predicted: Low/Mod OP (0)**")

            st.metric(
                label="High-OP Probability",
                value=f"{prob_high * 100:.1f}%",
                delta="≥ 50% cutoff" if prob_high >= 0.5 else "< 50% cutoff",
            )
            st.progress(min(max(prob_high, 0.0), 1.0))

    with r_top2:
        with st.container(height=255, border=True):
            st.caption("**4-Domain ESG Profile (1–5 Scale)**")
            domain_avgs = pd.DataFrame(
                {
                    "Domain": ["HRM(S)", "EO(G)", "OI(G)", "MT(G)"],
                    "Score": [
                        np.mean([construct_means[c] for c in ["HJD", "HSE", "HTR", "HPA", "HCO", "HCIS"]]),
                        np.mean([construct_means[c] for c in ["EINN", "EPRO", "ERT"]]),
                        np.mean([construct_means[c] for c in ["OIMI", "OIDI", "OICI"]]),
                        np.mean([construct_means[c] for c in ["MTM", "MTG"]]),
                    ],
                }
            ).set_index("Domain")
            st.bar_chart(domain_avgs, height=190)

    # Middle row: All 14 Auto-Calculated Construct Scores (zero scrolling)
    st.caption("**All 14 Auto-Calculated Construct Scores (Model Inputs)**")
    cards_html = '<div class="construct-grid">'
    for feat in FEATURE_ORDER:
        val = construct_means[feat]
        color = "#22C55E" if val >= 3.5 else ("#F59E0B" if val >= 2.5 else "#EF4444")
        cards_html += (
            f'<div class="c-card">'
            f'<div class="c-code">{feat}</div>'
            f'<div class="c-val" style="color:{color};">{val:.2f}</div>'
            f'</div>'
        )
    cards_html += "</div>"
    st.markdown(cards_html, unsafe_allow_html=True)

    # Bottom row: Compact Priority Improvement Areas
    with st.container(border=True):
        st.caption("**Priority Improvement Areas (Top XGBoost Drivers)**")
        low_drivers = [
            (code, TOP_DRIVERS[code][0], TOP_DRIVERS[code][1], construct_means[code])
            for code in TOP_DRIVERS
            if construct_means[code] < 3.5
        ]
        if low_drivers:
            low_drivers.sort(key=lambda x: x[3])
            items_str = " &nbsp;|&nbsp; ".join(
                [f"**{name}** ({pillar}): `{score:.2f}`" for _, name, pillar, score in low_drivers[:3]]
            )
            st.markdown(items_str)
        else:
            st.markdown("✅ All top 5 drivers (**MTG, MTM, EPRO, OIDI, HSE**) are strong (≥ 3.50).")
