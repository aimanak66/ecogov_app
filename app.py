import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="EcoGov Analytics | SME Performance",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
    }
    .hero-subtitle {
        opacity: 0.72;
        font-size: 1.0rem;
        margin-top: -0.6rem;
        margin-bottom: 0.4rem;
    }
    .pill {
        display: inline-block;
        padding: 2px 10px;
        margin: 0 6px 6px 0;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(128, 128, 128, 0.35);
    }
    .pill-social { background: rgba(46, 160, 67, 0.14); }
    .pill-gov { background: rgba(56, 132, 255, 0.14); }
    .result-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0.2rem 0 0.2rem 0;
    }
    .result-high { color: #2ea043; }
    .result-low { color: #d29922; }
    .muted {
        opacity: 0.7;
        font-size: 0.85rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        padding: 10px 12px;
        border-radius: 10px;
    }
    /* Keep both ESG pillar cards at the same height in Tab 2. */
    .st-key-esg-social-card [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-esg-governance-card [data-testid="stVerticalBlockBorderWrapper"] {
        min-height: 220px;
        height: 220px;
        box-sizing: border-box;
    }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
    /* Compact 14-construct badge grid for Tab 1 Live Dashboard */
    .construct-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 6px;
        margin-top: 4px;
        margin-bottom: 8px;
    }
    .c-card {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.22);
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


# -----------------------------
# LOAD MODEL AND PROJECT FILES
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "champion_classifier.joblib")

    with open(BASE_DIR / "model_metadata.json", "r", encoding="utf-8") as file:
        metadata = json.load(file)

    with open(BASE_DIR / "survey_questions.json", "r", encoding="utf-8") as file:
        questions = json.load(file)

    return model, metadata, questions


try:
    model, metadata, QUESTIONS = load_artifacts()
    FEATURE_ORDER = metadata["feature_order"]
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info(
        "Make sure app.py, champion_classifier.joblib, "
        "model_metadata.json, and survey_questions.json are in the same folder."
    )
    st.stop()


# -----------------
# SURVEY STRUCTURE
# -----------------
CONSTRUCTS = [
    (
        "Human Resource Management",
        "HRM",
        [
            ("HJD", "Job Design", ["HJD1", "HJD2", "HJD3"]),
            ("HSE", "Selection and Hiring", ["HSE1", "HSE2", "HSE3", "HSE4", "HSE5", "HSE6"]),
            ("HTR", "Training and Development", ["HTR1", "HTR2", "HTR3", "HTR4"]),
            ("HPA", "Performance Appraisal", ["HPA1", "HPA2", "HPA3", "HPA4"]),
            ("HCO", "Compensation and Rewards", ["HCO1", "HCO2", "HCO3", "HCO4"]),
            ("HCIS", "Communication and Information Sharing", ["HCIS1", "HCIS2", "HCIS3", "HCIS4", "HCIS5", "HCIS6"]),
        ],
    ),
    (
        "Entrepreneurial Orientation",
        "EO",
        [
            ("EINN", "Innovativeness", ["EINN1", "EINN2", "EINN3"]),
            ("EPRO", "Proactiveness", ["EPRO1", "EPRO2", "EPRO3"]),
            ("ERT", "Risk-Taking", ["ERT1", "ERT2", "ERT3"]),
        ],
    ),
    (
        "Organizational Innovation",
        "OI",
        [
            ("OIMI", "Managerial Innovation", ["OIMI1", "OIMI2", "OIMI3", "OIMI4", "OIMI5"]),
            ("OIDI", "Product Innovation", ["OIDI1", "OIDI2", "OIDI3", "OIDI4"]),
            ("OICI", "Process Innovation", ["OICI1", "OICI2", "OICI3", "OICI4", "OICI5", "OICI6"]),
        ],
    ),
    (
        "Managerial Ties",
        "MT",
        [
            ("MTM", "Ties with Business Managers", ["MTM1", "MTM2", "MTM3"]),
            ("MTG", "Ties with Government and Institutions", ["MTG1", "MTG2", "MTG3"]),
        ],
    ),
]

CONSTRUCT_LABELS = {
    code: title
    for _, _, group in CONSTRUCTS
    for code, title, _ in group
}

CONSTRUCT_ITEMS = {
    code: items
    for _, _, group in CONSTRUCTS
    for code, _, items in group
}

LIKERT_LABELS = {
    1: "Very Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very High",
}

DOMAIN_GROUPS = {
    "HRM": ["HJD", "HSE", "HTR", "HPA", "HCO", "HCIS"],
    "EO": ["EINN", "EPRO", "ERT"],
    "OI": ["OIMI", "OIDI", "OICI"],
    "MT": ["MTM", "MTG"],
}

DOMAIN_NAMES = {short: name for name, short, _ in CONSTRUCTS}

# ESG mapping: HRM -> Social (S); EO, OI, MT -> Governance (G)
DOMAIN_PILLAR = {
    "HRM": "Social (S)",
    "EO": "Governance (G)",
    "OI": "Governance (G)",
    "MT": "Governance (G)",
}

DOMAIN_ICONS = {"HRM": "👥", "EO": "🚀", "OI": "💡", "MT": "🤝"}

CONSTRUCT_DOMAIN = {
    code: domain
    for domain, codes in DOMAIN_GROUPS.items()
    for code in codes
}

# Strongest predictors reported for the Champion XGBoost model
KEY_PREDICTORS = ["MTG", "MTM", "EPRO", "OIDI", "HSE"]

TOP_DRIVERS = {
    "MTG": ("Ties w/ Government (MTG)", "Gov"),
    "MTM": ("Ties w/ Managers (MTM)", "Gov"),
    "EPRO": ("Proactiveness (EPRO)", "Gov"),
    "OIDI": ("Product Innovation (OIDI)", "Gov"),
    "HSE": ("HR Selection (HSE)", "Soc"),
}

# Champion model test-set results.
TEST_METRICS = {
    "accuracy": 0.831,
    "precision": 0.917,
    "recall": 0.710,
    "f1": 0.800,
    "roc_auc": 0.905,
}
CONFUSION = {"TN": 32, "FP": 2, "FN": 9, "TP": 22}

ALL_QUESTION_CODES = [
    item
    for _, _, group in CONSTRUCTS
    for _, _, items in group
    for item in items
]

missing_questions = [item for item in ALL_QUESTION_CODES if item not in QUESTIONS]
missing_features = [item for item in FEATURE_ORDER if item not in CONSTRUCT_ITEMS]

if missing_questions:
    st.error(
        "Question codes missing from survey_questions.json: "
        + ", ".join(missing_questions)
    )
    st.stop()

if missing_features:
    st.error(
        "Model features are not mapped in the app: "
        + ", ".join(missing_features)
    )
    st.stop()

if len(ALL_QUESTION_CODES) != 57 or len(FEATURE_ORDER) != 14:
    st.warning(
        f"Expected 57 survey indicators and 14 model inputs. "
        f"Found {len(ALL_QUESTION_CODES)} indicators and "
        f"{len(FEATURE_ORDER)} model inputs."
    )


# ----------------------------
# SESSION STATE AND CALLBACKS
# ----------------------------
for question_code in ALL_QUESTION_CODES:
    if question_code not in st.session_state:
        st.session_state[question_code] = 3

for domain_code in DOMAIN_GROUPS:
    st.session_state.setdefault(f"fill_{domain_code}", 3)

if "active_profile" not in st.session_state:
    st.session_state["active_profile"] = "Custom (default answers = 3)"


def set_all_items(value, profile_name):
    """Callback: set every one of the 57 items to the same Likert value."""
    for code in ALL_QUESTION_CODES:
        st.session_state[code] = value
    for domain_code in DOMAIN_GROUPS:
        st.session_state[f"fill_{domain_code}"] = value
    st.session_state["active_profile"] = profile_name


def set_domain_items(domain_code):
    """Callback: set every item in one domain to the value chosen in its quick-fill box."""
    value = st.session_state[f"fill_{domain_code}"]
    for construct_code in DOMAIN_GROUPS[domain_code]:
        for item in CONSTRUCT_ITEMS[construct_code]:
            st.session_state[item] = value
    st.session_state["active_profile"] = "Custom"


def mark_custom():
    st.session_state["active_profile"] = "Custom"


# ---------------------
# PREDICTION FUNCTIONS
# ---------------------
def calculate_construct_scores():
    scores = {}
    for construct_code, item_codes in CONSTRUCT_ITEMS.items():
        scores[construct_code] = float(
            np.mean([st.session_state[item] for item in item_codes])
        )
    return scores


def make_model_input(scores):
    return pd.DataFrame(
        [[scores[feature] for feature in FEATURE_ORDER]],
        columns=FEATURE_ORDER,
    )


def predict_result(input_frame):
    prediction = int(model.predict(input_frame)[0])
    probability = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_frame)[0]
        classes = list(model.classes_)
        if 1 in classes:
            probability = float(probabilities[classes.index(1)])

    return prediction, probability


def result_label(prediction):
    if prediction == 1:
        return "High Organizational Performance"
    return "Low / Moderate Organizational Performance"


def probability_text(probability):
    if probability is None:
        return "Not available"
    return f"{probability * 100:.1f}%"


def get_question_text(question_code):
    value = QUESTIONS.get(question_code, question_code)
    if isinstance(value, dict):
        value = value.get("text", question_code)
    return str(value)


def get_feature_importances():
    """Read XGBoost gain importances from the saved pipeline, if available."""
    try:
        estimator = model.steps[-1][1] if hasattr(model, "steps") else model
        values = estimator.feature_importances_
        return {feature: float(v) for feature, v in zip(FEATURE_ORDER, values)}
    except Exception:
        return None


def score_level(score):
    """Describe a 1-5 mean score using the survey's own Likert wording."""
    return LIKERT_LABELS[int(min(max(round(score), 1), 5))]


FEATURE_IMPORTANCE = get_feature_importances()

classifier_name = metadata.get("classifier", type(model).__name__)
if isinstance(classifier_name, str):
    classifier_name = classifier_name.replace("_", " ")


# ------------------------------------
# SIDEBAR: MODEL CARD + DEMO PROFILES
# ------------------------------------
with st.sidebar:
    st.title("📊 EcoGov Analytics")
    st.caption("Malaysian SME Performance Predictor")

    st.divider()

    st.subheader("⚡ Demo profiles")
    st.caption(
        "Fill all 57 answers in one click. These match the reload "
        "verification profiles in our report (Table 9.2)."
    )

    st.button(
        "🔴 Weak firm (all answers = 2)",
        on_click=set_all_items,
        args=(2, "Weak firm (all = 2)"),
        key="preset_weak",
        use_container_width=True,
    )
    st.button(
        "🟡 Average firm (all answers = 3)",
        on_click=set_all_items,
        args=(3, "Average firm (all = 3)"),
        key="preset_avg",
        use_container_width=True,
    )
    st.button(
        "🟢 Strong firm (all answers = 4)",
        on_click=set_all_items,
        args=(4, "Strong firm (all = 4)"),
        key="preset_strong",
        use_container_width=True,
    )
    st.button(
        "↺ Reset assessment",
        on_click=set_all_items,
        args=(3, "Custom (default answers = 3)"),
        key="preset_reset",
        use_container_width=True,
    )

    st.caption(f"Current profile: **{st.session_state['active_profile']}**")

    st.divider()

    st.subheader("🏆 Champion model")
    st.markdown(f"**{classifier_name}** · Set B (14 constructs)")
    st.caption("StandardScaler + XGBClassifier pipeline, tuned with 5-fold GridSearchCV")

    metric_left, metric_right = st.columns(2)
    with metric_left:
        st.metric(
            "Accuracy",
            f"{TEST_METRICS['accuracy'] * 100:.1f}%",
            help="Share of all 65 test firms that were classified correctly.",
        )
        st.metric(
            "Precision",
            f"{TEST_METRICS['precision'] * 100:.1f}%",
            help="When the model predicted High OP, how often was it right?",
        )
    with metric_right:
        st.metric(
            "ROC-AUC",
            f"{TEST_METRICS['roc_auc']:.3f}",
            help="Area under the ROC curve. 0.5 = random guess, 1.0 = perfect separation.",
        )
        st.metric(
            "F1-Score",
            f"{TEST_METRICS['f1']:.3f}",
            help="Harmonic mean of precision and recall.",
        )

    st.caption("Unseen test set: 65 firms · Accuracy 95% CI: 73.8%–90.8%")

    st.divider()
    st.caption("EcoGov Analytics (Aiman, Mimi, Aqiel, Ajwad, Kezya)")
    st.caption("Instrument sources: Zakaria (2017); Zakaria et al. (2021)")
    st.caption("BSD3523 · Machine Learning Project")


# -------
# HEADER
# -------
st.title("EcoGov Analytics")
st.markdown(
    '<div class="hero-subtitle">'
    "Predicting Malaysian SME performance from Human Resource Management, Entrepreneurial "
    "Orientation, Organizational Innovation and Managerial Ties"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    '<span class="pill pill-social">🌱 Social (S): Human Resource Management</span>'
    '<span class="pill pill-gov">🏛️ Governance (G): Entrepreneurial Orientation · Organizational Innovation · Managerial Ties</span>'
    '<span class="pill">57 survey items → 14 constructs</span>'
    '<span class="pill">Champion XGBoost</span>',
    unsafe_allow_html=True,
)

tab_assess, tab_results, tab_about = st.tabs(
    ["📝 1. Assessment", "📈 2. Prediction Results", "ℹ️ 3. About the Model"]
)


# ---------------------------------------------------------
# TAB 1: ASSESSMENT (Compact One-Screen Side-by-Side Layout)
# ---------------------------------------------------------
with tab_assess:
    left_panel, right_panel = st.columns([1.25, 1.35], gap="medium")

    with left_panel:
        st.markdown("#### 1. SME Assessment (57 Questions)")
        domain_tabs = st.tabs(
            [
                f"{DOMAIN_ICONS[short]} {short} ({sum(len(i) for _, _, i in group)})"
                for _, short, group in CONSTRUCTS
            ]
        )

        for domain_tab, (domain_name, short_name, group) in zip(domain_tabs, CONSTRUCTS):
            with domain_tab:
                # Fixed-height scrollable box aligned with the right dashboard
                with st.container(height=550, border=True):
                    # Compact domain quick-fill bar at the top
                    qf_col1, qf_col2 = st.columns([1.6, 1.0])
                    with qf_col1:
                        st.select_slider(
                            f"Quick-fill {short_name}",
                            options=[1, 2, 3, 4, 5],
                            format_func=lambda v: f"{v} · {LIKERT_LABELS[v]}",
                            key=f"fill_{short_name}",
                        )
                    with qf_col2:
                        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
                        st.button(
                            f"Apply to {short_name}",
                            on_click=set_domain_items,
                            args=(short_name,),
                            key=f"apply_{short_name}",
                            use_container_width=True,
                        )

                    for idx_c, (construct_code, construct_title, item_codes) in enumerate(group):
                        key_flag = " ⭐" if construct_code in KEY_PREDICTORS else ""
                        with st.expander(
                            f"{construct_title} ({construct_code}) · {len(item_codes)} items{key_flag}",
                            expanded=(idx_c == 0),
                        ):
                            for question_code in item_codes:
                                st.select_slider(
                                    label=f"**{question_code}:** {get_question_text(question_code)}",
                                    options=[1, 2, 3, 4, 5],
                                    format_func=lambda value: f"{value} - {LIKERT_LABELS[value]}",
                                    key=question_code,
                                    on_change=mark_custom,
                                )

    with right_panel:
        st.markdown("#### 2. Live Prediction & ESG Dashboard")
        live_panel = st.empty()


# ---------------------------------------------------------
# CALCULATE MODEL OUTPUT FROM THE LATEST ANSWERS
# ---------------------------------------------------------
construct_scores = calculate_construct_scores()
model_input = make_model_input(construct_scores)
prediction, high_probability = predict_result(model_input)

domain_scores = {
    domain_code: float(
        np.mean([construct_scores[item] for item in DOMAIN_GROUPS[domain_code]])
    )
    for domain_code in DOMAIN_GROUPS
}

social_score = domain_scores["HRM"]
governance_score = float(
    np.mean([construct_scores[c] for d in ("EO", "OI", "MT") for c in DOMAIN_GROUPS[d]])
)

result_css = "result-high" if prediction == 1 else "result-low"
result_icon = "🟢" if prediction == 1 else "🟠"


# Fill the right-hand Live Dashboard in Tab 1 with the latest predictions
with live_panel.container():
    prob_val = high_probability if high_probability is not None else 0.0

    # Top row: Matched height cards + 4-Domain Bar Chart
    r_top1, r_top2 = st.columns([0.95, 1.20], gap="small")

    with r_top1:
        with st.container(height=255, border=True):
            if prediction == 1:
                st.success("**Predicted: High OP (1)**")
            else:
                st.warning("**Predicted: Low/Mod OP (0)**")

            st.metric(
                label="High-OP Probability",
                value=probability_text(high_probability),
                delta="≥ 50% cutoff" if prob_val >= 0.5 else "< 50% cutoff",
            )
            st.progress(min(max(prob_val, 0.0), 1.0))

    with r_top2:
        with st.container(height=255, border=True):
            st.caption("**4-Domain ESG Profile (1–5 Scale)**")
            domain_avgs = pd.DataFrame(
                {
                    "Domain": ["HRM(S)", "EO(G)", "OI(G)", "MT(G)"],
                    "Score": [
                        domain_scores["HRM"],
                        domain_scores["EO"],
                        domain_scores["OI"],
                        domain_scores["MT"],
                    ],
                }
            ).set_index("Domain")
            st.bar_chart(domain_avgs, height=190)

    # Middle row: All 14 Auto-Calculated Construct Scores (zero scrolling)
    st.caption("**All 14 Auto-Calculated Construct Scores (Model Inputs)**")
    cards_html = '<div class="construct-grid">'
    for feat in FEATURE_ORDER:
        val = construct_scores[feat]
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
            (code, TOP_DRIVERS[code][0], TOP_DRIVERS[code][1], construct_scores[code])
            for code in TOP_DRIVERS
            if construct_scores[code] < 3.5
        ]
        if low_drivers:
            low_drivers.sort(key=lambda x: x[3])
            items_str = " &nbsp;|&nbsp; ".join(
                [f"**{name}** ({pillar}): `{score:.2f}`" for _, name, pillar, score in low_drivers[:3]]
            )
            st.markdown(items_str)
        else:
            st.markdown("✅ All top 5 drivers (**MTG, MTM, EPRO, OIDI, HSE**) are strong (≥ 3.50).")


# --------------------------
# TAB 2: PREDICTION RESULTS
# --------------------------
with tab_results:
    st.subheader("Prediction Results")
    st.caption(f"Profile: {st.session_state['active_profile']}")

    with st.container(border=True):
        res_left, res_mid, res_right = st.columns([1.8, 1, 1], gap="large")

        with res_left:
            st.markdown('<div class="muted">Predicted class</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="result-title {result_css}">{result_icon} '
                f"{result_label(prediction)}</div>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Class {prediction} · "
                + ("1 = High OP" if prediction == 1 else "0 = Low/Moderate OP")
            )

        with res_mid:
            st.metric(
                "Probability of High OP",
                probability_text(high_probability),
                help="predict_proba() output for class 1 (High OP). "
                "The model predicts High OP when this is 50% or more.",
            )

        with res_right:
            st.metric(
                "Average of 14 constructs",
                f"{np.mean(list(construct_scores.values())):.2f} / 5",
            )

        if high_probability is not None:
            st.progress(min(max(high_probability, 0.0), 1.0))

    st.caption(
        "This is a predictive association learned from survey data of 321 "
        "Malaysian manufacturing SMEs. It does not show that any practice "
        "causes higher performance."
    )

    dashboard_left, dashboard_right = st.columns([1, 1.15], gap="large")

    with dashboard_left:
        st.markdown("#### 🌍 ESG pillar view")
        esg_left, esg_right = st.columns(2, gap="large")
        with esg_left:
            with st.container(border=True, key="esg-social-card"):
                st.markdown("**🌱 Social (S)**: HRM")
                st.metric("HRM average", f"{social_score:.2f} / 5", help="Mean of HJD, HSE, HTR, HPA, HCO, HCIS.")
                st.caption(f"Level: {score_level(social_score)}")
        with esg_right:
            with st.container(border=True, key="esg-governance-card"):
                st.markdown("**🏛️ Governance (G)**: EO, OI, and MT")
                st.metric(
                    "EO + OI + MT average",
                    f"{governance_score:.2f} / 5",
                    help="Mean of the 8 Governance constructs (EINN, EPRO, ERT, OIMI, OIDI, OICI, MTM, MTG).",
                )
                st.caption(f"Level: {score_level(governance_score)}")

    with dashboard_right:
        st.markdown("#### 📊 Domain profile")
        st.caption("Average score of each survey domain on the 1–5 scale.")
        with st.container(border=True):
            for domain_code, domain_score in domain_scores.items():
                label_col, bar_col, value_col = st.columns([1.6, 3, 0.8])
                with label_col:
                    st.markdown(
                        f"{DOMAIN_ICONS[domain_code]} **{DOMAIN_NAMES[domain_code]}**  \n"
                        f'<span class="muted">{DOMAIN_PILLAR[domain_code]}</span>',
                        unsafe_allow_html=True,
                    )
                with bar_col:
                    st.progress(min(max(domain_score / 5.0, 0.0), 1.0))
                with value_col:
                    st.markdown(f"**{domain_score:.2f}** / 5")

    st.markdown("#### ⭐ Key predictors in the Champion model")
    st.caption(
        "The five constructs with the highest XGBoost importance in our report "
        "(MTG, MTM, EPRO, OIDI, HSE), with this firm's current scores. Importance "
        "shows how much the model relies on a feature, not a causal effect."
    )
    key_cols = st.columns(len(KEY_PREDICTORS))
    for col, code in zip(key_cols, KEY_PREDICTORS):
        with col:
            importance_note = (
                f"Model importance: {FEATURE_IMPORTANCE[code]:.3f}"
                if FEATURE_IMPORTANCE
                else ""
            )
            st.metric(
                code,
                f"{construct_scores[code]:.2f}",
                help=f"{CONSTRUCT_LABELS[code]}. {importance_note}",
            )
            st.caption(CONSTRUCT_LABELS[code])

    st.markdown("#### 🧮 All 14 model inputs")
    st.caption(
        "These construct means are sent to the model in this exact order "
        "(from model_metadata.json)."
    )
    table = pd.DataFrame(
        {
            "Order": range(1, len(FEATURE_ORDER) + 1),
            "Code": FEATURE_ORDER,
            "Construct": [CONSTRUCT_LABELS[c] for c in FEATURE_ORDER],
            "Domain": [CONSTRUCT_DOMAIN[c] for c in FEATURE_ORDER],
            "ESG pillar": [DOMAIN_PILLAR[CONSTRUCT_DOMAIN[c]] for c in FEATURE_ORDER],
            "Score (1–5)": [construct_scores[c] for c in FEATURE_ORDER],
            "Model importance": [
                FEATURE_IMPORTANCE[c] if FEATURE_IMPORTANCE else np.nan
                for c in FEATURE_ORDER
            ],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        height=35 * (len(table) + 1) + 3,
        column_config={
            "Score (1–5)": st.column_config.ProgressColumn(
                "Score (1–5)", min_value=1.0, max_value=5.0, format="%.2f"
            ),
            "Model importance": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.markdown("#### 🔍 Constructs to review")
    st.caption(
        "The three lowest construct scores for this firm. They are areas to "
        "examine, not proven causes of organizational performance."
    )
    lowest_constructs = sorted(construct_scores.items(), key=lambda item: item[1])[:3]
    low_cols = st.columns(3)
    for col, (construct_code, score) in zip(low_cols, lowest_constructs):
        with col:
            st.metric(
                f"{CONSTRUCT_LABELS[construct_code]} ({construct_code})",
                f"{score:.2f} / 5",
            )

    st.divider()

    export_data = {code: [st.session_state[code]] for code in ALL_QUESTION_CODES}
    export_data.update(
        {f"{code}_score": [construct_scores[code]] for code in FEATURE_ORDER}
    )
    export_data["predicted_class"] = [prediction]
    if high_probability is not None:
        export_data["high_op_probability"] = [high_probability]
    export_frame = pd.DataFrame(export_data)

    st.download_button(
        label="⬇️ Download assessment results (CSV)",
        data=export_frame.to_csv(index=False).encode("utf-8"),
        file_name="ecogov_assessment_results.csv",
        mime="text/csv",
    )


# -----------------------
# TAB 3: ABOUT THE MODEL
# -----------------------
with tab_about:
    st.subheader("About the Model")

    about_left, about_right = st.columns(2, gap="large")

    with about_left:
        st.markdown("#### How a prediction is made")
        st.markdown(
            "1. The respondent answers **57 Likert statements** (1–5).\n"
            "2. The app averages them into **14 construct means** "
            "(HRM 6, EO 3, OI 3, MT 2).\n"
            "3. The 14 means are arranged in the feature order saved in "
            "`model_metadata.json` (HJD → MTG).\n"
            "4. The saved pipeline applies **StandardScaler**, then the "
            "**XGBoost** classifier.\n"
            "5. The app shows the predicted class (1 = High OP, 0 = Low/Moderate OP) "
            "and the probability of High OP."
        )

    with about_right:
        st.markdown("#### Training summary")
        st.markdown(
            "- **Data:** 321 West Malaysian manufacturing SMEs (Zakaria et al., 2021)\n"
            "- **Target:** OP_Class, High OP if the mean of 19 OP items ≥ 3.0\n"
            "- **Split:** 80/20 stratified hold-out (256 train / 65 test)\n"
            "- **Models compared:** Logistic Regression, Random Forest, XGBoost, SVM, MLP (ANN)\n"
            "- **Tuning:** 5-fold Stratified GridSearchCV on the training set\n"
            "- **Champion:** XGBoost on Set B (all 14 constructs), selected on training CV accuracy"
        )

    perf_left, perf_right = st.columns([1.5, 1], gap="large")

    with perf_left:
        st.markdown("#### Test-set performance (65 unseen firms)")
        metrics_table = pd.DataFrame(
            {
                "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                "Value": [
                    f"{TEST_METRICS['accuracy']:.3f}",
                    f"{TEST_METRICS['precision']:.3f}",
                    f"{TEST_METRICS['recall']:.3f}",
                    f"{TEST_METRICS['f1']:.3f}",
                    f"{TEST_METRICS['roc_auc']:.3f}",
                ],
                "What it means": [
                    "Share of all test firms classified correctly",
                    "When the model predicted High OP, how often it was right",
                    "Of all actual High OP firms, how many the model found",
                    "Harmonic mean of precision and recall",
                    "How well the model separates the two classes (0.5 = random)",
                ],
            }
        )
        st.dataframe(metrics_table, hide_index=True, use_container_width=True)

    with perf_right:
        st.markdown("#### Confusion matrix")
        confusion_table = pd.DataFrame(
            [
                [CONFUSION["TN"], CONFUSION["FP"]],
                [CONFUSION["FN"], CONFUSION["TP"]],
            ],
            index=["Actual 0 (Low/Mod)", "Actual 1 (High)"],
            columns=["Predicted 0", "Predicted 1"],
        )
        st.dataframe(confusion_table, use_container_width=True)
        st.caption(
            "High precision with lower recall: the model rarely labels a "
            "Low/Moderate firm as High OP (2 false positives), but misses some "
            "borderline High OP firms (9 false negatives)."
        )

# -------
# FOOTER
# -------
st.divider()
st.caption(
    "EcoGov Analytics (Aiman, Mimi, Aqiel, Ajwad, Kezya) · "
    "BSD3523 Machine Learning Project · "
    "Instrument sources: Zakaria (2017); Zakaria et al. (2021)"
)
