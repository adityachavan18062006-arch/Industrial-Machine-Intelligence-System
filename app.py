
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model_bundle.joblib"
IMPORTANCE_PATH = BASE_DIR / "reports" / "feature_importance.csv"
METRICS_PATH = BASE_DIR / "reports" / "model_comparison.csv"

st.set_page_config(
    page_title="Industrial AI | Predictive Maintenance",
    page_icon="🏭",
    layout="wide"
)


# ==========================================
# CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: #e5e7eb;
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
}

h1, h2, h3 {
    color: #38bdf8 !important;
}

p, label, span {
    color: #d1d5db;
}

div[data-testid="stMetric"] {
    background: #142238;
    border: 1px solid #263c58;
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    background: #0284c7;
    color: white;
    border: none;
    border-radius: 9px;
    height: 48px;
    font-weight: bold;
}

div.stButton > button:hover {
    background: #0369a1;
    color: white;
    border: 1px solid #38bdf8;
}

hr {
    border-color: #263c58;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


bundle = load_model()

model = bundle["model"]
threshold = float(bundle["threshold"])


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏭 INDUSTRIAL AI")

st.sidebar.markdown("---")

st.sidebar.success("SYSTEM ONLINE")

st.sidebar.write("**Model:** Random Forest")
st.sidebar.write("**Decision Threshold:** {:.4f}".format(threshold))
st.sidebar.write("**Dataset:** UCI AI4I 2020")

st.sidebar.markdown("---")

st.sidebar.info(
    "Predictive maintenance prototype "
    "powered by Machine Learning."
)


# ==========================================
# HEADER
# ==========================================

st.title("INDUSTRIAL MACHINE INTELLIGENCE")

st.markdown(
    "### AI-Powered Predictive Maintenance System"
)

st.caption(
    "Machine monitoring | Failure prediction | Explainable AI"
)

st.markdown("---")

st.warning(
    "Educational prototype based on synthetic data. "
    "Not validated for real industrial or safety-critical decisions."
)


# ==========================================
# KPI CARDS
# ==========================================

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("MODEL", "Random Forest")

with col2:
    st.metric("TEST ACCURACY", "96.1%")

with col3:
    st.metric("TEST RECALL", "85.29%")

with col4:
    st.metric("ROC-AUC", "96.79%")


st.markdown("---")


# ==========================================
# SENSOR INPUTS
# ==========================================

st.header("⚙️ MACHINE SENSOR CONTROL PANEL")

st.write("Enter machine sensor measurements below.")

col1, col2 = st.columns(2)

with col1:

    machine_type = st.selectbox(
        "Machine Type",
        ["L", "M", "H"]
    )

    air_temperature = st.number_input(
        "Air Temperature (K)",
        min_value=295.0,
        max_value=305.0,
        value=300.0,
        step=0.1
    )

    process_temperature = st.number_input(
        "Process Temperature (K)",
        min_value=305.0,
        max_value=315.0,
        value=310.0,
        step=0.1
    )


with col2:

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=1000,
        max_value=3000,
        value=1500
    )

    torque = st.number_input(
        "Torque (Nm)",
        min_value=3.0,
        max_value=80.0,
        value=40.0,
        step=0.1
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=100
    )


# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 ANALYZE MACHINE", use_container_width=True):

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    probability = float(model.predict_proba(input_data)[0][1])

    prediction = int(probability >= threshold)

    st.markdown("---")

    st.header("📊 PREDICTION RESULTS")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "FAILURE PROBABILITY",
            f"{probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "DECISION THRESHOLD",
            f"{threshold * 100:.2f}%"
        )

    st.progress(probability)

    if prediction == 1:

        st.error(
            "⚠️ POTENTIAL FAILURE ALERT"
        )

        st.write(
            "The model estimates a failure probability "
            "at or above the selected threshold."
        )

    else:

        st.success(
            "✅ NO FAILURE ALERT AT SELECTED THRESHOLD"
        )

        st.write(
            "The model estimates a failure probability "
            "below the selected threshold."
        )

    st.caption(
        "This is a model estimate, not a confirmed machine diagnosis."
    )

    # Save prediction in session history
    st.session_state.history.append({
        "Machine Type": machine_type,
        "Probability (%)": round(probability * 100, 2),
        "Prediction": "Failure Alert" if prediction else "No Alert"
    })


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

st.markdown("---")

st.header("📈 EXPLAINABLE AI ANALYSIS")

if IMPORTANCE_PATH.exists():

    importance_df = pd.read_csv(IMPORTANCE_PATH)

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=True
    )

    st.bar_chart(
        importance_df.set_index("Feature")["Importance"],
        horizontal=True
    )

    st.caption(
        "Permutation importance measures the change in "
        "average precision when a feature is shuffled."
    )


# ==========================================
# MODEL COMPARISON
# ==========================================

st.markdown("---")

st.header("🧠 MODEL PERFORMANCE COMPARISON")

if METRICS_PATH.exists():

    metrics_df = pd.read_csv(METRICS_PATH)

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PREDICTION HISTORY
# ==========================================

st.markdown("---")

st.header("📋 PREDICTION HISTORY")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("CLEAR HISTORY"):
        st.session_state.history = []
        st.rerun()

else:

    st.info(
        "No predictions yet. Analyze a machine to create history."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "INDUSTRIAL MACHINE INTELLIGENCE SYSTEM | "
    "AI & DATA SCIENCE PROJECT"
)

