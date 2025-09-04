import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# -------------------------------
# Config
# -------------------------------
BACKEND_URL = "http://127.0.0.1:8000"  # FastAPI backend

st.set_page_config(page_title="SEPSIS GUARD", page_icon="🩺", layout="wide")

st.title("🩺 SEPSIS GUARD – Early Sepsis Detection & Monitoring")
st.markdown("### Predicting sepsis risk up to **6 hours in advance** from vitals and lab reports")

# -------------------------------
# Sidebar – Demo patient selector
# -------------------------------
st.sidebar.header("👤 Demo Patients")
demo_patients = {
    "Stable Patient": {"heart_rate": 80, "map": 85, "lactate": 1.0, "wbc": 7.5},
    "Evolving Sepsis": {"heart_rate": 110, "map": 60, "lactate": 3.4, "wbc": 14.2},
    "Septic Shock": {"heart_rate": 130, "map": 55, "lactate": 4.8, "wbc": 18.0},
}
choice = st.sidebar.radio("Choose Demo Patient", list(demo_patients.keys()))
demo_data = demo_patients[choice]

# -------------------------------
# File uploader – Report Scanner
# -------------------------------
st.subheader("📄 Upload Lab Report")
uploaded = st.file_uploader("Upload a PDF/Image lab report", type=["pdf", "png", "jpg", "jpeg"])

if uploaded:
    res = requests.post(f"{BACKEND_URL}/scan-report", files={"file": uploaded.getvalue()})
    if res.status_code == 200:
        scan_data = res.json()["structured_data"]
        st.success("Report scanned successfully ✅")
        st.write("Extracted values:")
        st.json(scan_data)
        input_data = scan_data
    else:
        st.error("Error scanning report. Using demo patient data.")
        input_data = demo_data
else:
    st.info("Using demo patient data (select from sidebar).")
    st.json(demo_data)
    input_data = demo_data

# -------------------------------
# Prediction
# -------------------------------
st.subheader("📊 Sepsis Risk Prediction")

if st.button("🔮 Predict Risk"):
    pred = requests.post(f"{BACKEND_URL}/predict", json=input_data).json()
    risk = pred["risk_score"]
    tier = pred["tier"]

    st.metric("Sepsis Risk Score", f"{risk:.2f}", tier)

    # Gauge-like visualization
    gauge_df = pd.DataFrame({"risk": [risk]})
    fig = px.bar(
        gauge_df,
        x=[0.0, 0.5, 1.0],
        y=[0.2, 0.2, 0.2],
        orientation="h",
        text=[f"{risk:.2f}", "", ""],
        range_x=[0, 1],
        height=150
    )
    fig.update_traces(marker_color=["green", "orange", "red"], textposition="inside")
    st.plotly_chart(fig, use_container_width=True)

    # ---------------------------
    # Explainability
    # ---------------------------
    st.subheader("🧠 Why this prediction?")
    exp = requests.post(f"{BACKEND_URL}/explain", json=input_data).json()
    st.write("Top-5 contributors to risk:")
    st.json(exp)

# -------------------------------
# What-if Simulation
# -------------------------------
st.subheader("⚡ What-if Simulation (Adjust Vitals)")

col1, col2, col3 = st.columns(3)

with col1:
    new_map = st.slider("MAP (mmHg)", 40, 110, int(input_data.get("map", 70)))
with col2:
    new_lactate = st.slider("Lactate (mmol/L)", 0.5, 6.0, float(input_data.get("lactate", 1.5)), step=0.1)
with col3:
    new_hr = st.slider("Heart Rate (bpm)", 50, 160, int(input_data.get("heart_rate", 90)))

sim_data = input_data.copy()
sim_data.update({"map": new_map, "lactate": new_lactate, "heart_rate": new_hr})

if st.button("⚖️ Recalculate with Adjusted Values"):
    sim_pred = requests.post(f"{BACKEND_URL}/predict", json=sim_data).json()
    st.metric("New Risk Score", f"{sim_pred['risk_score']:.2f}", sim_pred["tier"])
