from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ARTIFACT = Path("artifacts/disk_failure_model.npz")


@st.cache_resource
def load_model():
    data = np.load(ARTIFACT, allow_pickle=True)
    return data


st.set_page_config(page_title="Disk Failure Predictor", layout="wide")
st.title("Disk Failure Prediction — 30 Days")
st.caption("Decision-support tool: a higher score means a higher estimated failure risk.")

if not ARTIFACT.exists():
    st.error("Model artifact missing. Run: python src/save_final_model.py")
    st.stop()

model = load_model()
features = model["features"].tolist()

st.subheader("Enter SMART raw values")
values = {}
columns = st.columns(3)
for index, feature in enumerate(features):
    default = float(model["medians"][index])
    values[feature] = columns[index % 3].number_input(feature, value=default)

threshold = float(model["threshold"])
if st.button("Predict", type="primary"):
    X = np.array([[values[feature] for feature in features]], dtype=np.float64)
    X = np.where(np.isnan(X), model["medians"], X)
    X_scaled = (X - model["mean"]) / model["std"]
    Xb = np.column_stack([np.ones(len(X_scaled)), X_scaled])
    z = np.clip(Xb @ model["weights"], -500, 500)
    score = float(1.0 / (1.0 + np.exp(-z))[0])

    failed = score >= threshold
    col1, col2 = st.columns(2)
    col1.metric("Failure-risk score", f"{score:.3f}", "higher means more risk")
    col2.metric("Decision", "Replace / investigate" if failed else "Keep monitoring")

    st.progress(min(max(score, 0.0), 1.0))
    st.warning("The score is not a calibrated probability.")
    st.info(f"Threshold: {threshold:.3f}. False negatives are assumed 10× more costly than false positives.")
