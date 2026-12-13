from pathlib import Path

import joblib
import numpy as np
import streamlit as st

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "final_logreg.joblib"

st.set_page_config(page_title="Disk Failure Predictor", layout="wide")
st.title("Disk Failure Prediction (next 30 days)")
st.caption("Decision-support tool for Seagate ST12000NM0008 drives. "
           "Data: Backblaze Drive Stats, Q2 2026 (credit: Backblaze).")

if not ARTIFACT.exists():
    st.error("Model file missing. Run: python src/final_eval_external.py")
    st.stop()


@st.cache_resource
def load_artifact():
    return joblib.load(ARTIFACT)


art = load_artifact()
features = art["features"]
imputer, scaler, model = art["imputer"], art["scaler"], art["model"]
threshold = float(art["threshold"])
defaults = imputer.statistics_

st.subheader("Enter the SMART raw values of one daily reading")
st.write("Default values are the typical (median) values of the training data.")
values = {}
cols = st.columns(3)
for i, name in enumerate(features):
    values[name] = cols[i % 3].number_input(
        name, min_value=0.0, value=float(defaults[i]), step=1.0, format="%.0f")

if st.button("Predict", type="primary"):
    X = np.array([[values[f] for f in features]], dtype=np.float64)
    Z = scaler.transform(np.log1p(imputer.transform(X)))
    score = float(model.predict_proba(Z)[0, 1])
    replace = score >= threshold

    c1, c2 = st.columns(2)
    c1.metric("Failure-risk score", f"{score:.3f}")
    c2.metric("Decision", "Replace / investigate" if replace else "Keep monitoring")
    st.progress(min(max(score, 0.0), 1.0))
    st.warning("The score is NOT a calibrated probability: the model was trained on a "
               "sample with 20 healthy rows per failing row. Use it only to rank risk "
               "and compare with the threshold.")
    st.info(f"Decision threshold: {threshold:.3f}, chosen by cost on development data, "
            "assuming a missed failure costs 10 times a false alarm.")

with st.expander("Limitations (read before using)"):
    st.markdown(
        "- Built and validated for one drive model (ST12000NM0008) and one quarter.\n"
        "- On another model (ST8000NM0055) the ranking held (ROC-AUC 0.86) but the same "
        "threshold flagged 29% of healthy drives. Do not use it for other models.\n"
        "- Most alerts are false alarms: precision on rows was about 14% in "
        "cross-validation.\n"
        "- About a third of failing drives (38 of 116) never got an alert; some failures "
        "show no SMART warning at all.\n"
        "- A drive that stops reporting SMART values can fail silently (13 such rows in "
        "our data).")
