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

LABELS = {
    "smart_5_raw": ("Reallocated sectors", "Sectors the drive had to remap because they were damaged."),
    "smart_187_raw": ("Uncorrectable errors", "Read errors the drive could not fix."),
    "smart_188_raw": ("Command timeouts", "Commands the drive did not answer in time."),
    "smart_197_raw": ("Pending sectors", "Suspicious sectors waiting to be checked."),
    "smart_199_raw": ("UDMA CRC errors", "Data transfer errors on the cable."),
    "smart_9_raw": ("Power-on hours", "Total hours the drive has been on."),
    "smart_240_raw": ("Head flying hours", "Hours the read head has been flying; close to power-on hours."),
    "smart_4_raw": ("Start/stop count", "How many times the drive spun up and down."),
    "smart_12_raw": ("Power cycle count", "How many times the drive was powered on."),
    "smart_192_raw": ("Power-off retract count", "Emergency head retracts after power loss."),
    "smart_193_raw": ("Load cycle count", "How many times the head was loaded and unloaded."),
    "smart_241_raw": ("Total LBAs written", "Total amount of data written to the drive."),
    "smart_242_raw": ("Total LBAs read", "Total amount of data read from the drive."),
    "smart_1_raw": ("Raw read error rate", "Read error counter (Seagate encodes this value in its own way)."),
    "smart_7_raw": ("Seek error rate", "Head positioning error counter (Seagate encoding)."),
    "smart_194_raw": ("Temperature (C)", "Drive temperature in degrees Celsius."),
}
GROUPS = [
    ("Failure warning signals", ["smart_5_raw", "smart_187_raw", "smart_188_raw", "smart_197_raw", "smart_199_raw"]),
    ("Age and usage", ["smart_9_raw", "smart_240_raw", "smart_4_raw", "smart_12_raw",
                       "smart_192_raw", "smart_193_raw", "smart_241_raw", "smart_242_raw"]),
    ("Vendor-encoded error rates", ["smart_1_raw", "smart_7_raw"]),
    ("Temperature", ["smart_194_raw"]),
]

st.subheader("Enter the SMART raw values of one daily reading")
st.write("Default values are the typical (median) values of the training data. "
         "Hover over the question mark of a field to see what it means.")
default_of = dict(zip(features, imputer.statistics_))
values = {}
for title, names in GROUPS:
    names = [n for n in names if n in default_of]
    st.markdown("**" + title + "**")
    cols = st.columns(3)
    for k, name in enumerate(names):
        label, hint = LABELS[name]
        values[name] = cols[k % 3].number_input(
            label + " (" + name.replace("_raw", "") + ")", min_value=0.0,
            value=float(default_of[name]), step=1.0, format="%.0f", help=hint)
for name in features:
    if name not in values:
        values[name] = st.number_input(name, min_value=0.0, value=float(default_of[name]),
                                       step=1.0, format="%.0f")

if st.button("Predict", type="primary"):
    X = np.array([[values[f] for f in features]], dtype=np.float64)
    Z = scaler.transform(np.log1p(imputer.transform(X)))
    score = float(model.predict_proba(Z)[0, 1])
    replace = score >= threshold

    c1, c2 = st.columns(2)
    c1.metric("Failure-risk score (0-100)", f"{100 * score:.1f}")
    c2.metric("Decision", "Replace / investigate" if replace else "Keep monitoring")
    st.progress(min(max(score, 0.0), 1.0))
    st.warning("The score is NOT a calibrated probability: the model was trained on a "
               "sample with 20 healthy rows per failing row. Use it only to rank risk "
               "and compare with the threshold.")
    st.info(f"Decision threshold: {100 * threshold:.1f} (on the same 0-100 scale), chosen by cost on development data, "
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
