from pathlib import Path

import numpy as np

ARTIFACT = Path("artifacts/disk_failure_model.npz")
APP = Path("app/app.py")

assert ARTIFACT.exists(), "Model artifact is missing"
assert APP.exists(), "Streamlit app is missing"

model = np.load(ARTIFACT, allow_pickle=True)
features = model["features"].tolist()
assert len(features) == 16
assert model["weights"].shape == (17,)
assert model["mean"].shape == (16,)
assert model["std"].shape == (16,)
assert model["medians"].shape == (16,)

X = np.array([model["medians"]], dtype=np.float64)
X_scaled = (X - model["mean"]) / model["std"]
Xb = np.column_stack([np.ones(len(X_scaled)), X_scaled])
z = np.clip(Xb @ model["weights"], -500, 500)
score = float(1.0 / (1.0 + np.exp(-z))[0])
assert 0 <= score <= 1

print("smoke test: OK")
print("features:", len(features))
print("median sample score:", round(score, 6))
