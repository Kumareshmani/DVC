"""
Stage 4 – evaluate.py
Loads the trained model, runs predictions on the test set,
and writes metrics (MAE, RMSE, R²) to metrics/metrics.json.
DVC tracks: models/model.pkl + data/processed/test.csv  →  metrics/metrics.json
"""
import os
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving to file
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------- load model ----------
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------- load test data ----------
test_df = pd.read_csv("data/processed/test.csv")
feature_cols = [c for c in test_df.columns if c != "target"]

X_test = test_df[feature_cols]
y_test = test_df["target"]

# ---------- predict ----------
y_pred = model.predict(X_test)

# ---------- compute metrics ----------
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

metrics = {"mae": round(mae, 4), "rmse": round(rmse, 4), "r2": round(r2, 4)}
print(f"[evaluate] MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

# ---------- save metrics ----------
os.makedirs("metrics", exist_ok=True)
with open("metrics/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("[evaluate] Metrics saved → metrics/metrics.json")

# ---------- save residuals plot ----------
os.makedirs("metrics", exist_ok=True)
residuals = y_test.values - y_pred
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].scatter(y_pred, y_test, alpha=0.5, edgecolors="k", linewidths=0.3)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_title("Predicted vs Actual")

axes[1].hist(residuals, bins=30, edgecolor="k")
axes[1].axvline(0, color="r", linestyle="--")
axes[1].set_xlabel("Residual")
axes[1].set_ylabel("Count")
axes[1].set_title("Residuals Distribution")

plt.suptitle(f"Ridge Regression  |  R²={r2:.3f}  RMSE={rmse:.1f}", fontsize=13)
plt.tight_layout()
plt.savefig("metrics/residuals_plot.png", dpi=100)
print("[evaluate] Plot saved → metrics/residuals_plot.png")
