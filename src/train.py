"""
Stage 3 – train.py
Trains a Ridge regression model on the preprocessed training data,
then saves the serialised model to models/model.pkl.
DVC tracks: data/processed/train.csv  →  models/model.pkl
"""
import os
import pickle
import yaml
import pandas as pd
from sklearn.linear_model import Ridge

# ---------- load params ----------
with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

alpha        = params["alpha"]
random_state = params["random_state"]

# ---------- load training data ----------
train_df = pd.read_csv("data/processed/train.csv")
feature_cols = [c for c in train_df.columns if c != "target"]

X_train = train_df[feature_cols]
y_train = train_df["target"]

print(f"[train] Training Ridge(alpha={alpha}) on {len(X_train)} samples …")

# ---------- train ----------
model = Ridge(alpha=alpha)
model.fit(X_train, y_train)

# ---------- save model ----------
os.makedirs("models", exist_ok=True)
model_path = "models/model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model, f)

print(f"[train] Model saved → {model_path}")
print(f"[train] Coefficients: {dict(zip(feature_cols, model.coef_.round(4)))}")
