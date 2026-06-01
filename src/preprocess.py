"""
Stage 2 – preprocess.py
Reads the raw dataset, applies standard scaling to features, and
splits into train/test CSV files that later stages consume.
DVC tracks: data/raw/dataset.csv  →  data/processed/train.csv + test.csv
"""
import os
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- load params ----------
with open("params.yaml") as f:
    params = yaml.safe_load(f)["train"]

test_size    = params["test_size"]
random_state = params["random_state"]

# ---------- load raw data ----------
df = pd.read_csv("data/raw/dataset.csv")
print(f"[preprocess] Loaded {len(df)} rows from data/raw/dataset.csv")

# ---------- split features / target ----------
feature_cols = [c for c in df.columns if c != "target"]
X = df[feature_cols]
y = df["target"]

# ---------- scale features ----------
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

# ---------- train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=random_state
)

train_df = X_train.copy()
train_df["target"] = y_train.values

test_df = X_test.copy()
test_df["target"] = y_test.values

# ---------- save ----------
os.makedirs("data/processed", exist_ok=True)
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv",  index=False)

print(f"[preprocess] Train: {len(train_df)} rows | Test: {len(test_df)} rows")
print("[preprocess] Feature stats after scaling:")
print(train_df[feature_cols].describe().round(3))
