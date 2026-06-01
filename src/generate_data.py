"""
Stage 1 – generate_data.py
Generates a synthetic regression dataset and saves it as a CSV.
DVC will track this output file (data/raw/dataset.csv) via a .dvc file.
"""
import os
import yaml
import numpy as np
import pandas as pd
from sklearn.datasets import make_regression

# ---------- load params ----------
with open("params.yaml") as f:
    params = yaml.safe_load(f)["generate"]

n_samples   = params["n_samples"]
noise       = params["noise"]
random_state = params["random_state"]

# ---------- generate ----------
X, y = make_regression(
    n_samples=n_samples,
    n_features=5,
    noise=noise * 100,    # sklearn noise is in std-dev units
    random_state=random_state,
)

df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(1, 6)])
df["target"] = y

# ---------- save ----------
os.makedirs("data/raw", exist_ok=True)
output_path = "data/raw/dataset.csv"
df.to_csv(output_path, index=False)

print(f"[generate_data] Saved {len(df)} rows → {output_path}")
print(df.describe().round(2))
