"""Fit ONE StandardScaler on the union of all nodes' TRAINING portions only.

The test and calibration sets are never used to fit the scaler, and every
node uses the same transform, so no information leaks from the evaluation data.

Privacy note: a pooled StandardScaler needs only per-node sufficient
statistics (n_i, Σx, Σx²), which can be exchanged without sharing raw data.
"""
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from pdfl import config

train_parts = []
for nid, path in config.DATA_PATHS.items():
    df = pd.read_csv(path)
    if "split" in df.columns:                  # NLR: explicit per-experiment split
        train_parts.append(df.loc[df["split"] == "train", config.FEATURES])
        continue
    split = int((1 - config.VAL_FRACTION) * len(df))
    train_parts.append(df.iloc[:split][config.FEATURES])

union_train = pd.concat(train_parts, ignore_index=True)
scaler = StandardScaler().fit(union_train)
joblib.dump(scaler, config.GLOBAL_SCALER_PATH)
print(f"global_scaler.pkl written ({len(union_train)} training rows, "
      f"features: {config.FEATURES})")
print("means:", scaler.mean_.round(4), "\nstds :", scaler.scale_.round(4))
