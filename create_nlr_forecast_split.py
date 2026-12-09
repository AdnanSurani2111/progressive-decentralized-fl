"""create_nlr_forecast_split.py — schedule-driven H2 production FORECASTING
data from the NLR megawatt-scale electrolysis records.

Task
----
Forecast the hydrogen flow rate of a whole future operating day from inputs
that are known when the forecast is issued: the planned current set-point
schedule of the stack (which an operator derives from the renewable power
forecast / dispatch plan) and the time since start-up. No live sensor reading
(stack voltage, pressures, temperatures, resistivities) is used, so the model
can be run before the target day starts.

Nodes (non-IID by construction): one node per renewable source, joining the
ring in the order of its first operating date
    E1 wind (Jun 2025)  E2 historical wind (Dec 2025)
    E3 solar PV (Jan 2026)  E4 simulated tidal (Feb 2026)

Forecast target day: the LAST operating day of every node is held out.
Horizon H (issue-time constraint): a node may only train on experiments that
ended at least H before its target day starts.
    forecast_day  : H = 1 day   (day-ahead)
    forecast_week : H = 7 days  (week-ahead)

Inputs (10-s block averages within each experiment):
    CurrentCmd_A   planned set-point at t
    I_mean_1m/5m/15m  mean planned set-point over the preceding 1/5/15 min
    I_ramp_1m      change of the planned set-point over the preceding minute
    Run_time_min   minutes since the start of the operating run

Schedule uncertainty: the set-point plan of a future day comes from a
renewable power forecast and carries its error. test_sched_err{e}.csv holds
the same test rows with the inputs recomputed from a perturbed plan
I_hat(t) = I(t) (1 + eps(t)), eps an AR(1) process with standard deviation
e% and a 1-h correlation time (target unchanged).

Usage:  PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_day  python create_nlr_forecast_split.py
        PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_week python create_nlr_forecast_split.py
        then: (same env) python create_global_scaler.py
"""
import glob
import os
import re

os.environ.setdefault("PDFL_DATASET", "nlr")

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from pdfl import config

assert config.DATASET == "nrl" and config.NRL_PARTITION.startswith("forecast"), \
    "run with PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_day|forecast_week"

H_DAYS = 1 if config.NRL_PARTITION == "forecast_day" else 7
RESAMPLE = 10                 # s
CAL_LO, CAL_HI = 0.70, 0.80   # calibration block inside every training run
CAL_PER_NODE, TEST_PER_NODE = 50, 300
ERR_LEVELS = (5, 10, 20, 30)  # % relative set-point plan error
TAU_S = 3600.0                # correlation time of the plan error
rng = np.random.default_rng(42)

SPECIAL = {"H2E_f_NLR_CurrentCmd (A)": "CurrentCmd_A",
           "IVAL_f_FM011_Flow (kg/hr)": "H2_Flow_kg_h",
           "IVAL_f_FM011_Flow": "H2_Flow_kg_h"}


def features(I):
    """Schedule features from a set-point series sampled every RESAMPLE s."""
    I = pd.Series(np.asarray(I, dtype=float))
    k1, k5, k15 = 60 // RESAMPLE, 300 // RESAMPLE, 900 // RESAMPLE
    return pd.DataFrame({
        "CurrentCmd_A": I.values,
        "I_mean_1m": I.rolling(k1, min_periods=1).mean().values,
        "I_mean_5m": I.rolling(k5, min_periods=1).mean().values,
        "I_mean_15m": I.rolling(k15, min_periods=1).mean().values,
        "I_ramp_1m": (I - I.shift(k1).fillna(I.iloc[0])).values,
        "Run_time_min": np.arange(len(I)) * RESAMPLE / 60.0,
    })


# ── 1. load every experiment ────────────────────────────────────────────────
exps = []
for f in sorted(glob.glob(os.path.join(config.NRL_RAW_DIR, "combined_*_experiments*.csv"))):
    src = re.sub(r"^combined_|_experiments.*$", "", os.path.basename(f)[:-4])
    df = pd.read_csv(f, low_memory=False)
    tcol = df.columns[0]
    df = df.rename(columns={c: SPECIAL.get(str(c).strip(), c) for c in df.columns})
    df["ts"] = pd.to_datetime(df[tcol], errors="coerce")
    for name, g in df.groupby("Experiment", sort=False):
        if "characterization" in str(name).lower():
            continue
        x = g[["CurrentCmd_A", "H2_Flow_kg_h"]].apply(pd.to_numeric, errors="coerce").dropna()
        n = (len(x) // RESAMPLE) * RESAMPLE
        x = x.iloc[:n].groupby(np.arange(n) // RESAMPLE).mean().reset_index(drop=True)
        feat = features(x["CurrentCmd_A"])
        feat["H2_Flow_kg_h"] = x["H2_Flow_kg_h"].values
        feat["source"], feat["experiment"] = src, str(name).replace(".csv", "")
        feat["start"], feat["end"] = g["ts"].min(), g["ts"].max()
        feat["t_index"] = np.arange(len(feat))
        exps.append(feat)
src2node = {s: nid for nid, s in config.NLR_FORECAST_SOURCES.items()}

# ── 2. target day + horizon-constrained training runs per node ─────────────────
node_frames, cal_pool, test_series, info = {}, [], {}, []
for nid, src in config.NLR_FORECAST_SOURCES.items():
    runs = [e for e in exps if e["source"].iloc[0] == src]
    day = max(e["start"].iloc[0].normalize() for e in runs)
    test_runs = [e for e in runs if e["start"].iloc[0].normalize() == day]
    t0 = min(e["start"].iloc[0] for e in test_runs)
    train_runs = [e for e in runs
                  if e["end"].iloc[0] <= t0 - pd.Timedelta(days=H_DAYS)]
    if not train_runs:
        raise SystemExit(f"{nid}: no training run ends {H_DAYS} d before {t0}")
    parts_tr, parts_va = [], []
    for e in train_runs:
        n = len(e)
        cal_pool.append(e.iloc[int(CAL_LO * n): int(CAL_HI * n)].assign(client=nid))
        keep = pd.concat([e.iloc[: int(CAL_LO * n)], e.iloc[int(CAL_HI * n):]])
        cut = int((1 - config.VAL_FRACTION) * len(keep))
        parts_tr.append(keep.iloc[:cut].assign(split="train"))
        parts_va.append(keep.iloc[cut:].assign(split="val"))
    node_frames[nid] = pd.concat(parts_tr + parts_va, ignore_index=True)
    test_series[nid] = pd.concat(test_runs, ignore_index=True).assign(client=nid)
    last_end = max(e["end"].iloc[0] for e in train_runs)
    info.append({"Node": nid, "Source": src, "Train_runs": len(train_runs),
                 "Train_from": min(e["start"].iloc[0] for e in train_runs).date(),
                 "Train_to": last_end.date(), "Target_day": day.date(),
                 "Gap_days": round((t0 - last_end).total_seconds() / 86400, 1),
                 "Rows": len(node_frames[nid]),
                 "Train": int((node_frames[nid].split == "train").sum()),
                 "Val": int((node_frames[nid].split == "val").sum()),
                 "Test_day_rows": len(test_series[nid]),
                 "H2_mean": node_frames[nid].H2_Flow_kg_h.mean(),
                 "H2_std": node_frames[nid].H2_Flow_kg_h.std(),
                 "I_mean": node_frames[nid].CurrentCmd_A.mean()})

os.makedirs(config.DATA_DIR, exist_ok=True)
for nid, df in node_frames.items():
    df.to_csv(config.DATA_PATHS[nid], index=False)

cal_pool = pd.concat(cal_pool, ignore_index=True)
cal = pd.concat([g.iloc[np.sort(rng.choice(len(g), size=min(CAL_PER_NODE, len(g)),
                                           replace=False))]
                 for _, g in cal_pool.groupby("client", sort=True)], ignore_index=True)
cal.to_csv(config.GLOBAL_VAL_PATH, index=False)

# balanced test rows (same row indices for every schedule-error level)
test_idx = {nid: np.sort(rng.choice(len(s), size=min(TEST_PER_NODE, len(s)), replace=False))
            for nid, s in test_series.items()}
test = pd.concat([test_series[nid].iloc[test_idx[nid]] for nid in test_series],
                 ignore_index=True)
test.to_csv(config.GLOBAL_TEST_PATH, index=False)
for nid, s in test_series.items():                   # full days, for plots
    s.to_csv(os.path.join(config.DATA_DIR, f"testday_{nid}.csv"), index=False)

# ── 3. schedule-error test sets ────────────────────────────────────────────
phi = np.exp(-RESAMPLE / TAU_S)
erng = np.random.default_rng(7)
for e in ERR_LEVELS:
    parts = []
    for nid, s in test_series.items():
        out = []
        for _, run in s.groupby("experiment", sort=False):
            n = len(run)
            z = np.empty(n); z[0] = erng.normal()
            w = erng.normal(size=n) * np.sqrt(1 - phi ** 2)
            for i in range(1, n):
                z[i] = phi * z[i - 1] + w[i]
            I_hat = np.clip(run["CurrentCmd_A"].values * (1 + e / 100 * z), 0, None)
            f = features(I_hat)
            f["H2_Flow_kg_h"] = run["H2_Flow_kg_h"].values
            f["client"] = nid
            out.append(f)
        full = pd.concat(out, ignore_index=True)
        parts.append(full.iloc[test_idx[nid]])
    pd.concat(parts, ignore_index=True).to_csv(
        os.path.join(config.DATA_DIR, f"test_sched_err{e}.csv"), index=False)

# ── 4. summary + non-IID check ──────────────────────────────────────────────
out_dir = os.path.join(config.RESULTS_DIR, "data")
os.makedirs(out_dir, exist_ok=True)
summ = pd.DataFrame(info)
summ.to_csv(os.path.join(out_dir, "client_summary.csv"), index=False)
print(f"Partition {config.NRL_PARTITION} (H = {H_DAYS} d)\n" + summ.round(2).to_string(index=False))
print(f"calibration rows {len(cal)}, test rows {len(test)}")
VARS = config.FEATURES + [config.TARGET]
rows = []
ids = list(node_frames)
for a in range(len(ids)):
    for b in range(a + 1, len(ids)):
        for v in VARS:
            st, p = ks_2samp(node_frames[ids[a]][v], node_frames[ids[b]][v])
            rows.append({"Pair": f"E{a + 1}-E{b + 1}", "Variable": v,
                         "KS_stat": round(st, 4), "p_value": p, "NonIID": p < 0.05})
ks = pd.DataFrame(rows); ks.to_csv(os.path.join(out_dir, "ks_matrix.csv"), index=False)
print(f"KS tests significant: {int(ks.NonIID.sum())}/{len(ks)}")
print("Next: (same env) python create_global_scaler.py")
