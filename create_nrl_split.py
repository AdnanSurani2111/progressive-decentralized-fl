"""create_nrl_split.py — build the four Non-IID electrolyzer clients from NLR data.

Data: NLR (formerly NREL) "Public Reference Data for Megawatt-Scale Hydrogen
Electrolysis" (CC BY 4.0) — ONE 1.25-MW Nel MC250 PEM electrolyzer at the
Flatirons Campus, ONE sensor set, logged at 1 Hz, operated under several
renewable power profiles. The combined_*_experiments.csv files in nlr_raw/
are pooled into a single dataset, exactly as the controlled study pooled its
records, and then partitioned.

Partition (config.NRL_PARTITION / env PDFL_NRL_PARTITION)
---------------------------------------------------------
voltage (default, = the controlled-study protocol)
    The pooled data is cut into four DISJOINT contiguous stack-voltage bands
    at quantiles [0, 0.50, 0.725, 0.875, 1.0] (E1 = lowest band = largest
    share, E4 = peak band), the same bands, proportions and node roles as
    create_noniid_split.py. On this stack, voltage tracks load (r ≈ 0.98 with
    H2 flow), so each client is an operating-regime specialist.
source (secondary / robustness scenario)
    Natural partition by the renewable profile driving the stack
    (config.NRL_CLIENT_SOURCES).

Differences from the controlled-data protocol that real time-series require
---------------------------------------------------------------------
1. Temporal leakage control. Rows 1 s apart are near-duplicates, so the
   test/calibration rows are NOT sampled at random from the pool. Every
   experiment is cut by time BEFORE band assignment:
       [0, 70%)  client pool   [72%, 78%) calibration pool   [80%, 100%] test pool
   (2% gaps between blocks). The test set is the unseen FUTURE of every run,
   which makes this a real-time (forecast-ahead) evaluation.
2. Balanced sets as before: test = 125 rows per band (500), calibration =
   50 per band (200), drawn from the held-out blocks using the SAME voltage
   edges as the clients.
3. Local train/val is chronological (val = last 20% of each experiment's
   rows within the client), not shuffled.
4. Signals are block-averaged over --resample seconds (default 10 s) within
   each experiment to remove 1-Hz sensor noise and near-duplicate rows.
5. The steady-state "characterization_200" run is excluded, as are rows with
   missing values.

Usage:  PDFL_DATASET=nrl python create_nrl_split.py            (voltage bands)
        PDFL_DATASET=nrl PDFL_NRL_PARTITION=source python create_nrl_split.py
        then:  PDFL_DATASET=nrl python create_global_scaler.py
"""
import argparse
import glob
import os
import re

os.environ.setdefault("PDFL_DATASET", "nrl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from pdfl import config

assert config.DATASET == "nrl", "run with PDFL_DATASET=nrl"

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=config.NRL_RAW_DIR)
ap.add_argument("--resample", type=int, default=10, help="block-average window (s)")
ap.add_argument("--cal-per-client", type=int, default=50)
ap.add_argument("--test-per-client", type=int, default=125)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

NODE_END, CAL_LO, CAL_HI, TEST_LO = 0.70, 0.72, 0.78, 0.80
BANDS = {"Electrolyzer_1": (0.000, 0.500), "Electrolyzer_2": (0.500, 0.725),
         "Electrolyzer_3": (0.725, 0.875), "Electrolyzer_4": (0.875, 1.000)}
if config.N_NODES == 8:     # scalability study: each band of the 4-node split
    _q = [0.0, 0.30, 0.50, 0.625, 0.725, 0.80, 0.875, 0.94, 1.0]   # halved
    BANDS = {f"Electrolyzer_{k + 1}": (_q[k], _q[k + 1]) for k in range(8)}
    args.cal_per_client, args.test_per_client = 25, 60
VARS = config.FEATURES + [config.TARGET]
rng = np.random.default_rng(args.seed)


# ── 1. load + harmonise column names across the combined files ───────────────
SPECIAL = {
    "Power Supply Average Voltage (Vdc)": "Voltage_V",
    "H2E_f_NLR_CurrentCmd (A)": "CurrentCmd_A",
    "IVAL_f_FM011_Flow (kg/hr)": "H2_Flow_kg_h",
    "IVAL_f_FM011_Flow": "H2_Flow_kg_h",
}


def canon(col):
    col = str(col).strip()
    if col in SPECIAL:
        return SPECIAL[col]
    m = re.match(r"H2E_f_([A-Z]+\d+_[A-Za-z]+)$", col)    # e.g. H2E_f_PT264_Pressure
    return m.group(1) if m else col


def load_pool():
    files = sorted(glob.glob(os.path.join(args.raw, "combined_*_experiments*.csv")))
    if not files:
        raise SystemExit(f"No combined_*_experiments.csv files in {args.raw}")
    exps = []
    for f in files:
        src = re.sub(r"^combined_|_experiments.*$", "", os.path.basename(f)[:-4])
        df = pd.read_csv(f, low_memory=False)
        df = df.rename(columns={c: canon(c) for c in df.columns})
        missing = [c for c in VARS + ["Experiment"] if c not in df.columns]
        if missing:
            raise SystemExit(f"{f}: missing {missing}; columns: {list(df.columns)}")
        for name, g in df.groupby("Experiment", sort=False):
            if "characterization" in str(name).lower():
                continue
            x = g[VARS].apply(pd.to_numeric, errors="coerce").dropna()
            k = args.resample
            if k > 1:
                n = (len(x) // k) * k
                x = x.iloc[:n].groupby(np.arange(n) // k).mean()
            x = x.reset_index(drop=True)
            x["source"], x["experiment"] = src, str(name).replace(".csv", "")
            x["t_index"] = np.arange(len(x))
            exps.append(x)
        print(f"  {src:<16} {df['Experiment'].nunique():2d} experiments in file")
    return exps


exps = load_pool()
node_pool, cal_pool, test_pool = [], [], []
for x in exps:                                   # chronological blocks per run
    n = len(x)
    node_pool.append(x.iloc[: int(NODE_END * n)])
    cal_pool.append(x.iloc[int(CAL_LO * n): int(CAL_HI * n)])
    test_pool.append(x.iloc[int(TEST_LO * n):])
node_pool = pd.concat(node_pool, ignore_index=True)
cal_pool = pd.concat(cal_pool, ignore_index=True)
test_pool = pd.concat(test_pool, ignore_index=True)
print(f"Pool after {args.resample}s averaging: {len(exps)} experiments, "
      f"{len(node_pool)} client rows, {len(cal_pool)} calibration-pool rows, "
      f"{len(test_pool)} test-pool rows")


# ── 2. client assignment ─────────────────────────────────────────────────────
if config.NRL_PARTITION == "voltage":
    qs = sorted({q for pair in BANDS.values() for q in pair})
    cuts = node_pool["Voltage_V"].quantile(qs).values.astype(float)
    print("Voltage band edges (V):", np.round(cuts, 2))
    cuts[0], cuts[-1] = -np.inf, np.inf

    def assign(df):
        return pd.cut(df["Voltage_V"], bins=cuts, labels=list(BANDS),
                      include_lowest=True).astype(str)
else:
    src2node = {s: nid for nid, s in config.NRL_CLIENT_SOURCES.items()}
    have = set(node_pool["source"])
    if set(src2node) - have:
        raise SystemExit(f"sources {set(src2node) - have} not found; have {have}")

    def assign(df):
        return df["source"].map(src2node)

for df in (node_pool, cal_pool, test_pool):
    df["client"] = assign(df)
    df.dropna(subset=["client"], inplace=True)


def chrono_split(df):
    """Local val = last VAL_FRACTION of each experiment's rows (time order)."""
    parts_tr, parts_va = [], []
    for _, g in df.sort_values(["experiment", "t_index"]).groupby("experiment", sort=False):
        cut = int((1 - config.VAL_FRACTION) * len(g))
        parts_tr.append(g.iloc[:cut].assign(split="train"))
        parts_va.append(g.iloc[cut:].assign(split="val"))
    return pd.concat(parts_tr + parts_va, ignore_index=True)


def balanced(pool, per_client, label):
    out = []
    for nid in config.DATA_PATHS:
        df = pool[pool["client"] == nid]
        k = min(per_client, len(df))
        if k < per_client:
            print(f"  WARNING: {label} pool for {nid} has only {len(df)} rows")
        out.append(df.iloc[np.sort(rng.choice(len(df), size=k, replace=False))])
    return pd.concat(out, ignore_index=True)


os.makedirs(config.DATA_DIR, exist_ok=True)
node_frames = {}
for nid in config.DATA_PATHS:
    node_frames[nid] = chrono_split(node_pool[node_pool["client"] == nid])
    node_frames[nid].to_csv(config.DATA_PATHS[nid], index=False)
val_df = balanced(cal_pool, args.cal_per_client, "calibration")
test_df = balanced(test_pool, args.test_per_client, "test")
val_df.to_csv(config.GLOBAL_VAL_PATH, index=False)
test_df.to_csv(config.GLOBAL_TEST_PATH, index=False)


# ── 3. summary + Non-IID verification ────────────────────────────────────────
out_dir = os.path.join(config.RESULTS_DIR, "data")
os.makedirs(out_dir, exist_ok=True)
tot = sum(len(d) for d in node_frames.values())
summ = []
for nid, df in node_frames.items():
    summ.append({"Client": nid, "Rows": len(df), "Share_%": 100 * len(df) / tot,
                 "Train": int((df["split"] == "train").sum()),
                 "Val": int((df["split"] == "val").sum()),
                 "Experiments": df["experiment"].nunique(),
                 "Sources": "/".join(sorted(df["source"].unique())),
                 "V_min": df["Voltage_V"].min(), "V_max": df["Voltage_V"].max(),
                 "H2_mean": df[config.TARGET].mean(), "H2_std": df[config.TARGET].std(),
                 "H2_min": df[config.TARGET].min(), "H2_max": df[config.TARGET].max()})
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(out_dir, "client_summary.csv"), index=False)
print(f"\nPartition = {config.NRL_PARTITION}\n" + summ.round(2).to_string(index=False))
print(f"\nCalibration set: {len(val_df)} rows | global test set: {len(test_df)} rows "
      "(balanced per client, drawn from the held-out future block of every run)")

rows = []
nodes = list(node_frames)
for a in range(len(nodes)):
    for b in range(a + 1, len(nodes)):
        for var in VARS:
            stat, p = ks_2samp(node_frames[nodes[a]][var], node_frames[nodes[b]][var])
            rows.append({"Pair": f"E{nodes[a][-1]}-E{nodes[b][-1]}", "Variable": var,
                         "KS_stat": round(stat, 4), "p_value": p,
                         "NonIID(p<0.05)": p < 0.05})
ks = pd.DataFrame(rows)
ks.to_csv(os.path.join(out_dir, "ks_matrix.csv"), index=False)
print(f"\nKS tests: {int(ks['NonIID(p<0.05)'].sum())}/{len(ks)} significant (p<0.05); "
      f"median KS statistic {ks['KS_stat'].median():.3f}")
print(ks.pivot_table(index="Variable", columns="Pair", values="KS_stat").round(2).to_string())

ncol = 4
nrow = int(np.ceil(len(VARS) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow))
colors = ["#264653", "#2a9d8f", "#e76f51", "#8e44ad"]
for ax, var in zip(axes.flat, VARS):
    for c, (nid, df) in zip(colors, node_frames.items()):
        if df[var].std() > 0:
            df[var].plot.kde(ax=ax, color=c, lw=1.4, label=f"E{nid[-1]}")
    ax.set_title(var + ("  [target]" if var == config.TARGET else ""), fontsize=9)
    ax.set_ylabel("")
for ax in list(axes.flat)[len(VARS):]:
    ax.axis("off")
axes.flat[0].legend(fontsize=7)
fig.suptitle(f"NLR data — Non-IID verification ({config.NRL_PARTITION} partition)")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "noniid_verification.png"), dpi=150)
print(f"\nWrote {config.DATA_DIR} and {out_dir}")
print("Next:  PDFL_DATASET=nrl python create_global_scaler.py")
