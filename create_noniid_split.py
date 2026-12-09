"""create_noniid_split.py — build the proper Non-IID node datasets.

Design
------
* The full pool (4000 rows) is reconstructed from the four node files plus the
  global test file, de-duplicated.
* Voltage defines the operating regime. The pool is cut into four DISJOINT
  contiguous voltage bands at quantiles [0, 0.50, 0.725, 0.875, 1.0], which
  reproduces the paper's data imbalance (Node 1 ≈ 50%, Node 2 ≈ 22.5%,
  Node 3 ≈ 15%, Node 4 ≈ 12.5%) while guaranteeing that every pair of nodes
  differs in distribution (bands do not overlap, unlike the previous
  "transition" split where E4 straddled E2/E3).
* The global test set holds 125 rows sampled from EACH band (500 total,
  balanced across regimes), removed from the pool before node assignment.
* Rows are shuffled within each node with a fixed seed so the sequential
  80/20 train/val split is exchangeable (no covariate shift between a node's
  train and val portions).
* All 12 node-pair × 5 variable KS tests are computed and written to
  results/data/ks_matrix.csv, with KDE verification plots.

Run once, then `python create_global_scaler.py`.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

from pdfl import config

SEED = 42
rng = np.random.default_rng(SEED)

BANDS = {                      # node -> (lower quantile, upper quantile)
    "Electrolyzer_1": (0.000, 0.500),   # low-load
    "Electrolyzer_2": (0.500, 0.725),   # medium-load
    "Electrolyzer_3": (0.725, 0.875),   # high-load
    "Electrolyzer_4": (0.875, 1.000),   # peak-load
}
TEST_PER_BAND = 125          # global test: 500 rows, balanced
VAL_PER_BAND  = 50           # global validation / public calibration set:
                             # 200 rows, balanced, disjoint from test,
                             # removed from the pool BEFORE node assignment
ALL_VARS = config.FEATURES + [config.TARGET]

# ── 1. reconstruct the full pool ──────────────────────────────────────────────
import os
frames = [pd.read_csv(p) for p in config.DATA_PATHS.values()]
frames.append(pd.read_csv(config.GLOBAL_TEST_PATH))
if os.path.exists(config.GLOBAL_VAL_PATH):   # keep the pool CLOSED: without
    frames.append(pd.read_csv(config.GLOBAL_VAL_PATH))  # this, each rerun
    # would silently drop the 200 calibration rows and shrink node datasets
pool = pd.concat(frames, ignore_index=True).drop_duplicates()
# canonical ordering => the split is fully deterministic regardless of how
# the pool rows were partitioned/ordered in the input files
pool = pool.sort_values(list(pool.columns)).reset_index(drop=True)
print(f"Pool: {len(pool)} unique rows, columns: {list(pool.columns)}")

# ── 2. cut disjoint voltage bands ─────────────────────────────────────────────
v = pool["Voltage"]
edges = v.quantile([q for _, (lo, hi) in BANDS.items() for q in (lo, hi)])
qs = sorted({q for pair in BANDS.values() for q in pair})
cuts = v.quantile(qs).values.copy().astype(float)
cuts[0], cuts[-1] = -np.inf, np.inf
pool["band"] = pd.cut(v, bins=cuts, labels=list(BANDS), include_lowest=True)

# ── 3. stratified global test + global validation (calibration) sets ─────────
test_idx, val_idx = [], []
for band in BANDS:
    idx = pool.index[pool["band"] == band].to_numpy()
    chosen = rng.choice(idx, size=TEST_PER_BAND + VAL_PER_BAND, replace=False)
    test_idx.extend(chosen[:TEST_PER_BAND])
    val_idx.extend(chosen[TEST_PER_BAND:])
test_df = pool.loc[test_idx].drop(columns="band").sample(
    frac=1, random_state=SEED).reset_index(drop=True)
val_df = pool.loc[val_idx].drop(columns="band").sample(
    frac=1, random_state=SEED).reset_index(drop=True)
train_pool = pool.drop(index=test_idx + val_idx)

# ── 4. node datasets ──────────────────────────────────────────────────────────
os.makedirs(config.DATA_DIR, exist_ok=True)
node_dfs = {}
for i, band in enumerate(BANDS, 1):
    df = (train_pool[train_pool["band"] == band].drop(columns="band")
          .sample(frac=1, random_state=SEED + i).reset_index(drop=True))
    node_dfs[band] = df
    df.to_csv(config.DATA_PATHS[band], index=False)
    vr = df["Voltage"]
    print(f"{band}: {len(df):4d} rows ({len(df)/len(train_pool)*100:4.1f}%) "
          f"| Voltage [{vr.min():6.2f}, {vr.max():6.2f}]")
test_df.to_csv(config.GLOBAL_TEST_PATH, index=False)
val_df.to_csv(config.GLOBAL_VAL_PATH, index=False)
print(f"Global test: {len(test_df)} rows ({TEST_PER_BAND} per band)")
print(f"Global validation (calibration): {len(val_df)} rows "
      f"({VAL_PER_BAND} per band), disjoint from test")

# ── 5. KS verification ────────────────────────────────────────────────────────
rows = []
nodes = list(BANDS)
for a in range(len(nodes)):
    for b in range(a + 1, len(nodes)):
        for var in ALL_VARS:
            stat, p = ks_2samp(node_dfs[nodes[a]][var], node_dfs[nodes[b]][var])
            rows.append({"Pair": f"{nodes[a][-1]}-{nodes[b][-1]}", "Variable": var,
                         "KS_stat": round(stat, 4), "p_value": p,
                         "NonIID(p<0.05)": p < 0.05})
ks = pd.DataFrame(rows)
out_dir = os.path.join(config.RESULTS_DIR, "data")
os.makedirs(out_dir, exist_ok=True)
ks.to_csv(os.path.join(out_dir, "ks_matrix.csv"), index=False)
n_sig = ks["NonIID(p<0.05)"].sum()
print(f"\nKS tests: {n_sig}/{len(ks)} significant (p<0.05)")
print(ks.pivot_table(index="Pair", columns="Variable", values="p_value")
        .map(lambda p: f"{p:.1e}").to_string())

# ── 6. KDE verification plot ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, len(ALL_VARS), figsize=(4 * len(ALL_VARS), 3.4))
colors = ["#264653", "#2a9d8f", "#e76f51", "#8e44ad"]
for ax, var in zip(axes, ALL_VARS):
    for c, (band, df) in zip(colors, node_dfs.items()):
        df[var].plot.kde(ax=ax, label=band.replace("Electrolyzer_", "E"),
                         color=c, lw=1.5)
    ax.set_title(var, fontsize=10); ax.set_ylabel("")
axes[0].set_ylabel("density"); axes[-1].legend(fontsize=8)
fig.suptitle("Non-IID verification — per-node distributions (disjoint voltage bands)")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "noniid_verification.png"), dpi=150)
print(f"\nWrote {out_dir}/ks_matrix.csv and noniid_verification.png")
print("Now run:  python create_global_scaler.py")
