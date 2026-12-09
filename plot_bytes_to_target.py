"""plot_bytes_to_target.py — figures 5, 6, 7 of the locked BTT protocol.

5. bytes_vs_calR2.png       — communication–performance frontier
6. btt_first_vs_sustained.png — crossing-definition sensitivity
7. btt_savings_vs_dfedavg.png — communication reduction vs D-FedAvg
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pdfl import config
from bytes_to_target import (_series, payload_bytes, tx_per_round,
                             STRATS, TAUS, run_file)

PLOT_DIR = os.path.join(config.RESULTS_DIR, "plots")
TAB_DIR = os.path.join(config.RESULTS_DIR, "tables")
BTT_DIR = os.path.join(config.RESULTS_DIR, "bytes_to_target")
os.makedirs(PLOT_DIR, exist_ok=True)

LABEL = {"pdfl": "PDFL", "pdfl_uniform": "PDFL-Uniform",
         "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx"}
COLOR = {"pdfl": "#1f77b4", "pdfl_uniform": "#ff7f0e",
         "dfedavg": "#2ca02c", "dfedprox": "#d62728"}
SEEDS = [0, 1, 2]
raw = pd.read_csv(os.path.join(TAB_DIR, "bytes_to_target_raw.csv"))
summ = pd.read_csv(os.path.join(TAB_DIR, "bytes_to_target_summary.csv"))


# ── 5. communication–performance frontier ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, model in zip(axes, ["mlp", "minitab"]):
    S = payload_bytes(model)
    for strat in STRATS:
        curves = []
        for sd in SEEDS:
            f = run_file(strat, model, sd)
            if not os.path.exists(f):
                continue
            ser = _series(f)
            tx = ser.apply(lambda x: 0 if x.r == 0 else
                           tx_per_round(strat, int(x.n_active)), axis=1)
            cum_mb = (tx * S).cumsum() / 1e6
            curves.append(pd.Series(ser.cal.values, index=cum_mb.values))
        if not curves:
            continue
        grid = np.linspace(0, min(c.index.max() for c in curves), 120)
        mat = np.vstack([np.interp(grid, c.index, c.values) for c in curves])
        m, sd_ = mat.mean(0), mat.std(0)
        ax.plot(grid, m, color=COLOR[strat], lw=1.6, label=LABEL[strat])
        ax.fill_between(grid, m - sd_, m + sd_, color=COLOR[strat],
                        alpha=.10, lw=0)
    for tau in TAUS:
        ax.axhline(tau, color="gray", ls=":", lw=.8)
        ax.text(ax.get_xlim()[1], tau, f" τ={tau}", va="center",
                fontsize=7, color="gray")
    ax.set_xlabel("Cumulative transmitted model bytes (MB)")
    ax.set_ylabel("Global-validation R² (node-avg)")
    ax.set_title(model.upper()); ax.grid(alpha=.3); ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Communication–performance frontier "
             "(mean ± std over 3 seeds; crossing measured on calibration data)")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(PLOT_DIR, "bytes_vs_calR2.png"), dpi=150)
plt.close(fig)

# ── 6. first vs sustained sensitivity ────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)
for ax, model in zip(axes, ["mlp", "minitab"]):
    sub = summ[summ.Model == model]
    x = np.arange(len(TAUS)); w = 0.18
    for j, strat in enumerate(STRATS):
        for kind, alpha, hatch in [("first", 1.0, None), ("sust", .55, "//")]:
            vals, nr = [], []
            for tau in TAUS:
                r = sub[(sub.Strategy == strat) & (sub.Tau == tau)
                        & (sub.Kind == kind)]
                v = r.Bytes_mean.squeeze() if len(r) else np.nan
                vals.append((v / 1e6) if pd.notna(v) else 0)
                att = r.Attained.squeeze() if len(r) else "0/3"
                nr.append(att)
            off = (j - len(STRATS) / 2 + .5) * w + (0 if kind == "first"
                                                    else w * .35)
            bars = ax.bar(x + off, vals, w * .7, color=COLOR[strat],
                          alpha=alpha, hatch=hatch,
                          label=(f"{LABEL[strat]}" if kind == "first" else None))
            for xi, (v, a) in enumerate(zip(vals, nr)):
                if v == 0:
                    ax.text(x[xi] + off, 0.02, "NR", ha="center", fontsize=6,
                            rotation=90, color="darkred")
                elif kind == "sust" and a != "3/3":
                    ax.text(x[xi] + off, v + .05, a, ha="center", fontsize=5.5,
                            color="gray")
    ax.set_xticks(x); ax.set_xticklabels([f"τ={t}" for t in TAUS])
    ax.set_ylabel("Mean bytes to target (MB, attained seeds only)")
    ax.set_title(f"{model.upper()} — solid = first crossing, "
                 "hatched = sustained (K=3)")
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7)
fig.suptitle("Crossing-definition sensitivity — NR = threshold Not Reached "
             "(censored, never imputed)")
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(os.path.join(PLOT_DIR, "btt_first_vs_sustained.png"), dpi=150)
plt.close(fig)

# ── 7. savings vs D-FedAvg (sustained) ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4.6))
sub = summ[(summ.Kind == "sust") & (summ.Strategy != "dfedavg")]
x = np.arange(len(TAUS)); w = 0.13
j = 0
for model in ["mlp", "minitab"]:
    for strat in ["pdfl", "pdfl_uniform", "dfedprox"]:
        vals = []
        for tau in TAUS:
            r = sub[(sub.Model == model) & (sub.Strategy == strat)
                    & (sub.Tau == tau)]
            v = r.Saving_vs_DFedAvg.squeeze() if len(r) else np.nan
            vals.append(v * 100 if pd.notna(v) else np.nan)
        ax.bar(x + (j - 3 + .5) * w, vals, w * .85,
               label=f"{LABEL[strat]} ({model})",
               color=COLOR[strat],
               alpha=1.0 if model == "mlp" else .55,
               hatch=None if model == "mlp" else "//")
        for xi, v in enumerate(vals):
            if pd.notna(v):
                ax.text(x[xi] + (j - 3 + .5) * w, v + (1 if v >= 0 else -3),
                        f"{v:.0f}", ha="center", fontsize=6)
        j += 1
ax.axhline(0, color="k", lw=.9)
ax.set_xticks(x); ax.set_xticklabels([f"τ={t}" for t in TAUS])
ax.set_ylabel("Communication saving vs D-FedAvg (%)\n"
              "sustained crossing, attained seeds")
ax.set_title("Bytes-to-target reduction relative to D-FedAvg "
             "(positive = fewer bytes)")
ax.grid(axis="y", alpha=.3); ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, "btt_savings_vs_dfedavg.png"), dpi=150)
plt.close(fig)
print("figures written: bytes_vs_calR2, btt_first_vs_sustained, "
      "btt_savings_vs_dfedavg")
