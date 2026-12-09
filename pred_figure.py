"""pred_figure.py - predicted vs measured H2 flow on the global test set for the
four PDFL nodes, MiniTab (top row) and MLP (bottom row), test predictions of
all three seeds pooled; panel metrics are means over seeds.
Also writes per-node error summaries (all seeds) to results/tables/pred_error_summary.csv."""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pdfl import config
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
P = os.path.join(config.RESULTS_DIR, "predictions")
COL = ["#2a6f97", "#2a9d8f", "#e76f51", "#8e44ad"]
MOD = [("minitab", "MiniTab Transformer"), ("mlp", "MLP")]
def load(m, n, s): return pd.read_csv(os.path.join(P, f"pdfl_{m}_seed{s}_Electrolyzer_{n}.csv"))
allv = pd.concat([load(m, n, s) for m, _ in MOD for n in range(1, 5) for s in (0, 1, 2)])
lo, hi = np.floor(allv.min().min()) - .5, np.ceil(allv.max().max()) + .5
fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True)
for r, (m, lab) in enumerate(MOD):
    for c in range(4):
        ax = axes[r, c]
        ds = [load(m, c + 1, s_) for s_ in (0, 1, 2)]; d = pd.concat(ds)
        met = []
        for q in ds:
            e = q.actual - q.predicted
            met.append((1 - (e ** 2).sum() / ((q.actual - q.actual.mean()) ** 2).sum(),
                        np.sqrt((e ** 2).mean()), e.abs().mean()))
        r2, rm, ma = np.mean(met, axis=0)
        ax.scatter(d.actual, d.predicted, s=5, alpha=.3, color=COL[c], lw=0)
        ax.plot([lo, hi], [lo, hi], "k--", lw=.8)
        ax.text(.04, .96, f"$E_{c+1}$, {lab}\n$R^2$ = {r2:.3f}\nRMSE = {rm:.3f}\nMAE = {ma:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal"); ax.grid(alpha=.25)
        if r == 1: ax.set_xlabel("Measured H$_2$ flow rate")
        if c == 0: ax.set_ylabel("Predicted H$_2$ flow rate")
fig.tight_layout()
out = os.path.join(config.RESULTS_DIR, "plots", "actual_vs_pred_pdfl_both.png")
fig.savefig(out, dpi=300); print(out)
rows = []
for m, _ in MOD:
    for n in range(1, 5):
        for s in [0, 1, 2]:
            d = load(m, n, s); e = d.actual - d.predicted
            rows.append({"Model": m, "Node": f"E{n}", "Seed": s, "MAE": e.abs().mean(),
                         "RMSE": np.sqrt((e ** 2).mean()), "Bias": e.mean(),
                         "AbsErr_P95": e.abs().quantile(.95),
                         "RMSE_low": np.sqrt((e[d.actual < 5] ** 2).mean()),
                         "RMSE_high": np.sqrt((e[d.actual >= 5] ** 2).mean())})
t = pd.DataFrame(rows).groupby(["Model", "Node"]).mean(numeric_only=True).drop(columns="Seed").round(3)
t.to_csv(os.path.join(config.RESULTS_DIR, "tables", "pred_error_summary.csv")); print(t)
