"""phasewise_selected.py — leak-free phase-wise performance of every electrolyzer.

For each (method, model, seed, phase, node) the checkpoint is the round with
the highest CALIBRATION R2 of that node inside the phase (test never used for
selection); its global-test R2 / MAE / RMSE are reported. Phase 1 = E1's
bootstrap (identical for all methods). Outputs:
  results/tables/phasewise_selected_raw.csv
  results/tables/phasewise_selected_summary.csv   (mean +/- std over seeds)
  results/plots/phasewise_selected_{model}.png
"""
import glob, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pdfl import config

STRATS = ["pdfl", "pdfl_uniform", "dfedavg", "dfedprox"]
LAB = {"pdfl": "PDFL", "pdfl_uniform": "PDFL-Uniform", "dfedavg": "D-FedAvg",
       "dfedprox": "D-FedProx"}
COL = {"pdfl": "#2a6f97", "pdfl_uniform": "#f4a261", "dfedavg": "#2a9d8f",
       "dfedprox": "#c1666b"}
rows = []
for strat in STRATS:
    for model in ["mlp", "minitab"]:
        for f in glob.glob(os.path.join(config.RESULTS_DIR,
                           f"metrics_by_round_{strat}_{model}_seed*.csv")):
            seed = int(re.search(r"seed(\d+)", f).group(1))
            d = pd.read_csv(f)
            assert "Cal_R2" in d.columns, f
            for (ph, node), g in d.groupby(["Phase", "Node"]):
                if ph > 1:
                    g = g[g.Round >= 0]
                if g.empty:
                    continue
                gc = g.dropna(subset=["Cal_R2"])
                if gc.empty:              # Phase-1 bootstrap row: one model
                    b = g.iloc[-1]
                else:
                    b = gc.loc[gc.Cal_R2.idxmax()]
                rows.append({"Model": model, "Strategy": strat, "Seed": seed,
                             "Phase": int(ph), "Node": node,
                             "Round": int(b.Round), "Cal_R2": b.Cal_R2,
                             "R2": b.R2, "MAE": b.MAE, "RMSE": b.RMSE})
raw = pd.DataFrame(rows)
raw.to_csv(os.path.join(config.RESULTS_DIR, "tables",
                        "phasewise_selected_raw.csv"), index=False)
summ = (raw.groupby(["Model", "Phase", "Node", "Strategy"])
           .agg(R2=("R2", "mean"), R2_std=("R2", "std"), MAE=("MAE", "mean"),
                RMSE=("RMSE", "mean")).round(4).reset_index())
summ.to_csv(os.path.join(config.RESULTS_DIR, "tables",
                         "phasewise_selected_summary.csv"), index=False)
for model in ["minitab", "mlp"]:
    s = summ[summ.Model == model]
    groups = [(p, n) for p in [1, 2, 3, 4]
              for n in sorted(s[s.Phase == p].Node.unique())]
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    x = np.arange(len(groups)) + np.array([p for p, _ in groups]) * 0.6
    w = 0.19
    for j, st in enumerate(STRATS):
        v = [s[(s.Phase == p) & (s.Node == n) & (s.Strategy == st)].R2.squeeze()
             for p, n in groups]
        e = [s[(s.Phase == p) & (s.Node == n) & (s.Strategy == st)].R2_std.squeeze()
             for p, n in groups]
        ax.bar(x + (j - 1.5) * w, v, w, yerr=e, capsize=1.5, color=COL[st],
               label=LAB[st], error_kw={"lw": .7})
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("Electrolyzer_", "E") for _, n in groups])
    for p in [1, 2, 3, 4]:
        xs = [xi for xi, (pp, _) in zip(x, groups) if pp == p]
        ax.text(np.mean(xs), -0.13, f"Phase {p}", ha="center",
                transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_ylabel("Test $R^2$ (calibration-selected)")
    lo = min(0.0, float(np.nanmin(s.R2 - s.R2_std)) - 0.05)
    if lo < -0.4:
        lo = -0.4
        for p_, n_ in groups:
            r = s[(s.Phase == p_) & (s.Node == n_) & (s.Strategy == "pdfl")].squeeze()
            if r.R2 - r.R2_std < lo:
                xi = x[groups.index((p_, n_))]
                ax.text(xi, lo + 0.03, f"error bars clipped\nmean {r.R2:.2f} $\\pm$ {r.R2_std:.2f}",
                        ha="center", va="bottom", fontsize=7,
                        bbox=dict(fc="white", ec="none", pad=1))
    ax.set_ylim(lo, 1.0); ax.axhline(0, color="k", lw=.6); ax.grid(axis="y", alpha=.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "plots",
                             f"phasewise_selected_{model}.png"), dpi=300)
    plt.close(fig)
piv = summ.pivot_table(index=["Model", "Phase", "Node"], columns="Strategy",
                       values="R2")[STRATS].round(3)
print(piv.to_string())
print(summ[summ.Strategy == "pdfl"][["Model", "Phase", "Node", "R2", "MAE", "RMSE"]].to_string(index=False))
