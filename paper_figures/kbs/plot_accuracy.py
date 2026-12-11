"""plot_accuracy.py - node-averaged test R2 per method and seed (two-column layout style).

Reads final_results.csv of the controlled, NLR and eight-node NLR runs and writes
paper_figures/kbs/figs/fig_accuracy.pdf/.png (4 panels, full text width) and
paper_figures/kbs/figs/fig_scal8.pdf/.png (2 panels, one column).
Mean +- standard deviation over seeds as a marker with error bar; every seed as a dot.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)
METH = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
LAB = ["PDFL", "Unif.", "Seq.", "Rob.", "D-FA", "D-FP"]
ACC, INK, SEED = "#1f5f99", "#333333", "#9a9a9a"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#606060", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def per_seed(folder):
    f = pd.read_csv(os.path.join(CODE, folder, "final_results.csv"))
    return f.groupby(["Strategy", "Model", "Seed"]).R2.mean().reset_index()


def panel(ax, a, model, title, ylim):
    rng = np.random.default_rng(0)
    for k, m in enumerate(METH):
        v = a[(a.Strategy == m) & (a.Model == model)].R2.values
        c = ACC if m == "pdfl" else INK
        ax.scatter(k + rng.uniform(-0.13, 0.13, len(v)), v, s=5, color=SEED, lw=0, zorder=2)
        ax.errorbar(k, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=3.6, color=c, ecolor=c,
                    elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)
    ax.set_xticks(range(len(METH)))
    ax.set_xticklabels(LAB, fontsize=7, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(METH) - 0.4)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color="#e8e8e8", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8, pad=3)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


c, n = per_seed("results_v3"), per_seed("results_nlr_voltage")
fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.05))
panel(axs[0], c, "minitab", "Controlled, MiniTab", (0.70, 1.0))
panel(axs[1], c, "mlp", "Controlled, MLP", (0.70, 1.0))
panel(axs[2], n, "minitab", "NLR, MiniTab", (0.70, 1.0))
panel(axs[3], n, "mlp", "NLR, MLP", (0.70, 1.0))
axs[0].set_ylabel("Node-averaged test $R^2$")
fig.tight_layout(w_pad=0.8)
save(fig, "fig_accuracy")

e = per_seed("results_nlr_voltage_8nodes")
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True)
panel(axs[0], e, "minitab", "MiniTab", (0.50, 1.0))
panel(axs[1], e, "mlp", "MLP", (0.50, 1.0))
axs[0].set_ylabel("Node-averaged test $R^2$")
for ax in axs:
    ax.tick_params(axis="x", labelsize=6.6)
fig.tight_layout(w_pad=0.4)
save(fig, "fig_scal8")
print("written")
