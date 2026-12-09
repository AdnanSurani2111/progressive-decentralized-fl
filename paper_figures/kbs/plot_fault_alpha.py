"""plot_fault_alpha.py - weight PDFL gave to models sent by a faulty node.

Reads results_v4_tables/fault_alpha_beta_summary.csv
(export_fault_alpha.py) and writes paper_figures/kbs/figs/fig_fault_alpha.pdf/.png:
mean applied alpha (full weight = 1, zero weight = 0) per fault, log scale.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "results_v4_tables", "fault_alpha_beta_summary.csv")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

d = pd.read_csv(SRC, encoding="utf-8-sig")
col = "Mean applied alpha (all transfers from faulty node)"
faults = ["Noise 0.1 at E3", "Stale at E3", "Noise 1 at E3", "Noise 1 at E2", "Noise 3 at E3",
          "Sign flip at E3"]
labels = ["Noise ×0.1\n($E_3$)", "Stale\n($E_3$)", "Noise ×1\n($E_3$)", "Noise ×1\n($E_2$)",
          "Noise ×3\n($E_3$)", "Sign flip\n($E_3$)"]
series = [("Controlled", "MiniTab Transformer", "#1f5f99", "o", True),
          ("Controlled", "MLP", "#1f5f99", "o", False),
          ("NLR", "MiniTab Transformer", "#c8553d", "s", True),
          ("NLR", "MLP", "#c8553d", "s", False)]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#808080"})
fig, ax = plt.subplots(figsize=(6.6, 3.0))
x = np.arange(len(faults))
off = np.linspace(-0.24, 0.24, len(series))
for (ds, mo, c, m, filled), dx in zip(series, off):
    g = d[(d.Dataset == ds) & (d.Model == mo)].set_index("Fault").reindex(faults)
    v = np.clip(g[col].astype(float).values, 1e-3, None)
    ax.plot(x + dx, v, ls="none", marker=m, ms=6.5, mec=c, mew=1.4,
            mfc=c if filled else "white", label=f"{ds}, {mo.replace(' Transformer', '')}",
            zorder=3)
ax.set_yscale("log")
ax.set_ylim(7e-4, 3.2)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Mean weight $\\alpha$ given to\nthe faulty node's models")
ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
ax.axvline(1.5, color="#bbbbbb", lw=0.8, ls=(0, (3, 2)))
ax.text(0.5, 2.1, "passes verification", ha="center", fontsize=7.5, color="#52606d")
ax.text(3.5, 2.1, "corrupted: weight falls with severity", ha="center", fontsize=7.5,
        color="#52606d")
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2),
          handletextpad=0.3, columnspacing=1.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_fault_alpha.{ext}"), dpi=600 if ext == "png" else None,
                bbox_inches="tight", pad_inches=0.03)
print("written")
