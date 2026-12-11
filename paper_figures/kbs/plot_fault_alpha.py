"""plot_fault_alpha.py - weight PDFL gave to models sent by a faulty node.

Reads results_v4_tables/fault_alpha_beta_summary.csv
(export_fault_alpha.py) and writes paper_figures/kbs/figs/fig_fault_alpha.pdf/.png:
mean applied alpha (full weight = 1, zero weight = 0) per fault, log scale,
sized for one column of the two-column layout.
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
TIMES = "×"
labels = [f"Noise\n{TIMES}0.1", "Stale", f"Noise\n{TIMES}1", f"Noise {TIMES}1\nat $E_2$",
          f"Noise\n{TIMES}3", "Sign\nflip"]
series = [("Controlled", "MiniTab Transformer", "#1f5f99", "o", True),
          ("Controlled", "MLP", "#1f5f99", "o", False),
          ("NLR", "MiniTab Transformer", "#b5452c", "s", True),
          ("NLR", "MLP", "#b5452c", "s", False)]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#606060", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(figsize=(3.45, 2.5))
x = np.arange(len(faults))
off = np.linspace(-0.27, 0.27, len(series))
for (ds, mo, c, m, filled), dx in zip(series, off):
    g = d[(d.Dataset == ds) & (d.Model == mo)].set_index("Fault").reindex(faults)
    v = np.clip(g[col].astype(float).values, 1e-3, None)
    ax.plot(x + dx, v, ls="none", marker=m, ms=4.4, mec=c, mew=1.0,
            mfc=c if filled else "white", label=f"{ds}, {mo.replace(' Transformer', '')}",
            zorder=3)
ax.set_yscale("log")
ax.set_ylim(7e-4, 3.0)
ax.set_xlim(-0.55, len(faults) - 0.45)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Mean weight $\\alpha$ on the\nfaulty node's models")
ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
ax.axvline(1.5, color="#aaaaaa", lw=0.6, ls=(0, (3, 2)))
ax.text(0.5, 1.9, "valid model", ha="center", fontsize=7, color="#555555")
ax.text(3.5, 1.9, "corrupted model", ha="center", fontsize=7, color="#555555")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.42, -0.25),
          handletextpad=0.2, columnspacing=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_fault_alpha.{ext}"), dpi=600 if ext == "png" else None,
                bbox_inches="tight", pad_inches=0.02)
print("written")
