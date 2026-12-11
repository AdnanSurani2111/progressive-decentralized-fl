"""plot_phases.py - phase-wise figures and the phase-wise LaTeX tables.

Writes to paper_figures/kbs/figs:
  fig_phase_data.pdf/.png   records held by the ring in each phase, stacked by node
                            (controlled and NLR data, voltage band of each node)
  fig_phasewise.pdf/.png    test R2 of every electrolyzer in every phase, six methods,
                            both datasets and both models
and to paper_figures/kbs/tables/tab_phasewise_<dataset>.tex the table bodies (bold = best per row).
Source: results_*/tables/paper_phasewise.csv (model with the highest calibration R2
within the phase, mean over eight seeds).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..", "..")
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)
TEX = os.path.join(HERE, "tables")
os.makedirs(TEX, exist_ok=True)
METH = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
NAME = {"pdfl": "PDFL", "pdfl_uniform": "PDFL-Uniform", "cwt": "Vanilla Sequential",
        "cwt_robust": "Robust Sequential", "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx"}
COL = {"pdfl": "#0b5394", "pdfl_uniform": "#e69f00", "cwt": "#009e73",
       "cwt_robust": "#cc79a7", "dfedavg": "#d55e00", "dfedprox": "#56b4e9"}
MARK = {"pdfl": "o", "pdfl_uniform": "s", "cwt": "^", "cwt_robust": "v", "dfedavg": "D",
        "dfedprox": "P"}
NODEG = {1: "#4a4a4a", 2: "#7a7a7a", 3: "#a6a6a6", 4: "#cfcfcf"}

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#606060", "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=600 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------ data held per phase
REC = {"Controlled dataset": ([1657, 648, 375, 283],
                              ["17.1–42.2 V", "42.2–48.7 V", "48.7–55.4 V", "55.4–78.7 V"]),
       "Field dataset (NLR)": ([8040, 3617, 2413, 2009],
                               ["320.6–369.6 V", "369.6–389.1 V", "389.1–394.7 V",
                                "394.7–407.2 V"])}
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7))
for ax, (title, (rec, band)) in zip(axs, REC.items()):
    for ph in range(1, 5):
        bottom = 0
        for k in range(1, ph + 1):
            ax.bar(ph, rec[k - 1], 0.56, bottom=bottom, color=NODEG[k], edgecolor="white",
                   lw=0.8)
            ax.text(ph, bottom + rec[k - 1] / 2, f"$E_{k}$", ha="center", va="center",
                    fontsize=7.5, color="white" if k <= 2 else "#222222")
            bottom += rec[k - 1]
        ax.text(ph, bottom * 1.015, f"{bottom:,}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([f"Phase {p}\n$E_1$" + (f"$-E_{p}$" if p > 1 else "") for p in range(1, 5)],
                       fontsize=7.5)
    ax.set_ylim(0, sum(rec) * 1.12)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.yaxis.grid(True, color="#e8e8e8", lw=0.5)
    ax.set_axisbelow(True)
    note = "\n".join(f"$E_{k}$: {b}" for k, b in enumerate(band, 1))
    ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=6.8,
            color="#444444")
axs[0].set_ylabel("Local records held in the ring")
fig.tight_layout(w_pad=1.5)
save(fig, "fig_phase_data")

# ------------------------------------------------------------------ phase-wise R2
pos, lab = [], []
x = 0.0
for ph in range(1, 5):
    for k in range(1, ph + 1):
        pos.append((ph, k, x))
        lab.append(f"$E_{k}$")
        x += 1
    x += 0.8
data = {d: pd.read_csv(os.path.join(CODE, f, "tables", "paper_phasewise.csv"))
        for d, f in (("Controlled", "results_v3"), ("NLR", "results_nlr_voltage"))}
panels = [("Controlled", "minitab", "Controlled dataset, MiniTab Transformer", (0.0, 1.0)),
          ("Controlled", "mlp", "Controlled dataset, MLP", (0.0, 1.0)),
          ("NLR", "minitab", "Field dataset (NLR), MiniTab Transformer", (0.5, 1.0)),
          ("NLR", "mlp", "Field dataset (NLR), MLP", (0.5, 1.0))]
fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6))
for ax, (ds, model, title, ylim) in zip(axs.flat, panels):
    d = data[ds]
    d = d[d.Model == model]
    off = np.linspace(-0.3, 0.3, len(METH))
    for j, m in enumerate(METH):
        xs, ys = [], []
        for ph, k, xp in pos:
            v = d[(d.Strategy == m) & (d.Phase == ph) & (d.Node == f"Electrolyzer_{k}")].R2
            xs.append(xp + off[j])
            ys.append(float(v.iloc[0]))
        ys = np.array(ys)
        ax.plot(xs, np.where(ys < ylim[0], np.nan, ys), ls="none", marker=MARK[m], ms=3.6,
                mfc=COL[m], mec=COL[m], mew=0.5, label=NAME[m], zorder=3 if m == "pdfl" else 2)
    low = d[(d.Phase == 1)].R2.iloc[0]
    if low < ylim[0]:
        ax.annotate("Phase 1: " + f"{low:.2f}".replace("-", "−"), xy=(0, ylim[0]), xytext=(0.45, ylim[0] + 0.1),
                    fontsize=7, color="#444444",
                    arrowprops=dict(arrowstyle="->", color="#777777", lw=0.6))
    starts = [p[2] for p in pos if p[1] == 1]
    for s in starts[1:]:
        ax.axvline(s - 0.9, color="#c8c8c8", lw=0.6, ls=(0, (3, 2)))
    for ph in range(1, 5):
        xs_ph = [p[2] for p in pos if p[0] == ph]
        ax.text(np.mean(xs_ph), ylim[0] - (ylim[1] - ylim[0]) * 0.2, f"Phase {ph}",
                ha="center", va="top", fontsize=7.5)
    ax.set_xticks([p[2] for p in pos])
    ax.set_xticklabels(lab, fontsize=7.5)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.7, pos[-1][2] + 0.7)
    ax.yaxis.grid(True, color="#e8e8e8", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8.5, pad=3)
for ax in axs[:, 0]:
    ax.set_ylabel("Test $R^2$")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, -0.04), handletextpad=0.2, columnspacing=1.0)
fig.tight_layout(h_pad=2.4, rect=(0, 0.04, 1, 1))
save(fig, "fig_phasewise")


# ------------------------------------------------------------------ LaTeX table bodies
def body(d):
    rows = []
    for ph in range(1, 5):
        for k in range(1, ph + 1):
            cells = []
            for model in ("minitab", "mlp"):
                v = {m: float(d[(d.Model == model) & (d.Strategy == m) & (d.Phase == ph)
                                & (d.Node == f"Electrolyzer_{k}")].R2.iloc[0]) for m in METH}
                best = max(v.values())
                for m in METH:
                    s = f"{v[m]:.3f}".replace("-", "$-$")
                    cells.append(f"\\textbf{{{s}}}" if (ph > 1 and abs(v[m] - best) < 5e-4) else s)
            ph_cell = (f"\\multirow{{{ph}}}{{*}}{{{ph}}}" if k == 1 and ph > 1 else
                       (str(ph) if ph == 1 else ""))
            rows.append(f"{ph_cell} & $E_{k}$ & " + " & ".join(cells) + r" \\")
        if ph < 4:
            rows.append(r"\midrule")
    return "\n".join(rows) + "\n"


for ds, f in (("controlled", "results_v3"), ("nlr", "results_nlr_voltage")):
    d = pd.read_csv(os.path.join(CODE, f, "tables", "paper_phasewise.csv"))
    open(os.path.join(TEX, f"tab_phasewise_{ds}.tex"), "w", encoding="utf-8").write(body(d))
print("written")
