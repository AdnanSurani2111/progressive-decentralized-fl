"""make_nlr_figures.py - real-world (NLR) figures for the PDFL manuscript,
built from ../data_nlr/voltage and ../results_nlr_voltage (vector PDF output).

fig_noniid_nlr.pdf    - per-node densities of selected NLR variables
fig_nlr_test_r2.pdf   - node-averaged test R2 of the five methods
fig_nlr_stress.pdf    - faulty-node test: R2 of E1, E2, E4 when E3 is corrupted
graphical_abstract.pdf/.png (in paper_figures/) - both datasets (also reads ../results_v3)

    python make_nlr_figures.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data_nlr", "voltage")
R = os.path.join(HERE, "..", "results_nlr_voltage")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

S = ["pdfl", "pdfl_uniform", "cwt", "dfedavg", "dfedprox"]
LAB = {"pdfl": "PDFL", "pdfl_uniform": "PDFL-Uniform", "cwt": "Vanilla Sequential",
       "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx"}
COL = dict(zip(S, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
HATCH = dict(zip(S, ["", "//", "..", "\\\\", "xx"]))
S6 = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
ST = ["pdfl", "pdfl_nobypass", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
LAB.update({"cwt_robust": "Robust Sequential", "pdfl_nobypass": "PDFL, no bypass"})
COL.update({"cwt_robust": "#6c5ce7", "pdfl_nobypass": "#9cc4f2"})
HATCH.update({"cwt_robust": "++", "pdfl_nobypass": ""})
MOD = {"minitab": "MiniTab Transformer", "mlp": "MLP"}
NODE = {1: "#2a6f97", 2: "#2a9d8f", 3: "#e07a5f", 4: "#8e6bb5"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#808080", "axes.labelcolor": "#222222",
                     "xtick.color": "#444444", "ytick.color": "#444444",
                     "hatch.color": "#ffffff", "hatch.linewidth": 0.8})


def grid(ax):
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


# 1. non-IID densities -----------------------------------------------------------
VARS = [("Voltage_V", "Stack voltage (V)"), ("CurrentCmd_A", "Current set-point (A)"),
        ("PT264_Pressure", "Pressure PT264"), ("RS209_Resistivity", "Water resistivity RS209"),
        ("TE218_Temp", "Stack temperature TE218"), ("H2_Flow_kg_h", "H$_2$ flow rate (kg/h)")]
nodes = {k: pd.read_csv(os.path.join(DATA, f"Electrolyzer{k}_data.csv")) for k in range(1, 5)}
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
for ax, (v, title) in zip(axes.ravel(), VARS):
    allv = pd.concat([d[v] for d in nodes.values()])
    lo, hi = allv.quantile(0.002), allv.quantile(0.998)
    xs = np.linspace(lo, hi, 300)
    for k, d in nodes.items():
        x = d[v].values
        if np.std(x) < 1e-9:
            continue
        ax.plot(xs, gaussian_kde(x)(xs), color=NODE[k], lw=1.6, label=f"$E_{k}$")
        ax.fill_between(xs, gaussian_kde(x)(xs), color=NODE[k], alpha=0.12)
    ax.set_title(title, fontsize=9.5); ax.set_yticks([]); grid(ax)
axes[0, 0].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
save(fig, "fig_noniid_nlr.pdf")

# 2. node-averaged test R2 ----------------------------------------------------------
fin = pd.read_csv(os.path.join(R, "final_results.csv"))
seedavg = fin.groupby(["Model", "Strategy", "Seed"]).R2.mean().reset_index()
lo = seedavg[seedavg.Strategy.isin(S6)].R2.min()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, m in zip(axes, ["minitab", "mlp"]):
    for i, s in enumerate(S6):
        v = seedavg[(seedavg.Model == m) & (seedavg.Strategy == s)].R2.values
        ax.bar(i, v.mean(), 0.62, color=COL[s], hatch=HATCH[s],
               yerr=v.std(ddof=1), capsize=3, ecolor="#555555", edgecolor="white", lw=0)
        ax.scatter(np.full(len(v), i), v, s=12, color="#222222", zorder=3)
        ax.text(i, v.mean() + v.std(ddof=1) + 0.002, f"{v.mean():.3f}",
                ha="center", fontsize=8.5)
    ax.set_xticks(range(len(S6)))
    ax.set_xticklabels([LAB[s].replace(" ", "\n") for s in S6], fontsize=8.5)
    ax.set_ylim(max(0.0, np.floor((lo - 0.01) * 50) / 50), 1.0)
    ax.set_title(MOD[m], fontsize=10.5); grid(ax)
axes[0].set_ylabel("Node-averaged test $R^2$")
save(fig, "fig_nlr_test_r2.pdf")

# 3. faulty-node test ---------------------------------------------------------------
st = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(R, "stress", "*.csv")))
st = st.groupby(["Model", "Strategy", "Seed"]).R2.mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 3.7), sharey=True)
for ax, m in zip(axes, ["minitab", "mlp"]):
    for i, s in enumerate(ST):
        v = st[(st.Model == m) & (st.Strategy == s)].R2
        med = float(v.median())
        ax.bar(i, max(med, 0), 0.62, color=COL[s], hatch=HATCH[s], edgecolor="white", lw=0)
        lbl = f"{med:.2f}" if med > -10 else "diverged"
        ax.text(i, max(med, 0) + 0.02, lbl, ha="center", fontsize=8.5)
    ax.set_xticks(range(len(ST)))
    ax.set_xticklabels([LAB[s].replace(" ", "\n") for s in ST], fontsize=7.5)
    ax.set_ylim(0, 1.0); ax.set_title(MOD[m], fontsize=10.5); grid(ax)
axes[0].set_ylabel("Test $R^2$ of $E_1$, $E_2$, $E_4$\n(median of 3 seeds)")
save(fig, "fig_nlr_stress.pdf")
# 4. graphical abstract (both datasets) -------------------------------------------
ctrl = pd.read_csv(os.path.join(HERE, "..", "results_v3", "final_results.csv"))
ctrl = ctrl.groupby(["Model", "Strategy", "Seed"]).R2.mean().reset_index()
fig = plt.figure(figsize=(14, 5.2))
fig.text(0.012, 0.96, "Progressive decentralized federated learning for "
         "hydrogen production prediction and forecasting", fontsize=14, weight="bold", va="top")
ax = fig.add_axes([0.005, 0.06, 0.22, 0.78]); ax.axis("off"); ax.set_aspect("equal")
pts = [(np.cos(a), np.sin(a)) for a in np.deg2rad([90, 0, -90, 180])]
for k, (x, y) in enumerate(pts):
    ax.add_patch(plt.Circle((x, y), 0.32, color=COL["pdfl"], alpha=0.9))
    ax.text(x, y, f"$E_{k + 1}$", ha="center", va="center", color="white", fontsize=13)
for k in range(4):
    (x1, y1), (x2, y2) = pts[k], pts[(k + 1) % 4]
    ax.annotate("", xy=(x2 * 0.72 + x1 * 0.28, y2 * 0.72 + y1 * 0.28),
                xytext=(x1 * 0.72 + x2 * 0.28, y1 * 0.72 + y2 * 0.28),
                arrowprops=dict(arrowstyle="-|>", color="#33415c", lw=1.4))
ax.text(0, 0, "weight by\nverified\nperformance", ha="center", va="center", fontsize=9)
ax.text(0, -1.62, "Nodes join in deployment order;\nnon-IID voltage bands", ha="center",
        fontsize=9)
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.95, 1.45)
panels = [("Controlled data: test $R^2$ (MiniTab)", ctrl, 0.85),
          ("Real-world NLR data: test $R^2$ (MiniTab)", seedavg, 0.95),
          ("NLR, faulty peer: $R^2$ of other nodes (MiniTab)", st, 0.0)]
for j, (title, d, ylo) in enumerate(panels):
    ax = fig.add_axes([0.27 + j * 0.245, 0.17, 0.205, 0.62])
    for i, s in enumerate(S):
        v = d[(d.Model == "minitab") & (d.Strategy == s)].R2
        if j < 2:
            val = v.mean(); txt = f"{val:.3f}"
        else:
            val = float(v.median()); txt = f"{val:.2f}" if val > -10 else "div."
        ax.bar(i, max(val, 0), 0.62, color=COL[s], hatch=HATCH[s], edgecolor="white", lw=0)
        ax.text(i, max(val, 0) + (1.0 - ylo) * 0.012, txt, ha="center", fontsize=7.5)
    ax.set_xticks(range(len(S)))
    ax.set_xticklabels([LAB[s].replace(" ", "\n").replace("-", "-\n", 1)
                        if s.startswith("d") else LAB[s].replace(" ", "\n") for s in S],
                       fontsize=7)
    ax.set_ylim(ylo, 1.0); ax.set_title(title, fontsize=9.5); grid(ax)
fig.savefig(os.path.join(HERE, "graphical_abstract.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(HERE, "graphical_abstract.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("NLR figures and graphical abstract written")
