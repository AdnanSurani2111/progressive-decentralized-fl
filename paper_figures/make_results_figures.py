"""make_results_figures.py - controlled-data results figures for the
PDFL manuscript, built from ../results_v3 (vector PDF output).
NLR (real-world) figures and the graphical abstract: make_nlr_figures.py.

    python make_results_figures.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results_v3")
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
NODES = ["Electrolyzer_1", "Electrolyzer_2", "Electrolyzer_3", "Electrolyzer_4"]
PB = {"minitab": 25697 * 4, "mlp": 4545 * 4}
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


fin = pd.read_csv(os.path.join(R, "final_results.csv"))
seedavg = fin.groupby(["Model", "Strategy", "Seed"]).R2.mean().reset_index()

# 1. node-averaged test R2 -------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, m in zip(axes, ["minitab", "mlp"]):
    for i, s in enumerate(S6):
        v = seedavg[(seedavg.Model == m) & (seedavg.Strategy == s)].R2.values
        ax.bar(i, v.mean(), 0.62, color=COL[s], hatch=HATCH[s],
               yerr=v.std(ddof=1), capsize=3, ecolor="#555555", edgecolor="white", lw=0)
        ax.scatter(np.full(len(v), i), v, s=12, color="#222222", zorder=3)
        ax.text(i, v.mean() + v.std(ddof=1) + 0.004, f"{v.mean():.3f}",
                ha="center", fontsize=8.5)
    ax.set_xticks(range(len(S6)))
    ax.set_xticklabels([LAB[s].replace(" ", "\n") for s in S6], fontsize=8)
    ax.set_ylim(0.84, 1.0); ax.set_title(MOD[m], fontsize=10.5); grid(ax)
axes[0].set_ylabel("Node-averaged test $R^2$")
save(fig, "fig_test_r2.pdf")

# 2. phase-wise per-node R2 --------------------------------------------------------
pw = pd.read_csv(os.path.join(R, "tables", "paper_phasewise.csv"))
for m in ["minitab", "mlp"]:
    d = pw[pw.Model == m]
    pairs = [(p, n) for p in (2, 3, 4) for n in NODES[:p]]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    w = 0.16
    for k, s in enumerate(S):
        vals = [d[(d.Phase == p) & (d.Node == n) & (d.Strategy == s)].R2.values[0]
                for p, n in pairs]
        ax.bar(np.arange(len(pairs)) + (k - 2) * w, vals, w, color=COL[s],
               hatch=HATCH[s], label=LAB[s], edgecolor="white", lw=0)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([f"P{p}\n$E_{n[-1]}$" for p, n in pairs])
    for b in (1.5, 4.5):
        ax.axvline(b, color="#bbbbbb", lw=0.8, ls="--")
    ax.set_ylim(0.5 if m == "minitab" else 0.75, 1.0)
    ax.set_ylabel("Test $R^2$ (mean of 8 seeds)"); grid(ax)
    ax.legend(ncol=5, frameon=False, fontsize=8.5, loc="upper left",
              bbox_to_anchor=(0, 1.13))
    save(fig, f"fig_phasewise_{m}.pdf")

# 3. convergence: node-averaged test R2 per collaborative round ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, m in zip(axes, ["minitab", "mlp"]):
    for s in S:
        cs = []
        for f in sorted(glob.glob(os.path.join(R, f"metrics_by_round_{s}_{m}_seed*.csv"))):
            d = pd.read_csv(f)
            d = d[(d.Phase > 1) & (d.Round >= 0)]
            d = d.assign(Cum=d.Phase.map({2: 0, 3: 20, 4: 40}) + d.Round + 1)
            cs.append(d.groupby("Cum").R2.mean())
        c = pd.concat(cs, axis=1).mean(axis=1)
        ax.plot(c.index, c.values, color=COL[s], lw=1.8, label=LAB[s])
    for b in (20.5, 40.5):
        ax.axvline(b, color="#bbbbbb", lw=0.8, ls="--")
    ax.set_ylim(0.4, 1.0); ax.set_xlabel("Collaborative round")
    ax.set_title(MOD[m], fontsize=10.5); grid(ax)
axes[0].set_ylabel("Node-averaged test $R^2$")
axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "fig_convergence.pdf")

# 4. calibration R2 against cumulative transmitted bytes ------------------------
def per_round(s, n):
    return n if s in ("pdfl", "pdfl_uniform", "cwt") else (2 if n == 2 else 2 * n)


fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, m in zip(axes, ["minitab", "mlp"]):
    for s in ["pdfl", "cwt", "dfedavg"]:
        curves = []
        for f in sorted(glob.glob(os.path.join(R, f"metrics_by_round_{s}_{m}_seed*.csv"))):
            d = pd.read_csv(f)
            d = d[(d.Phase > 1) & (d.Round >= 0)]
            cum, xs, ys = 0, [], []
            for (ph, rnd), g in d.groupby(["Phase", "Round"], sort=True):
                cum += per_round(s, ph) * PB[m]
                xs.append(cum / 1e6); ys.append(g.Cal_R2.mean())
                if s.startswith("pdfl") and rnd == d[d.Phase == ph].Round.max():
                    cum += 2 * ph * PB[m]   # end-of-phase cycle average
            curves.append(np.array(ys))
        Y = np.vstack(curves)
        ax.plot(xs, Y.mean(0), color=COL[s], lw=1.8, label=LAB[s])
        ax.fill_between(xs, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0),
                        color=COL[s], alpha=0.15, lw=0)
    for tau in (0.85, 0.90):
        ax.axhline(tau, color="#999999", lw=0.8, ls=":")
    ax.set_ylim(0.4, 1.0); ax.set_xlabel("Cumulative transmitted model bytes (MB)")
    ax.set_title(MOD[m], fontsize=10.5); grid(ax)
axes[0].set_ylabel("Node-averaged calibration $R^2$")
axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "fig_bytes.pdf")

# 5. forgetting per local step ---------------------------------------------------
fg = []
for f in glob.glob(os.path.join(R, "forgetting_log_*_seed*.csv")):
    d = pd.read_csv(f)
    d = d[((d.Call > 1) | (d.Node != "Electrolyzer_1")) & (d.Node != d.Region)]
    fg.append(d.assign(Drop=d.Pre_R2 - d.Post_R2))
fg = pd.concat(fg)
fs = fg.groupby(["Model", "Strategy", "Seed"]).Drop.median().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, m in zip(axes, ["minitab", "mlp"]):
    for i, s in enumerate(S):
        v = fs[(fs.Model == m) & (fs.Strategy == s)].Drop.values
        ax.bar(i, v.mean(), 0.62, color=COL[s], hatch=HATCH[s], yerr=v.std(ddof=1),
               capsize=3, ecolor="#555555", edgecolor="white", lw=0)
        ax.text(i, v.mean() + v.std(ddof=1) + 0.001, f"{v.mean():.3f}",
                ha="center", fontsize=8.5)
    ax.set_xticks(range(len(S)))
    ax.set_xticklabels([LAB[s].replace(" ", "\n") for s in S], fontsize=8.5)
    ax.set_title(MOD[m], fontsize=10.5); grid(ax)
axes[0].set_ylabel("Median $R^2$ lost on other regions\nper local training call")
save(fig, "fig_forgetting.pdf")

# 6. faulty-peer stress test ------------------------------------------------------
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
save(fig, "fig_stress.pdf")

# 7. predicted against measured, final PDFL models ---------------------------
fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), sharex=True, sharey=True)
for r, m in enumerate(["minitab", "mlp"]):
    for c, n in enumerate(NODES):
        ax = axes[r, c]
        ps = [pd.read_csv(os.path.join(R, "predictions", f"pdfl_{m}_seed{k}_{n}.csv"))
              for k in (0, 1, 2)]
        p = pd.concat(ps)
        ax.scatter(p.actual, p.predicted, s=4, alpha=0.35, color=COL["pdfl"], lw=0)
        lim = [0, max(p.actual.max(), p.predicted.max()) * 1.03]
        ax.plot(lim, lim, ls="--", color="#555555", lw=0.9)
        r2 = np.mean([1 - ((q.predicted - q.actual) ** 2).sum()
                      / ((q.actual - q.actual.mean()) ** 2).sum() for q in ps])
        rmse = np.mean([np.sqrt(((q.predicted - q.actual) ** 2).mean()) for q in ps])
        ax.text(0.04, 0.95, f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.5)
        ax.set_title(f"{MOD[m]}, $E_{c + 1}$", fontsize=9.5)
        if r == 1:
            ax.set_xlabel("Measured H$_2$ flow rate")
        if c == 0:
            ax.set_ylabel("Predicted H$_2$ flow rate")
save(fig, "fig_actual_pred.pdf")

# graphical abstract: see make_nlr_figures.py (uses both datasets)
print("figures written to", OUT)
