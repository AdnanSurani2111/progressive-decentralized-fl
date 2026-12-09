"""make_roundwise_figures.py - round-wise and phase-wise comparison of PDFL and baselines.

For every setting (controlled, NLR, NLR day-ahead, NLR week-ahead, NLR 8-node)
and every model (MiniTab Transformer, MLP), two separate figures:

  roundwise_<setting>_<model>.pdf/.png  test R2 at every round of every phase
                                        (mean over seeds; band = +-1 std for PDFL)
  phasewise_<setting>_<model>.pdf/.png  test R2 at the last round of each phase
                                        (mean over seeds, error bar = 1 std)

Test R2 is averaged over the nodes evaluated in each round. These are the raw
per-round models; the values in the paper's tables are the reported models
chosen at the end of each phase, so they can be higher.

    python make_roundwise_figures.py        (reads ../results_*/metrics_by_round_*.csv)
Output: figs/roundwise/
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "figs", "roundwise")
os.makedirs(OUT, exist_ok=True)

SETTINGS = [("controlled", "results_v3", "Controlled data"),
            ("nlr", "results_nlr_voltage", "NLR data"),
            ("nlr_dayahead", "results_nlr_forecast_day", "NLR day-ahead forecasting"),
            ("nlr_weekahead", "results_nlr_forecast_week", "NLR week-ahead forecasting"),
            ("nlr_8node", "results_nlr_voltage_8nodes", "NLR data, eight-node ring")]
S = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
LAB = {"pdfl": "PDFL (proposed)", "pdfl_uniform": "PDFL-Uniform",
       "cwt": "Vanilla Sequential", "cwt_robust": "Robust Sequential",
       "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx"}
COL = {"pdfl": "#257de0", "pdfl_uniform": "#f47230", "cwt": "#00b894",
       "cwt_robust": "#6c5ce7", "dfedavg": "#f2a600", "dfedprox": "#ee7fac"}
MARK = {"pdfl": "o", "pdfl_uniform": "s", "cwt": "^", "cwt_robust": "v",
        "dfedavg": "D", "dfedprox": "P"}
HATCH = {"pdfl": "", "pdfl_uniform": "//", "cwt": "..", "cwt_robust": "++",
         "dfedavg": "\\\\", "dfedprox": "xx"}
MOD = {"minitab": "MiniTab Transformer", "mlp": "MLP"}
PAT = re.compile(r"metrics_by_round_(.+)_(minitab|mlp)_seed(\d+)\.csv$")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#808080", "axes.labelcolor": "#222222",
                     "xtick.color": "#444444", "ytick.color": "#444444",
                     "hatch.color": "#ffffff", "hatch.linewidth": 0.8})


def load(folder, model):
    rows = []
    for f in glob.glob(os.path.join(BASE, folder, f"metrics_by_round_*_{model}_seed*.csv")):
        m = PAT.search(os.path.basename(f))
        if not m or m.group(1) not in S:
            continue
        d = pd.read_csv(f)
        d = d[d.Round >= 0]  # round -1 = joining node before training
        d = d.groupby(["Phase", "Round"], as_index=False).R2.mean()
        d["Method"], d["Seed"] = m.group(1), int(m.group(3))
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    st = d.groupby(["Method", "Phase", "Round"]).R2.agg(["mean", "std", "count"]).reset_index()
    return st.sort_values(["Method", "Phase", "Round"]), d.Seed.nunique()


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def ylim_low(values):
    # keep the axis readable: early rounds of the first phase can be far below 0
    lo = np.nanpercentile(values, 3)
    return max(np.floor(lo * 10) / 10 - 0.05, -0.5)


def roundwise(st, nseeds, key, title, model):
    phases = sorted(st.Phase.unique())
    nr = st.Round.max() + 1
    fig, ax = plt.subplots(figsize=(max(7.2, 1.55 * len(phases) + 2.6), 3.9))
    for i, p in enumerate(phases):
        x0 = i * nr + 0.5
        if i % 2 == 0:
            ax.axvspan(x0, x0 + nr, color="#f3f5f8", zorder=0, lw=0)
        if i:
            ax.axvline(x0, color="#b0b0b0", lw=0.8, ls=":", zorder=1)
    lo = ylim_low(st["mean"].values)
    for s in S[::-1]:  # PDFL drawn last, on top
        g = st[st.Method == s]
        if g.empty:
            continue
        x = (g.Phase.map({p: i for i, p in enumerate(phases)}) * nr + g.Round + 1).values
        y, sd = g["mean"].values, g["std"].fillna(0).values
        main = s == "pdfl"
        for i in range(len(phases)):  # break the line between phases
            k = (x > i * nr) & (x <= (i + 1) * nr)
            if main:  # spread across seeds shown for PDFL only, to keep lines readable
                ax.fill_between(x[k], y[k] - sd[k], y[k] + sd[k], color=COL[s],
                                alpha=0.18, lw=0, zorder=2)
            ax.plot(x[k], y[k], color=COL[s], lw=2.2 if main else 1.3,
                    marker=MARK[s], ms=3.2 if main else 2.6, markevery=4,
                    zorder=5 if main else 3, label=LAB[s] if i == 0 else None)
    for i, p in enumerate(phases):
        ax.text(i * nr + 0.5 + nr / 2, 1.0, f"Phase {p}\n({p} nodes)", ha="center",
                va="bottom", fontsize=8, color="#444444",
                transform=ax.get_xaxis_transform())
    ax.set_xlim(0.5, len(phases) * nr + 0.5)
    ax.set_ylim(lo, 1.0)
    ax.set_xlabel("Communication round (cumulative over phases; 20 rounds per phase)")
    ax.set_ylabel("Node-averaged test $R^2$")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"{title} - {MOD[model]}: round-wise comparison "
                 f"(mean of {nseeds} seeds; PDFL band = $\\pm$1 std)", fontsize=10, pad=26)
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: [LAB[s] for s in S].index(l[i]))
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8,
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, f"roundwise_{key}_{model}")


def phasewise(st, nseeds, key, title, model):
    last = st[st.Round == st.Round.max()]
    phases = sorted(last.Phase.unique())
    w = 0.8 / len(S)
    fig, ax = plt.subplots(figsize=(max(6.4, 1.25 * len(phases) + 2.6), 3.6))
    allv = []
    for j, s in enumerate(S):
        g = last[last.Method == s].set_index("Phase").reindex(phases)
        xs = np.arange(len(phases)) + (j - (len(S) - 1) / 2) * w
        y = g["mean"].values
        allv += list(y - g["std"].fillna(0).values)
        ax.bar(xs, y, w, yerr=g["std"].values, color=COL[s], hatch=HATCH[s],
               edgecolor="white", lw=0.6, capsize=1.8, ecolor="#555555", label=LAB[s])
    lo = ylim_low(np.array(allv))
    lo = min(lo, 0.0) if lo < 0 else lo
    for i, p in enumerate(phases):  # annotate the PDFL value of each phase
        v = last[(last.Method == "pdfl") & (last.Phase == p)]["mean"]
        if len(v):
            xs = i + (0 - (len(S) - 1) / 2) * w
            ax.text(xs, lo + 0.01 * (1 - lo), f"{v.iloc[0]:.3f}", rotation=90, ha="center",
                    va="bottom", fontsize=6.5, color="white", fontweight="bold")
    ax.set_xticks(range(len(phases)))
    ax.set_xticklabels([f"Phase {p}\n({p} nodes)" for p in phases], fontsize=8.5)
    ax.set_ylim(lo, 1.0)
    ax.set_ylabel("Node-averaged test $R^2$\nat the end of the phase")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    ax.set_title(f"{title} - {MOD[model]}: phase-wise comparison "
                 f"(mean of {nseeds} seeds, bar = 1 std)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    save(fig, f"phasewise_{key}_{model}")
    return last.assign(Setting=title, Model=MOD[model])


def main():
    tables = []
    for key, folder, title in SETTINGS:
        for model in MOD:
            st, nseeds = load(folder, model)
            roundwise(st, nseeds, key, title, model)
            tables.append(phasewise(st, nseeds, key, title, model))
            print(f"{key}_{model}: {nseeds} seeds")
    t = pd.concat(tables)
    t = t.pivot_table(index=["Setting", "Model", "Phase"], columns="Method", values="mean")
    t = t[S].rename(columns=LAB).round(4)
    t.to_csv(os.path.join(OUT, "phasewise_end_of_phase_R2.csv"))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
