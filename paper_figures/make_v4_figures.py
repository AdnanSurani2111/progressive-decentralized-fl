"""make_v4_figures.py - figures of the extended study (vector PDF output).

fig_forecast_r2.pdf        day-ahead / week-ahead forecasting: test R2 of all methods
fig_forecast_sched_err.pdf test R2 against the error of the planned schedule
fig_forecast_days.pdf      measured vs forecast H2 flow on each node's target day
fig_fault_sweep.pdf        faulty-node study: R2 of the other nodes per fault setting
fig_scal8.pdf              8-node ring: test R2 of all methods

    python make_v4_figures.py      (after python ../analyze_v4.py)
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..")
OUT = os.path.join(HERE, "figs")
os.makedirs(OUT, exist_ok=True)

S = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox", "local", "central"]
LAB = {"pdfl": "PDFL", "pdfl_nobypass": "PDFL, no bypass", "pdfl_uniform": "PDFL-Uniform",
       "cwt": "Vanilla Sequential", "cwt_robust": "Robust Sequential",
       "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx", "local": "Local only",
       "central": "Centralized"}
COL = {"pdfl": "#257de0", "pdfl_nobypass": "#9cc4f2", "pdfl_uniform": "#f47230",
       "cwt": "#00b894", "cwt_robust": "#6c5ce7", "dfedavg": "#f2a600",
       "dfedprox": "#ee7fac", "local": "#9e9e9e", "central": "#4d4d4d"}
HATCH = {"pdfl": "", "pdfl_nobypass": "", "pdfl_uniform": "//", "cwt": "..",
         "cwt_robust": "++", "dfedavg": "\\\\", "dfedprox": "xx", "local": "--",
         "central": "oo"}
MOD = {"minitab": "MiniTab Transformer", "mlp": "MLP"}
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


def seed_avg(rdir):
    f = pd.read_csv(os.path.join(BASE, rdir, "final_results.csv"))
    cols = ["R2"] + [c for c in f.columns if c.startswith("R2_sched")]
    return f.groupby(["Model", "Strategy", "Seed"])[cols].mean().reset_index()


def bars(ax, sa, m, methods, lo_pad=0.01):
    vals = []
    for i, s in enumerate(methods):
        v = sa[(sa.Model == m) & (sa.Strategy == s)].R2.values
        if len(v) == 0:
            continue
        sd = v.std(ddof=1) if len(v) > 1 else 0
        ax.bar(i, v.mean(), 0.66, color=COL[s], hatch=HATCH[s], yerr=sd, capsize=2.5,
               ecolor="#555555", edgecolor="white", lw=0)
        ax.scatter(np.full(len(v), i), v, s=7, color="#222222", zorder=3)
        ax.text(i, v.mean() + sd + 0.002, f"{v.mean():.3f}", ha="center", fontsize=7.5,
                rotation=90, va="bottom")
        vals.extend(v)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([LAB[s].replace(" ", "\n") for s in methods], fontsize=7.5)
    lo = min(vals) if vals else 0.9
    ax.set_ylim(max(0.0, np.floor((lo - lo_pad) * 50) / 50), 1.0)
    grid(ax)


# 1. forecasting accuracy --------------------------------------------------------
have = {k: os.path.exists(os.path.join(BASE, f"results_nlr_forecast_{k}", "final_results.csv"))
        for k in ("day", "week")}
if all(have.values()):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharey="row")
    for r, k in enumerate(("day", "week")):
        sa = seed_avg(f"results_nlr_forecast_{k}")
        for c, m in enumerate(("minitab", "mlp")):
            bars(axes[r, c], sa, m, S, lo_pad=0.02)
            axes[r, c].set_title(f"{'Day' if k == 'day' else 'Week'}-ahead, {MOD[m]}",
                                 fontsize=10)
        axes[r, 0].set_ylabel("Node-averaged test $R^2$\n(target days)")
    fig.tight_layout()
    save(fig, "fig_forecast_r2.pdf")

    # 2. schedule-error robustness (day-ahead)
    sa = seed_avg("results_nlr_forecast_day")
    errs = [0, 5, 10, 20, 30]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, m in zip(axes, ("minitab", "mlp")):
        for s in ["pdfl", "cwt", "cwt_robust", "dfedavg", "dfedprox", "local", "central"]:
            g = sa[(sa.Model == m) & (sa.Strategy == s)]
            if g.empty:
                continue
            y = [g.R2.mean()] + [g[f"R2_sched_err{e}"].mean() for e in errs[1:]]
            ax.plot(errs, y, marker="o", ms=4, lw=1.8 if s == "pdfl" else 1.2,
                    color=COL[s], label=LAB[s], ls="--" if s in ("local", "central") else "-")
        ax.axvspan(8, 12, color="#dfe9f7", zorder=0)
        ax.axvspan(18, 32, color="#f3e6da", zorder=0)
        ax.set_xticks(errs); ax.set_xlabel("Error of the planned set-point schedule (%)")
        ax.set_title(MOD[m], fontsize=10.5); grid(ax)
    axes[0].set_ylabel("Day-ahead test $R^2$")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "fig_forecast_sched_err.pdf")

    # 3. target-day forecasts (day-ahead, MiniTab, seed 0)
    ddir = os.path.join(BASE, "data_nlr", "forecast_day")
    test = pd.read_csv(os.path.join(ddir, "Electrolyzer_global_test_data.csv"))
    pred_dir = os.path.join(BASE, "results_nlr_forecast_day", "predictions")
    names = {"Electrolyzer_1": "$E_1$ wind", "Electrolyzer_2": "$E_2$ historical wind",
             "Electrolyzer_3": "$E_3$ solar PV", "Electrolyzer_4": "$E_4$ simulated tidal"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4))
    for ax, (c, g) in zip(axes.ravel(), test.groupby("client")):
        idx = g.index.values
        t = g.Run_time_min.values / 60
        o = np.argsort(t, kind="stable")
        ax.plot(t[o], g.H2_Flow_kg_h.values[o], color="#222222", lw=1.3, label="Measured")
        for s, ls in (("pdfl", "-"), ("local", "--")):
            fp = os.path.join(pred_dir, f"{s}_minitab_seed0_{c}.csv")
            if os.path.exists(fp):
                p = pd.read_csv(fp).predicted.values[idx]
                lab = ("PDFL forecast" if s == "pdfl"
                       else "Forecast of a model trained only on this node")
                ax.plot(t[o], p[o], ls=ls, lw=1.2, color=COL[s], label=lab)
        ax.set_title(f"Target day of {names[c]}", fontsize=10)
        ax.set_xlabel("Hours since start of operation"); ax.set_ylabel("H$_2$ flow (kg/h)")
        grid(ax); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_forecast_days.pdf")

# 4. fault sweep ---------------------------------------------------------------------
st = os.path.join(BASE, "results_v4_tables", "stress_all.csv")
if os.path.exists(st):
    st = pd.read_csv(st)
    SET = ["noise0.1_E3", "noise1_E3", "noise3_E3", "signflip_E3", "stale_E3", "noise1_E2"]
    SLAB = ["Noise 0.1x", "Noise 1x\n(default)", "Noise 3x", "Sign flip", "Stale model",
            "Noise 1x\nat $E_2$"]
    MS = ["pdfl", "pdfl_nobypass", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), sharey=True)
    for r, ds in enumerate(("controlled", "nlr")):
        for c, m in enumerate(("minitab", "mlp")):
            ax = axes[r, c]
            w = 0.13
            for j, s in enumerate(MS):
                xs, ys = [], []
                for i, se in enumerate(SET):
                    g = st[(st.Dataset == ds) & (st.Model == m) & (st.Strategy == s)
                           & (st.Setting == se)]
                    if g.empty:
                        continue
                    xs.append(i + (j - 2.5) * w); ys.append(float(g.Median.iloc[0]))
                ax.bar(xs, np.clip(ys, 0, None), w, color=COL[s], hatch=HATCH[s],
                       edgecolor="white", lw=0, label=LAB[s])
                for x, y in zip(xs, ys):
                    if y < 0:
                        ax.text(x, 0.02, "<0", ha="center", fontsize=6, rotation=90,
                                color=COL[s])
            ax.set_xticks(range(len(SET))); ax.set_xticklabels(SLAB, fontsize=8)
            ax.set_ylim(0, 1.0); grid(ax)
            ax.set_title(f"{'Controlled' if ds == 'controlled' else 'Real-world NLR'}, "
                         f"{MOD[m]}", fontsize=10)
        axes[r, 0].set_ylabel("Test $R^2$ of the other nodes\n(median of 3 seeds)")
    axes[0, 1].legend(frameon=False, fontsize=8, ncol=3, loc="upper right",
                      bbox_to_anchor=(1.0, 1.25))
    fig.tight_layout()
    save(fig, "fig_fault_sweep.pdf")

# 5. scalability --------------------------------------------------------------------
if os.path.exists(os.path.join(BASE, "results_nlr_voltage_8nodes", "final_results.csv")):
    sa = seed_avg("results_nlr_voltage_8nodes")
    MS = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, m in zip(axes, ("minitab", "mlp")):
        bars(ax, sa, m, MS)
        ax.set_title(MOD[m], fontsize=10.5)
    axes[0].set_ylabel("Node-averaged test $R^2$, 8 nodes")
    save(fig, "fig_scal8.pdf")
print("v4 figures written to", OUT)
