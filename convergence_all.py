"""convergence_all.py - client-wise and round-wise convergence for every method.

Outputs (results/plots, no on-figure titles for the paper):
  clientwise_r2_{model}.png    one panel per method: E1..E4 + Average test R2
                               per cumulative round (seed mean)
  clientwise_valloss_{model}.png  one panel per electrolyzer: end-of-round
                               local validation loss per method (seed mean)
Tables (results/tables):
  rounds_to_target_{model}.csv first cumulative round at which the node-
                               averaged calibration R2 reaches tau and stays
                               there for the rest of the run (per seed)
"""
import glob, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pdfl import config
R = config.RESULTS_DIR; PL = os.path.join(R, "plots"); TB = os.path.join(R, "tables")
METHODS = [("pdfl", "PDFL"), ("pdfl_uniform", "PDFL-Uniform"), ("cwt", "CWT"),
           ("cwt_ewc", "CWT+EWC"), ("dfedavg", "D-FedAvg"), ("dfedprox", "D-FedProx")]
MCOL = {"pdfl": "#1f77b4", "pdfl_uniform": "#ff7f0e", "cwt": "#8c564b",
        "cwt_ewc": "#9467bd", "dfedavg": "#2ca02c", "dfedprox": "#d62728"}
NCOL = {"E1": "#264653", "E2": "#2a9d8f", "E3": "#e76f51", "E4": "#8e44ad"}
NODES = [f"Electrolyzer_{i}" for i in range(1, 5)]

def cum_index(df):
    """map (Phase, Round) -> cumulative round; bootstrap = 0"""
    m, x = {}, 1
    for ph in sorted(df.Phase.unique()):
        if ph == 1:
            m[(1, -1)] = 0; continue
        for r in sorted(df[(df.Phase == ph) & (df.Round >= 0)].Round.unique()):
            m[(ph, r)] = x; x += 1
    return m

def wide(strat, model, col="R2"):
    runs = []
    for f in sorted(glob.glob(os.path.join(R, f"metrics_by_round_{strat}_{model}_seed*.csv"))):
        d = pd.read_csv(f); ci = cum_index(d)
        d = d[[(p, r) in ci for p, r in zip(d.Phase, d.Round)]].copy()
        d["X"] = [ci[(p, r)] for p, r in zip(d.Phase, d.Round)]
        w = d.pivot_table(index="X", columns="Node", values=col)
        w["Average"] = w[[c for c in NODES if c in w]].mean(axis=1)
        runs.append(w)
    return runs

def phase_lines(ax, labels=True):
    cum = 0.5
    for ph, c in config.PHASE_CONFIGS.items():
        if ph == 1:
            ax.axvline(cum, color="gray", ls=":", lw=.7); continue
        cum += c["rounds"]; ax.axvline(cum, color="gray", ls=":", lw=.7)
        if labels:
            ax.text(cum - c["rounds"] / 2, .02, f"P{ph}", ha="center", fontsize=7,
                    color="gray", transform=ax.get_xaxis_transform())

def clientwise_r2(model):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4), sharex=True, sharey=True)
    for ax, (s, lab) in zip(axes.flat, METHODS):
        runs = wide(s, model)
        if not runs:
            ax.set_visible(False); continue
        mean = sum(runs) / len(runs)
        for c in NODES + ["Average"]:
            if c not in mean: continue
            k = "Average" if c == "Average" else "E" + c[-1]
            ax.plot(mean.index, mean[c], lw=2.2 if k == "Average" else 1.2,
                    color="black" if k == "Average" else NCOL[k],
                    ls="--" if k == "Average" else "-", label=k)
        phase_lines(ax); ax.set_ylim(0, 1); ax.grid(alpha=.25)
        ax.text(.02, .97, lab, transform=ax.transAxes, va="top", fontsize=10, weight="bold")
    for ax in axes[1]: ax.set_xlabel("Cumulative round (0 = Phase-1 bootstrap)")
    for ax in axes[:, 0]: ax.set_ylabel("Global-test $R^2$")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=5, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(PL, f"clientwise_r2_{model}.png"), dpi=300); plt.close(fig)

def clientwise_valloss(model):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=False)
    for i, (ax, node) in enumerate(zip(axes, NODES)):
        for s, lab in METHODS:
            fs = sorted(glob.glob(os.path.join(R, f"loss_log_{s}_{model}_seed*.csv")))
            if not fs: continue
            ser = []
            for f in fs:
                d = pd.read_csv(f); d = d[(d.Node == node) & (d.Round >= 0)]
                if d.empty: continue
                last = d.groupby(["Phase", "Round"]).val_loss.min().reset_index()
                last = last.sort_values(["Phase", "Round"]).reset_index(drop=True)
                off = {2: 0, 3: 20, 4: 40}
                last["X"] = [off[p] + r + 1 for p, r in zip(last.Phase, last.Round)]
                ser.append(last.set_index("X").val_loss)
            if not ser: continue
            m = pd.concat(ser, axis=1).mean(axis=1)
            ax.plot(m.index, m.values, color=MCOL[s], lw=1.3, label=lab)
        phase_lines(ax, labels=False); ax.set_yscale("log"); ax.grid(alpha=.25)
        ax.text(.97, .97, f"$E_{i+1}$", transform=ax.transAxes, ha="right", va="top", fontsize=11)
        ax.set_xlabel("Cumulative round"); ax.set_xlim(0.5, 60.5)
    axes[0].set_ylabel("Local validation MSE (best epoch, log)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=9, ncol=6, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90)); fig.savefig(os.path.join(PL, f"clientwise_valloss_{model}.png"), dpi=300); plt.close(fig)

def rounds_to_target(model, taus=(0.80, 0.85, 0.90)):
    rows = []
    for s, lab in METHODS:
        for i, w in enumerate(wide(s, model, "Cal_R2")):
            avg = w["Average"].dropna()
            for t in taus:
                ok = avg >= t; first = None
                for x in avg.index:
                    if ok.loc[x:].all(): first = int(x); break
                rows.append({"Model": model, "Method": lab, "Seed": i, "Tau": t, "Round": first})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(TB, f"rounds_to_target_{model}.csv"), index=False)
    print(df.groupby(["Method", "Tau"]).Round.agg(["mean", "count"]).round(1))

if __name__ == "__main__":
    for m in ["minitab", "mlp"]:
        clientwise_r2(m); clientwise_valloss(m); rounds_to_target(m)
