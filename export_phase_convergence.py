"""export_phase_convergence.py - simple round-wise CSV and one convergence plot per phase.

Model: MiniTab Transformer (the best model on both datasets).
For the controlled and the NLR data it writes

  results_v4_tables/roundwise_simple_<dataset>_minitab.csv
      Phase | Nodes in ring | Round | Method | Electrolyzer_1..4 | Node average
      every cell = test R2 "mean ± std" over the 8 seeds.
      Phase 1 = E1 trained alone for 150 epochs; identical for all methods.
  results_v4_tables/phase1_epochwise_simple_<dataset>_minitab.csv
      Epoch | Test R2 | Validation loss   (mean ± std over seeds)
  paper_figures/figs/convergence_by_phase/convergence_<dataset>_minitab_phase<k>.pdf/.png
      one file per phase: Phase 1 by epoch, Phases 2-4 by round, all methods.

Needs phase1_epochwise.py to have been run first (for Phase 1).
    python export_phase_convergence.py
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
TAB = os.path.join(HERE, "results_v4_tables")
FIG = os.path.join(HERE, "paper_figures", "figs", "convergence_by_phase")
os.makedirs(FIG, exist_ok=True)

MODEL = "minitab"
DATASETS = [("controlled", "results_v3", "Controlled data"),
            ("nlr", "results_nlr_voltage", "NLR data")]
S = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
LAB = {"pdfl": "PDFL (proposed)", "pdfl_uniform": "PDFL-Uniform",
       "cwt": "Vanilla Sequential", "cwt_robust": "Robust Sequential",
       "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx"}
COL = {"pdfl": "#257de0", "pdfl_uniform": "#f47230", "cwt": "#00b894",
       "cwt_robust": "#6c5ce7", "dfedavg": "#f2a600", "dfedprox": "#ee7fac"}
MARK = {"pdfl": "o", "pdfl_uniform": "s", "cwt": "^", "cwt_robust": "v",
        "dfedavg": "D", "dfedprox": "P"}
NODES = [f"Electrolyzer_{i}" for i in range(1, 5)]
PAT = re.compile(r"metrics_by_round_(.+)_" + MODEL + r"_seed(\d+)\.csv$")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#808080", "axes.labelcolor": "#222222",
                     "xtick.color": "#444444", "ytick.color": "#444444"})


def pm(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return ""
    return f"{v.mean():.4f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.4f}"


def load(folder):
    rows = []
    for f in glob.glob(os.path.join(HERE, folder, f"metrics_by_round_*_{MODEL}_seed*.csv")):
        m = PAT.search(os.path.basename(f))
        if m and m.group(1) in S:
            d = pd.read_csv(f)
            d["Method"], d["Seed"] = m.group(1), int(m.group(2))
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def simple_csv(d, key):
    out = []
    p1 = d[d.Phase == 1]  # identical for every method: report once
    assert p1.groupby("Seed").R2.nunique().max() == 1, "Phase 1 differs between methods"
    p1 = p1.drop_duplicates("Seed")
    row = {"Phase": 1, "Nodes in ring": 1, "Round": "Bootstrap (150 local epochs)",
           "Method": "All methods (same local training of E1)"}
    for n in NODES:
        row[n] = pm(p1.R2) if n == "Electrolyzer_1" else ""
    row["Node average"] = pm(p1.R2)
    out.append(row)
    d = d[(d.Phase > 1) & (d.Round >= 0)]  # Round -1 = joining node before training
    for (ph, rd), g in d.groupby(["Phase", "Round"]):
        for s in S:
            gs = g[g.Method == s]
            if gs.empty:
                continue
            row = {"Phase": ph, "Nodes in ring": ph, "Round": rd + 1, "Method": LAB[s]}
            for n in NODES:
                row[n] = pm(gs[gs.Node == n].sort_values("Seed").R2)
            row["Node average"] = pm(gs.groupby("Seed").R2.mean())
            out.append(row)
    path = os.path.join(TAB, f"roundwise_simple_{key}_{MODEL}.csv")
    pd.DataFrame(out).to_csv(path, index=False, encoding="utf-8-sig")  # BOM: Excel shows ±
    return path, len(out)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def grid(ax):
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def phase1_plot(key, title):
    path = os.path.join(TAB, f"phase1_epochwise_{key}.csv")
    e = pd.read_csv(path)
    e = e[e.Model == MODEL]
    st = e.groupby("Epoch").agg(r2m=("Test_R2", "mean"), r2s=("Test_R2", "std"),
                                vlm=("Val_loss", "mean"), vls=("Val_loss", "std")).reset_index()
    simple = pd.DataFrame({"Epoch": st.Epoch,
                           "Test R2 (mean ± std)": [pm(e[e.Epoch == k].Test_R2) for k in st.Epoch],
                           "Validation loss (mean ± std)": [pm(e[e.Epoch == k].Val_loss) for k in st.Epoch]})
    simple.to_csv(os.path.join(TAB, f"phase1_epochwise_simple_{key}_{MODEL}.csv"),
                  index=False, encoding="utf-8-sig")
    best = e.drop_duplicates("Seed").Restored_best_R2
    nseeds = e.Seed.nunique()
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.fill_between(st.Epoch, st.r2m - st.r2s, st.r2m + st.r2s, color="#9e9e9e", alpha=0.25, lw=0)
    ax.plot(st.Epoch, st.r2m, color="#4d4d4d", lw=1.8,
            label="Test $R^2$ of E1 after each epoch (mean)")
    ax.axhline(best.mean(), color="#257de0", lw=1.3, ls="--",
               label=f"Model passed to Phase 2 (best-validation epoch): {best.mean():.3f}")
    lo = np.nanpercentile(st.r2m - st.r2s, 2)
    ax.set_ylim(max(np.floor(lo * 10) / 10, -1.0), 1.0)
    ax.set_xlim(1, st.Epoch.max())
    ax.set_xlabel("Local training epoch of Electrolyzer 1")
    ax.set_ylabel("Global test $R^2$")
    ax.set_title(f"{title} - MiniTab Transformer: Phase 1 (E1 alone; identical for all methods)\n"
                 f"mean of {nseeds} seeds, band = $\\pm$1 std", fontsize=9.5)
    grid(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, f"convergence_{key}_{MODEL}_phase1")


def phase_plot(d, key, title, ph):
    g = d[(d.Phase == ph) & (d.Round >= 0)]
    node_avg = g.groupby(["Method", "Seed", "Round"], as_index=False).R2.mean()
    st = node_avg.groupby(["Method", "Round"]).R2.agg(["mean", "std"]).reset_index()
    nseeds = node_avg.Seed.nunique()
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for s in S[::-1]:
        q = st[st.Method == s]
        x, y, sd = q.Round.values + 1, q["mean"].values, q["std"].values
        main = s == "pdfl"
        if main:
            ax.fill_between(x, y - sd, y + sd, color=COL[s], alpha=0.18, lw=0)
        ax.plot(x, y, color=COL[s], lw=2.2 if main else 1.3, marker=MARK[s],
                ms=4 if main else 3, zorder=5 if main else 3, label=LAB[s])
    vals = st["mean"].values
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    pad = max(0.02, 0.08 * (hi - lo))
    ax.set_ylim(lo - pad, min(1.0, hi + pad))
    ax.set_xlim(0.5, 20.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel(f"Communication round in Phase {ph}")
    ax.set_ylabel("Node-averaged test $R^2$")
    ax.set_title(f"{title} - MiniTab Transformer: Phase {ph} ({ph} nodes in the ring)\n"
                 f"mean of {nseeds} seeds; PDFL band = $\\pm$1 std", fontsize=9.5)
    grid(ax)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(LAB[s]) for s in S]
    ax.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=8,
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, f"convergence_{key}_{MODEL}_phase{ph}")


def main():
    for key, folder, title in DATASETS:
        d = load(folder)
        path, n = simple_csv(d, key)
        print("wrote", path, f"({n} rows)")
        if os.path.exists(os.path.join(TAB, f"phase1_epochwise_{key}.csv")):
            phase1_plot(key, title)
        else:
            print(f"  (no Phase 1 epoch log for {key}; run phase1_epochwise.py)")
        for ph in sorted(d.Phase.unique()):
            if ph > 1:
                phase_plot(d, key, title, ph)
    print("figures in", FIG)


if __name__ == "__main__":
    main()
