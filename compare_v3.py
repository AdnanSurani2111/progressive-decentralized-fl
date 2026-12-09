"""compare_v3.py — PDFL vs PDFL-Uniform vs Vanilla Sequential (CWT)
vs D-FedAvg vs D-FedProx, both models, from the equal-cycle sweep in
results_v3/ (run with PDFL_RESULTS_DIR=results_v3).

Outputs (results_v3/tables, results_v3/plots):
  v3_comparison.csv / .tex      mean ± std over seeds (node-averaged per seed)
  v3_paired_vs_pdfl.csv         per-seed paired differences PDFL − baseline
  v3_forgetting_matrix_{model}.csv   mean other-region R² drop per training hop
  v3_test_r2.png, v3_forgetting.png, v3_convergence.png

Forgetting = for every collaborative local-training call, R²(before) −
R²(after) on each OTHER node's local validation split (positive = forgot),
averaged over calls, regions and nodes. For PDFL/PDFL-Uniform "after" is the
shared model (after the verified local update). Bootstrap calls excluded.
"""
import glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
R3 = os.path.join(BASE, os.environ.get("PDFL_RESULTS_DIR", "results_v3"))
TAB, PLT = os.path.join(R3, "tables"), os.path.join(R3, "plots")
os.makedirs(TAB, exist_ok=True); os.makedirs(PLT, exist_ok=True)

METHODS = [("pdfl", "PDFL"), ("pdfl_uniform", "PDFL-Uniform"),
           ("cwt", "Vanilla Sequential"), ("dfedavg", "D-FedAvg"),
           ("dfedprox", "D-FedProx")]
LABEL = dict(METHODS)
COLORS = dict(zip([m for m, _ in METHODS],
                  ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
TRANSFERS = {"pdfl": "N", "pdfl_uniform": "N", "cwt": "N",
             "dfedavg": "2N", "dfedprox": "2N"}
MODELS = ["mlp", "minitab"]
MNAME = {"mlp": "MLP", "minitab": "MiniTab Transformer"}

fin = pd.read_csv(os.path.join(R3, "final_results.csv"))
fin = fin[fin.Strategy.isin(LABEL)]


def forgetting_rows():
    out = []
    for f in glob.glob(os.path.join(R3, "forgetting_log_*_seed*.csv")):
        d = pd.read_csv(f)
        d = d[(d.Call > 1) | (d.Node != "Electrolyzer_1")]   # drop bootstrap
        d = d[d.Node != d.Region].copy()
        d["Drop"] = d.Pre_R2 - d.Post_R2
        out.append(d)
    return pd.concat(out) if out else pd.DataFrame()


fg = forgetting_rows()

# ── per-seed, node-averaged metrics ─────────────────────────────────────────
per_seed = (fin.groupby(["Model", "Strategy", "Seed"])
               [["R2", "RMSE", "MAE", "End_R2"]].mean().reset_index())
if not fg.empty:
    fs = (fg.groupby(["Model", "Strategy", "Seed"])
            .agg(Forgetting=("Drop", "mean"),
                 Severe_Frac=("Drop", lambda x: (x > 0.05).mean()))
            .reset_index())
    per_seed = per_seed.merge(fs, on=["Model", "Strategy", "Seed"], how="left")

rows = []
for (m, s), g in per_seed.groupby(["Model", "Strategy"]):
    r = {"Model": MNAME[m], "Method": LABEL[s], "Seeds": len(g),
         "Transfers/round": TRANSFERS[s]}
    for c in ["R2", "End_R2", "RMSE", "MAE", "Forgetting", "Severe_Frac"]:
        if c in g:
            r[f"{c}_mean"] = round(g[c].mean(), 4)
            r[f"{c}_std"] = round(g[c].std(ddof=1), 4)
    rows.append(r)
order = {lab: i for i, (_, lab) in enumerate(METHODS)}
cmp_ = pd.DataFrame(rows)
cmp_["_o"] = cmp_.Method.map(order)
cmp_ = cmp_.sort_values(["Model", "_o"]).drop(columns="_o")
cmp_.to_csv(os.path.join(TAB, "v3_comparison.csv"), index=False)


def pm(r, c):
    return f"{r[c + '_mean']:.4f} ± {r[c + '_std']:.4f}"


tex = cmp_.assign(**{"Test R²": cmp_.apply(lambda r: pm(r, "R2"), axis=1),
                     "End R²": cmp_.apply(lambda r: pm(r, "End_R2"), axis=1),
                     "RMSE": cmp_.apply(lambda r: pm(r, "RMSE"), axis=1),
                     "Forgetting": cmp_.apply(lambda r: pm(r, "Forgetting"), axis=1)})
tex = tex[["Model", "Method", "Test R²", "End R²", "RMSE", "Forgetting",
           "Transfers/round"]]
with open(os.path.join(TAB, "v3_comparison.tex"), "w", encoding="utf-8") as f:
    f.write(tex.to_latex(index=False))
print(tex.to_string(index=False))

# ── paired differences vs PDFL ──────────────────────────────────────────────
pr = []
for m in MODELS:
    p = per_seed[per_seed.Model == m].pivot(index="Seed", columns="Strategy",
                                             values="R2")
    if "pdfl" not in p:
        continue
    for s, lab in METHODS[1:]:
        if s not in p:
            continue
        d = (p["pdfl"] - p[s]).dropna()
        pr.append({"Model": MNAME[m], "Baseline": lab,
                   **{f"Seed{k}": round(v, 4) for k, v in d.items()},
                   "Mean": round(d.mean(), 4), "Std": round(d.std(ddof=1), 4),
                   "Wins": f"{(d > 0).sum()}/{len(d)}"})
pr = pd.DataFrame(pr)
pr.to_csv(os.path.join(TAB, "v3_paired_vs_pdfl.csv"), index=False)
print("\nPaired PDFL − baseline (test R², node-averaged):")
print(pr.to_string(index=False))

# ── forgetting matrix ───────────────────────────────────────────────────────
if not fg.empty:
    for m in MODELS:
        mat = (fg[fg.Model == m].groupby(["Strategy", "Node", "Region"]).Drop
                 .mean().unstack("Region").round(3))
        mat.to_csv(os.path.join(TAB, f"v3_forgetting_matrix_{m}.csv"))

# ── figures ─────────────────────────────────────────────────────────────────
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333333", "xtick.color": "#555555",
                     "ytick.color": "#555555"})


def bars(col, ylabel, fname, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m in zip(axes, MODELS):
        g = per_seed[per_seed.Model == m]
        xs, labs = [], []
        for i, (s, lab) in enumerate(METHODS):
            v = g[g.Strategy == s][col]
            if v.empty:
                continue
            ax.bar(i, v.mean(), width=0.6, color=COLORS[s], yerr=v.std(ddof=1),
                   capsize=3, error_kw={"elinewidth": 1, "ecolor": "#555555"})
            ax.text(i, v.mean() + (v.std(ddof=1) or 0) + 0.003,
                    f"{v.mean():.3f}", ha="center", va="bottom", fontsize=8,
                    color="#333333")
            xs.append(i); labs.append(lab.replace(" ", "\n"))
        ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8.5)
        ax.set_title(MNAME[m], fontsize=10.5)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PLT, fname), dpi=200); plt.close(fig)


bars("R2", "Global test R² (mean ± std, 3 seeds)", "v3_test_r2.png",
     "Global test R² of the selected model, averaged over E1–E4")
lo = per_seed.R2.min()
if "Forgetting" in per_seed:
    bars("Forgetting", "Mean R² drop on other regions per local step",
         "v3_forgetting.png",
         "Catastrophic forgetting per local-training step (lower is better)")

# convergence: node-averaged global test R² on a cumulative round axis
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, m in zip(axes, MODELS):
    for s, lab in METHODS:
        curves = []
        for f in sorted(glob.glob(os.path.join(R3, f"metrics_by_round_{s}_{m}_seed*.csv"))):
            d = pd.read_csv(f)
            d = d[(d.Phase > 1) & (d.Round >= 0)]
            ph_off = {2: 0, 3: 20, 4: 40}
            d = d.assign(Cum=d.Phase.map(ph_off) + d.Round + 1)
            curves.append(d.groupby("Cum").R2.mean())
        if not curves:
            continue
        c = pd.concat(curves, axis=1).mean(axis=1)
        ax.plot(c.index, c.values, color=COLORS[s], lw=2, label=lab)
    for b in (20.5, 40.5):
        ax.axvline(b, color="#cccccc", lw=0.8, ls="--")
    ax.set_title(MNAME[m], fontsize=10.5); ax.set_xlabel("Collaborative round")
    ax.set_ylim(0.5, 1.0)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
axes[0].set_ylabel("Global test R² (mean over active nodes)")
axes[1].legend(frameon=False, fontsize=8.5, loc="lower right")
fig.suptitle("Convergence (dashed lines: E3 joins at round 21, E4 at round 41)",
             fontsize=11.5)
fig.tight_layout(); fig.savefig(os.path.join(PLT, "v3_convergence.png"), dpi=200)
plt.close(fig)
print(f"\nTables -> {TAB}\nPlots  -> {PLT}")

# ── faulty-peer stress test (stress_v3.py): nodes E1, E2, E4 ──────────────
sf = glob.glob(os.path.join(R3, "stress", "*.csv"))
if sf:
    st = pd.concat(pd.read_csv(f) for f in sf)
    st_seed = st.groupby(["Model", "Strategy", "Seed"]).R2.mean().reset_index()
    summ = (st_seed.groupby(["Model", "Strategy"]).R2
            .agg(["mean", "std", "median"]).reset_index())
    summ["Method"] = summ.Strategy.map(LABEL)
    summ["Collapsed_seeds"] = summ.apply(lambda r: int((st_seed[
        (st_seed.Model == r.Model) & (st_seed.Strategy == r.Strategy)].R2 < 0).sum()),
        axis=1)
    summ.to_csv(os.path.join(TAB, "v3_stress_summary.csv"), index=False)
    print("\nFaulty-peer stress test (E3 corrupted; test R² of E1, E2, E4):")
    print(summ.round(4).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m in zip(axes, MODELS):
        xs, labs = [], []
        for i, (s, lab) in enumerate(METHODS):
            v = st_seed[(st_seed.Model == m) & (st_seed.Strategy == s)].R2
            if v.empty:
                continue
            med = float(v.median())
            shown = max(med, 0.0)
            ax.bar(i, shown, width=0.6, color=COLORS[s])
            ax.text(i, shown + 0.02, f"{med:.2f}" if med > -10 else "collapsed\n(R² ≪ 0)",
                    ha="center", va="bottom", fontsize=8, color="#333333")
            xs.append(i); labs.append(lab.replace(" ", "\n"))
        ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8.5)
        ax.set_ylim(0, 1.05); ax.set_title(MNAME[m], fontsize=10.5)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("Test R² of E1, E2, E4 (median)")
    fig.suptitle("Faulty peer: Electrolyzer 3 shares corrupted weights every round",
                 fontsize=11.5)
    fig.tight_layout(); fig.savefig(os.path.join(PLT, "v3_stress.png"), dpi=200)
    plt.close(fig)
