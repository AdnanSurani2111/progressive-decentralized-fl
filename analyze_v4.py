"""analyze_v4.py — every table of the extended study (v4), written to
results_v4_tables/ as CSV (and printed).

    python analyze_v4.py            (merges the per-job run folders first)
"""
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
OUT = "results_v4_tables"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 220)

DS = {  # key: (results dir, env for merge)
    "controlled": ("results_v3", {}),
    "nlr": ("results_nlr_voltage", {"PDFL_DATASET": "nlr"}),
    "fday": ("results_nlr_forecast_day", {"PDFL_DATASET": "nlr",
                                          "PDFL_NRL_PARTITION": "forecast_day"}),
    "fweek": ("results_nlr_forecast_week", {"PDFL_DATASET": "nlr",
                                            "PDFL_NRL_PARTITION": "forecast_week"}),
    "n8": ("results_nlr_voltage_8nodes", {"PDFL_DATASET": "nlr", "PDFL_NODES": "8"}),
}
M = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox", "local", "central"]
LAB = {"pdfl": "PDFL", "pdfl_nobypass": "PDFL (no bypass)", "pdfl_uniform": "PDFL-Uniform",
       "cwt": "Vanilla Sequential", "cwt_robust": "Robust Sequential",
       "dfedavg": "D-FedAvg", "dfedprox": "D-FedProx", "local": "Local only",
       "central": "Centralized (pooled)"}
MODELS = ["minitab", "mlp"]


def merge(key):
    r, env = DS[key]
    if not glob.glob(f"{r}/runs/*/final_results.csv"):
        return False
    e = dict(os.environ, PDFL_RESULTS_DIR=r, PYTHONIOENCODING="utf-8", **env)
    subprocess.run([sys.executable, "merge_v3.py"], env=e, check=True,
                   stdout=subprocess.DEVNULL)
    return True


def seed_avg(key):
    f = pd.read_csv(f"{DS[key][0]}/final_results.csv")
    cols = [c for c in f.columns if c in ("R2", "MAE", "RMSE", "End_R2")
            or c.startswith("R2_sched")]
    return f.groupby(["Model", "Strategy", "Seed"])[cols].mean().reset_index()


main_rows, paired_rows = [], []
for key in DS:
    if not merge(key):
        continue
    sa = seed_avg(key)
    for m in MODELS:
        for s in M:
            g = sa[(sa.Model == m) & (sa.Strategy == s)]
            if g.empty:
                continue
            rec = {"Dataset": key, "Model": m, "Method": LAB[s], "Strategy": s,
                   "Seeds": len(g)}
            for c in [c for c in g.columns if c not in ("Model", "Strategy", "Seed")]:
                rec[c + "_mean"], rec[c + "_std"] = g[c].mean(), g[c].std(ddof=1)
            main_rows.append(rec)
        p = sa[sa.Model == m].pivot_table(index="Seed", columns="Strategy", values="R2")
        if "pdfl" not in p:
            continue
        for s in M[1:]:
            if s not in p:
                continue
            d = (p["pdfl"] - p[s]).dropna()
            if len(d) < 2:
                continue
            try:
                pw = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            except ValueError:
                pw = np.nan
            paired_rows.append({"Dataset": key, "Model": m, "Baseline": LAB[s],
                                "n": len(d), "Mean_diff": d.mean(), "SD_diff": d.std(ddof=1),
                                "Wins": f"{int((d > 0).sum())}/{len(d)}",
                                "p_wilcoxon": pw, "p_ttest": ttest_rel(p["pdfl"].loc[d.index],
                                                                       p[s].loc[d.index]).pvalue})
main = pd.DataFrame(main_rows); main.to_csv(f"{OUT}/main_all_datasets.csv", index=False)
paired = pd.DataFrame(paired_rows); paired.to_csv(f"{OUT}/paired_tests.csv", index=False)
print("MAIN\n", main[["Dataset", "Model", "Method", "Seeds", "R2_mean", "R2_std",
                      "RMSE_mean", "End_R2_mean"]].round(4).to_string(index=False))
print("\nPAIRED (PDFL - baseline)\n", paired.round(4).to_string(index=False))

# forecasting: schedule-error robustness and per-target-day accuracy
for key in ("fday", "fweek"):
    sub = main[main.Dataset == key]
    if sub.empty:
        continue
    cols = ["Model", "Method", "R2_mean"] + [c for c in sub.columns
                                             if c.startswith("R2_sched") and c.endswith("mean")]
    sub[cols].to_csv(f"{OUT}/forecast_{key}_schedule_error.csv", index=False)
    print(f"\nSCHEDULE ERROR ({key})\n", sub[cols].round(3).to_string(index=False))
    r = DS[key][0]
    test = pd.read_csv(f"{r.replace('results_nlr_', 'data_nlr/')}/Electrolyzer_global_test_data.csv")
    rows = []
    for fp in glob.glob(f"{r}/predictions/*_seed*_Electrolyzer_*.csv"):
        stem = os.path.basename(fp)[:-4]
        strat_model, rest = stem.split("_seed")
        seed, node = rest.split("_", 1)
        model = "minitab" if strat_model.endswith("minitab") else "mlp"
        strat = strat_model[: -len(model) - 1]
        p = pd.read_csv(fp)
        for c, g in test.groupby("client"):
            idx = g.index.values
            y, yp = p.actual.values[idx], p.predicted.values[idx]
            rows.append({"Model": model, "Strategy": strat, "Seed": int(seed), "Node": node,
                         "Target_day_of": c,
                         "R2": 1 - ((y - yp) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                         "MAE": np.abs(y - yp).mean()})
    if rows:
        td = pd.DataFrame(rows)
        td = (td.groupby(["Model", "Strategy", "Seed", "Target_day_of"])[["R2", "MAE"]].mean()
              .groupby(["Model", "Strategy", "Target_day_of"]).mean().reset_index())
        td.to_csv(f"{OUT}/forecast_{key}_per_target_day.csv", index=False)
        print(f"\nPER TARGET DAY ({key})\n",
              td.pivot_table(index=["Model", "Strategy"], columns="Target_day_of",
                             values="R2").round(3).to_string())

# faulty-node study
st_rows = []
for key in ("controlled", "nlr", "fday"):
    r = DS[key][0]
    files = [f for f in glob.glob(f"{r}/stress*/*.csv") if "_superseded" not in f]
    if not files:
        continue
    st = pd.concat(pd.read_csv(f) for f in files)
    if "Setting" not in st:
        st["Setting"] = np.nan
    st["Setting"] = st["Setting"].fillna("noise1_E3")
    sa = st.groupby(["Setting", "Model", "Strategy", "Seed"]).R2.mean().reset_index()
    sa = sa.drop_duplicates(["Setting", "Model", "Strategy", "Seed"])
    for (setting, m, s), g in sa.groupby(["Setting", "Model", "Strategy"]):
        v = g.R2.values
        st_rows.append({"Dataset": key, "Setting": setting, "Model": m, "Method": LAB.get(s, s),
                        "Strategy": s, "Seeds": len(v), "Mean": v.mean(),
                        "SD": v.std(ddof=1) if len(v) > 1 else np.nan,
                        "Median": np.median(v), "Min": v.min(),
                        "Diverged": int((v < -10).sum()), "Below0": int((v < 0).sum())})
stress = pd.DataFrame(st_rows); stress.to_csv(f"{OUT}/stress_all.csv", index=False)
if not stress.empty:
    print("\nSTRESS (median R2 of the other nodes)\n",
          stress.pivot_table(index=["Dataset", "Model", "Strategy"], columns="Setting",
                             values="Median").round(3).to_string())
print(f"\nTables -> {OUT}/")
