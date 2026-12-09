"""paper_numbers_v3.py — every number quoted in the manuscript, from
results_v3/. Writes results_v3/tables/paper_*.csv and prints them."""
import glob, os
import numpy as np, pandas as pd
_NLR = os.environ.get("PDFL_DATASET", "").lower() in ("nlr", "nrl")
R = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 os.environ.get("PDFL_RESULTS_DIR",
                                "results_nlr_voltage" if _NLR else "results_v3"))
T = os.path.join(R, "tables")
S = ["pdfl", "pdfl_uniform", "cwt", "cwt_robust", "dfedavg", "dfedprox"]
M = ["minitab", "mlp"]
NODES = ["Electrolyzer_1", "Electrolyzer_2", "Electrolyzer_3", "Electrolyzer_4"]
pd.set_option("display.width", 200)
fin = pd.read_csv(os.path.join(R, "final_results.csv"))

# 1. node-averaged + per-node
seedavg = fin.groupby(["Model", "Strategy", "Seed"])[["R2", "MAE", "RMSE", "End_R2"]].mean()
agg = seedavg.groupby(["Model", "Strategy"]).agg(["mean", "std"]).round(4)
print("NODE-AVERAGED\n", agg); agg.to_csv(os.path.join(T, "paper_main.csv"))
pn = fin.groupby(["Model", "Strategy", "Node"])[["R2", "RMSE"]].mean().round(3).unstack("Node")
print("\nPER NODE\n", pn); pn.to_csv(os.path.join(T, "paper_pernode.csv"))

# 2. phase-wise: per node & phase, end-of-round state with best Cal_R2 in that phase
rows = []
for s in S:
    for m in M:
        for f in glob.glob(os.path.join(R, f"metrics_by_round_{s}_{m}_seed*.csv")):
            seed = int(f.split("seed")[-1][:-4]); d = pd.read_csv(f)
            for (ph, nd), g in d.groupby(["Phase", "Node"]):
                if ph == 1:
                    b = g.iloc[0]
                else:
                    g = g[(g.Round >= 0) & g.Cal_R2.notna()]
                    if g.empty: continue
                    b = g.loc[g.Cal_R2.idxmax()]
                rows.append(dict(Strategy=s, Model=m, Seed=seed, Phase=ph, Node=nd,
                                 R2=b.R2, MAE=b.MAE, RMSE=b.RMSE))
pw = pd.DataFrame(rows)
pwt = pw.groupby(["Model", "Phase", "Node", "Strategy"])[["R2", "MAE", "RMSE"]].mean().round(3)
pwt.to_csv(os.path.join(T, "paper_phasewise.csv"))
print("\nPHASEWISE R2\n", pwt.R2.unstack("Strategy")[S])

# 3. bytes to sustained / first calibration target
PB = ({"minitab": 26081 * 4, "mlp": 4929 * 4} if _NLR      # d = 10 inputs
      else {"minitab": 25697 * 4, "mlp": 4545 * 4})       # d = 4 inputs
def per_round_models(s, n):
    return n if s in ("pdfl", "pdfl_uniform", "cwt", "cwt_robust") else (2 if n == 2 else 2 * n)
bt = []
for s in S:
    for m in M:
        for f in glob.glob(os.path.join(R, f"metrics_by_round_{s}_{m}_seed*.csv")):
            seed = int(f.split("seed")[-1][:-4]); d = pd.read_csv(f)
            d = d[(d.Phase > 1) & (d.Round >= 0)]
            cum, series = 0, []
            for (ph, rnd), g in d.groupby(["Phase", "Round"], sort=True):
                n = ph  # active nodes = phase number
                cum += per_round_models(s, n) * PB[m]
                series.append((cum, g.Cal_R2.mean()))
                if s.startswith("pdfl") and rnd == d[d.Phase == ph].Round.max():
                    cum += 2 * n * PB[m]    # end-of-phase cycle average (2N transfers)
            for tau in (0.80, 0.85, 0.90, 0.95):
                first = next((b for b, c in series if c >= tau), np.nan)
                sus = np.nan
                for i in range(len(series) - 2):
                    if all(series[i + k][1] >= tau for k in range(3)):
                        sus = series[i][0]; break
                bt.append(dict(Strategy=s, Model=m, Seed=seed, Tau=tau,
                               First_MB=first / 1e6, Sustained_MB=sus / 1e6,
                               Total_MB=cum / 1e6))
bt = pd.DataFrame(bt)
btt = bt.groupby(["Model", "Tau", "Strategy"]).agg(
    First=("First_MB", "mean"), Sustained=("Sustained_MB", "mean"),
    Reached=("Sustained_MB", lambda x: f"{x.notna().sum()}/{len(x)}"),
    Total=("Total_MB", "mean")).round(2)
btt.to_csv(os.path.join(T, "paper_bytes.csv")); print("\nBYTES\n", btt)

# 4. fusion events
fe = []
for m in M:
    for s in ("pdfl", "pdfl_uniform"):
        f = pd.concat(pd.read_csv(x) for x in glob.glob(os.path.join(R, f"fusion_log_{s}_{m}_seed*.csv")))
        ev = f.Event.value_counts().to_dict()
        fus = f[f.Event == "fusion"]
        fe.append(dict(Model=m, Strategy=s, **ev,
                       Reject=int((~f.Accepted).sum()),
                       Alpha_min=fus.Alpha.min() if len(fus) else np.nan,
                       Alpha_max=fus.Alpha.max() if len(fus) else np.nan,
                       Fallback_phase=fus.Phase.value_counts().to_dict() if len(fus) else {},
                       Fallback_nodes=fus.Receiver.value_counts().to_dict() if len(fus) else {}))
fe = pd.DataFrame(fe); fe.to_csv(os.path.join(T, "paper_fusion.csv"), index=False)
print("\nFUSION\n", fe.to_string())

# 5. forgetting per method + matrix for pdfl/dfedavg
fg = []
for f in glob.glob(os.path.join(R, "forgetting_log_*_seed*.csv")):
    d = pd.read_csv(f); d = d[(d.Call > 1) | (d.Node != "Electrolyzer_1")]
    d = d[d.Node != d.Region].copy(); d["Drop"] = d.Pre_R2 - d.Post_R2; fg.append(d)
fg = pd.concat(fg)
fgs = fg.groupby(["Model", "Strategy", "Seed"]).agg(F=("Drop", "mean"), Sev=("Drop", lambda x: (x > .05).mean()),
                                                     Med=("Drop", "median"))
fga = fgs.groupby(["Model", "Strategy"]).agg(["mean", "std"]).round(4)
fga.to_csv(os.path.join(T, "paper_forgetting.csv")); print("\nFORGETTING\n", fga)
own = []
for f in glob.glob(os.path.join(R, "forgetting_log_*_seed*.csv")):
    d = pd.read_csv(f); d = d[(d.Call > 1) | (d.Node != "Electrolyzer_1")]
    d = d[d.Node == d.Region]; own.append(d.assign(Gain=d.Post_R2 - d.Pre_R2))
own = pd.concat(own).groupby(["Model", "Strategy"]).Gain.mean().round(4)
print("\nOWN-REGION GAIN\n", own)
mx = fg[fg.Strategy.isin(["pdfl", "dfedavg"])].groupby(["Model", "Strategy", "Node", "Region"]).Drop.mean().round(3).unstack("Region")
mx.to_csv(os.path.join(T, "paper_forgetting_matrix.csv")); print(mx)

# 6. prediction errors, final PDFL
pe = []
for m in M:
    for n in NODES:
        for seed in (0, 1, 2):
            p = pd.read_csv(os.path.join(R, "predictions", f"pdfl_{m}_seed{seed}_{n}.csv"))
            e = p.predicted - p.actual; lo = p.actual < 5
            pe.append(dict(Model=m, Node=n, Seed=seed, MAE=e.abs().mean(), P95=e.abs().quantile(.95),
                           RMSE_lo=np.sqrt((e[lo] ** 2).mean()), RMSE_hi=np.sqrt((e[~lo] ** 2).mean()),
                           Bias=e.mean()))
pe = pd.DataFrame(pe).groupby(["Model", "Node"]).mean().drop(columns="Seed").round(3)
pe.to_csv(os.path.join(T, "paper_prederr.csv")); print("\nPRED ERR\n", pe)

# 7. stress
st = pd.read_csv(os.path.join(T, "v3_stress_summary.csv")); print("\nSTRESS\n", st.round(3).to_string())
