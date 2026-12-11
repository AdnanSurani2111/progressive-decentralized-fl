"""analyze_v5.py - summary tables of the component ablation, the joining-order study
and the sensitivity study (extra_studies_v5.py).

Clean runs: node-averaged test R2 per seed, mean (and SD) over seeds 0-2.
Fault runs: test R2 averaged over the nodes other than the faulty one per seed,
median over seeds 0-2 (as in the faulty-node table of the article).
Output: results_v4_tables/v5_*.csv
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v4_tables")
pd.set_option("display.width", 250)

files = glob.glob(os.path.join(HERE, "results_v5", "*", "*", "*_final.csv"))
fin = pd.concat(pd.read_csv(f) for f in files)
print(len(files), "finished jobs")

# PDFL at the default order o1234 is the "full" run of the ablation
dup = fin[(fin.Study == "abl") & (fin.Variant == "full")].copy()
dup["Study"], dup["Variant"] = "order", "pdfl@o1234"
fin = pd.concat([fin, dup])

per_seed = (fin[~fin.Faulty].groupby(["Dataset", "Study", "Variant", "Cond", "Model", "Seed"])
            .agg(R2=("R2", "mean"), MinNode=("R2", "min")).reset_index())


def summarise(g):
    v = g.R2.values
    clean = g.Cond.iloc[0] == "clean"
    return pd.Series({"Seeds": len(v), "Value": v.mean() if clean else np.median(v),
                      "SD": v.std(ddof=1) if len(v) > 1 else np.nan,
                      "Min": v.min(), "MinNode": g.MinNode.mean()})


summ = (per_seed.groupby(["Dataset", "Study", "Variant", "Cond", "Model"])
        .apply(summarise).reset_index())
summ.to_csv(os.path.join(OUT, "v5_summary.csv"), index=False)


def show(study, title):
    s = summ[summ.Study == study]
    if s.empty:
        return
    t = s.pivot_table(index="Variant", columns=["Dataset", "Model", "Cond"], values="Value")
    n = s.pivot_table(index="Variant", columns=["Dataset", "Model", "Cond"], values="Seeds")
    print(f"\n{title}\n", t.round(3).to_string())
    print("seeds per cell\n", n.fillna(0).astype(int).to_string())
    t.to_csv(os.path.join(OUT, f"v5_{study}.csv"))


show("abl", "COMPONENT ABLATION (clean: mean, fault: median)")
show("order", "JOINING ORDER (clean: mean, fault: median)")
show("sens", "SENSITIVITY (clean: mean, fault: median)")

# ── newcomer quality: test R2 of each joining node after its first ring round ──
rows = []
for f in glob.glob(os.path.join(HERE, "results_v5", "*", "*", "*_rounds.csv")):
    name = os.path.basename(f).replace("_rounds.csv", "")
    variant, cond, model, seed = name.split("__")
    ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
    study = os.path.basename(os.path.dirname(f))
    if cond != "clean" or not (study == "order" or variant in ("full", "scratch")):
        continue
    r = pd.read_csv(f)
    first = r[r.Round >= 0].groupby("Node").Phase.min()
    for node, ph in first.items():
        if ph < 2:
            continue
        row = r[(r.Phase == ph) & (r.Round == 0) & (r.Node == node)]
        # the node is new in phase ph if it did not appear in an earlier phase
        if (r[(r.Node == node)].Phase.min() == ph) and len(row):
            pre = r[(r.Phase == ph) & (r.Round == -1) & (r.Node == node)]
            end = r[(r.Phase == ph) & (r.Node == node) & (r.Round >= 0)].sort_values("Round")
            rows.append({"Dataset": ds, "Study": study, "Variant": variant, "Model": model,
                         "Seed": int(seed[1:]), "Node": node, "Phase": ph,
                         "R2_before_ring": pre.R2.iloc[0] if len(pre) else np.nan,
                         "R2_first_round": row.R2.iloc[0],
                         "R2_phase_end": end.R2.iloc[-1]})
nc = pd.DataFrame(rows)
if len(nc):
    nc.to_csv(os.path.join(OUT, "v5_newcomer.csv"), index=False)
    t = nc.groupby(["Dataset", "Model", "Variant"])[
        ["R2_before_ring", "R2_first_round", "R2_phase_end"]].mean()
    print("\nNEWCOMER (test R2 of a joining node, mean over newcomers and seeds)\n",
          t.round(3).to_string())

# ── fusion events in the ablation (share of full, fallback and zero weights) ──
ev = []
for f in glob.glob(os.path.join(HERE, "results_v5", "*", "abl", "*_fusion.csv")):
    name = os.path.basename(f).replace("_fusion.csv", "")
    variant, cond, model, seed = name.split("__")
    ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
    try:
        d = pd.read_csv(f)
    except pd.errors.EmptyDataError:
        continue
    d = d[~d.Event.isin(["cycle_avg", "init", "init_skip"])]
    ev.append({"Dataset": ds, "Variant": variant, "Cond": cond, "Model": model,
               "Seed": seed, "Transfers": len(d),
               "Full": int((d.Alpha == 1).sum()),
               "Blend": int(((d.Alpha > 0) & (d.Alpha < 1) & d.Accepted).sum()),
               "Zero": int((~d.Accepted).sum())})
if ev:
    ev = pd.DataFrame(ev)
    ev.to_csv(os.path.join(OUT, "v5_ablation_events.csv"), index=False)
    print("\nABLATION FUSION EVENTS (sum over seeds)\n",
          ev.groupby(["Dataset", "Model", "Cond", "Variant"])[
              ["Transfers", "Full", "Blend", "Zero"]].sum().to_string())
