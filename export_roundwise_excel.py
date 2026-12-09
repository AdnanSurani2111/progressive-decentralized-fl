"""export_roundwise_excel.py - collect every per-round CSV into one Excel workbook.

Reads  <results folder>/metrics_by_round_<method>_<model>_seed<k>.csv
Writes results_v4_tables/roundwise_comparison.xlsx with
  * README            - what each sheet and column means
  * one sheet per dataset x model: rounds as rows, methods as columns,
    test R2 averaged over the evaluated nodes, then mean and std over seeds
and results_v4_tables/roundwise_all_data.csv with every row of every
per-round file (filterable in Excel).
"""
import glob
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = [
    ("Controlled", "results_v3"),
    ("NLR", "results_nlr_voltage"),
    ("NLR_DayAhead", "results_nlr_forecast_day"),
    ("NLR_WeekAhead", "results_nlr_forecast_week"),
    ("NLR_8node", "results_nlr_voltage_8nodes"),
]
METHODS = [("pdfl", "PDFL"), ("pdfl_uniform", "PDFL-Uniform"),
           ("cwt", "Vanilla Sequential"), ("cwt_robust", "Robust Sequential"),
           ("dfedavg", "D-FedAvg"), ("dfedprox", "D-FedProx")]
MODELS = [("minitab", "MiniTab"), ("mlp", "MLP")]
PAT = re.compile(r"metrics_by_round_(.+)_(minitab|mlp)_seed(\d+)\.csv$")


def load_all():
    frames = []
    for ds, folder in DATASETS:
        for f in sorted(glob.glob(os.path.join(HERE, folder, "metrics_by_round_*.csv"))):
            m = PAT.search(os.path.basename(f))
            if not m:
                continue
            d = pd.read_csv(f)
            d.insert(0, "Seed", int(m.group(3)))
            d.insert(0, "Model", dict(MODELS)[m.group(2)])
            d.insert(0, "Method", dict(METHODS).get(m.group(1), m.group(1)))
            d.insert(0, "Dataset", ds)
            frames.append(d)
    return pd.concat(frames, ignore_index=True)


def wide_sheet(df, ds, model):
    # Rounds 0..19 of each phase; round -1 is only the newly joining node
    # evaluated before training, so it is kept in roundwise_all_data.csv only.
    d = df[(df.Dataset == ds) & (df.Model == model) & (df.Round >= 0)]
    node_avg = d.groupby(["Method", "Seed", "Phase", "Round"], as_index=False).R2.mean()
    stats = node_avg.groupby(["Method", "Phase", "Round"]).R2.agg(["mean", "std"]).reset_index()
    out = None
    for _, name in METHODS:
        s = stats[stats.Method == name][["Phase", "Round", "mean", "std"]]
        if s.empty:
            continue
        s = s.rename(columns={"mean": f"{name} mean", "std": f"{name} std"})
        out = s if out is None else out.merge(s, on=["Phase", "Round"], how="outer")
    out = out.sort_values(["Phase", "Round"]).reset_index(drop=True)
    out = out.round(4)
    out.insert(0, "Cumulative round", range(1, len(out) + 1))
    nseeds = node_avg.Seed.nunique()
    return out, nseeds


def main():
    df = load_all()
    path = os.path.join(HERE, "results_v4_tables", "roundwise_comparison.xlsx")
    readme = [
        "Round-wise comparison of all decentralized methods (test R2).",
        "",
        "Sheets <Dataset>_<Model>: one row per training round.",
        "  Phase = number of electrolyzers in the ring (phase 2 = 2 nodes ... phase 4 = 4 nodes; 8-node ring up to phase 8).",
        "  Round = communication round within the phase (0-19).",
        "  '<Method> mean' = test R2 averaged over the nodes evaluated in that round, then over seeds.",
        "  '<Method> std'  = standard deviation of that value across seeds.",
        "  Seeds: 0-7 (8-node ring: 0-2).",
        "",
        "roundwise_all_data.csv (same folder): every row of every per-round CSV; filter by Dataset, Method, Model, Seed, Phase, Node.",
        "  Round -1 = a newly joining node evaluated before it trains.",
        "  Cal_R2 = R2 on the shared calibration set used by the weighting check.",
        "",
        "Note: the final values reported in the paper use the end-of-phase cycle-average candidate,",
        "so the last round here can differ slightly from the paper's tables.",
        "",
        "Regenerate with: python export_roundwise_excel.py",
    ]
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"README": readme}).to_excel(xw, sheet_name="README", index=False)
        for ds, _ in DATASETS:
            for _, model in MODELS:
                w, nseeds = wide_sheet(df, ds, model)
                w.to_excel(xw, sheet_name=f"{ds}_{model}"[:31], index=False)
                print(f"{ds}_{model}: {len(w)} rounds, {nseeds} seeds")
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:60])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 60 if ws.title == "README" else 22)
    csv = os.path.join(HERE, "results_v4_tables", "roundwise_all_data.csv")
    df.to_csv(csv, index=False)
    print("wrote", path)
    print("wrote", csv, "| rows:", len(df))


if __name__ == "__main__":
    main()
