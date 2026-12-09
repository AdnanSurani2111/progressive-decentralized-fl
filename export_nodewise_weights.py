"""export_nodewise_weights.py - fusion weights averaged per receiving node.

At each transfer node E_i keeps  W_i = alpha * W_received + beta * W_own,  beta = 1 - alpha
(alpha = 1 full weight, alpha = inverse-error / 0.5 fallback weight, alpha = 0 zero weight).
For every receiving node this script averages the applied alpha and beta:
first over the node's transfers within one seed, then mean ± std over the seeds.
Initialisation of a joining node is not counted as a transfer.

Inputs : results_v4_tables/fusion_alpha_beta_all.csv   (clean runs, export_fusion_alpha_beta.py)
         results_v4_tables/fault_fusion_log_*.csv      (faulty-node runs, fault_fusion_log.py)
Outputs: results_v4_tables/nodewise_weights_clean.csv
         results_v4_tables/nodewise_weights_clean_by_phase.csv
         results_v4_tables/nodewise_weights_fault.csv
         results_v4_tables/nodewise_weights.xlsx        (README + the three tables)
D-FedAvg / D-FedProx are not listed: they give every ring neighbour the fixed
weight 1/3 (1/2 with two nodes) in every round.

    python export_nodewise_weights.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "results_v4_tables")
A, B = "Alpha (weight on received model)", "Beta (weight on own model)"
SET_ORDER = ["Controlled", "NLR", "NLR day-ahead", "NLR week-ahead", "NLR 8-node ring"]
METH_ORDER = ["PDFL (proposed)", "PDFL-Uniform", "Vanilla Sequential", "Robust Sequential"]


def pm(v, d=3):
    v = pd.Series(v, dtype=float).dropna()
    if v.empty:
        return ""
    return f"{v.mean():.{d}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{d}f}"


def node_table(t, keys):
    """t: one row per transfer with Seed, Receiver, Decision, alpha, beta."""
    out = []
    for k, g in t.groupby(keys + ["Receiver"], sort=False):
        k = k if isinstance(k, tuple) else (k,)
        per_seed = g.groupby("Seed")
        fb = g[g.Decision.isin(["Inverse-error weight", "Fallback weight 0.5"])]
        row = dict(zip(keys + ["Node"], k))
        row.update({
            "Seeds": g.Seed.nunique(),
            "Transfers received (per seed)": round(len(g) / g.Seed.nunique(), 1),
            "Mean alpha (weight on received model)": pm(per_seed[A].mean()),
            "Mean beta (weight on own model)": pm(per_seed[B].mean()),
            "Full weight %": round(100 * (g.Decision == "Full weight").mean(), 1),
            "Fallback weight %": round(100 * len(fb) / len(g), 1),
            "Zero weight %": round(100 * g.Decision.str.startswith("Zero").mean(), 1),
            "Fallback alpha (mean ± std over transfers)": pm(fb[A]),
        })
        out.append(row)
    return pd.DataFrame(out)


def clean():
    a = pd.read_csv(os.path.join(TAB, "fusion_alpha_beta_all.csv"), low_memory=False)
    a = a[~a.Decision.str.startswith("Initialisation")]
    a["Node"] = a.Receiver.str.replace("Electrolyzer_", "E")
    a["Receiver"] = a.Node
    keys = ["Setting", "Model", "Method"]
    t1 = node_table(a, keys)
    t2 = node_table(a, keys + ["Phase"])
    for t in (t1, t2):
        t["_s"] = t.Setting.map(SET_ORDER.index)
        t["_m"] = t.Method.map(METH_ORDER.index)
        t["_n"] = t.Node.str[1:].astype(int)
    t1 = t1.sort_values(["_s", "Model", "_m", "_n"]).drop(columns=["_s", "_m", "_n"])
    t2 = t2.sort_values(["_s", "Model", "_m", "Phase", "_n"]).drop(columns=["_s", "_m", "_n"])
    return t1, t2


def fault():
    pat = re.compile(r"fault_fusion_log_(controlled|nlr)_(minitab|mlp)_(.+)_E(\d)_s(\d+)\.csv$")
    names = {"noise0.1": "Noise 0.1", "noise1": "Noise 1", "noise3": "Noise 3",
             "signflip": "Sign flip", "stale": "Stale"}
    rows = []
    for f in sorted(glob.glob(os.path.join(TAB, "fault_fusion_log_*_s*.csv"))):
        m = pat.search(os.path.basename(f))
        if not m:
            continue
        ds, model, fa, bad, seed = m.groups()
        d = pd.read_csv(f)
        d = d[d.Event.isin(["adopt", "fusion", "reject"])].copy()
        acc = d.Accepted.astype(bool)
        d["Decision"] = np.where(d.Event == "adopt", "Full weight",
                                 np.where((d.Event == "fusion") & acc, "Inverse-error weight",
                                          "Zero weight (keeps own model)"))
        d[A] = np.where(d.Event == "adopt", 1.0,
                        np.where((d.Event == "fusion") & acc, d.Alpha, 0.0))
        d[B] = 1 - d[A]
        d["Dataset"] = "Controlled" if ds == "controlled" else "NLR"
        d["Model"] = "MiniTab Transformer" if model == "minitab" else "MLP"
        d["Fault"] = f"{names[fa]} at E{bad}"
        d["Seed"] = int(seed)
        d["Receiver"] = d.Receiver.str.replace("Electrolyzer_", "E")
        d["Faulty"] = f"E{bad}"
        rows.append(d)
    a = pd.concat(rows, ignore_index=True)
    t = node_table(a, ["Dataset", "Model", "Fault"])
    faulty = a.drop_duplicates("Fault").set_index("Fault").Faulty
    t["Role"] = np.where(t.Node == t.Fault.map(faulty), "faulty node", "")
    order = ["Noise 0.1 at E3", "Noise 1 at E3", "Noise 3 at E3", "Sign flip at E3",
             "Stale at E3", "Noise 1 at E2"]
    t["_f"] = t.Fault.map(order.index)
    t["_n"] = t.Node.str[1:].astype(int)
    t = t.sort_values(["Dataset", "Model", "_f", "_n"]).drop(columns=["_f", "_n"])
    cols = ["Dataset", "Model", "Fault", "Node", "Role"] + [c for c in t if c not in
                                                           ("Dataset", "Model", "Fault", "Node", "Role")]
    return t[cols]


README = [
    ["What", "Fusion weights averaged per receiving node"],
    ["Rule", "At each transfer node E_i keeps W_i = alpha * W_received + beta * W_own, beta = 1 - alpha"],
    ["alpha = 1", "Full weight: received model passed the check"],
    ["0 < alpha < 1", "Fallback weight: PDFL alpha = e_own/(e_own+e_received), e = 1 - R2 on calibration set; PDFL-Uniform 0.5"],
    ["alpha = 0", "Zero weight: node keeps its own model"],
    ["Averaging", "Per seed: mean over the node's transfers; then mean ± std over seeds"],
    ["Fallback alpha", "mean ± std over the fallback transfers only (empty if none)"],
    ["Not counted", "Initialisation of a joining node; end-of-phase cycle average"],
    ["Methods", "Vanilla Sequential always alpha = 1; Robust Sequential alpha = 1 or 0"],
    ["D-FedAvg / D-FedProx", "Not listed: fixed weight 1/3 for each ring neighbour (1/2 with two nodes) every round"],
    ["Clean", "8 seeds (8-node ring: 3 seeds), all settings"],
    ["Fault", "PDFL, seeds 0-2; Role marks the faulty node (its own received models are clean)"],
]


def main():
    t1, t2 = clean()
    tf = fault()
    for t, n in ((t1, "clean"), (t2, "clean_by_phase"), (tf, "fault")):
        t.to_csv(os.path.join(TAB, f"nodewise_weights_{n}.csv"), index=False, encoding="utf-8-sig")
        print(n, len(t), "rows")
    try:
        with pd.ExcelWriter(os.path.join(TAB, "nodewise_weights.xlsx"), engine="openpyxl") as w:
            pd.DataFrame(README, columns=["Item", "Meaning"]).to_excel(w, "README", index=False)
            t1.to_excel(w, "Clean_by_node", index=False)
            t2.to_excel(w, "Clean_by_node_and_phase", index=False)
            tf.to_excel(w, "Faulty_node_runs", index=False)
            for ws in w.sheets.values():
                for col in ws.columns:
                    ws.column_dimensions[col[0].column_letter].width = min(
                        48, max(10, max(len(str(c.value or "")) for c in col) + 2))
                ws.freeze_panes = "A2"
        print("xlsx written")
    except Exception as e:
        print("xlsx failed:", e)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(t1[(t1.Setting.isin(["Controlled", "NLR"]))].to_string(index=False))


if __name__ == "__main__":
    main()
