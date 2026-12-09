"""export_fusion_alpha_beta.py - fusion weights alpha and beta of every model transfer.

At a transfer, node E_i holding W_loc receives W_peer and keeps
    W_i = alpha * W_peer + beta * W_loc,      beta = 1 - alpha.
PDFL:          alpha = 1 (full weight, model verified on the calibration set),
               alpha = e_loc / (e_loc + e_peer) with e = 1 - R2_C (inverse-error
               weight, model failed the check but the blend passed it),
               alpha = 0 (zero weight, the blend also failed).
PDFL-Uniform:  as PDFL, but the fallback alpha is 0.5.
Vanilla Seq.:  alpha = 1 always.
Robust Seq.:   alpha = 1 or 0 (check on the node's own validation split).
D-FedAvg/Prox: fixed mixing weight 1/|N_i| for every neighbour (not logged per transfer).

Outputs (results_v4_tables/):
  fusion_alpha_beta_all.csv      one row per transfer, all settings, models, seeds
  fusion_alpha_beta_summary.csv  per setting / model / method: how often each weight
                                 was used and the alpha values of the inverse-error case

    python export_fusion_alpha_beta.py
"""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v4_tables")
SETTINGS = [("Controlled", "results_v3"), ("NLR", "results_nlr_voltage"),
            ("NLR day-ahead", "results_nlr_forecast_day"),
            ("NLR week-ahead", "results_nlr_forecast_week"),
            ("NLR 8-node ring", "results_nlr_voltage_8nodes")]
METHODS = {"pdfl": "PDFL (proposed)", "pdfl_uniform": "PDFL-Uniform",
           "cwt": "Vanilla Sequential", "cwt_robust": "Robust Sequential"}
MODELS = {"minitab": "MiniTab Transformer", "mlp": "MLP"}
PAT = re.compile(r"fusion_log_(.+)_(minitab|mlp)_seed(\d+)\.csv$")


def decide(r):
    """Applied (alpha, beta, decision) of one logged transfer."""
    ev, ok = r.Event, bool(r.Accepted)
    if ev == "init":
        return 1.0, 0.0, "Initialisation (new node copies the ring model)"
    if ev in ("adopt", "copy"):
        return 1.0, 0.0, "Full weight"
    if ev == "fusion" and ok:
        return float(r.Alpha), float(r.Beta), "Inverse-error weight" \
            if r.Method == "pdfl" else "Fallback weight 0.5"
    return 0.0, 1.0, "Zero weight (keeps own model)"


def main():
    rows = []
    for setting, folder in SETTINGS:
        for f in sorted(glob.glob(os.path.join(HERE, folder, "fusion_log_*.csv"))):
            m = PAT.search(os.path.basename(f))
            if not m or m.group(1) not in METHODS:
                continue
            d = pd.read_csv(f)
            d = d[d.Event != "cycle_avg"].copy()   # end-of-phase average, not a transfer
            for c in ("Alpha", "Beta", "Local_Val_R2", "Peer_Val_R2", "Fused_Val_R2"):
                if c not in d:                     # sequential baselines log fewer columns
                    d[c] = np.nan
            d["Method"] = m.group(1)
            dec = d.apply(decide, axis=1, result_type="expand")
            d["Alpha (weight on received model)"] = dec[0].round(4)
            d["Beta (weight on own model)"] = dec[1].round(4)
            d["Decision"] = dec[2]
            pdfl_like = m.group(1) in ("pdfl", "pdfl_uniform")
            d["Computed alpha (fallback)"] = np.where(
                pdfl_like & d.Event.isin(["fusion", "reject"]), d.Alpha.round(4), np.nan)
            d["Setting"], d["Model"], d["Seed"] = setting, MODELS[m.group(2)], int(m.group(3))
            d["Method"] = METHODS[m.group(1)]
            via = d["Bypass"].fillna(False).astype(bool) if "Bypass" in d else False
            d["Via bypass"] = np.where(via, "yes", "")
            d = d.rename(columns={"Local_Val_R2": "Own model R2 (check set)",
                                  "Peer_Val_R2": "Received model R2 (check set)",
                                  "Fused_Val_R2": "Blended model R2 (check set)"})
            d["Round"] = d.Round + 1
            rows.append(d[["Setting", "Model", "Method", "Seed", "Phase", "Round", "Sender",
                           "Receiver", "Decision", "Alpha (weight on received model)",
                           "Beta (weight on own model)", "Computed alpha (fallback)",
                           "Own model R2 (check set)", "Received model R2 (check set)",
                           "Blended model R2 (check set)", "Via bypass"]])
    a = pd.concat(rows, ignore_index=True)
    a.to_csv(os.path.join(OUT, "fusion_alpha_beta_all.csv"), index=False, encoding="utf-8-sig")

    def pm(v):
        v = v.dropna()
        return "" if v.empty else f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"

    summ = []
    for (s, mo, me), g in a.groupby(["Setting", "Model", "Method"], sort=False):
        t = g[~g.Decision.str.startswith("Initialisation")]
        n = len(t)
        fb = t[t.Decision.isin(["Inverse-error weight", "Fallback weight 0.5"])]
        summ.append({
            "Setting": s, "Model": mo, "Method": me, "Transfers": n,
            "Full weight (alpha=1) %": round(100 * (t.Decision == "Full weight").mean(), 1),
            "Fallback weight %": round(100 * len(fb) / n, 1) if n else 0,
            "Zero weight (alpha=0) %": round(100 * t.Decision.str.startswith("Zero").mean(), 1),
            "Fallback alpha (mean ± std)": pm(fb["Alpha (weight on received model)"]),
            "Fallback alpha min": round(fb["Alpha (weight on received model)"].min(), 3) if len(fb) else "",
            "Fallback alpha max": round(fb["Alpha (weight on received model)"].max(), 3) if len(fb) else "",
            "Fallback beta (mean ± std)": pm(fb["Beta (weight on own model)"]),
            "Mean applied alpha (all transfers)": round(t["Alpha (weight on received model)"].mean(), 3),
        })
    order = {v: i for i, v in enumerate(METHODS.values())}
    sm = pd.DataFrame(summ)
    sm["_o"] = sm.Method.map(order)
    sm = sm.sort_values(["Setting", "Model", "_o"], key=lambda c: c if c.name != "Setting"
                        else c.map({k: i for i, (k, _) in enumerate(SETTINGS)})).drop(columns="_o")
    sm.to_csv(os.path.join(OUT, "fusion_alpha_beta_summary.csv"), index=False, encoding="utf-8-sig")
    print(f"{len(a)} transfers")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    main()
