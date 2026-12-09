"""verify_fusion_rule.py - check every logged PDFL / PDFL-Uniform transfer against the rule.

For a trained receiver with calibration scores R2_loc (own model) and R2_peer
(received model), tolerance eps = 0.10:
  1. Full weight      (alpha=1, beta=0)  allowed only if R2_peer >= R2_loc - eps
  2. Fallback weight  only if R2_peer <  R2_loc - eps, and
       PDFL:          alpha == e_loc/(e_loc+e_peer), e = 1 - R2   (so alpha < 0.5)
       PDFL-Uniform:  alpha == 0.5
     and kept only if R2_blend >= R2_loc - eps
  3. Zero weight      only if R2_peer < R2_loc - eps and R2_blend < R2_loc - eps
  always alpha + beta == 1.
Logged scores are rounded to 6 decimals, so comparisons use a 1e-5 tolerance.

    python verify_fusion_rule.py     -> results_v4_tables/fusion_rule_check.csv
"""
import glob
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EPS, TOL, DELTA = 0.10, 1e-5, 1e-8
SETTINGS = [("Controlled", "results_v3"), ("NLR", "results_nlr_voltage"),
            ("NLR day-ahead", "results_nlr_forecast_day"),
            ("NLR week-ahead", "results_nlr_forecast_week"),
            ("NLR 8-node ring", "results_nlr_voltage_8nodes")]
PAT = re.compile(r"fusion_log_(pdfl|pdfl_uniform)_(minitab|mlp)_seed(\d+)\.csv$")


def check(r, method):
    loc, peer = r.Local_Score, r.Peer_Score
    passes = peer >= loc - EPS - TOL
    a, b = r.Alpha, r.Beta
    if abs(a + b - 1) > TOL:
        return "alpha+beta != 1"
    if r.Event == "adopt":
        return "ok" if (passes and a == 1.0) else "full weight given although check failed"
    if passes:
        return "check passed but model was not given full weight"
    if method == "pdfl":
        el = max(1 - r.Local_Val_R2, DELTA); ep = max(1 - r.Peer_Val_R2, DELTA)
        if abs(a - el / (el + ep)) > 1e-4:
            return "alpha differs from inverse-error formula"
    elif abs(a - 0.5) > TOL:
        return "alpha differs from 0.5"
    blend_ok = r.Fused_Score >= loc - EPS - TOL
    if r.Event == "fusion" and r.Accepted:
        return "ok" if blend_ok else "blend kept although it failed the check"
    if r.Event == "reject" and not r.Accepted:
        return "ok" if not blend_ok else "blend rejected although it passed"
    return f"unexpected event {r.Event}"


def main():
    out = []
    for setting, folder in SETTINGS:
        for f in sorted(glob.glob(os.path.join(HERE, folder, "fusion_log_*.csv"))):
            m = PAT.search(os.path.basename(f))
            if not m:
                continue
            d = pd.read_csv(f)
            d = d[d.Event.isin(["adopt", "fusion", "reject"])]   # trained receivers
            res = d.apply(lambda r: check(r, m.group(1)), axis=1)
            for ev in ["adopt", "fusion", "reject"]:
                k = d.Event == ev
                out.append({"Setting": setting, "Method": m.group(1), "Model": m.group(2),
                            "Seed": int(m.group(3)), "Event": ev, "Transfers": int(k.sum()),
                            "Violations": int((res[k] != "ok").sum()),
                            "Violation types": "; ".join(sorted(set(res[k][res[k] != "ok"])))})
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(HERE, "results_v4_tables", "fusion_rule_check.csv"), index=False)
    s = o.groupby(["Setting", "Method", "Event"], sort=False)[["Transfers", "Violations"]].sum()
    print(s.to_string())
    print("\nTOTAL transfers checked:", o.Transfers.sum(), "| violations:", o.Violations.sum())
    bad = o[o.Violations > 0]
    if len(bad):
        print(bad.to_string(index=False))


if __name__ == "__main__":
    main()
