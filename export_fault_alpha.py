"""export_fault_alpha.py - weights PDFL gave to models from a faulty node.

Reads the logs written by fault_fusion_log.py (one per dataset / model / fault /
seed), checks every transfer against the weighting rule (verify_fusion_rule.check)
and summarises the transfers whose sender is the faulty node:

  results_v4_tables/fault_alpha_beta_summary.csv
      Dataset | Model | Fault | Seeds | Transfers from faulty node | Full weight |
      Inverse-error weight | Zero weight | alpha (mean ± std) | alpha min | alpha max |
      beta (mean ± std) | Rule violations (all transfers)

    python export_fault_alpha.py
"""
import glob
import os
import re

import pandas as pd

from verify_fusion_rule import check

HERE = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(HERE, "results_v4_tables")
PAT = re.compile(r"fault_fusion_log_(controlled|nlr)_(minitab|mlp)_(.+)_E(\d)_s(\d+)\.csv$")
FAULTS = {"noise0.1": "Noise 0.1 at E3", "noise1": "Noise 1 at E3", "noise3": "Noise 3 at E3",
          "signflip": "Sign flip at E3", "stale": "Stale at E3"}
MODELS = {"minitab": "MiniTab Transformer", "mlp": "MLP"}


def pm(v):
    v = v.dropna()
    return "" if v.empty else f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(TAB, "fault_fusion_log_*_s*.csv"))):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        ds, model, fault, bad, seed = m.groups()
        d = pd.read_csv(f)
        trained = d[d.Event.isin(["adopt", "fusion", "reject"])]
        viol = int((trained.apply(lambda r: check(r, "pdfl"), axis=1) != "ok").sum())
        g = trained[trained.Sender == f"Electrolyzer_{bad}"].copy()
        g["Decision"] = "zero"
        g.loc[g.Event == "adopt", "Decision"] = "full"
        g.loc[(g.Event == "fusion") & g.Accepted.astype(bool), "Decision"] = "inverse"
        g["Applied alpha"] = g.Alpha.where(g.Decision == "inverse")
        g.loc[g.Decision == "full", "Applied alpha"] = 1.0
        g.loc[g.Decision == "zero", "Applied alpha"] = 0.0
        name = FAULTS.get(fault, fault) if bad == "3" else f"{FAULTS.get(fault, fault)[:-6]} at E{bad}"
        rows.append(g.assign(Dataset="Controlled" if ds == "controlled" else "NLR",
                             Model=MODELS[model], Fault=name, Seed=int(seed), Violations=viol,
                             Checked=len(trained)))
    a = pd.concat(rows, ignore_index=True)
    out = []
    for (ds, mo, fa), g in a.groupby(["Dataset", "Model", "Fault"], sort=False):
        inv = g[g.Decision == "inverse"]
        per_seed = g.drop_duplicates("Seed")
        out.append({"Dataset": ds, "Model": mo, "Fault": fa, "Seeds": g.Seed.nunique(),
                    "Transfers from faulty node": len(g),
                    "Full weight (alpha=1)": int((g.Decision == "full").sum()),
                    "Inverse-error weight": len(inv),
                    "Zero weight (alpha=0)": int((g.Decision == "zero").sum()),
                    "Inverse-error alpha (mean ± std)": pm(inv.Alpha),
                    "alpha min": round(inv.Alpha.min(), 3) if len(inv) else "",
                    "alpha max": round(inv.Alpha.max(), 3) if len(inv) else "",
                    "Inverse-error beta (mean ± std)": pm(inv.Beta),
                    "Mean applied alpha (all transfers from faulty node)": round(g["Applied alpha"].mean(), 3),
                    "Transfers checked (all senders)": int(per_seed.Checked.sum()),
                    "Rule violations": int(per_seed.Violations.sum())})
    o = pd.DataFrame(out)
    order = list(FAULTS.values()) + ["Noise 1 at E2"]
    o["_f"] = o.Fault.map({k: i for i, k in enumerate(order)})
    o = o.sort_values(["Dataset", "Model", "_f"]).drop(columns="_f")
    o.to_csv(os.path.join(TAB, "fault_alpha_beta_summary.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
