"""stress_v3.py — faulty-node test for the v3 comparison.

One node (default Electrolyzer_3) shares a faulty model every round
(strategies._corrupt). Reports the other nodes' final selected-checkpoint
test R² for one (model, strategy) per call.

Fault settings
    --fault noise --scale 1.0   Gaussian noise at 1x per-tensor std (paper default)
    --fault noise --scale 0.1   mild noise (may pass a calibration check)
    --fault signflip            the node shares -w
    --fault stale               the node keeps sharing its first shared model
    --bad Electrolyzer_2        a different faulty node

The default setting writes to <results>/stress/<model>_<strategy>.csv (as
before); any other setting writes to <results>/stress_<setting>/, with
<setting> = <fault>[<scale>]_E<k> (e.g. noise0.1_E3, signflip_E3, noise1_E2).

    PDFL_RESULTS_DIR=results_v3 python stress_v3.py --model mlp --strategy pdfl
    PDFL_DATASET=nlr python stress_v3.py --model mlp --strategy pdfl --fault stale
"""
import argparse, os
import numpy as np, pandas as pd
from pdfl import config
from pdfl.strategies import run_pdfl, run_dfedavg

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--strategy", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--fault", default="noise", choices=["noise", "signflip", "stale"])
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--bad", default="Electrolyzer_3")
a = ap.parse_args()
BAD, F = a.bad, dict(fault=a.fault, fault_scale=a.scale)

ARMS = {"pdfl": lambda m, s: run_pdfl(m, s, corrupt_node=BAD, tag="pdfl", **F),
        "pdfl_nobypass": lambda m, s: run_pdfl(m, s, corrupt_node=BAD, bypass_after=0,
                                               tag="pdfl_nobypass", **F),
        "pdfl_uniform": lambda m, s: run_pdfl(m, s, corrupt_node=BAD,
                                              weighting="equal", tag="pdfl_uniform", **F),
        "cwt": lambda m, s: run_pdfl(m, s, corrupt_node=BAD, handoff="copy", tag="cwt", **F),
        "cwt_robust": lambda m, s: run_pdfl(m, s, corrupt_node=BAD, handoff="copy_check",
                                            tag="cwt_robust", **F),
        "dfedavg": lambda m, s: run_dfedavg(m, s, corrupt_node=BAD, tag="dfedavg", **F),
        "dfedprox": lambda m, s: run_dfedavg(m, s, prox_mu=config.FEDPROX_MU,
                                             corrupt_node=BAD, tag="dfedprox", **F)}

default = a.fault == "noise" and a.scale == 1.0 and BAD == "Electrolyzer_3"
setting = (f"{a.fault}{a.scale:g}" if a.fault == "noise" else a.fault) + f"_E{BAD[-1]}"
config.TRACK_FORGETTING = False
rows = []
for s in a.seeds:
    out = ARMS[a.strategy](a.model, s)
    for r in out["final"]:
        if r["Node"] != BAD:
            rows.append({"Model": a.model, "Strategy": a.strategy, "Seed": s,
                         "Setting": setting, "Node": r["Node"], "R2": r["R2"],
                         "MAE": r.get("MAE"), "RMSE": r.get("RMSE"),
                         "End_R2": r.get("End_R2")})
    print(a.strategy, setting, s, np.mean([r["R2"] for r in rows if r["Seed"] == s]),
          flush=True)
d = os.path.join(config.RESULTS_DIR, "stress" if default else f"stress_{setting}")
os.makedirs(d, exist_ok=True)
tag = "" if a.seeds == [0, 1, 2] else "_seeds" + "-".join(map(str, a.seeds))
pd.DataFrame(rows).to_csv(os.path.join(d, f"{a.model}_{a.strategy}{tag}.csv"), index=False)
