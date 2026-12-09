"""fault_fusion_log.py - rerun faulty-node PDFL cases with the full fusion log.

The faulty-node study (stress_v3.py) stores only final accuracies. This script
reruns selected cases with the same code and seed, saves every transfer with
its alpha and beta, and checks that the final accuracies equal the stored ones.

    python fault_fusion_log.py --model minitab --seed 0 --fault noise --scale 1.0
    python fault_fusion_log.py --model minitab --seed 0 --fault signflip
    PDFL_DATASET=nlr python fault_fusion_log.py ...          (NLR data)
Controlled data needs PDFL_RESULTS_DIR=results_v3 so the stored results are found.
Output: results_v4_tables/fault_fusion_log_<dataset>_<model>_<setting>_s<seed>.csv
        (+ one line appended to fault_fusion_log_check.csv: identical to stored or not)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from pdfl import config

torch.set_num_threads(2)  # as in the original jobs; other counts change float results
from pdfl.strategies import run_pdfl

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="minitab")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--fault", default="noise", choices=["noise", "signflip", "stale"])
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--bad", default="Electrolyzer_3")
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
config.TRACK_FORGETTING = False                      # as in stress_v3.py
setting = (f"{a.fault}{a.scale:g}" if a.fault == "noise" else a.fault) + f"_E{a.bad[-1]}"
out = run_pdfl(a.model, a.seed, corrupt_node=a.bad, tag="pdfl",
               fault=a.fault, fault_scale=a.scale)

f = pd.DataFrame(out["fusion"])
f = f[f.Event != "cycle_avg"].copy()
f["From faulty node"] = np.where(f.Sender == a.bad, "yes", "")
ds = "nlr" if config.DATASET == "nrl" else "controlled"
f.to_csv(os.path.join(HERE, "results_v4_tables",
                      f"fault_fusion_log_{ds}_{a.model}_{setting}_s{a.seed}.csv"), index=False)

new = {r["Node"]: r["R2"] for r in out["final"] if r["Node"] != a.bad}
default = a.fault == "noise" and a.scale == 1.0 and a.bad == "Electrolyzer_3"
folder = "stress" if default else f"stress_{setting}"
for name in (f"{a.model}_pdfl_seeds{a.seed}.csv", f"{a.model}_pdfl.csv"):
    p = os.path.join(config.RESULTS_DIR, folder, name)
    if os.path.exists(p):
        old = pd.read_csv(p)
        old = old[old.Seed == a.seed].set_index("Node").R2
        diff = max(abs(new[n] - old[n]) for n in old.index)
        status = "IDENTICAL" if diff < 1e-6 else "DIFFERENT"
        print(f"stored result {p}: max |difference| = {diff:.2e} -> {status}")
        break
else:
    diff, status = float("nan"), "NO STORED RESULT"
    print("no stored result found for comparison")
chk = os.path.join(HERE, "results_v4_tables", "fault_fusion_log_check.csv")
with open(chk, "a", encoding="utf-8") as fh:
    if fh.tell() == 0:
        fh.write("Dataset,Model,Setting,Seed,Max abs difference,Status\n")
    fh.write(f"{ds},{a.model},{setting},{a.seed},{diff:.3e},{status}\n")

g = f[f["From faulty node"] == "yes"]
print(f"{setting}: transfers from the faulty node = {len(g)}")
print(g.groupby(["Event", "Accepted"]).Alpha.agg(["count", "mean", "min", "max"]).round(4))
