"""extra_studies_v5.py - component ablation, joining order, initialization of a
joining node and sensitivity to the calibration set and the hyperparameters.

All settings of PDFL stay as selected in the design study; these runs only
remove or change one thing at a time and are reported, never used to choose a
setting. One call runs one job:

    PDFL_DATASET=controlled python extra_studies_v5.py --study abl --variant no_bypass \
        --cond fault --model mlp --seed 0

Studies and variants
  abl   full, no_verify, fixed_blend, uniform, no_fallback, no_blend_check,
        no_bypass, no_cycleavg, scratch                (cond = clean | fault)
  order <method>@<order>, method in pdfl, pdfl_scratch, cwt, cwt_robust,
        dfedavg and order in o1234, o4321, o2413, o3142 (cond = clean | fault)
  sens  cal25, cal50, cal100, cal50band1, cal_local, eps0.02, eps0.05,
        eps0.2, K1, K5                                  (cond = clean | fault)

fault = Gaussian noise of scale 1 on every model sent by Electrolyzer_3.
Output: results_v5/<dataset>/<study>/<variant>__<cond>__<model>__s<seed>_{final,rounds,fusion}.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)  # as in every run of the article

from pdfl import config  # noqa: E402
from pdfl import node as node_mod  # noqa: E402
from pdfl.strategies import run_pdfl, run_dfedavg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--study", required=True, choices=["abl", "order", "sens"])
ap.add_argument("--variant", required=True)
ap.add_argument("--cond", default="clean", choices=["clean", "fault"])
ap.add_argument("--model", required=True)
ap.add_argument("--seed", type=int, required=True)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
DS = "nlr" if config.DATASET == "nrl" else "controlled"
OUT = os.path.join(HERE, "results_v5", DS, a.study)
os.makedirs(OUT, exist_ok=True)
stem = os.path.join(OUT, f"{a.variant}__{a.cond}__{a.model}__s{a.seed}")
if os.path.exists(stem + "_final.csv"):
    print("exists", stem)
    raise SystemExit(0)

config.TRACK_FORGETTING = False
BAD = "Electrolyzer_3"
fault_kw = (dict(corrupt_node=BAD, fault="noise", fault_scale=1.0)
            if a.cond == "fault" else {})
ids = sorted(config.DATA_PATHS)


# ── calibration-set variants: restrict or replace C inside every node ────────
def patch_calibration(kind, n=None):
    orig = node_mod.ElectrolyzerNode.__init__

    def init(self, *args, **kw):
        orig(self, *args, **kw)
        if kind == "local":          # no shared set: use the node's own validation split
            self.X_gval, self.y_gval = self.X_val, self.y_val
            self.gval_band = np.zeros(len(self.y_val), dtype=int)
        else:
            band = self.gval_band
            rng = np.random.default_rng(1000 + a.seed)
            if kind == "band1":      # n rows that all come from the band of E1
                pool = np.where(band == 0)[0]
                idx = np.sort(rng.choice(pool, size=min(n, len(pool)), replace=False))
            else:                    # n rows, drawn equally from the bands
                idx = []
                bands = np.unique(band)
                for b in bands:
                    pool = np.where(band == b)[0]
                    k = min(len(pool), int(round(n / len(bands))))
                    idx.extend(rng.choice(pool, size=k, replace=False))
                idx = np.sort(np.array(idx))
            self.X_gval, self.y_gval = self.X_gval[idx], self.y_gval[idx]
            self.gval_band = band[idx]
        self._Xgv = torch.tensor(self.X_gval, device=node_mod.DEVICE)

    node_mod.ElectrolyzerNode.__init__ = init


def order_configs(code):
    order = [f"Electrolyzer_{c}" for c in code[1:]]
    pcs = {1: {"nodes": order[:1], "rounds": 1}}
    pcs.update({p: {"nodes": order[:p], "rounds": 20} for p in range(2, len(order) + 1)})
    return pcs


ABL = {
    "full":           dict(),
    "no_verify":      dict(adopt_all=True, bypass_after=0),
    "fixed_blend":    dict(always_accept=True, weighting="equal", bypass_after=0),
    "uniform":        dict(weighting="equal"),
    "no_fallback":    dict(fallback="none"),
    "no_blend_check": dict(verify_blend=False),
    "no_bypass":      dict(bypass_after=0),
    "no_cycleavg":    dict(cycle_avg="off"),
    "scratch":        dict(join_init="scratch"),
}

if a.study == "abl":
    out = run_pdfl(a.model, a.seed, tag=a.variant, **ABL[a.variant], **fault_kw)
elif a.study == "order":
    method, code = a.variant.split("@")
    config.PHASE_CONFIGS = order_configs(code)
    if method == "pdfl":
        out = run_pdfl(a.model, a.seed, tag=a.variant, **fault_kw)
    elif method == "pdfl_scratch":
        out = run_pdfl(a.model, a.seed, tag=a.variant, join_init="scratch", **fault_kw)
    elif method == "cwt":
        out = run_pdfl(a.model, a.seed, tag=a.variant, handoff="copy", **fault_kw)
    elif method == "cwt_robust":
        out = run_pdfl(a.model, a.seed, tag=a.variant, handoff="copy_check", **fault_kw)
    elif method == "dfedavg":
        out = run_dfedavg(a.model, a.seed, tag=a.variant, **fault_kw)
    else:
        raise ValueError(method)
else:
    v = a.variant
    kw = {}
    if v.startswith("cal"):
        if v == "cal_local":
            patch_calibration("local")
        elif v.endswith("band1"):
            patch_calibration("band1", int(v[3:-5]))
        else:
            patch_calibration("balanced", int(v[3:]))
    elif v.startswith("eps"):
        kw["epsilon"] = float(v[3:])
    elif v.startswith("K"):
        kw["bypass_after"] = int(v[1:])
    else:
        raise ValueError(v)
    out = run_pdfl(a.model, a.seed, tag=v, **kw, **fault_kw)

keep = ["Node", "R2", "MAE", "RMSE", "End_R2", "Cal_R2", "Epochs_Run", "Train_Calls"]
fin = pd.DataFrame(out["final"])
fin = fin[[c for c in keep if c in fin.columns]].copy()
for k, val in dict(Dataset=DS, Study=a.study, Variant=a.variant, Cond=a.cond,
                   Model=a.model, Seed=a.seed).items():
    fin[k] = val
fin["Faulty"] = (fin.Node == BAD) & (a.cond == "fault")

rounds = pd.DataFrame(out["metrics"])
rounds = rounds[[c for c in ["Phase", "Round", "Node", "R2", "Cal_R2"] if c in rounds.columns]]
fus = pd.DataFrame(out["fusion"])
if len(fus):
    fus = fus[[c for c in ["Phase", "Round", "Sender", "Receiver", "Event", "Accepted",
                           "Alpha", "Peer_Val_R2", "Local_Val_R2"] if c in fus.columns]]
rounds.to_csv(stem + "_rounds.csv", index=False)
fus.to_csv(stem + "_fusion.csv", index=False)
fin.to_csv(stem + "_final.csv", index=False)       # written last = job complete
other = fin[~fin.Faulty]
print(f"{DS} {a.study} {a.variant} {a.cond} {a.model} s{a.seed}: "
      f"mean R2 others = {other.R2.mean():.4f}")
