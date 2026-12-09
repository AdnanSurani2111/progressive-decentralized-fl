"""select_v3_config.py — design study: selection of the PDFL transfer rule.

Protocol: each candidate configuration of the transfer rule is run on
seeds 0-2 under the full equal-cycle schedule. The winner per model is the
config with the highest mean SELECTION score of the nodes' final (reported)
models, where the selection score is the band-balanced R² on the union of the
four nodes' local validation splits:  1 − mean_band(MSE) / mean_band(Var).
That set is never used by any fusion/blend decision (those use the global
calibration set), and the global TEST set is never read.

    python select_v3_config.py --model mlp --config C
"""
import argparse, copy, json, os, sys
import numpy as np, torch
from pdfl import config, strategies
from pdfl.node import _regions

CONFIGS = {   # name: (ALPHA_SEARCH, FUSION_SCORE, POST_TRAIN_BLEND, RING_PROX_MU)
    "A_closedform_alpha":        (False, "pooled",     False, 0.0),
    "B_search":              (True,  "pooled",     False, 0.0),
    "C_search_blend":        (True,  "pooled",     True,  0.0),
    "D_search_wb_blend":     (True,  "worst_band", True,  0.0),
    "E_search_wb":           (True,  "worst_band", False, 0.0),
    "F_closedform_alpha_blend":  (False, "pooled",     True,  0.0),
    "G_search_prox":         (True,  "pooled",     False, 0.01),
    # round 2 (after round 1 showed greedy search/blend hurt): non-greedy
    # variants. Extra fields: (BLEND_FIXED, ALPHA_GRID)
    "H_blend_fixed_0.7":     (False, "pooled",     True,  0.0, 0.7, None),
    "I_blend_fixed_0.5":     (False, "pooled",     True,  0.0, 0.5, None),
    "J_prox_0.1":            (False, "pooled",     False, 0.1, None, None),
    "K_prox_1.0":            (False, "pooled",     False, 1.0, None, None),
    "L_search_bounded":      (True,  "pooled",     False, 0.0, None,
                              [0.3, 0.4, 0.5, 0.6, 0.7]),
    # round 3 (refit scaler): combinations of the round-2 winners
    "M_prox0.1_bounded":     (True,  "pooled",     False, 0.1, None,
                              [0.3, 0.4, 0.5, 0.6, 0.7]),
    "N_prox1.0_bounded":     (True,  "pooled",     False, 1.0, None,
                              [0.3, 0.4, 0.5, 0.6, 0.7]),
    # round 4: adopt-first verified transfer (extra field 6: ADOPT_FIRST,
    # field 7: handoff). CWT included only to place it on the same score.
    "P1_adopt":              (False, "pooled", False, 0.0, None, None, True),
    "P2_adopt_prox1.0":      (False, "pooled", False, 1.0, None, None, True),
    "P3_adopt_prox0.1":      (False, "pooled", False, 0.1, None, None, True),
    # round 5 (results_v3/selection_r5): end-of-phase cycle averaging on top
    # of P1 (MLP) / P2 (MiniTab), run via env PDFL_CYCLE_AVG=select|adopt and
    # PDFL_CYCLE_WINDOW=1|2|5. Winner for both models: select, window 2.
    "REF_cwt":               (False, "pooled", False, 0.0, None, None, False,
                              "copy"),
}


def selection_score(state, node):
    reg = _regions(); mse, var = [], []
    m = node._scratch_model(); m.load_state_dict(state); m.eval()
    with torch.no_grad():
        for X, y, _ in reg.values():
            p = m(X).cpu().numpy().ravel()
            mse.append(np.mean((p - y) ** 2)); var.append(np.var(y))
    yall = np.concatenate([y for _, y, _ in reg.values()])
    return 1 - np.mean(mse) / np.var(yall)


ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--config", required=True, choices=list(CONFIGS))
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_num_threads(2)
cfg = tuple(CONFIGS[a.config]) + (None,) * (8 - len(CONFIGS[a.config]))
config.ADOPT_FIRST = bool(cfg[6])
HANDOFF = cfg[7] or "fuse"
config.ALPHA_SEARCH, config.FUSION_SCORE, config.POST_TRAIN_BLEND, \
    config.RING_PROX_MU = cfg[:4]
config.BLEND_FIXED = cfg[4]
if cfg[5] is not None:
    config.ALPHA_GRID = cfg[5]
config.TRACK_FORGETTING = True

# hook: capture node objects at finalize time
captured = {}
_orig = strategies._finalize
def _cap(nodes, tag, model_name, seed):
    captured[seed] = {nid: (copy.deepcopy(n.best_cal_state or n.get_state()), n)
                      for nid, n in nodes.items()}
    return _orig(nodes, tag, model_name, seed)
strategies._finalize = _cap

rows = []
for s in a.seeds:
    out = strategies.run_pdfl(a.model, s, handoff=HANDOFF)
    f = [r for r in out["forgetting"] if r["Call"] > 1 and r["Node"] != r["Region"]]
    forget = float(np.mean([r["Pre_R2"] - r["Post_R2"] for r in f]))
    for nid, (st, n) in captured[s].items():
        rows.append({"Config": a.config, "Model": a.model, "Seed": s, "Node": nid,
                     "Sel_R2": float(selection_score(st, n)),
                     "Cal_R2": float(n.best_cal_r2), "Forgetting": forget})
outdir = os.path.join(config.BASE_DIR, "results_v3", "selection" + a.tag)
os.makedirs(outdir, exist_ok=True)
import pandas as pd
pd.DataFrame(rows).to_csv(os.path.join(outdir, f"{a.model}_{a.config}.csv"), index=False)
print(a.model, a.config, "Sel_R2=%.4f" % np.mean([r["Sel_R2"] for r in rows]))
