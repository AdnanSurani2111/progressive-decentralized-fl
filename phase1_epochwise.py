"""phase1_epochwise.py - epoch-by-epoch replay of the Phase-1 bootstrap.

Phase 1 trains Electrolyzer_1 alone for BOOTSTRAP_EPOCHS epochs, identically
for every method (same seed, same data, same code path), and the main runs log
only its final value. This script replays exactly the same training loop as
ElectrolyzerNode.train_local (same seeding, same batches) and records after
every epoch: training loss, local validation loss and global-test R2 of the
current weights. At the end, the best-validation epoch is restored, as in
train_local, and its test R2 is checked against the value logged by the main
runs (metrics_by_round_*.csv, Phase 1).

    python phase1_epochwise.py                      # controlled data
    PDFL_DATASET=nlr python phase1_epochwise.py     # NLR data
Output: results_v4_tables/phase1_epochwise_<dataset>.csv
"""
import copy
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score

from pdfl import config
from pdfl.node import ElectrolyzerNode
from pdfl.strategies import _seed

torch.set_num_threads(2)  # as in the main runs
HERE = os.path.dirname(os.path.abspath(__file__))
RES = {"controlled": "results_v3", "nrl": "results_nlr_voltage"}[config.DATASET]
TAG = {"controlled": "controlled", "nrl": "nlr"}[config.DATASET]


def replay(model_name, seed):
    _seed(seed)
    n = ElectrolyzerNode("Electrolyzer_1", model_name, seed)
    bs = config.BATCH_SIZE.get(n.node_id, 32)
    crit = nn.MSELoss()
    best_val, best_state, rows = float("inf"), None, []
    for ep in range(1, config.BOOTSTRAP_EPOCHS + 1):
        n.model.train()
        idx = np.random.permutation(len(n._Xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            n.optimizer.zero_grad()
            loss = crit(n.model(n._Xtr[b]), n._ytr[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(n.model.parameters(), config.GRAD_CLIP_NORM)
            n.optimizer.step()
            tot += loss.item(); nb += 1
        n.model.eval()
        with torch.no_grad():
            vl = crit(n.model(n._Xva), n._yva).item()
            r2 = float(r2_score(n.y_test, n._predict(n._Xte)))
        if vl < best_val - 1e-9:
            best_val, best_state = vl, copy.deepcopy(n.model.state_dict())
        rows.append({"Model": model_name, "Seed": seed, "Epoch": ep,
                     "Train_loss": tot / max(nb, 1), "Val_loss": vl, "Test_R2": r2})
    n.model.load_state_dict(best_state)
    final = n.test_metrics()["R2"]
    logged = pd.read_csv(os.path.join(HERE, RES, f"metrics_by_round_pdfl_{model_name}_seed{seed}.csv"))
    logged = float(logged[logged.Phase == 1].R2.iloc[0])
    return rows, final, logged


def main():
    out = []
    for model in ("minitab", "mlp"):
        for seed in config.SEEDS if len(config.SEEDS) >= 8 else range(8):
            rows, final, logged = replay(model, seed)
            for r in rows:
                r["Restored_best_R2"] = final
            out += rows
            print(f"{TAG} {model} seed{seed}: replay {final:.6f}  logged {logged:.6f}  "
                  f"{'MATCH' if abs(final - logged) < 1e-4 else 'DIFFERENT'}")
    path = os.path.join(HERE, "results_v4_tables", f"phase1_epochwise_{TAG}.csv")
    pd.DataFrame(out).to_csv(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
