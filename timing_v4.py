"""timing_v4.py — wall-clock cost of PDFL's per-round operations on one CPU
thread: the calibration check (scoring the local and the received model on
the calibration set, plus a fallback blend), one round of local training
(5 epochs) per node, and the size of one transmitted model.

Run on an otherwise idle machine:
    python timing_v4.py                       (controlled)
    PDFL_DATASET=nlr python timing_v4.py      (real-world, estimation)
Writes results_v4_tables/timing_<dataset>.csv
"""
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
from pdfl import config
from pdfl.fusion import fuse
from pdfl.node import ElectrolyzerNode

config.TRACK_FORGETTING = False
REP = 30
rows = []
for m in ("mlp", "minitab"):
    nodes = {nid: ElectrolyzerNode(nid, m, 0) for nid in config.DATA_PATHS}
    a, b = nodes["Electrolyzer_1"], nodes["Electrolyzer_2"]
    a.train_local(2); b.train_local(2)
    peer = b.get_state()
    # calibration check (adoption test; worst case adds the fallback blend)
    t = []
    for _ in range(REP):
        keep = a.get_state()
        t0 = time.perf_counter(); fuse(a, peer); t.append(time.perf_counter() - t0)
        a.set_state(keep)
    check_ms = 1000 * np.median(t)
    for nid, n in nodes.items():
        n.ring_lr = config.RING_LR[m]; n.reset_optimizer()
        tt = []
        for _ in range(3):
            t0 = time.perf_counter(); n.train_local(config.EPOCHS_PER_ROUND)
            tt.append(time.perf_counter() - t0)
        rows.append({"Dataset": config.DATASET, "Model": m, "Node": nid,
                     "Train_records": len(n.y_train), "Calibration_records": len(n.y_gval),
                     "Check_ms": round(check_ms, 2),
                     "Round_training_ms": round(1000 * np.median(tt), 1),
                     "Check_share_%": round(100 * check_ms / (1000 * np.median(tt)), 2),
                     "Params": sum(p.numel() for p in n.model.parameters()),
                     "Model_kB": round(sum(p.numel() for p in n.model.parameters()) * 4 / 1000, 1)})
df = pd.DataFrame(rows)
os.makedirs("results_v4_tables", exist_ok=True)
df.to_csv(f"results_v4_tables/timing_{config.DATASET}.csv", index=False)
print(df.to_string(index=False))
