"""hpo.py — Phase-1 hyperparameter optimization on Electrolyzer 1 ONLY.

Per the paper (Fig. 4): HPO is performed once, on the most data-rich node
(E1), during Phase 1, before any collaboration. The selected configuration
(architecture + learning rate) is then shared with joining nodes together
with the model weights — architecture must be identical across the ring for
weight fusion, so this is the natural place to tune it. Only E1's local
train/validation data is used (privacy-consistent; no other node's data and
no test data is touched).

The best configuration is written to results/hpo_best_{model}.json and is
picked up automatically by every strategy (including the baselines, so all
methods compare at equal model capacity).

Usage:  python hpo.py --model mlp --trials 20
        python hpo.py --model minitab --trials 20
"""
import argparse
import json
import os
import numpy as np
import optuna
import torch

from pdfl import config
from pdfl.node import ElectrolyzerNode

optuna.logging.set_verbosity(optuna.logging.WARNING)

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["mlp", "minitab"])
parser.add_argument("--trials", type=int, default=20)
parser.add_argument("--epochs", type=int, default=60,
                    help="training budget per trial (early stopping applies)")
args = parser.parse_args()

HPO_PATH = os.path.join(config.RESULTS_DIR, f"hpo_best_{args.model}.json")
if os.path.exists(HPO_PATH):          # HPO params must not leak into trials
    os.remove(HPO_PATH)


def objective(trial):
    if args.model == "mlp":
        params = {
            "arch_h1": trial.suggest_categorical("arch_h1", [32, 64, 128]),
            "arch_h2": trial.suggest_categorical("arch_h2", [16, 32, 64]),
            "arch_dropout": trial.suggest_float("arch_dropout", 0.0, 0.2),
            "opt_lr": trial.suggest_float("opt_lr", 1e-4, 3e-3, log=True),
        }
    else:
        params = {
            "arch_embed_dim": trial.suggest_categorical("arch_embed_dim", [16, 32]),
            "arch_num_heads": trial.suggest_categorical("arch_num_heads", [2, 4]),
            "arch_depth": trial.suggest_categorical("arch_depth", [1, 2]),
            "arch_dropout": trial.suggest_float("arch_dropout", 0.0, 0.2),
            "opt_lr": trial.suggest_float("opt_lr", 1e-4, 2e-3, log=True),
        }
    # write candidate so build_model / reset_optimizer pick it up
    with open(HPO_PATH, "w") as f:
        json.dump(params, f)

    scores = []
    for seed in (0, 1):                       # 2 seeds per trial for stability
        np.random.seed(seed); torch.manual_seed(seed)
        node = ElectrolyzerNode("Electrolyzer_1", args.model, seed=seed)
        node.train_local(args.epochs)
        scores.append(node.val_r2())          # E1's LOCAL validation only
    os.remove(HPO_PATH)
    return float(np.mean(scores))


study = optuna.create_study(direction="maximize",
                            sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

best = study.best_params
os.makedirs(config.RESULTS_DIR, exist_ok=True)
with open(HPO_PATH, "w") as f:
    json.dump(best, f, indent=2)
pd_rows = [{"trial": t.number, **t.params, "val_r2": t.value}
           for t in study.trials]
import pandas as pd
pd.DataFrame(pd_rows).to_csv(
    os.path.join(config.RESULTS_DIR, f"hpo_trials_{args.model}.csv"), index=False)
print(f"[HPO {args.model}] best E1 val R² = {study.best_value:.4f}")
print(f"[HPO {args.model}] best params  = {best}")
print(f"Written to {HPO_PATH}")
