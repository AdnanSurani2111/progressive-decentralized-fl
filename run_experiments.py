"""run_experiments.py — one entry point for every experiment.

Examples
--------
# full paper run: both models, all strategies, 3 seeds
python run_experiments.py --models mlp minitab --strategies pdfl local central fedavg fedprox --seeds 0 1 2

# quick smoke test (reduced rounds/epochs), one seed
python run_experiments.py --quick --seeds 0

Outputs (under results/):
  metrics_by_round_{strategy}_{model}_seed{n}.csv   per-round global-test metrics
  fusion_log_{strategy}_{model}_seed{n}.csv         every fusion decision
  loss_log_{strategy}_{model}_seed{n}.csv           per-epoch losses
  final_results.csv                                 best-val model, global test (all runs)
  predictions/{strategy}_{model}_seed{n}_{node}.csv actual vs predicted
"""
import argparse
import os
import time
import pandas as pd

from pdfl import config
from pdfl.strategies import STRATEGIES


def apply_quick_mode():
    """Shrink everything so a full sweep finishes in minutes (verification)."""
    for p in config.PHASE_CONFIGS.values():
        p["rounds"] = min(p["rounds"], 8)
    config.BOOTSTRAP_EPOCHS   = 100
    # WARMUP_EPOCHS stays 0 — do NOT reintroduce from-scratch warm-ups,
    # they deadlock the acceptance filter under strong non-IID (see README).
    config.LOCAL_ONLY_EPOCHS  = 150
    config.CENTRALIZED_EPOCHS = 150


EQUAL_CYCLE_STRATS = {"pdfl", "pdfl_uniform", "dfedavg", "dfedprox",
                      "cwt", "cwt_ewc", "cwt_robust"}


def expected_epochs(node_id):
    """Protocol epoch budget for a node under the progressive schedule:
    Phase-1 bootstrap (first node only) + EPOCHS_PER_ROUND x every
    collaborative round in which the node is active."""
    phases = config.PHASE_CONFIGS
    boot = config.BOOTSTRAP_EPOCHS if node_id in phases[1]["nodes"] else 0
    collab = sum(c["rounds"] for ph, c in phases.items()
                 if ph > 1 and node_id in c["nodes"])
    return boot + config.EPOCHS_PER_ROUND * collab


def _audit(rows):
    """Equal-cycle verification: every node of every compared method must
    execute exactly its protocol budget. Writes compute_audit.csv and aborts
    on any mismatch."""
    recs = []
    for r in rows:
        exp = expected_epochs(r["Node"]) if r["Node"] in config.DATA_PATHS else None
        recs.append({"Strategy": r["Strategy"], "Model": r["Model"],
                     "Seed": r["Seed"], "Node": r["Node"],
                     "Epochs_Run": r.get("Epochs_Run"), "Expected": exp,
                     "Grad_Steps": r.get("Grad_Steps"),
                     "Train_Calls": r.get("Train_Calls"),
                     "Match": (exp is not None and r.get("Epochs_Run") == exp)})
        if (r["Strategy"] in EQUAL_CYCLE_STRATS
                and recs[-1]["Match"] is not True):
            raise RuntimeError(f"Equal-cycle audit FAILED: {recs[-1]}")
    path = os.path.join(config.RESULTS_DIR, "tables", "compute_audit.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(recs)
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old, df]).drop_duplicates(
            ["Strategy", "Model", "Seed", "Node"], keep="last")
    df.to_csv(path, index=False)


def _merge_final(rows):
    fpath = os.path.join(config.RESULTS_DIR, "final_results.csv")
    df_new = pd.DataFrame(rows)
    if os.path.exists(fpath):
        old = pd.read_csv(fpath)
        keys = ["Strategy", "Model", "Seed", "Node"]
        df_new = pd.concat([old, df_new]).drop_duplicates(keys, keep="last")
    df_new.to_csv(fpath, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mlp", "minitab"],
                    choices=["mlp", "minitab"])
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES),
                    choices=list(STRATEGIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        apply_quick_mode()

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    pred_dir = os.path.join(config.RESULTS_DIR, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    all_final = []
    for model in args.models:
        for strat in args.strategies:
            for seed in args.seeds:
                t0 = time.time()
                print(f"\n=== {strat} | {model} | seed {seed} ===")
                out = STRATEGIES[strat](model, seed)
                stem = f"{strat}_{model}_seed{seed}"
                if out["metrics"]:
                    pd.DataFrame(out["metrics"]).to_csv(
                        os.path.join(config.RESULTS_DIR,
                                     f"metrics_by_round_{stem}.csv"), index=False)
                if out["fusion"]:
                    pd.DataFrame(out["fusion"]).to_csv(
                        os.path.join(config.RESULTS_DIR,
                                     f"fusion_log_{stem}.csv"), index=False)
                if out["loss"]:
                    pd.DataFrame(out["loss"]).to_csv(
                        os.path.join(config.RESULTS_DIR,
                                     f"loss_log_{stem}.csv"), index=False)
                if out.get("forgetting"):
                    pd.DataFrame(out["forgetting"]).to_csv(
                        os.path.join(config.RESULTS_DIR,
                                     f"forgetting_log_{stem}.csv"), index=False)
                for nid, dfp in out["predictions"].items():
                    dfp.to_csv(os.path.join(pred_dir, f"{stem}_{nid}.csv"),
                               index=False)
                all_final.extend(out["final"])
                _audit(out["final"])
                _merge_final(out["final"])
                for r in out["final"]:
                    print(f"  {r['Node']:<14} R²={r['R2']:.4f} "
                          f"RMSE={r['RMSE']:.4f}")
                print(f"  done in {time.time()-t0:.1f}s")

    fpath = os.path.join(config.RESULTS_DIR, "final_results.csv")
    df_new = pd.DataFrame(all_final)
    if os.path.exists(fpath):                      # merge, replace duplicates
        old = pd.read_csv(fpath)
        keys = ["Strategy", "Model", "Seed", "Node"]
        df_new = pd.concat([old, df_new]).drop_duplicates(keys, keep="last")
    df_new.to_csv(fpath, index=False)
    print(f"\nAll finished. Final table -> {fpath}")


if __name__ == "__main__":
    main()
