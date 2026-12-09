"""bytes_to_target.py — bytes needed to reach calibration targets.

Phase A (--run): dedicated instrumented runs on the benign mainline config
(hardened code, same data/seeds/schedule/fusion rules), logging per-round
node-averaged CALIBRATION R² (crossing detection) and test R² (verification
only). Resumable; per-cell logs in results/bytes_to_target/.

Phase B (--analyze): computes B_tau for tau in {0.80, 0.85, 0.90} under
  * first crossing  r(1) = min{r : R2_val(r) >= tau}
  * sustained       r(K) = min{r : R2_val(j) >= tau for j = r..r+K-1}, K=3
Accounting (prespecified): payload = params x 4 bytes (per architecture);
transmissions per round r: PDFL/PDFL-Uniform = |active(r)| (each node sends
once; rejected transfers still count — the bytes were sent); D-FedAvg/
D-FedProx = 2·|active(r)| for N>=3, 2 for N=2 (each node unicasts to each
distinct neighbor). Phase-1 bootstrap = 0 bytes. Unreached thresholds are
reported as Not Reached (censored), never imputed.
"""
import argparse
import json
import os
import numpy as np
import pandas as pd

from pdfl import config
from pdfl.models import build_model, count_params

BTT_DIR = os.path.join(config.RESULTS_DIR, "bytes_to_target")
TAB_DIR = os.path.join(config.RESULTS_DIR, "tables")
TAUS = [0.80, 0.85, 0.90]
K_SUSTAIN = 3
STRATS = ["pdfl", "pdfl_uniform", "dfedavg", "dfedprox"]
BYTES_PER_PARAM = 4


def run_file(strat, model, seed):
    """Per-round logs of the MAINLINE runs (equal-cycle protocol); they carry
    node-level Cal_R2 for crossing detection and R2 (test) for verification
    only. A separate instrumented directory is used only as a fallback."""
    main = os.path.join(config.RESULTS_DIR,
                        f"metrics_by_round_{strat}_{model}_seed{seed}.csv")
    if os.path.exists(main) and "Cal_R2" in pd.read_csv(main, nrows=1).columns:
        return main
    return os.path.join(BTT_DIR, f"metrics_{strat}_{model}_seed{seed}.csv")


def payload_bytes(model_name):
    return count_params(build_model(model_name)) * BYTES_PER_PARAM


def tx_per_round(strat, n_active):
    if strat in ("pdfl", "pdfl_uniform"):
        return n_active                       # each active node sends once
    return 2 if n_active == 2 else 2 * n_active  # sync ring: to each neighbor


def run_all(models, seeds):
    from pdfl.strategies import STRATEGIES
    os.makedirs(BTT_DIR, exist_ok=True)
    for model in models:
        for strat in STRATS:
            for seed in seeds:
                f = os.path.join(BTT_DIR, f"metrics_{strat}_{model}_seed{seed}.csv")
                if os.path.exists(f):
                    print(f"skip {strat} {model} seed{seed}", flush=True)
                    continue
                out = STRATEGIES[strat](model, seed)
                pd.DataFrame(out["metrics"]).to_csv(f, index=False)
                print(f"done {strat} {model} seed{seed}", flush=True)


def _series(f):
    """Cumulative-round series of (cal, test) node-averaged; round 0 = Phase-1
    bootstrap (zero bytes); rounds 1.. = collaborative rounds with n_active."""
    df = pd.read_csv(f)
    recs = []
    boot = df[df.Phase == 1]
    if len(boot):
        recs.append({"r": 0, "n_active": 0,
                     "cal": boot.Cal_R2.mean(), "test": boot.R2.mean()})
    r = 1
    for ph in sorted(df.Phase.unique()):
        if ph == 1:
            continue
        sub = df[(df.Phase == ph) & (df.Round >= 0)]
        n_active = len(config.PHASE_CONFIGS[ph]["nodes"])
        for rnd in sorted(sub.Round.unique()):
            s = sub[sub.Round == rnd]
            recs.append({"r": r, "n_active": n_active,
                         "cal": s.Cal_R2.mean(), "test": s.R2.mean()})
            r += 1
    return pd.DataFrame(recs)


def crossings(ser, strat, model):
    S = payload_bytes(model)
    ser = ser.copy()
    ser["tx"] = ser.apply(lambda x: 0 if x.r == 0 else
                          tx_per_round(strat, int(x.n_active)), axis=1)
    ser["cum_bytes"] = (ser.tx * S).cumsum()
    out = {}
    for tau in TAUS:
        ok = ser.cal >= tau
        first = ser.r[ok].min() if ok.any() else None
        sustained = None
        vals = ok.values
        for i in range(len(vals) - K_SUSTAIN + 1):
            if vals[i:i + K_SUSTAIN].all():
                sustained = int(ser.r.iloc[i]); break
        def bts(r):
            if r is None:
                return None, None, None
            row = ser[ser.r == r].iloc[0]
            return int(row.cum_bytes), int(r), float(row.test)
        b1, r1, _ = bts(first)
        bK, rK, tK = bts(sustained)
        out[tau] = {"first_bytes": b1, "first_round": r1,
                    "sust_bytes": bK, "sust_round": rK,
                    "sust_test_R2": tK}
    return out


def analyze(models, seeds):
    os.makedirs(TAB_DIR, exist_ok=True)
    # payload table
    pl = [{"Model": m, "Params": count_params(build_model(m)),
           "Payload_bytes": payload_bytes(m),
           "Payload_MB": round(payload_bytes(m) / 1e6, 4)} for m in models]
    pd.DataFrame(pl).to_csv(os.path.join(TAB_DIR, "model_payload_sizes.csv"),
                            index=False)
    raw = []
    for model in models:
        for strat in STRATS:
            for seed in seeds:
                f = run_file(strat, model, seed)
                if not os.path.exists(f):
                    continue
                cr = crossings(_series(f), strat, model)
                for tau, d in cr.items():
                    raw.append({"Model": model, "Strategy": strat,
                                "Seed": seed, "Tau": tau, **d})
    rawdf = pd.DataFrame(raw)
    rawdf.to_csv(os.path.join(TAB_DIR, "bytes_to_target_raw.csv"), index=False)

    # summary with censoring-aware aggregation
    rows = []
    for (model, strat, tau), sub in rawdf.groupby(["Model", "Strategy", "Tau"]):
        n = len(sub)
        for kind in ["first", "sust"]:
            b = sub[f"{kind}_bytes"].dropna()
            rows.append({
                "Model": model, "Strategy": strat, "Tau": tau, "Kind": kind,
                "Attained": f"{len(b)}/{n}",
                "Bytes_per_seed": ";".join(
                    "NR" if pd.isna(v) else str(int(v))
                    for v in sub[f"{kind}_bytes"]),
                "Rounds_per_seed": ";".join(
                    "NR" if pd.isna(v) else str(int(v))
                    for v in sub[f"{kind}_round"]),
                "Bytes_mean": round(b.mean()) if len(b) else None,
                "Bytes_std": round(b.std()) if len(b) > 1 else None,
                "Bytes_median": round(b.median()) if len(b) else None,
                "Sust_test_R2_mean": (round(sub.sust_test_R2.dropna().mean(), 4)
                                      if kind == "sust"
                                      and sub.sust_test_R2.notna().any()
                                      else None)})
    summ = pd.DataFrame(rows)
    # savings vs D-FedAvg (sustained, attained seeds only, same tau/model)
    sav = []
    for (model, tau), sub in summ[summ.Kind == "sust"].groupby(["Model", "Tau"]):
        ref = sub[sub.Strategy == "dfedavg"].Bytes_mean.squeeze()
        for _, r in sub.iterrows():
            s = (None if (ref is None or pd.isna(ref) or r.Bytes_mean is None
                          or pd.isna(r.Bytes_mean))
                 else round(1 - r.Bytes_mean / ref, 3))
            sav.append({"Model": model, "Tau": tau, "Strategy": r.Strategy,
                        "Saving_vs_DFedAvg": s})
    summ = summ.merge(pd.DataFrame(sav), on=["Model", "Tau", "Strategy"],
                      how="left")
    summ.to_csv(os.path.join(TAB_DIR, "bytes_to_target_summary.csv"),
                index=False)
    print(summ.to_string(index=False))
    return rawdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--models", nargs="+", default=["mlp", "minitab"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    if a.run:
        run_all(a.models, a.seeds)
    if a.analyze:
        analyze(a.models, a.seeds)
