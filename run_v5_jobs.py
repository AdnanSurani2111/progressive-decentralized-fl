"""run_v5_jobs.py - run every job of extra_studies_v5.py in parallel (restartable).

    python run_v5_jobs.py --workers 13
Jobs whose output already exists are skipped; a failed job is retried twice.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=13)
args = ap.parse_args()

ABL = ["full", "no_verify", "fixed_blend", "uniform", "no_fallback", "no_blend_check",
       "no_bypass", "no_cycleavg", "scratch"]
ORDERS = ["o4321", "o2413", "o3142"]
ORDER_METHODS = ["pdfl", "pdfl_scratch", "cwt", "dfedavg"]
ORDER_FAULT_METHODS = ["pdfl", "cwt", "cwt_robust", "dfedavg"]
SENS_BOTH = ["cal25", "cal50", "cal100", "cal50band1", "cal_local",
             "eps0.02", "eps0.05", "eps0.2"]
SENS_FAULT = ["K1", "K5"]

COST = {("nlr", "minitab"): 20, ("controlled", "minitab"): 5,
        ("nlr", "mlp"): 4, ("controlled", "mlp"): 1}
jobs = []
for ds in ["controlled", "nlr"]:
    for model in ["minitab", "mlp"]:
        for seed in [0, 1, 2]:
            for v in ABL:
                for c in ["clean", "fault"]:
                    jobs.append((ds, "abl", v, c, model, seed))
            for o in ORDERS:
                for m in ORDER_METHODS:
                    jobs.append((ds, "order", f"{m}@{o}", "clean", model, seed))
            jobs.append((ds, "order", "pdfl_scratch@o1234", "clean", model, seed))
            # default order for the baselines (PDFL at o1234 = abl "full")
            for m in ["cwt", "dfedavg"]:
                jobs.append((ds, "order", f"{m}@o1234", "clean", model, seed))
            # faulty Electrolyzer_3 under every joining order
            for o in ["o1234"] + ORDERS:
                for m in ORDER_FAULT_METHODS:
                    if not (o == "o1234" and m == "pdfl"):
                        jobs.append((ds, "order", f"{m}@{o}", "fault", model, seed))
            for v in SENS_BOTH:
                for c in ["clean", "fault"]:
                    jobs.append((ds, "sens", v, c, model, seed))
            for v in SENS_FAULT:
                jobs.append((ds, "sens", v, "fault", model, seed))
jobs.sort(key=lambda j: -COST[(j[0], j[4])])     # longest first


def out_path(j):
    ds, st, v, c, m, s = j
    return os.path.join(HERE, "results_v5", ds, st, f"{v}__{c}__{m}__s{s}_final.csv")


LOG = os.path.join(HERE, "results_v5", "jobs.log")
os.makedirs(os.path.dirname(LOG), exist_ok=True)


def run(j):
    if os.path.exists(out_path(j)):
        return "skip"
    ds, st, v, c, m, s = j
    env = dict(os.environ, PDFL_DATASET=ds, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONWARNINGS="ignore")
    cmd = [sys.executable, os.path.join(HERE, "extra_studies_v5.py"), "--study", st,
           "--variant", v, "--cond", c, "--model", m, "--seed", str(s)]
    for attempt in range(3):
        t0 = time.time()
        p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        ok = p.returncode == 0 and os.path.exists(out_path(j))
        with open(LOG, "a", encoding="utf-8") as fh:
            last = (p.stdout.strip().splitlines() or [""])[-1]
            err = "" if ok else (p.stderr.strip().splitlines() or [""])[-1]
            fh.write(f"{time.strftime('%H:%M:%S')} {'OK' if ok else 'FAIL'} "
                     f"{time.time() - t0:7.0f}s {' '.join(map(str, j))} | {last} {err}\n")
        if ok:
            return "ok"
    return "fail"


print(len(jobs), "jobs", flush=True)
with ThreadPoolExecutor(args.workers) as ex:
    res = list(ex.map(run, jobs))
print({k: res.count(k) for k in set(res)}, flush=True)
