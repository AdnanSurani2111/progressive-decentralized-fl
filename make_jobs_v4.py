"""make_jobs_v4.py — build the job list of the main study and
create the output folders. Run once; then:  bash run_jobs_v4.sh

Jobs (existing output folders are skipped, so the script is restartable)
  A  forecasting (NLR, schedule-driven): day-ahead + week-ahead, 8 methods,
     2 models, seeds 0-7
  B  seeds 3-7 for the five ring methods + Robust Sequential,
     Local-only and Centralized (seeds 0-7), controlled and NLR (voltage)
  C  scalability: NLR voltage split into 8 nodes, 6 methods, seeds 0-2
  D  faulty-node study (seeds 0-2), controlled and NLR (voltage):
       default fault (noise 1x at E3): PDFL, PDFL without bypass,
         PDFL-Uniform, Robust Sequential (Vanilla Sequential, D-FedAvg and
         D-FedProx under the default fault: run_paper_seeds_0_2.sh)
       noise 0.1x, noise 3x, sign flip, stale model (E3) and noise 1x at E2:
         PDFL, PDFL without bypass, Vanilla Sequential, Robust Sequential,
         D-FedAvg, D-FedProx
     plus the default fault on the day-ahead forecasting split
Every job uses 2 CPU threads (as all earlier runs).
"""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
MODELS = ["minitab", "mlp"]                    # MiniTab first (longer)
ORIG = ["pdfl", "pdfl_uniform", "cwt", "dfedavg", "dfedprox"]
ENV = {"controlled": "",
       "nlr": "PDFL_DATASET=nlr ",
       "fday": "PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_day ",
       "fweek": "PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_week ",
       "n8": "PDFL_DATASET=nlr PDFL_NODES=8 "}
RES = {"controlled": "results_v3", "nlr": "results_nlr_voltage",
       "fday": "results_nlr_forecast_day", "fweek": "results_nlr_forecast_week",
       "n8": "results_nlr_voltage_8nodes"}
jobs = []


def run(ds, m, s, seed):
    tag = f"{m}_{s}_s{seed}"
    out = f"{RES[ds]}/runs/{tag}"
    if os.path.isdir(out):                   # finished or still running
        return
    jobs.append(f"{ENV[ds]}PDFL_RESULTS_DIR={out} python run_experiments.py "
                f"--models {m} --strategies {s} --seeds {seed} "
                f"> {RES[ds]}/runs/{tag}.log 2>&1")


def stress(ds, m, s, seed, extra=""):
    name = extra.replace("--", "").replace(" ", "") or "default"
    log = f"{RES[ds]}/stress_logs/{m}_{s}_{name}_s{seed}.log"
    jobs.append(f"{ENV[ds]}PDFL_RESULTS_DIR={RES[ds]} python stress_v3.py --model {m} "
                f"--strategy {s} --seeds {seed} {extra} > {log} 2>&1")


# A forecasting
for ds in ("fday", "fweek"):
    for m in MODELS:
        for s in ORIG + ["cwt_robust", "local", "central"]:
            for seed in range(8):
                run(ds, m, s, seed)
# B confirmation seeds + new reference rows
for ds in ("controlled", "nlr"):
    for m in MODELS:
        for s in ORIG:                       # PDFL variants: all seeds with the
            for seed in (range(8) if s.startswith("pdfl") else range(3, 8)):
                run(ds, m, s, seed)         # final design (cycle averaging)
        for s in ("cwt_robust", "local", "central"):
            for seed in range(8):
                run(ds, m, s, seed)
# C scalability
for m in MODELS:
    for s in ORIG[:1] + ORIG[1:] + ["cwt_robust"]:
        for seed in range(3):
            run("n8", m, s, seed)
# D faulty-node study
SETTINGS = ["--fault noise --scale 0.1", "--fault noise --scale 3",
            "--fault signflip", "--fault stale", "--bad Electrolyzer_2"]
for ds in ("controlled", "nlr"):
    for m in MODELS:
        for s in ("pdfl", "pdfl_nobypass", "pdfl_uniform", "cwt_robust"):
            for seed in range(3):
                stress(ds, m, s, seed)
        for extra in SETTINGS:
            for s in ("pdfl", "pdfl_nobypass", "cwt", "cwt_robust", "dfedavg", "dfedprox"):
                for seed in range(3):
                    stress(ds, m, s, seed, extra)
for m in MODELS:
    for s in ("pdfl", "pdfl_nobypass", "cwt", "cwt_robust", "dfedavg", "dfedprox"):
        for seed in range(3):
            stress("fday", m, s, seed)

# output folders
for ds, r in RES.items():
    os.makedirs(f"{r}/runs", exist_ok=True)
    os.makedirs(f"{r}/stress_logs", exist_ok=True)


with open("jobs_v4.txt", "w") as f:
    f.write("\n".join(jobs) + "\n")
print(len(jobs), "jobs written to jobs_v4.txt")
