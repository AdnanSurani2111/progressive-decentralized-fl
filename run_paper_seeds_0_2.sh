#!/usr/bin/env bash
# run_paper_seeds_0_2.sh - seeds 0-2 of Vanilla Sequential (cwt), D-FedAvg and
# D-FedProx on the two estimation settings, and their runs under the default
# fault (noise 1x at E3). All other runs (every PDFL variant, seeds 3-7,
# references, forecasting, eight-node ring, other faults) are in jobs_v4.txt
# (python make_jobs_v4.py && bash run_jobs_v4.sh).
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8
for ds in controlled nlr; do
  if [ "$ds" = nlr ]; then export PDFL_DATASET=nlr; R=results_nlr_voltage; else unset PDFL_DATASET; R=results_v3; fi
  mkdir -p $R/runs $R/stress
  for m in mlp minitab; do for s in cwt dfedavg dfedprox; do
    ( PDFL_RESULTS_DIR=$R/runs/${m}_${s} python run_experiments.py --models $m \
        --strategies $s --seeds 0 1 2 > $R/runs/${m}_${s}.log 2>&1 ) &
    ( PDFL_RESULTS_DIR=$R python stress_v3.py --model $m --strategy $s \
        > $R/stress_${m}_${s}.log 2>&1 ) &
  done; done
  wait
done
echo "seeds 0-2 runs finished"
