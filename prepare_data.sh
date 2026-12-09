#!/usr/bin/env bash
# prepare_data.sh - rebuild every node split and its scaler from the files in
# this repository (the split files are already included; run this only to
# verify or to regenerate them). Deterministic.
set -e
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
# controlled dataset: four voltage-band nodes + test and calibration sets
python create_noniid_split.py
python create_global_scaler.py
# NLR field data: four and eight voltage-band nodes (10-s averages)
PDFL_DATASET=nlr python create_nrl_split.py --resample 10
PDFL_DATASET=nlr python create_global_scaler.py
PDFL_DATASET=nlr PDFL_NODES=8 python create_nrl_split.py --resample 10
PDFL_DATASET=nlr PDFL_NODES=8 python create_global_scaler.py
# NLR forecasting: day-ahead and week-ahead splits by renewable source
python create_nlr_forecast_split.py
PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_day python create_global_scaler.py
PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_week python create_global_scaler.py
echo "data prepared"
