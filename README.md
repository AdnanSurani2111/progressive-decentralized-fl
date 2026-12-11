# PDFL: progressive decentralized federated learning with verification-weighted ring fusion

Code and run outputs (metrics, logs, fusion-weight logs and summary tables) for the article

> M. A. Ejaz, S. S. A. Naqvi, M. A. Khan, M. Faseeh, Q. W. Ahmad, D.-H. Kim,
> *Progressive decentralized federated learning with verification-weighted ring fusion
> for hydrogen production prediction in staged electrolyzer networks*,
> submitted to Knowledge-Based Systems.

PDFL lets the nodes of a network that grows in stages learn one model without a
server and without sharing raw data. Nodes join a directed ring in deployment
order. In every round a node receives one model from its predecessor, scores it and
its own model on a small shared calibration set `C`, and fuses them as

```
W_loc <- alpha * W_peer + beta * W_loc,    beta = 1 - alpha

alpha = 1                              if R2_peer >= R2_loc - eps          (full weight)
alpha = e_loc / (e_loc + e_peer)       else, if the blend passes the check (inverse-error weight)
alpha = 0                              otherwise                           (zero weight)
with e = 1 - R2 on C and eps = 0.10
```

A node whose predecessor sends `K = 3` useless models in a row (`R2 < 0` on `C`) also
fetches the model from two hops back, and at the end of each phase the ring offers
every node the average of the models sent in the last two cycles. The case study is
hydrogen production prediction in PEM electrolyzer networks (a controlled dataset and
field data from a 1.25-MW stack), including day-ahead and week-ahead forecasting.

## Repository layout

```
PDFL/
├── pdfl/                         the method and the baselines (importable package)
│   ├── config.py                 every hyperparameter and path (single source of truth)
│   ├── models.py                 MLP and MiniTab Transformer
│   ├── node.py                   electrolyzer node: data, local training, evaluation
│   ├── fusion.py                 verification check and alpha/beta weighted fusion
│   └── strategies.py             PDFL and all compared methods (see table below)
│
├── data_controlled/              place the controlled dataset here (not included, see its README)
├── nlr_raw/                      place the public NLR field data here (not included, see its README)
├── data_nlr/                     NLR node splits, built by prepare_data.sh
├── results/                      Phase-1 hyperparameter search (hpo_best_*.json, trials)
│
├── results_v3/                   controlled estimation: every run, fault test and design-study run
├── results_nlr_voltage/          NLR estimation (4 nodes)
├── results_nlr_voltage_8nodes/   NLR estimation (8-node ring)
├── results_nlr_forecast_day/     NLR day-ahead forecasting
├── results_nlr_forecast_week/    NLR week-ahead forecasting
├── results_v5/                   component ablation, joining order and sensitivity runs (both datasets)
├── results_v4_tables/            all summary tables used in the article (CSV, XLSX)
│
├── paper_figures/                figure scripts; figs/ = result figures, kbs/ = figures of the article
│
├── prepare_data.sh               build every node split and scaler from the data folders
├── hpo.py                        Phase-1 hyperparameter search on E1 only (Optuna)
├── run_experiments.py            run one or more methods, models and seeds
├── stress_v3.py                  faulty-node test for one method
├── run_paper_seeds_0_2.sh        seeds 0-2 of the three non-PDFL ring baselines
├── make_jobs_v4.py, jobs_v4.txt  main study, fault tests and design study (940 jobs in total)
├── run_jobs_v4.sh                run jobs_v4.txt, 16 in parallel, restartable
├── extra_studies_v5.py           one ablation, joining-order or sensitivity run
├── run_v5_jobs.py                run all 792 of these runs in parallel, restartable
└── *.py                          analysis and export scripts (see "Where each result comes from")
```

`results_v3`, `results_v4_tables`, `stress_v3.py`, `make_jobs_v4.py` and similar names are
internal folder and file names; they all belong to the single PDFL design described above.

## Installation

```bash
git clone <this repository>
cd PDFL
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Everything runs on a CPU. Every run of the article used two CPU threads
(`OMP_NUM_THREADS=2`); other thread counts change floating-point results slightly.

## Settings

The dataset is chosen with environment variables; results go to `PDFL_RESULTS_DIR`.

| Setting | Environment | Node data | Results |
|---|---|---|---|
| Controlled estimation (4 inputs) | (none) | `data_controlled/` | `results_v3/` |
| NLR estimation (10 inputs) | `PDFL_DATASET=nlr` | `data_nlr/voltage/` | `results_nlr_voltage/` |
| NLR estimation, 8-node ring | `PDFL_DATASET=nlr PDFL_NODES=8` | `data_nlr/voltage_8nodes/` | `results_nlr_voltage_8nodes/` |
| NLR day-ahead forecasting | `PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_day` | `data_nlr/forecast_day/` | `results_nlr_forecast_day/` |
| NLR week-ahead forecasting | `PDFL_DATASET=nlr PDFL_NRL_PARTITION=forecast_week` | `data_nlr/forecast_week/` | `results_nlr_forecast_week/` |

## Methods

| Tag | Method in the article | Weight on the received model |
|---|---|---|
| `pdfl` | **PDFL** (proposed) | 1, inverse-error, or 0 from the check on `C`; bypass; cycle averaging |
| `pdfl_uniform` | PDFL-Uniform | as PDFL, but the fallback weight is 0.5 |
| `pdfl_nobypass` (fault tests) | PDFL without bypass | as PDFL, bypass disabled |
| `cwt` | Vanilla Sequential | always 1 (copy) |
| `cwt_robust` | Robust Sequential | 1 or 0 from a check on the node's own validation split |
| `dfedavg` | D-FedAvg | Metropolis mixing with ring neighbours (1/3, or 1/2 with two nodes) |
| `dfedprox` | D-FedProx | D-FedAvg with a proximal term (mu = 0.01) |
| `local` | Local only | no collaboration (reference) |
| `central` | Centralized | pooled data (reference; violates privacy) |

`pdfl_peercheck`, `pdfl_nofilter`, `cwt_ewc`, `fedavg` and `fedprox` are further options
kept in the code; they are not reported in the article.

## Ablation, joining order and sensitivity

`extra_studies_v5.py` changes one part of PDFL at a time, in a clean ring and with
Gaussian noise of scale 1 on every model sent by Electrolyzer_3. All other settings stay
as selected in the design study, and these runs were only reported, never used to choose
a setting.

| Study | Variants |
|---|---|
| `abl` (component ablation) | `full`, `no_verify` (copy every model), `fixed_blend` (alpha = 0.5 always), `uniform` (fallback weight 0.5), `no_fallback` (alpha = 0 when the check fails), `no_blend_check`, `no_bypass`, `no_cycleavg`, `scratch` (a joining node first trains alone from random weights) |
| `order` (joining order) | `<method>@<order>` with method `pdfl`, `pdfl_scratch`, `cwt`, `cwt_robust`, `dfedavg` and order `o1234`, `o4321`, `o2413`, `o3142` |
| `sens` (sensitivity) | calibration set `cal100`, `cal50`, `cal25`, `cal50band1` (one band only), `cal_local` (own validation split); tolerance `eps0.02`, `eps0.05`, `eps0.2`; bypass threshold `K1`, `K5` |

The switches behind these variants are arguments of `run_pdfl` in `pdfl/strategies.py`
(`adopt_all`, `fallback`, `verify_blend`, `join_init`) and of `fuse` in `pdfl/fusion.py`;
their defaults give PDFL as described above.

```bash
PDFL_DATASET=controlled python extra_studies_v5.py --study abl --variant no_bypass \
    --cond fault --model mlp --seed 0
```

## Quick start

```bash
# one PDFL run on the controlled data (MiniTab Transformer, seed 0)
OMP_NUM_THREADS=2 PDFL_RESULTS_DIR=results_demo python run_experiments.py \
    --models minitab --strategies pdfl --seeds 0

# the same with a faulty node (Gaussian noise of scale 1 at E3)
OMP_NUM_THREADS=2 PDFL_RESULTS_DIR=results_demo python stress_v3.py \
    --model minitab --strategy pdfl --seeds 0 --fault noise --scale 1.0

# add --quick to run_experiments.py for a short smoke test
```

## Reproducing the article

The data are not included (see Data below). The per-run metrics, logs and fusion-weight
logs are, so the tables, numbers and most figures can be rebuilt without data or training
(step 3); figures that plot measured values (prediction scatter plots, node
distributions, forecast day profiles) need the data and a rerun. Steps 1 and 2 need the
data.

**1. Data and hyperparameters**
```bash
bash prepare_data.sh
python hpo.py --model mlp --trials 15
python hpo.py --model minitab --trials 15
```

**2. Experiments (optional; about 1,730 jobs)**
```bash
bash run_paper_seeds_0_2.sh                  # seeds 0-2 of cwt, dfedavg, dfedprox (+ default fault)
python make_jobs_v4.py && bash run_jobs_v4.sh  # main study and fault tests; skips finished runs
python select_v3_config.py --model mlp --config C   # design study (one call per candidate config)
python run_v5_jobs.py --workers 13           # ablation, joining order, sensitivity (792 runs)
```

**3. Tables, numbers and figures**
```bash
python analyze_v4.py                 # main, paired, forecasting, schedule-error, fault tables
python paper_numbers_v3.py && PDFL_DATASET=nlr python paper_numbers_v3.py   # phase-wise, bytes, forgetting
python export_fusion_alpha_beta.py   # alpha and beta of every transfer
python verify_fusion_rule.py         # check every logged transfer against the rule
python export_nodewise_weights.py    # weights averaged per receiving node
python export_fault_alpha.py         # weights given to a faulty node's models
python phase1_epochwise.py && PDFL_DATASET=nlr python phase1_epochwise.py
python export_roundwise_excel.py && python export_phase_convergence.py
python timing_v4.py && PDFL_DATASET=nlr python timing_v4.py   # on an idle machine
python analyze_v5.py && python make_v5_tex.py   # ablation, joining-order and sensitivity tables
cd paper_figures && python make_results_figures.py && python make_nlr_figures.py \
    && python make_v4_figures.py && python make_roundwise_figures.py
cd kbs && python draw_kbs_diagrams.py && python plot_fault_alpha.py \
    && python plot_accuracy.py && python plot_phases.py
```

`fault_fusion_log.py` reruns one faulty-node PDFL case with the full fusion log and
checks that the final accuracies equal the stored ones; all 72 cases (2 datasets x 6
faults x 2 models x 3 seeds) were rerun this way. Example:
```bash
OMP_NUM_THREADS=2 PDFL_RESULTS_DIR=results_v3 python fault_fusion_log.py \
    --model minitab --seed 0 --fault signflip
```

## Where each result comes from

| Article item | Script | Output |
|---|---|---|
| Schematic figures (Figs. 1, 3-6) | `paper_figures/kbs/draw_kbs_diagrams.py` | `paper_figures/kbs/figs/` |
| Node splits (Table 4) | `create_noniid_split.py`, `create_nrl_split.py` | `data_controlled/`, `data_nlr/` (needs the data) |
| Records held per phase (Fig. 7) | `paper_figures/kbs/plot_phases.py` | `paper_figures/kbs/figs/fig_phase_data.pdf` |
| Main results (Table 5, Fig. 8) | `analyze_v4.py`; `paper_figures/kbs/plot_accuracy.py` | `results_v4_tables/main_all_datasets.csv`, `paper_figures/kbs/figs/fig_accuracy.pdf` |
| Paired Wilcoxon tests (Table 6) | `analyze_v4.py` | `results_v4_tables/paired_tests.csv` |
| Phase-wise results (Tables 7-8, Fig. 9) | `paper_numbers_v3.py`; `paper_figures/kbs/plot_phases.py` | `results_*/tables/paper_phasewise.csv`, `paper_figures/kbs/figs/fig_phasewise.pdf` |
| Round-wise learning (Fig. 10) | `paper_figures/make_results_figures.py` | `paper_figures/figs/fig_convergence.pdf` |
| Design study (Table 9) | `select_v3_config.py` | `results_v3/selection*/` |
| Fusion weights and rule check | `export_fusion_alpha_beta.py`, `verify_fusion_rule.py`, `export_nodewise_weights.py` | `results_v4_tables/fusion_*.csv`, `nodewise_weights*` |
| Faulty-node tests (Table 10) | `stress_v3.py`, `analyze_v4.py` | `results_v4_tables/stress_all.csv` |
| Weights given to faulty models (Fig. 11) | `fault_fusion_log.py`, `export_fault_alpha.py`, `paper_figures/kbs/plot_fault_alpha.py` | `results_v4_tables/fault_alpha_beta_summary.csv` |
| Component ablation (Table 11) | `extra_studies_v5.py`, `analyze_v5.py`, `make_v5_tex.py` | `results_v5/*/abl/`, `results_v4_tables/v5_abl.csv`, `v5_ablation_events.csv` |
| Joining order and start of a joining node (Table 12) | `extra_studies_v5.py`, `analyze_v5.py`, `make_v5_tex.py` | `results_v5/*/order/`, `results_v4_tables/v5_order.csv`, `v5_newcomer.csv` |
| Calibration set and hyperparameters (Table 13) | `extra_studies_v5.py`, `analyze_v5.py`, `make_v5_tex.py` | `results_v5/*/sens/`, `results_v4_tables/v5_sens.csv` |
| Forgetting and communication (Table 14) | `paper_numbers_v3.py`, `bytes_to_target.py` | `results_*/tables/` |
| Eight-node ring (Fig. 12) | `paper_figures/kbs/plot_accuracy.py` | `paper_figures/kbs/figs/fig_scal8.pdf` |
| Forecasting (Table 15) | `analyze_v4.py` | `results_v4_tables/forecast_*.csv` |
| Schedule error (Fig. 13) | `analyze_v4.py`, `paper_figures/make_v4_figures.py` | `paper_figures/figs/fig_forecast_sched_err.pdf` |
| Cost of the check | `timing_v4.py` | `results_v4_tables/timing_*.csv` |
| Model size comparison | `arch_compare.py` | printed |
| Supplementary tables and figures | `analyze_v4.py`, `phasewise_selected.py`, `pred_figure.py`, `paper_figures/*.py` | `results_*/tables/`, `paper_figures/figs/` |

## Protocol

- Hyperparameters are chosen once, on E1's data in Phase 1; the same settings are used
  for every method and both datasets.
- Design choices (transfer rule, proximal coefficient, cycle-averaging window) were made
  with seeds 0-2 on a band-balanced score over the nodes' validation splits. Neither the
  calibration set nor the test set entered that score; seeds 3-7 were held out.
- The test set is never used for training, model selection or any decision of a method.
- Every method runs the same number of local epochs, gradient steps and training calls
  per node; each run checks this and fails otherwise.

## Data

No dataset is distributed with this repository.

- Controlled dataset: available from the authors on reasonable request; the expected
  files and columns are listed in `data_controlled/README.md`.
- NLR field data: public, National Laboratory of the Rockies, *Public Reference Data for
  Megawatt-Scale Hydrogen Electrolysis*, CC BY 4.0, DOI 10.7799/3007835. Download it and
  place the files as described in `nlr_raw/README.md`, then run `bash prepare_data.sh`.

## Citation

See `CITATION.cff`. The full reference will be added when the article is published.

## License

MIT License, see `LICENSE`. The NLR data keep their own licence (CC BY 4.0).
