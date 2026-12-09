# pdfl/config.py — single source of truth for every hyperparameter.
# Change values here; nothing is hard-coded anywhere else.
import os

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data_controlled")
# HPO artifacts always live in results/; experiment outputs can be redirected
# (e.g. PDFL_RESULTS_DIR=results_v3) so a new sweep never overwrites old runs.
HPO_DIR     = os.path.join(BASE_DIR, "results")
RESULTS_DIR = os.path.join(BASE_DIR, os.environ.get("PDFL_RESULTS_DIR", "results"))
WEIGHTS_DIR = os.path.join(BASE_DIR, "shared_weights")

DATA_PATHS = {
    "Electrolyzer_1": os.path.join(DATA_DIR, "Electrolyzer1_data.csv"),
    "Electrolyzer_2": os.path.join(DATA_DIR, "Electrolyzer2_data.csv"),
    "Electrolyzer_3": os.path.join(DATA_DIR, "Electrolyzer3_data.csv"),
    "Electrolyzer_4": os.path.join(DATA_DIR, "Electrolyzer4_data.csv"),
}
GLOBAL_TEST_PATH   = os.path.join(DATA_DIR, "Electrolyzer_global_test_data.csv")
GLOBAL_VAL_PATH    = os.path.join(DATA_DIR, "Electrolyzer_global_val_data.csv")
GLOBAL_SCALER_PATH = os.path.join(DATA_DIR, "global_scaler.pkl")

FEATURES = ["Oxygen Flow Rate", "Voltage", "Oxygen Pressure", "Hydrogen Pressure"]
TARGET   = "Hydrogen Flow Rate"
VOLTAGE_COL = "Voltage"      # column used to label voltage bands (calibration rows)

# ── Dataset switch ────────────────────────────────────────────────────────────
# PDFL_DATASET=controlled (default): the controlled PEM electrolysis dataset,
#   cut into four disjoint stack-voltage bands (data_controlled/).
# PDFL_DATASET=nlr: real-world 1.25-MW PEM stack data from the National
#   Laboratory of the Rockies (NLR, formerly NREL), "Public Reference Data for
#   Megawatt-Scale Hydrogen Electrolysis" (CC BY 4.0), raw files in nlr_raw/.
#   Built by create_nrl_split.py with the SAME voltage-band non-IID rule.
# Every algorithmic setting below (PDFL v3 rule, epsilon, learning rates,
# schedule, HPO architectures) is shared by both datasets; nothing is re-tuned.
DATASET = os.environ.get("PDFL_DATASET", "controlled").lower()
if DATASET in ("nrl", "nlr"):
    DATASET = "nrl"
NRL_PARTITION = os.environ.get("PDFL_NRL_PARTITION", "voltage").lower()
NRL_CLIENT_SOURCES = {                      # used by the "source" partition only
    "Electrolyzer_1": "solarPV",
    "Electrolyzer_2": "simulated_tidal",
    "Electrolyzer_3": "wind",
    "Electrolyzer_4": "historical_wind",
}
# Forecasting partitions (create_nlr_forecast_split.py): nodes = renewable
# sources, joining in order of their first operating date; each node's LAST
# operating day is held out as its forecast target day.
NLR_FORECAST_SOURCES = {
    "Electrolyzer_1": "wind",              # first operated Jun 2025
    "Electrolyzer_2": "historical_wind",   # Dec 2025
    "Electrolyzer_3": "solarPV",           # Jan 2026
    "Electrolyzer_4": "simulated_tidal",   # Feb 2026
}
# Number of nodes for the voltage partition (scalability study: 8)
N_NODES = int(os.environ.get("PDFL_NODES", "4"))
EXTRA_TESTS = {}            # name -> csv path, extra test sets (forecasting)
if DATASET == "nrl":
    if NRL_PARTITION not in ("voltage", "source", "forecast_day", "forecast_week"):
        raise ValueError("PDFL_NRL_PARTITION must be voltage|source|forecast_day|"
                         f"forecast_week, got {NRL_PARTITION!r}")
    _part_dir = NRL_PARTITION + (f"_{N_NODES}nodes" if N_NODES != 4 else "")
    NRL_RAW_DIR = os.path.join(BASE_DIR, "nlr_raw")
    DATA_DIR    = os.path.join(BASE_DIR, "data_nlr", _part_dir)
    RESULTS_DIR = os.path.join(BASE_DIR, os.environ.get("PDFL_RESULTS_DIR",
                                                        f"results_nlr_{_part_dir}"))
    WEIGHTS_DIR = os.path.join(BASE_DIR, f"shared_weights_nlr_{_part_dir}")
    _ids = [f"Electrolyzer_{k}" for k in range(1, N_NODES + 1)]
    DATA_PATHS = {nid: os.path.join(DATA_DIR, f"Electrolyzer{nid.split('_')[1]}_data.csv")
                  for nid in _ids}
    GLOBAL_TEST_PATH   = os.path.join(DATA_DIR, "Electrolyzer_global_test_data.csv")
    GLOBAL_VAL_PATH    = os.path.join(DATA_DIR, "Electrolyzer_global_val_data.csv")
    GLOBAL_SCALER_PATH = os.path.join(DATA_DIR, "global_scaler.pkl")
    # Inputs: stack voltage, current set-point, four pressures, two water
    # resistivities, two stack-process temperatures. Target: Coriolis H2 flow.
    # Excluded: columns computed from the H2 flow (efficiency, calculated
    # production rate), PSU / renewable-profile power, and near-ambient
    # balance-of-plant temperatures that track weather and contain sensor
    # glitches (see create_nrl_split.py).
    FEATURES = [
        "Voltage_V", "CurrentCmd_A",
        "PT264_Pressure", "PT307_Pressure", "PT312_Pressure", "PT604_Pressure",
        "RS209_Resistivity", "RS507_Resistivity",
        "TE218_Temp", "TE219_Temp",
    ]
    TARGET = "H2_Flow_kg_h"
    VOLTAGE_COL = "Voltage_V"
    if NRL_PARTITION.startswith("forecast"):
        # Schedule-driven forecasting: ONLY inputs known when the forecast is
        # issued (the planned current set-point trajectory and the time since
        # start-up). No live sensor reading (voltage, pressure, temperature,
        # resistivity) is used.
        FEATURES = ["CurrentCmd_A", "I_mean_1m", "I_mean_5m", "I_mean_15m",
                    "I_ramp_1m", "Run_time_min"]
        VOLTAGE_COL = "CurrentCmd_A"          # only labels calibration rows
        # test sets whose planned schedule carries a forecast error
        # (relative error level in %), built by create_nlr_forecast_split.py
        EXTRA_TESTS = {f"sched_err{e}": os.path.join(DATA_DIR, f"test_sched_err{e}.csv")
                       for e in (5, 10, 20, 30)}
elif DATASET != "controlled":
    raise ValueError(f"PDFL_DATASET must be 'controlled' or 'nlr', got {DATASET!r}")

# ── Progressive phases (ring topology E1→E2→…→E1) ────────────────────────────
PHASE_CONFIGS = {
    1: {"nodes": ["Electrolyzer_1"], "rounds": 1},
    2: {"nodes": ["Electrolyzer_1", "Electrolyzer_2"], "rounds": 20},
    3: {"nodes": ["Electrolyzer_1", "Electrolyzer_2", "Electrolyzer_3"], "rounds": 20},
    4: {"nodes": ["Electrolyzer_1", "Electrolyzer_2",
                  "Electrolyzer_3", "Electrolyzer_4"], "rounds": 20},
}

if N_NODES != 4:            # scalability study: one node joins per phase
    _all = [f"Electrolyzer_{k}" for k in range(1, N_NODES + 1)]
    PHASE_CONFIGS = {1: {"nodes": _all[:1], "rounds": 1}}
    PHASE_CONFIGS.update({p: {"nodes": _all[:p], "rounds": 20}
                          for p in range(2, N_NODES + 1)})

BOOTSTRAP_EPOCHS = 150      # Phase-1 E1 initial training
WARMUP_EPOCHS    = 0        # 0 = new nodes join untrained and inherit the ring
                            # model via the fusion rule (adopt-then-fine-tune).
                            # Long from-scratch warm-ups create region
                            # specialists that deadlock the acceptance filter
                            # under strongly non-IID data — keep this at 0.
EPOCHS_PER_ROUND = 5        # kept low to limit client drift between fusions

# ── Fusion ────────────────────────────────────────────────────────────────────
FUSION_VAL     = "global"   # what fusion decisions are evaluated on:
                            # "global": small shared calibration set (200
                            #   balanced rows, disjoint from test, removed
                            #   from the pool before node assignment) —
                            #   aligns the acceptance filter with the global
                            #   objective and removes the ~0.05 local-
                            #   specialist bias
                            # "local" : receiver's private 20% validation
                            #   split — fully private variant (ablation)
FUSION_MODE    = "verify"   # "verify": accept iff R²(fused) ≥ R²(local) − ε
                            # "peer"  : paper Algorithm 3 (accept iff
                            #           R²(peer) ≥ R²(local) − ε)
FUSION_EPSILON = 0.10       # acceptance tolerance ε. The specialist-vs-
                            # consensus validation gap plateaus at ≈0.05 on
                            # this split, so ε must sit above it; 0.02/0.05
                            # cause late-training rejection spirals (see
                            # epsilon_sensitivity.py). Paper used 0.02.
ABSTAIN_ON_REJECT = False   # (equal-cycle protocol: OFF) — when True, a node that rejects fusion also skips its local
                            # update that round — prevents rejected nodes from
                            # drifting further into region specialists and
                            # poisoning the ring (rejection death spiral)
ABSTAIN_MARGIN = 0.2        # abstain applies only to NEAR-CONSENSUS
                            # rejections (local − fused ≤ this margin), i.e.
                            # the drift-spiral regime. When the candidate is
                            # catastrophically bad (faulty/poisoned peer,
                            # margin ≫ this), the node ignores it and keeps
                            # training locally — otherwise a node downstream
                            # of a permanently faulty peer would be starved.
                            # Benign-run behavior is unchanged (all observed
                            # benign rejection margins ≈ 0.11 < 0.2).
FUSION_DELTA   = 1e-8       # stability constant δ in α

# ── Fusion rule and drift control (design study: select_v3_config.py) ────────
# SELECTED (select_v3_config.py, 4 rounds, held-out node-validation score,
# test unused): adopt-first verified transfer (ADOPT_FIRST) with closed-form
# α fallback; proximal pull toward the post-fusion model μ = 0 (MLP) / 1.0
# (MiniTab). Round-4 held-out score: MLP 0.9551, MiniTab 0.9752 vs 0.9288 /
# 0.9573 for the best averaging-based config. Line-searched α and verified blend-back were tested and
# LOST (greedy calibration decisions: α→1 copying, or discarded local
# learning); they remain available as flags for ablation.
# The closed-form inverse-error α sat at 0.50 ± 0.01 in every run (both models
# score alike on the calibration set), so "performance-aware" weighting was
# effectively uniform, and ε = 0.10 accepted fusions that LOST up to 0.1 R².
ALPHA_SEARCH = False        # weighting="r2": choose α by line search on the
                            # calibration set (α = 0 ⇒ keep local), so the
                            # fused model is never worse than local on the
                            # fusion score; False = closed-form inverse-error α
ALPHA_GRID   = [i / 10 for i in range(11)]
FUSION_SCORE = "pooled"     # score used for α search, acceptance and blend:
                            # "pooled": R² on the balanced calibration set
                            # "worst_band": 1 − max_band MSE / Var(y_cal)
                            #   (robust: penalizes forgetting any one region)
POST_TRAIN_BLEND = False    # verified local update: after local training,
                            # output λ·trained + (1−λ)·post-fusion with λ
                            # line-searched on the fusion score (λ = 1 ⇒
                            # plain training). Counters forgetting of other
                            # regions during the 5 local epochs.
BLEND_GRID   = [i / 10 for i in range(11)]
BLEND_FIXED  = None         # float λ ⇒ non-greedy fixed blend (WiSE-FT
                            # style) instead of the line search
RING_PROX_MU = {"mlp": 0.0, "minitab": 1.0}  # per model (float also accepted)
#                                  # proximal pull toward the post-fusion model during
                            # local training (PDFL/PDFL-Uniform only)
ADOPT_FIRST  = True         # adopt-first verified transfer: on a sequential
                            # ring the incoming model DESCENDS from the
                            # receiver's own (one-cycle-stale) model, so
                            # averaging the two pulls the ring back toward an
                            # ancestor and undoes ~(1−α) of the other nodes'
                            # progress. With ADOPT_FIRST the receiver adopts
                            # the incoming model iff it passes the acceptance
                            # filter (α = 1); only on rejection does it fall
                            # back to α-weighted fusion (also verified), else
                            # it keeps its local model.
BYPASS_AFTER = 3            # bypass of a persistently useless predecessor:
                            # after this many consecutive received models with
                            # calibration R2 < 0 (worse than the mean), also
                            # take the two-hop predecessor's model through the
                            # same verified transfer. 0 disables. Fixed a
                            # priori; never triggers in fault-free runs.
CYCLE_AVG = os.environ.get("PDFL_CYCLE_AVG", "select")  # "off" | "select" | "adopt"
                            # SELECTED (design study round 5, seeds 0-2,
                            # band-balanced local-validation score, test unused):
                            # "select" with a 2-cycle window, MLP 0.9580 /
                            # MiniTab 0.9760 vs 0.9551 / 0.9752 without
CYCLE_AVG_WINDOW = int(os.environ.get("PDFL_CYCLE_WINDOW", "2"))  # ring cycles averaged
                            # end-of-phase cycle averaging (see strategies)
TRACK_FORGETTING = True     # instrumentation only (never used for decisions):
                            # log every node's R² on every region's local
                            # validation split before/after each training call

# ── Optimization ──────────────────────────────────────────────────────────────
LR      = {"mlp": 1e-3, "minitab": 5e-4}   # bootstrap / local-only training
RING_LR = {"mlp": 3e-4, "minitab": 3e-4}   # collaborative rounds: reduced LR
                                           # limits forgetting of peers' regions.
                                           # Tuned on validation: 1e-4 under-
                                           # trains within the fixed schedule
                                           # (curves still rising at round 60),
                                           # 5e-4 destabilizes MiniTab; 3e-4
                                           # is the sweet spot for both models.
WEIGHT_DECAY   = 1e-5
GRAD_CLIP_NORM = 1.0
EARLY_STOP_PATIENCE = 10
FIXED_EPOCH_BUDGET  = True  # EQUAL-CYCLE PROTOCOL: every training call runs its
                            # full epoch budget in EVERY method (best-epoch
                            # weights still restored), so all methods execute
                            # identical local training cycles per node:
                            #   E1: BOOTSTRAP + 5 x 60 rounds, E2: 5 x 60,
                            #   E3: 5 x 40, E4: 5 x 20.
                            # Verified per run by run_experiments.py
                            # (results/tables/compute_audit.csv).
VAL_FRACTION   = 0.2        # last 20% of each node's local data
BATCH_SIZE = {"Electrolyzer_1": 64, "Electrolyzer_2": 32,
              "Electrolyzer_3": 32, "Electrolyzer_4": 16}
for _k in range(5, N_NODES + 1):          # scalability study (smaller nodes)
    BATCH_SIZE[f"Electrolyzer_{_k}"] = 16

# ── Baselines ─────────────────────────────────────────────────────────────────
LOCAL_ONLY_EPOCHS  = 300    # per node, no collaboration (early stopping applies)
CENTRALIZED_EPOCHS = 300    # pooled data upper bound (early stopping applies)
FEDPROX_MU         = 0.01   # FedProx proximal coefficient (method-specific)
# Server methods' collaborative-round local LR (server references only, not in
# the paper): grid {base HPO LR, 1e-3, 3e-4}, winner = highest mean calibration
# R2 of the selected checkpoint over seeds 0-2 (test unused).
SERVER_LOCAL_LR = {
    ("fedavg",  "mlp"):     1e-3,   # won by +0.0112 Cal
    ("fedavg",  "minitab"): 1e-3,   # won by +0.0053 Cal
    ("fedprox", "minitab"): 1e-3,   # won by +0.0067 Cal
    # ("fedprox", "mlp"): base HPO LR remains (incumbent won)
}
# FedAvg/FedProx are PROGRESSIVE: they follow PHASE_CONFIGS, BOOTSTRAP_EPOCHS
# and EPOCHS_PER_ROUND exactly like PDFL, so all collaborative methods share
# the same schedule, data, seeds, model architecture (Phase-1 HPO), batch
# sizes, optimizer family, early stopping and gradient clipping.

SEEDS = [0, 1, 2]           # repeat runs; report mean ± std

# ── CWT+EWC sequential baseline ───────────────────────────────────────────
# lambda chosen per model by calibration R2 only (ewc_lambda_grid.py)
EWC_LAMBDA = {"mlp": 10.0, "minitab": 1000.0}
EWC_DECAY  = 0.9          # online-EWC decay of Fisher from earlier hops
