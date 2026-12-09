"""merge_v3.py — collect the per-job sweep folders results_v3/runs/<model>_<strategy>/
into results_v3/ (per-run CSVs copied, final_results.csv and
tables/compute_audit.csv concatenated). Jobs write to separate folders so
parallel runs never race on the shared CSVs."""
import glob, os, shutil
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
_NLR = os.environ.get("PDFL_DATASET", "").lower() in ("nlr", "nrl")
R3 = os.path.join(BASE, os.environ.get("PDFL_RESULTS_DIR",
                  "results_nlr_voltage" if _NLR else "results_v3"))
finals, audits = [], []
for d in sorted(glob.glob(os.path.join(R3, "runs", "*"))):
    if not os.path.isdir(d):
        continue
    for f in glob.glob(os.path.join(d, "*_seed*.csv")):
        shutil.copy(f, R3)
    pred = os.path.join(d, "predictions")
    if os.path.isdir(pred):
        os.makedirs(os.path.join(R3, "predictions"), exist_ok=True)
        for f in glob.glob(os.path.join(pred, "*.csv")):
            shutil.copy(f, os.path.join(R3, "predictions"))
    if os.path.exists(os.path.join(d, "final_results.csv")):
        finals.append(pd.read_csv(os.path.join(d, "final_results.csv")))
    a = os.path.join(d, "tables", "compute_audit.csv")
    if os.path.exists(a):
        audits.append(pd.read_csv(a))
keys = ["Strategy", "Model", "Seed", "Node"]
fin = pd.concat(finals).drop_duplicates(keys, keep="last")
fin.to_csv(os.path.join(R3, "final_results.csv"), index=False)
os.makedirs(os.path.join(R3, "tables"), exist_ok=True)
aud = pd.concat(audits).drop_duplicates(keys, keep="last")
aud.to_csv(os.path.join(R3, "tables", "compute_audit.csv"), index=False)
print(fin.groupby(["Model", "Strategy"]).Seed.nunique())
print("equal-cycle audit all match:", bool(aud.Match.all()))
