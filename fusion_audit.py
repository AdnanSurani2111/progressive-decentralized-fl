"""fusion_audit.py — verify that weight sharing/fusion behaves as a genuine merge.

For every fusion decision of PDFL and PDFL-Uniform (both models, all seeds):
  * Event counts: init (never-trained node initialised from peer), fusion
    (accepted blend), reject (filter refused the blend), init_skip.
  * Degeneracy checks on accepted fusions of TRAINED nodes:
      - alpha must lie strictly inside (0, 1)           -> no wholesale copy
      - no fusion with alpha <= 0.01 or >= 0.99
      - no self-fusion (Sender == Receiver)
      - init events only at a node's first appearance in the ring
  * Negative-R² decisions: how they were resolved (blend / reject / init).
Writes results/tables/fusion_audit_summary.csv, fusion_audit_checks.csv and
results/plots/fusion_alpha_distribution.png. Exits non-zero on any failure.
"""
import glob
import os
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pdfl import config

TAB = os.path.join(config.RESULTS_DIR, "tables")
PLT = os.path.join(config.RESULTS_DIR, "plots")
os.makedirs(TAB, exist_ok=True); os.makedirs(PLT, exist_ok=True)

frames = []
for f in sorted(glob.glob(os.path.join(config.RESULTS_DIR,
                                       "fusion_log_pdfl*_seed*.csv"))):
    name = os.path.basename(f)[len("fusion_log_"):-4]
    strat = "pdfl_uniform" if name.startswith("pdfl_uniform") else "pdfl"
    model = "minitab" if "_minitab_" in name else "mlp"
    seed = int(name.rsplit("seed", 1)[1])
    frames.append(pd.read_csv(f).assign(Strategy=strat, Model=model,
                                        Seed=seed))
d = pd.concat(frames, ignore_index=True)

summary = (d.groupby(["Strategy", "Model", "Event"]).size()
             .unstack(fill_value=0).reset_index())
fus = d[d.Event == "fusion"]
a = fus.groupby(["Strategy", "Model"]).Alpha.agg(
    ["count", "min", "mean", "max"]).round(4).reset_index()
summary = summary.merge(a, on=["Strategy", "Model"], how="left")
summary.to_csv(os.path.join(TAB, "fusion_audit_summary.csv"), index=False)
print(summary.to_string(index=False))

first_seen = (d.groupby(["Strategy", "Model", "Seed", "Receiver"])
                .apply(lambda g: (g.Phase.min(), g[g.Phase == g.Phase.min()]
                                  .Round.min()), include_groups=False))
init_rows = d[d.Event == "init"]
init_ok = all((r.Phase, r.Round) == first_seen[(r.Strategy, r.Model, r.Seed,
                                                r.Receiver)]
              for r in init_rows.itertuples())
neg = d[(d.Local_Val_R2 < 0) | (d.Peer_Val_R2 < 0)]
checks = pd.DataFrame([
    {"Check": "accepted fusions with alpha strictly in (0,1)",
     "Value": f"{((fus.Alpha > 0) & (fus.Alpha < 1)).sum()}/{len(fus)}",
     "Pass": bool(((fus.Alpha > 0) & (fus.Alpha < 1)).all())},
    {"Check": "PDFL fusions with alpha <= 0.01 or >= 0.99 (near-copies)",
     "Value": int(((fus.Strategy == "pdfl")
                   & ((fus.Alpha <= 0.01) | (fus.Alpha >= 0.99))).sum()),
     "Pass": not bool(((fus.Strategy == "pdfl")
                       & ((fus.Alpha <= 0.01) | (fus.Alpha >= 0.99))).any())},
    {"Check": "self-fusions (Sender == Receiver)",
     "Value": int((d.Sender == d.Receiver).sum()),
     "Pass": not bool((d.Sender == d.Receiver).any())},
    {"Check": "init events only at a node's first ring appearance",
     "Value": f"{len(init_rows)} init events",
     "Pass": bool(init_ok)},
    {"Check": "trained nodes replaced wholesale (alpha=1 outside init)",
     "Value": int(((d.Event != "init") & (d.Alpha == 1.0)).sum()),
     "Pass": not bool(((d.Event != "init") & (d.Alpha == 1.0)).any())},
    {"Check": "accepted fusions violating R2(fused) >= R2(local) - eps",
     "Value": int((fus.Fused_Val_R2 < fus.Local_Val_R2
                   - config.FUSION_EPSILON - 1e-9).sum()),
     "Pass": not bool((fus.Fused_Val_R2 < fus.Local_Val_R2
                       - config.FUSION_EPSILON - 1e-9).any())},
    {"Check": "decisions with a negative R2 -> resolution",
     "Value": "; ".join(f"{k}={v}" for k, v in neg.Event.value_counts()
                        .items()),
     "Pass": True},
])
checks.to_csv(os.path.join(TAB, "fusion_audit_checks.csv"), index=False)
print("\n" + checks.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, model in zip(axes, ["minitab", "mlp"]):
    x = fus[(fus.Strategy == "pdfl") & (fus.Model == model)]
    ax.hist(x.Alpha, bins=40, range=(0, 1), color="#1f77b4", alpha=.85)
    ax.axvline(0.5, color="k", ls=":", lw=.8)
    ax.set_title(f"PDFL {model.upper()} — {len(x)} accepted fusions "
                 f"(α ∈ [{x.Alpha.min():.2f}, {x.Alpha.max():.2f}])",
                 fontsize=10)
    ax.set_xlabel("α (weight of incoming peer model)")
axes[0].set_ylabel("count")
fig.suptitle("Fusion weights are genuine blends — no wholesale copies "
             "(α never 0 or 1 for trained nodes)")
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(PLT, "fusion_alpha_distribution.png"), dpi=150)

if not checks.Pass.all():
    print("FUSION AUDIT FAILED"); sys.exit(1)
print("\nFUSION AUDIT PASSED")
