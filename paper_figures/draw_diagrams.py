"""Redrawn schematic figures for the PDFL manuscript (vector PDF output).

fig_fusion_workflow.pdf  - per-node ring round (verification-based weighting)
fig_data_pipeline.pdf    - leak-free data preparation and non-IID partition
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
NODE = {"E1": "#2a6f97", "E2": "#2a9d8f", "E3": "#e07a5f", "E4": "#8e6bb5"}


def box(ax, x, y, w, h, text, fc="#ffffff", ec="#33415c", fs=8.5,
        style="round,pad=0.02,rounding_size=0.08", bold=False, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec,
                                lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None, color="#33415c", off=(0.06, 0),
          rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, color=color, lw=1.1,
                                 connectionstyle=f"arc3,rad={rad}",
                                 linestyle=ls))
    if text:
        ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], text,
                fontsize=7.5, color=color, ha="left", va="center")


# ── 1. Fusion workflow (verification-based weighting) ──────────────────────
from matplotlib.patches import Polygon


def diamond(ax, cx, cy, w, h, text, fs=8):
    ax.add_patch(Polygon([[cx, cy + h], [cx + w, cy], [cx, cy - h], [cx - w, cy]],
                         closed=True, fc="#fff4d6", ec="#33415c", lw=1.1))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)


fig, ax = plt.subplots(figsize=(8.4, 7.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 9.4); ax.axis("off")
box(ax, 0.2, 8.4, 2.7, 0.8, "Weights $W_{\\mathrm{peer}}$ received\nfrom ring predecessor", fc="#e8eef7")
box(ax, 3.55, 8.4, 3.0, 0.8, "Score both models on the shared\ncalibration set: $R^2_{\\mathrm{loc}},\\ R^2_{\\mathrm{peer}}$", fc="#e8eef7")
arrow(ax, 2.9, 8.8, 3.55, 8.8)
diamond(ax, 5.05, 7.3, 1.25, 0.55, "Has this node\nalready trained?")
arrow(ax, 5.05, 8.4, 5.05, 7.85)
box(ax, 7.25, 6.9, 2.6, 0.8, "Initialise: $W_{\\mathrm{loc}} \\leftarrow W_{\\mathrm{peer}}$\n(if $R^2_{\\mathrm{peer}} > R^2_{\\mathrm{loc}}$)", fc="#eaf4ea")
arrow(ax, 6.3, 7.3, 7.25, 7.3, "no", off=(-0.35, 0.17))
diamond(ax, 5.05, 5.75, 1.55, 0.55, "$R^2_{\\mathrm{peer}} \\geq R^2_{\\mathrm{loc}} - \\varepsilon$ ?", fs=8.5)
arrow(ax, 5.05, 6.75, 5.05, 6.3, "yes", off=(0.08, 0.02))
box(ax, 7.25, 5.35, 2.6, 0.8, "Full weight: $W_{\\mathrm{loc}} \\leftarrow W_{\\mathrm{peer}}$\n(verified model)", fc="#eaf4ea")
arrow(ax, 6.6, 5.75, 7.25, 5.75, "yes", off=(-0.35, 0.17))
box(ax, 3.3, 3.75, 3.5, 1.0,
    "Fallback: inverse-error weight\n$\\alpha = e_{\\mathrm{loc}} / (e_{\\mathrm{loc}} + e_{\\mathrm{peer}})$, $e = 1 - R^2$\n"
    "$W_f = \\alpha W_{\\mathrm{peer}} + (1-\\alpha) W_{\\mathrm{loc}}$", fc="#ffffff")
arrow(ax, 5.05, 5.2, 5.05, 4.75, "no", off=(0.08, 0.02))
diamond(ax, 5.05, 2.75, 1.45, 0.5, "$R^2_f \\geq R^2_{\\mathrm{loc}} - \\varepsilon$ ?", fs=8.5)
arrow(ax, 5.05, 3.75, 5.05, 3.25)
box(ax, 7.25, 2.35, 2.6, 0.8, "Inverse-error weight:\n$W_{\\mathrm{loc}} \\leftarrow W_f$", fc="#eaf4ea")
arrow(ax, 6.5, 2.75, 7.25, 2.75, "yes", off=(-0.35, 0.17))
box(ax, 0.2, 2.35, 2.5, 0.8, "Zero weight: keep $W_{\\mathrm{loc}}$", fc="#fbe9e7")
arrow(ax, 3.6, 2.75, 2.7, 2.75, "no", off=(-0.15, 0.17))
box(ax, 2.2, 0.15, 5.7, 1.1,
    "Reset optimiser; train 5 local epochs with the proximal term\n"
    "$(\\mu/2)\\,\\|W - W_{\\mathrm{loc}}\\|^2$ (MiniTab: $\\mu = 1$, MLP: $\\mu = 0$),\n"
    "then send $W_{\\mathrm{loc}}$ to the next ring node", fc="#e8eef7")
arrow(ax, 1.45, 2.35, 2.6, 1.25, rad=0.15)
arrow(ax, 8.55, 2.35, 7.6, 1.25, rad=-0.15)
arrow(ax, 9.7, 5.35, 7.9, 0.95, rad=-0.25)
arrow(ax, 9.75, 6.9, 7.9, 1.05, rad=-0.3, ls="--")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_fusion_workflow.pdf"))
plt.close(fig)

# ── 2. Data pipeline ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.6, 4.4))
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
box(ax, 0.1, 3.9, 2.3, 1.5, "PEM electrolyzer\nsensor log\n3,663 unique records\n(duplicates removed)",
    fc="#e8eef7")
box(ax, 0.1, 1.1, 2.3, 2.3,
    "Inputs ($d = 4$)\nO$_2$ flow rate\nvoltage\nO$_2$ pressure\nH$_2$ pressure\n\nTarget: H$_2$ flow rate",
    fc="#ffffff", fs=8)
box(ax, 3.1, 4.0, 2.6, 1.3, "Stratified hold-out\nbefore partitioning\n(125 + 50 rows per\nvoltage band)",
    fc="#fff4d6")
arrow(ax, 2.4, 4.65, 3.1, 4.65)
box(ax, 3.1, 1.9, 2.6, 1.0, "Global test set\n500 rows (evaluation only)", fc="#fbe9e7")
box(ax, 3.1, 0.5, 2.6, 1.0, "Calibration set\n200 rows (transfer checks\n+ model selection)", fc="#eaf4ea")
arrow(ax, 4.4, 4.0, 4.4, 2.9)
arrow(ax, 3.4, 4.0, 3.4, 1.5, rad=0.25)
box(ax, 6.4, 4.0, 2.4, 1.3, "Remaining 2,963 rows\ncut into four disjoint\nvoltage bands", fc="#fff4d6")
arrow(ax, 5.7, 4.65, 6.4, 4.65)
bands = [("E1", "17.1 to 42.2 V", 1657), ("E2", "42.2 to 48.7 V", 648),
         ("E3", "48.7 to 55.4 V", 375), ("E4", "55.4 to 78.7 V", 283)]
for i, (k, rng, n) in enumerate(bands):
    y = 4.55 - i * 1.25
    box(ax, 9.5, y, 2.4, 1.0, f"{k}: {n} rows ({n/2963*100:.1f}%)\n{rng}\n80/20 train/val",
        fc="#ffffff", ec=NODE[k], fs=7.8, lw=1.6)
    arrow(ax, 8.8, 4.65, 9.5, y + 0.5, color=NODE[k])
box(ax, 6.4, 0.5, 2.4, 2.4, "One scaler fitted on\nthe union of node\ntraining splits only\n\napplied to every node,\nthe calibration set\nand the test set",
    fc="#e8eef7", fs=7.8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_data_pipeline.pdf"))
plt.close(fig)

# (phase-wise data figure moved to draw_architecture.py)
print("diagrams written to", OUT)
