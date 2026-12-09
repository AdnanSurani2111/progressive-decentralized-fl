"""draw_architecture.py - architecture and data figures for the PDFL manuscript,
drawn to match the protocol (full weight if verified, inverse-error fallback weight,
optional proximal term, 20 rounds per phase, 5 local epochs).

fig_ring_concept.pdf        - four-node ring with verified model transfer
fig_progressive_concept.pdf - progressive joining over Phases 1..4 and K
fig_configuration.pdf       - what one node does in one round
fig_noniid.pdf              - per-node densities of every variable
fig_phase_data.pdf          - local records held by the ring per phase
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.stats import gaussian_kde

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figs")
DATA = os.path.join(HERE, "..", "data_controlled")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
INK = "#33415c"
NODE = {1: "#2a6f97", 2: "#2a9d8f", 3: "#e07a5f", 4: "#8e6bb5"}
BAND = {1: "17.1-42.2 V", 2: "42.2-48.7 V", 3: "48.7-55.4 V", 4: "55.4-78.7 V"}
REC = {1: 1657, 2: 648, 3: 375, 4: 283}


def box(ax, x, y, w, h, text, fc="#ffffff", ec=INK, fs=8.5, lw=1.1, bold=False,
        ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, p, q, color=INK, rad=0.0, ls="-", lw=1.3, text=None, toff=(0, 0),
          fs=7.5, ms=12):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text,
                fontsize=fs, color=color, ha="center", va="center")


def node(ax, x, y, k, r=0.62, fs=9, detail=True):
    ax.add_patch(Circle((x, y), r, fc="white", ec=NODE[k], lw=2.2))
    ax.text(x, y + (0.25 if detail else 0), f"$E_{k}$", ha="center", va="center",
            fontsize=fs + 4, color=NODE[k], fontweight="bold")
    if detail:
        ax.text(x, y - 0.18, f"{BAND[k]}\n{REC[k]:,} records", ha="center",
                va="center", fontsize=fs - 1.5, color="#333333")


# ── 1. Ring concept ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.2, 7.2))
ax.set_xlim(-4.7, 4.7); ax.set_ylim(-3.9, 3.6); ax.set_aspect("equal"); ax.axis("off")
pos = {1: (-2.1, 1.7), 2: (2.1, 1.7), 3: (2.1, -1.7), 4: (-2.1, -1.7)}
for k, (x, y) in pos.items():
    node(ax, x, y, k, r=0.95, fs=10)
    side = -1 if x < 0 else 1
    box(ax, x + side * 1.12 - (1.45 if side < 0 else 0), y - 0.35, 1.45, 0.7,
        "private local\ndata stays at\nthe node", fc="#f4f6fa", fs=7.2)
lbl = {(1, 2): "$W_1$", (2, 3): "$W_2$", (3, 4): "$W_3$", (4, 1): "$W_4$"}
for (a, b), t in lbl.items():
    (x1, y1), (x2, y2) = pos[a], pos[b]
    d = np.array([x2 - x1, y2 - y1]); d = d / np.linalg.norm(d)
    p = (x1 + d[0] * 1.02, y1 + d[1] * 1.02); q = (x2 - d[0] * 1.02, y2 - d[1] * 1.02)
    arrow(ax, p, q, color=NODE[a], lw=2.0, ms=16)
    mid = np.array([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2])
    nrm = mid / np.linalg.norm(mid) * 0.3
    ax.text(mid[0] + nrm[0], mid[1] + nrm[1],
            t, fontsize=11, color=NODE[a], ha="center",
            va="center", rotation=np.degrees(np.arctan2(d[1], d[0])) % 180
            if abs(d[0]) < 0.5 else 0)
box(ax, -1.55, -0.95, 3.1, 1.9,
    "At each receiving node\n"
    "score $W_{\\mathrm{peer}}$ and $W_{\\mathrm{loc}}$ on the\nshared calibration set $C$\n\n"
    "full weight if $R^2_{\\mathrm{peer}} \\geq R^2_{\\mathrm{loc}} - \\varepsilon$\n"
    "else inverse-error weight (if it passes)\nelse zero weight",
    fc="#fff8e6", fs=8)
ax.text(0, -3.55, "Directed ring, no server. In every round each node trains 5 local "
        "epochs and sends one model $W_k$ to its successor.", ha="center", fontsize=8.2)
fig.savefig(os.path.join(OUT, "fig_ring_concept.pdf"), bbox_inches="tight")
plt.close(fig)

# ── 2. Progressive joining ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 5, figsize=(15, 4.2),
                         gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.15]})
layouts = {1: {1: (0, 0)},
           2: {1: (-0.9, 0), 2: (0.9, 0)},
           3: {1: (-0.95, 0.65), 2: (0.95, 0.65), 3: (0, -0.95)},
           4: {1: (-0.95, 0.95), 2: (0.95, 0.95), 3: (0.95, -0.95), 4: (-0.95, -0.95)}}
titles = {1: "Phase 1\n$E_1$ alone: HPO + 150-epoch bootstrap",
          2: "Phase 2\n$E_2$ joins; 20 rounds",
          3: "Phase 3\n$E_3$ joins; 20 rounds",
          4: "Phase 4\n$E_4$ joins; 20 rounds"}
for ph in (1, 2, 3, 4):
    ax = axes[ph - 1]
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.85, 1.75); ax.set_aspect("equal"); ax.axis("off")
    L = layouts[ph]
    ring = list(L)
    if ph >= 2:
        for i, a in enumerate(ring):
            b = ring[(i + 1) % len(ring)]
            (x1, y1), (x2, y2) = L[a], L[b]
            d = np.array([x2 - x1, y2 - y1]); n = np.linalg.norm(d); d = d / n
            rad = 0.35 if ph == 2 else 0.0
            arrow(ax, (x1 + d[0] * 0.5, y1 + d[1] * 0.5), (x2 - d[0] * 0.5, y2 - d[1] * 0.5),
                  color=NODE[a], rad=rad, lw=1.6)
    for k, (x, y) in L.items():
        node(ax, x, y, k, r=0.42, fs=8, detail=False)
        if k == ph and ph >= 2:
            ax.add_patch(Circle((x, y), 0.52, fc="none", ec=NODE[k], lw=1.2, ls="--"))
    ax.set_title(titles[ph], fontsize=9.5)
    if ph >= 2:
        ax.text(0, -1.75, f"new node $E_{ph}$ starts from the ring model", ha="center",
                fontsize=7.8, style="italic")
ax = axes[4]
ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.85, 1.75); ax.set_aspect("equal"); ax.axis("off")
K = 7
ang = np.pi / 2 - np.arange(K) * 2 * np.pi / K
for i in range(K):
    x, y = 1.2 * np.cos(ang[i]), 1.2 * np.sin(ang[i])
    x2, y2 = 1.2 * np.cos(ang[(i + 1) % K]), 1.2 * np.sin(ang[(i + 1) % K])
    d = np.array([x2 - x, y2 - y]); d = d / np.linalg.norm(d)
    arrow(ax, (x + d[0] * 0.33, y + d[1] * 0.33), (x2 - d[0] * 0.33, y2 - d[1] * 0.33),
          color="#7a8599", lw=1.2, ls="--" if i == K - 2 else "-", ms=9)
    lab = "$E_K$" if i == K - 1 else ("..." if i == K - 2 else f"$E_{i + 1}$")
    ax.add_patch(Circle((x, y), 0.3, fc="white", ec="#7a8599", lw=1.5))
    ax.text(x, y, lab, ha="center", va="center", fontsize=9)
ax.set_title("Phase $K$\nsame rule for any ring size", fontsize=9.5)
fig.text(0.5, 0.02, "deployment order  $\\longrightarrow$", ha="center", fontsize=10)
fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.08, wspace=0.05)
fig.savefig(os.path.join(OUT, "fig_progressive_concept.pdf"), bbox_inches="tight")
plt.close(fig)

# ── 3. Node configuration: one round at node E_i ───────────────────────────
fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.8); ax.axis("off")
box(ax, 0.15, 4.35, 2.3, 1.15, "Local data $D_i$\n(own voltage band;\n80/20 train/validation)",
    fc="#f4f6fa")
box(ax, 2.85, 4.35, 2.3, 1.15, "Preprocessing\nshared standard scaler\non the 4 inputs",
    fc="#f4f6fa")
box(ax, 5.55, 4.35, 2.15, 1.15, "Receive $W_{\\mathrm{peer}}$\nfrom $E_{i-1}$", fc="#e8eef7")
box(ax, 7.95, 4.35, 1.9, 1.15, "Calibration set $C$\n200 records,\nall four bands", fc="#eaf4ea")
arrow(ax, (2.45, 4.92), (2.85, 4.92))
box(ax, 5.15, 2.5, 3.2, 1.35,
    "Performance weighting\nfull weight if $R^2_{\\mathrm{peer}} \\geq R^2_{\\mathrm{loc}} - \\varepsilon$\n"
    "else inverse-error weight (checked)\nelse zero weight", fc="#fff8e6", fs=8.3)
arrow(ax, (6.6, 4.35), (6.6, 3.85))
arrow(ax, (8.9, 4.35), (8.0, 3.85))
box(ax, 1.2, 2.5, 3.4, 1.35,
    "Local training: 5 epochs\nMLP or MiniTab Transformer, Adam\n"
    "lr $3\\times10^{-4}$, optimiser reset,\nproximal term $\\mu$ (MLP 0, MiniTab 1)",
    fc="#ffffff", fs=8.3)
arrow(ax, (4.0, 4.35), (3.2, 3.85))
arrow(ax, (5.15, 3.17), (4.6, 3.17))
box(ax, 1.2, 0.6, 3.4, 1.2, "Model selection\nkeep snapshot with best\ncalibration $R^2$ (test set unused)",
    fc="#ffffff", fs=8.3)
arrow(ax, (2.9, 2.5), (2.9, 1.8))
box(ax, 5.15, 0.6, 3.2, 1.2, "Send $W_{\\mathrm{loc}}$ to $E_{i+1}$\n(one model per round,\n0.10 MB MiniTab / 0.02 MB MLP)",
    fc="#e8eef7", fs=8.3)
arrow(ax, (4.6, 2.75), (5.6, 1.8), rad=0.0)
box(ax, 8.6, 0.6, 1.25, 1.2, "Phase 1 only,\n$E_1$: Optuna\nHPO + 150-\nepoch\nbootstrap",
    fc="#f4f6fa", fs=7.3, ls="--")
fig.savefig(os.path.join(OUT, "fig_configuration.pdf"), bbox_inches="tight")
plt.close(fig)

# ── 4. Non-IID densities ─────────────────────────────────────────────────────
VARS = [("Oxygen Flow Rate", "O$_2$ flow rate"), ("Voltage", "Voltage (V)"),
        ("Oxygen Pressure", "O$_2$ pressure"), ("Hydrogen Pressure", "H$_2$ pressure"),
        ("Hydrogen Flow Rate", "H$_2$ flow rate (target)")]
dfs = {k: pd.read_csv(os.path.join(DATA, f"Electrolyzer{k}_data.csv")) for k in (1, 2, 3, 4)}
fig, axes = plt.subplots(1, 5, figsize=(15, 3.0))
for ax, (col, name) in zip(axes, VARS):
    lo = min(d[col].min() for d in dfs.values()); hi = max(d[col].max() for d in dfs.values())
    xs = np.linspace(lo, hi, 400)
    for k, d in dfs.items():
        kde = gaussian_kde(d[col].values, bw_method=0.25 if col == "Voltage" else None)
        ax.plot(xs, kde(xs), color=NODE[k], lw=1.6, label=f"$E_{k}$")
    ax.set_xlabel(name); ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("density")
axes[-1].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_noniid.pdf"), bbox_inches="tight")
plt.close(fig)

# ── 5. Phase data (no hypothetical deployment years) ───────────────────────
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for ph in (1, 2, 3, 4):
    bottom = 0
    for k in range(1, ph + 1):
        ax.bar(ph, REC[k], 0.55, bottom=bottom, color=NODE[k], edgecolor="white",
               label=f"$E_{k}$" if ph == 4 else None)
        ax.text(ph, bottom + REC[k] / 2, f"$E_{k}$", ha="center", va="center",
                color="white", fontsize=8.5)
        bottom += REC[k]
    ax.text(ph, bottom + 40, f"{bottom:,}", ha="center", fontsize=8.5)
ax.set_xticks([1, 2, 3, 4])
ax.set_xticklabels(["Phase 1\n($E_1$)", "Phase 2\n($E_1$-$E_2$)", "Phase 3\n($E_1$-$E_3$)",
                    "Phase 4\n($E_1$-$E_4$)"])
ax.set_ylabel("Local records held in the ring"); ax.set_ylim(0, 3300)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_phase_data.pdf"), bbox_inches="tight")
plt.close(fig)
print("architecture figures written to", OUT)
