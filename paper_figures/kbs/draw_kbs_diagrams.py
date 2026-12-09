"""draw_kbs_diagrams.py - schematic figures of the KBS manuscript (PDF + PNG).

    python draw_kbs_diagrams.py            -> paper_figures/kbs/figs/fig_<name>.pdf/.png

fig_overview       staged deployment, serverless ring, weighting at the receiver
fig_ancestry       why a fixed blend weight discards the other nodes' progress
fig_workflow       processing of a received model at one node (Algorithm 1)
fig_minitab        MiniTab Transformer architecture
fig_environment    experimental environment: data, leak-free partition, ring, evaluation
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
INK, MUTED, EDGE = "#1f2933", "#52606d", "#3e4c59"
NODE = {1: "#1f5f99", 2: "#16897d", 3: "#c8553d", 4: "#7353a8"}
FILL = {1: "#e3eef9", 2: "#e0f3f0", 3: "#fbe7e2", 4: "#eee8f6"}
BLUE, BLUE_L = "#257de0", "#e8f1fc"
AMBER_L, GREEN_L, RED_L, GREY_L = "#fff4dc", "#e6f4ea", "#fde8e8", "#f3f4f6"


def box(ax, x, y, w, h, text, fc=GREY_L, ec=EDGE, fs=8.5, lw=1.0, ls="-", weight="normal",
        color=INK, rad=0.02, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    tx = x + w / 2 if align == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=fs, color=color,
            weight=weight, zorder=3, linespacing=1.35)


def arrow(ax, p, q, color=EDGE, lw=1.1, ls="-", rad=0.0, head=8, z=1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=z,
                                 shrinkA=0, shrinkB=0))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


# --------------------------------------------------------------------------- overview
def overview():
    fig, ax = canvas(7.2, 3.05)
    # (a) staged deployment
    ax.text(0.05, 2.92, "(a) Staged deployment", fontsize=9, weight="bold", color=INK, va="top")
    x0, x1 = 0.55, 2.35
    ph = [x0 + i * (x1 - x0) / 4 for i in range(5)]
    for i in range(4):
        ax.text((ph[i] + ph[i + 1]) / 2, 2.55, f"P{i + 1}", ha="center", fontsize=8, color=MUTED)
        if i:
            ax.plot([ph[i]] * 2, [0.55, 2.47], color="#cbd2d9", lw=0.7, ls=(0, (3, 2)), zorder=0)
    share = {1: "55.9%", 2: "21.9%", 3: "12.7%", 4: "9.6%"}
    band = {1: "17.1–42.2 V", 2: "42.2–48.7 V", 3: "48.7–55.4 V", 4: "55.4–78.7 V"}
    for k in range(1, 5):
        y = 2.25 - (k - 1) * 0.47
        ax.text(0.05, y, f"$E_{k}$", fontsize=9.5, color=NODE[k], va="center", weight="bold")
        ax.add_patch(FancyBboxPatch((ph[k - 1] + 0.02, y - 0.12), x1 - ph[k - 1] - 0.02, 0.24,
                                    boxstyle="round,pad=0,rounding_size=0.04", fc=FILL[k],
                                    ec=NODE[k], lw=1.0))
        if k <= 2:
            ax.text(ph[k - 1] + 0.07, y, f"{band[k]}  ({share[k]})", fontsize=7, color=INK,
                    va="center")
        else:
            ax.text(ph[k - 1] - 0.04, y, f"{band[k]}  ({share[k]})", fontsize=7, color=INK,
                    va="center", ha="right")
    ax.annotate("", xy=(x1 + 0.05, 0.42), xytext=(x0, 0.42),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9))
    ax.text((x0 + x1) / 2, 0.27, "deployment time (phases of 20 rounds)", ha="center",
            fontsize=7.5, color=MUTED)
    ax.text(0.05, 0.07, "Bands and shares: controlled dataset", fontsize=6.8, color=MUTED)

    # (b) serverless ring in Phase 4
    ax.text(2.6, 2.92, "(b) Serverless ring, Phase 4", fontsize=9, weight="bold", color=INK,
            va="top")
    cx, cy, d = 3.75, 1.45, 0.72
    pos = {1: (cx - d, cy + d * 0.78), 2: (cx + d, cy + d * 0.78),
           3: (cx + d, cy - d * 0.78), 4: (cx - d, cy - d * 0.78)}
    r = 0.29
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), r, fc=FILL[k], ec=NODE[k], lw=1.4, zorder=3))
        ax.text(x, y + 0.05, f"$E_{k}$", ha="center", va="center", fontsize=10, color=NODE[k],
                weight="bold", zorder=4)
        ax.text(x, y - 0.12, "data $D_" + str(k) + "$", ha="center", va="center",
                fontsize=6.5, color=MUTED, zorder=4)
    seq = [(1, 2), (2, 3), (3, 4), (4, 1)]
    for a, b in seq:
        (xa, ya), (xb, yb) = pos[a], pos[b]
        dx, dy = xb - xa, yb - ya
        n = (dx ** 2 + dy ** 2) ** 0.5
        p = (xa + dx / n * (r + 0.04), ya + dy / n * (r + 0.04))
        q = (xb - dx / n * (r + 0.04), yb - dy / n * (r + 0.04))
        arrow(ax, p, q, color=BLUE, lw=1.6, head=10, z=2)
    ax.text(cx, cy + d * 0.78 + r + 0.08, "one model per node and round", ha="center",
            fontsize=6.8, color=BLUE)
    box(ax, cx - 0.47, cy - 0.21, 0.94, 0.42, "shared calibration\nset $C$ (all regimes)",
        fc=AMBER_L, ec="#c9a227", fs=6.5, rad=0.04)
    ax.text(cx, 0.12, "No server; raw data never leave a node", ha="center", fontsize=6.8,
            color=MUTED)

    # (c) weighting at the receiver
    ax.text(4.95, 2.92, "(c) Weighting at the receiver", fontsize=9, weight="bold", color=INK,
            va="top")
    ax.text(4.97, 2.58, r"$W_{\mathrm{loc}} \leftarrow \alpha\,W_{\mathrm{peer}} + \beta\,"
            r"W_{\mathrm{loc}},\;\; \beta = 1-\alpha$", fontsize=8.2, color=INK, va="center")
    rows = [("Verified:\n$R^2_{\\mathrm{peer}} \\geq R^2_{\\mathrm{loc}} - \\varepsilon$",
             "$\\alpha = 1$\nfull weight", GREEN_L, "#3f8f5b"),
            ("Fails;\nblend passes", "inverse-error weight\n$\\alpha = \\frac{e_{\\mathrm{loc}}}"
             "{e_{\\mathrm{loc}}+e_{\\mathrm{peer}}}$", AMBER_L, "#c9a227"),
            ("Blend\nalso fails", "$\\alpha = 0$\nzero weight", RED_L, "#b54848")]
    for i, (cond, res, fc, ec) in enumerate(rows):
        y = 1.98 - i * 0.62
        box(ax, 4.97, y, 0.98, 0.5, cond, fc="white", ec=EDGE, fs=6.5, rad=0.04)
        arrow(ax, (5.96, y + 0.25), (6.07, y + 0.25), head=7)
        box(ax, 6.08, y, 1.08, 0.5, res, fc=fc, ec=ec, fs=6.5, rad=0.04)
    ax.text(4.97, 0.43, "Scores: $R^2$ on $C$;  $e = 1 - R^2$;  $\\varepsilon = 0.10$", fontsize=6.8,
            color=MUTED)
    ax.text(4.97, 0.2, "Then: train $L = 5$ epochs locally, send on", fontsize=6.8, color=MUTED)
    save(fig, "fig_overview")


# --------------------------------------------------------------------------- ancestry
def ancestry():
    fig, ax = canvas(6.6, 2.35)
    y = 1.35
    xs = [0.6, 1.75, 2.9, 4.05, 5.6]
    labels = ["$W_i^{r-1}$", "", "", "", "$W_{\\mathrm{peer}} = W_i^{r-1} + \\Delta_i^{r}$"]
    steps = ["$E_{i+1}$ trains", "$E_{i+2}$ trains", "...", "$E_{i-1}$ trains"]
    for j in range(4):
        arrow(ax, (xs[j] + 0.07, y), (xs[j + 1] - 0.07, y), color=MUTED, lw=1.0, head=7)
        ax.text((xs[j] + xs[j + 1]) / 2, y + 0.1, steps[j], ha="center", fontsize=7.2,
                color=MUTED)
    for j, x in enumerate(xs):
        ax.plot(x, y, "o", ms=6 if j in (0, 4) else 3.5,
                color=INK if j in (0, 4) else "#9aa5b1", zorder=3)
    ax.text(xs[0], y - 0.22, labels[0], ha="center", fontsize=8.5, color=INK)
    ax.text(xs[4], y - 0.22, labels[4], ha="center", fontsize=8.5, color=INK)
    ax.annotate("", xy=(xs[4], y + 0.42), xytext=(xs[0], y + 0.42),
                arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.0))
    ax.text((xs[0] + xs[4]) / 2, y + 0.5, "$\\Delta_i^{r}$: everything the other nodes learned "
            "during one cycle", ha="center", fontsize=7.6, color=BLUE)
    # blend
    yb = 0.45
    xb = xs[0] + 0.5 * (xs[4] - xs[0])
    ax.plot([xs[0], xs[4]], [yb, yb], color="#cbd2d9", lw=4, solid_capstyle="round", zorder=1)
    ax.plot([xs[0], xb], [yb, yb], color=NODE[3], lw=4, solid_capstyle="round", zorder=2)
    ax.plot(xb, yb, "o", color=NODE[3], ms=6, zorder=3)
    ax.text(xb, yb - 0.22, "fixed blend, $\\alpha = 0.5$:  $W_f = W_i^{r-1} + 0.5\\,\\Delta_i^{r}$",
            ha="center", fontsize=7.6, color=NODE[3])
    ax.text(xs[4] - 0.75, yb + 0.12, "half of $\\Delta_i^{r}$ discarded at every hop",
            ha="center", fontsize=7.2, color=MUTED)
    ax.plot(xs[4], yb, "o", color=BLUE, ms=6, zorder=3)
    ax.text(xs[4] + 0.12, yb - 0.22, "PDFL, verified: $\\alpha = 1$", ha="right", fontsize=7.6,
            color=BLUE)
    save(fig, "fig_ancestry")


# --------------------------------------------------------------------------- workflow
def workflow():
    fig, ax = canvas(6.6, 6.55)
    W = 6.6
    cxm = W / 2

    def diamond(x, y, w, h, text):
        ax.add_patch(plt.Polygon([(x, y + h / 2), (x + w / 2, y + h), (x + w, y + h / 2),
                                  (x + w / 2, y)], closed=True, fc=AMBER_L, ec="#c9a227",
                                 lw=1.0, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, zorder=3,
                color=INK, linespacing=1.3)

    box(ax, cxm - 1.55, 6.05, 3.1, 0.42, "Receive $W_{\\mathrm{peer}}$ from ring predecessor "
        "$E_{i-1}$", fc=BLUE_L, ec=BLUE)
    arrow(ax, (cxm, 6.05), (cxm, 5.83))
    box(ax, cxm - 1.55, 5.33, 3.1, 0.5, "Score both models on the shared calibration set $C$:\n"
        "$R^2_{\\mathrm{loc}}, \\; R^2_{\\mathrm{peer}}$;  errors $e = 1 - R^2$", fc="white")
    arrow(ax, (cxm, 5.33), (cxm, 5.13))
    diamond(cxm - 1.0, 4.43, 2.0, 0.7, "Has $E_i$\ntrained yet?")
    # init branch (left)
    arrow(ax, (cxm - 1.0, 4.78), (1.65, 4.78))
    ax.text(cxm - 1.22, 4.84, "no", fontsize=7.5, color=MUTED, ha="center")
    box(ax, 0.2, 4.48, 1.45, 0.6, "Initialise: copy\n$W_{\\mathrm{peer}}$ if $R^2_{\\mathrm{peer}}"
        " > R^2_{\\mathrm{loc}}$", fc=BLUE_L, ec=BLUE, fs=7.6)
    arrow(ax, (cxm, 4.43), (cxm, 4.2))
    ax.text(cxm + 0.12, 4.27, "yes", fontsize=7.5, color=MUTED)
    diamond(cxm - 1.2, 3.42, 2.4, 0.78, "$R^2_{\\mathrm{peer}} \\geq R^2_{\\mathrm{loc}} - "
            "\\varepsilon$ ?")
    # full weight (right)
    arrow(ax, (cxm + 1.2, 3.81), (4.95, 3.81))
    ax.text(cxm + 1.42, 3.87, "yes", fontsize=7.5, color=MUTED, ha="center")
    box(ax, 4.95, 3.51, 1.45, 0.6, "Full weight\n$\\alpha = 1,\\ \\beta = 0$", fc=GREEN_L,
        ec="#3f8f5b", fs=7.8)
    arrow(ax, (cxm, 3.42), (cxm, 3.2))
    ax.text(cxm + 0.12, 3.27, "no", fontsize=7.5, color=MUTED)
    box(ax, cxm - 1.55, 2.6, 3.1, 0.6, "$\\alpha = e_{\\mathrm{loc}} / (e_{\\mathrm{loc}} + "
        "e_{\\mathrm{peer}}),\\;\\; \\beta = 1 - \\alpha$\n$W_f = \\alpha\\, W_{\\mathrm{peer}} + "
        "\\beta\\, W_{\\mathrm{loc}}$", fc="white")
    arrow(ax, (cxm, 2.6), (cxm, 2.4))
    diamond(cxm - 1.2, 1.66, 2.4, 0.74, "$R^2(W_f) \\geq R^2_{\\mathrm{loc}} - "
            "\\varepsilon$ ?")
    arrow(ax, (cxm + 1.2, 2.03), (4.95, 2.03))
    ax.text(cxm + 1.42, 2.09, "yes", fontsize=7.5, color=MUTED, ha="center")
    box(ax, 4.95, 1.73, 1.45, 0.6, "Inverse-error weight\n$W_{\\mathrm{loc}} \\leftarrow W_f$",
        fc=AMBER_L, ec="#c9a227", fs=7.8)
    arrow(ax, (cxm - 1.2, 2.03), (1.65, 2.03))
    ax.text(cxm - 1.42, 2.09, "no", fontsize=7.5, color=MUTED, ha="center")
    box(ax, 0.2, 1.73, 1.45, 0.6, "Zero weight\n$\\alpha = 0$: keep $W_{\\mathrm{loc}}$",
        fc=RED_L, ec="#b54848", fs=7.8)
    # merge into the training box: each outcome has its own path to a bus at y = 1.3
    ybus, xl, xr = 1.3, 0.07, 6.53
    ax.plot([0.2, xl, xl, 0.925], [4.78, 4.78, ybus, ybus], color=EDGE, lw=1.0, zorder=1)
    ax.plot([6.4, xr, xr, 5.675], [3.81, 3.81, ybus, ybus], color=EDGE, lw=1.0, zorder=1)
    ax.plot([0.925, 0.925], [1.73, ybus], color=EDGE, lw=1.0, zorder=1)
    ax.plot([5.675, 5.675], [1.73, ybus], color=EDGE, lw=1.0, zorder=1)
    ax.plot([0.925, 5.675], [ybus, ybus], color=EDGE, lw=1.0, zorder=1)
    arrow(ax, (cxm, ybus), (cxm, 1.1))
    box(ax, cxm - 2.95, 0.42, 5.9, 0.68, "Bypass: count consecutive $R^2_{\\mathrm{peer}} < 0$;"
        " after $K = 3$, also weight the model of $E_{i-2}$ by the same rule\n"
        "Reset optimiser; train $L = 5$ epochs with $\\mathcal{L}_i(W) + \\frac{\\mu}{2}"
        "\\Vert W - W^{\\mathrm{post}}\\Vert^2$; send $W_{\\mathrm{loc}}$ to $E_{i+1}$",
        fc=BLUE_L, ec=BLUE, fs=7.6)
    ax.text(cxm, 0.25, "Per decision: at most three forward passes over $C$ (about 200 records)",
            ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_workflow")


# --------------------------------------------------------------------------- MiniTab
def minitab():
    fig, ax = canvas(7.1, 2.75)
    # inputs
    ax.text(0.45, 2.55, "Inputs", ha="center", fontsize=8, color=MUTED)
    feats = ["$x_1$", "$x_2$", "$\\vdots$", "$x_d$"]
    ys = [2.15, 1.7, 1.28, 0.85]
    for f, y in zip(feats, ys):
        if f == "$\\vdots$":
            ax.text(0.45, y, f, ha="center", va="center", fontsize=9)
            continue
        box(ax, 0.2, y - 0.16, 0.5, 0.32, f, fc="white", fs=8.5)
    # tokenizer
    ax.text(1.55, 2.55, "Per-feature tokens", ha="center", fontsize=8, color=MUTED)
    for f, y in zip(feats, ys):
        if f == "$\\vdots$":
            ax.text(1.55, y, "$\\vdots$", ha="center", va="center", fontsize=9)
            continue
        k = f.strip("$").split("_")[1]
        box(ax, 1.05, y - 0.16, 1.0, 0.32, f"$t_{k} = x_{k} a_{k} + c_{k}$", fc=BLUE_L, ec=BLUE,
            fs=7.6)
        arrow(ax, (0.7, y), (1.05, y), head=6)
    ax.text(1.55, 0.45, "$t_k \\in \\mathbb{R}^{32}$", ha="center", fontsize=7.5, color=MUTED)
    # encoder block
    ex = 2.45
    ax.add_patch(FancyBboxPatch((ex, 0.55), 2.6, 1.85, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#f7f9fb", ec=EDGE, lw=1.0, ls=(0, (4, 2))))
    ax.text(ex + 1.3, 2.52, "Encoder layer  $\\times\\,2$", ha="center", fontsize=8.5,
            weight="bold", color=INK)
    for y, yt in zip(ys[:2] + ys[3:], (2.05, 1.88, 1.7)):
        arrow(ax, (2.05, y), (ex + 0.15, yt), head=6, color=MUTED, lw=0.8)
    box(ax, ex + 0.15, 1.6, 1.05, 0.55, "Multi-head\nself-attention\n(4 heads)", fc="white",
        fs=7.4)
    box(ax, ex + 1.42, 1.6, 1.03, 0.55, "Add &\nLayerNorm", fc=GREY_L, fs=7.4)
    box(ax, ex + 0.15, 0.75, 1.05, 0.55, "Feed-forward\n$32 \\to 128 \\to 32$", fc="white",
        fs=7.4)
    box(ax, ex + 1.42, 0.75, 1.03, 0.55, "Add &\nLayerNorm", fc=GREY_L, fs=7.4)
    arrow(ax, (ex + 1.2, 1.875), (ex + 1.42, 1.875), head=6)
    ax.plot([ex + 1.93, ex + 1.93, ex + 0.68], [1.6, 1.45, 1.45], color=EDGE, lw=1.1, zorder=1)
    arrow(ax, (ex + 0.68, 1.45), (ex + 0.68, 1.3), head=6)
    arrow(ax, (ex + 1.2, 1.025), (ex + 1.42, 1.025), head=6)
    ax.text(ex + 1.3, 0.62, "residual connections around both sub-layers", ha="center",
            fontsize=6.6, color=MUTED)
    # pooling and head
    arrow(ax, (ex + 2.45, 1.025), (5.35, 1.4), head=7)
    box(ax, 5.35, 1.15, 0.8, 0.5, "Mean over\n$d$ tokens", fc="white", fs=7.6)
    arrow(ax, (6.15, 1.4), (6.35, 1.4), head=7)
    box(ax, 6.35, 1.15, 0.65, 0.5, "Linear\n$\\to \\hat{y}$", fc=BLUE_L, ec=BLUE, fs=7.6)
    ax.text(6.0, 0.62, "25,697 parameters (d = 4)\n26,081 parameters (d = 10)\n"
            "0.10 MB in float32", ha="center", fontsize=7, color=MUTED, va="center")
    ax.text(1.55, 0.2, "Self-attention runs over the $d$ feature tokens: one $d \\times d$ map per head", ha="left", fontsize=6.8, color=MUTED)
    save(fig, "fig_minitab")


# --------------------------------------------------------------------------- environment
def environment():
    fig, ax = canvas(7.2, 4.25)
    cols = [(0.05, "1  Data"), (1.85, "2  Leak-free partition"), (3.65, "3  Simulated ring"),
            (5.45, "4  Evaluation")]
    cw = 1.7
    for x, t in cols:
        ax.add_patch(FancyBboxPatch((x, 0.05), cw, 3.82, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#fafbfc", ec="#cbd2d9", lw=0.9))
        ax.text(x + cw / 2, 4.05, t, ha="center", fontsize=9, weight="bold", color=INK)
    for i in range(3):
        arrow(ax, (cols[i][0] + cw + 0.01, 2.0), (cols[i + 1][0] - 0.01, 2.0), head=9,
              color=BLUE, lw=1.4)
    # data
    box(ax, 0.12, 2.6, 1.56, 1.15, "Controlled PEM data\n3,663 records\n4 inputs: O$_2$ flow, "
        "voltage,\nO$_2$ and H$_2$ pressure", fc="white", fs=7)
    box(ax, 0.12, 1.2, 1.56, 1.25, "NLR 1.25-MW PEM stack\n247,889 samples at 1 Hz\n→ 10-s means,"
        " 20 runs\n10 inputs (voltage, current,\npressures, resistivity, temp.)", fc="white", fs=7)
    box(ax, 0.12, 0.17, 1.56, 0.88, "Forecasting (NLR)\nplanned set-point schedule\n"
        "day-ahead / week-ahead", fc="white", fs=7)
    # partition
    box(ax, 1.92, 3.05, 1.56, 0.7, "Reserve first, balanced\nacross bands:\ntest $T$ and "
        "calibration $C$", fc=AMBER_L, ec="#c9a227", fs=7)
    arrow(ax, (2.7, 3.05), (2.7, 2.9), head=6)
    box(ax, 1.92, 1.88, 1.56, 1.02, "Stack-voltage bands\n(quantiles 0.5, 0.725, 0.875)\n"
        "→ $E_1$ … $E_4$, oldest node\nwidest band, most data", fc="white", fs=7)
    arrow(ax, (2.7, 1.88), (2.7, 1.73), head=6)
    box(ax, 1.92, 1.0, 1.56, 0.73, "Per node: 80 / 20\ntrain / validation;\none shared scaler",
        fc="white", fs=7)
    box(ax, 1.92, 0.17, 1.56, 0.7, "NLR: time-ordered blocks\n(test = last 20% of each run)",
        fc="white", fs=7)
    # ring
    box(ax, 3.72, 2.95, 1.56, 0.8, "Phase 1: $E_1$ alone,\nhyperparameter search\n"
        "+ 150-epoch bootstrap", fc=BLUE_L, ec=BLUE, fs=7)
    box(ax, 3.72, 1.85, 1.56, 0.95, "Phases 2–4: one node\njoins per phase;\n20 rounds × 5 "
        "local epochs\nsame budget, all methods", fc=BLUE_L, ec=BLUE, fs=7)
    box(ax, 3.72, 0.82, 1.56, 0.88, "6 decentralized methods\n+ Local only, Centralized\n"
        "MLP and MiniTab", fc="white", fs=7)
    box(ax, 3.72, 0.17, 1.56, 0.5, "PyTorch 2.2, CPU,\n2 threads, 8 seeds", fc=GREY_L, fs=7)
    # evaluation
    box(ax, 5.52, 2.85, 1.56, 0.9, "Accuracy on $T$ only:\n$R^2$, MAE, RMSE;\npaired Wilcoxon "
        "tests", fc="white", fs=7)
    box(ax, 5.52, 1.95, 1.56, 0.75, "Faulty node: noise ×0.1,\n×1, ×3, sign flip, stale\n"
        "(3 seeds)", fc=RED_L, ec="#b54848", fs=7)
    box(ax, 5.52, 1.0, 1.56, 0.8, "Forgetting per call,\nbytes sent, fusion\nweights $\\alpha$,"
        " $\\beta$ logged", fc="white", fs=7)
    box(ax, 5.52, 0.17, 1.56, 0.68, "Design chosen on\nvalidation data, seeds 0–2;\nseeds 3–7 "
        "held out", fc=GREEN_L, ec="#3f8f5b", fs=7)
    save(fig, "fig_environment")


if __name__ == "__main__":
    overview()
    ancestry()
    workflow()
    minitab()
    environment()
    print("written to", os.path.abspath(OUT))
