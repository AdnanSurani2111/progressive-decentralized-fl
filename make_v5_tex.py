"""make_v5_tex.py - LaTeX rows of the ablation, sensitivity and joining-order tables
from results_v4_tables/v5_summary.csv (written by analyze_v5.py)."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_csv(os.path.join(HERE, "results_v4_tables", "v5_summary.csv"))
COLS = [(d, m, c) for d in ("controlled", "nlr") for m in ("minitab", "mlp")
        for c in ("clean", "fault")]


def cell(study, variant, col):
    d, m, c = col
    r = S[(S.Study == study) & (S.Variant == variant) & (S.Dataset == d)
          & (S.Model == m) & (S.Cond == c)]
    if r.empty:
        return "--"
    v = r.Value.iloc[0]
    if v < -10:
        return "div."
    return f"$-${abs(v):.3f}" if v < 0 else f"{v:.3f}"


def row(label, study, variant, alias=None):
    vals = []
    for col in COLS:
        st, va = alias.get(col[2], (study, variant)) if alias else (study, variant)
        vals.append(cell(st, va, col))
    return label + " & " + " & ".join(vals) + r" \\"


ABL = [("PDFL, all components", "full"),
       ("No verification (copy every model)", "no_verify"),
       (r"Fixed blend $\alpha = 0.5$, no check", "fixed_blend"),
       (r"Uniform fallback weight $\alpha = 0.5$", "uniform"),
       (r"No fallback (zero weight on failure)", "no_fallback"),
       ("Blend kept without a check", "no_blend_check"),
       ("No bypass", "no_bypass"),
       ("No cycle average", "no_cycleavg"),
       ("Newcomer trained from scratch", "scratch")]
out = ["% ablation"] + [row(l, "abl", v) for l, v in ABL]

SENS = [(r"\multicolumn{9}{@{}l}{\emph{Calibration set $C$}} \\", None),
        (r"\quad 200 records (197 on NLR), all bands$^{*}$", ("abl", "full")),
        (r"\quad 100 records, all bands", ("sens", "cal100")),
        (r"\quad 50 records, all bands", ("sens", "cal50")),
        (r"\quad 25 records, all bands", ("sens", "cal25")),
        (r"\quad 50 records, band of $E_1$ only", ("sens", "cal50band1")),
        (r"\quad own validation split instead of $C$", ("sens", "cal_local")),
        (r"\multicolumn{9}{@{}l}{\emph{Tolerance $\varepsilon$}} \\", None),
        (r"\quad 0.02", ("sens", "eps0.02")),
        (r"\quad 0.05", ("sens", "eps0.05")),
        (r"\quad 0.10$^{*}$", ("abl", "full")),
        (r"\quad 0.20", ("sens", "eps0.2")),
        (r"\multicolumn{9}{@{}l}{\emph{Bypass threshold $K$}} \\", None),
        (r"\quad 1", ("sens", "K1")),
        (r"\quad 3$^{*}$", ("abl", "fullK")),
        (r"\quad 5", ("sens", "K5"))]
out.append("% sensitivity")
for l, sv in SENS:
    if sv is None:
        out.append(l)
    elif sv[1] == "fullK":
        out.append(row(l, "abl", "full", alias={"clean": ("none", "none")}))
    elif sv[1] in ("K1", "K5"):
        out.append(row(l, *sv, alias={"clean": ("none", "none")}))
    else:
        out.append(row(l, *sv))

path = os.path.join(HERE, "results_v4_tables", "v5_tex_rows.txt")
open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

# ── joining-order table ──────────────────────────────────────────────────────
ORD = [("o1234", r"$E_1, E_2, E_3, E_4$ (default, faulty $E_3$ joins third)"),
       ("o4321", r"$E_4, E_3, E_2, E_1$ (faulty $E_3$ joins second)"),
       ("o2413", r"$E_2, E_4, E_1, E_3$ (faulty $E_3$ joins last)"),
       ("o3142", r"$E_3, E_1, E_4, E_2$ (faulty $E_3$ starts the ring)")]
MET = [("pdfl", "PDFL"), ("pdfl_scratch", "PDFL, newcomer from scratch"),
       ("cwt", "Vanilla Sequential"), ("cwt_robust", "Robust Sequential"),
       ("dfedavg", "D-FedAvg")]
out = ["% order"]
for code, lab in ORD:
    out.append(r"\multicolumn{9}{@{}l}{\emph{Order " + lab + r"}} \\")
    for m, ml in MET:
        out.append(row(r"\quad " + ml, "order", f"{m}@{code}"))
open(path, "a", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))

# win / tie counts (three decimals) of PDFL against the other methods
for cond in ("clean", "fault"):
    w = t_ = l = 0
    for code, _ in ORD:
        for col in [c for c in COLS if c[2] == cond]:
            d, mdl, c = col
            g = S[(S.Study == "order") & (S.Dataset == d) & (S.Model == mdl) & (S.Cond == c)
                  & S.Variant.str.endswith("@" + code)
                  & ~S.Variant.str.startswith("pdfl_scratch")]
            p = round(g[g.Variant == f"pdfl@{code}"].Value.iloc[0], 3)
            o = round(g[g.Variant != f"pdfl@{code}"].Value.max(), 3)
            w += p > o; t_ += p == o; l += p < o
            if p < o:
                print("behind:", cond, code, d, mdl, p, o)
    print(cond, "PDFL ahead", w, "tied", t_, "behind", l)
