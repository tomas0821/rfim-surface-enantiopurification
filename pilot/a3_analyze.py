"""Analyse the [G1-A3] criterion prototype (results/a3_criteria.jsonl) -> results/a3_summary.json,
results/a3_analyze.txt, figures/a3_dilution_criteria.png. Works on partial data.

For each criterion, Delta_b(L, p) is the field at which half the realisations are broken (P = 1/2, linear interpolation
on the per-p geometric grid), or, for mag(c), where the disorder-averaged <|m|> on the cluster falls to c. Errors by
bootstrap over realisations. Each criterion's Delta_b(L) is fitted to ln L_b = ln C + A / Delta^2 as in g1_analyze.py.
Diagnostic of the A3 problem: the share of P_FM breakups whose first flip lies entirely in tree-like appendages
(cluster |m| < 1 while the 2-core is still uniform), i.e. non-cooperative flips.
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import numpy as np  # noqa: E402
from analysis import crossing, fit_breakup  # noqa: E402

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures", "a3_dilution_criteria.png")
rows = [json.loads(x) for x in open(os.path.join(RES, "a3_criteria.jsonl")) if x.strip()]
by = defaultdict(list)
for r in rows:
    by[(r["L"], r["p"])].append(r)
G1 = json.load(open(os.path.join(RES, "g1_summary.json")))

EPS = 1e-9
# name -> (kind, function of a realisation giving a boolean "broken" array over the grid, or the observable)
CRIT = {
    "P_FM": ("P", lambda r: np.array(r["am"]) < 1 - EPS),
    "P_FM(core)": ("P", lambda r: np.array(r["am_core"]) < 1 - EPS),
    "domain(1%)": ("P", lambda r: np.array(r["big_min_frac"]) >= 0.01),
    "domain(5%)": ("P", lambda r: np.array(r["big_min_frac"]) >= 0.05),
    "domain(10%)": ("P", lambda r: np.array(r["big_min_frac"]) >= 0.10),
    "mag(0.9)": ("M", lambda r: np.array(r["am"])),
    "mag(0.5)": ("M", lambda r: np.array(r["am"])),
}
LEVEL = {"mag(0.9)": 0.9, "mag(0.5)": 0.5}
NB = 300
rng = np.random.default_rng(3)
txt, out = [], {"Delta_b": {}, "fits": {}, "noncoop": {}, "appendage_only_PFM": {}}


def p_(s=""):
    print(s)
    txt.append(s)


def first_break(b):
    """Make 'broken' monotone in Delta: broken from the first grid point on which it is broken (the GS is not
    monotone in Delta in general; the first breakup defines the threshold)."""
    return np.maximum.accumulate(b, axis=-1)


def delta_b(name, R, grid):
    kind, f = CRIT[name]
    X = np.array([f(r) for r in R])
    if kind == "P":
        B = first_break(X).astype(float)
        est = lambda S: crossing(grid, S.mean(0), 0.5)  # noqa: E731
    else:
        est = lambda S: crossing(grid, S.mean(0), LEVEL[name])  # noqa: E731
        B = X
    val = est(B)
    bs = [est(B[rng.integers(0, len(B), len(B))]) for _ in range(NB)]
    return float(val), float(np.nanstd(bs, ddof=1))


Ls = sorted({k[0] for k in by})
ps = sorted({k[1] for k in by}, reverse=True)
p_(f"A3 criterion prototype: {len(rows)} realisations; sizes {Ls}; p {ps}")
p_(f"G1 reference (p = 1, P_FM, L >= 32): A = {G1['fits']['L>=32']['A']:.3f}, C = {G1['fits']['L>=32']['C']:.2f}")
for p in ps:
    p_(f"\np = {p}")
    hdr = "  criterion      " + "".join(f"   L={L:<4d}        " for L in Ls if (L, p) in by) + "  A       C"
    p_(hdr)
    for name in CRIT:
        vals = {}
        for L in Ls:
            if (L, p) not in by:
                continue
            R = by[(L, p)]
            vals[L] = delta_b(name, R, np.array(R[0]["grid"]))
        out["Delta_b"].setdefault(name, {})[str(p)] = {str(L): v for L, v in vals.items()}
        good = [L for L in vals if L >= 32 and np.isfinite(vals[L][0])]
        fit = fit_breakup(good, [vals[L][0] for L in good], [vals[L][1] for L in good], nboot=500) \
            if len(good) >= 3 else None
        out["fits"].setdefault(name, {})[str(p)] = fit
        line = f"  {name:13s}" + "".join(f"  {vals[L][0]:.4f}±{vals[L][1]:.4f}" for L in vals)
        if fit:
            line += f"   {fit['A']:.2f}±{fit['A_err']:.2f}  {fit['C']:.2f}"
        p_(line)
    # non-cooperative fractions and the A3 diagnostic, per L
    for L in Ls:
        if (L, p) not in by:
            continue
        R = by[(L, p)]
        nc = {k: float(np.mean([r[k] for r in R])) for k in ("isolated", "dangling", "appendage", "cluster_frac")}
        am, amc = np.array([r["am"] for r in R]), np.array([r["am_core"] for r in R])
        i0 = np.argmax(am < 1 - EPS, axis=1)
        broke = (am < 1 - EPS).any(1)
        app_only = float(np.mean(amc[np.arange(len(R)), i0][broke] >= 1 - EPS)) if broke.any() else np.nan
        out["noncoop"][f"{L}|{p}"] = nc
        out["appendage_only_PFM"][f"{L}|{p}"] = app_only
        p_(f"  L={L:4d}: n={len(R):3d}  cluster {nc['cluster_frac']:.3f} of sites; isolated {nc['isolated']:.4f}, "
           f"dangling {nc['dangling']:.4f}, appendage {nc['appendage']:.4f}; P_FM breakups that are appendage-only "
           f"{app_only:.2f}")

json.dump(out, open(os.path.join(RES, "a3_summary.json"), "w"), indent=1)
open(os.path.join(RES, "a3_analyze.txt"), "w").write("\n".join(txt) + "\n")

# --- figure -----------------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = {"P_FM": "#257de0", "P_FM(core)": "#f47230", "domain(1%)": "#00b894", "domain(5%)": "#f2a600",
       "mag(0.5)": "#ee7fac"}
MK = {"P_FM": "o", "P_FM(core)": "s", "domain(1%)": "^", "domain(5%)": "D", "mag(0.5)": "v"}
GREY, INK = "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.2))
# (a) P(Delta) at the largest complete L for p = 0.8
a = ax[0]
Lp = max([L for L in Ls if (L, 0.8) in by], default=None)
if Lp:
    R = by[(Lp, 0.8)]
    g = np.array(R[0]["grid"])
    for name in PAL:
        kind, f = CRIT[name]
        X = np.array([f(r) for r in R])
        y = first_break(X).mean(0) if kind == "P" else X.mean(0)
        a.plot(g, y, "-", marker=MK[name], ms=3.5, lw=1.4, color=PAL[name], label=name if kind == "P" else "<|m|>")
    a.axhline(0.5, color=GREY, lw=0.8, ls="--")
    a.set(xscale="log", xlabel=r"$\Delta/J$", ylabel="fraction broken  /  <|m|> on the cluster",
          title=f"(a) p = 0.8, L = {Lp}: the criteria as functions of Δ")
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.07), fontsize=8)
# (b) ln L against 1/Delta_b^2, p = 1 and 0.8
b = ax[1]
for p, ls, fill in ((1.0, "-", True), (0.8, "--", False)):
    for name in PAL:
        d = out["Delta_b"][name].get(str(p), {})
        Lv = [int(L) for L in d if np.isfinite(d[L][0])]
        if not Lv:
            continue
        x = [1 / d[str(L)][0] ** 2 for L in Lv]
        b.plot(x, Lv, ls, marker=MK[name], ms=4.5, lw=1.2, color=PAL[name], mfc=PAL[name] if fill else "white",
               label=name if p == 1.0 else None)
b.set(yscale="log", xlabel=r"$J^2/\Delta_b^2$", ylabel="L",
      title="(b) Breakup points: p = 1 (filled), p = 0.8 (open)")
b.legend(loc="upper left", fontsize=8)
# (c) effective A(p) per criterion
c = ax[2]
for name in PAL:
    pv, Av, Ae = [], [], []
    for p in ps:
        f_ = out["fits"][name].get(str(p))
        if f_:
            pv.append(p), Av.append(f_["A"]), Ae.append(f_["A_err"])
    if pv:
        c.errorbar(pv, Av, Ae, fmt="-" + MK[name], ms=5, lw=1.2, color=PAL[name], label=name)
c.axhline(G1["fits"]["L>=32"]["A"], color=INK, lw=0.8, ls=":")
c.text(0.985, G1["fits"]["L>=32"]["A"], " G1", va="center", fontsize=8, color=INK, transform=c.get_yaxis_transform())
c.set(xlabel="occupation p", ylabel="fitted A in ln L_b = ln C + A J²/Δ²", yscale="log",
      title="(c) Effective A(p) per criterion")
fig.tight_layout()
fig.savefig(FIG, dpi=200)
print("figure:", FIG)
