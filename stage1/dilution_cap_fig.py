"""Cap on the spontaneous |ee_s| versus (p, Δ_eff), with Δ_eff measured against the diluted wall stiffness
(plan §6 figure 5; kill-panel item K2).

Stiffness: the T = 0 domain-wall tension σ_0(p) of the site-diluted square lattice, computed exactly by min-cut on the
Stage 1 vacancy sets (configs dil_gauss_p*, k = 0..9, same seeds): fix the occupied sites of column x = 0 to +1 and of
column x = L/2 to -1 (field ±50 J, no other field), take the exact ground state, count broken occupied bonds n_b
(two walls on the torus), σ_0 = 2J n_b / (2L). σ_0(1) = 2J exactly.
Imry-Ma at T = 0: a domain of size R gains ~ sqrt(p) Δ_eff R (fields only on occupied sites; Δ_eff is per occupied site,
code/disorder.py) and pays σ_0(p) R, so the exponent of the breakup law ln L_b = ln C + A/Δ_eff² should scale as
A(p)/A(1) = κ²/p, κ = σ_0(p)/σ_0(1). The prefactor C is not predicted (it grows with the vacancy-cluster scale), which
is why a fixed-L comparison of Δ_b mixes the two; the test is on A, fitted over L = 128/256/512 at every p.
Criterion [A6]: domain(5 %), the median over realisations of the first Δ_eff where the largest minority domain holds
≥ 5 % of the largest cluster; fit as in stage1/s1_analyze.py (code/analysis.fit_breakup, bootstrap errors).
Data: p < 1 from stage1/analysis/s1_summary.json ('dilution'); p = 1 from the same grid task run on the full lattice
(stage1/p1_grid.py → stage1/results_local/dil_*_p1.0.jsonl). Run with ~/.venvs/rfim/bin/python.
Writes stage1/analysis/sigma0_dilution.json and figures/stage1_dilution_cap.png.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stage1 as S  # noqa: E402
import disorder as D  # noqa: E402
from rfim_gs import ground_state, square_bonds  # noqa: E402
from analysis import crossing, fit_breakup  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, MUTED = "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5})
SUMF = os.path.join(HERE, "analysis", "s1_summary.json")
SIGF = os.path.join(HERE, "analysis", "sigma0_dilution.json")
PS = (1.0, 0.9, 0.8, 0.7)


def sigma0(L, p, k):
    if p == 1.0:
        occ = np.ones(L * L, bool)
    else:
        cfg = S.CONFIGS[f"dil_gauss_p{p}"]
        occ = D.build(L, S.seed_of(cfg, L, k), **cfg["build"]).occ
    bi, bj = square_bonds(L)
    x = np.arange(L * L) % L
    h = np.zeros(L * L)
    h[(x == 0) & occ] = 50.0
    h[(x == L // 2) & occ] = -50.0
    s, _, _ = ground_state(L, h, occ=occ, bonds=(bi, bj))
    nb = int(((s[bi] != s[bj]) & occ[bi] & occ[bj]).sum())
    return 2.0 * nb / (2 * L)


if os.path.exists(SIGF):
    SIG = {float(k): v for k, v in json.load(open(SIGF)).items()}
else:
    SIG = {}
    for p in PS:
        res = {}
        for L in (256, 512):
            v = [sigma0(L, p, k) for k in range(10 if p < 1 else 1)]
            res[L] = (float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
        SIG[p] = res
        print(f"p = {p}: σ_0 = " + ", ".join(f"L {L}: {m:.4f} ± {e:.4f}" for L, (m, e) in res.items()))
    json.dump({str(p): {str(L): v for L, v in r.items()} for p, r in SIG.items()}, open(SIGF, "w"), indent=1)
kappa = {p: SIG[p]["512" if "512" in SIG[p] else 512][0] / 2.0 for p in PS}
print("κ(p) = σ_0(p)/σ_0(1), L = 512: " + ", ".join(f"p {p}: {kappa[p]:.3f}" for p in PS))

SUM = json.load(open(SUMF))
LS = (128, 256, 512)
rng = np.random.default_rng(20261207)


def med_se(v, nb=400):  # as stage1/s1_analyze.py
    v = np.asarray(v, float)
    return float(np.median(v)), float(np.std([np.median(rng.choice(v, v.size)) for _ in range(nb)], ddof=1))


def p1_grid(fam):
    rows = [json.loads(x) for x in open(os.path.join(HERE, "results_local", f"dil_{fam}_p1.0.jsonl"))]
    res = {}
    for L in LS:
        R = [r for r in rows if r["L"] == L]
        if not R:
            continue
        g = np.array(R[0]["grid_Deff"])
        c = np.array([crossing(g, r["big_min_frac"], 0.05) for r in R])
        c = np.where(np.isnan(c), g[-1] * 1.5, c)
        am = np.array([r["am"] for r in R]).mean(0)
        res[str(L)] = dict(n=len(R), grid=g.tolist(), am=am.tolist(), d5=med_se(c), am_half=float(crossing(g, am, 0.5)))
    Ls = [L for L in LS if str(L) in res]
    fit = fit_breakup(Ls, [res[str(L)]["d5"][0] for L in Ls], [res[str(L)]["d5"][1] for L in Ls], nboot=2000) \
        if len(Ls) >= 3 else None
    return dict(sizes=res, fit=fit)


DATA = {}
for fam in ("gauss", "lines_l20"):
    DATA[(fam, 1.0)] = p1_grid(fam)
    for p in PS[1:]:
        DATA[(fam, p)] = SUM["dilution"][f"dil_{fam}_p{p}"]
FAMS = (("gauss", "o", "points", "-"), ("lines_l20", "s", "lines ℓ = 20", "--"))

fig, ax = plt.subplots(1, 3, figsize=(13.6, 4.1))
a = ax[0]
for fam, mk, lab, ls in FAMS:
    for j, p in enumerate(PS):
        d = DATA[(fam, p)]["sizes"]["512"]
        a.plot(d["grid"], d["am"], color=PAL[j], ls=ls, lw=1.4, label=f"p = {p}, {lab}")
a.set_xscale("log")
a.set_xlim(0.04, 2.5)
a.set_ylim(-0.02, 1.03)
a.set_xlabel("$\\Delta_{\\rm eff}/J$ (per occupied site)")
a.set_ylabel("spontaneous ⟨|ee$_s$|⟩ at T = 0 (largest cluster)")
a.set_title("cap on |ee$_s$|, L = 512", fontsize=9)
a.legend(fontsize=6.8, loc="lower left", ncol=2)

b = ax[1]
xl = np.log(np.array([100, 600.0]))
for fam, mk, lab, ls in FAMS:
    for j, p in enumerate(PS):
        dd = DATA[(fam, p)]
        Ls = [L for L in LS if str(L) in dd["sizes"]]
        d5 = np.array([dd["sizes"][str(L)]["d5"] for L in Ls])
        y, e = 1 / d5[:, 0] ** 2, 2 * d5[:, 1] / d5[:, 0] ** 3
        b.errorbar(np.log(Ls), y, e, fmt=mk, color=PAL[j], mfc=PAL[j] if fam == "gauss" else "white", ms=5)
        f = dd["fit"]
        if f:
            b.plot(xl, (xl - f["lnC"]) / f["A"], color=PAL[j], ls=ls, lw=1.0)
b.set_yscale("log")
b.set_xticks(np.log(LS))
b.set_xticklabels([str(L) for L in LS])
b.set_xlabel("L (log scale)")
b.set_ylabel("$J^2/\\Delta_b^2$  (domain 5 %)")
b.set_title("breakup law ln L = ln C + A/Δ_b², per p", fontsize=9)
b.text(0.03, 0.97, "filled: points; open: lines ℓ = 20\ncolour: p as in the left panel", transform=b.transAxes,
       fontsize=7, color=MUTED, va="top")

c = ax[2]
pp = np.array(PS)
out = {}
for fam, mk, lab, ls in FAMS:
    A = np.array([DATA[(fam, p)]["fit"]["A"] if DATA[(fam, p)]["fit"] else np.nan for p in PS])
    Ae = np.array([DATA[(fam, p)]["fit"]["A_err"] if DATA[(fam, p)]["fit"] else np.nan for p in PS])
    Cs = np.array([DATA[(fam, p)]["fit"]["C"] if DATA[(fam, p)]["fit"] else np.nan for p in PS])
    r = A / A[0]
    re = r * np.sqrt((Ae / A) ** 2 + (Ae[0] / A[0]) ** 2)
    col = PAL[0] if fam == "gauss" else PAL[1]
    c.errorbar(pp + (0.006 if fam != "gauss" else 0), r, re, fmt=mk, color=col, mfc=col if fam == "gauss" else "white", ms=5.5, label=f"A(p)/A(1), {lab}")
    out[fam] = dict(A={str(p): [float(x), float(y)] for p, x, y in zip(PS, A, Ae)}, C={str(p): float(x) for p, x in zip(PS, Cs)},
                    ratio={str(p): [float(x), float(y)] for p, x, y in zip(PS, r, re)},
                    d5={str(p): {L: DATA[(fam, p)]["sizes"][L]["d5"] for L in DATA[(fam, p)]["sizes"]} for p in PS})
    print(f"{fam:10s} A " + ", ".join(f"p {p}: {x:.3f}±{y:.3f} (C {cc:.1f})" for p, x, y, cc in zip(PS, A, Ae, Cs))
          + " | A(p)/A(1) " + ", ".join(f"{x:.3f}±{y:.3f}" for x, y in zip(r, re)))
kk = np.array([kappa[p] for p in PS])
c.plot(pp, kk ** 2 / pp, "-", color=INK, lw=1.2, label="κ²/p  (Imry–Ma, min-cut wall tension)")
c.plot(pp, kk ** 2, ":", color=GREY, lw=1.0, label="κ²")
c.plot(pp, [kappa[p] for p in PS], "^", color=INK, ms=4, label="κ = σ₀(p)/σ₀(1) (min-cut)")
c.set_yscale("log")
c.set_ylim(0.008, 1.5)
c.set_xlabel("site occupation p")
c.set_ylabel("ratio to p = 1")
c.set_title("exponent of the breakup law vs wall tension", fontsize=9)
c.legend(fontsize=6.8, loc="lower right")
print("κ²/p: " + ", ".join(f"p {p}: {kappa[p] ** 2 / p:.4f}" for p in PS))
fig.text(0.01, 0.005, "Exact T = 0 ground states on the largest cluster (L = 128/256/512: 600/400/150 realisations per p; "
         "same field seeds at every p). σ₀(p): exact T = 0 wall tension of the diluted lattice by min-cut (10 vacancy sets, "
         "L = 512): κ = " + ", ".join(f"{kappa[p]:.3f}" for p in PS[1:]) + " at p = 0.9, 0.8, 0.7.\nLeft panel cut at Δ_eff = 2.5: "
         "beyond it, kink-line ground states are degenerate (walls free to move in field-free terraces) and |m| depends on "
         "the solver's tie-break; the domain(5 %) medians move ≤ 0.5 % between the two extreme tie-breaks.",
         fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(os.path.join(ROOT, "figures", "stage1_dilution_cap.png"), dpi=200)
json.dump(dict(kappa={str(p): kappa[p] for p in PS}, sigma0={str(p): SIG[p] for p in PS}, **out),
          open(os.path.join(HERE, "analysis", "dilution_cap.json"), "w"), indent=1)
print("figure: figures/stage1_dilution_cap.png; summary: stage1/analysis/dilution_cap.json")
