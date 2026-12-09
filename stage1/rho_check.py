"""Referee round 1 (2026-12-07): does the l = 20 kink-line breakup law depend on rho only through Delta_eff at fixed l?

Compares the production l = 20 lines (rho = 0.1: W = 8, kappa = 0.8) with two rho = 0.025 sets (W = 32, kappa = 0.8 and
W = 8, kappa = 0.2; job 149581). Same estimator as s1_analyze.py: Delta_b(L) = median Delta* (P_FM = 1/2), bootstrap SE,
fit ln L_b = ln C + A / Delta_b^2 over L >= 128 with code/analysis.fit_breakup. Kept separate from s1_analyze.py so the
production report and its bootstrap errors stay byte-identical.
Writes stage1/analysis/rho_check.json and rho_check.txt.
Usage: python3 stage1/rho_check.py [results_dir]   (default stage1/results_hpc)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
from analysis import fit_breakup  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_hpc")
OUT = os.path.join(HERE, "analysis")
CFGS = ("lines_l20", "lines_l20_W32", "lines_l20_k0.2")
rng = np.random.default_rng(20261208)
NB = 400
REPORT, SUM = [], {}


def say(s=""):
    print(s)
    REPORT.append(s)


for name in CFGS:
    f = os.path.join(RES, f"{name}.jsonl")
    if not os.path.exists(f):
        say(f"{name}: no results in {RES}")
        continue
    rows = [json.loads(x) for x in open(f) if x.strip()]
    meta = rows[0]["meta"]
    Ls = sorted({r["L"] for r in rows})
    tab = {}
    for L in Ls:
        d = np.array([r["deff_star"] for r in rows if r["L"] == L])
        med = float(np.median(d))
        se = float(np.std([np.median(rng.choice(d, d.size)) for _ in range(NB)], ddof=1))
        tab[L] = dict(n=int(d.size), Delta_b=med, err=se, hk_b=med / rows[0]["s_eff"])
    fit = fit_breakup(Ls, [tab[L]["Delta_b"] for L in Ls], [tab[L]["err"] for L in Ls], nboot=2000) if len(Ls) >= 3 else None
    SUM[name] = dict(rho=meta["rho"], rho_actual=meta.get("rho_actual"), W=meta["W"], kappa=meta["kappa"], sizes=tab, fit=fit)
    line = "  ".join(f"L{L} (n={tab[L]['n']}): {tab[L]['Delta_b']:.3f}±{tab[L]['err']:.3f} [h_k {tab[L]['hk_b']:.2f}]" for L in Ls)
    fs = f"A = {fit['A']:.2f} ± {fit['A_err']:.2f}, C = {fit['C']:.1f} (ln C {fit['lnC']:.2f} ± {fit['lnC_err']:.2f})" if fit else "no fit"
    say(f"{name:16s} rho {meta['rho']:.3f} (W {meta['W']}, kappa {meta['kappa']}): {line}\n{'':16s} -> {fs}")

if "lines_l20" in SUM:
    ref = SUM["lines_l20"]["sizes"]
    for name in CFGS[1:]:
        if name not in SUM:
            continue
        say(f"\n{name} vs rho = 0.1 at equal L (difference in Delta_b, in units of the combined SE):")
        for L, t in SUM[name]["sizes"].items():
            if L in ref:
                r = ref[L]
                d = t["Delta_b"] - r["Delta_b"]
                say(f"  L = {L:4d}: {t['Delta_b']:.3f} vs {r['Delta_b']:.3f}  ({100 * d / r['Delta_b']:+.1f} %, "
                    f"{d / np.hypot(t['err'], r['err']):+.1f} SE)")
        # what the regime map would predict for L_b at a given Delta_eff with each fit
        f1, f2 = SUM["lines_l20"]["fit"], SUM[name]["fit"]
        if f1 and f2:
            for D in (0.86, 1.0, 1.3):
                l1 = (np.log(f1["C"]) + f1["A"] / D ** 2) / np.log(10)
                l2 = (np.log(f2["C"]) + f2["A"] / D ** 2) / np.log(10)
                say(f"  log10 L_b at Delta_eff {D}: {l1:.2f} (rho 0.1 fit) vs {l2:.2f} ({name} fit)")

os.makedirs(OUT, exist_ok=True)
json.dump(SUM, open(os.path.join(OUT, "rho_check.json"), "w"), default=float, indent=1)
open(os.path.join(OUT, "rho_check.txt"), "w").write("\n".join(REPORT) + "\n")
