"""PT ladders for the Stage 3 L = 256 finite-T test (test of the σ(T) correction behind the regime map's dashed line).

No L = 256 data exist, so σ_E(T) (total-energy standard deviation) is taken from L = 128 and scaled by sqrt(N): x 2.
  T >= the plain-run range (1.5 main, 1.75 weak): plain cold-start rows (stage2/results_hpc main/weak.jsonl)
  T below it: the ordered-branch TI rows at L = 128 (stage2/results_pt/ti.jsonl, branch 'ord')
then x 1.2 as a margin for the walls of the stripe branch. Points are inserted evenly in beta until
d beta * σ_E <= kappa (0.8), as in pt_run.py --build-ladders. Adds '<config>|256' entries to stage2/pt_ladders.json.

Ranges (ansatz T* at L = 256 in brackets): kink lines Δ_eff 1.1: 0.8-2.2 (0.73); weak lines 0.75: 1.2-2.3 (1.41);
weak points 0.5: 1.2-2.4 (1.35).
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S2 = os.path.join(ROOT, "stage2")
LADDERS = os.path.join(S2, "pt_ladders.json")
RANGES = {"main_lines_l20_p1.0_D1.1": (0.8, 2.2), "weak_lines_l20_D0.75": (1.2, 2.3), "weak_gauss_D0.5": (1.2, 2.4)}
KAPPA, MARGIN, SCALE = 0.8, 1.2, 2.0

plain = {}
for s in ("main", "weak"):
    for x in open(os.path.join(S2, "results_hpc", f"{s}.jsonl")):
        r = json.loads(x)
        if r["start"] == "cold" and r["L"] == 128 and r["config"] in RANGES:
            plain.setdefault(r["config"], []).append(r)
ordr = {}
for x in open(os.path.join(S2, "results_pt", "ti.jsonl")):
    r = json.loads(x)
    if r["branch"] == "ord" and r["L"] == 128 and r["config"] in RANGES:
        ordr.setdefault(r["config"], []).append(r)

LAD = json.load(open(LADDERS))
for cfg, (lo, hi) in RANGES.items():
    P, O = plain[cfg], ordr[cfg]
    Tp = np.array(P[0]["T"])
    n = P[0]["n_occ"]
    sp = n * np.sqrt(np.maximum(np.mean([np.array(r["E2"]) - np.array(r["E"]) ** 2 for r in P], 0), 1e-12))
    To = np.array(O[0]["T"])
    so = n * np.sqrt(np.maximum(np.mean([np.array(r["E2"]) - np.array(r["E"]) ** 2 for r in O], 0), 1e-12))
    keep = To < Tp.min() - 1e-9
    Tg = np.r_[To[keep], Tp]
    sg = np.r_[so[keep], sp] * SCALE * MARGIN
    order = np.argsort(Tg)
    Tg, lsig = Tg[order], np.log(sg[order])
    sig = lambda T: float(np.exp(np.interp(T, Tg, lsig)))  # noqa: E731
    base = [lo] + [float(t) for t in Tg if lo + 1e-9 < t < hi - 1e-9] + [hi]
    lad = [base[0]]
    for t1 in base[1:]:
        t0 = lad[-1]
        k = int(np.ceil((1 / t0 - 1 / t1) * max(sig(t0), sig(t1)) / KAPPA))
        lad += [float(1 / b) for b in np.linspace(1 / t0, 1 / t1, k + 1)[1:]]
    lad[-1] = hi
    LAD[f"{cfg}|256"] = dict(T=[round(t, 6) for t in lad], kappa=KAPPA, base=[round(b, 6) for b in base],
                             note="Stage 3: sigma_E from L = 128 x 2 x 1.2 (plain cold rows; TI 'ord' rows below)")
    print(f"{cfg}|256: M = {len(lad)}, T {lad[0]:.3f}-{lad[-1]:.3f}; sigma_E(lo) {sig(lo):.0f}, sigma_E(hi) {sig(hi):.0f}")
json.dump(LAD, open(LADDERS, "w"), indent=1)
