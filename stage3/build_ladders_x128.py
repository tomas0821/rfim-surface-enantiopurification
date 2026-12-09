"""Extended PT ladders for the L = 128 kink-line rerun (referee round 3, R1 M3; reviews/reserve.md 2026-12-08).

The Stage 2 ladders for main_lines_l20_p1.0_D1.1|128 and D1.3|128 stop at T = 1.5, so most melting temperatures at
L = 128 are extrapolated below the ladder (linear in beta, biased high). This extends them down to T = 0.8, as the
L = 256 ladder already does, so the crossings are measured.

  T >= 1.5: the existing ladder points, unchanged (their acceptance was >= 0.53 in job 149515).
  T <  1.5: points inserted evenly in beta until d beta * sigma_E <= kappa (0.8), sigma_E(T) from the ordered-branch
            TI rows at L = 128 (stage2/results_pt/ti.jsonl, branch 'ord') x MARGIN for the walls of the stripe branch
            (1.3 here; 1.2 gave a lowest acceptance of 0.19 at T = 0.8 for L = 256).
Writes stage2/pt_ladders_x128.json: a copy of stage2/pt_ladders.json with those two entries replaced. Use it with
PT_LADDERS=<that file> for pt_run.py and ti_run.py; the default ladders file is not touched.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S2 = os.path.join(ROOT, "stage2")
SRC, DST = os.path.join(S2, "pt_ladders.json"), os.path.join(S2, "pt_ladders_x128.json")
CFGS = ("main_lines_l20_p1.0_D1.1", "main_lines_l20_p1.0_D1.3")
LO, KAPPA, MARGIN = 0.8, 0.8, 1.3

ordr = {}
for x in open(os.path.join(S2, "results_pt", "ti.jsonl")):
    r = json.loads(x)
    if r["branch"] == "ord" and r["L"] == 128 and r["config"] in CFGS:
        ordr.setdefault(r["config"], []).append(r)

LAD = json.load(open(SRC))
for cfg in CFGS:
    old = LAD[f"{cfg}|128"]["T"]
    O = ordr[cfg]
    To = np.array(O[0]["T"])
    n = O[0]["n_occ"]
    so = n * np.sqrt(np.maximum(np.mean([np.array(r["E2"]) - np.array(r["E"]) ** 2 for r in O], 0), 1e-12)) * MARGIN
    order = np.argsort(To)
    To, lsig = To[order], np.log(so[order])
    sig = lambda T: float(np.exp(np.interp(T, To, lsig)))  # noqa: E731
    base = [LO] + [float(t) for t in To if LO + 1e-9 < t < old[0] - 1e-9] + [old[0]]
    lad = [base[0]]
    for t1 in base[1:]:
        t0 = lad[-1]
        k = int(np.ceil((1 / t0 - 1 / t1) * max(sig(t0), sig(t1)) / KAPPA))
        lad += [float(1 / b) for b in np.linspace(1 / t0, 1 / t1, k + 1)[1:]]
    lad[-1] = old[0]
    new = [round(t, 6) for t in lad[:-1]] + list(old)
    assert all(b > a for a, b in zip(new, new[1:])), "ladder not increasing"
    LAD[f"{cfg}|128"] = dict(T=new, kappa=KAPPA, base=LAD[f"{cfg}|128"].get("base"),
                             note=f"extended to T = {LO}: below {old[0]} sigma_E from L = 128 TI 'ord' rows x {MARGIN}; "
                                  f"the Stage 2 points above, unchanged")
    print(f"{cfg}|128: M = {len(new)} ({len(new) - len(old)} new below T = {old[0]}), T {new[0]:.3f}-{new[-1]:.3f}; "
          f"sigma_E(0.8) {sig(LO):.0f}, sigma_E(1.5) {sig(old[0]):.0f}")
json.dump(LAD, open(DST, "w"), indent=1)
print("wrote", DST)
