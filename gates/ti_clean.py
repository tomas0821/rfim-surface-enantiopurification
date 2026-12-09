"""Gate for thermodynamic integration [A11]: the clean L x L torus (h = 0), simulated on the GPU with the production
grids and sweeps of stage2/ti_run.py, against Kaufman's exact finite-L free energy (code/kaufman.py).
Ordered branch from all-up (restricted up-basin: exact beta F_up = -ln Z + ln 2 below T_c); disordered branch from
random spins above T = 2.38. 4 independent copies per L give the statistical error.
Pass: every copy within 1.0 of exact and the copy mean within max(4 SE, 0.05) at every check temperature, for
L = 32, 64, 128 (the per-copy bound was added after an A100 run passed with one copy off by 6e6).
Output: results/ti_clean.json and the printed table.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from kaufman import log_Z  # noqa: E402
from mc_gpu import Batch, window  # noqa: E402
from ti import beta_F_high, beta_F_low, high_grid, low_grid  # noqa: E402

COPIES, SW_ORD, SW_HIGH = 4, 20_000, 50_000
CHECK_LOW, CHECK_HIGH = (1.5, 1.8, 2.0), (2.4, 2.6, 3.0)
out, ok, raw = {}, True, {}
for L in (32, 64, 128):
    N = L * L
    Tl = low_grid(2.1)
    bh = high_grid(1 / 2.38)
    Th = 1 / bh[1:]
    res = {}
    for br, Ts, start, sw in (("ord", Tl, "up", SW_ORD), ("high", Th, "hot", SW_HIGH)):
        B = len(Ts) * COPIES
        bt = Batch(L, np.zeros((B, N)), np.tile(Ts, COPIES), seed=L * 7 + len(br), compile=True).set_spins(start)
        r = bt.run(sw, every=10, block=1000)
        res[br] = window(r, sw // 2, sw)["E"].reshape(COPIES, len(Ts)) * N
    rows = []
    for c in range(COPIES):
        o = np.argsort(1 / Tl)
        fl = beta_F_low((1 / Tl)[o], res["ord"][c][o], -2.0 * N, [1 / T for T in CHECK_LOW])
        oh = np.argsort(1 / Th)
        fh = beta_F_high((1 / Th)[oh], res["high"][c][oh], N, [1 / T for T in CHECK_HIGH])
        rows.append(np.r_[fl, fh])
    rows = np.array(rows)
    raw[L] = dict(Tl=Tl, Th=Th, E_ord=res["ord"], E_high=res["high"], bF=rows)
    exact = np.array([-log_Z(L, 1 / T) + np.log(2) for T in CHECK_LOW] + [-log_Z(L, 1 / T) for T in CHECK_HIGH])
    d, se = rows.mean(0) - exact, rows.std(0, ddof=1) / np.sqrt(COPIES)
    # every copy must be finite and within 1.0 of exact (an outlier copy must not pass by inflating the SE)
    passed = bool(np.all(np.isfinite(rows)) and np.all(np.abs(rows - exact) < 1.0)
                  and np.all(np.abs(d) < np.maximum(4 * se, 0.05)))
    ok &= passed
    out[L] = dict(T=list(CHECK_LOW + CHECK_HIGH), diff=d.tolist(), se=se.tolist(), exact=exact.tolist(), passed=passed)
    print(f"L = {L:3d}: beta F (TI) - exact: " + "  ".join(f"T{T}: {x:+.3f}±{s:.3f}" for T, x, s in
                                                     zip(CHECK_LOW + CHECK_HIGH, d, se)) + f"  -> {'PASS' if passed else 'FAIL'}")
json.dump(out, open(os.path.join(HERE, "results", "ti_clean.json"), "w"), indent=1)
np.savez(os.path.join(HERE, "results", "ti_clean_raw.npz"),
         **{f"L{L}_{k}": v for L, d in raw.items() for k, v in d.items()})
print("TI clean gate " + ("PASSED" if ok else "FAILED"))
sys.exit(0 if ok else 1)
