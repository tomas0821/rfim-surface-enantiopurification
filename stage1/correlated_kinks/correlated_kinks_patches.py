"""Size of the first reversal at the breakup threshold (R2.4): minority fraction of the exact ground state at h = 1.0005 h*, L = 256, ell = 20,
100 realizations per model (same seeds as correlated_kinks_run.py)."""
import os, sys, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import correlated_kinks_pilot as C
from rfim_gs import ground_state
MODELS = dict(C.MODELS); L, ELL, N = 256, 20, 100
def f(a):
    name, k = a
    z = C.pattern(L, ELL, *MODELS[name], np.random.default_rng([20261222, zlib.crc32(name.encode()), L, ELL, k]))
    lam, _ = C.delta_star(L, z, lam0=1.0)
    s = ground_state(L, 1.0005 * lam * z)[0]; return name, min(np.mean(s > 0), np.mean(s < 0))
if __name__ == "__main__":
    r = {}
    with ProcessPoolExecutor(8) as ex:
        for n, v in ex.map(f, [(m, k) for m in ("indep", "alt", "stack4", "stack4alt") for k in range(N)], chunksize=5): r.setdefault(n, []).append(v)
    for n, v in r.items(): print(f"L={L} {n:10s} n={len(v)} reversed fraction: median {np.median(v):.3f} quartiles {np.percentile(v,25):.3f} {np.percentile(v,75):.3f} zero: {np.sum(np.array(v)==0)}")
