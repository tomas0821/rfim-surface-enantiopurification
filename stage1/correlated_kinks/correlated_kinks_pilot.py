"""Pilot for referee point R2.4: does a correlation between the signs of kink segments move the T = 0 breakup?

Geometry as in the paper (steps every W = 8 rows along [10], blocks of ell sites, kinked with probability q = 0.8,
random offset per step); only the SIGNS of the kinked blocks change:
  indep     independent signs (the paper's model)
  markov c  sign chain along each step over the kinked blocks, <s_n s_n+1> = c   (c = -0.5 anti-, +0.5 correlated)
  alt       strictly alternating kinked blocks (c = -1): a step that keeps its mean direction
  stack n   n neighbouring steps share blocks, signs and offset (steps that wander together)
  stack4alt alternating signs, 4 neighbouring steps share the pattern
Prediction: Delta_eff^2 -> rho ell h_k^2 (1+c)/(1-c) n for L_b >> ell, i.e. h_b ratio sqrt((1-c)/((1+c) n)).
Median breakup field h_k (|threshold| of the exact ground state, Dinkelbach) with bootstrap standard errors.
L = 256 follow-up: add the argument 256 (ell = 20 only, 60 realizations, four models).
Run: nice -n 10 ~/.venvs/rfim/bin/python reviews/revision_r1/correlated_kinks_pilot.py [workers]
"""
import json, os, sys, time, zlib
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "pilot"))
from rfim_gs import delta_star  # noqa: E402
W, Q = 8, 0.8
MODELS = {"indep": (0.0, 1), "markov-0.5": (-0.5, 1), "markov+0.5": (0.5, 1), "alt": (-1.0, 1),
          "stack2": (0.0, 2), "stack4": (0.0, 4), "stack4alt": (-1.0, 4)}
SIZES = {64: 300, 128: 200}
ELLS = (5, 20)


def pattern(L, ell, c, n, rng):
    h = np.zeros((L, L)); nb = -(-L // ell)
    for g in range(0, L // W, n):
        kink = rng.random(nb) < Q
        s = np.empty(nb); s[0] = rng.choice((-1.0, 1.0))
        flip = rng.random(nb) < (1 - c) / 2
        for i in range(1, nb):      # chain advances only at kinked blocks
            s[i] = s[i - 1] if not kink[i] else (-s[i - 1] if flip[i] else s[i - 1])
        seq = np.roll(np.repeat(np.where(kink, s, 0.0), ell)[:L], rng.integers(L))
        for k in range(g, min(g + n, L // W)):
            h[k * W] = seq
    return h.ravel()


def one(a):
    name, L, ell, k = a
    rng = np.random.default_rng([20261222, zlib.crc32(name.encode()), L, ell, k])
    t = time.process_time()
    z = pattern(L, ell, *MODELS[name], rng)
    try:
        lam, _ = delta_star(L, z, lam0=1.0)
    except RuntimeError as e:      # all kinked blocks carry one sign: the field never breaks this sample
        if "no breakup" not in str(e):
            raise
        lam = np.inf
    return name, L, ell, float(lam), abs(z.sum()) / L, time.process_time() - t


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    t0 = time.time()
    big = "256" in sys.argv[2:]
    if big:
        SIZES, ELLS = {256: 60}, (20,)
        MODELS = {m: MODELS[m] for m in ("indep", "alt", "stack4", "stack4alt")}
    tasks = [(m, L, e, k) for L in SIZES for e in ELLS for m in MODELS for k in range(SIZES[L])]
    res = {}
    with ProcessPoolExecutor(nw) as ex:
        for name, L, ell, lam, net, cpu in ex.map(one, tasks, chunksize=10):
            res.setdefault((ell, L, name), []).append((lam, net, cpu))
    rng = np.random.default_rng(1); out = []
    base = {}
    for key in sorted(res, key=lambda k: (k[0], k[1], list(MODELS).index(k[2]))):
        x = np.array(res[key]); lam = x[:, 0]
        b = np.median(lam[rng.integers(len(lam), size=(1000, len(lam)))], axis=1).std()
        m = float(np.median(lam))
        if key[2] == "indep": base[key[:2]] = (m, b)
        m0, b0 = base[key[:2]]
        r = m / m0; er = r * np.hypot(b / m, b0 / m0)
        c, n = MODELS[key[2]]
        pred = float("inf") if c == -1 else np.sqrt((1 - c) / ((1 + c) * n))
        out.append(dict(ell=key[0], L=key[1], model=key[2], n=len(lam), hb=m, err=float(b), ratio=r, ratio_err=float(er),
                        ratio_pred=pred, frac_local=float((lam >= 2).mean()), cpu_s=float(x[:, 2].mean())))
        o = out[-1]
        print(f"ell {o['ell']:2d} L {o['L']:4d} {o['model']:11s} n {o['n']} (never {int(np.isinf(lam).sum())}) h_b {m:.3f} +- {b:.3f}  ratio {r:.3f} +- {er:.3f}"
              f" (asympt. {pred:.2f})  frac h*>=2J {o['frac_local']:.2f}  cpu {o['cpu_s']:.2f} s")
    print(f"wall {time.time() - t0:.0f} s, cpu {sum(np.array(v)[:, 2].sum() for v in res.values()):.0f} s")
    json.dump(out, open(os.path.join(HERE, "correlated_kinks_pilot_L256.json" if big else "correlated_kinks_pilot.json"), "w"), indent=1)
