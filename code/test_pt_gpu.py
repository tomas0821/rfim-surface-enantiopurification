"""Tests for code/pt_gpu.py (replica exchange in T on the GPU kernel).   python3 test_pt_gpu.py [--quick]

1. Bookkeeping: after many exchanges slot is a permutation per realisation, temp_of its inverse, and every system's
   Batch temperature is the one its replica holds; with equal temperatures every exchange is accepted.
2. Exact enumeration on 4 x 4 lattices (2^16 states): three disorder cases (Gaussian fields; 25 % vacancies plus
   fields; a row-aligned kink-line-like pattern) on an 8-temperature ladder down to T = 0.7. 400 independent PT chains
   of the same realisation; per-temperature <m>, <|m|>, <m^2>, <E>, <E^2> against the exact Boltzmann averages.
   Pass: every |z| < 4.5 and chi^2/n < 1.6 (120 comparisons).
3. Negative controls, which must FAIL the same comparison: (a) observables gathered per system instead of per
   temperature (the likeliest bookkeeping bug); (b) the exchange rule with its sign flipped, swaps every sweep.
"""
import sys
import time

import numpy as np
import torch

from pt_gpu import PT

QUICK = "--quick" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
L = 4
N = L * L
TS = np.array([0.7, 0.9, 1.1, 1.4, 1.7, 2.1, 2.6, 3.2])
KEYS = ("m", "am", "m2", "E", "E2")


def cases():
    rng = np.random.default_rng(20261207)
    a = rng.normal(0, 1.0, N)
    occ_b = np.ones(N, bool)
    occ_b[rng.choice(N, 4, replace=False)] = False
    b = rng.normal(0, 0.7, N)
    c = 0.1 * rng.normal(0, 1.0, N)
    c[4:8] += 0.8  # row 1: a +h kink segment
    c[12:14] -= 0.8  # row 3: a shorter -h segment
    return {"gauss": (a, np.ones(N, bool)), "vacancies": (b, occ_b), "line": (c, np.ones(N, bool))}


def exact(h, occ, Ts, J=1.0):
    idx = np.arange(2 ** N, dtype=np.int64)
    s = (((idx[:, None] >> np.arange(N)) & 1) * 2 - 1).astype(float) * occ  # vacancies: uniform duplicates, harmless
    S = s.reshape(-1, L, L)
    bonds = (S * np.roll(S, -1, 1)).sum((1, 2)) + (S * np.roll(S, -1, 2)).sum((1, 2))
    n = occ.sum()
    Etot = -J * bonds - (s * h).sum(1)
    m, E = s.sum(1) / n, Etot / n
    out = {k: [] for k in KEYS}
    for T in Ts:
        w = np.exp(-(Etot - Etot.min()) / T)
        w /= w.sum()
        for k, x in (("m", m), ("am", np.abs(m)), ("m2", m * m), ("E", E), ("E2", E * E)):
            out[k].append(float((w * x).sum()))
    return {k: np.array(v) for k, v in out.items()}


def run_pt(h, occ, nchain, sweeps, ex_every=10, broken=None, seed=1):
    pt = PT(L, np.tile(h, (nchain, 1)), TS, occ=np.tile(occ, (nchain, 1)), device=DEV, seed=seed)
    if broken == "sign":
        pt._sign = -1.0
    if broken == "gather":
        pt.gather = lambda x: x.view(pt.R, pt.M)
    pt.set_spins("hot")
    res = pt.run(sweeps, every=10, block=sweeps // 10, ex_every=ex_every)
    pt.check()
    w = {k: res[k][2:].mean(0) for k in KEYS}  # discard the first 20 %
    return w, pt.diagnostics()


def compare(w, ex):
    z = []
    for k in KEYS:
        mu, se = w[k].mean(0), w[k].std(0, ddof=1) / np.sqrt(w[k].shape[0])
        z.append((mu - ex[k]) / np.maximum(se, 1e-12))
    return np.array(z)


def main():
    t0 = time.perf_counter()
    ok = True
    # 1. bookkeeping
    rng = np.random.default_rng(3)
    pt = PT(8, rng.normal(0, 1, (5, 64)), np.linspace(1.0, 3.0, 7), device=DEV, seed=5).set_spins("hot")
    for _ in range(200):
        pt.bt.sweep(1)
        pt.exchange(pt.bt.measure()[1])
    pt.check()
    perm_moved = int((pt.slot != torch.arange(7, device=pt.dev)).any(1).sum())
    eq = PT(8, rng.normal(0, 1, (3, 64)), np.array([2.0, 2.0 + 1e-12, 2.0 + 2e-12]), device=DEV, seed=6).set_spins("hot")
    for _ in range(20):
        eq.exchange(eq.bt.measure()[1])
    all_acc = bool(np.allclose(eq.diagnostics()["acc"], 1.0))
    print(f"1. bookkeeping: invariants hold after 200 exchanges ({perm_moved}/5 realisations permuted); "
          f"equal temperatures accept every exchange: {all_acc}")
    ok &= all_acc and perm_moved > 0
    # 2. exact
    nchain, sweeps = (100, 2000) if QUICK else (400, 10_000)
    zs = []
    for name, (h, occ) in cases().items():
        ex = exact(h, occ, TS)
        for exe in (10, 1):  # exchange every 10 sweeps (Stage 2) and every sweep (extended-ladder reruns)
            w, dg = run_pt(h, occ, nchain, sweeps, ex_every=exe)
            z = compare(w, ex)
            zs.append(z)
            print(f"2. {name:9s} ex_every {exe:2d}: max |z| {np.abs(z).max():.2f}, chi2/n {np.mean(z ** 2):.2f}; acceptance "
              f"{' '.join(f'{a:.2f}' for a in dg['acc'])}; round trips per chain {dg['trips'].mean():.1f}")
    z = np.concatenate([x.ravel() for x in zs])
    passed = np.abs(z).max() < 4.5 and np.mean(z ** 2) < 1.6
    print(f"   all {z.size} comparisons: max |z| {np.abs(z).max():.2f}, chi2/n {np.mean(z ** 2):.2f} -> "
          f"{'PASS' if passed else 'FAIL'}")
    ok &= passed
    # 3. negative controls on the Gaussian case
    h, occ = cases()["gauss"]
    ex = exact(h, occ, TS)
    for broken, exe in (("gather", 10), ("sign", 1)):
        w, _ = run_pt(h, occ, nchain, sweeps, ex_every=exe, broken=broken, seed=11)
        zc = compare(w, ex)
        caught = np.abs(zc).max() >= 4.5 or np.mean(zc ** 2) >= 1.6
        print(f"3. negative control '{broken}': max |z| {np.abs(zc).max():.1f}, chi2/n {np.mean(zc ** 2):.1f} -> "
              f"{'caught' if caught else 'NOT CAUGHT'}")
        ok &= caught
    print(f"{'all PT tests passed' if ok else 'PT TESTS FAILED'} ({time.perf_counter() - t0:.0f} s, {DEV})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
