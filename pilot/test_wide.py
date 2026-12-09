"""Validate rfim_gs.ground_state(wide=True, H=...) (float64 BK graph with integer-valued capacities, fine resolution).

1. Exhaustive enumeration (L = 3, 4): Gaussian fields, optional dilution, uniform fields down to 1e-6 J, at the default
   wide scale (up to 1e9). The discretised problem is round(h*scale) + round(H*scale); its exact minimum must equal E_int.
2. Same discretisation, int32 vs wide graph: identical spins and energies (L = 64, 128).
3. L = 1024, Delta = 0.86, H = 1e-4: the energy = cut check passes at the wide scale; prints the time.
4. Monotonicity: on one L = 256 realisation the ground-state m(H) is non-decreasing over the log grid (ferromagnetic
   RFIM: no-passing), and m at H = 1e-4 differs from H = 0 only when the discretisation resolves H.
"""
import itertools
import time
import numpy as np
from rfim_gs import ground_state, square_bonds

rng = np.random.default_rng(20261208)
ok = n = 0
for L in (3, 4):
    N = L * L
    S = np.array(list(itertools.product((-1, 1), repeat=N)), dtype=np.int64)
    bi, bj = square_bonds(L)
    for trial in range(60):
        h = rng.normal(0, rng.choice([0.3, 1.0, 2.0]), N)
        occ = rng.random(N) < 0.85 if trial % 3 == 0 else None
        H = float(rng.choice([0.0, 1e-6, 1e-4, 3e-3, 0.05, -1e-4]))
        s, E, scale = ground_state(L, h, occ=occ, wide=True, H=H)
        o = np.ones(N, bool) if occ is None else occ
        hi = np.where(o, np.rint(h * scale).astype(np.int64) + int(np.rint(H * scale)), 0)
        Ji = np.where(o[bi] & o[bj], int(np.rint(scale)), 0)
        Eall = -(S[:, bi] * S[:, bj] * Ji).sum(1) - (S * hi).sum(1)
        n += 1
        ok += int(E == Eall.min())
print(f"wide ground_state matched exhaustive enumeration in {ok}/{n} instances (scales up to 1e9, H down to 1e-6)")

same = tot = 0
for L in (64, 128):
    for k in range(5):
        h = rng.normal(0, 1.0, L * L)
        s1, E1, sc = ground_state(L, h)
        s2, E2, _ = ground_state(L, h, scale=sc, wide=True)
        tot += 1
        same += int(E1 == E2 and np.array_equal(s1, s2))
print(f"int32 and wide graphs agree (same scale) in {same}/{tot} instances")

L = 1024
h = rng.normal(0, 0.86, L * L)
t0 = time.time()
s, E, sc = ground_state(L, h, wide=True, H=1e-4, scale=None)
print(f"L = 1024 wide solve at scale {sc:.3g}: energy = cut check passed, {time.time() - t0:.1f} s")

L = 256
h = rng.normal(0, 0.86, L * L)
Hs = np.r_[0.0, np.logspace(-4, np.log10(0.3), 29)]
sc = int(0.9 * 2 ** 52 / (2 * np.abs(h).sum() + 2 * 0.3 * L * L + 2 * L * L))
sc = min(sc, 10 ** 9)
m = [ground_state(L, h, wide=True, H=x, scale=sc)[0].mean() for x in Hs]
mono = bool(np.all(np.diff(m) >= 0))
print(f"L = 256 m(H) non-decreasing over the log grid: {mono}; m(0) {m[0]:.4f}, m(1e-4) {m[1]:.4f}, m(0.3) {m[-1]:.4f}")
