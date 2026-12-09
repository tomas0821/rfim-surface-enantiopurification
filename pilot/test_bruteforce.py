"""Validate rfim_gs.ground_state against exhaustive enumeration (L = 3, 4; 2^9 / 2^16 states).

Covers what Stage 1 needs: Gaussian point fields, dilution, weakened / cut bonds (J' on step rows),
line-correlated same-sign fields, and a uniform miscut field. Exact integer comparison.
Also checks delta_star against enumeration of the ratio min_c 2*broken / gain.
"""
import itertools
import numpy as np
from rfim_gs import ground_state, square_bonds, delta_star

rng = np.random.default_rng(20261207)


def all_states(N):
    return np.array(list(itertools.product((-1, 1), repeat=N)), dtype=np.int64)


def brute_min(L, hi, Ji, occ, S):
    bi, bj = square_bonds(L)
    Jm = np.where(occ[bi] & occ[bj], Ji, 0)
    hm = np.where(occ, hi, 0)
    E = -(S[:, bi] * S[:, bj] * Jm).sum(1) - (S * hm).sum(1)
    return E.min()


n = 0
for L in (3, 4):
    S = all_states(L * L)
    N = L * L
    bi, bj = square_bonds(L)
    for trial in range(150):
        kind = trial % 5
        occ = np.ones(N, bool)
        J = np.ones(2 * N)
        if kind == 0:
            h = rng.normal(0, rng.uniform(0.3, 3), N)
        elif kind == 1:
            occ = rng.random(N) < rng.uniform(0.5, 0.95)
            h = rng.normal(0, rng.uniform(0.3, 3), N)
        elif kind == 2:  # J' on a step row (down bonds of row 0), point kinks on that row
            Jp = rng.choice([0.0, 0.5, 1.0])
            J[N:][np.arange(N) // L == 0] = Jp
            h = np.zeros(N)
            row = np.arange(N) // L == 0
            h[row] = rng.choice([-1, 1], row.sum()) * rng.uniform(0.5, 4)
        elif kind == 3:  # same-sign segment + miscut field + dilution
            occ = rng.random(N) < 0.85
            h = np.full(N, rng.uniform(-0.3, 0.3))
            h[:L] += rng.choice([-1, 1]) * rng.uniform(0.5, 3)
        else:
            J = rng.uniform(0, 2, 2 * N)
            h = rng.normal(0, 2, N)
        if not occ.any():
            occ[0] = True
        s, E_int, scale = ground_state(L, h, J=J, occ=occ, scale=1000)
        hi = np.rint(np.where(occ, h, 0) * scale).astype(np.int64)
        Ji = np.rint(J * scale).astype(np.int64)
        Eb = brute_min(L, hi, Ji, occ, S)
        assert E_int == Eb, (L, trial, E_int, Eb)
        n += 1

# delta_star vs enumeration of min_c 2*broken/gain, uniform J, no dilution
m = 0
for L in (3, 4):
    S = all_states(L * L).astype(float)
    bi, bj = square_bonds(L)
    broken = (S[:, bi] != S[:, bj]).sum(1)
    for trial in range(40):
        z = rng.normal(size=L * L)
        gain = S @ z - abs(z.sum())
        ok = gain > 1e-12
        exact = (2 * broken[ok] / gain[ok]).min()
        ds, _ = delta_star(L, z, lam0=0.5)
        assert abs(ds - exact) / exact < 2e-3, (L, trial, ds, exact)
        m += 1
print(f"ground_state matched exhaustive enumeration in {n}/{n} instances (exact integer energies)")
print(f"delta_star matched enumerated min-ratio in {m}/{m} instances (rel. tol 2e-3)")

# delta_star restricted to the largest cluster of a diluted lattice vs enumeration on that cluster
from rfim_gs import largest_cluster
q = 0
for trial in range(40):
    L = 4
    occ = rng.random(16) < 0.8
    if occ.sum() < 3:
        continue
    big = largest_cluster(L, occ)
    idx = np.nonzero(big)[0]
    if idx.size < 2:
        continue
    S = all_states(idx.size).astype(float)
    bi, bj = square_bonds(L)
    kk = big[bi] & big[bj]
    pos = -np.ones(16, int); pos[idx] = np.arange(idx.size)
    broken = (S[:, pos[bi[kk]]] != S[:, pos[bj[kk]]]).sum(1)
    z = rng.normal(size=16)
    gain = S @ z[idx] - abs(z[idx].sum())
    ok = gain > 1e-12
    exact = (2 * broken[ok] / gain[ok]).min()
    ds, _ = delta_star(L, z, occ=big, lam0=0.5)
    assert abs(ds - exact) / exact < 2e-3, (trial, ds, exact)
    q += 1
print(f"delta_star on the largest diluted cluster matched enumeration in {q}/{q} instances")

# overflow guard: large-L, large-field solve must not raise
from rfim_gs import ground_state as gs
zz = np.random.default_rng(5).normal(size=512 * 512)
gs(512, 3.0 * zz)
print("L = 512, Delta = 3 solve: no int32 overflow")
