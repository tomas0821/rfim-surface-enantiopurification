"""Stage 1 code tests (run before any production): python3 test_stage1.py

1. ground_state with J < 0 (sublattice gauge) against exhaustive enumeration, L = 4, exact integer energies, on
   instances from disorder.build: point / line fields along [10] and [11], kappa < 1, J' on step bonds, h_0, dilution.
   The same builder with J > 0 is checked too.
2. delta_star for J < 0 against the Neel-breakup ratio enumerated directly in spin variables (no gauge in the check).
3. Sethna: synchronous front-restricted relaxation equals random-order sequential single flips at every grid field, and
   the branches bound the ground state sitewise: s_up <= s_GS <= s_down.
4. disorder bookkeeping: realised rho, Delta_eff^2, J' bond counts, and [10] vs [11] coherence under the gauge.
"""
import itertools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
import numpy as np  # noqa: E402
from rfim_gs import ground_state, square_bonds, delta_star  # noqa: E402
import disorder as D  # noqa: E402
from sethna import ascending_branch, ascending_sequential, loop  # noqa: E402

rng = np.random.default_rng(20261208)
S4 = np.array(list(itertools.product((-1, 1), repeat=16)), dtype=np.int64)
B4 = square_bonds(4)


def brute_min(L, hi, Ji, occ, S, bonds):
    bi, bj = bonds
    Jm = np.where(occ[bi] & occ[bj], Ji, 0)
    hm = np.where(occ, hi, 0)
    return (-(S[:, bi] * S[:, bj] * Jm).sum(1) - (S * hm).sum(1)).min()


def random_instance(k):
    kind = k % 6
    Jsign = -1 if k % 2 == 0 else 1
    p = 1.0 if k % 3 == 0 else rng.uniform(0.6, 0.95)
    seed = [99, k]
    if kind == 0:
        return D.build(4, seed, p=p, field="gauss", Delta=rng.uniform(0.3, 3), Jsign=Jsign)
    if kind == 1:
        return D.build(4, seed, p=p, field="bimodal", Delta=rng.uniform(0.3, 3), Jsign=Jsign, h0=rng.uniform(-.3, .3))
    if kind == 2:
        return D.build(4, seed, p=p, field="kink_lines", W=2, ell=int(rng.integers(1, 4)), kappa=rng.uniform(.3, 1),
                       hk=rng.uniform(0.5, 4), direction="10", Jp=rng.choice([0.0, 0.5, 1.0]), Jsign=Jsign)
    if kind == 3:
        return D.build(4, seed, p=p, field="kink_lines", W=2, ell=int(rng.integers(1, 4)), kappa=rng.uniform(.3, 1),
                       hk=rng.uniform(0.5, 4), direction="11", Jp=rng.choice([0.0, 0.5, 1.0]), Jsign=Jsign,
                       h0=rng.uniform(-.3, .3))
    if kind == 4:
        return D.build(4, seed, p=p, field="point_kinks", rho=rng.uniform(.1, .6), hk=rng.uniform(0.5, 4), Jsign=Jsign)
    d = D.build(4, seed, p=p, field="gauss", Delta=rng.uniform(0.3, 3), Jsign=Jsign)
    d.J = Jsign * rng.uniform(0, 2, d.J.size)  # random magnitudes, one sign
    return d


# ---------------------------------------------------------------------------------------------------------- 1 ----
n_neg = n_pos = 0
for k in range(240):
    d = random_instance(k)
    if not d.occ.any():
        continue
    s, E_int, scale = ground_state(4, d.h, J=d.J, occ=d.occ, scale=1000)
    hi = np.rint(np.where(d.occ, d.h, 0) * scale).astype(np.int64)
    Ji = np.rint(d.J * scale).astype(np.int64)
    Eb = brute_min(4, hi, Ji, d.occ, S4, B4)
    sv = s.astype(np.int64)
    Es = int(-(np.where(d.occ[B4[0]] & d.occ[B4[1]], Ji, 0) * sv[B4[0]] * sv[B4[1]]).sum() - (hi * sv).sum())
    assert E_int == Eb == Es, (k, d.meta, E_int, Eb, Es)
    assert np.all(s[~d.occ] == 0)
    if d.J.min() < 0:
        n_neg += 1
    else:
        n_pos += 1
print(f"1. ground_state vs enumeration: {n_neg}/{n_neg} J < 0 (gauge) and {n_pos}/{n_pos} J > 0 instances, exact")

# ---------------------------------------------------------------------------------------------------------- 2 ----
bi, bj = B4
y, x = np.divmod(np.arange(16), 4)
neel = np.where((x + y) % 2 == 0, 1, -1)
m = 0
for t in range(40):
    z = rng.normal(size=16)
    Jneg = -np.ones(32)
    same = (S4[:, bi] == S4[:, bj]).sum(1)       # frustrated antiferro bonds
    gain = S4 @ z - abs(neel @ z)                # field energy gained relative to the better Neel state
    ok = gain > 1e-12
    exact = (2 * same[ok] / gain[ok]).min()
    ds, _ = delta_star(4, z, J=Jneg, lam0=0.5)
    assert abs(ds - exact) / exact < 2e-3, (t, ds, exact)
    m += 1
print(f"2. delta_star (J < 0, Neel breakup) vs enumeration: {m}/{m}")

# ---------------------------------------------------------------------------------------------------------- 3 ----
q = 0
for t in range(24):
    L = (8, 12)[t % 2]
    occ = rng.random(L * L) < (1.0 if t % 3 == 0 else 0.85)
    h = rng.normal(0, rng.uniform(0.5, 2.5), L * L)
    J = np.ones(2 * L * L)
    if t % 4 == 1:
        J = D.cross_step_couplings(L, 4, 0.3, "10")
    if t % 4 == 3:
        J = rng.uniform(0, 2, 2 * L * L)
    H = np.linspace(-6, 6, 61)
    m_sync, st_sync = ascending_branch(L, h, H, J, occ, return_states=True)
    st_seq = ascending_sequential(L, h, H, J, occ)
    assert all(np.array_equal(a, b) for a, b in zip(st_sync, st_seq)), t
    # bounds: the up branch lies below the ground state sitewise, the down branch above it
    Hs, up, down, area = loop(L, h, H, J, occ)
    _, st_down = ascending_branch(L, -h, -H[::-1], J, occ, return_states=True)
    st_down = [-s for s in st_down[::-1]]
    for j in range(0, H.size, 5):
        g, _, _ = ground_state(L, h + H[j], J=J, occ=occ)
        g = g.astype(np.int64)
        assert np.all(st_sync[j][occ] <= g[occ]) and np.all(g[occ] <= st_down[j][occ]), (t, H[j])
    assert np.all(up <= down + 1e-12) and area >= 0
    q += 1
print(f"3. Sethna synchronous == sequential at all 61 fields, and s_up <= s_GS <= s_down: {q}/{q} realisations")
try:
    ascending_branch(8, np.zeros(64), [0.0], J=-np.ones(128))
    raise AssertionError("J < 0 was not refused")
except ValueError:
    print("   Sethna refuses J < 0")

# ---------------------------------------------------------------------------------------------------------- 4 ----
L, W = 256, 8
for direction in ("10", "11"):
    lines = D.step_lines(L, W, direction)
    assert lines.shape == (L // W, L) and np.unique(lines).size == lines.size
    eps = D.staggered(L)
    coh = np.mean([abs(eps[ln].sum()) / L for ln in lines])
    J = D.cross_step_couplings(L, W, 0.5, direction)
    nJp = int(np.sum(J == 0.5))
    assert nJp == (L * L // W) * (1 if direction == "10" else 2), (direction, nJp)
    d = D.build(L, [7, 1], field="kink_lines", W=W, ell=10, kappa=0.4, hk=1.5, direction=direction)
    r = d.meta["rho_actual"]
    print(f"4. [{direction}] lines {lines.shape[0]} x {L}; gauge coherence along a line {coh:.2f} "
          f"(expected {'0.00' if direction == '10' else '1.00'}); J' bonds {nJp}; rho nominal {d.meta['rho']:.4f}, "
          f"realised {r:.4f}; Delta_eff^2 {d.meta['Delta_eff2']:.4f}")
    assert (coh < 1e-9) if direction == "10" else (coh > 1 - 1e-9)
    assert abs(r - d.meta["rho"]) < 0.25 * d.meta["rho"]
# common random numbers: the same seed gives the same fields at any p
a = D.build(64, [3, 3], p=1.0, field="gauss", Delta=1.0)
b = D.build(64, [3, 3], p=0.8, field="gauss", Delta=1.0)
assert np.array_equal(a.h, b.h) and b.occ.mean() < 0.9
print("   same seed -> same field pattern at p = 1 and p = 0.8 (common random numbers)")
print("all Stage 1 tests passed")
