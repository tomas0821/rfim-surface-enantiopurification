"""Zero-temperature hysteresis (Sethna adiabatic single-spin-flip dynamics) for J > 0 only (plan §4 Stage 1; CLAUDE.md:
Sethna loops are presented as bounds, no avalanche exponents, no R_c claims; ill-defined for J < 0, so refused).

A spin flips when that lowers its energy: s_i = -1 flips up when f_i = sum_j J_ij s_j + h_i + H > 0 (strict). For J >= 0
the dynamics is abelian (no-passing): under a monotone field ramp the stable state reached at each H does not depend on
the order of the flips, so synchronous flip-until-stable at each point of an H grid gives the exact branch at those points.
The ascending branch from all -1 is the minimal single-flip-stable state at each H, hence lies sitewise below every stable
state, the ground state included: m_up(H) <= m_GS(H) <= m_down(H). That is what makes the branches rigorous bounds.
Vacancies (occ = False) carry s = 0 and never flip.
"""
import numpy as np


def neighbour_tables(L, J=None):
    """(N, 4) neighbour indices and couplings (right, left, down, up) from the (2N,) right/down bond couplings."""
    N = L * L
    i = np.arange(N)
    y, x = np.divmod(i, L)
    right, left = y * L + (x + 1) % L, y * L + (x - 1) % L
    down, up = ((y + 1) % L) * L + x, ((y - 1) % L) * L + x
    nb = np.stack([right, left, down, up], 1)
    Jb = np.ones(2 * N) if J is None else np.asarray(J, float)
    Jr, Jd = Jb[:N], Jb[N:]
    Jn = np.stack([Jr, Jr[left], Jd, Jd[up]], 1)  # the left bond of i is the right bond of its left neighbour
    return nb, Jn


def ascending_branch(L, h, H_grid, J=None, occ=None, return_states=False):
    """m(H) on the ascending branch from s = -1 at fields H_grid (must increase). Returns m per grid point (per occupied
    site), and optionally the list of states. h: (N,) random fields; J: (2N,) couplings >= 0."""
    H_grid = np.asarray(H_grid, float)
    if np.any(np.diff(H_grid) < 0):
        raise ValueError("H_grid must be non-decreasing")
    if J is not None and np.any(np.asarray(J) < 0):
        raise ValueError("Sethna dynamics is used for J > 0 only (no-passing fails for J < 0)")
    N = L * L
    occ = np.ones(N, bool) if occ is None else np.asarray(occ, bool)
    nb, Jn = neighbour_tables(L, J)
    s = np.where(occ, -1, 0).astype(np.int64)
    f0 = (Jn * s[nb]).sum(1) + np.asarray(h, float)  # local field without H
    nocc = occ.sum()
    ms, states = [], []
    for H in H_grid:
        cand = np.nonzero((s == -1) & (f0 + H > 0))[0]
        while cand.size:
            s[cand] = 1
            # each flipped spin raises its neighbours' local fields by 2 J_ij
            tgt = nb[cand].ravel()
            np.add.at(f0, tgt, 2.0 * Jn[cand].ravel())
            tgt = np.unique(tgt)
            cand = tgt[(s[tgt] == -1) & (f0[tgt] + H > 0)]
        ms.append(s.sum() / nocc)
        if return_states:
            states.append(s.copy())
    return (np.array(ms), states) if return_states else np.array(ms)


def loop(L, h, H_grid, J=None, occ=None):
    """Both branches on a symmetric grid: m_down(H; h) = -m_up(-H; -h). Returns (H, m_up, m_down, area), with the loop
    area as the trapezoid integral of m_down - m_up over the grid."""
    H = np.asarray(H_grid, float)
    up = ascending_branch(L, h, H, J, occ)
    down = -ascending_branch(L, -np.asarray(h, float), -H[::-1], J, occ)[::-1]
    area = float(np.sum(0.5 * (np.diff(H)) * ((down - up)[1:] + (down - up)[:-1])))
    return H, up, down, area


def ascending_sequential(L, h, H_grid, J=None, occ=None):
    """Reference implementation for tests: single-spin flips one at a time (random order of unstable spins). Slow."""
    N = L * L
    occ = np.ones(N, bool) if occ is None else np.asarray(occ, bool)
    nb, Jn = neighbour_tables(L, J)
    s = np.where(occ, -1, 0).astype(np.int64)
    rng = np.random.default_rng(0)
    out = []
    for H in H_grid:
        while True:
            f = (Jn * s[nb]).sum(1) + h + H
            u = np.nonzero((s == -1) & (f > 0))[0]
            if not u.size:
                break
            s[rng.choice(u)] = 1
        out.append(s.copy())
    return out
