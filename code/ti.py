"""Thermodynamic integration in beta for one disorder realisation [A11].

Two branches, each integrated from an exactly known end:
  stripe/disordered branch, from infinite temperature:  beta F_br(beta) = -N_occ ln 2 + int_0^beta <E>_br dbeta'
  ordered branch, from the exact ground state (T = 0):  beta F_ord(beta) = beta E_GS - S_0
                                                         - int_beta^inf (<E>_ord - E_GS) dbeta'
with <E> the total energy (H = -J sum s_i s_j - sum h_i s_i), so d(beta F)/d beta = <E>. S_0 is the ground-state
entropy of the ordered basin (0 for a unique ground state). The equilibrium state at beta is the branch with the lower
beta F; with Delta = beta F_br - beta F_ord, the ordered branch's weight is 1 / (1 + exp(-Delta)).

Quadrature: cubic spline through the measured points (not-a-knot), integrated exactly. The ordered branch's tail beyond
the last (largest) beta is closed with an exponential fit through its last two points, its decay rate floored at
1 per unit beta. Grids are checked against the
exact clean-lattice free energy (code/kaufman.py) in gates/ti_clean.py.
"""
import numpy as np
from scipy.interpolate import CubicSpline


def beta_F_high(betas, E, n_occ, at):
    """betas ascending, starting at 0 with E = 0 (infinite T; included by the caller or added here)."""
    b, e = np.asarray(betas, float), np.asarray(E, float)
    if b[0] > 0:
        b, e = np.r_[0.0, b], np.r_[0.0, e]
    sp = CubicSpline(b, e)
    return np.array([-n_occ * np.log(2.0) + sp.integrate(0.0, x) for x in np.atleast_1d(at)])


def beta_F_low(betas, E, E_gs, at, S0=0.0):
    """betas ascending up to beta_max (lowest T measured); E above E_gs decays exponentially beyond it."""
    b, d = np.asarray(betas, float), np.asarray(E, float) - E_gs
    sp = CubicSpline(b, d)
    bmax = b[-1]
    d1, d2 = max(d[-2], 1e-300), max(d[-1], 1e-300)
    rate = np.log(d1 / d2) / (b[-1] - b[-2]) if d1 > d2 else np.inf
    # floor: the smallest single-flip gap is >= ~2 J in these models, so a flat end (one rare excitation caught at the
    # last two temperatures) is sampling noise; without the floor such a pair gave a 6e6 tail (A100 gate, 2026-12-07)
    tail = max(d[-1], 0.0) / max(rate, 1.0)
    return np.array([x * E_gs - S0 - (sp.integrate(x, bmax) + tail) for x in np.atleast_1d(at)])


def _nbrs(L):
    i = np.arange(L * L)
    x, y = i // L, i % L
    return np.stack([((x + 1) % L) * L + y, ((x - 1) % L) * L + y, x * L + (y + 1) % L, x * L + (y - 1) % L], 1)


def gs_count_region(L, h, s, region, occ=None, J=1.0, tol=1e-9, max_frontier=22):
    """Exact number of minimum-energy configurations of the sites in `region` (the rest of the periodic L x L lattice
    fixed to s), by a site-by-site frontier sweep: sites are added one at a time (scan order along the axis that keeps
    the frontier narrower) and the DP keeps (min energy, count) per configuration of the frontier, the added sites that
    still have region neighbours to come. The region must not wind around the torus (it is unwrapped from its first
    site). Returns (count, E_min - E(s on region)); the second should be ~0 when s is a ground state."""
    N = L * L
    h = np.asarray(h, float).ravel()
    occ = np.ones(N, bool) if occ is None else np.asarray(occ, bool).ravel()
    S = (np.asarray(s, float).ravel() * occ)
    nb = _nbrs(L)
    reg = [int(i) for i in region if occ[i]]
    if not reg:
        return 1, 0.0
    rset = set(reg)
    xy = {reg[0]: (reg[0] // L, reg[0] % L)}
    st = [reg[0]]
    while st:
        a = st.pop()
        x, y = xy[a]
        for b, (dx, dy) in zip(nb[a].tolist(), ((1, 0), (-1, 0), (0, 1), (0, -1))):
            if b in rset:
                q = (x + dx, y + dy)
                if b in xy:
                    if xy[b] != q:
                        raise ValueError("region winds around the torus")
                    continue
                xy[b] = q
                st.append(b)
    if len(xy) != len(reg):
        rest = [i for i in reg if i not in xy]
        c1, d1 = gs_count_region(L, h, s, list(xy), occ, J, tol, max_frontier)
        c2, d2 = gs_count_region(L, h, s, rest, occ, J, tol, max_frontier)
        return c1 * c2, d1 + d2
    rnb = {a: [b for b in nb[a].tolist() if b in rset] for a in reg}
    ext = {a: h[a] + J * sum(S[b] for b in nb[a].tolist() if b not in rset) for a in reg}

    def plan(key):
        order = sorted(reg, key=key)
        pos = {a: i for i, a in enumerate(order)}
        last = {a: max([pos[b] for b in rnb[a]] + [pos[a]]) for a in reg}
        width, front = 0, []
        for i, a in enumerate(order):
            front = [f for f in front + [a] if last[f] > i]
            width = max(width, len(front))
        return width, order, pos, last

    w1 = plan(lambda a: (xy[a][0], xy[a][1]))
    w2 = plan(lambda a: (xy[a][1], xy[a][0]))
    width, order, pos, last = min(w1, w2, key=lambda w: w[0])
    if width > max_frontier:
        raise ValueError(f"frontier of {width} sites")
    front = []  # sites in the current DP key, in order
    dp = {(): (0.0, 1)}
    E_s = 0.0
    for i, a in enumerate(order):
        back = [b for b in rnb[a] if pos[b] < i]
        bidx = [front.index(b) for b in back]
        new = {}
        for key, (e0, n0) in dp.items():
            for sa in (-1, 1):
                e = e0 - sa * ext[a] - J * sa * sum(key[j] for j in bidx)
                k2 = key + (sa,)
                cur = new.get(k2)
                if cur is None or e < cur[0] - tol:
                    new[k2] = (e, n0)
                elif abs(e - cur[0]) <= tol:
                    new[k2] = (cur[0], cur[1] + n0)
        E_s += -S[a] * ext[a] - J * S[a] * sum(S[b] for b in back)
        front2 = front + [a]
        keep = [j for j, f in enumerate(front2) if last[f] > i]
        dp = {}
        for k2, (e, n) in new.items():
            kk = tuple(k2[j] for j in keep)
            cur = dp.get(kk)
            if cur is None or e < cur[0] - tol:
                dp[kk] = (e, n)
            elif abs(e - cur[0]) <= tol:
                dp[kk] = (cur[0], cur[1] + n)
        front = [front2[j] for j in keep]
    emin = min(e for e, _ in dp.values())
    count = sum(n for e, n in dp.values() if abs(e - emin) <= tol)
    return count, emin - E_s


def gs_manifold_entropy(L, h, s, occ=None, J=1.0, walk=300_000, tol=1e-9, seed=0):
    """S_0 = ln(number of ground states) of the ground-state basin of s on the periodic L x L lattice (beta_F_low's S0).
    Degenerate ground states come from pinned walls crossing field-free regions (staircase freedom), so the count is a
    product over independent wall segments and can be astronomically large. Method: (1) a zero-energy random walk of
    single flips finds the active sites; (2) they are split into segments that never touch (4-neighbour adjacency);
    (3) each segment, grown by one site on every side, is counted exactly by a row transfer matrix (gs_count_region),
    which also counts ground states that differ by multi-spin moves inside it. S_0 = sum of ln(counts).
    Returns (S_0, list of per-segment counts, max |E_min - E(s)| over segments)."""
    N = L * L
    h = np.asarray(h, float).ravel()
    occ = np.ones(N, bool) if occ is None else np.asarray(occ, bool).ravel()
    S = (np.asarray(s, float).ravel() * occ).astype(np.int8)
    nb = _nbrs(L)

    def dE_at(Sv, idx):
        return 2 * Sv[idx] * (J * Sv[nb[idx]].sum(1) + h[idx])

    allsites = np.flatnonzero(occ)
    zero0 = allsites[np.abs(dE_at(S, allsites)) < tol]
    if zero0.size == 0:
        return 0.0, [], 0.0
    rng = np.random.default_rng(seed)
    Sw = S.copy()
    zl = list(map(int, zero0))
    pos = {z: j for j, z in enumerate(zl)}
    active = set(zl)
    for _ in range(walk):
        i = zl[rng.integers(len(zl))]
        Sw[i] = -Sw[i]
        loc = np.r_[i, nb[i]]
        loc = loc[occ[loc]]
        for j, d in zip(loc.tolist(), dE_at(Sw, loc).tolist()):
            if abs(d) < tol:
                if j not in pos:
                    pos[j] = len(zl)
                    zl.append(j)
                    active.add(j)
            elif j in pos:
                k = pos.pop(j)
                last = zl.pop()
                if k < len(zl):
                    zl[k] = last
                    pos[last] = k
    grown = set(active)
    for a in active:
        grown.update(b for b in nb[a].tolist() if occ[b])
    # segments of the grown set
    left, comps = set(grown), []
    while left:
        st = [left.pop()]
        comp = set(st)
        while st:
            a = st.pop()
            for b in nb[a].tolist():
                if b in left:
                    left.discard(b)
                    comp.add(b)
                    st.append(b)
        comps.append(sorted(comp))
    counts, dev = [], 0.0
    for comp in comps:
        c, d = gs_count_region(L, h, S, comp, occ, J, tol)
        counts.append(c)
        dev = max(dev, abs(d))
    return float(sum(np.log(float(c)) for c in counts)), sorted(counts, reverse=True), dev


def high_grid(beta_top, dbeta=0.0125):
    n = int(np.ceil(beta_top / dbeta))
    return np.linspace(0.0, beta_top, n + 1)


def low_grid(T_top, T_bottom=0.25, dT_fine=0.025, T_split=1.2, dT_coarse=0.05):
    """Temperatures for the ordered branch, descending from T_top (fine spacing above T_split)."""
    fine = np.arange(T_top, T_split - 1e-9, -dT_fine)
    coarse = np.arange(T_split - dT_coarse, T_bottom - 1e-9, -dT_coarse)
    return np.round(np.r_[fine, coarse], 6)


if __name__ == "__main__":
    # quadrature check on exact clean energies (no sampling noise): both branches against Kaufman
    from kaufman import energy, log_Z

    for L in (32, 64, 128):
        N = L * L
        bh = high_grid(1 / 2.38)
        Eh = [0.0] + [energy(L, x) for x in bh[1:]]
        Tl = low_grid(2.1)
        bl = np.sort(1 / Tl)
        El = [energy(L, x) for x in bl]
        out = []
        for T in (2.4, 2.6, 3.0):
            out.append(f"T{T}: {beta_F_high(bh, Eh, N, 1 / T)[0] + log_Z(L, 1 / T):+.4f}")
        for T in (1.5, 1.8, 2.0):  # restricted 'up' ensemble: Z_up = Z / 2 below T_c
            out.append(f"T{T}: {beta_F_low(bl, El, -2.0 * N, 1 / T)[0] + log_Z(L, 1 / T) - np.log(2):+.4f}")
        print(f"L = {L:3d}: beta F (TI) - beta F (exact): " + "  ".join(out))
