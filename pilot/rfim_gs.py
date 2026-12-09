"""Exact ground states of the diluted random-field Ising model on a periodic L x L square lattice.

H = - sum_<ij> J_ij s_i s_j - sum_i h_i s_i ,  s_i = +-1 (0 on vacant sites), J_ij >= 0,
sum over distinct nearest-neighbour pairs (each bond counted once), so a broken bond costs 2 J_ij.

Mapping to minimum s-t cut (Picard-Ratliff / Ogielski): s_i = +1 <-> source side.
  bond (i,j):   capacity 2 J_ij in both directions
  h_i > 0:      source -> i, capacity 2 h_i      (cut when s_i = -1)
  h_i < 0:      i -> sink,   capacity 2 |h_i|    (cut when s_i = +1)
  E(s) = const + cut(s),  const = - sum J_ij - sum |h_i|.
Couplings and fields are discretised to integers (units 1/scale). Every solve asserts
E(returned configuration) == const + max-flow value exactly, in integer arithmetic.
J < 0 (racemic-compound formers): when every coupling is <= 0, the sublattice gauge s_i = eps_i sigma_i with
eps_i = (-1)^(x+y) (L even, nearest-neighbour bonds) maps the problem exactly onto J -> |J|, h -> eps h, with the same
energy; ground_state and delta_star apply it automatically. Mixed-sign couplings are refused.
"""
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order

INT32_SAFE = 2_000_000_000  # < 2**31 - 1
WIDE_SAFE = 2 ** 52          # wide mode: integer-valued capacities in a float64 BK graph stay exact below 2**53

# Max-flow backend: "scipy" (Dinic, scipy.sparse.csgraph) or "bk" (Boykov-Kolmogorov via PyMaxflow, ~/.venvs/rfim).
# Both return the same ground state: the minimal set of +1 spins (scipy: sites reachable from the source in the residual
# graph; bk: PyMaxflow returns the maximal source set, so it is run on the field-negated problem and flipped back).
try:
    import maxflow as _pymaxflow
except ImportError:  # pragma: no cover
    _pymaxflow = None
SOLVER = os.environ.get("RFIM_SOLVER", "bk" if _pymaxflow is not None else "scipy")


def square_bonds(L):
    """Bond list of the periodic square lattice: 'right' bonds then 'down' bonds (2N bonds)."""
    idx = np.arange(L * L).reshape(L, L)
    bi = np.concatenate([idx.ravel(), idx.ravel()])
    bj = np.concatenate([np.roll(idx, -1, axis=1).ravel(), np.roll(idx, -1, axis=0).ravel()])
    return bi, bj


def ground_state(L, h, J=None, occ=None, scale=None, bonds=None, check=True, solver=None, wide=False, H=0.0):
    """Exact ground state. h: (N,) floats; J: (2N,) bond couplings (default 1); occ: (N,) bool.

    Returns (s, E_int, scale): s int8 with 0 on vacancies; E_int the exact integer energy of s in
    units of 1/scale for the discretised problem.
    wide=True (BK only): capacities are integers held in a float64 graph (exact below 2**53), so the resolution can be
    ~10^4 times finer than the int32 default; used for fields far below the default 1/scale (T = 0 amplification on a
    log grid). H: a uniform field added after rounding, as round(h*scale) + round(H*scale), so it is exactly uniform.
    """
    N = L * L
    bi, bj = bonds if bonds is not None else square_bonds(L)
    h = np.asarray(h, dtype=float)
    J = np.ones(bi.size) if J is None else np.asarray(J, dtype=float)
    if np.any(J < 0):
        if np.any(J > 0):
            raise ValueError("mixed-sign couplings are not supported (frustration); only all-J <= 0 via the gauge")
        eps = sublattice_gauge(L, bi, bj, J)
        if H:
            raise ValueError("a uniform H with J < 0 becomes staggered under the gauge; pass it inside h")
        sig, E_int, scale = ground_state(L, eps * h, J=-J, occ=occ, scale=scale, bonds=(bi, bj), check=check,
                                         solver=solver, wide=wide)
        return (eps * sig).astype(np.int8), E_int, scale
    if occ is not None:
        h = np.where(occ, h, 0.0)
        J = np.where(occ[bi] & occ[bj], J, 0.0)
    lim = WIDE_SAFE if wide else INT32_SAFE
    if scale is None:  # largest resolution keeping the flow value inside int32 (or 2**52), rounding included
        scale = int(min(10 ** 9 if wide else 20000, 0.9 * lim / max(2.0 * np.abs(h).sum() + 2.0 * abs(H) * N + 2.0 * N, 1.0)))
    hi = np.rint(h * scale).astype(np.int64)
    if H:
        hi = hi + int(np.rint(H * scale))
        if occ is not None:
            hi = np.where(occ, hi, 0)
    Ji = np.rint(J * scale).astype(np.int64)
    if 2 * np.abs(hi).sum() >= lim or 2 * Ji.max(initial=0) >= lim:
        raise OverflowError("capacities exceed the safe integer range; lower scale")
    if wide and (solver or SOLVER).lower() != "bk":
        raise ValueError("wide=True needs the BK solver")

    keep = Ji > 0
    which = (solver or SOLVER).lower()
    if which == "bk" and _pymaxflow is None:
        raise ImportError("solver='bk' needs PyMaxflow (use ~/.venvs/rfim/bin/python)")
    if which == "bk":
        ct = np.float64 if wide else np.int64
        g = (_pymaxflow.Graph[float] if wide else _pymaxflow.Graph[int])(N, int(keep.sum()))
        nodes = g.add_nodes(N)
        if keep.any():
            c2 = (2 * Ji[keep]).astype(ct)
            g.add_edges(bi[keep].astype(np.int64), bj[keep].astype(np.int64), c2, c2)
        # field-negated problem: source side <-> s = -1, so BK's maximal source set is the minimal set of +1 spins
        g.add_grid_tedges(nodes, (2 * np.maximum(-hi, 0)).astype(ct), (2 * np.maximum(hi, 0)).astype(ct))
        fv = g.maxflow()
        flow_value = int(round(fv)) if wide else int(fv)
        if wide and fv != flow_value:
            raise AssertionError(f"non-integer flow {fv!r} in wide mode")
        s = np.where(g.get_grid_segments(nodes), 1, -1).astype(np.int8)
    elif which == "scipy":
        src, snk = N, N + 1
        pos, neg = np.nonzero(hi > 0)[0], np.nonzero(hi < 0)[0]
        rows = np.concatenate([bi[keep], bj[keep], np.full(pos.size, src), neg])
        cols = np.concatenate([bj[keep], bi[keep], pos, np.full(neg.size, snk)])
        cap = np.concatenate([2 * Ji[keep], 2 * Ji[keep], 2 * hi[pos], -2 * hi[neg]]).astype(np.int32)
        G = csr_matrix((cap, (rows, cols)), shape=(N + 2, N + 2))
        G.sum_duplicates()
        res = maximum_flow(G, src, snk, method="dinic")
        flow_value = int(res.flow_value)
        R = (G - res.flow).tocsr()  # residual capacities (flow is antisymmetric)
        R.data[R.data < 0] = 0
        R.eliminate_zeros()
        reach = breadth_first_order(R, src, directed=True, return_predecessors=False)
        s = -np.ones(N, dtype=np.int8)
        reach = reach[reach < N]
        s[reach] = 1
    else:
        raise ValueError(f"unknown solver {which!r}")
    if occ is not None:
        s[~occ] = 0

    E_int = int(-(Ji * s[bi].astype(np.int64) * s[bj]).sum() - (hi * s).sum())
    if check:
        const = int(-Ji.sum() - np.abs(hi).sum())
        if E_int != const + flow_value:
            raise AssertionError(f"energy {E_int} != cut {const + flow_value} (solver {which})")
    return s, E_int, scale


def sublattice_gauge(L, bi, bj, J=None):
    """eps_i = (-1)^(x+y); checks that every (non-zero) bond joins opposite sublattices, as the gauge requires."""
    if L % 2:
        raise ValueError("the sublattice gauge needs even L on the periodic lattice")
    y, x = np.divmod(np.arange(L * L), L)
    eps = np.where((x + y) % 2 == 0, 1, -1).astype(np.int8)
    act = np.ones(bi.size, bool) if J is None else (np.asarray(J) != 0)
    if np.any(eps[bi[act]] == eps[bj[act]]):
        raise ValueError("a bond joins two sites of the same sublattice: the gauge does not apply")
    return eps


def largest_cluster(L, occ, bonds=None):
    """Mask of the largest nearest-neighbour-connected cluster of occupied sites (periodic)."""
    from scipy.sparse.csgraph import connected_components
    bi, bj = bonds if bonds is not None else square_bonds(L)
    k = occ[bi] & occ[bj]
    N = L * L
    A = csr_matrix((np.ones(k.sum()), (bi[k], bj[k])), shape=(N, N))
    _, lab = connected_components(A, directed=False)
    lab = np.where(occ, lab, -1)
    big = np.bincount(lab[occ]).argmax()
    return lab == big


def is_uniform(s, occ=None):
    v = s if occ is None else s[occ]
    return bool(np.all(v == v[0]))


def delta_star(L, z, occ=None, J=None, lam0=1.0, tol=1e-4, maxit=40, bonds=None):
    """Field amplitude at which the aligned (enantiopure) state stops being the ground state.

    Fields are h = lam * z for a fixed pattern z. The aligned state is the ground state iff
    lam < lam* = min over configurations c of [2 sum_broken J] / [sum z s - |sum z|]
    (each configuration's energy relative to the aligned state is linear in lam). Solved by
    Dinkelbach iteration with exact max-flow ground states. Returns (lam*, n_solves).
    """
    bonds = bonds if bonds is not None else square_bonds(L)
    bi, bj = bonds
    if J is not None and np.any(np.asarray(J) < 0):  # J < 0: breakup of the Neel (racemic-compound) order, via the gauge
        Jn = np.asarray(J, float)
        if np.any(Jn > 0):
            raise ValueError("mixed-sign couplings are not supported")
        eps = sublattice_gauge(L, bi, bj, Jn)
        return delta_star(L, eps * np.asarray(z, float), occ=occ, J=-Jn, lam0=lam0, tol=tol, maxit=maxit, bonds=bonds)
    Jf = np.ones(bi.size) if J is None else np.asarray(J, float)
    o = np.ones(L * L, bool) if occ is None else occ
    zt = np.abs(z[o].sum())
    nsol = 0
    lam = lam0
    while True:  # find a lam above lam*
        s, _, _ = ground_state(L, lam * z, J=J, occ=occ, bonds=bonds)
        nsol += 1
        if not is_uniform(s, o):
            break
        lam *= 1.5
        if lam > 50:
            raise RuntimeError("no breakup found")
    r_prev = np.inf
    for _ in range(maxit):
        sf = s.astype(float)
        brokenJ = (Jf * (o[bi] & o[bj]) * (s[bi] != s[bj])).sum()
        gain = (z * sf)[o].sum() - zt
        r = 2.0 * brokenJ / gain
        if r >= r_prev * (1 - tol):  # discretisation floor reached
            return r_prev, nsol
        s_new, _, _ = ground_state(L, r * (1 - tol) * z, J=J, occ=occ, bonds=bonds)
        nsol += 1
        if is_uniform(s_new, o):
            return r, nsol
        r_prev, s = r, s_new
    raise RuntimeError("Dinkelbach did not converge")
