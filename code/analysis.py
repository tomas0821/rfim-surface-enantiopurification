"""Analysis tools for ground states and Monte Carlo configurations (plan §5: P_FM, L_b, domains, S(q), Binder, R(L)).

Spins are flat int arrays of length N = L*L on the periodic square lattice, 0 on vacancies; bonds are the
(bi, bj) arrays of rfim_gs.square_bonds (right bonds then down bonds). "Region" is the set of sites a quantity
is measured on: normally the largest connected adsorbate cluster under dilution [G1-A3].

Dilution breakup criteria compared for [G1-A3]:
  P_FM       the |m| = 1 probability on the largest cluster (Seppälä–Alava; counts dangling-end flips)
  domain(f)  the largest minority domain holds at least a fraction f of the cluster
  mag(c)     the disorder-averaged <|m|> on the cluster falls to c (the "<|m|>(L) crossing")
Non-cooperative fraction: occupied sites outside the largest cluster (isolated islands) and cluster sites outside its
2-core (tree-like appendages, which flip at the cost of a single bond).
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pilot"))
from rfim_gs import square_bonds  # noqa: E402


# ----------------------------------------------------------------------------------------------- domains ----------
def domains(L, s, region=None, bonds=None):
    """Connected same-sign domains of s inside region (default: all occupied sites).

    Returns (label, sizes, signs): label (N,) with -1 outside the region, sizes and signs per domain.
    """
    bi, bj = bonds if bonds is not None else square_bonds(L)
    N = L * L
    reg = s != 0 if region is None else (np.asarray(region, bool) & (s != 0))
    k = reg[bi] & reg[bj] & (s[bi] == s[bj])
    A = csr_matrix((np.ones(int(k.sum()), np.int8), (bi[k], bj[k])), shape=(N, N))
    _, lab = connected_components(A, directed=False)
    out = -np.ones(N, dtype=np.int64)
    if not reg.any():
        return out, np.zeros(0, int), np.zeros(0, int)
    _, inv = np.unique(lab[reg], return_inverse=True)
    out[reg] = inv
    sizes = np.bincount(inv)
    signs = np.zeros(sizes.size, dtype=np.int64)
    signs[inv] = s[reg]
    return out, sizes, signs


def domain_stats(L, s, region=None, bonds=None):
    """|m|, the largest minority domain (absolute and as a fraction of the region), the minority domain count and the
    minority (flipped) fraction, all on region. The majority sign is that of the region's magnetisation (+ on a tie)."""
    reg = s != 0 if region is None else (np.asarray(region, bool) & (s != 0))
    n = int(reg.sum())
    m = float(s[reg].sum()) / n
    maj = 1 if m >= 0 else -1
    _, sizes, signs = domains(L, s, reg, bonds)
    mino = sizes[signs != maj]
    big = int(mino.max()) if mino.size else 0
    return dict(n=n, am=abs(m), big_minority=big, big_minority_frac=big / n, n_minority=int(mino.size),
                minority_frac=float(mino.sum()) / n)


# ----------------------------------------------------------------------------------- geometry of a cluster ----------
def degree(L, region, bonds=None):
    """Number of region neighbours of each site (0 outside the region)."""
    bi, bj = bonds if bonds is not None else square_bonds(L)
    k = region[bi] & region[bj]
    N = L * L
    d = np.bincount(bi[k], minlength=N) + np.bincount(bj[k], minlength=N)
    return np.where(region, d, 0)


def two_core(L, region, bonds=None):
    """The 2-core of the region's graph: repeatedly strip sites with at most one neighbour left."""
    bi, bj = bonds if bonds is not None else square_bonds(L)
    core = np.asarray(region, bool).copy()
    while True:
        d = degree(L, core, (bi, bj))
        strip = core & (d <= 1)
        if not strip.any():
            return core
        core &= ~strip


def noncooperative(L, occ, cluster, bonds=None):
    """Geometric non-cooperative fractions under dilution [G1-A3].

    isolated  occupied sites outside the largest cluster, as a fraction of all occupied sites (each island follows its
              own net field: decoupled from the enantiopure order at any field strength)
    dangling  cluster sites with at most one cluster neighbour, as a fraction of the cluster
    appendage cluster sites outside the 2-core (tree-like appendages, each held by a single bond), as a fraction of the
              cluster
    """
    bonds = bonds if bonds is not None else square_bonds(L)
    nocc, ncl = int(occ.sum()), int(cluster.sum())
    d = degree(L, cluster, bonds)
    core = two_core(L, cluster, bonds)
    return dict(isolated=(nocc - ncl) / nocc, dangling=float((cluster & (d <= 1)).sum()) / ncl,
                appendage=float((cluster & ~core).sum()) / ncl, cluster_frac=ncl / (L * L))


# ------------------------------------------------------------------------------------- breakup estimators ----------
def crossing(x, y, level):
    """First x at which the curve y(x) (sampled on increasing x) reaches level, by linear interpolation; nan if never."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    above = y >= level if y[0] < level else y <= level
    i = np.argmax(above)
    if not above[i]:
        return np.nan
    if i == 0:
        return x[0]
    return x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])


def bootstrap(fn, samples, n=400, seed=0):
    """Bootstrap standard error of fn over the rows of samples (resampling realisations)."""
    samples = np.asarray(samples)
    rng = np.random.default_rng(seed)
    vals = [fn(samples[rng.integers(0, len(samples), len(samples))]) for _ in range(n)]
    vals = np.asarray(vals, float)
    return float(np.nanstd(vals, ddof=1))


def fit_breakup(Ls, deltas, errs=None, nboot=2000, seed=0):
    """Fit ln L_b = ln C + A / Delta^2 to breakup points (L, Delta_b(L)) [G1-A1], exactly as g1_analyze.py does:
    an unweighted straight line 1/Delta_b^2 = a + b ln L, so A = 1/b and ln C = -a/b. Errors by a parametric bootstrap
    of Delta_b(L) with the given standard errors. Returns dict(A, A_err, C, lnC, lnC_err)."""
    x = np.log(np.asarray(Ls, float))
    d = np.asarray(deltas, float)

    def one(dd):
        b, a = np.polyfit(x, 1.0 / dd ** 2, 1)
        return 1.0 / b, -a / b

    A, lnC = one(d)
    out = dict(A=float(A), C=float(np.exp(lnC)), lnC=float(lnC), A_err=np.nan, lnC_err=np.nan)
    if errs is not None:
        rng = np.random.default_rng(seed)
        bs = np.array([one(d + rng.standard_normal(d.size) * np.asarray(errs, float)) for _ in range(nboot)])
        out.update(A_err=float(bs[:, 0].std()), lnC_err=float(bs[:, 1].std()))
    return out


# ------------------------------------------------------------------------------------ moments and spectra ----------
def binder(m2, m4):
    """U4 = 1 - <m^4> / (3 <m^2>^2) from disorder-averaged moments (or per-sample ones)."""
    return 1.0 - np.asarray(m4) / (3.0 * np.asarray(m2) ** 2)


def sample_variance_ratio(x):
    """R = var(x) / <x>^2 over realisations (sample-to-sample fluctuations; plan §3, referee finding 9)."""
    x = np.asarray(x, float)
    return float(x.var(ddof=1) / x.mean() ** 2)


def structure_factor(s, L, nbins=None):
    """Radially averaged S(k) = |sum_r s_r e^{ik.r}|^2 / N, and the second-moment correlation length
    xi = sqrt(S(0)/S(k_min) - 1) / (2 sin(k_min/2)) (disconnected S; under a random field it measures the domain scale)."""
    a = np.asarray(s, float).reshape(L, L)
    F = np.abs(np.fft.fft2(a)) ** 2 / a.size
    k1 = 2 * np.pi * np.fft.fftfreq(L)
    kx, ky = np.meshgrid(k1, k1, indexing="ij")
    kk = np.sqrt(kx ** 2 + ky ** 2).ravel()
    nb = nbins or L // 2
    edges = np.linspace(0, np.pi, nb + 1)
    idx = np.digitize(kk, edges) - 1
    ok = (idx >= 0) & (idx < nb)
    Sk = np.bincount(idx[ok], F.ravel()[ok], nb) / np.maximum(np.bincount(idx[ok], minlength=nb), 1)
    kc = 0.5 * (edges[1:] + edges[:-1])
    S0, kmin = F[0, 0], 2 * np.pi / L
    Smin = 0.5 * (F[1, 0] + F[0, 1])
    xi = np.sqrt(max(S0 / Smin - 1.0, 0.0)) / (2 * np.sin(kmin / 2)) if Smin > 0 else np.nan
    return kc, Sk, float(xi)
