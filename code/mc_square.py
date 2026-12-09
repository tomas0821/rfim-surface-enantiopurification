"""Checkerboard Metropolis for the Ising model on the periodic L x L square lattice, with optional quenched site
dilution and quenched site fields (random-field Ising model).

Convention (the project's definition, CLAUDE.md / plan §3):
    H = -J sum_<ij> s_i s_j - sum_i (h + h_i) s_i ,   sum over distinct nearest-neighbour pairs,
so a broken bond costs 2J and the homochiral-heterochiral pair energy difference is DDE_exch = 2J.
k_B = 1; with J = 1 every energy and temperature is in units of J. Spins are int8 in {-1, +1}; a vacancy is 0 and
never flips. The gas-phase field is h = T * artanh(ee_g), so at J = 0 the surface ee equals ee_g (Langmuir limit).

Re-targeted from ~/research-current/triangular-ising-dilution-pt/code/mc_kernel.py (vectorised colour classes, no
numba). The square lattice is bipartite, so two colour classes; L must be even for the checkerboard to be valid with
periodic boundaries.
"""
from __future__ import annotations

import numpy as np


def onsager_m0(T, J=1.0):
    """Exact spontaneous magnetisation of the clean infinite lattice (0 above T_c)."""
    T = np.asarray(T, dtype=float)
    x = np.sinh(2.0 * J / T) ** -4
    return np.where(x < 1.0, np.abs(1.0 - np.minimum(x, 1.0)) ** 0.125, 0.0)


def onsager_energy(T, J=1.0):
    """Exact internal energy per spin of the clean infinite lattice at h = 0 (all T)."""
    from scipy.special import ellipk
    K = J / np.asarray(T, dtype=float)
    kappa = 2.0 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    K1 = ellipk(kappa ** 2)  # scipy's ellipk takes the parameter m = k^2
    return -J / np.tanh(2 * K) * (1.0 + (2.0 / np.pi) * (2.0 * np.tanh(2 * K) ** 2 - 1.0) * K1)


TC_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))  # 2.269185...


class Model:
    """Quenched sample: L, J, uniform field h, site fields hi (L, L) and occupation occ (L, L, bool)."""

    def __init__(self, L, J=1.0, h=0.0, hi=None, occ=None):
        if L % 2:
            raise ValueError("L must be even for the periodic checkerboard")
        self.L, self.J, self.h = L, float(J), float(h)
        self.occ = np.ones((L, L), bool) if occ is None else np.asarray(occ, bool)
        hi = np.zeros((L, L)) if hi is None else np.asarray(hi, float).reshape(L, L)
        self.hloc = np.where(self.occ, self.h + hi, 0.0)       # total site field, 0 on vacancies
        self.hflat = self.hloc.ravel()
        par = np.add.outer(np.arange(L), np.arange(L)) % 2
        self.colour = [np.flatnonzero((par == c) & self.occ) for c in (0, 1)]
        self.n_occ = int(self.occ.sum())

    def init_spins(self, rng, start="hot", spins=None):
        if spins is not None:
            s = np.asarray(spins, np.int8).reshape(self.L, self.L).copy()
        elif start == "hot":
            s = rng.choice(np.array([-1, 1], np.int8), size=(self.L, self.L))
        elif start in ("up", "cold"):
            s = np.ones((self.L, self.L), np.int8)
        elif start == "down":
            s = -np.ones((self.L, self.L), np.int8)
        else:
            raise ValueError(start)
        s[~self.occ] = 0
        return s

    @staticmethod
    def nbsum(s):
        return (np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)).astype(np.float64)

    def sweep(self, s, beta, rng):
        """One sweep: every occupied site attempted once, colour class by colour class, in place."""
        flat = s.reshape(-1)  # view
        for idx in self.colour:
            nb = self.nbsum(s).reshape(-1)[idx]
            sv = flat[idx]
            dE = 2.0 * sv * (self.J * nb + self.hflat[idx])
            acc = dE <= 0.0
            pos = ~acc
            acc[pos] = rng.random(int(pos.sum())) < np.exp(-beta * dE[pos])
            flat[idx[acc]] = -sv[acc]

    def magnetisation(self, s):
        return float(s.sum()) / self.n_occ

    def energy(self, s):
        """Total energy per occupied site (each bond once)."""
        sf = s.astype(np.float64)
        bonds = (sf * np.roll(sf, -1, 0)).sum() + (sf * np.roll(sf, -1, 1)).sum()
        return (-self.J * bonds - (self.hloc * sf).sum()) / self.n_occ


def run(model, T, n_eq, n_meas, rng, start="hot", spins=None, every=1, record=False):
    """Equilibrate n_eq sweeps, then measure every `every` sweeps for n_meas sweeps.

    Returns dict of moments (m, |m|, m^2, m^4, E, E^2) and, if record, the time series of m and E.
    """
    beta = 1.0 / T
    s = model.init_spins(rng, start=start, spins=spins)
    for _ in range(n_eq):
        model.sweep(s, beta, rng)
    ms, es = [], []
    for t in range(n_meas):
        model.sweep(s, beta, rng)
        if (t + 1) % every == 0:
            ms.append(model.magnetisation(s))
            es.append(model.energy(s))
    m, e = np.array(ms), np.array(es)
    out = dict(m=m.mean(), am=np.abs(m).mean(), m2=(m ** 2).mean(), m4=(m ** 4).mean(), E=e.mean(),
               E2=(e ** 2).mean(), n=m.size, tau_am=tau_int(np.abs(m)), tau_E=tau_int(e))
    if record:
        out["series_m"], out["series_E"] = m, e
    out["final"] = s
    return out


def tau_int(x, max_lag=None):
    """Integrated autocorrelation time, truncated at the first non-positive autocovariance (diagnostic only)."""
    x = np.asarray(x, float)
    n = x.size
    if n < 8:
        return float("nan")
    x = x - x.mean()
    var = x @ x / n
    if var <= 0:
        return 0.5
    max_lag = max_lag or n // 4
    tau = 0.5
    for lag in range(1, max_lag):
        c = (x[:-lag] @ x[lag:]) / (n - lag) / var
        if c <= 0:
            break
        tau += c
    return float(tau)
