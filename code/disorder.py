"""Disorder generators for Stage 1 (plan §3, §5): vacancies, point and kink-line chiral fields, step geometry, the
cross-step coupling J', the residual-miscut field h_0, and the J < 0 (racemic-compound) sign.

Lattice: periodic L x L square lattice, site i = y*L + x; bonds as rfim_gs.square_bonds (right bonds, then down bonds).
Units: J = 1. The Hamiltonian is the project convention, H = -sum_<ij> J_ij s_i s_j - sum_i (h_0 + h_i) s_i.

Physics bookkeeping (plan §3; CLAUDE.md hard constraints):
  rho      = (step-site fraction) x (kink fraction per step site) = kappa / W for steps every W rows
  Delta_eff^2 = rho * ell * h_k^2        (point fields: ell = 1; Gaussian point fields: Delta_eff = Delta)
  Steps run along [10] (lattice rows) or [11] (diagonals). Same-sign kink segments of length ell model forced kinks on
  misoriented step segments; ell = 1 gives random-sign point kinks on the steps (zero net chirality per step).
  Straight step segments are achiral: kappa < 1 leaves the rest of the step without a field.
  Under the J < 0 sublattice gauge, [10] lines alternate and [11] lines stay coherent: always record the direction.
  The vacancy pattern and the field pattern come from independent streams, so one field realisation can be compared
  across p (common random numbers for the dilution x field runs).
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Disorder:
    L: int
    h: np.ndarray            # (N,) site fields including h_0, in units of J
    J: np.ndarray            # (2N,) bond couplings, right bonds then down bonds; negative for the J < 0 sector
    occ: np.ndarray          # (N,) bool, occupied sites
    meta: dict = field(default_factory=dict)


def streams(seed):
    """Independent generators for (vacancies, fields, offsets) from one seed or SeedSequence entropy list."""
    ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    return [np.random.default_rng(s) for s in ss.spawn(3)]


# ------------------------------------------------------------------------------------------ site disorder ----------
def vacancies(L, p, rng):
    """Site dilution: each site occupied with probability p (p = 1: no vacancies, no random numbers consumed)."""
    if p >= 1.0:
        return np.ones(L * L, bool)
    return rng.random(L * L) < p


def gaussian_fields(L, Delta, rng):
    return Delta * rng.standard_normal(L * L)


def bimodal_fields(L, Delta, rng):
    return Delta * rng.choice((-1.0, 1.0), L * L)


def point_kinks(L, rho, hk, rng):
    """Random-sign point kinks scattered over the whole surface: each site is a kink with probability rho."""
    kink = rng.random(L * L) < rho
    return np.where(kink, hk * rng.choice((-1.0, 1.0), L * L), 0.0)


# ------------------------------------------------------------------------------------------ step geometry ----------
def step_lines(L, W, direction="10"):
    """Step-edge sites as an (n_lines, L) array of site indices, each row ordered along its line.

    [10]: rows y = 0, W, 2W, ...; along-line coordinate x.
    [11]: diagonals x + y = c (mod L), c = 0, W, 2W, ...; site (x, c - x); along-line coordinate x.
    W must divide L, so the step pattern is periodic.
    """
    if L % W:
        raise ValueError(f"terrace width W = {W} must divide L = {L}")
    x = np.arange(L)
    if direction == "10":
        return np.array([y * L + x for y in range(0, L, W)])
    if direction == "11":
        return np.array([((c - x) % L) * L + x for c in range(0, L, W)])
    raise ValueError("direction must be '10' or '11'")


def kink_lines(L, W, ell, kappa, hk, rng, direction="10"):
    """Same-sign kink segments along the steps.

    Each step line is cut into consecutive blocks of ell sites (random offset per line; if ell does not divide L the
    block across the offset seam is shorter). Each block is kinked with probability kappa and then carries the field
    +hk or -hk on all its sites (independent sign per block). ell = 1: random-sign point kinks on the steps.
    Returns (h, info) with the realised kink-site fraction rho_actual.
    """
    lines = step_lines(L, W, direction)
    h = np.zeros(L * L)
    nblk = -(-L // ell)
    for line in lines:
        val = np.where(rng.random(nblk) < kappa, hk * rng.choice((-1.0, 1.0), nblk), 0.0)
        seq = np.repeat(val, ell)[:L]
        h[line] = np.roll(seq, rng.integers(L))
    info = dict(rho_actual=float(np.count_nonzero(h)) / (L * L), n_lines=len(lines))
    return h, info


def cross_step_couplings(L, W, Jp, direction="10", J0=1.0):
    """Bond couplings (2N,) with J' on the bonds that cross a step edge and J0 elsewhere.

    The step edge row (or diagonal) is the first row of each terrace; the bonds crossing the step join it to the last
    row of the terrace below: [10] the down bonds of rows y = W-1 (mod W); [11] the right and down bonds of sites with
    x + y = W-1 (mod W).
    """
    N = L * L
    J = np.full(2 * N, float(J0))
    y, x = np.divmod(np.arange(N), L)
    if direction == "10":
        J[N:][(y % W) == W - 1] = Jp * J0
    elif direction == "11":
        sel = ((x + y) % W) == W - 1
        J[:N][sel] = Jp * J0
        J[N:][sel] = Jp * J0
    else:
        raise ValueError("direction must be '10' or '11'")
    return J


def staggered(L):
    """The sublattice gauge factor eps_i = (-1)^(x+y) (needs even L on the periodic lattice)."""
    if L % 2:
        raise ValueError("the sublattice gauge needs even L")
    y, x = np.divmod(np.arange(L * L), L)
    return np.where((x + y) % 2 == 0, 1, -1).astype(np.int8)


# --------------------------------------------------------------------------------------------------- build ----------
def build(L, seed, *, p=1.0, field="gauss", Delta=None, rho=None, hk=None, W=None, ell=1, kappa=1.0,
          direction="10", Jp=1.0, h0=0.0, Jsign=1):
    """One disorder realisation.

    field: 'gauss' / 'bimodal' (Delta), 'point_kinks' (rho, hk; scattered over the surface), 'kink_lines' (W, ell,
           kappa, hk; on step edges), or None (no random field).
    Jp is applied on step-crossing bonds whenever W is given; Jsign = -1 gives the racemic-compound sector (J < 0).
    """
    r_vac, r_fld, _ = streams(seed)
    N = L * L
    occ = vacancies(L, p, r_vac)
    meta = dict(L=L, p=p, field=field, h0=h0, Jsign=Jsign, direction=direction if W else None, W=W, Jp=Jp if W else 1.0)
    if field in ("gauss", "bimodal"):
        h = (gaussian_fields if field == "gauss" else bimodal_fields)(L, Delta, r_fld)
        meta.update(Delta=Delta, rho=1.0, ell=1, hk=None, Delta_eff2=Delta ** 2)
    elif field == "point_kinks":
        h = point_kinks(L, rho, hk, r_fld)
        meta.update(rho=rho, ell=1, hk=hk, Delta_eff2=rho * hk ** 2,
                    rho_actual=float(np.count_nonzero(h)) / N)
    elif field == "kink_lines":
        h, info = kink_lines(L, W, ell, kappa, hk, r_fld, direction)
        rho_nom = kappa / W
        meta.update(rho=rho_nom, kappa=kappa, ell=ell, hk=hk, Delta_eff2=rho_nom * ell * hk ** 2, **info)
    elif field is None:
        h = np.zeros(N)
        meta.update(Delta_eff2=0.0)
    else:
        raise ValueError(f"unknown field type {field!r}")
    h = h + h0
    J = cross_step_couplings(L, W, Jp, direction) if W else np.ones(2 * N)
    if Jsign < 0:
        J = -J
    return Disorder(L=L, h=h, J=J, occ=occ, meta=meta)
