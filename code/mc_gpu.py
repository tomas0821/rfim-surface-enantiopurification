"""Batched checkerboard Metropolis on the GPU (torch) for Stage 2 [plan amendment A8].

Same model, convention and update rule as code/mc_square.py (the CPU kernel validated in G2):
    H = -J sum_<ij> s_i s_j - sum_i (H + h_i) s_i ,   distinct nearest-neighbour pairs, periodic L x L, L even,
spins in {-1, +1}, vacancies 0 (never flip); one sweep = the two checkerboard colours in turn, each site of the
colour attempted once with the Metropolis rule (accept if dE <= 0, else with probability exp(-dE / T)).

What differs from the CPU kernel is only how the work is laid out: B independent systems of one size L advance
together as a (B, L, L) tensor, each with its own site fields, vacancies, temperature T_b and uniform field H_b. The
random numbers come from a torch Philox generator, so trajectories differ from mc_square.py and agreement is checked
statistically (gates/g2_gpu.py) and, for the update logic itself, exactly in float64 against a numpy replica that
consumes the same random numbers (code/test_mc_gpu.py).

Precision: the dynamics run in float32 by default (dE, exp and the uniform variates; acceptance probabilities below
~6e-8 are resolved as 0, which at T >= 1.5 and |h| <~ 6 affects only moves with dE > 25; conversely a uniform drawn
as exactly 0, probability 2^-24 per attempt, accepts any move whose float32 exp(-dE/T) is nonzero, a spurious
excitation rate ~6e-8 per attempt that is visible only deep in the ordered phase, e.g. T = 0.25). Observables are computed
in float64 from the exact (float64) fields and accumulated in float64.

Measurements: run() measures every `every` sweeps and returns block means over blocks of `block` sweeps, for each
system: m, |m|, m^2, m^4, E, E^2 per occupied site and, when a reference configuration is given (the exact ground
state), the overlap q = (1/N_occ) sum_i s_i s_i^ref. Block j covers sweeps (j*block, (j+1)*block] and its
measurements fall at sweeps j*block + every, ..., (j+1)*block, the same convention as gates/g3b_dynamics.py.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch

# The kernel is compiled with dynamic shapes (one graph for every B, L); dtype changes still recompile, so keep headroom
for _name in ("recompile_limit", "cache_size_limit"):
    if hasattr(torch._dynamo.config, _name):
        setattr(torch._dynamo.config, _name, 64)

OBS = ("m", "am", "m2", "m4", "E", "E2", "q")


def _half_sweep(s, h, beta, mask, r, J: float):
    """One colour class: s (B, L, L) spins, h total site field, beta (B, 1, 1), mask colour & occupied, r uniforms."""
    nb = s.roll(1, 1) + s.roll(-1, 1) + s.roll(1, 2) + s.roll(-1, 2)
    dE = 2.0 * s * (J * nb + h)
    flip = (r < torch.exp(-beta * dE)) & mask
    return torch.where(flip, -s, s)


_COMPILED = {}


def _kernel(compile_: bool):
    if not compile_:
        return _half_sweep
    if "k" not in _COMPILED:
        # dynamic shapes: one compiled kernel serves every (B, L); static shapes recompile per batch size and fall back
        # to eager past dynamo's recompile limit (measured 2026-12-07: dynamic 3.05-3.15 G/s at B, L varied, no recompile)
        _COMPILED["k"] = torch.compile(_half_sweep, dynamic=True, fullgraph=True)
    return _COMPILED["k"]


class Batch:
    """B independent L x L systems.

    h:   (B, N) or (B, L, L) quenched site fields (numpy or torch); N = L * L, row-major as in disorder.py.
    T:   (B,) temperatures (or a scalar).
    occ: (B, N) occupation (bool) or None for no vacancies.
    H:   (B,) uniform field (or a scalar), added to h on occupied sites.
    """

    def __init__(self, L, h, T, occ=None, H=0.0, J=1.0, device=None, seed=0, dtype=torch.float32, compile=False):
        if L % 2:
            raise ValueError("L must be even for the periodic checkerboard")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.L, self.J, self.dtype = int(L), float(J), dtype
        h = np.asarray(h.cpu() if torch.is_tensor(h) else h, float).reshape(-1, L, L)
        B = h.shape[0]
        self.B = B
        occ = np.ones((B, L, L), bool) if occ is None else np.asarray(occ, bool).reshape(B, L, L)
        Hb = np.broadcast_to(np.asarray(H, float), (B,)).reshape(B, 1, 1)
        Tb = np.broadcast_to(np.asarray(T, float), (B,))
        htot = np.where(occ, h + Hb, 0.0)
        dev = self.device
        self.h64 = torch.as_tensor(htot, dtype=torch.float64, device=dev)
        self.h = self.h64.to(dtype)
        self.occ = torch.as_tensor(occ, device=dev)
        self.T = torch.as_tensor(Tb.copy(), dtype=torch.float64, device=dev)
        self.beta = (1.0 / self.T).to(dtype).view(B, 1, 1)
        yy, xx = torch.meshgrid(torch.arange(L, device=dev), torch.arange(L, device=dev), indexing="ij")
        par = (xx + yy) % 2
        self.masks = [(par == c).unsqueeze(0) & self.occ for c in (0, 1)]
        self.n_occ = self.occ.sum((1, 2)).to(torch.float64)
        if torch.any(self.n_occ == 0):
            raise ValueError("a system has no occupied site")
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed))
        self.kernel = _kernel(compile)
        self.compiled = bool(compile)
        self.s = None
        self.sweeps_done = 0
        self.wall = None  # set_wall(): hard wall in the overlap with a reference configuration

    # ---------------------------------------------------------------------------------------------- state ---------
    def set_spins(self, start="hot"):
        """'hot' (independent +-1), 'up', 'down', or an array (B, N) / (B, L, L) of spins (e.g. ground states)."""
        B, L, dev = self.B, self.L, self.device
        if isinstance(start, str):
            if start == "hot":
                s = torch.where(torch.rand(B, L, L, generator=self.gen, device=dev) < 0.5, -1.0, 1.0)
            elif start in ("up", "cold"):
                s = torch.ones(B, L, L, device=dev)
            elif start == "down":
                s = -torch.ones(B, L, L, device=dev)
            else:
                raise ValueError(start)
        else:
            a = np.asarray(start.cpu() if torch.is_tensor(start) else start, float).reshape(B, L, L)
            s = torch.as_tensor(a, device=dev)
        self.s = torch.where(self.occ, s.to(self.dtype), torch.zeros((), dtype=self.dtype, device=dev))
        self.sweeps_done = 0
        return self

    def set_wall(self, ref, side, qc=0.7):
        """Restrict each system to one side of the overlap q = sum_i s_i ref_i / N_occ: side 'ord' keeps q > qc, side
        'br' keeps q <= qc (complementary, mutually exclusive regions). A colour update that would leave the region is
        rejected as a whole. Each colour update is reversible with respect to the Boltzmann weight (its sites do not
        interact), so with this rejection it stays reversible with respect to the weight restricted to the region."""
        R = self.ref_tensor(ref).to(self.dtype) * self.occ
        k = torch.floor(qc * self.n_occ + 1e-9).to(self.dtype)
        self.wall = (R, k, {"ord": True, "br": False}[side])
        self.wall_try = 0
        self.wall_rej = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        if not bool(self._inside(self.s).all()):
            raise ValueError("a starting configuration lies outside the wall")
        return self

    def _inside(self, s):
        R, k, above = self.wall
        S = (s * R).sum((1, 2))  # exact: an integer far below 2^24
        return (S > k) if above else (S <= k)

    def spins(self):
        return self.s.to(torch.int8).cpu().numpy().reshape(self.B, -1)

    # ---------------------------------------------------------------------------------------------- dynamics ------
    def sweep(self, n=1, randoms=None):
        """n sweeps. `randoms`, for tests only: a callable (colour) -> (B, L, L) uniforms replacing the generator."""
        s = self.s
        for _ in range(n):
            for c in (0, 1):
                r = randoms(c) if randoms is not None else torch.rand(
                    self.B, self.L, self.L, generator=self.gen, device=self.device, dtype=self.dtype)
                new = self._step(s, c, r)
                if self.wall is not None:
                    ok = self._inside(new)
                    self.wall_try += 1
                    self.wall_rej += (~ok).to(torch.float64)
                    new = torch.where(ok.view(-1, 1, 1), new, s)
                s = new
        self.s = s
        self.sweeps_done += n
        return self

    def _step(self, s, c, r):
        try:
            return self.kernel(s, self.h, self.beta, self.masks[c], r, self.J)
        except Exception as e:  # noqa: BLE001  (a missing compiler toolchain surfaces at the first compiled call)
            if not self.compiled:
                raise
            warnings.warn(f"torch.compile kernel failed ({type(e).__name__}: {str(e)[:200]}); using the eager kernel")
            self.kernel, self.compiled = _half_sweep, False
            return self.kernel(s, self.h, self.beta, self.masks[c], r, self.J)

    # ---------------------------------------------------------------------------------------------- observables ---
    def measure(self, ref=None):
        """Per-system m, E per occupied site (float64), and the overlap q with `ref` (a (B, L, L) tensor) if given."""
        s = self.s.to(torch.float64)
        bonds = (s * s.roll(-1, 1)).sum((1, 2)) + (s * s.roll(-1, 2)).sum((1, 2))
        m = s.sum((1, 2)) / self.n_occ
        E = (-self.J * bonds - (self.h64 * s).sum((1, 2))) / self.n_occ
        q = (s * ref).sum((1, 2)) / self.n_occ if ref is not None else None
        return m, E, q

    def ref_tensor(self, ref):
        a = np.asarray(ref, float).reshape(self.B, self.L, self.L)
        return torch.as_tensor(a, dtype=torch.float64, device=self.device)

    def run(self, n_sweeps, every=10, block=1000, ref=None):
        """Advance n_sweeps (a multiple of block; block a multiple of every) measuring every `every` sweeps. Returns
        {obs: (n_blocks, B) float64 numpy array of block means}, with 'q' only when ref (B, N) is given, plus
        'block_end': (n_blocks,) sweep counts (relative to the start of this call)."""
        if block % every or n_sweeps % block:
            raise ValueError("need n_sweeps % block == 0 and block % every == 0")
        R = self.ref_tensor(ref) if ref is not None and not torch.is_tensor(ref) else ref
        keys = [k for k in OBS if k != "q" or R is not None]
        nb, per = n_sweeps // block, block // every
        out = {k: np.empty((nb, self.B)) for k in keys}
        for b in range(nb):
            acc = {k: torch.zeros(self.B, dtype=torch.float64, device=self.device) for k in keys}
            for _ in range(per):
                self.sweep(every)
                m, E, q = self.measure(R)
                m2 = m * m
                acc["m"] += m
                acc["am"] += m.abs()
                acc["m2"] += m2
                acc["m4"] += m2 * m2
                acc["E"] += E
                acc["E2"] += E * E
                if R is not None:
                    acc["q"] += q
            for k in keys:
                out[k][b] = (acc[k] / per).cpu().numpy()
        out["block_end"] = (np.arange(1, nb + 1) * block).astype(np.int64)
        return out


def window(res, a, b):
    """Means over sweeps (a, b] of one run() result: {obs: (B,)}; a and b must fall on block edges."""
    end = res["block_end"]
    blk = end[1] - end[0] if end.size > 1 else end[0]
    sel = (end > a) & (end <= b)
    if sel.sum() * blk != b - a:
        raise ValueError(f"window ({a}, {b}] is not aligned with blocks of {blk}")
    return {k: v[sel].mean(0) for k, v in res.items() if k != "block_end"}


def batch_err(x, nbins=10):
    """Standard error of the mean of block means x (n_blocks, B) by re-binning into nbins bins (blocks >> tau)."""
    n = x.shape[0] // nbins * nbins
    if n < nbins or nbins < 2:
        return np.full(x.shape[1:], np.nan)
    xb = x[x.shape[0] - n:].reshape(nbins, -1, *x.shape[1:]).mean(1)
    return xb.std(0, ddof=1) / np.sqrt(nbins)
