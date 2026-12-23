"""Replica exchange in temperature (parallel tempering) on top of the batched GPU Metropolis kernel [amendment A10].

R disorder realisations x M temperatures T_0 < ... < T_{M-1} run as one mc_gpu.Batch of B = R*M systems; system r*M + i
is replica i of realisation r. Spins never move between systems: an accepted exchange swaps the two replicas'
temperatures. slot[r, j] is the replica of realisation r that currently holds temperature j, and temp_of[r, i] its
inverse. Between exchanges every replica does plain checkerboard Metropolis at its current temperature (the kernel
validated in G2-GPU, unchanged).

Exchange step (every `ex_every` sweeps): pairs (j, j+1) with j even, then j odd on the next step, for all realisations
at once; accept with min(1, exp[(beta_j - beta_{j+1}) (E_a - E_b)]), where E_a and E_b are the total energies of the
replicas at T_j and T_{j+1} (all replicas of a realisation share its fields, so the field term is part of E).

Observables are recorded per (realisation, temperature) by gathering through slot, in the same block-mean format as
Batch.run but with shape (n_blocks, R, M). Diagnostics: per-pair acceptance and round trips (a replica that goes from
T_0 to T_{M-1} and back counts one trip).
"""
from __future__ import annotations

import numpy as np
import torch

from mc_gpu import OBS, Batch


class PT:
    def __init__(self, L, h, Ts, occ=None, J=1.0, device=None, seed=0, dtype=torch.float32, compile=False):
        h = np.asarray(h, float).reshape(-1, L * L)
        self.R, self.M, self.L = h.shape[0], len(Ts), int(L)
        Ts = np.asarray(Ts, float)
        if np.any(np.diff(Ts) <= 0):
            raise ValueError("temperatures must increase")
        R, M = self.R, self.M
        occB = None if occ is None else np.repeat(np.asarray(occ, bool).reshape(R, -1), M, axis=0)
        self.bt = Batch(L, np.repeat(h, M, axis=0), np.tile(Ts, R), occ=occB, J=J, device=device, seed=seed,
                        dtype=dtype, compile=compile)
        dev = self.dev = self.bt.device
        self.Ts = torch.as_tensor(Ts, dtype=torch.float64, device=dev)
        self.betas = 1.0 / self.Ts
        ar = torch.arange(M, device=dev)
        self.slot = ar.repeat(R, 1).clone()  # (R, M): replica at temperature j
        self.temp_of = ar.repeat(R, 1).clone()  # (R, M): temperature index of replica i
        self.base = (torch.arange(R, device=dev) * M).view(R, 1)
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(seed) ^ 0x5EED)
        self.parity = 0
        self.n_try = torch.zeros(M - 1, dtype=torch.float64, device=dev)
        self.n_acc = torch.zeros(M - 1, dtype=torch.float64, device=dev)
        self.label = torch.zeros(R, M, dtype=torch.int8, device=dev)  # +1 last extreme was T_0, -1 was T_{M-1}
        self.trips = torch.zeros(R, dtype=torch.float64, device=dev)
        self._sign = 1.0  # tests only: -1 makes a deliberately wrong exchange rule (negative control)

    # ------------------------------------------------------------------------------------------------ state ------
    def set_spins(self, start):
        """'hot', 'up', 'down', or per-realisation spins (R, N) copied to all M replicas, or (R*M, N)."""
        if isinstance(start, str):
            self.bt.set_spins(start)
        else:
            a = np.asarray(start, float).reshape(-1, self.L * self.L)
            self.bt.set_spins(np.repeat(a, self.M, axis=0) if a.shape[0] == self.R else a)
        return self

    def set_wall(self, ref, side, qc=0.7):
        """Hard wall for every replica (Batch.set_wall); ref (R, N). Exchanges swap temperatures, never spins, so they
        keep every replica inside its region."""
        self.bt.set_wall(np.repeat(np.asarray(ref, float).reshape(self.R, -1), self.M, axis=0), side, qc)
        return self

    def _apply_temperatures(self):
        T = self.Ts[self.temp_of].reshape(-1)
        self.bt.T = T
        self.bt.beta = (1.0 / T).to(self.bt.dtype).view(-1, 1, 1)

    def gather(self, x):
        """(B,) per-system values -> (R, M) per temperature."""
        return x.view(self.R, self.M).gather(1, self.slot)

    # ------------------------------------------------------------------------------------------------ exchange ---
    def exchange(self, E_per_occ):
        R, M = self.R, self.M
        E = (E_per_occ * self.bt.n_occ).view(R, M)  # total energies, per replica
        j = torch.arange(self.parity, M - 1, 2, device=self.dev)
        self.parity ^= 1
        if j.numel() == 0:
            return
        a, b = self.slot[:, j], self.slot[:, j + 1]
        delta = self._sign * (self.betas[j] - self.betas[j + 1]) * (E.gather(1, a) - E.gather(1, b))
        u = torch.rand(delta.shape, generator=self.gen, device=self.dev, dtype=torch.float64)
        acc = (delta >= 0) | (u < torch.exp(torch.clamp(delta, max=0.0)))
        self.slot[:, j] = torch.where(acc, b, a)
        self.slot[:, j + 1] = torch.where(acc, a, b)
        self.temp_of.scatter_(1, self.slot, torch.arange(M, device=self.dev).expand(R, M).contiguous())
        self.n_try[j] += R
        self.n_acc[j] += acc.sum(0).to(torch.float64)
        self._apply_temperatures()
        # round trips: a replica reaching T_0 after T_{M-1} completes one
        bottom, top = self.slot[:, 0], self.slot[:, M - 1]
        lb = self.label.gather(1, bottom.view(R, 1)).view(R)
        self.trips += (lb == -1).to(torch.float64)
        self.label.scatter_(1, bottom.view(R, 1), torch.ones(R, 1, dtype=torch.int8, device=self.dev))
        self.label.scatter_(1, top.view(R, 1), -torch.ones(R, 1, dtype=torch.int8, device=self.dev))

    # ------------------------------------------------------------------------------------------------ run --------
    def run(self, n_sweeps, every=10, block=1000, ex_every=10, ref=None, exchange=True):
        """Advance n_sweeps; exchange every ex_every sweeps and measure every `every` sweeps (every must be a multiple
        of ex_every). Returns {obs: (n_blocks, R, M) block means per temperature}, 'block_end', and diagnostics."""
        if block % every or n_sweeps % block or every % ex_every:
            raise ValueError("need n_sweeps % block == 0, block % every == 0, every % ex_every == 0")
        bt = self.bt
        Rf = None
        if ref is not None:
            a = np.asarray(ref, float).reshape(self.R, -1)
            Rf = bt.ref_tensor(np.repeat(a, self.M, axis=0))
        keys = [k for k in OBS if k != "q" or Rf is not None]
        nb, per, sub = n_sweeps // block, block // every, every // ex_every
        out = {k: np.empty((nb, self.R, self.M)) for k in keys}
        for b in range(nb):
            acc = {k: torch.zeros(self.R, self.M, dtype=torch.float64, device=self.dev) for k in keys}
            for _ in range(per):
                for s in range(sub):
                    bt.sweep(ex_every)
                    if s < sub - 1 and exchange:
                        self.exchange(bt.measure()[1])
                m, E, q = bt.measure(Rf)
                mg, Eg = self.gather(m), self.gather(E)
                m2 = mg * mg
                acc["m"] += mg
                acc["am"] += mg.abs()
                acc["m2"] += m2
                acc["m4"] += m2 * m2
                acc["E"] += Eg
                acc["E2"] += Eg * Eg
                if Rf is not None:
                    acc["q"] += self.gather(q)
                if exchange:
                    self.exchange(E)
            for k in keys:
                out[k][b] = (acc[k] / per).cpu().numpy()
        out["block_end"] = (np.arange(1, nb + 1) * block).astype(np.int64)
        return out

    def diagnostics(self):
        return dict(acc=(self.n_acc / torch.clamp(self.n_try, min=1)).cpu().numpy(),
                    trips=self.trips.cpu().numpy())

    def check(self):
        """Bookkeeping invariants: slot is a permutation per row, temp_of its inverse, Batch temperatures follow."""
        R, M = self.R, self.M
        assert torch.equal(torch.sort(self.slot, 1).values, torch.arange(M, device=self.dev).expand(R, M))
        assert torch.equal(self.temp_of.gather(1, self.slot), torch.arange(M, device=self.dev).expand(R, M))
        assert torch.allclose(self.bt.T.view(R, M), self.Ts[self.temp_of])
        return True
