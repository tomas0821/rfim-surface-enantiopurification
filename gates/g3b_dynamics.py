"""G3b: Stage 2 dynamics test after G3 failed (notebook handoff, 2026-12-07).

Question: is plain checkerboard Metropolis enough for Stage 2 if T_min is raised, or is parallel tempering needed?
Same protocol as G3 (hot start vs the exact max-flow ground state of the same realisation), now at the Stage 2
headline strengths [G1-A2] and above T = 1.5:
  L = 64; Delta in {0.65, 1.1, 1.3}; T in {1.5, 1.75, 2.0}; 2 x 10^5 sweeps; 24 realisations.
The disorder pattern z_r is the G3 one (SeedSequence(31, spawn_key=(r,))), scaled by Delta, so Delta = 0.65 at
T = 1.5 continues the G3 question with twice the sweeps.
Observables per run, over log-bins (25k, 50k], (50k, 100k], (100k, 200k]: <|m|>, <E>, and the overlap with the ground
state q_gs = <(1/N) sum_i s_i s_i^GS> (sign-sensitive; under fields the GS overlap is a domain-resolved check).
Results stream to results/g3b.jsonl, one line per run; the script resumes.
Usage: python3 g3b_dynamics.py [n_realisations] [workers]   (default 24, 8)
"""
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
import numpy as np  # noqa: E402
from mc_square import Model, tau_int  # noqa: E402
from rfim_gs import ground_state  # noqa: E402

OUT = os.path.join(HERE, "results", "g3b.jsonl")
L, N_SWEEPS, EVERY = 64, 200_000, 10
DELTAS = (0.65, 1.1, 1.3)
TEMPS = (1.5, 1.75, 2.0)
BINS = ((25_000, 50_000), (50_000, 100_000), (100_000, 200_000))
BASE_SEED = 31  # the G3 realisations


def pattern(r):
    return np.random.default_rng(np.random.SeedSequence(BASE_SEED, spawn_key=(r,))).standard_normal(L * L)


def work(d):
    t0 = time.time()
    h = d["Delta"] * pattern(d["r"])
    M = Model(L, J=1.0, hi=h.reshape(L, L))
    gs, E_int, scale = ground_state(L, h)
    g = gs.reshape(L, L).astype(np.int8)
    E_gs = M.energy(g)
    rng = np.random.default_rng(np.random.SeedSequence(BASE_SEED + 1, spawn_key=(zlib.crc32(d["id"].encode()),)))
    s = M.init_spins(rng, start="hot") if d["start"] == "hot" else M.init_spins(rng, spins=gs)
    beta = 1.0 / d["T"]
    ms, es, qs = [], [], []
    for t in range(1, N_SWEEPS + 1):
        M.sweep(s, beta, rng)
        if t % EVERY == 0:
            ms.append(M.magnetisation(s))
            es.append(M.energy(s))
            qs.append(float((s * g).mean()))
    m, e, q = np.abs(np.array(ms)), np.array(es), np.array(qs)
    tt = np.arange(1, m.size + 1) * EVERY
    out = dict(d)
    out.update(m_gs=float(gs.mean()), E_gs=float(E_gs), wall_s=time.time() - t0)
    for k, (a, b) in enumerate(BINS):
        sel = (tt > a) & (tt <= b)
        for name, x in (("am", m[sel]), ("E", e[sel]), ("q", q[sel])):
            tau = tau_int(x)
            out[f"{name}_b{k}"] = float(x.mean())
            out[f"{name}_err_b{k}"] = float(x.std(ddof=1) * np.sqrt(2 * max(tau, 0.5) / x.size))
            out[f"{name}_tau_b{k}"] = float(tau * EVERY)
    pick = np.unique(np.geomspace(1, m.size, 100).astype(int)) - 1
    out["trace_t"] = tt[pick].tolist()
    out["trace_am"] = m[pick].round(5).tolist()
    out["trace_E"] = e[pick].round(5).tolist()
    out["trace_q"] = q[pick].round(5).tolist()
    return out


def main(nreal, workers):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = []
    for r in range(nreal):
        for D in DELTAS:
            for T in TEMPS:
                for start in ("hot", "cold"):
                    d = dict(r=r, Delta=D, T=T, start=start, L=L, n_sweeps=N_SWEEPS)
                    d["id"] = f"{r}|{D}|{T}|{start}"
                    if d["id"] not in done:
                        todo.append(d)
    print(f"{len(todo)} runs to do ({len(done)} done), {workers} workers", flush=True)
    t0 = time.time()
    with Pool(workers) as pool, open(OUT, "a") as f:
        for i, res in enumerate(pool.imap_unordered(work, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 24 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
