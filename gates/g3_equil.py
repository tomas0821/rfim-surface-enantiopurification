"""Gate G3: Stage 2 equilibration gate (plan §4).

L = 64, Gaussian random fields h_i = Delta z_i with Delta = 0.65 J, plain checkerboard Metropolis (code/mc_square.py).
For each disorder realisation and temperature, two runs of 10^5 sweeps from
  hot  : random spins
  cold : the exact ground state of the same realisation (pilot/rfim_gs.py, max-flow)
The gate (plan): at T = 1.0 and 1.5 the two starts agree in <|m|> and <E> over the last three log-bins
([12.5k, 25k), [25k, 50k), [50k, 100k) sweeps); the T -> 0 extrapolation of cold-start <|m|> matches the exact m0.
T = 0.5 and 0.75 are added for that extrapolation. Results stream to results/g3.jsonl (one line per run).
Usage: python3 g3_equil.py [n_realisations]   (default 24)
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

OUT = os.path.join(HERE, "results", "g3.jsonl")
L, DELTA, N_SWEEPS, EVERY = 64, 0.65, 100_000, 10
TEMPS = (0.5, 0.75, 1.0, 1.5)
BINS = ((12_500, 25_000), (25_000, 50_000), (50_000, 100_000))
BASE_SEED = 31


def realisation(r):
    z = np.random.default_rng(np.random.SeedSequence(BASE_SEED, spawn_key=(r,))).standard_normal(L * L)
    return DELTA * z


def work(d):
    t0 = time.time()
    h = realisation(d["r"])
    M = Model(L, J=1.0, hi=h.reshape(L, L))
    gs, E_int, scale = ground_state(L, h)
    E_gs = M.energy(gs.reshape(L, L))
    rng = np.random.default_rng(np.random.SeedSequence(BASE_SEED, spawn_key=(zlib.crc32(d["id"].encode()),)))
    s = M.init_spins(rng, start="hot") if d["start"] == "hot" else M.init_spins(rng, spins=gs)
    beta = 1.0 / d["T"]
    ms, es = [], []
    for t in range(1, N_SWEEPS + 1):
        M.sweep(s, beta, rng)
        if t % EVERY == 0:
            ms.append(M.magnetisation(s))
            es.append(M.energy(s))
    m, e = np.abs(np.array(ms)), np.array(es)
    tt = np.arange(1, m.size + 1) * EVERY
    out = dict(d)
    out.update(m_gs=float(gs.mean()), E_gs=float(E_gs), E_gs_cut=float(E_int / scale / (L * L)),
               m_final=float(M.magnetisation(s)), wall_s=time.time() - t0)
    for k, (a, b) in enumerate(BINS):
        sel = (tt > a) & (tt <= b)
        out[f"am_b{k}"] = float(m[sel].mean())
        out[f"E_b{k}"] = float(e[sel].mean())
        # error of a bin mean from the integrated autocorrelation time (in samples of EVERY sweeps)
        for name, x in (("am", m[sel]), ("E", e[sel])):
            tau = tau_int(x)
            out[f"{name}_err_b{k}"] = float(x.std(ddof=1) * np.sqrt(2 * max(tau, 0.5) / x.size))
            out[f"{name}_tau_b{k}"] = float(tau * EVERY)
    # coarse trace for plots: 100 log-spaced points
    pick = np.unique(np.geomspace(1, m.size, 100).astype(int)) - 1
    out["trace_t"] = tt[pick].tolist()
    out["trace_am"] = m[pick].round(5).tolist()
    out["trace_E"] = e[pick].round(5).tolist()
    return out


def main(nreal):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    todo = []
    for r in range(nreal):
        for T in TEMPS:
            for start in ("hot", "cold"):
                d = dict(r=r, T=T, start=start, L=L, Delta=DELTA, n_sweeps=N_SWEEPS)
                d["id"] = f"{r}|{T}|{start}"
                if d["id"] not in done:
                    todo.append(d)
    print(f"{len(todo)} runs to do ({len(done)} done)", flush=True)
    t0 = time.time()
    with Pool(12) as pool, open(OUT, "a") as f:
        for i, res in enumerate(pool.imap_unordered(work, todo), 1):
            f.write(json.dumps(res) + "\n")
            f.flush()
            if i % 12 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24)
