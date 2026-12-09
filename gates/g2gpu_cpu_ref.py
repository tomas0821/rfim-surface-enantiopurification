"""CPU reference for the GPU re-validation, part (e): dilution + random fields + uniform field, which neither G2 (clean)
nor G3b (fields, no vacancies) covered. Validated CPU kernel code/mc_square.py.

L = 32, p = 0.8, Gaussian fields Delta = 0.5 from disorder.build(32, [77, r], ...), r = 0..15, hot start, 5 x 10^4
sweeps, measured every 10; window means over (25k, 50k] of m, |m|, m^2, m^4, E. Cases (T, H): (1.75, 0), (2.5, 0),
(2.5, 0.2). Output results/g2gpu_cpu_dilution.jsonl, one line per run (the script resumes).
"""
import json
import os
import sys
import zlib
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import numpy as np  # noqa: E402
import disorder as D  # noqa: E402
from mc_square import Model  # noqa: E402

OUT = os.path.join(HERE, "results", "g2gpu_cpu_dilution.jsonl")
L, P, DELTA, NSW, EVERY, A = 32, 0.8, 0.5, 50_000, 10, 25_000
CASES = ((1.75, 0.0), (2.5, 0.0), (2.5, 0.2))
NREAL = 16


def realisation(r):
    return D.build(L, [77, r], p=P, field="gauss", Delta=DELTA)


def work(d):
    dis = realisation(d["r"])
    M = Model(L, J=1.0, h=d["H"], hi=dis.h.reshape(L, L), occ=dis.occ.reshape(L, L))
    rng = np.random.default_rng(np.random.SeedSequence(2026, spawn_key=(zlib.crc32(d["id"].encode()),)))
    s = M.init_spins(rng, "hot")
    beta = 1.0 / d["T"]
    ms, es = [], []
    for t in range(1, NSW + 1):
        M.sweep(s, beta, rng)
        if t % EVERY == 0 and t > A:
            ms.append(M.magnetisation(s))
            es.append(M.energy(s))
    m, e = np.array(ms), np.array(es)
    return dict(d, m=float(m.mean()), am=float(np.abs(m).mean()), m2=float((m ** 2).mean()),
                m4=float((m ** 4).mean()), E=float(e.mean()), n=int(m.size))


if __name__ == "__main__":
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(x)["id"] for x in open(OUT) if x.strip()}
    todo = [dict(r=r, T=T, H=H, id=f"{r}|{T}|{H}") for T, H in CASES for r in range(NREAL)]
    todo = [d for d in todo if d["id"] not in done]
    print(f"{len(todo)} runs", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool, open(OUT, "a") as f:
        for res in pool.imap_unordered(work, todo):
            f.write(json.dumps(res) + "\n")
            f.flush()
