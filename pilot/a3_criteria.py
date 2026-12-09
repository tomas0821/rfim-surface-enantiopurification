"""[G1-A3] prototype: which breakup criterion to use under dilution.

The G1 extras showed that under site dilution the |m| = 1 criterion (P_FM) on the largest cluster is triggered by
dangling ends flipping on their own (|h| > J), not by Imry-Ma domains. This script computes exact ground states on a
grid of field strengths Delta for the pilot's diluted realisations (same seeds as g1_pilot.task_dilute, extended to
L = 32-256) and records, per Delta, everything the candidate criteria need:
  P_FM        |m| = 1 on the largest cluster                        (the G1 definition; reference)
  P_FM(core)  |m| = 1 on the 2-core of the largest cluster           (tree-like appendages removed)
  domain(f)   largest minority domain >= f * cluster size           (f chosen at analysis time)
  mag(c)      <|m|> on the cluster reaches c                        (the "<|m|>(L) crossing")
and the non-cooperative fractions (isolated islands; dangling and appendage sites, and how many of them are flipped).
Output: results/a3_criteria.jsonl, one line per realisation (arrays over the Delta grid); resumes.
Usage: python3 a3_criteria.py [workers]   (default 3)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import numpy as np  # noqa: E402
from rfim_gs import ground_state, largest_cluster, square_bonds  # noqa: E402
from analysis import domain_stats, noncooperative, two_core, degree  # noqa: E402

OUT = os.path.join(HERE, "results", "a3_criteria.jsonl")
# per-p field grids (40 geometric points): under dilution the cluster breaks at much weaker fields (pilot medians of
# Delta* at L = 128: 0.81, 0.43, 0.26, 0.14 for p = 1, 0.9, 0.8, 0.7)
GRIDS = {1.0: np.geomspace(0.40, 2.40, 40), 0.9: np.geomspace(0.15, 2.00, 40), 0.8: np.geomspace(0.07, 1.60, 40),
         0.7: np.geomspace(0.03, 1.20, 40)}
PLAN = [(32, p, 400) for p in (1.0, 0.9, 0.8, 0.7)] + [(64, p, 400) for p in (1.0, 0.9, 0.8, 0.7)] + \
       [(128, p, 200) for p in (1.0, 0.9, 0.8, 0.7)] + [(256, p, 60) for p in (1.0, 0.8)]


def work(task):
    L, p, k = task
    t0 = time.time()
    rng = np.random.default_rng([2027, int(round(p * 100)), L, k])  # = g1_pilot.task_dilute
    occ = rng.random(L * L) < p
    z = rng.normal(size=L * L)
    bonds = square_bonds(L)
    big = largest_cluster(L, occ, bonds)
    core = two_core(L, big, bonds)
    dang = big & (degree(L, big, bonds) <= 1)
    geo = noncooperative(L, occ, big, bonds)
    rec = dict(L=L, p=p, k=k, **geo, n_cluster=int(big.sum()), n_core=int(core.sum()))
    cols = {c: [] for c in ("am", "big_min_frac", "n_min", "min_frac", "am_core", "big_min_core_frac",
                            "flip_app_frac", "flip_dang_frac")}
    for lam in GRIDS[p]:
        s, _, _ = ground_state(L, lam * z, occ=big, bonds=bonds)
        s = s.astype(np.int64)
        st = domain_stats(L, s, big, bonds)
        maj = 1 if s[big].sum() >= 0 else -1
        sc = np.where(core, s, 0)
        stc = domain_stats(L, sc, core, bonds) if core.any() else dict(am=np.nan, big_minority_frac=np.nan)
        flipped = big & (s == -maj)
        app = big & ~core
        cols["am"].append(st["am"])
        cols["big_min_frac"].append(st["big_minority_frac"])
        cols["n_min"].append(st["n_minority"])
        cols["min_frac"].append(st["minority_frac"])
        cols["am_core"].append(stc["am"])
        cols["big_min_core_frac"].append(stc["big_minority_frac"])
        cols["flip_app_frac"].append(float((flipped & app).sum()) / max(int(app.sum()), 1))
        cols["flip_dang_frac"].append(float((flipped & dang).sum()) / max(int(dang.sum()), 1))
    rec.update({c: [round(float(v), 6) for v in vals] for c, vals in cols.items()})
    rec["grid"] = [round(float(g), 6) for g in GRIDS[p]]
    rec["sec"] = time.time() - t0
    return rec


def main(workers):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["L"], r["p"], r["k"]))
    tasks = [(L, p, k) for L, p, n in PLAN for k in range(n) if (L, p, k) not in done]
    tasks.sort(key=lambda t: -t[0])  # big first for load balance
    print(f"{len(tasks)} realisations to do ({len(done)} done), 40-point grids per p", flush=True)
    t0 = time.time()
    with Pool(workers) as pool, open(OUT, "a") as f:
        for i, r in enumerate(pool.imap_unordered(work, tasks, chunksize=1), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
