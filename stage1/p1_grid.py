"""p = 1 reference for the dilution x field grids (figure stage1_dilution_cap): the Stage 1 'grid' task run unchanged on
the undiluted lattice, so that Δ_b(p)/Δ_b(1) uses the same domain(5 %) criterion and the same ⟨|m|⟩ = 1/2 crossing
at every p [A6]. Stage 1 never ran p = 1 grids (p = 1 used the P_FM bisection), hence this addendum.

Configs (added here, not in stage1.py, so the production driver stays as run on the cluster):
  dil_gauss_p1.0      Gaussian points, grid Δ_eff 0.25-1.8 (28 geometric points)
  dil_lines_l20_p1.0  kink lines ℓ = 20 along [10], ρ = 0.1, grid Δ_eff 0.25-3.4
Seeds: seed_of uses the family, so realisation k has the same field draws as 'gauss' / 'lines_l20' k and as the diluted
grids (common random numbers across p). Results stream to stage1/results_local/<config>.jsonl, one line per
realisation; reruns skip what is done.
Run with the PyMaxflow venv:  ~/.venvs/rfim/bin/python stage1/p1_grid.py [--L 512] [--n 150] [--workers 12]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage1 as S  # noqa: E402

OUT = os.path.join(HERE, "results_local")
S.DIL_GRID["gauss"][1.0] = (0.25, 1.8)
S.DIL_GRID["kink_lines"][1.0] = (0.25, 3.4)
NEW = {"dil_gauss_p1.0": dict(family="gauss", build=dict(field="gauss", Delta=1.0, p=1.0)),
       "dil_lines_l20_p1.0": dict(family="lines_l20", build=dict(S.LINES, ell=20, direction="10", p=1.0))}
for nm, c in NEW.items():
    S.CONFIGS[nm] = dict(name=nm, kind="grid", prio=9, sizes={}, family=c["family"], p=1.0, build=c["build"])


def task(args):
    nm, L, k = args
    return nm, S.run_task(nm, L, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--configs", default=",".join(NEW))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    todo = []
    for nm in a.configs.split(","):
        f = os.path.join(OUT, f"{nm}.jsonl")
        done = {(r["L"], r["k"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
        todo += [(nm, a.L, k) for k in range(a.n) if (a.L, k) not in done]
    print(f"{len(todo)} tasks, {a.workers} workers", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, (nm, out) in enumerate(pool.imap_unordered(task, todo), 1):
            with open(os.path.join(OUT, f"{nm}.jsonl"), "a") as fh:
                fh.write(json.dumps(out) + "\n")
            if i % 12 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print("P1GRID DONE", flush=True)


if __name__ == "__main__":
    main()
