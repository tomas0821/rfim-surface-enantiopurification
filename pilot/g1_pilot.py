"""Gate G1 pilot: breakup length of the enantiopure (aligned) ground state, Gaussian point fields.

For each realisation z (i.i.d. N(0,1), periodic L x L, J = 1) we compute Delta*(z), the random-field
strength above which the aligned state is no longer the exact ground state. Then
P_FM(L, Delta) = Prob[Delta*(z) > Delta]   (Seppala & Alava's |m| = 1 probability), and the
breakup length L_b(Delta) is defined by P_FM(L_b, Delta) = 1/2, i.e. Delta_b(L) = median Delta*.

  run    : the G1 size sweep (point fields, no dilution)
  extra  : beyond G1 -- dilution p and same-sign kink lines of length l on step rows, at L = 128
Raw output: results/<name>.json (list of [L, realisation, Delta*, n_solves, seconds]).
"""
import json
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from rfim_gs import delta_star, square_bonds, largest_cluster  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def lam_guess(L):
    return 1.25 * np.sqrt(2.1 / np.log(max(L, 8) / 6.6)) + 0.15


def task_point(args):
    L, k = args
    z = np.random.default_rng([2026, 12, L, k]).normal(size=L * L)
    t = time.time()
    d, n = delta_star(L, z, lam0=lam_guess(L))
    return [L, k, d, n, time.time() - t]


def task_dilute(args):
    L, p, k = args
    rng = np.random.default_rng([2027, int(round(p * 100)), L, k])
    occ = rng.random(L * L) < p
    z = rng.normal(size=L * L)
    # Disconnected islands align with their own net field at any Delta > 0 (exactly decoupled), so the
    # enantiopure state is defined on the largest connected adsorbate cluster.
    big = largest_cluster(L, occ)
    t = time.time()
    d, n = delta_star(L, z, occ=big, lam0=lam_guess(L))
    return [L, p, k, d, n, time.time() - t, float(big.mean()), float(occ.mean())]


def task_line(args):
    """Step rows every W rows; every step site carries a kink field of sign constant along
    segments of length l (independent random sign per segment). rho = 1/W, Delta_eff^2 = rho*l*h_k^2."""
    L, W, ell, k = args
    rng = np.random.default_rng([2028, W, ell, L, k])
    z = np.zeros((L, L))
    nseg = L // ell
    for r in range(0, L, W):
        signs = rng.choice((-1.0, 1.0), nseg)
        shift = rng.integers(ell)
        z[r] = np.roll(np.repeat(signs, ell), shift)
    z = z.ravel()
    if abs(z.sum()) < 1e-12:  # exact tie between the two aligned states: break it deterministically
        z[0] *= 1.0 + 1e-9
    t = time.time()
    d, n = delta_star(L, z, lam0=1.5 / np.sqrt(ell) + 0.3)
    return [L, W, ell, k, d, n, time.time() - t]


def run_pool(fn, tasks, name, workers=12):
    os.makedirs(RES, exist_ok=True)
    out, t0 = [], time.time()
    log = open(os.path.join(RES, f"{name}.jsonl"), "a")  # incremental: a crash loses nothing
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            r = [float(x) if isinstance(x, (np.floating, np.integer)) else x for x in r]
            out.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if (i + 1) % 200 == 0:
                print(f"{name}: {i + 1}/{len(tasks)} done, {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(RES, f"{name}.json"), "w") as f:
        json.dump(out, f)
    print(f"{name}: finished {len(tasks)} tasks in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        sizes = [(16, 400), (24, 400), (32, 400), (48, 400), (64, 400), (96, 400), (128, 400),
                 (181, 300), (256, 200), (362, 200)]
        tasks = [(L, k) for L, n in sizes for k in range(n)]
        tasks.sort(key=lambda t: -t[0])  # big first inside the pool for load balance
        run_pool(task_point, tasks, "g1_point")
    elif mode == "big":  # L = 512 follow-up (~20 min wall on 12 threads)
        run_pool(task_point, [(512, k) for k in range(100)], "g1_point_512")
    elif mode == "dilution":
        run_pool(task_dilute, [(128, p, k) for p in (1.0, 0.9, 0.8, 0.7) for k in range(200)], "extra_dilution")
    elif mode == "lines":
        run_pool(task_line, [(128, 2, ell, k) for ell in (1, 4, 16, 64) for k in range(200)], "extra_lines")
