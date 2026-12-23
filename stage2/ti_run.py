"""Stage 2 thermodynamic-integration runs [amendment A11] for the configs where plain Metropolis and PT cannot
equilibrate (kink lines: ordered vs line-pinned stripe states; weak point fields as a cross-check of PT).

Per realisation (same configs and seeds as stage2.py / pt_run.py), one plain-Metropolis batch with two branches:
  'ord'  : the ordered branch, started from the exact ground state, at the PT ladder temperatures up to T_ord_top and
           a descending grid below the ladder down to T = 0.25 (code/ti.py: low_grid). Short runs measure the
           restricted (ground-state-basin) ensemble; qmin, the smallest block-mean overlap with the ground state,
           tells the analysis where the branch has melted and stops being usable.
  'high' : the disordered branch above the PT ladder, beta in (0, 1/T_top] at d beta = 0.0125, from random spins.
The stripe branch between the ladder's ends comes from the hot-start PT rows (stage2/results_pt/pt.jsonl).
Output: <out>/ti.jsonl, one line per (config, L, k, branch); ti_analyze.py combines them.

    python3 ti_run.py --out results_pt [--configs a,b] [--Ls 128] [--nreal 4] [--quick]
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
import stage2 as S2  # noqa: E402
from ti import high_grid, low_grid  # noqa: E402

TI_CONFIGS = {  # config -> (T_ord_top, n realisations); the PT ladder (pt_ladders.json) fixes T_min and T_top
    "main_lines_l20_p1.0_D1.1": (2.0, 200),
    "main_lines_l20_p1.0_D1.3": (2.0, 200),
    "weak_lines_l20_D0.5": (2.2, 20),
    "weak_lines_l20_D0.75": (2.2, 20),
    "weak_gauss_D0.5": (2.2, 20),
}
SWEEPS = {"ord": 20_000, "high": 50_000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results_pt"))
    ap.add_argument("--configs", default=",".join(TI_CONFIGS))
    ap.add_argument("--Ls", default="32,64,128")
    ap.add_argument("--nreal", type=int, default=None)
    ap.add_argument("--maxsites", type=int, default=1 << 23)
    ap.add_argument("--quick", action="store_true", help="sweeps / 10")
    ap.add_argument("--max-hours", type=float, default=1e9, help="launch no new batch after this many hours")
    ap.add_argument("--kmin", type=int, default=0, help="first realisation (to split a cell over jobs)")
    ap.add_argument("--wall", action="store_true",
                    help="ord: confined to q > 0.7, up to the ladder top; high: confined to q <= 0.7")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    from mc_gpu import Batch, batch_err, window
    from rfim_gs import ground_state

    os.makedirs(args.out, exist_ok=True)
    LAD = json.load(open(os.environ.get("PT_LADDERS", os.path.join(HERE, "pt_ladders.json"))))
    C = S2.configs()
    f_out = os.path.join(args.out, "ti.jsonl")
    done = set()
    if os.path.exists(f_out):
        for x in open(f_out):
            if x.strip():
                r = json.loads(x)
                done.add((r["config"], r["L"], r["k"], r["branch"]))
    logf = open(os.path.join(args.out, "ti_progress.log"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def grids(name, L):
        lad = np.array(LAD[f"{name}|{L}"]["T"])
        t_ord_top = lad[-1] if args.wall else TI_CONFIGS[name][0]
        T_ord = np.r_[lad[lad <= t_ord_top + 1e-9][::-1], low_grid(lad[0] - 0.025)]
        T_high = 1 / high_grid(1 / lad[-1])[1:][::-1]  # descending T, excluding beta = 0
        return {"ord": np.round(T_ord, 6), "high": np.round(T_high, 6)}

    items = []
    for L in sorted(map(int, args.Ls.split(",")), reverse=True):
        for name in args.configs.split(","):
            n = args.nreal if args.nreal is not None else TI_CONFIGS[name][1]
            for br in ("ord", "high"):
                for k in range(args.kmin, n):
                    if (name, L, k, br) not in done:
                        items.append((L, name, br, k))
    sw_of = {b: (s // 10 if args.quick else s) for b, s in SWEEPS.items()}
    upd = sum(len(grids(n, L)[br]) * L * L * sw_of[br] for L, n, br, k in items)
    log(f"TI: {len(items)} (config, L, k, branch) rows to do, {upd / 1e12:.2f} T spin updates")
    t_all = time.perf_counter()
    i = 0
    while i < len(items):
        if (time.perf_counter() - t_all) / 3600 > args.max_hours:
            log("max-hours reached; stopping before the next batch")
            break
        L, name, br = items[i][:3]
        Ts = grids(name, L)[br]
        per = max(1, args.maxsites // (len(Ts) * L * L))
        batch = [it for it in items[i:i + per] if it[:3] == (L, name, br)]
        i += len(batch)
        t0 = time.perf_counter()
        cfg = C[name]
        sw = sw_of[br]
        block = 1000 if sw >= 20_000 else 100
        h_, occ_, s0_, ref_, meta = [], [], [], [], []
        for (_, _, _, k) in batch:
            h, occ, s_eff = S2.realisation(cfg, L, k)
            gs = ground_state(L, h, occ=occ)[0].astype(float)
            n_occ = int(occ.sum())
            S = (gs * occ).reshape(L, L)
            nb = np.roll(S, 1, 0) + np.roll(S, -1, 0) + np.roll(S, 1, 1) + np.roll(S, -1, 1)
            dE = 2 * S * (nb + h.reshape(L, L))
            E_gs = float(-(S * np.roll(S, -1, 0)).sum() - (S * np.roll(S, -1, 1)).sum() - (h * occ * gs).sum())
            meta.append(dict(n_occ=n_occ, s_eff=s_eff, m_gs=float(gs.sum() / n_occ), E_gs=E_gs / n_occ,
                             gs_zero_flips=int(np.sum(np.abs(dE[occ.reshape(L, L)]) < 1e-9)),
                             gs_min_flip=float(dE[occ.reshape(L, L)].min())))
            rng = np.random.default_rng([zlib.crc32(f"ti|{name}|{L}|{k}".encode()), 13])
            for _T in Ts:
                h_.append(h), occ_.append(occ), ref_.append(gs)
                s0_.append(gs if br == "ord" else np.where(rng.random(L * L) < 0.5, -1.0, 1.0))
        seed = zlib.crc32(f"ti|{name}|{L}|{br}|{batch[0][3]}|{len(batch)}".encode())
        bt = Batch(L, np.array(h_), np.tile(Ts, len(batch)), occ=np.array(occ_), device=args.device, seed=seed,
                   compile=not args.no_compile).set_spins(np.array(s0_))
        if args.wall:
            bt.set_wall(np.array(ref_), "ord" if br == "ord" else "br")
        res = bt.run(sw, every=10, block=block, ref=np.array(ref_))
        w1 = window(res, sw // 2, sw)
        sel = res["block_end"] > sw // 2
        e_err = batch_err(res["E"][sel], 10)
        qmin = res["q"].min(0)
        nT = len(Ts)
        with open(f_out, "a") as f:
            for j, (_, _, _, k) in enumerate(batch):
                s = slice(j * nT, (j + 1) * nT)
                row = dict(config=name, L=L, k=k, branch=br, family=cfg["family"], p=cfg["p"], Deff=cfg["Deff"],
                           sweeps=sw, T=Ts.tolist(), **meta[j])
                for q in ("m", "am", "m2", "m4", "E", "E2", "q"):
                    row[q] = w1[q][s].tolist()
                row["E_err"] = e_err[s].tolist()
                row["qmin"] = qmin[s].tolist()
                if args.wall:
                    row["wall"] = "ord" if br == "ord" else "br"
                    row["wall_rej"] = (bt.wall_rej[s] / bt.wall_try).tolist()
                f.write(json.dumps(row) + "\n")
        t_run = time.perf_counter() - t0
        log(f"{name} L={L} {br}: {len(batch)} realisations (k={batch[0][3]}..{batch[-1][3]}), {nT} T, "
            f"{len(batch) * nT * L * L * sw / t_run / 1e9:.2f} G/s incl. ground states, {t_run:.0f} s")
    log(f"finished in {(time.perf_counter() - t_all) / 3600:.2f} h")


if __name__ == "__main__":
    main()
