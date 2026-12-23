"""Stage 2 parallel-tempering set [amendment A10]: replica exchange in T for the cells plain Metropolis cannot
equilibrate (first pass, 2026-12-07): kink lines at p = 1, Delta_eff 1.1/1.3, T 1.5-1.8, and the weak set at L = 128,
T 1.75-2.0. Same realisations as stage2.py (same configs and seeds), so every PT row pairs with a plain row.

Ladder: the T_HEAD (or T_WEAK) points in [lo, hi], with points inserted, evenly in beta, until every adjacent pair
satisfies dbeta * sigma_E <= kappa, sigma_E(T) being the disorder-averaged energy fluctuation of the plain cold runs
(stage2/pt_ladders.json, built by --build-ladders from a results directory).

Each realisation runs two independent PT ensembles: from the exact ground state ('cold', every replica) and from
independent random spins ('hot'). Equilibrium certificate: cold and hot PT agree on the same realisations.
Output: <out>/pt.jsonl, one line per (config, L, k, start) with arrays over the ladder (window (n/2, n] means, (n/4, n/2]
means, re-binned errors), the batch's per-pair acceptance and the row's round trips; progress in <out>/pt_progress.log;
--save-blocks also writes the per-block time series to <out>/pt_blocks/.

    python3 pt_run.py --build-ladders results_hpc        # once, writes pt_ladders.json
    python3 pt_run.py --out results_pt [--configs a,b] [--Ls 128] [--nhot 8 --ncold 8 --sweeps 100000] [--save-blocks]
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

PT_CONFIGS = {  # config -> (T_lo, T_hi, n hot-start realisations, n cold-start realisations, sweeps)
    # kink lines: hot PT on every realisation (it is the stripe branch that thermodynamic integration needs [A11]),
    # cold PT on the first 50 as the certificate where PT converges (T >= 1.7 in the pilot)
    "main_lines_l20_p1.0_D1.1": (1.5, 2.2, 200, 50, 100_000),
    "main_lines_l20_p1.0_D1.3": (1.5, 2.2, 200, 50, 100_000),
    # weak point fields: PT converges, slowly at T = 1.75 (pilot: 3 of 5 realisations still closing at 1e5 sweeps)
    "weak_gauss_D0.5": (1.75, 2.4, 20, 20, 400_000),
    "weak_lines_l20_D0.5": (1.75, 2.4, 20, 20, 100_000),
    "weak_lines_l20_D0.75": (1.75, 2.3, 20, 20, 100_000),
}
LADDERS = os.environ.get("PT_LADDERS", os.path.join(HERE, "pt_ladders.json"))  # override: extended-ladder reruns
OBS_W1 = ("m", "am", "m2", "m4", "E", "E2", "q")
OBS_W0 = ("am", "m2", "E", "q")
OBS_ERR = ("am", "E", "q")


def build_ladders(res_dir, kappa):
    rows = {}
    for s in ("main", "weak"):
        for x in open(os.path.join(res_dir, f"{s}.jsonl")):
            r = json.loads(x)
            if r["start"] == "cold" and r["config"] in PT_CONFIGS:
                rows.setdefault((r["config"], r["L"]), []).append(r)
    out = {}
    for (cfg, L), R in sorted(rows.items()):
        lo, hi = PT_CONFIGS[cfg][:2]
        Tg = np.array(R[0]["T"])
        n = R[0]["n_occ"]
        var = np.mean([np.array(r["E2"]) - np.array(r["E"]) ** 2 for r in R], 0)
        lsig = np.log(n * np.sqrt(np.maximum(var, 1e-12)))
        sig = lambda T: float(np.exp(np.interp(T, Tg, lsig)))  # noqa: E731
        base = [float(t) for t in Tg if lo - 1e-9 <= t <= hi + 1e-9]
        lad = [base[0]]
        for t1 in base[1:]:
            t0 = lad[-1]
            k = int(np.ceil((1 / t0 - 1 / t1) * max(sig(t0), sig(t1)) / kappa))
            lad += [float(1 / b) for b in np.linspace(1 / t0, 1 / t1, k + 1)[1:]]
        lad[-1] = base[-1]
        out[f"{cfg}|{L}"] = dict(T=[round(t, 6) for t in lad], kappa=kappa, base=base)
    json.dump(out, open(LADDERS, "w"), indent=1)
    for k, v in out.items():
        print(f"{k:32s} M = {len(v['T'])}")


def load_done(out):
    f = os.path.join(out, "pt.jsonl")
    done = set()
    if os.path.exists(f):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                done.add((r["config"], r["L"], r["k"], r["start"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-ladders", metavar="RESULTS_DIR")
    ap.add_argument("--kappa", type=float, default=0.8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_pt"))
    ap.add_argument("--configs", default=",".join(PT_CONFIGS))
    ap.add_argument("--Ls", default="32,64,128")
    ap.add_argument("--nhot", type=int, default=None, help="override the hot-start count (pilots)")
    ap.add_argument("--ncold", type=int, default=None, help="override the cold-start count (pilots)")
    ap.add_argument("--sweeps", type=int, default=None, help="override every config's sweeps (pilots)")
    ap.add_argument("--maxsites", type=int, default=1 << 23)
    ap.add_argument("--save-blocks", action="store_true")
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--ex-every", type=int, default=10, help="sweeps between exchange attempts (divides 10)")
    ap.add_argument("--kmin", type=int, default=0, help="first realisation (to split a cell over jobs)")
    ap.add_argument("--wall", action="store_true", help="hot starts confined to q <= 0.7 (broken region)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args()
    if args.build_ladders:
        build_ladders(args.build_ladders, args.kappa)
        return
    import torch  # noqa: F401
    from mc_gpu import batch_err, window
    from pt_gpu import PT
    from rfim_gs import ground_state

    os.makedirs(args.out, exist_ok=True)
    LAD = json.load(open(LADDERS))
    C = S2.configs()
    done = load_done(args.out)
    logf = open(os.path.join(args.out, "pt_progress.log"), "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    items = []  # (L, config, k, start), largest L first
    sweeps = {n: args.sweeps or PT_CONFIGS[n][4] for n in PT_CONFIGS}
    for L in sorted(map(int, args.Ls.split(",")), reverse=True):
        for name in args.configs.split(","):
            lo, hi, nhot, ncold, _ = PT_CONFIGS[name]
            nhot = args.nhot if args.nhot is not None else nhot
            ncold = args.ncold if args.ncold is not None else ncold
            for k in range(args.kmin, max(nhot, ncold)):
                for st in ("hot", "cold"):
                    if k < (nhot if st == "hot" else ncold) and (name, L, k, st) not in done:
                        items.append((L, name, k, st))
    every = 10
    if every % args.ex_every:
        raise SystemExit("--ex-every must divide 10")
    upd = sum(len(LAD[f"{n}|{L}"]["T"]) * L * L * sweeps[n] for L, n, k, st in items)
    log(f"PT: {len(items)} (config, L, k, start) rows to do, {upd / 1e12:.2f} T spin updates; ladders {LADDERS}, "
        f"exchange every {args.ex_every} sweeps")
    t_start = time.perf_counter()
    i = 0
    while i < len(items):
        if (time.perf_counter() - t_start) / 3600 > args.max_hours:
            log("max-hours reached; stopping before the next batch")
            break
        L, name = items[i][:2]
        sw = sweeps[name]
        block = 1000 if sw >= 40_000 else 100
        Ts = np.array(LAD[f"{name}|{L}"]["T"])
        M = len(Ts)
        per_batch = max(1, args.maxsites // (M * L * L))
        batch = [it for it in items[i:i + per_batch] if it[:2] == (L, name)]
        i += len(batch)
        t0 = time.perf_counter()
        cfg = C[name]
        h_, occ_, s0_, ref_, meta = [], [], [], [], []
        gs_cache = {}
        for (_, _, k, st) in batch:
            h, occ, s_eff = S2.realisation(cfg, L, k)
            if k not in gs_cache:
                gs_cache[k] = ground_state(L, h, occ=occ)[0].astype(float)
            gs = gs_cache[k]
            rng = np.random.default_rng([zlib.crc32(f"pt|{name}|{L}|{k}".encode()), 11])
            s0 = gs if st == "cold" else np.where(rng.random((M, L * L)) < 0.5, -1.0, 1.0)
            h_.append(h), occ_.append(occ), ref_.append(gs)
            s0_.append(np.broadcast_to(s0, (M, L * L)))
            meta.append(dict(s_eff=s_eff, n_occ=int(occ.sum()), m_gs=float(gs.sum() / occ.sum())))
        t_prep = time.perf_counter() - t0
        seed = zlib.crc32(f"pt|{name}|{L}|{batch[0][2]}|{batch[0][3]}|{len(batch)}".encode())
        pt = PT(L, np.array(h_), Ts, occ=np.array(occ_), device=args.device, seed=seed, compile=not args.no_compile)
        pt.set_spins(np.concatenate(s0_))
        if args.wall:
            if any(it[3] != "hot" for it in batch):
                raise SystemExit("--wall is for hot starts only (use --ncold 0)")
            pt.set_wall(np.array(ref_), "br")
        res = pt.run(sw, every=every, block=block, ex_every=args.ex_every, ref=np.array(ref_))
        pt.check()
        dg = pt.diagnostics()
        w1, w0 = window(res, sw // 2, sw), window(res, sw // 4, sw // 2)
        sel = res["block_end"] > sw // 2
        errs = {q: batch_err(res[q][sel], 10) for q in OBS_ERR}
        t_run = time.perf_counter() - t0 - t_prep
        with open(os.path.join(args.out, "pt.jsonl"), "a") as f:
            for r_i, (_, _, k, st) in enumerate(batch):
                row = dict(set="pt", config=name, L=L, k=k, start=st, family=cfg["family"], p=cfg["p"],
                           Deff=cfg["Deff"], sweeps=sw, ex_every=args.ex_every, kappa=LAD[f"{name}|{L}"]["kappa"], T=Ts.tolist(), **meta[r_i])
                for q in OBS_W1:
                    row[q] = w1[q][r_i].tolist()
                for q in OBS_W0:
                    row[f"{q}_w0"] = w0[q][r_i].tolist()
                for q, e in errs.items():
                    row[f"{q}_err"] = e[r_i].tolist()
                row["acc"] = [round(float(a), 4) for a in dg["acc"]]
                row["trips"] = float(dg["trips"][r_i])
                if args.wall:
                    row["wall"] = "br"
                    row["wall_rej"] = float(pt.bt.wall_rej.view(pt.R, pt.M)[r_i].mean() / pt.bt.wall_try)
                f.write(json.dumps(row) + "\n")
        if args.save_blocks:
            os.makedirs(os.path.join(args.out, "pt_blocks"), exist_ok=True)
            np.savez_compressed(os.path.join(args.out, "pt_blocks", f"{name}_L{L}_{batch[0][2]}_{batch[0][3]}.npz"),
                                T=Ts, rows=np.array([f"{k}|{st}" for _, _, k, st in batch]),
                                block_end=res["block_end"], **{q: res[q] for q in ("am", "E", "m2", "q")})
        rate = len(batch) * M * L * L * sw / max(t_run, 1e-9) / 1e9
        log(f"{name} L={L}: {len(batch)} rows (k={batch[0][2]}{batch[0][3][0]}..{batch[-1][2]}{batch[-1][3][0]}), "
            f"M={M}, prep {t_prep:.0f} s, run {t_run:.0f} s, {rate:.2f} G/s; acceptance min {dg['acc'].min():.2f} "
            f"median {np.median(dg['acc']):.2f}; round trips/row median {np.median(dg['trips']):.1f}")
    log(f"finished in {(time.perf_counter() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
