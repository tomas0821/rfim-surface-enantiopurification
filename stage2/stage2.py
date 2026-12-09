"""Stage 2 production: finite-temperature Metropolis on the GPU (code/mc_gpu.py) [plan §4 Stage 2; A2, A4, A7, A8].

Sets (all J = 1 > 0, periodic L x L; disorder from disorder.build with the Stage 1 seeds, so the L = 128 realisations
k < 200 are Stage 1's k < 200 and p = 0.8 vacancy sets are nested in the p = 1 lattice of the same family):
  main  headline Delta_eff 1.1 and 1.3 [A2] x {gauss, lines_l20} x p {1, 0.8}; L 32, 64, 128; 200 realisations; 21 T
        in [1.5, 3.31] [A7]; cold start from the exact ground state, plus hot starts for k < 20 at T = 1.5, 1.8, 2.0
        (the A7 equilibration check); 1e5 sweeps.
  weak  Delta_eff 0.5 and 0.75 x {gauss, lines_l20}, p = 1; L 32, 64, 128; 20 realisations; 19 T in [1.75, 3.31] [A7];
        cold start, hot pairs for k < 5 at T = 1.75, 2.0; 1e5 sweeps.
  amp   above T_c, T in {2.5, 2.8, 3.31}: gauss Delta_eff {0, .25, .5, .75, 1, 1.1, 1.3, 1.5} x p {1, .9, .8, .7} and
        lines_l20 Delta_eff {.25 .. 1.5} x p {1, .8}; L 64, 128; 50 realisations; hot start; 3e4 sweeps. The
        amplification susceptibility at ee_g = 0 is chi = d ee_s / d ee_g = N_occ (<m^2> - <m>^2) per realisation
        (h = T artanh(ee_g), so dH/d ee_g = T and beta T = 1), averaged over realisations.
  ees   T = 3.31, H = T artanh(ee_g) at the 8 Entropy 2022 ee_g values [A4]; gauss Delta_eff {0, .5, 1.1, 1.3} x
        p {1, .8}; L = 128; 20 realisations; start s = sign(H); 2e4 sweeps.
  tc    dilution only (Delta_eff = 0, vacancies of the gauss family), p {1, .95, .9, .85, .8, .75, .7}; L 16, 32, 64;
        coarse: 19 T in [0.6, 2.4], 32 realisations, 4e4 sweeps, hot start; fine (built once the coarse set is
        complete): 9 T within +-0.1 of the coarse U4(32)/U4(64) crossing, 150 realisations, 1e5 sweeps (2e5 at L = 64).
  tc_cold p {.85, .8, .75, .7}: 16 T per p over the plausible T_c window, all-up start (the zero-field ground state),
        100 realisations plus hot starts for k < 20 as the equilibrium bracket; 1e5 sweeps (2e5 at L = 64). Added after
        the coarse scan showed L = 64 hot starts still coarsening at p <= 0.8 (see the comment in configs()).
Every run measures every 10 sweeps; windows w0 = (n/4, n/2] and w1 = (n/2, n] (w1 is the result, w0 the drift check).
Output: <out>/<set>.jsonl, one line per (config, L, k, start) with arrays over the system's T (and H) values: w1
means of m, |m|, m^2, m^4, E, E^2 (and q, the overlap with the ground state, for main/weak), w0 means of |m|, m^2,
E (q), and errors of |m|, E (q) over w1 by re-binning into 10 bins. Snapshots: final spins of k = 0, L = 128, cold
start, for each main/weak config (<out>/snapshots). Progress in <out>/progress.log. The driver resumes.
Usage: python stage2.py [--sets main,weak,amp,ees,tc] [--out DIR] [--max-hours H] [--quick] [--list]
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
import numpy as np  # noqa: E402
import disorder as D  # noqa: E402

FAMILY = {"gauss": dict(field="gauss", Delta=1.0),
          "lines_l20": dict(field="kink_lines", W=8, kappa=0.8, hk=1.0, ell=20, direction="10")}  # = Stage 1 LINES
EEG_EXPT = [-0.3558, -0.1625, 0.0519, 0.1386, 0.2191, 0.3447, 0.6237, 0.6320]
T_HEAD = [1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.25, 2.3, 2.35, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.31]
T_WEAK = [1.75] + [t for t in T_HEAD if t >= 1.8]
TC_P = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)
MAXSITES = 1 << 23
OBS_W1 = ("m", "am", "m2", "m4", "E", "E2", "q")
OBS_W0 = ("am", "m2", "E", "q")
OBS_ERR = ("am", "E", "q")


def configs():
    C = {}

    def add(set_, name, family, p, Deff, Ls, nreal, sweeps, prio, Ts=None, Hs=None, start="cold", hot=(), nhot=0,
            sweeps_by_L=None):
        C[name] = dict(set=set_, name=name, family=family, p=p, Deff=Deff, Ls=tuple(Ls), nreal=nreal, sweeps=sweeps,
                       prio=prio, Ts=list(Ts), Hs=list(Hs) if Hs is not None else None, start=start, hot=list(hot),
                       nhot=nhot, sweeps_by_L=sweeps_by_L or {})

    for fam in ("gauss", "lines_l20"):
        for p in (1.0, 0.8):
            for De in (1.1, 1.3):
                prio = 1 if (fam == "gauss" and p == 1.0) else (2 if p == 1.0 else 3)
                add("main", f"main_{fam}_p{p}_D{De}", fam, p, De, (32, 64, 128), 200, 100_000, prio, Ts=T_HEAD,
                    hot=(1.5, 1.8, 2.0), nhot=20)
        for De in (0.5, 0.75):
            add("weak", f"weak_{fam}_D{De}", fam, 1.0, De, (32, 64, 128), 20, 100_000, 4, Ts=T_WEAK, hot=(1.75, 2.0),
                nhot=5)
    for fam, ps, Ds in (("gauss", (1.0, 0.9, 0.8, 0.7), (0.0, 0.25, 0.5, 0.75, 1.0, 1.1, 1.3, 1.5)),
                        ("lines_l20", (1.0, 0.8), (0.25, 0.5, 0.75, 1.0, 1.1, 1.3, 1.5))):
        for p in ps:
            for De in Ds:
                add("amp", f"amp_{fam}_p{p}_D{De}", fam, p, De, (64, 128), 50, 30_000, 4, Ts=(2.5, 2.8, 3.31),
                    start="hot")
    for p in (1.0, 0.8):
        for De in (0.0, 0.5, 1.1, 1.3):
            add("ees", f"ees_gauss_p{p}_D{De}", "gauss", p, De, (128,), 20, 20_000, 4, Ts=[3.31] * len(EEG_EXPT),
                Hs=[3.31 * float(np.arctanh(g)) for g in EEG_EXPT], start="field")
    for p in TC_P:
        add("tc_coarse", f"tcc_p{p}", "gauss", p, 0.0, (16, 32, 64), 32, 40_000, 2,
            Ts=np.round(np.linspace(0.6, 2.4, 19), 4), start="hot")
    # tc_cold (added 2026-12-07 after the coarse scan): at p <= 0.8 the hot starts were still coarsening at L = 64
    # (<m^2> drift up to +0.16 between windows; +0.11 at the p = 0.75 crossing), biasing the crossings low and hiding
    # p = 0.7's. Zero field: the ground state is all up, so start ordered ('up') and keep hot starts on k < 20 as the
    # equilibrium bracket. Windows span the plausible T_c(p) from the coarse 16/32 and 32/64 crossings, biased upward.
    for p, (lo, hi) in ((0.85, (1.50, 2.00)), (0.8, (1.25, 1.85)), (0.75, (1.05, 1.65)), (0.7, (0.85, 1.45))):
        Ts = np.round(np.linspace(lo, hi, 16), 4)
        add("tc_cold", f"tcu_p{p}", "gauss", p, 0.0, (16, 32, 64), 100, 100_000, 6, Ts=Ts, start="up", hot=Ts,
            nhot=20, sweeps_by_L={64: 200_000})
    return C


def seed_of(family, L, k):
    return np.random.SeedSequence([20261207, zlib.crc32(family.encode()), L, k])


def realisation(cfg, L, k):
    d = D.build(L, seed_of(cfg["family"], L, k), p=cfg["p"], **FAMILY[cfg["family"]])
    if not np.all(d.J == 1.0):
        raise RuntimeError("Stage 2 assumes uniform J = 1")
    s_eff = float(np.sqrt(d.meta["Delta_eff2"]))
    return (cfg["Deff"] / s_eff) * d.h, d.occ, s_eff


def systems_of(cfg, L, k):
    """(T, H, start) for each system of realisation k: the config's grid with its start, plus hot pairs."""
    Hs = cfg["Hs"] or [0.0] * len(cfg["Ts"])
    out = [(T, H, cfg["start"]) for T, H in zip(cfg["Ts"], Hs)]
    if k < cfg["nhot"]:
        out += [(T, 0.0, "hot") for T in cfg["hot"]]
    return out


def sweeps_of(cfg, L):
    return cfg["sweeps_by_L"].get(L, cfg["sweeps"])


def load_done(out, set_):
    f = os.path.join(out, f"{set_}.jsonl")
    done = set()
    if os.path.exists(f):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                done.add((r["config"], r["L"], r["k"]))
    return done


def tc_fine_configs(out, C, quick=False):
    """Fine Binder grids around the coarse U4(32)/U4(64) crossing (U4(16)/U4(32) if that one is missing)."""
    f = os.path.join(out, "tc_coarse.jsonl")
    if not os.path.exists(f):
        return {}
    rows = [json.loads(x) for x in open(f) if x.strip()]
    fine = {}
    for p in TC_P:
        name = f"tcc_p{p}"
        need = C[name]["nreal"] * len(C[name]["Ls"])
        R = [r for r in rows if r["config"] == name]
        if len(R) < need:
            return {}  # coarse set incomplete
        Ts = np.array(C[name]["Ts"])
        U = {}
        for L in C[name]["Ls"]:
            m2 = np.mean([r["m2"] for r in R if r["L"] == L], 0)
            m4 = np.mean([r["m4"] for r in R if r["L"] == L], 0)
            U[L] = 1 - m4 / (3 * m2 ** 2)
        tx = np.nan
        for La, Lb in ((32, 64), (16, 32)):
            d = U[La] - U[Lb]  # > 0 above T_c; near 0 (noisy, U4 -> 2/3) far below it
            j = np.nonzero((d[:-1] <= 0) & (d[1:] > 0))[0]
            if j.size:
                i = j[-1]  # the highest-T change of sign is the crossing; low-T flips are noise
                tx = float(Ts[i] - d[i] * (Ts[i + 1] - Ts[i]) / (d[i + 1] - d[i]))
                break
        if not np.isfinite(tx):
            continue
        fine[f"tcf_p{p}"] = dict(set="tc_fine", name=f"tcf_p{p}", family="gauss", p=p, Deff=0.0, Ls=(16, 32, 64),
                                 nreal=150 if not quick else 2, sweeps=100_000 if not quick else 2_000, prio=5,
                                 Ts=list(np.round(tx + np.linspace(-0.1, 0.1, 9), 4)), Hs=None, start="hot", hot=[],
                                 nhot=0, sweeps_by_L={64: 200_000 if not quick else 2_000}, t_cross_coarse=tx)
    return fine


def work_items(C, out, sets, quick):
    items = []
    done = {s: load_done(out, s) for s in {c["set"] for c in C.values()}}
    for c in C.values():
        if c["set"] not in sets:
            continue
        for L in c["Ls"]:
            for k in range(c["nreal"]):
                if (c["name"], L, k) not in done[c["set"]]:
                    items.append((c["prio"], sweeps_of(c, L), L, c["name"], k))
    items.sort()
    return items


def batches(items, C):
    """Group consecutive items with the same (prio, sweeps, L) into batches of <= MAXSITES sites."""
    cur, key, sites = [], None, 0
    for it in items:
        prio, sw, L, name, k = it
        n = len(systems_of(C[name], L, k)) * L * L
        if cur and ((prio, sw, L) != key or sites + n > MAXSITES):
            yield cur
            cur, sites = [], 0
        cur.append(it)
        key, sites = (prio, sw, L), sites + n
    if cur:
        yield cur


def run_batch(batch, C, out, args, log):
    import torch
    from mc_gpu import Batch, batch_err, window
    from rfim_gs import ground_state

    prio, sw, L = batch[0][:3]
    if args.quick:
        sw = max(2000, sw // 50)
    block = 500 if sw >= 20_000 else 100  # divides sw / 4 for every set (2e4, 3e4, 4e4, 1e5, 2e5; quick 2e3)
    every = 10
    t0 = time.perf_counter()
    H_, T_, h_, occ_, start_, ref_, owner = [], [], [], [], [], [], []
    meta = {}
    rng_hot = np.random.default_rng([zlib.crc32(f"{batch[0][3]}|{L}|{batch[0][4]}".encode()), 7])
    any_ref = False
    for (_, _, _, name, k) in batch:
        cfg = C[name]
        h, occ, s_eff = realisation(cfg, L, k)
        needs_gs = cfg["start"] == "cold"
        gs = None
        if needs_gs:
            gs = ground_state(L, h, occ=occ)[0].astype(float)
            any_ref = True
        n_occ = int(occ.sum())
        meta[(name, k)] = dict(s_eff=s_eff, n_occ=n_occ, m_gs=float(gs.sum() / n_occ) if gs is not None else None)
        for T, H, st in systems_of(cfg, L, k):
            T_.append(T), H_.append(H), h_.append(h), occ_.append(occ)
            if st == "cold":
                s0 = gs
            elif st == "field":
                s0 = np.full(L * L, 1.0 if H > 0 else -1.0)
            elif st == "up":
                s0 = np.ones(L * L)
            else:
                s0 = np.where(rng_hot.random(L * L) < 0.5, -1.0, 1.0)
            start_.append(s0)
            ref_.append(gs if gs is not None else np.zeros(L * L))
            owner.append((name, k, "hot" if st == "hot" else cfg["start"]))
    t_prep = time.perf_counter() - t0
    seed = zlib.crc32(f"{batch[0][3]}|{L}|{batch[0][4]}|{len(batch)}".encode())
    bt = Batch(L, np.array(h_), np.array(T_), occ=np.array(occ_), H=np.array(H_), device=args.device, seed=seed,
               compile=not args.no_compile).set_spins(np.array(start_))
    res = bt.run(sw, every=every, block=block, ref=np.array(ref_) if any_ref else None)
    w1, w0 = window(res, sw // 2, sw), window(res, sw // 4, sw // 2)
    sel = res["block_end"] > sw // 2
    errs = {q: batch_err(res[q][sel], 10) for q in OBS_ERR if q in res}
    final = bt.spins()
    t_run = time.perf_counter() - t0 - t_prep
    # one line per (config, k, start), arrays over that group's systems
    groups = {}
    for i, o in enumerate(owner):
        groups.setdefault(o, []).append(i)
    lines = {}
    for (name, k, st), idx in groups.items():
        cfg = C[name]
        r = dict(set=cfg["set"], config=name, L=L, k=k, start=st, family=cfg["family"], p=cfg["p"], Deff=cfg["Deff"],
                 sweeps=sw, T=[T_[i] for i in idx], H=[round(H_[i], 8) for i in idx], **meta[(name, k)])
        for q in OBS_W1:
            if q in w1:
                r[q] = [float(w1[q][i]) for i in idx]
        for q in OBS_W0:
            if q in w0:
                r[f"{q}_w0"] = [float(w0[q][i]) for i in idx]
        for q, e in errs.items():
            r[f"{q}_err"] = [float(e[i]) for i in idx]
        if cfg["start"] != "cold":  # no ground state for this config: its q columns are meaningless
            for key in ("q", "q_w0", "q_err"):
                r.pop(key, None)
        lines.setdefault(cfg["set"], []).append(r)
        if L == 128 and k == 0 and st == "cold" and cfg["set"] in ("main", "weak"):
            os.makedirs(os.path.join(out, "snapshots"), exist_ok=True)
            np.savez_compressed(os.path.join(out, "snapshots", f"{name}_L128_k0.npz"), T=np.array(r["T"]),
                                spins=final[idx].astype(np.int8))
    for set_, rows in lines.items():
        with open(os.path.join(out, f"{set_}.jsonl"), "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    rate = len(owner) * L * L * sw / max(t_run, 1e-9) / 1e9
    log(f"batch prio {prio} L={L} sweeps={sw}: {len(batch)} realisations ({batch[0][3]} k={batch[0][4]}.."
        f"{batch[-1][3]} k={batch[-1][4]}), {len(owner)} systems; prep {t_prep:.0f} s, run {t_run:.0f} s, "
        f"{rate:.2f} G updates/s{'' if bt.compiled else ' (eager)'}")
    return len(owner) * L * L * sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="main,weak,amp,ees,tc_coarse,tc_fine,tc_cold")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--max-hours", type=float, default=1e9, help="launch no new batch after this many hours")
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 realisations, sweeps / 50")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sets = set(args.sets.split(","))
    C = configs()
    if args.quick:
        for c in C.values():
            c["nreal"], c["nhot"] = 2, min(c["nhot"], 1)
    logf = open(os.path.join(args.out, "progress.log"), "a")

    def log(msg):
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def budget(items, CC):
        return sum(len(systems_of(CC[n], L, k)) * L * L * sw for _, sw, L, n, k in items)

    if args.list:
        items = work_items(C, args.out, sets, args.quick)
        per = {}
        for _, sw, L, n, k in items:
            per[n] = per.get(n, 0) + len(systems_of(C[n], L, k)) * L * L * sw
        for n in sorted(per, key=lambda n: (C[n]["prio"], n)):
            print(f"prio {C[n]['prio']}  {n:28s} {per[n] / 1e12:7.3f} T updates")
        print(f"total {sum(per.values()) / 1e12:.1f} T spin updates (tc_fine not included: built after tc_coarse)")
        return
    t_start = time.perf_counter()
    for phase in ("static", "fine"):
        CC = C if phase == "static" else {**C, **tc_fine_configs(args.out, C, args.quick)}
        if phase == "fine":
            if "tc_fine" not in sets or len(CC) == len(C):
                if "tc_fine" in sets:
                    log("tc_fine: coarse set incomplete or no crossing found; skipped")
                break
            for c in CC.values():
                if c["set"] == "tc_fine":
                    log(f"tc_fine {c['name']}: coarse crossing {c['t_cross_coarse']:.4f}, grid {c['Ts'][0]}..{c['Ts'][-1]}")
        items = work_items(CC, args.out, sets, args.quick)
        log(f"{phase}: {len(items)} realisation-sizes to do, {budget(items, CC) / 1e12:.2f} T spin updates; "
            f"sets {sorted(sets)}")
        for b in batches(items, CC):
            if (time.perf_counter() - t_start) / 3600 > args.max_hours:
                log(f"max-hours {args.max_hours} reached; stopping (resume by re-running)")
                return
            run_batch(b, CC, args.out, args, log)
    log(f"finished in {(time.perf_counter() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
