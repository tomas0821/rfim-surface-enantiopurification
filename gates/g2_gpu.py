"""Gate G2-GPU: re-validation of the GPU kernel (code/mc_gpu.py) before Stage 2 production [plan amendment A8].

The update logic is already checked exactly against mc_square.py (code/test_mc_gpu.py); this gate checks the physics
statistically, on the device that will run production, against exact results and against the validated CPU runs:
  (a) onsager  L = 128, cold start, 16 seeds per T: <|m|> and E vs Onsager m0(T), u(T) (T <= 2.0; E also at 2.5, 3.31),
               and vs the CPU G2 runs (informational z-scores).
  (b) binder   L = 16, 32, 64, hot start, 24 seeds per (L, T) on G2's T grid: U4 crossings vs T_c = 2.2692.
  (c) ees      convention A, L = 100, k_BT/J = 3.31, the Entropy 2022 ee_g values: ee_s vs the CPU G2 values.
  (d) g3b      the G3b protocol on the same 24 disorder realisations (L = 64, Delta 1.1 and 1.3, T 1.5 / 1.75 / 2.0,
               hot and ground-state starts, 2e5 sweeps): GPU - CPU differences per realisation over (100k, 200k],
               and hot vs cold on the GPU.
  (e) dilution L = 32, p = 0.8, Delta = 0.5, (T, H) = (1.75, 0), (2.5, 0), (2.5, 0.2): GPU - CPU per realisation
               against results/g2gpu_cpu_dilution.jsonl (from g2gpu_cpu_ref.py).
  (f) speed    G spin updates per second at the Stage 2 batch shapes.
Criteria are stated where they are applied below. Writes results/g2_gpu_summary.json, results/g2_gpu_analyze.txt and
results/g2_gpu_raw.npz (per-system numbers for the figure). Exit status 1 if any part fails.
Usage: python g2_gpu.py [--parts abcdef] [--quick] [--no-compile]   (--quick: 10x fewer sweeps, plumbing test only)
"""
import argparse
import json
import os
import platform
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, os.path.join(HERE, "..", "pilot"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import disorder as D  # noqa: E402
from mc_gpu import Batch, batch_err, window  # noqa: E402
from mc_square import TC_EXACT, onsager_energy, onsager_m0  # noqa: E402
from rfim_gs import ground_state, SOLVER  # noqa: E402

RES = os.path.join(HERE, "results")
EEG_EXPT = [-0.3558, -0.1625, 0.0519, 0.1386, 0.2191, 0.3447, 0.6237, 0.6320]
ap = argparse.ArgumentParser()
ap.add_argument("--parts", default="abcdef")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--no-compile", action="store_true")
ap.add_argument("--tag", default="")
args = ap.parse_args()
Q = 10 if args.quick else 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COMPILE = not args.no_compile and DEV == "cuda"
txt, summary, raw = [], {}, {}
fails = []


def p(s=""):
    print(s, flush=True)
    txt.append(s)


def verdict(part, ok, why=""):
    summary.setdefault(part, {})["pass"] = bool(ok)
    if not ok:
        fails.append(part)
    p(f"  -> {part}: {'PASS' if ok else 'FAIL'} {why}")


def simulate(L, h, T, occ=None, H=0.0, start="hot", n_eq=0, n_meas=1000, every=10, block=1000, ref=None, seed=0):
    bt = Batch(L, h, T, occ=occ, H=H, device=DEV, seed=seed, compile=COMPILE).set_spins(start)
    if n_eq:
        bt.sweep(n_eq)
    res = bt.run(n_meas, every=every, block=block, ref=ref)
    return res, bt


def mse(x, axis=0):
    x = np.asarray(x, float)
    return x.mean(axis), x.std(axis, ddof=1) / np.sqrt(x.shape[axis])


def load(name):
    f = os.path.join(RES, name)
    return [json.loads(x) for x in open(f) if x.strip()] if os.path.exists(f) else []


dev_name = torch.cuda.get_device_name(0) if DEV == "cuda" else platform.processor()
p(f"G2-GPU on {dev_name}; torch {torch.__version__}; compile {COMPILE}; GS solver {SOLVER}"
  f"{'; QUICK (plumbing only)' if args.quick else ''}")
summary["device"] = dict(name=dev_name, torch=torch.__version__, compile=COMPILE, quick=args.quick)
t_all = time.perf_counter()
cpu_g2 = load("g2.jsonl")

# ----------------------------------------------------------------------------------------------------- (a) ---------
if "a" in args.parts:
    t0 = time.perf_counter()
    Ts = (1.0, 1.5, 1.8, 2.0, 2.1, 2.2, 2.25, 2.5, 3.31)
    S, L = 16, 128
    TT = np.repeat(Ts, S)
    res, _ = simulate(L, np.zeros((TT.size, L * L)), TT, start="up", n_eq=4000 // Q, n_meas=20000 // Q, every=2,
                      block=1000 // Q, seed=11)
    am, E = res["am"].mean(0).reshape(len(Ts), S), res["E"].mean(0).reshape(len(Ts), S)
    raw.update(a_T=np.array(Ts), a_am=am, a_E=E)
    cpu = defaultdict(lambda: defaultdict(list))
    for r in cpu_g2:
        if r["part"] == "onsager":
            cpu[r["T"]]["am"].append(r["am"]), cpu[r["T"]]["E"].append(r["E"])
    p("(a) L = 128, cold start, 16 seeds: GPU vs Onsager (criterion |diff| < 4 SE + 2e-4 where the exact value applies"
      " at L = 128: m0 for T <= 2.0, u for T <= 2.0 and T >= 2.5) and vs CPU G2 (z, informational)")
    ok, rows = True, []
    for i, T in enumerate(Ts):
        (m, dm), (e, de) = mse(am[i]), mse(E[i])
        m0, u0 = float(onsager_m0(T)), float(onsager_energy(T))
        zc = []
        for k, (g, dg) in (("am", (m, dm)), ("E", (e, de))):
            c = np.array(cpu[T][k])
            if c.size > 1:
                zc.append((g - c.mean()) / np.hypot(dg, c.std(ddof=1) / np.sqrt(c.size)))
        chk_m = T <= 2.0
        chk_e = T <= 2.0 or T >= 2.5
        okm = (abs(m - m0) < 4 * dm + 2e-4) if chk_m else True
        oke = (abs(e - u0) < 4 * de + 2e-4) if chk_e else True
        ok &= okm and oke
        rows.append(dict(T=T, am=m, am_err=dm, m0=m0, E=e, E_err=de, u0=u0, z_cpu=[float(z) for z in zc]))
        p(f"  T={T:4.2f}  <|m|>={m:.5f}±{dm:.5f} (m0 {m0:.5f}{'' if chk_m else ', n/a'})  E={e:.5f}±{de:.5f} "
          f"(u {u0:.5f}{'' if chk_e else ', n/a'})  z vs CPU {', '.join(f'{z:+.1f}' for z in zc)}"
          f"{'' if okm and oke else '   <-- outside'}")
    summary["a"] = dict(rows=rows, sec=time.perf_counter() - t0)
    verdict("a", ok)

# ----------------------------------------------------------------------------------------------------- (b) ---------
if "b" in args.parts:
    t0 = time.perf_counter()
    Ts = np.array((2.22, 2.24, 2.26, 2.27, 2.28, 2.30, 2.32))
    S = 24
    U = {}
    for L, nm in ((16, 200000), (32, 200000), (64, 300000)):
        TT = np.repeat(Ts, S)
        res, _ = simulate(L, np.zeros((TT.size, L * L)), TT, start="hot", n_eq=20000 // Q, n_meas=nm // Q, every=2,
                          block=1000 // Q, seed=20 + L)
        m2, m4 = res["m2"].mean(0), res["m4"].mean(0)
        U[L] = (1 - m4 / (3 * m2 ** 2)).reshape(Ts.size, S)
        raw[f"b_U{L}"] = U[L]
    raw["b_T"] = Ts

    def crossing(Ua, Ub, Ts):  # as gates/g2_analyze.py
        d = np.nanmean(Ua, 1) - np.nanmean(Ub, 1)
        k = np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]
        if k.size == 0:
            return np.nan
        t0_ = 0.5 * (Ts[k[0]] + Ts[k[0] + 1])
        sel = np.abs(Ts - t0_) <= 0.035
        c = np.polyfit(Ts[sel] - t0_, d[sel], 2 if sel.sum() >= 4 else 1)
        r = np.roots(c)
        r = r[np.isreal(r)].real
        return float(t0_ + r[np.argmin(np.abs(r))])

    rng = np.random.default_rng(0)
    p("(b) Binder U4 crossings, 24 seeds per (L, T), hot start (criterion |T_x - T_c| < max(3 sigma_boot, 0.006))")
    for L in U:
        p(f"  L={L:3d}: " + "  ".join(f"{T:.2f}:{u:.4f}" for T, u in zip(Ts, np.nanmean(U[L], 1))))
    ok, cr = True, {}
    for La, Lb in ((16, 32), (32, 64)):
        tc = crossing(U[La], U[Lb], Ts)
        boot = [crossing(U[La][:, rng.integers(0, S, S)], U[Lb][:, rng.integers(0, S, S)], Ts) for _ in range(1000)]
        sb = float(np.nanstd(boot))
        good = np.isfinite(tc) and abs(tc - TC_EXACT) < max(3 * sb, 0.006)
        ok &= good
        cr[f"{La}-{Lb}"] = (tc, sb)
        p(f"  crossing {La}/{Lb}: T = {tc:.4f} ± {sb:.4f} (T_c {TC_EXACT:.4f}; CPU G2 gave 2.271 and 2.268)")
    summary["b"] = dict(crossings=cr, U={L: np.nanmean(U[L], 1).tolist() for L in U}, sec=time.perf_counter() - t0)
    verdict("b", ok)

# ----------------------------------------------------------------------------------------------------- (c) ---------
if "c" in args.parts:
    t0 = time.perf_counter()
    T, L, S = 3.31, 100, 16
    eegs = EEG_EXPT + [0.0]
    EE = np.repeat(eegs, S)
    Hs = T * np.arctanh(EE)
    start = np.sign(Hs)[:, None] * np.ones((EE.size, L * L))
    hot = np.where(np.random.default_rng(3).random((EE.size, L * L)) < 0.5, -1.0, 1.0)
    start = np.where(start == 0, hot, start)
    res, _ = simulate(L, np.zeros((EE.size, L * L)), T, H=Hs, start=start, n_eq=3000 // Q, n_meas=20000 // Q,
                      every=2, block=1000 // Q, seed=33)
    m = res["m"].mean(0).reshape(len(eegs), S)
    raw.update(c_eeg=np.array(eegs), c_m=m)
    cpu = defaultdict(list)
    for r in cpu_g2:
        if r["part"] == "ees" and r["conv"] == "A" and r["L"] == 100 and abs(r["T"] - T) < 1e-9:
            cpu[r["eeg"]].append(r["m"])
    p("(c) ee_s(ee_g), convention A, L = 100, T = 3.31, 16 seeds vs CPU G2 (8 seeds); criterion |z| < 5 each, "
      "chi2/n < 3")
    zs = []
    for i, g in enumerate(eegs):
        gm, gs = mse(m[i])
        c = np.array(cpu.get(g, []))
        z = (gm - c.mean()) / np.hypot(gs, c.std(ddof=1) / np.sqrt(c.size)) if c.size > 1 else np.nan
        zs.append(z)
        p(f"  ee_g={g:+.4f}: GPU {gm:+.5f}±{gs:.5f}  CPU {c.mean() if c.size else np.nan:+.5f}  z={z:+.2f}")
    zs = np.array([z for z in zs if np.isfinite(z)])
    ok = zs.size > 0 and np.all(np.abs(zs) < 5) and np.mean(zs ** 2) < 3
    summary["c"] = dict(z=zs.tolist(), chi2n=float(np.mean(zs ** 2)) if zs.size else None, sec=time.perf_counter() - t0)
    verdict("c", ok, f"(chi2/n = {np.mean(zs ** 2):.2f})" if zs.size else "(no CPU reference)")

# ----------------------------------------------------------------------------------------------------- (d) ---------
FLOOR = {"am": 0.002, "q": 0.002, "E": 5e-4}
if "d" in args.parts:
    t0 = time.perf_counter()
    L, R, NSW = 64, 24, 200_000 // Q
    DELTAS, TEMPS = (1.1, 1.3), (1.5, 1.75, 2.0)
    pat = [np.random.default_rng(np.random.SeedSequence(31, spawn_key=(r,))).standard_normal(L * L) for r in range(R)]
    gs = {(r, Dl): ground_state(L, Dl * pat[r])[0].astype(float) for r in range(R) for Dl in DELTAS}
    keys = [(r, Dl, T, st) for Dl in DELTAS for T in TEMPS for r in range(R) for st in ("hot", "cold")]
    h = np.array([k[1] * pat[k[0]] for k in keys])
    TT = np.array([k[2] for k in keys])
    ref = np.array([gs[(k[0], k[1])] for k in keys])
    hot = np.where(np.random.default_rng(4).random((len(keys), L * L)) < 0.5, -1.0, 1.0)
    start = np.array([ref[i] if k[3] == "cold" else hot[i] for i, k in enumerate(keys)])
    res, _ = simulate(L, h, TT, start=start, n_meas=NSW, every=10, block=1000 // Q, ref=ref, seed=44)
    b2 = window(res, NSW // 2, NSW)
    b1 = window(res, NSW // 4, NSW // 2)
    sel_blocks = res["block_end"] > NSW // 2
    err2 = {q: batch_err(res[q][sel_blocks], 10) for q in ("am", "q")}
    gpu = {k: {q: float(b2[q][i]) for q in ("am", "E", "q")} | {f"{q}_err": float(err2[q][i]) for q in ("am", "q")}
           | {f"{q}_b1": float(b1[q][i]) for q in ("am", "E", "q")} for i, k in enumerate(keys)}
    cpu = {(r["r"], r["Delta"], r["T"], r["start"]): r for r in load("g3b.jsonl")}
    raw["d_keys"] = np.array([f"{k[0]}|{k[1]}|{k[2]}|{k[3]}" for k in keys])
    raw.update({f"d_{q}": b2[q] for q in ("am", "E", "q")})
    p(f"(d) G3b protocol on the same 24 realisations, ({NSW // 2}, {NSW}] of {NSW} sweeps: GPU - CPU per realisation "
      f"(criterion |mean d| <= 4 SE or below the G3b materiality floor) and GPU hot vs cold (<= 1 of 24 disagreeing)")
    ok, cells = True, {}
    for Dl in DELTAS:
        for T in TEMPS:
            line, cell = [], {}
            for st in ("hot", "cold"):
                for q in ("am", "E", "q"):
                    d = [gpu[(r, Dl, T, st)][q] - cpu[(r, Dl, T, st)][f"{q}_b2"] for r in range(R)
                         if (r, Dl, T, st) in cpu]
                    if len(d) < 2:
                        continue
                    md, sd = mse(d)
                    good = abs(md) <= 4 * sd + 1e-12 or abs(md) <= FLOOR[q]
                    ok &= good
                    cell[f"{st}_{q}"] = (float(md), float(sd), bool(good))
                    if q != "E":
                        line.append(f"{st[0]}{q} {md:+.4f}±{sd:.4f}{'' if good else '!'}")
                    else:
                        line.append(f"{st[0]}E {md:+.5f}±{sd:.5f}{'' if good else '!'}")
            bad = 0
            for r in range(R):
                gh, gc = gpu[(r, Dl, T, "hot")], gpu[(r, Dl, T, "cold")]
                for q in ("am", "q"):
                    dd = gh[q] - gc[q]
                    if abs(dd) > 0.05 and abs(dd) > 4 * np.hypot(gh[f"{q}_err"], gc[f"{q}_err"]):
                        bad += 1
                        break
            ok &= bad <= 1
            cell["hot_cold_disagree"] = bad
            cells[f"{Dl}|{T}"] = cell
            p(f"  Delta={Dl} T={T:4.2f}: " + "  ".join(line) + f"  | GPU hot/cold disagreeing {bad}/{R}")
    summary["d"] = dict(cells=cells, n_cpu=len(cpu), sec=time.perf_counter() - t0)
    verdict("d", ok and len(cpu) > 0, "" if cpu else "(no CPU G3b reference found)")

# ----------------------------------------------------------------------------------------------------- (e) ---------
if "e" in args.parts:
    t0 = time.perf_counter()
    L, Pp, DL, NSW = 32, 0.8, 0.5, 50_000 // Q
    CASES, R = ((1.75, 0.0), (2.5, 0.0), (2.5, 0.2)), 16
    dis = [D.build(L, [77, r], p=Pp, field="gauss", Delta=DL) for r in range(R)]
    keys = [(r, T, H) for T, H in CASES for r in range(R)]
    res, _ = simulate(L, np.array([dis[k[0]].h for k in keys]), np.array([k[1] for k in keys]),
                      occ=np.array([dis[k[0]].occ for k in keys]), H=np.array([k[2] for k in keys]), start="hot",
                      n_meas=NSW, every=10, block=1000 // Q, seed=55)
    w = window(res, NSW // 2, NSW)
    cpu = {(r["r"], r["T"], r["H"]): r for r in load("g2gpu_cpu_dilution.jsonl")}
    raw.update(e_am=w["am"], e_E=w["E"], e_m=w["m"])
    p("(e) dilution p = 0.8 + fields Delta = 0.5 (+ uniform H), L = 32, 16 realisations: GPU - CPU per realisation "
      "(criterion |mean d| <= 4 SE or below floor)")
    ok = len(cpu) > 0
    for T, H in CASES:
        line = []
        for q, fl in (("m", 0.002), ("am", 0.002), ("E", 5e-4)):
            d = [w[q][i] - cpu[k][q] for i, k in enumerate(keys) if k[1] == T and k[2] == H and k in cpu]
            if len(d) < 2:
                ok = False
                continue
            md, sd = mse(d)
            good = abs(md) <= 4 * sd + 1e-12 or abs(md) <= fl
            ok &= good
            line.append(f"{q} {md:+.5f}±{sd:.5f}{'' if good else '!'}")
        p(f"  T={T}, H={H}: " + "  ".join(line))
    summary["e"] = dict(n_cpu=len(cpu), sec=time.perf_counter() - t0)
    verdict("e", ok, "" if cpu else "(no CPU reference found)")

# ----------------------------------------------------------------------------------------------------- (f) ---------
if "f" in args.parts and DEV == "cuda":
    sp = {}
    for L, B in ((32, 4096), (64, 1152), (128, 288)):
        bt = Batch(L, np.zeros((B, L * L)), np.full(B, 2.0), device=DEV, compile=COMPILE).set_spins("hot").sweep(50)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        bt.run(1000, every=10, block=500)
        torch.cuda.synchronize()
        sp[f"L{L}_B{B}"] = B * L * L * 1000 / (time.perf_counter() - t0) / 1e9
    p("(f) throughput with measurements every 10 sweeps: " + ", ".join(f"{k} {v:.2f}" for k, v in sp.items())
      + " G updates/s")
    summary["f"] = sp

summary["fails"] = fails
summary["wall_s"] = time.perf_counter() - t_all
p(f"\nG2-GPU {'PASSED' if not fails else 'FAILED: ' + ', '.join(fails)} in {time.perf_counter() - t_all:.0f} s")
tag = args.tag or ("quick" if args.quick else "")
sfx = f"_{tag}" if tag else ""
json.dump(summary, open(os.path.join(RES, f"g2_gpu_summary{sfx}.json"), "w"), indent=1, default=float)
open(os.path.join(RES, f"g2_gpu_analyze{sfx}.txt"), "w").write("\n".join(txt) + "\n")
np.savez_compressed(os.path.join(RES, f"g2_gpu_raw{sfx}.npz"), **raw)
sys.exit(1 if fails else 0)
