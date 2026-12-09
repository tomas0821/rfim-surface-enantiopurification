"""Stage 1 production: exact T = 0 ground states (plan §4 Stage 1, amendments A1, A6, A8).

Run with the venv that has PyMaxflow (Boykov-Kolmogorov, A8):
    ~/.venvs/rfim/bin/python stage1/stage1.py --window 21:00-07:00 --workers 11
Options: --now (ignore the window), --configs a,b (subset), --sizes 32:2,64:2 (override sizes, for tests),
         --out DIR (default stage1/results), --list (print the task budget and exit).

Each task is one disorder realisation (config, L, k). Kinds:
  pfm   p = 1: Delta* by Dinkelbach (the field scale where the aligned state stops being the ground state; for J < 0 the
        Neel state, via the gauge) -> P_FM(L, Delta) at every strength at once; plus ground-state snapshots at the six
        amended strengths Delta_eff in {0.75, 0.80, 0.86, 0.95, 1.05, 1.15} [A1]: |m|, m, domains, xi, size histogram.
  snap  snapshots only (h_0 runs, where the field is not a pure scale of one pattern).
  grid  dilution [A6]: ground states on the largest cluster on a per-p, per-field-type 28-point field grid; per point the domain criterion
        inputs (largest minority domain fraction, |m|, minority fraction, appendage flips); geometric non-cooperative
        fractions once per realisation.
  amp   T = 0 amplification: ground-state m(H) on a uniform-field grid at one strength; for J > 0 also the Sethna loop.
  amplog  the same ground-state m(H) on a log grid, H = 0 and +-10^-4 ... 0.3 J (29 points per sign), same disorder
        (same family seeds) as amp; no Sethna loop (decision 2026-12-07: the 0.1 J grid showed only a step).
Field patterns are built at unit amplitude (Delta = 1 or h_k = 1) and scaled by lambda; Delta_eff = lambda * s_eff with
s_eff^2 = rho * ell (pattern bookkeeping from disorder.build). Seeds: SeedSequence([20261207, crc32(family), L, k]);
common random numbers wherever a comparison is made: dilution configs share the p = 1 family (vacancy sets nested in
p), J < 0 [10] lines share the J > 0 [10] patterns, and J < 0 [11] lines share the J > 0 [11] control.
Output: <out>/<config>.jsonl (one line per realisation, written only by the main process), <out>/errors.jsonl,
<out>/progress.log, and stage1/snapshots/<config>_L256_k0.npz (packed spins at the snapshot strengths).
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "pilot"))
import numpy as np  # noqa: E402
import rfim_gs  # noqa: E402
from rfim_gs import ground_state, delta_star, largest_cluster, square_bonds, sublattice_gauge  # noqa: E402
import disorder as D  # noqa: E402
from analysis import domains, domain_stats, noncooperative, two_core, structure_factor  # noqa: E402
from sethna import loop as sethna_loop  # noqa: E402

STRENGTHS = (0.75, 0.80, 0.86, 0.95, 1.05, 1.15)  # Delta_eff [A1]
HK_SNAP_MAX = 2.0     # kink patterns: skip snapshots with h_k > 2 J (frozen-kink breakdown; plan: h_k <= 1.5 for L_b)
FULL = {128: 1000, 256: 1000, 512: 300, 1024: 100}
NO1024 = {128: 1000, 256: 1000, 512: 300}
DIL = {128: 600, 256: 400, 512: 150}
AMP = {128: 100, 256: 100, 512: 100}
AMPLOG = {128: 100, 256: 100, 512: 100, 1024: 50}
H_LOG = np.logspace(-4, np.log10(0.3), 29)
DIL_GRID = {"gauss": {0.9: (0.15, 1.6), 0.8: (0.08, 1.2), 0.7: (0.04, 0.9)},   # in Delta_eff; A3 ranges
            "kink_lines": {0.9: (0.15, 3.0), 0.8: (0.08, 2.6), 0.7: (0.04, 2.2)}}  # lines (rho = 0.1) break near 2 at p = 1
DIL_NPTS = 28  # geometric points per grid (11-13 % steps)
LINES = dict(field="kink_lines", W=8, kappa=0.8, hk=1.0)            # rho = 0.1, steps along [10] unless stated


def _configs():
    C = []

    def add(name, kind, prio, sizes, family=None, **kw):
        C.append(dict(name=name, kind=kind, prio=prio, sizes=sizes, family=family or name, **kw))

    # priority 1: point fields and kink lines (p = 1)
    add("gauss", "pfm", 1, FULL, build=dict(field="gauss", Delta=1.0))
    add("kinks_r0.3", "pfm", 1, FULL, build=dict(field="point_kinks", rho=0.3, hk=1.0))
    for ell in (1, 5, 10, 20, 50):
        add(f"lines_l{ell}", "pfm", 1, FULL, build=dict(LINES, ell=ell, direction="10"))
    # priority 2: dilution x field [A6]
    for p in (0.9, 0.8, 0.7):
        add(f"dil_gauss_p{p}", "grid", 2, DIL, family="gauss", p=p, build=dict(field="gauss", Delta=1.0, p=p))
        add(f"dil_lines_l20_p{p}", "grid", 2, DIL, family="lines_l20", p=p,
            build=dict(LINES, ell=20, direction="10", p=p))
    # priority 3: cross-step coupling, miscut field, the J < 0 sector and the [11] control
    for Jp in (0.5, 0.0):
        for W in (8, 32):
            add(f"jp{Jp}_W{W}", "pfm", 3, NO1024, family="gauss", build=dict(field="gauss", Delta=1.0, W=W, Jp=Jp))
    for h0 in (0.05, 0.1):
        add(f"h0_{h0}", "snap", 3, NO1024, family="gauss", h0=h0, build=dict(field="gauss", Delta=1.0))
    for ell in (5, 20, 50):
        for dr in ("10", "11"):
            add(f"jneg_l{ell}_{dr}", "pfm", 3, NO1024, family=f"lines_l{ell}" if dr == "10" else f"lines_l{ell}_11",
                build=dict(LINES, ell=ell, direction=dr, Jsign=-1))
    add("lines_l20_11", "pfm", 3, NO1024, family="lines_l20_11", build=dict(LINES, ell=20, direction="11"))
    # priority 4: T = 0 amplification curves (+ Sethna loops for J > 0)
    for D_ in (0.86, 1.15):
        add(f"amp_gauss_D{D_}", "amp", 4, AMP, family="gauss", strength=D_, build=dict(field="gauss", Delta=1.0))
    add("amp_lines_l20_D0.86", "amp", 4, AMP, family="lines_l20", strength=0.86, build=dict(LINES, ell=20, direction="10"))
    for dr in ("10", "11"):
        add(f"amp_jneg_l20_{dr}_D0.86", "amp", 4, AMP, family="lines_l20" if dr == "10" else "lines_l20_11", strength=0.86,
            build=dict(LINES, ell=20, direction=dr, Jsign=-1))
    add("amp_dil_p0.8_D0.35", "amp", 4, AMP, family="gauss", strength=0.35, p=0.8,
        build=dict(field="gauss", Delta=1.0, p=0.8))
    # priority 5: the same T = 0 curves on a log field grid (J > 0 only; J < 0 stays at m = 0 until |H| ~ 4 J)
    for D_ in (0.86, 1.15):
        add(f"amplog_gauss_D{D_}", "amplog", 5, AMPLOG, family="gauss", strength=D_, build=dict(field="gauss", Delta=1.0))
    add("amplog_lines_l20_D0.86", "amplog", 5, AMPLOG, family="lines_l20", strength=0.86,
        build=dict(LINES, ell=20, direction="10"))
    add("amplog_dil_p0.8_D0.35", "amplog", 5, AMPLOG, family="gauss", strength=0.35, p=0.8,
        build=dict(field="gauss", Delta=1.0, p=0.8))
    # priority 6 (referee round 1, 2026-12-07): does the l = 20 line law depend on rho only through Delta_eff at fixed l?
    # Same l, rho = 0.025 instead of 0.1, reached two ways: wider terraces (W = 32) or sparser kinked blocks (kappa = 0.2).
    RHO = {128: 600, 256: 400, 512: 150, 1024: 50}
    add("lines_l20_W32", "pfm", 6, RHO, build=dict(LINES, ell=20, W=32, direction="10"))
    add("lines_l20_k0.2", "pfm", 6, RHO, build=dict(LINES, ell=20, kappa=0.2, direction="10"))
    return {c["name"]: c for c in C}


CONFIGS = _configs()


# ------------------------------------------------------------------------------------------------- one task ----------
def seed_of(cfg, L, k):
    return np.random.SeedSequence([20261207, zlib.crc32(cfg["family"].encode()), L, k])


def lam_guess(L):  # Gaussian point fields, from G1 (pilot/g1_pilot.py)
    return 1.25 * np.sqrt(2.1 / np.log(max(L, 8) / 6.6)) + 0.15


def snapshot_stats(L, s, region, bonds, gauge):
    v = (gauge * s).astype(np.int64) if gauge is not None else s.astype(np.int64)
    st = domain_stats(L, v, region, bonds)
    _, sizes, _ = domains(L, v, region, bonds)
    hist = np.bincount(np.floor(np.log2(sizes)).astype(int), minlength=21)[:21] if sizes.size else np.zeros(21, int)
    reg = region if region is not None else v != 0
    _, _, xi = structure_factor(np.where(reg, v, 0), L)
    return dict(m=float(v[reg].sum()) / int(reg.sum()), am=st["am"], big_min_frac=st["big_minority_frac"],
                n_min=st["n_minority"], min_frac=st["minority_frac"], n_dom=int(sizes.size),
                big_dom_frac=float(sizes.max()) / int(reg.sum()) if sizes.size else 0.0, xi=xi, size_hist=hist.tolist())


def run_task(name, L, k):
    cfg = CONFIGS[name]
    t0 = time.time()
    d = D.build(L, seed_of(cfg, L, k), **cfg["build"])
    z, J, occ = d.h, d.J, d.occ
    s_eff = float(np.sqrt(d.meta["Delta_eff2"]))
    bonds = square_bonds(L)
    gauge = sublattice_gauge(L, *bonds) if J.min() < 0 else None
    is_kink = cfg["build"]["field"] in ("kink_lines", "point_kinks")
    out = dict(config=name, L=L, k=k, s_eff=s_eff, meta={a: b for a, b in d.meta.items() if not isinstance(b, np.ndarray)})
    save = {}
    if cfg["kind"] in ("pfm", "snap"):
        if cfg["kind"] == "pfm":
            lam0 = 1.3 * lam_guess(L) / s_eff
            lam, n = delta_star(L, z, J=J, lam0=lam0, bonds=bonds)
            out.update(lam_star=float(lam), deff_star=float(lam * s_eff), n_solves=int(n))
        snaps = []
        for De in STRENGTHS:
            lam = De / s_eff
            if is_kink and lam > HK_SNAP_MAX:
                snaps.append(None)
                continue
            h = lam * z + cfg.get("h0", 0.0)
            s, _, _ = ground_state(L, h, J=J, bonds=bonds)
            snaps.append(dict(Deff=De, hk=float(lam) if is_kink else None, **snapshot_stats(L, s, None, bonds, gauge)))
            if L == 256 and k == 0:
                save[f"D{De}"] = np.packbits(s > 0)
        out["snaps"] = snaps
    elif cfg["kind"] == "grid":
        big = largest_cluster(L, occ, bonds)
        core = two_core(L, big, bonds)
        out["noncoop"] = noncooperative(L, occ, big, bonds)
        lo, hi = DIL_GRID[cfg["build"]["field"]][cfg["p"]]
        grid = np.geomspace(lo, hi, DIL_NPTS) / s_eff  # in lambda; reported in Delta_eff
        cols = {c: [] for c in ("am", "big_min_frac", "n_min", "min_frac", "flip_app_frac")}
        app = big & ~core
        for lam in grid:
            s, _, _ = ground_state(L, lam * z, J=J, occ=big, bonds=bonds)
            st = domain_stats(L, s.astype(np.int64), big, bonds)
            maj = 1 if s[big].sum() >= 0 else -1
            cols["am"].append(st["am"])
            cols["big_min_frac"].append(st["big_minority_frac"])
            cols["n_min"].append(st["n_minority"])
            cols["min_frac"].append(st["minority_frac"])
            cols["flip_app_frac"].append(float((app & (s == -maj)).sum()) / max(int(app.sum()), 1))
        out["grid_Deff"] = [round(float(g * s_eff), 6) for g in grid]
        out.update({c: [round(float(v), 6) for v in vals] for c, vals in cols.items()})
    elif cfg["kind"] in ("amp", "amplog"):
        lam = cfg["strength"] / s_eff
        region = None
        if cfg.get("p", 1.0) < 1:
            region = largest_cluster(L, occ, bonds)
        Hmax = 6.0 if J.min() < 0 else 3.0
        H = np.linspace(-Hmax, Hmax, 61) if cfg["kind"] == "amp" else np.r_[-H_LOG[::-1], 0.0, H_LOG]
        mH = []
        reg = region if region is not None else np.ones(L * L, bool)
        if cfg["kind"] == "amplog":
            # one fine discretisation of the disorder for the whole curve; H is added exactly uniformly (wide BK graph,
            # pilot/test_wide.py), so even H = 1e-4 J is resolved (the int32 scale at L = 1024 is only ~500)
            hz = lam * z
            sc = int(min(10 ** 9, 0.9 * rfim_gs.WIDE_SAFE / (2 * np.abs(hz[reg]).sum() + 2 * 0.3 * reg.sum() + 2 * reg.sum())))
            out["scale"] = sc
        for Hv in H:
            if cfg["kind"] == "amplog":
                s, _, _ = ground_state(L, hz, J=J, occ=region, bonds=bonds, wide=True, H=float(Hv), scale=sc)
            else:
                s, _, _ = ground_state(L, lam * z + Hv, J=J, occ=region, bonds=bonds)
            mH.append(float(s[reg].sum()) / int(reg.sum()))
        out.update(H=H.round(9).tolist(), m_gs=mH)
        if J.min() >= 0 and cfg["kind"] == "amp":  # Sethna branches as bounds (J > 0 only)
            Hs = np.linspace(-6, 6, 241)
            occ_s = region if region is not None else None
            _, up, down, area = sethna_loop(L, lam * z, Hs, J, occ_s)
            out.update(H_sethna=Hs.round(6).tolist(), m_up=up.round(6).tolist(), m_down=down.round(6).tolist(),
                       loop_area=area)
    out["sec"] = time.time() - t0
    out["solver"] = rfim_gs.SOLVER
    if save:
        os.makedirs(os.path.join(HERE, "snapshots"), exist_ok=True)
        np.savez_compressed(os.path.join(HERE, "snapshots", f"{name}_L256_k0.npz"), L=L, **save)
    return out


def safe_task(args):
    name, L, k = args
    try:
        return True, run_task(name, L, k)
    except Exception as e:  # noqa: BLE001 - logged and the night goes on
        return False, dict(config=name, L=L, k=k, error=repr(e), trace=traceback.format_exc())


# ---------------------------------------------------------------------------------------------- scheduling ----------
def in_window(window, now=None):
    if window is None:
        return True
    now = (now or dt.datetime.now()).time()
    a, b = (dt.time(*map(int, x.split(":"))) for x in window.split("-"))
    return (a <= now < b) if a < b else (now >= a or now < b)


def tasks_for(names, sizes_override, out):
    todo = []
    for name in names:
        cfg = CONFIGS[name]
        done = set()
        path = os.path.join(out, f"{name}.jsonl")
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        done.add((r["L"], r["k"]))
        sizes = sizes_override or cfg["sizes"]
        for L, n in sorted(sizes.items()):
            for k in range(n):
                if (L, k) not in done:
                    todo.append((cfg["prio"], L, name, k))
    todo.sort()  # priority, then small L first within a priority, so partial nights give complete small sizes
    return [(name, L, k) for _, L, name, k in todo]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="21:00-07:00")
    ap.add_argument("--now", action="store_true")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--configs", default=None)
    ap.add_argument("--sizes", default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = a.configs.split(",") if a.configs else list(CONFIGS)
    sizes = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.sizes.split(",")} if a.sizes else None
    window = None if a.now else a.window
    os.makedirs(a.out, exist_ok=True)
    todo = tasks_for(names, sizes, a.out)
    if a.list:
        from collections import Counter
        c = Counter((CONFIGS[n]["prio"], n) for n, _, _ in todo)
        for (p, n), v in sorted(c.items()):
            print(f"prio {p}  {n:28s} {v:6d} realisations")
        print(f"total {len(todo)} realisations; solver {rfim_gs.SOLVER}")
        return
    log = open(os.path.join(a.out, "progress.log"), "a")

    def say(msg):
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    say(f"start: {len(todo)} realisations to do; window {window}; workers {a.workers}; solver {rfim_gs.SOLVER}")
    files = {}
    inflight, it, ndone, nerr, t0 = set(), iter(todo), 0, 0, time.time()
    exhausted, was_open = False, in_window(window)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        while True:
            while not exhausted and len(inflight) < a.workers and in_window(window):
                nxt = next(it, None)
                if nxt is None:
                    exhausted = True
                    break
                inflight.add(ex.submit(safe_task, nxt))
            if not inflight:
                if exhausted:
                    break
                time.sleep(60)  # outside the window: wait for it to open
                continue
            fin, _ = wait(inflight, timeout=60, return_when=FIRST_COMPLETED)
            for fu in fin:
                inflight.discard(fu)
                ok, r = fu.result()
                if ok:
                    f = files.get(r["config"]) or open(os.path.join(a.out, f"{r['config']}.jsonl"), "a")
                    files[r["config"]] = f
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    ndone += 1
                    if ndone % 200 == 0:
                        say(f"{ndone}/{len(todo)} done ({nerr} errors), {time.time() - t0:.0f} s; last {r['config']} L={r['L']}")
                else:
                    nerr += 1
                    with open(os.path.join(a.out, "errors.jsonl"), "a") as fe:
                        fe.write(json.dumps(r) + "\n")
                    say(f"ERROR {r['config']} L={r['L']} k={r['k']}: {r['error']}")
            now_open = in_window(window)
            if was_open and not now_open:
                say(f"window closed: {ndone} done so far, {nerr} errors; finishing {len(inflight)} in flight, "
                    f"then waiting for {window}")
            elif now_open and not was_open:
                say(f"window open: resuming ({ndone} done so far)")
            was_open = now_open
    say(f"finished: {ndone} realisations, {nerr} errors, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
