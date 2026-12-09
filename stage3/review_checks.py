"""Numbers added to the paper during the pre-submission review rounds, recomputed from the stored results.

    python stage3/review_checks.py            # prints the report and writes stage3/review_checks.json

Every other number in the paper comes from the analysis reports (stage1/analysis/s1_report.txt,
stage2/analysis*/ti_report.txt, stage2/analysis/s2_report.txt, stage3/regime_map_report.txt). This script covers
what those reports do not print:
  A. Stage 1: the line/point kink-field ratio, local exponents, the error of C (Table 3) and the bias from the short
     block that each step carries when ell does not divide L (Appendix B).
  B. Tempering at L = 128 (Appendix E): round trips, the run-to-run shift of the stripe branch, |dPhi/dbeta| at the
     crossings, the bias of extrapolated melting temperatures and the crossings measured in both runs.
  C. L = 256: bootstrap error of the median T*_m.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from ti import beta_F_high, beta_F_low  # noqa: E402

S2 = os.path.join(ROOT, "stage2")
OUT = {}


def say(*a):
    print(*a)


# ---------------------------------------------------------------- A. Stage 1 ----------------------------------------
B = json.load(open(os.path.join(ROOT, "stage1", "analysis", "s1_summary.json")))["breakup"]


def db(cfg, L):
    return B[cfg]["sizes"][str(L)]["Delta_b"]


def local_A(cfg, L1, L2, corr=(1.0, 1.0)):
    """Local breakup exponent between sizes L1 and L2: ln(L2/L1) / (1/D2^2 - 1/D1^2), D^2 optionally rescaled."""
    d1, d2 = db(cfg, L1) ** 2 * corr[0], db(cfg, L2) ** 2 * corr[1]
    return np.log(L2 / L1) / (1 / d2 - 1 / d1)


say("A. Stage 1")
r1024 = db("lines_l1", 1024) / db("lines_l50", 1024) * np.sqrt(50)
fit = {c: B[c]["fit"] for c in ("kinks_r0.3", "lines_l50")}
d6 = {c: np.sqrt(f["A"] / (np.log(1e6) - f["lnC"])) for c, f in fit.items()}
r6 = d6["kinks_r0.3"] / d6["lines_l50"] * np.sqrt(50)
say(f"  kink-field ratio at equal rho, ell = 1 / ell = 50: {r1024:.2f} at L = 1024; "
    f"{r6:.2f} at L_b = 1e6 from the point-kink and ell = 50 fits")
for L1, L2 in ((128, 256), (256, 512), (512, 1024)):
    say(f"    L = {L1}-{L2}: ratio {db('lines_l1', L2) / db('lines_l50', L2) * np.sqrt(50):.2f}")
la = {c: local_A(c, 512, 1024) for c in ("lines_l1", "kinks_r0.3")}
say(f"  local exponent L = 512-1024: step-bound ell = 1 {la['lines_l1']:.3f}, point kinks {la['kinks_r0.3']:.3f}")
OUT["ratio_L1024"], OUT["ratio_Lb1e6"], OUT["local_A_512_1024"] = r1024, r6, la

say("  Table 3, C with errors (C * lnC_err, parametric bootstrap of code/analysis.fit_breakup):")
Cerr = {}
for c, v in B.items():
    f = v.get("fit") or {}
    if f.get("A"):
        Cerr[c] = (f["C"], f["C"] * f["lnC_err"])
        say(f"    {c:16s} C = {f['C']:6.1f} +- {f['C'] * f['lnC_err']:.1f}")
DC = json.load(open(os.path.join(ROOT, "stage1", "analysis", "dilution_cap.json")))
OUT["C_err"] = Cerr


def block_ratio(L, ell):
    """Realised / nominal field variance of block sums: sum of squared block lengths over L*ell (one short block)."""
    n, r = divmod(L, ell)
    return (n * ell ** 2 + r ** 2) / (L * ell)


say("  short-block correction, sum(ell_b^2)/(L ell):")
br = {}
for ell in (20, 50):
    br[ell] = {L: block_ratio(L, ell) for L in (128, 256, 512, 1024)}
    say(f"    ell = {ell}: " + ", ".join(f"L {L} {x:.3f}" for L, x in br[ell].items()))
a_nom = local_A("lines_l50", 128, 256)
a_cor = local_A("lines_l50", 128, 256, (block_ratio(128, 50), block_ratio(256, 50)))
say(f"    ell = 50 local exponent L = 128-256: nominal {a_nom:.2f}, corrected {a_cor:.2f}")
OUT["block_ratio"], OUT["l50_local_A_128_256"] = br, (a_nom, a_cor)


# ---------------------------------------------------------------- B. Tempering --------------------------------------
def load(run):
    ti, pt = {}, {}
    for x in open(os.path.join(S2, run, "ti.jsonl")):
        r = json.loads(x)
        ti.setdefault((r["config"], r["L"], r["k"]), {})[r["branch"]] = r
    for x in open(os.path.join(S2, run, "pt.jsonl")):
        r = json.loads(x)
        pt.setdefault((r["config"], r["L"], r["k"]), {})[r["start"]] = r
    return ti, pt


def ordered_branch(o):
    To = np.array(o["T"])
    s = np.argsort(1 / To)
    bo, Eo, qm = (1 / To)[s], (np.array(o["E"]) * o["n_occ"])[s], np.array(o["qmin"])[s]
    ub, inv = np.unique(np.round(bo, 9), return_inverse=True)
    if ub.size < bo.size:
        Eo = np.bincount(inv, weights=Eo) / np.bincount(inv)
        qm = np.array([qm[inv == j].min() for j in range(ub.size)])
        bo = np.array([bo[inv == j].mean() for j in range(ub.size)])
    ok = qm > 0.7
    fb = np.nonzero(~ok[::-1])[0]
    nv = fb[0] if fb.size else ok.size
    return bo[-nv:], Eo[-nv:], nv


def phi(ti, pt, key, at=None, ekey="E"):
    """Phi = beta F_stripe - beta F_ordered on the hot-chain ladder (or at the temperatures `at`).

    ekey="E_w0" uses the hot-chain energies of the first half of the measuring window (window-drift test)."""
    o, hi, ph = ti[key]["ord"], ti[key]["high"], pt[key]["hot"]
    n = o["n_occ"]
    lad = np.array(ph["T"])
    bl = 1 / lad if at is None else 1 / np.asarray(at, float)
    bh = 1 / np.array(hi["T"])
    keep = bh < (1 / lad).min() - 1e-9
    b_br = np.r_[bh[keep], (1 / lad)[::-1]]
    E_br = np.r_[np.array(hi["E"])[keep] * n, (np.array(ph[ekey]) * n)[::-1]]
    s = np.argsort(b_br)
    f_br = beta_F_high(b_br[s], E_br[s], n, bl)
    bv, Ev, nv = ordered_branch(o)
    d = np.full(bl.size, np.nan)
    if nv >= 3:
        sel = 1 / bl <= 1 / bv.min() + 1e-9
        if sel.any():
            d[sel] = f_br[sel] - beta_F_low(bv, Ev, o["E_gs"] * n, bl[sel])
    return (lad if at is None else np.asarray(at, float)), d, f_br


def crossing(lad, d):
    """Highest temperature where Phi falls through zero on cooling, and |dPhi/dbeta| there."""
    idx = np.nonzero(np.isfinite(d))[0]
    if not idx.size or d[idx[0]] < 0:
        return np.nan, np.nan
    dd = d[idx]
    j = np.nonzero((dd[:-1] > 0) & (dd[1:] <= 0))[0]
    if not j.size:
        return np.nan, np.nan
    i = j[-1]
    b0, b1 = 1 / lad[idx[i]], 1 / lad[idx[i + 1]]
    return 1 / (b0 + (b1 - b0) * dd[i] / (dd[i] - dd[i + 1])), abs((dd[i + 1] - dd[i]) / (b1 - b0))


say("\nB. Tempering, L = 128 kink lines (run 1: ladder to T = 1.5, results_pt; run 2: ladder to T = 0.8, results_pt128x)")
ti1, pt1 = load("results_pt")
ti2, pt2 = load("results_pt128x")
R1 = json.load(open(os.path.join(S2, "analysis", "ti_summary.json")))["per_realisation"]
R2 = json.load(open(os.path.join(S2, "analysis_pt128x", "ti_summary.json")))["per_realisation"]
bias_all = []
for D in ("1.1", "1.3"):
    cfg = f"main_lines_l20_p1.0_D{D}"
    keys = [(cfg, 128, k) for k in range(200)]
    trips = np.array([pt2[k]["hot"]["trips"] for k in keys])
    dphi, slope, dT, dTw = [], [], [], []
    for k in keys:
        p1, p2 = phi(ti1, pt1, k, at=[1.5])[1][0], phi(ti2, pt2, k, at=[1.5])[1][0]
        lad, d, _ = phi(ti2, pt2, k)
        t, g = crossing(lad, d)
        if np.isfinite(p1) and np.isfinite(p2):
            dphi.append(p2 - p1)
            if np.isfinite(t):
                dT.append(t ** 2 * (p2 - p1) / g)   # crossing shift implied by the run-to-run Phi shift
        if np.isfinite(t):
            slope.append(g)
            t0, _ = crossing(*phi(ti2, pt2, k, ekey="E_w0")[:2])
            if np.isfinite(t0):
                dTw.append(t0 - t)                  # first half of the window against the whole window
    dphi, slope, dT, dTw = map(np.array, (dphi, slope, dT, dTw))
    say(f"  Delta_eff {D}: hot-chain round trips (run 2) median {np.median(trips):.0f}, none in {np.mean(trips == 0) * 100:.0f}%")
    say(f"    Phi(1.5), run 2 - run 1: median {np.median(dphi):+.2f}, 90th percentile {np.percentile(dphi, 90):+.2f} (n {dphi.size})")
    say(f"    |dPhi/dbeta| at the crossing: median {np.median(slope):.0f}, 10th percentile {np.percentile(slope, 10):.0f}")
    say(f"    crossing shift T^2 dPhi/|dPhi/dbeta|: median {np.median(dT):+.4f}, largest {dT.max():+.3f}; "
        f"window drift (first half - whole): median {np.median(dTw):+.4f}, largest {np.abs(dTw).max():.3f}")
    r1 = [R1[f"{cfg}|128|{k}"] for k in range(200)]
    r2 = [R2[f"{cfg}|128|{k}"] for k in range(200)]
    both = [b["tstar"] - a["tstar"] for a, b in zip(r1, r2) if a["tstar_kind"] == "crossing" and b["tstar_kind"] == "crossing"]
    say(f"    T* (Phi = 0) crossings inside both ladders: {len(both)}, max |run 2 - run 1| {np.max(np.abs(both)):.3f}")
    kinds = {}
    for b in r2:
        kinds[b["tstar_kind"]] = kinds.get(b["tstar_kind"], 0) + 1
    say(f"    run 2 T* kinds: {kinds}")
    bias_all += [(1.5 - a["tstar"], a["tstar"] - b["tstar"]) for a, b in zip(r1, r2)
                 if a["tstar_kind"] == "extrapolated" and b["tstar_kind"] == "crossing"]
    OUT[f"pt128_D{D}"] = dict(trips_median=float(np.median(trips)), trips_zero_frac=float(np.mean(trips == 0)),
                              dphi15_median=float(np.median(dphi)), dphi15_p90=float(np.percentile(dphi, 90)),
                              slope_median=float(np.median(slope)), slope_p10=float(np.percentile(slope, 10)),
                              dT_median=float(np.median(dT)), dT_max=float(dT.max()),
                              window_dT_median=float(np.median(dTw)), window_dT_absmax=float(np.abs(dTw).max()),
                              both_ladders=len(both), both_max_diff=float(np.max(np.abs(both))), kinds_run2=kinds)
bias_all = np.array(bias_all)
say("  bias of run-1 extrapolated T* (run 1 - run 2, both on the Phi = 0 crossing), by distance below T = 1.5:")
OUT["bias_bins"] = []
for lo, hi in ((0, 0.2), (0.2, 0.3), (0.3, 0.45), (0.45, 0.7), (0.7, 9)):
    m = (bias_all[:, 0] >= lo) & (bias_all[:, 0] < hi)
    if m.any():
        say(f"    {lo:.2f}-{hi:.2f}: median {np.median(bias_all[m, 1]):+.3f} (n {m.sum()})")
        OUT["bias_bins"].append([lo, hi, float(np.median(bias_all[m, 1])), int(m.sum())])
    else:
        say(f"    {lo:.2f}-{hi:.2f}: none")

# ---------------------------------------------------------------- C. L = 256 ----------------------------------------
say("\nC. L = 256")
A3 = json.load(open(os.path.join(S2, "analysis_pt256", "ti_summary.json")))["per_config"]
rng = np.random.default_rng(1)
for c in sorted(A3):
    t = np.array(A3[c]["tstar_m"], float)
    bs = [np.median(rng.choice(t, t.size)) for _ in range(20000)]
    say(f"  {c:32s} n {t.size}: median T*_m {np.median(t):.3f}, bootstrap error {np.std(bs):.3f}, "
        f"broken at T = 0: {A3[c]['n_broken_gs']}")
    OUT[f"L256_{c}"] = dict(median=float(np.median(t)), boot_err=float(np.std(bs)), n=int(t.size))

json.dump(OUT, open(os.path.join(ROOT, "stage3", "review_checks.json"), "w"), indent=1, default=float)
