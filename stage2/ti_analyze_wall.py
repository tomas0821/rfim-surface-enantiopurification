"""Equilibrium curves from the walled runs (revision R2.6, R1.7).   python3 ti_analyze_wall.py [results_wall_dir]
Both branches carry a hard wall at q = 0.7 (overlap with the exact ground state): 'ord' q > 0.7, 'br' q <= 0.7. The regions
are exclusive and complete, so Phi = ln(Z_ord/Z_br) = beta F_br - beta F_ord, w = 1/(1+exp(-Phi)) and
<O> = w O_ord + (1-w) O_br hold at every ladder T, with no choice of mode, validity window or double counting.
  beta F_br : from beta = 0 (walled 'high' rows, then the walled hot PT);  beta F_ord : from the exact ground state.
T*_m: <|m|> = 0.8, for every realization; 0 if |m_GS| < 0.9 (broken at T = 0). Below the ladder the same condition is
continued with E_br and <|m|>_br held at their T_min values; E_br falls on cooling, so this T*_m is an upper bound.
Degenerate ground states (all broken) have an unknown S_0: w lies between its S_0 = 0 value and 1 (band), where the ordered runs do not reach the wall.
Checks: (1) unwalled PT where hot and cold chains agree (older runs, converged without integration) against <|m|> here;
(2) drift: T*_m and <|m|> with the br averages of the second quarter against the second half of the PT run;
(3) round trips, wall rejection, E continuity.   Writes analysis_wall/{wall_summary.json, wall_report.txt}."""
import glob, json, os, sys, warnings
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "code"))
from ti import beta_F_high, beta_F_low  # noqa: E402
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_wall")
OUT = os.path.join(HERE, "analysis_wall"); os.makedirs(OUT, exist_ok=True)
warnings.filterwarnings("ignore", "invalid value encountered in subtract")  # inf - inf: ordered at the ladder top
M = 0.8; REP = []
def say(s): print(s); REP.append(s)
def rows(fs):
    for f in sorted(fs):
        for x in open(f):
            if x.strip(): yield json.loads(x)
D = defaultdict(dict)
for r in rows(glob.glob(f"{RES}/part*/ti.jsonl")): assert r["wall"]; D[r["config"], r["L"], r["k"]][r["branch"]] = r
for r in rows(glob.glob(f"{RES}/part*/pt.jsonl")): assert r["wall"] and r["start"] == "hot"; D[r["config"], r["L"], r["k"]]["pt"] = r
sig = lambda x: 1 / (1 + np.exp(-np.clip(x, -700, 700)))

def merge(b, *ys):
    """average rows whose beta coincide (extended ladders repeat a grid temperature); returns ascending beta"""
    u, i = np.unique(np.round(b, 6), return_inverse=True); c = np.bincount(i)
    return (np.bincount(i, b) / c, *(np.bincount(i, y) / c for y in ys))

def solve(o, hi, p, suf=""):
    """Phi, w, <|m|> on the ladder and T*_m. suf '_w0' takes the br branch from the second quarter of the PT run."""
    n = o["n_occ"]; T = np.array(p["T"]); b = 1 / T
    bh = 1 / np.array(hi["T"]); keep = bh < b.min() - 1e-9
    bb = np.r_[bh[keep], b]; Eb = np.r_[np.array(hi["E"])[keep], p["E" + suf]] * n; bb, Eb_ = merge(bb, Eb)
    To = np.array(o["T"]); bo, Eo, ao = merge(1 / To, np.array(o["E"]) * n, np.array(o["am"]))
    phi = beta_F_high(bb, Eb_, n, b) - beta_F_low(bo, Eo, o["E_gs"] * n, b)
    aor = np.interp(b, bo, ao); abr = np.array(p["am" + suf]); w = sig(phi); am = w * aor + (1 - w) * abr
    # T*_m: highest-T downward crossing on the ladder, else the continuation below it
    below = False
    if abs(o["m_gs"]) < .9: t = 0.
    elif am[-1] >= M: t = np.inf
    elif am.max() >= M:
        c = np.nonzero((am[:-1] >= M) & (am[1:] < M))[0][-1]; t = T[c] + (am[c] - M) * (T[c + 1] - T[c]) / (am[c] - am[c + 1])
    else:
        below = True; bl = np.unique(np.r_[b.max(), bo[bo > b.max() + 1e-9], np.linspace(b.max(), 8, 600)])
        i0 = b.argmax(); ph = phi[i0] + p["E" + suf][i0] * n * (bl - b.max()) - (beta_F_low(bo, Eo, o["E_gs"] * n, bl) - beta_F_low(bo, Eo, o["E_gs"] * n, b[i0:i0 + 1]))
        a = sig(ph) * np.interp(bl, bo, ao) + (1 - sig(ph)) * abr[i0]; c = np.nonzero(a >= M)[0]
        t = 1 / bl[c[0]] if c.size else 0.
    # S_0 band (degenerate ground states): w = 1 only where the ordered runs never touched the wall, at this and every lower T
    rej = np.array(o["wall_rej"])[np.argsort(To)]; Tb = np.sort(To); bad = np.nonzero(rej > 0)[0]; Tst = Tb[bad[0]] if bad.size else np.inf
    aS = np.where(T < Tst - 1e-6, aor, am)
    ncross = int(np.sum((am[:-1] >= M) & (am[1:] < M)))
    return dict(T=T, phi=phi, w=w, am=am, aor=aor, abr=abr, t=t, below=below, ncross=ncross, aS=aS)

def main():
    PLAIN = {(r["config"], r["L"], r["k"]): r for x in ("main", "weak") for r in rows([f"{HERE}/results_hpc/{x}.jsonl"]) if r["start"] == "cold"}
    rng = np.random.default_rng(1); S = {}; per = {}
    old = defaultdict(dict)
    for d in ("results_pt", "results_pt128x"):
        for r in rows(glob.glob(f"{HERE}/{d}/pt.jsonl")): old[r["config"], r["L"], r["k"], d][r["start"]] = r
    oldT = {}
    for a in ("analysis", "analysis_pt128x"):
        for k, v in json.load(open(f"{HERE}/{a}/ti_summary.json"))["per_config"].items():
            if a == "analysis" or k.endswith("|128"): oldT[k] = v
    for c, L in sorted({k[:2] for k in D}):
        ks = [k for k in sorted(D) if k[:2] == (c, L) and len(D[k]) == 3]
        if not ks: continue
        A = {k: solve(D[k]["ord"], D[k]["high"], D[k]["pt"]) for k in ks}; A0 = {k: solve(D[k]["ord"], D[k]["high"], D[k]["pt"], "_w0") for k in ks}
        T = A[ks[0]]["T"]; am = np.array([A[k]["am"] for k in ks]); t = np.array([A[k]["t"] for k in ks]); t0 = np.array([A0[k]["t"] for k in ks])
        deg = np.array([D[k]["ord"]["gs_zero_flips"] > 0 for k in ks]); hi_ = np.array([np.maximum(A[k]["am"], A[k]["aS"]) if g else A[k]["am"] for k, g in zip(ks, deg)])
        lo_ = np.array([np.minimum(A[k]["am"], A[k]["aS"]) if g else A[k]["am"] for k, g in zip(ks, deg)])
        idx = rng.integers(0, len(ks), (4000, len(ks))); med, se = np.median(t), np.median(t[idx], 1).std()
        al = np.array([abs(D[k]["ord"]["m_gs"]) >= .9 for k in ks]); bel = sum(A[k]["below"] for k in ks)
        say(f"{c} L={L} n={len(ks)}: T*_m median {med:.3f} +- {se:.3f} (IQR {np.percentile(t,25):.3f}-{np.percentile(t,75):.3f}); broken at T=0 {np.sum(~al)} ({deg.sum()} degenerate); below ladder {bel}; multiple crossings {sum(A[k]['ncross']>1 for k in ks)}")
        ov = oldT.get(f"{c}|{L}")
        if ov:
            ot = np.array(ov["tstar_m"][:len(ks)]); g = np.isfinite(ot - t)
            say(f"    submitted analysis: median {np.median(ov['tstar_m']):.3f}; new - old per realization: median {np.median((t-ot)[g]):+.3f}, 5-95% {np.percentile((t-ot)[g],5):+.3f} {np.percentile((t-ot)[g],95):+.3f}")
            To = np.array(ov["T"]); r = [(x, np.interp(x, T, am.mean(0)), np.interp(x, To, ov["am"])) for x in (.8, 1., 1.25, 1.5, 1.6, 1.8, 2., 2.2) if max(T[0], To[0]) - 1e-6 <= x <= min(T[-1], To[-1]) + 1e-6]
            say("    <|m|> T:new/old " + "  ".join(f"{x:g}:{a:.3f}/{b:.3f}" for x, a, b in r))
        dt = (t - t0)[np.isfinite(t - t0)]
        say(f"    drift (2nd half - 2nd quarter of the hot runs): T*_m median {np.median(t)-np.median(t0):+.4f}, mean {dt.mean():+.4f} +- {dt.std(ddof=1)/len(dt)**.5:.4f}; max |d<|m|>| {abs((am-np.array([A0[k]['am'] for k in ks])).mean(0)).max():.4f}")
        P = [D[k]["pt"] for k in ks]
        say(f"    round trips per layer: median {np.median([np.mean(p['trips']) for p in P]):.1f}; wall rejection max: br {max(np.max(p['wall_rej']) for p in P):.3f}, ord {max(np.max(D[k]['ord']['wall_rej']) for k in ks):.3f}")
        z = []; 
        for k in ks:
            for d in ("results_pt", "results_pt128x"):
                q = old.get((*k, d), {})
                if "hot" in q and "cold" in q:
                    x = np.array(q["hot"]["T"]); h, cc = np.array(q["hot"]["am"]), np.array(q["cold"]["am"])
                    good = (abs(h - cc) < .02) & (abs(np.array(q["hot"]["E"]) - np.array(q["cold"]["E"])) < .001)
                    good &= np.array([good[i:].all() for i in range(len(x))]) & (x >= T[0] - 1e-6)  # agree here and at every higher T
                    z += list(zip(x[good], (np.interp(x, T, A[k]["am"]) - (h + cc) / 2)[good]))
        if z:
            z = np.array(z); u = z[z[:, 0] < z[:, 0].min() + .35]
            say(f"    converged unwalled PT: {len(z)} (layer, T) points from T={z[:,0].min():.2f}; walled - unwalled mean {z[:,1].mean():+.4f}, rms {z[:,1].std():.4f}; lowest-T part ({len(u)}): {u[:,1].mean():+.4f}, rms {u[:,1].std():.4f}")
        nd = nv = 0; pmax = -np.inf
        for k in ks:
            q = PLAIN.get(k)
            if q:
                for tt, qq in zip(q["T"], q["q"]):
                    if qq < .5 and T[0] - 1e-6 <= tt <= T[-1] + 1e-6: ph = np.interp(tt, T, A[k]["phi"]); nd += 1; nv += ph > 0; pmax = max(pmax, ph)
        say(f"    plain cold runs that left the ordered basin: {nd} (layer, T) points, Phi > 0 in {nv} (max {pmax:+.1f})")
        S[f"{c}|{L}"] = dict(T=T.tolist(), n=len(ks), am=am.mean(0).tolist(), am_se=(am.std(0, ddof=1) / len(ks) ** .5).tolist(), am_lo=lo_.mean(0).tolist(), am_hi=hi_.mean(0).tolist(),
            f_ord=(am >= M).mean(0).tolist(), tstar_m=t.tolist(), tstar_m_second_quarter=t0.tolist(), median=float(med), median_se=float(se), n_broken_gs=int(np.sum(~al)), n_degenerate=int(deg.sum()), below_ladder=int(bel))
    json.dump(S, open(f"{OUT}/wall_summary.json", "w")); open(f"{OUT}/wall_report.txt", "w").write("\n".join(REP) + "\n")
if __name__ == "__main__": main()
