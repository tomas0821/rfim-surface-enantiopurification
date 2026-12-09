"""Combine thermodynamic integration (ti.jsonl) and PT (pt.jsonl) into equilibrium curves [A10, A11].
    python3 ti_analyze.py [results_pt_dir] [plain_results_dir]     (defaults: stage2/results_pt, stage2/results_hpc)

Per realisation (config, L, k):
  stripe branch  beta F_br at each PT-ladder T: infinite-T reference, then the 'high' TI rows (beta <= 1/T_top), then
                 the hot-start PT row down the ladder (code/ti.py: beta_F_high).
  ordered branch beta F_ord from the exact ground state, over the 'ord' TI rows that never left the ground-state basin
                 (qmin > Q_ORD at that T and at every lower T); T_ord_end is the highest such T (the branch's spinodal
                 within the run).
  Delta(T) = beta F_br - beta F_ord (> 0: ordered state favoured), w_ord = 1 / (1 + exp(-Delta)), and every
  equilibrium observable is w_ord O_ord + (1 - w_ord) O_br, O_br from the hot PT row; above T_ord_end, w_ord = 0.
  Ground states. 'aligned' if |m_gs| >= 0.9; otherwise the realisation is broken already at T = 0 (L above its own
  breakup length): T* = 0, and its "ordered branch" is a pinned-stripe basin. Degenerate ground states (zero-energy
  flips: field-free sites on pinned wall steps) carry a T = 0 entropy S_0 that the integral cannot see. They occur only
  in broken ground states, where walls lying along the terraces have binomially many staircase routes (S_0 >= 44 in
  one Delta_eff 1.1 realisation; code/ti.py gs_manifold_entropy counts it exactly for small segments but not for the
  widest). So S_0 = 0 is used, which makes Delta a lower bound there; their equilibrium observables are reported as a
  band between w_ord(S_0 = 0) and w_ord = 1. P_aligned(T) = mean of [aligned GS] x w_ord (TI mode only).
  Mode-independent summary: f_ord(T), the fraction of realisations with equilibrium <|m|> >= 0.8, and T*_m, where
  <|m|> drops through 0.8 (TI-extrapolated T* below the ladder; 0 if broken at T = 0). |m|, not the signed overlap q,
  because small weakly disordered systems flip as a whole.
  T*: the highest-T sign change of Delta (+ below, - above); 'spinodal' if Delta > 0 up to T_ord_end.
  Mode 'PT' instead, where PT is itself the equilibrium: hot and cold PT agree at every ladder T (|d<|m|>| < 0.05 and
  |dE| < 0.002 per site; TI_MODE=strict, the default since 2026-12-08). The original rule (TI_MODE=auto: the hot PT row
  reached the ground-state basin at the lowest ladder T, <q> >= 0.9, or hot and cold agree there) misfires when a hot
  chain holds order at T_min but stays trapped in stripes above it (extended L = 128 ladder; L = 256). TI is then not used for that realisation (mixing an equilibrium PT row with the ordered
  branch would double-count the ordered state); its Delta should be ln P_ord <= ~0, reported as a check.
  If Delta < 0 already at the lowest ladder T, T* is extrapolated below the ladder with the measured slope
  d Delta / d beta = E_br - E_ord (kind 'extrapolated').
  Bias directions: an under-equilibrated stripe branch (E too high) raises Delta; an under-sampled ordered basin
  (E too low) lowers it. Validation in the data: where hot PT reaches and holds the ordered state, the integral
  through it is the full equilibrium F, so Delta must equal ln P_ord (about 0); L = 64 gave +0.23, -0.21.
Checks: (1) where the plain cold run (stage2.py, 1e5 sweeps) left the ground-state basin on its own (<q> < 0.5 in the
second half), Delta must be < 0 at that T (a spontaneous decay goes downhill): violations with Delta > +3 are counted.
(2) PT certificate: hot vs cold PT on k < n_cold, per ladder T, where TI gives w_ord < 0.01.
(3) sensitivity: T* with Q_ORD = 0.85 instead of 0.7.
Writes stage2/analysis/ti_summary.json, ti_report.txt and figures/stage2_ti_lines.png.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "code"))
from ti import beta_F_high, beta_F_low  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_pt")
PLAIN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results_hpc")
OUT = os.environ.get("TI_OUT", os.path.join(HERE, "analysis"))  # TI_OUT: alternative output dir (L = 256 test)
os.makedirs(OUT, exist_ok=True)
Q_ORD = 0.7
M_IND = 0.8  # order indicator on the equilibrium <|m|> (ordered ~0.95, stripes 0.15-0.6; blind to global flips)
OBS = ("am", "m2", "m4", "E", "q")
REPORT = []


def say(s=""):
    print(s)
    REPORT.append(s)


def load(path):
    return [json.loads(x) for x in open(path) if x.strip()] if os.path.exists(path) else []


ti = defaultdict(dict)
for r in load(os.path.join(RES, "ti.jsonl")):
    ti[(r["config"], r["L"], r["k"])][r["branch"]] = r
pt = defaultdict(dict)
for r in load(os.path.join(RES, "pt.jsonl")):
    pt[(r["config"], r["L"], r["k"])][r["start"]] = r
plain = {}
for s in ("main", "weak"):
    for r in load(os.path.join(PLAIN, f"{s}.jsonl")):
        if r["start"] == "cold":
            plain[(r["config"], r["L"], r["k"])] = r


def analyse(key, q_ord=Q_ORD):
    o, hi, ph = ti[key].get("ord"), ti[key].get("high"), pt[key].get("hot")
    if o is None or hi is None or ph is None:
        return None
    n = o["n_occ"]
    lad = np.array(ph["T"])
    bl = 1 / lad
    # stripe branch
    bh = 1 / np.array(hi["T"])
    Eh = np.array(hi["E"]) * n
    keep = bh < bl.min() - 1e-9
    b_br = np.r_[bh[keep], bl[::-1]]
    E_br = np.r_[Eh[keep], (np.array(ph["E"]) * n)[::-1]]
    srt = np.argsort(b_br)
    bF_br = beta_F_high(b_br[srt], E_br[srt], n, bl)
    # ordered branch: contiguous validity from the lowest T upward
    To = np.array(o["T"])
    srt = np.argsort(1 / To)  # ascending beta = descending T
    bo, Eo, qm = (1 / To)[srt], (np.array(o["E"]) * n)[srt], np.array(o["qmin"])[srt]
    # L = 256 ladders contain temperatures that coincide with the descending grid: merge duplicates (mean energy,
    # smallest overlap). A no-op for L <= 128, whose grids have no duplicates.
    ub, inv = np.unique(np.round(bo, 9), return_inverse=True)
    if ub.size < bo.size:
        Eo = np.bincount(inv, weights=Eo) / np.bincount(inv)
        qm = np.array([qm[inv == j].min() for j in range(ub.size)])
        bo = np.array([bo[inv == j].mean() for j in range(ub.size)])
    ok = qm > q_ord
    first_bad = np.nonzero(~ok[::-1])[0]  # scanning from the largest beta (lowest T) down
    nvalid = first_bad[0] if first_bad.size else ok.size
    res = dict(n_occ=n, T=lad.tolist(), mode="TI")
    if nvalid < 3:
        T_end = -np.inf
        delta = np.full(lad.size, -np.inf)
    else:
        bv, Ev = bo[-nvalid:], Eo[-nvalid:]
        T_end = 1 / bv.min()
        delta = np.full(lad.size, -np.inf)
        sel = lad <= T_end + 1e-9
        if sel.any():
            delta[sel] = bF_br[sel] - beta_F_low(bv, Ev, o["E_gs"] * n, bl[sel])
    hot_q_low = float(ph["q"][0])
    pc = pt[key].get("cold")
    # TI_MODE (env): 'strict' (default since 2026-12-08) trusts PT alone only where hot and cold PT agree at every
    # ladder T; 'ti' never trusts PT alone; 'auto' is the original rule below (hot PT ordered at T_min, or hot and cold
    # PT agree at T_min). With the extended L = 128 ladder (T_min 0.8, results_pt128x) a hot chain can reach the
    # ground-state basin at T_min while staying trapped in stripes at 1.0-1.5, so the 'auto' rule misfires there.
    rule = os.environ.get("TI_MODE", "strict")
    agree_all = pc is not None and bool(np.all(np.abs(np.array(pc["am"]) - np.array(ph["am"])) < 0.05)
                                        and np.all(np.abs(np.array(pc["E"]) - np.array(ph["E"])) < 0.002))
    if rule == "ti":
        pass
    elif rule == "strict":
        if agree_all:
            res["mode"], res["mode_reason"] = "PT", "hot and cold PT agree at every ladder T"
    elif hot_q_low >= 0.9:
        res["mode"], res["mode_reason"] = "PT", "hot PT holds the ordered state at T_min"
    elif pc is not None and abs(pc["am"][0] - ph["am"][0]) < 0.05 and abs(pc["E"][0] - ph["E"][0]) < 0.002:
        res["mode"], res["mode_reason"] = "PT", "hot and cold PT agree at T_min"
    w = 1 / (1 + np.exp(-np.clip(delta, -700, 700))) if res["mode"] == "TI" else np.zeros(lad.size)
    oT = {round(t, 6): i for i, t in enumerate(o["T"])}
    eq, band = {}, {}
    aligned = abs(o["m_gs"]) >= 0.9
    degenerate = o["gs_zero_flips"] > 0
    for q in OBS:
        br = np.array(ph[q])
        od = np.array([o[q][oT[round(t, 6)]] if round(t, 6) in oT else np.nan for t in lad])
        eq[q] = np.where(w > 1e-12, w * np.nan_to_num(od) + (1 - w) * br, br).tolist()
        if degenerate and res["mode"] == "TI":  # S_0 unknown: w_ord between its S_0 = 0 value and 1 (where valid)
            w1 = np.where(np.isfinite(od), 1.0, w)
            alt = np.where(np.isfinite(od), np.nan_to_num(od), br) * w1 + (1 - w1) * br
            band[q] = [np.minimum(eq[q], alt).tolist(), np.maximum(eq[q], alt).tolist()]
        else:
            band[q] = [eq[q], eq[q]]
    # T*: highest-T change of sign of Delta from + to -
    tstar, kind = np.nan, ""
    fin = np.isfinite(delta)
    if not aligned:
        tstar, kind = 0.0, "broken_GS"
    elif res["mode"] == "TI":
        if not fin.any():
            kind = "below_window"
        elif delta[fin][0] < 0:
            i0 = int(np.nonzero(fin)[0][0])
            oi = oT.get(round(lad[i0], 6))
            slope = (ph["E"][i0] - o["E"][oi]) * n if oi is not None else np.nan
            if np.isfinite(slope) and slope > 0:
                tstar, kind = 1 / (bl[i0] - delta[i0] / slope), "extrapolated"
            else:
                kind = "below_window"
        else:
            idx = np.nonzero(fin)[0]
            d = delta[idx]
            j = np.nonzero((d[:-1] > 0) & (d[1:] <= 0))[0]
            if j.size:
                i = j[-1]
                b0, b1 = bl[idx[i]], bl[idx[i + 1]]
                tstar, kind = 1 / (b0 + (b1 - b0) * d[i] / (d[i] - d[i + 1])), "crossing"
            else:
                tstar, kind = T_end, "spinodal"
    res.update(delta=[float(x) if np.isfinite(x) else None for x in delta], w_ord=w.tolist(), T_ord_end=float(T_end),
               tstar=float(tstar), tstar_kind=kind, eq=eq, band=band, hot_q_low=hot_q_low,
               gs_zero_flips=o["gs_zero_flips"], m_gs=o["m_gs"], aligned=bool(aligned), degenerate=bool(degenerate),
               p_aligned=(w * aligned).tolist())
    return res


R = {k: a for k in sorted(ti) if (a := analyse(k)) is not None}
R85 = {k: a for k in R if (a := analyse(k, 0.85)) is not None}
say(f"== TI + PT equilibrium: {len(R)} realisations with ord, high and hot-PT rows ==")
SUM = {}
for cfg in sorted({k[0] for k in R}):
    for L in sorted({k[1] for k in R if k[0] == cfg}):
        ks = [k for k in R if k[:2] == (cfg, L)]
        A = [R[k] for k in ks]
        lad = np.array(A[0]["T"])
        modes = {m: sum(a["mode"] == m for a in A) for m in ("TI", "PT")}
        am = np.array([a["eq"]["am"] for a in A])
        am_lo = np.array([a["band"]["am"][0] for a in A]).mean(0)
        am_hi = np.array([a["band"]["am"][1] for a in A]).mean(0)
        w = np.array([a["p_aligned"] for a in A])
        # mode-independent order indicator: equilibrium <|m|> >= M_IND (the signed overlap q is not used: small, weakly
        # disordered systems flip as a whole, which averages q to ~0 while the layer stays ordered)
        qe = am
        f_ord = (qe >= M_IND).mean(0)
        tq, cens = [], 0
        for a, qq in zip(A, qe):
            if not a["aligned"]:
                tq.append(0.0)
            elif qq[0] < M_IND:  # below the ladder: the TI extrapolation if there is one, else censored at T_min
                cens += 1
                tq.append(a["tstar"] if a["mode"] == "TI" and np.isfinite(a["tstar"]) and a["tstar"] < lad[0]
                          else lad[0] - 1e-6)
            else:
                c = np.nonzero((qq[:-1] >= M_IND) & (qq[1:] < M_IND))[0]
                if c.size:
                    i = c[0]
                    tq.append(float(lad[i] + (qq[i] - M_IND) * (lad[i + 1] - lad[i]) / (qq[i] - qq[i + 1])))
                else:
                    tq.append(np.inf)  # still ordered at the top of the ladder
        tq = np.array(tq)
        n_broken = sum(not a["aligned"] for a in A)
        n_deg = sum(a["degenerate"] for a in A)
        ts = np.array([a["tstar"] for a in A if a["mode"] == "TI" and a["aligned"] and np.isfinite(a["tstar"])])
        kinds = {kd: sum(a["tstar_kind"] == kd for a in A) for kd in ("crossing", "spinodal", "extrapolated",
                                                                         "below_window", "broken_GS")}
        d0 = np.array([a["delta"][0] for a in A if a["mode"] == "TI" and a["delta"][0] is not None])
        ts85 = np.array([R85[k]["tstar"] for k in ks if R85[k]["mode"] == "TI" and R85[k]["aligned"]
                         and np.isfinite(R85[k]["tstar"])])
        # check 1: spontaneous decays of the plain cold runs
        viol, ndec = 0, 0
        for k, a in zip(ks, A):
            p = plain.get(k)
            if p is None:
                continue
            for t, qv in zip(p["T"], p["q"]):
                if qv < 0.5:
                    i = np.nonzero(np.isclose(lad, t))[0]
                    if i.size and a["delta"][i[0]] is not None:
                        ndec += 1
                        viol += a["delta"][i[0]] > 3
        # check 2: PT certificate (hot vs cold PT) above the ordered branch's spinodal, where both must converge
        zc = []
        for k, a in zip(ks, A):
            c, h = pt[k].get("cold"), pt[k].get("hot")
            if c is not None:
                zc.append([(c["am"][i] - h["am"][i]) if lad[i] > a["T_ord_end"] + 0.05 else np.nan
                           for i in range(lad.size)])
        zc = np.array(zc) if zc else np.full((1, lad.size), np.nan)
        n_pairs = int(np.isfinite(zc).sum())
        n_dis = int(np.sum(np.abs(np.nan_to_num(zc)) > 0.05))
        SUM[f"{cfg}|{L}"] = dict(T=lad.tolist(), n=len(A), modes=modes, am=am.mean(0).tolist(),
                                 am_se=(am.std(0, ddof=1) / np.sqrt(len(A))).tolist(), am_lo=am_lo.tolist(),
                                 am_hi=am_hi.tolist(), P_aligned=w.mean(0).tolist(), n_broken_gs=n_broken,
                                 n_degenerate_gs=n_deg, f_ord=f_ord.tolist(), tstar_m=[float(x) for x in tq],
                                 tstar_m_below_ladder=cens,
                                 tstar=ts.tolist(), tstar_kinds=kinds, delta_Tmin=d0.tolist(), decay_checks=ndec, decay_violations=int(viol),
                                 pt_cert_disagree=[n_dis, n_pairs])
        qs = np.percentile(ts, [25, 50, 75]) if ts.size else [np.nan] * 3
        say(f"  {cfg:24s} L={L:3d} n={len(A):3d} modes {modes}; broken at T = 0: {n_broken} ({n_deg} degenerate); "
            f"T* of aligned TI realisations: median {qs[1]:.3f} (IQR {qs[0]:.3f}-{qs[2]:.3f}; "
            f"Q_ORD 0.85: {np.median(ts85) if ts85.size else np.nan:.3f})  kinds {kinds}")
        say(f"  {'':24s}         Delta at T_min: median {np.median(d0) if d0.size else np.nan:.1f}, "
            f"> 0 in {int(np.sum(d0 > 0))}/{d0.size}; decay check: {viol} violations of {ndec}; PT hot/cold "
            f"certificate above the spinodal: {n_dis}/{n_pairs} (realisation, T) pairs differ by > 0.05 in <|m|>")
        say(f"  {'':24s}         T*_m (equilibrium <|m|> drops through {M_IND}): median {np.median(tq):.3f} "
            f"(IQR {np.percentile(tq, 25):.3f}-{np.percentile(tq, 75):.3f}); {cens} aligned realisations below the "
            f"ladder (TI extrapolation used where available), {int(np.sum(tq == 0))} broken at T = 0")
        sel = sorted({int(np.argmin(np.abs(lad - t))) for t in (lad[0], 1.6, 1.7, 1.8, 2.0)
                      if lad[0] - 1e-9 <= t <= lad[-1] + 1e-9})
        say(f"  {'':24s}         <|m|>_eq " + "  ".join(f"T{lad[i]:.2f}: {am.mean(0)[i]:.3f}±{am.std(0, ddof=1)[i] / np.sqrt(len(A)):.3f}"
                                                   f" [band {am_lo[i]:.3f}-{am_hi[i]:.3f}] (f_ord {f_ord[i]:.2f})" for i in sel))
json.dump(dict(per_config=SUM, per_realisation={"|".join(map(str, k)): {kk: v for kk, v in a.items()} for k, a in R.items()}),
          open(os.path.join(OUT, "ti_summary.json"), "w"))
open(os.path.join(OUT, "ti_report.txt"), "w").write("\n".join(REPORT) + "\n")

# ---- figure
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, GREY, MUTED = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})
cfgs = sorted({k.split("|")[0] for k in SUM})
if cfgs:
    fig, ax = plt.subplots(2, len(cfgs), figsize=(3.6 * len(cfgs), 6.4), squeeze=False)
    for j, cfg in enumerate(cfgs):
        for L, col in ((32, BLUE), (64, ORANGE), (128, AQUA)):
            s = SUM.get(f"{cfg}|{L}")
            if s is None:
                continue
            T = np.array(s["T"])
            ax[0, j].errorbar(T, s["am"], s["am_se"], fmt="-o", ms=2.5, lw=1.1, color=col, label=f"L = {L}")
            ks = [k for k in R if k[:2] == (cfg, L)]
            hot = np.mean([pt[k]["hot"]["am"] for k in ks], 0)
            cold = [plain[k]["am"] for k in ks if k in plain]
            ax[0, j].plot(T, hot, ":", color=col, lw=1)
            if cold:
                pc = plain[ks[0]]
                ax[0, j].plot(pc["T"], np.mean(cold, 0), "--", color=col, lw=0.8)
            ax[1, j].plot(T, s["f_ord"], "-", color=col, lw=1.3, label=f"L = {L}")
            if np.any(np.array(s["am_hi"]) - np.array(s["am_lo"]) > 1e-4):
                ax[0, j].fill_between(T, s["am_lo"], s["am_hi"], color=col, alpha=0.15, lw=0)
        D_ = cfg.split("_D")[-1]
        ttl = ("kink lines ℓ = 20" if "lines" in cfg else "point fields") + f", $\\Delta_{{\\rm eff}}$ = {D_}"
        ax[0, j].set_title(ttl + ("" if cfg.startswith("weak") else ", p = 1"), fontsize=8.5)
        ax[0, j].set_ylim(0, 1.02)
        ax[1, j].set_ylim(-0.02, 1.02)
        ax[1, j].set_xlabel("$k_BT/J$")
    ax[0, 0].set_ylabel("equilibrium $\\langle|m|\\rangle$")
    ax[1, 0].set_ylabel("fraction ordered ($\\langle|m|\\rangle_{\\rm eq} \\geq$ 0.8)")
    ax[0, 0].legend(fontsize=7.5, loc="lower left")
    fig.text(0.01, 0.005, "Solid: equilibrium from TI + PT. Dotted: hot-start PT (stripe branch). Dashed: plain cold start "
             "(stage2.py, 10⁵ sweeps).", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    FIGN = os.environ.get("TI_FIG", "stage2_ti_lines.png")
    fig.savefig(os.path.join(ROOT, "figures", FIGN), dpi=200)
    print("figure: figures/" + FIGN)
