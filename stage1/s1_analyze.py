"""Stage 1 analysis (exact T = 0 ground states, `stage1.py`; HPC jobs 149436/149437).
    python3 s1_analyze.py [results_dir]          (default stage1/results_hpc)
Writes stage1/analysis/s1_summary.json, s1_report.txt and figures/stage1_{breakup,crossover,dilution,amplification,
miscut_steps}.png.

Sections
  1 Breakup at p = 1 [A1]: Delta_b(L) = median Delta* (P_FM = 1/2; Delta* is where the aligned state stops being the
    ground state), bootstrap errors, ln L_b = ln C + A / Delta_b^2 over L >= 128. For Gaussian fields, the drift of the
    fitted A with the smallest size, merging the G1 pilot (L = 16-362) with Stage 1 (128-1024). Configs whose Delta*
    does not move with L break by a local excitation, not by domains (reported as such, no fit).
  2 Line fields: the same per ell; Delta_b in Delta_eff and in h_k units (no Delta_eff collapse assumed).
  3 J < 0 (racemic compound) via the gauge: [10] vs [11]; the [11] gauge identity with J > 0 (per realisation).
  4 Steps: J'/J in {0.5, 0} at W in {8, 32}; J' = 0 decouples the terraces (Delta* = 0), so snapshots are used.
  5 Miscut field h_0: the signed ee_s of the same field patterns with and without h_0 (common random numbers).
  6 Dilution [A6]: per realisation, the first grid Delta_eff where the largest minority domain holds >= 1, 5, 10 % of
    the largest cluster (5 % is the criterion); median over realisations; <|m|> = 0.5 cross-check; fits over L.
    Non-cooperative fractions (isolated, dangling, appendage) [G1-A3].
  7 T = 0 amplification: ground-state m(H) (single-valued) and the Sethna bounds (J > 0); J < 0 metamagnet.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "code"))
from analysis import crossing, fit_breakup  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_hpc")
OUT = os.path.join(HERE, "analysis")
FIG = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
NB = 400
rng = np.random.default_rng(20261207)
REPORT, SUM = [], {}


def say(s=""):
    print(s)
    REPORT.append(s)


def load(name):
    f = os.path.join(RES, f"{name}.jsonl")
    return [json.loads(x) for x in open(f) if x.strip()] if os.path.exists(f) else []


def med_se(v):
    v = np.asarray(v, float)
    return float(np.median(v)), float(np.std([np.median(rng.choice(v, v.size)) for _ in range(NB)], ddof=1))


DATA = {os.path.basename(f)[:-6]: load(os.path.basename(f)[:-6]) for f in sorted(glob.glob(os.path.join(RES, "*.jsonl")))
        if not f.endswith("errors.jsonl")}
say(f"== Stage 1 analysis: {sum(len(v) for v in DATA.values())} realisations in {len(DATA)} configs ({RES}) ==")
err_f = os.path.join(RES, "errors.jsonl")
say(f"errors.jsonl: {sum(1 for _ in open(err_f)) if os.path.exists(err_f) else 0} failed tasks")

# --------------------------------------------------------------------------------------------- 1-4 breakup -----------
say("\n-- 1-4. Breakup Delta_b(L) = median Delta* (P_FM = 1/2); fit ln L_b = ln C + A / Delta_b^2 over L >= 128 --")
BRK = {}
for name, rows in DATA.items():
    if not rows or "deff_star" not in rows[0]:
        continue
    s_eff = rows[0]["s_eff"]
    Ls = sorted({r["L"] for r in rows})
    tab = {}
    for L in Ls:
        d = np.array([r["deff_star"] for r in rows if r["L"] == L])
        m, e = med_se(d)
        tab[L] = dict(n=int(d.size), Delta_b=m, err=e, hk_b=m / s_eff, spread=float(np.percentile(d, 75) - np.percentile(d, 25)),
                      Dstar=d.tolist())
    meds = np.array([tab[L]["Delta_b"] for L in Ls])
    local = bool(np.all(np.array([tab[L]["spread"] for L in Ls]) < 1e-6) or meds.min() <= 0)
    fit = None
    if not local and len(Ls) >= 3:
        fit = fit_breakup(Ls, meds, [tab[L]["err"] for L in Ls], nboot=2000)
    BRK[name] = dict(s_eff=s_eff, sizes=tab, local=local, fit=fit, meta=rows[0]["meta"])
    line = "  ".join(f"L{L}: {tab[L]['Delta_b']:.3f}±{tab[L]['err']:.3f}" for L in Ls)
    hk = rows[0]["meta"].get("hk") is not None
    hks = ("  [h_k: " + " ".join(f"{tab[L]['hk_b']:.2f}" for L in Ls) + "]") if hk else ""
    if local:
        kind = "Delta* = 0 (decoupled terraces)" if meds.max() <= 0 else "local breakup (L-independent Delta*)"
        say(f"  {name:14s} {line}{hks}  -> {kind}")
    else:
        say(f"  {name:14s} {line}{hks}  -> A = {fit['A']:.2f} ± {fit['A_err']:.2f}, C = {fit['C']:.1f} "
            f"(ln C {fit['lnC']:.2f} ± {fit['lnC_err']:.2f})")
for name in [n for n in BRK if n.startswith("jneg") and n.endswith("_10")]:
    for L, t in BRK[name]["sizes"].items():
        vals, cnt = np.unique(np.round(np.array(t["Dstar"]) / BRK[name]["s_eff"], 4), return_counts=True)
        say(f"     {name} L={L}: h_k* values {dict(zip(vals.tolist(), cnt.tolist()))}")

# gauge identity: J < 0 [11] lines vs J > 0 [11] lines, same patterns
a = {(r["L"], r["k"]): r["deff_star"] for r in DATA.get("jneg_l20_11", [])}
b = {(r["L"], r["k"]): r["deff_star"] for r in DATA.get("lines_l20_11", [])}
cm = sorted(set(a) & set(b))
gauge_diff = max(abs(a[k] - b[k]) for k in cm) if cm else np.nan
say(f"  gauge identity [11], l = 20: {len(cm)} paired realisations, max |Delta*(J<0) - Delta*(J>0)| = {gauge_diff:.1e}")
SUM["gauge_identity_11"] = dict(pairs=len(cm), max_diff=float(gauge_diff))

# Gaussian A drift: G1 pilot + Stage 1
g1 = json.load(open(os.path.join(ROOT, "pilot", "results", "g1_summary.json")))["sizes"]
pts = {int(L): (v["delta_b"], v["err"], "G1") for L, v in g1.items()}
for L, t in BRK["gauss"]["sizes"].items():
    pts[L] = (t["Delta_b"], t["err"], "S1")  # Stage 1 replaces G1 where both exist (128, 256: more realisations)
Lall = np.array(sorted(pts))
drift = []
say("  Gaussian point fields: fitted A against the smallest size in the fit (G1 L = 16-362 merged with Stage 1 128-1024;"
    " Stage 1 replaces G1 at 128, 256):")
for Lmin in (16, 32, 64, 96, 128, 181, 256):
    sel = Lall[Lall >= Lmin]
    if sel.size < 3:
        continue
    f = fit_breakup(sel, [pts[L][0] for L in sel], [pts[L][1] for L in sel], nboot=2000)
    drift.append(dict(Lmin=int(Lmin), n_sizes=int(sel.size), **f))
    say(f"     L >= {Lmin:4d} ({sel.size} sizes): A = {f['A']:.3f} ± {f['A_err']:.3f}, C = {f['C']:.2f}")
for L in (128, 256):
    say(f"     overlap L = {L}: Stage 1 {BRK['gauss']['sizes'][L]['Delta_b']:.4f} ± {BRK['gauss']['sizes'][L]['err']:.4f}"
        f" vs G1 {g1[str(L)]['delta_b']:.4f} ± {g1[str(L)]['err']:.4f}")
SUM["gauss_A_drift"] = drift
SUM["breakup"] = {k: {kk: vv for kk, vv in v.items() if kk != "sizes"} | {"sizes": {L: {a_: b_ for a_, b_ in t.items()
                  if a_ != "Dstar"} for L, t in v["sizes"].items()}} for k, v in BRK.items()}

# --------------------------------------------------------------------------------------------- snapshots ------------
say("\n-- Snapshots at the six Delta_eff [A1]: <|m|> and the fraction of realisations with a minority domain >= 5 % --")
SNAP = {}
for name, rows in DATA.items():
    if not rows or "snaps" not in rows[0]:
        continue
    Ls = sorted({r["L"] for r in rows})
    out = {}
    for L in Ls:
        R = [r for r in rows if r["L"] == L]
        Ds = [s["Deff"] if s else None for s in R[0]["snaps"]]
        cols = []
        for j, De in enumerate(Ds):
            S = [r["snaps"][j] for r in R if r["snaps"][j] is not None]
            if not S:
                cols.append(None)
                continue
            am = np.array([s["am"] for s in S])
            m = np.array([s["m"] for s in S])
            bm = np.array([s["big_min_frac"] for s in S])
            cols.append(dict(Deff=Ds[j] if De is not None else R[0]["snaps"][j], n=len(S), am=float(am.mean()),
                             am_se=float(am.std(ddof=1) / np.sqrt(am.size)), m=float(m.mean()),
                             m_se=float(m.std(ddof=1) / np.sqrt(m.size)), frac_pos=float(np.mean(m > 0)),
                             broken5=float(np.mean(bm >= 0.05)), big_min=float(bm.mean())))
        out[L] = cols
    SNAP[name] = out
    Lr = [L for L in Ls]
    say(f"  {name:14s} <|m|>: " + "  ".join(
        f"L{L}[" + " ".join(f"{c['am']:.2f}" if c else "  - " for c in out[L]) + "]" for L in Lr))
SUM["snapshots"] = SNAP

# J' = 0 and miscut
say("\n-- 5. Miscut field h_0 (same Gaussian patterns as 'gauss', so the shift is paired) --")
H0 = {}
for name in ("h0_0.05", "h0_0.1"):
    if name not in DATA:
        continue
    h0 = float(name.split("_")[1])
    rows = DATA[name]
    gz = {(r["L"], r["k"]): r for r in DATA["gauss"]}
    res = {}
    for L in sorted({r["L"] for r in rows}):
        R = [r for r in rows if r["L"] == L and (L, r["k"]) in gz]
        line = []
        for j, De in enumerate(r_["Deff"] for r_ in R[0]["snaps"]):
            m1 = np.array([r["snaps"][j]["m"] for r in R])
            m0 = np.array([gz[(L, r["k"])]["snaps"][j]["m"] for r in R])
            flip = np.mean((np.sign(m0) != np.sign(m1)) & (m0 < 0))
            line.append(dict(Deff=De, m=float(m1.mean()), m_se=float(m1.std(ddof=1) / np.sqrt(m1.size)),
                             m0=float(m0.mean()), frac_pos=float(np.mean(m1 > 0)), frac_pos0=float(np.mean(m0 > 0)),
                             flipped=float(flip), am=float(np.abs(m1).mean()), n=int(m1.size)))
        res[L] = line
        say(f"  h0 = {h0:4.2f} L={L:4d}: <ee_s> " + " ".join(f"{x['Deff']:.2f}:{x['m']:+.3f}" for x in line)
            + " | P(ee_s > 0) " + " ".join(f"{x['frac_pos']:.2f}" for x in line))
    H0[h0] = res
SUM["miscut"] = H0

# --------------------------------------------------------------------------------------------- 6 dilution -----------
say("\n-- 6. Dilution x field [A6]: Delta_b from the domain criterion on the largest cluster --")
DIL = {}
for name, rows in DATA.items():
    if not name.startswith("dil_"):
        continue
    p = rows[0]["meta"]["p"]
    fam = "lines_l20" if "lines" in name else "gauss"
    res = {}
    for L in sorted({r["L"] for r in rows}):
        R = [r for r in rows if r["L"] == L]
        g = np.array(R[0]["grid_Deff"])
        crit = {}
        for thr in (0.01, 0.05, 0.10):
            c = np.array([crossing(g, r["big_min_frac"], thr) for r in R])
            c = np.where(np.isnan(c), g[-1] * 1.5, c)  # never broken on the grid: beyond it (only matters past the median)
            crit[thr] = med_se(c)
        am = np.array([r["am"] for r in R]).mean(0)
        am_half = crossing(g, am, 0.5)
        nc = {k: float(np.mean([r["noncoop"][k] for r in R])) for k in R[0]["noncoop"]}
        res[L] = dict(n=len(R), d1=crit[0.01], d5=crit[0.05], d10=crit[0.10], am_half=float(am_half), noncoop=nc,
                      grid=g.tolist(), am=am.tolist(),
                      broken5=[float(np.mean([r["big_min_frac"][i] >= 0.05 for r in R])) for i in range(g.size)])
    Ls = sorted(res)
    fit = fit_breakup(Ls, [res[L]["d5"][0] for L in Ls], [res[L]["d5"][1] for L in Ls], nboot=2000) if len(Ls) >= 3 else None
    DIL[name] = dict(p=p, family=fam, sizes=res, fit=fit)
    say(f"  {name:18s} " + "  ".join(f"L{L}: {res[L]['d5'][0]:.3f}±{res[L]['d5'][1]:.3f} [1%: {res[L]['d1'][0]:.3f}, "
                                        f"10%: {res[L]['d10'][0]:.3f}; <|m|>=0.5: {res[L]['am_half']:.3f}]" for L in Ls)
        + (f"  -> effective A = {fit['A']:.2f} ± {fit['A_err']:.2f}, C = {fit['C']:.1f} (3 sizes; the p = 1 form need not hold)"
           if fit else ""))
    nc = res[Ls[-1]]["noncoop"]
    say(f"  {'':18s} non-cooperative (L={Ls[-1]}): " + ", ".join(f"{k} {v:.4f}" for k, v in nc.items()))
# p = 1 reference on the same criterion, from the snapshot strengths (coarse: six points)
for fam, src in (("gauss", "gauss"), ("lines_l20", "lines_l20")):
    if src in SNAP:
        line = []
        for L, cols in SNAP[src].items():
            if L > 512:
                continue
            xs = [c["Deff"] for c in cols if c]
            ys = [c["broken5"] for c in cols if c]
            c = crossing(xs, ys, 0.5)
            line.append(f"L{L}: {c:.3f}" if np.isfinite(c) else f"L{L}: outside {xs[0]:.2f}-{xs[-1]:.2f}")
        say(f"  p = 1 reference, {fam}: median-realisation domain(5%) breakup from the six snapshot strengths "
            f"(coarse): " + "  ".join(line))
SUM["dilution"] = DIL

# --------------------------------------------------------------------------------------------- 7 amplification ------
say("\n-- 7. T = 0 amplification: ground-state m(H) (equilibrium, single-valued) and Sethna bounds (J > 0) --")
AMP = {}
for name, rows in DATA.items():
    if not name.startswith("amp_"):
        continue
    res = {}
    for L in sorted({r["L"] for r in rows}):
        R = [r for r in rows if r["L"] == L]
        H = np.array(R[0]["H"])
        m = np.array([r["m_gs"] for r in R])
        d = dict(n=len(R), H=H.tolist(), m=m.mean(0).tolist(), m_se=(m.std(0, ddof=1) / np.sqrt(len(R))).tolist(),
                 H_half=float(crossing(H[H >= 0], m.mean(0)[H >= 0], 0.5)))
        if "m_up" in R[0]:
            Hs = np.array(R[0]["H_sethna"])
            up, dn = np.array([r["m_up"] for r in R]).mean(0), np.array([r["m_down"] for r in R]).mean(0)
            area = np.array([r["loop_area"] for r in R])
            d.update(H_sethna=Hs.tolist(), m_up=up.tolist(), m_down=dn.tolist(), loop_area=float(area.mean()),
                     loop_area_se=float(area.std(ddof=1) / np.sqrt(area.size)),
                     Hc_up=float(crossing(Hs, up, 0.0)), Hc_down=float(-crossing(-Hs[::-1], dn[::-1], 0.0)))
        res[L] = d
    AMP[name] = res
    for L, d in res.items():
        i0 = int(np.argmin(np.abs(np.array(d["H"]) - 0.0)))
        extra = (f"; Sethna loop area {d['loop_area']:.2f} ± {d['loop_area_se']:.2f}, coercive fields "
                 f"{d['Hc_down']:+.2f} / {d['Hc_up']:+.2f}") if "loop_area" in d else ""
        say(f"  {name:22s} L={L:3d} n={d['n']}: m at the first grid field H = {d['H'][i0 + 1]:.2f}: {d['m'][i0 + 1]:+.3f}, "
            f"H where m = 0.5: {d['H_half']:.2f} (grid step {d['H'][1] - d['H'][0]:.2f}){extra}")
say("  NB: the H grid (step 0.1 J) does not resolve the T = 0 rise for J > 0: m is ~1 at the first grid field, as expected"
    " from H ~ Delta / L_b << 0.1 J. A log grid near H = 0 is needed for an ee_s(H) curve at T = 0.")
SUM["amplification"] = AMP

# ----------------------------------------------------------------------------------------- 7b log-grid amplification -
AMPLOG = {}
if any(n.startswith("amplog_") for n in DATA):
    say("\n-- 7b. T = 0 amplification on a log field grid [A12]: m_odd(H) = mean over realisations of (m(H) - m(-H))/2 --")
    for name, rows in DATA.items():
        if not name.startswith("amplog_"):
            continue
        res = {}
        for L in sorted({r["L"] for r in rows}):
            R = [r for r in rows if r["L"] == L]
            H = np.array(R[0]["H"])
            m = np.array([r["m_gs"] for r in R])
            i0 = int(np.argmin(np.abs(H)))
            Hp = H[i0 + 1:]
            mo = (m[:, i0 + 1:] - m[:, i0 - 1::-1]) / 2   # odd part per realisation: cancels the H = 0 imbalance
            mono = bool(np.all(np.diff(m, axis=1) >= -1e-12))
            d = dict(n=len(R), H=Hp.tolist(), m_odd=mo.mean(0).tolist(),
                     m_odd_se=(mo.std(0, ddof=1) / np.sqrt(len(R))).tolist(),
                     am0=float(np.abs(m[:, i0]).mean()), monotone=mono,
                     H10=float(crossing(np.log10(Hp), mo.mean(0), 0.1)), H50=float(crossing(np.log10(Hp), mo.mean(0), 0.5)),
                     H90=float(crossing(np.log10(Hp), mo.mean(0), 0.9)))
            res[L] = d
        AMPLOG[name] = res
        for L, d in res.items():
            Hp, mo = np.array(d["H"]), np.array(d["m_odd"])
            pick = [int(np.argmin(np.abs(Hp - x))) for x in (1e-4, 1e-3, 1e-2, 1e-1)]
            say(f"  {name:24s} L={L:4d} n={d['n']:3d}  <|m|>(0) {d['am0']:.3f}  m_odd at H = "
                + ", ".join(f"{Hp[i]:.0e}: {mo[i]:.3f}" for i in pick)
                + f"  | H at m_odd 0.1/0.5/0.9: " + "/".join(f"{10 ** d[k]:.2g}" if np.isfinite(d[k]) else "-"
                                                          for k in ("H10", "H50", "H90"))
                + ("" if d["monotone"] else "  [NON-MONOTONE m(H) in some realisation]"))
    SUM["amplification_log"] = AMPLOG

json.dump(SUM, open(os.path.join(OUT, "s1_summary.json"), "w"), default=float)
open(os.path.join(OUT, "s1_report.txt"), "w").write("\n".join(REPORT) + "\n")

# --------------------------------------------------------------------------------------------- figures --------------
import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, MUTED = "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5})
LCOL = {128: PAL[0], 256: PAL[1], 512: PAL[2], 1024: PAL[3]}

# Figure 1: breakup of point fields
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
d = BRK["gauss"]
x = np.linspace(0.45, 1.05, 400)
for L, t in d["sizes"].items():
    v = np.sort(t["Dstar"])
    ax[0].plot(x, [np.mean(v > xx) for xx in x], color=LCOL[L], label=f"L = {L}")
ax[0].axhline(0.5, color=GREY, lw=0.8, ls=":")
ax[0].set_xlabel(r"$\Delta_{\rm eff}/J$")
ax[0].set_ylabel(r"$P_{\rm FM}$ (aligned ground state)")
ax[0].set_title("Gaussian point fields", fontsize=9)
ax[0].legend(fontsize=7.5)
for name, col, lab in (("gauss", PAL[0], "Gaussian points"), ("kinks_r0.3", PAL[1], r"point kinks, $\rho$ = 0.3")):
    t = BRK[name]["sizes"]
    Ls = sorted(t)
    ax[1].errorbar([1 / t[L]["Delta_b"] ** 2 for L in Ls], Ls,
                   xerr=[2 * t[L]["err"] / t[L]["Delta_b"] ** 3 for L in Ls], fmt="o", color=col, label=lab, ms=5)
g1x = [1 / g1[k]["delta_b"] ** 2 for k in g1]
ax[1].plot(g1x, [int(k) for k in g1], "s", mfc="none", color=GREY, ms=4, label="pilot run, L = 16–362")
fit = BRK["gauss"]["fit"]
xx = np.linspace(0.6, 4.2, 100)
ax[1].plot(xx, fit["C"] * np.exp(fit["A"] * xx), color=PAL[0], lw=1, label=f"fit L ≥ 128: A = {fit['A']:.2f}")
f32 = [r for r in drift if r["Lmin"] == 32][0]
ax[1].plot(xx, f32["C"] * np.exp(f32["A"] * xx), color=GREY, lw=1, ls="--", label=f"fit L ≥ 32: A = {f32['A']:.2f}")
ax[1].set_yscale("log")
ax[1].set_xlim(0.6, 2.9)
ax[1].set_ylim(10, 2000)
ax[1].set_xlabel(r"$J^2/\Delta_b^2$")
ax[1].set_ylabel(r"$L_b$")
ax[1].set_title(r"breakup law $L_b = C\,e^{A J^2/\Delta^2}$", fontsize=9)
ax[1].legend(fontsize=7, loc="upper left")
ax[2].errorbar([r["Lmin"] for r in drift], [r["A"] for r in drift], [r["A_err"] for r in drift], fmt="o-", color=PAL[0])
ax[2].axhspan(1.9, 2.3, color=GREY, alpha=0.15, lw=0)
ax[2].text(17, 2.27, "Seppälä & Alava 2001: 2.1 ± 0.2", fontsize=7.5, color=MUTED, va="top")
ax[2].set_xscale("log")
ax[2].set_xticks([16, 32, 64, 128, 256])
ax[2].set_xticklabels(["16", "32", "64", "128", "256"])
ax[2].minorticks_off()
ax[2].set_xlabel(r"smallest $L$ in the fit")
ax[2].set_ylabel("fitted $A$")
ax[2].set_title("effective $A$ drifts with the fit window", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "stage1_breakup.png"), dpi=200)
plt.close(fig)

# Figure 2: line fields
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
ells = [n for n in ("lines_l1", "lines_l5", "lines_l10", "lines_l20", "lines_l50") if n in BRK]
for j, name in enumerate(ells):
    t = BRK[name]["sizes"]
    Ls = sorted(t)
    ell = BRK[name]["meta"]["ell"]
    ax[0].errorbar(Ls, [t[L]["Delta_b"] for L in Ls], [t[L]["err"] for L in Ls], fmt="o-", color=PAL[j], label=f"ℓ = {ell}")
    ax[1].errorbar(Ls, [t[L]["hk_b"] for L in Ls], [t[L]["err"] / BRK[name]["s_eff"] for L in Ls], fmt="o-",
                   color=PAL[j], label=f"ℓ = {ell}")
t = BRK["gauss"]["sizes"]
ax[0].plot(sorted(t), [t[L]["Delta_b"] for L in sorted(t)], "s--", color=GREY, mfc="none", label="Gaussian points")
for a_ in ax[:2]:
    a_.set_xscale("log", base=2)
    a_.set_xlabel("L")
ax[0].set_ylabel(r"$\Delta_{\rm eff}$ at breakup")
ax[0].set_title(r"in $\Delta_{\rm eff}$ units (no collapse)", fontsize=9)
ax[1].set_ylabel(r"$h_k/J$ at breakup")
ax[1].axhline(2.0, color=GREY, lw=0.8, ls=":")
ax[1].text(130, 2.05, "$h_k$ = 2J", fontsize=7.5, color=MUTED)
ax[1].set_title(r"kink lines, $\rho$ = 0.1, W = 8: in $h_k$ units", fontsize=9)
ax[0].legend(fontsize=7, ncol=2)
lab = {"lines_l20": "J > 0, [10]", "lines_l20_11": "J > 0, [11]", "jneg_l20_11": "J < 0, [11]", "jneg_l20_10": "J < 0, [10]"}
for j, name in enumerate(("lines_l20", "lines_l20_11", "jneg_l20_10")):
    if name not in BRK:
        continue
    t = BRK[name]["sizes"]
    Ls = sorted(t)
    ax[2].errorbar(Ls, [t[L]["hk_b"] for L in Ls], [t[L]["err"] / BRK[name]["s_eff"] for L in Ls], fmt="o-",
                   color=PAL[j], label=lab[name] + (" (= J < 0, [11] by the gauge)" if name == "lines_l20_11" else ""))
ax[2].legend(fontsize=7, loc="center right")
ax[2].set_xscale("log", base=2)
ax[2].set_xlabel("L")
ax[2].set_ylabel(r"$h_k/J$ at breakup")
ax[2].set_title("ℓ = 20: conglomerate vs racemic compound", fontsize=9)
ax[2].text(140, 2.9, "J < 0, [10]: a local flip at $h_k$ = 3J,\nno domain breakup at any L", fontsize=7.5, color=MUTED,
           va="top")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "stage1_crossover.png"), dpi=200)
plt.close(fig)

# Figure 3: dilution
if DIL:
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for j, fam in enumerate(("gauss", "lines_l20")):
        for i, L in enumerate((128, 256, 512)):
            ps, vs, es = [], [], []
            for name, dd in DIL.items():
                if dd["family"] == fam and L in dd["sizes"]:
                    ps.append(dd["p"])
                    vs.append(dd["sizes"][L]["d5"][0])
                    es.append(dd["sizes"][L]["d5"][1])
            o = np.argsort(ps)
            ax[j].errorbar(np.array(ps)[o], np.array(vs)[o], np.array(es)[o], fmt="o-", color=LCOL[L], label=f"L = {L}")
        ax[j].set_xlabel("occupied fraction p")
        ax[j].set_ylabel(r"$\Delta_{\rm eff}$ at breakup (minority domain ≥ 5 %)")
        ax[j].set_title("Gaussian point fields" if fam == "gauss" else "kink lines ℓ = 20", fontsize=9)
        ax[j].set_yscale("log")
        ax[j].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax[j].yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
    ax[0].legend(fontsize=7.5)
    ps = sorted({dd["p"] for dd in DIL.values()})
    nc = {k: [] for k in ("isolated", "dangling", "appendage")}
    for p in ps:
        dd = [v for v in DIL.values() if v["p"] == p and v["family"] == "gauss"][0]
        Lm = max(dd["sizes"])
        for k in nc:
            nc[k].append(dd["sizes"][Lm]["noncoop"].get(k, np.nan))
    for j, (k, v) in enumerate(nc.items()):
        ax[2].plot(ps, v, "o-", color=PAL[j + 4], label=k)
    ax[2].set_xlabel("occupied fraction p")
    ax[2].set_ylabel("fraction of occupied sites")
    ax[2].set_title("non-cooperative sites", fontsize=9)
    ax[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "stage1_dilution.png"), dpi=200)
    plt.close(fig)

# Figure 4: amplification
if AMP:
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for j, name in enumerate(("amp_gauss_D0.86", "amp_gauss_D1.15", "amp_lines_l20_D0.86")):
        if name not in AMP:
            continue
        d = AMP[name][max(AMP[name])]
        ax[0].plot(d["H"], d["m"], color=PAL[j], label=name.replace("amp_", "").replace("lines_l20", "kink lines ℓ = 20").replace("gauss", "Gaussian points").replace("_D", ", Δ_eff = "))
        if "m_up" in d:
            ax[1].plot(d["H_sethna"], d["m_up"], color=PAL[j], lw=1.2)
            ax[1].plot(d["H_sethna"], d["m_down"], color=PAL[j], lw=1.2, ls="--")
    ax[0].set_xlim(-1.5, 1.5)
    ax[0].set_xlabel("uniform field H/J")
    ax[0].set_ylabel(r"ground-state $m$ (= ee$_s$)")
    ax[0].set_title(f"equilibrium, T = 0, L = {max(AMP['amp_gauss_D0.86'])}", fontsize=9)
    ax[0].legend(fontsize=7)
    ax[1].set_xlim(-4, 4)
    ax[1].set_xlabel("uniform field H/J")
    ax[1].set_ylabel("m")
    ax[1].set_title("Sethna branches (bounds; solid up, dashed down)", fontsize=9)
    for j, name in enumerate(("amp_jneg_l20_10_D0.86", "amp_jneg_l20_11_D0.86")):
        if name in AMP:
            d = AMP[name][max(AMP[name])]
            ax[2].plot(d["H"], d["m"], color=PAL[j], label=("[10] lines" if "_10_" in name else "[11] lines"))
    ax[2].set_xlabel("uniform field H/J")
    ax[2].set_ylabel("m")
    ax[2].set_title("J < 0 (racemic compound), Δ_eff = 0.86", fontsize=9)
    ax[2].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "stage1_amplification.png"), dpi=200)
    plt.close(fig)

# Figure 4b: amplification on the log grid
if AMPLOG:
    names = [n for n in ("amplog_gauss_D0.86", "amplog_gauss_D1.15", "amplog_lines_l20_D0.86", "amplog_dil_p0.8_D0.35")
             if n in AMPLOG]
    ttl = {"amplog_gauss_D0.86": "Gaussian points, Δ_eff = 0.86", "amplog_gauss_D1.15": "Gaussian points, Δ_eff = 1.15",
           "amplog_lines_l20_D0.86": "kink lines ℓ = 20, Δ_eff = 0.86", "amplog_dil_p0.8_D0.35": "p = 0.8, points Δ_eff = 0.35"}
    fig, ax = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.5), sharey=True)
    ax = np.atleast_1d(ax)
    for j, name in enumerate(names):
        a = ax[j]
        for L, d in sorted(AMPLOG[name].items()):
            Hp, mo, se = map(np.array, (d["H"], d["m_odd"], d["m_odd_se"]))
            a.fill_between(Hp, mo - se, mo + se, color=LCOL[L], alpha=0.25, lw=0)
            a.plot(Hp, mo, "-o", ms=2.5, color=LCOL[L], lw=1.2, label=f"L = {L}")
        a.set_xscale("log")
        a.set_ylim(-0.02, 1.02)
        a.set_xlabel("uniform field H/J")
        a.set_title(ttl.get(name, name), fontsize=9)
    ax[0].set_ylabel(r"$m_{\rm odd}(H)$ = ee$_s$ (ground state, T = 0)")
    ax[0].legend(fontsize=7.5, loc="upper left")
    fig.text(0.01, 0.005, "Exact ground states on a log grid (wide-mode max-flow, [A12]); m_odd = ⟨(m(H) − m(−H))/2⟩ over "
             "realisations, bands ± 1 SE. Same disorder as the 0.1 J grid.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(FIG, "stage1_amplification_log.png"), dpi=200)
    plt.close(fig)

# Figure 5: miscut and steps
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.5))
for j, (h0, res) in enumerate(H0.items()):
    for L, line in res.items():
        if L != 256:
            continue
        ax[0].errorbar([x["Deff"] for x in line], [x["m"] for x in line], [x["m_se"] for x in line], fmt="o-",
                       color=PAL[j + 1], label=f"$h_0$ = {h0} J")
        ax[0].plot([x["Deff"] for x in line], [x["m0"] for x in line], "s:", color=GREY, mfc="none", ms=4,
                   label="$h_0$ = 0 (same fields)" if j == 0 else None)
ax[0].set_xlabel(r"$\Delta_{\rm eff}/J$")
ax[0].set_ylabel(r"$\langle$ee$_s\rangle$ (signed), L = 256")
ax[0].set_title("residual miscut field", fontsize=9)
ax[0].legend(fontsize=7.5)
for j, name in enumerate(("gauss", "jp0.5_W32", "jp0.5_W8")):
    if name in BRK:
        t = BRK[name]["sizes"]
        Ls = [L for L in sorted(t) if L <= 512]
        ax[1].errorbar(Ls, [t[L]["Delta_b"] for L in Ls], [t[L]["err"] for L in Ls], fmt="o-", color=PAL[j],
                       label={"gauss": "flat (J' = J)", "jp0.5_W32": "J' = J/2, W = 32", "jp0.5_W8": "J' = J/2, W = 8"}[name])
ax[1].set_xscale("log", base=2)
ax[1].set_xlabel("L")
ax[1].set_ylabel(r"$\Delta_b$")
ax[1].set_title("weakened step bonds (J' = 0: terraces decouple, Δ* = 0)", fontsize=9)
ax[1].legend(fontsize=7.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "stage1_miscut_steps.png"), dpi=200)
plt.close(fig)
print("figures: stage1_breakup, stage1_crossover, stage1_dilution, stage1_amplification, stage1_miscut_steps"
      + (", stage1_amplification_log" if AMPLOG else ""))
