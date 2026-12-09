"""Stage 2 first-pass analysis: python3 s2_analyze.py [results_dir]   (default: stage2/results_hpc)

Writes stage2/analysis/s2_summary.json and s2_report.txt, and three figures:
  figures/stage2_tc_p.png           dilution-only T_c(p) from Binder crossings (hot-start fine grid and ordered starts)
  figures/stage2_finite_T.png       disorder-averaged <|m|>(T) at L = 32/64/128, point vs line fields, p = 1 and 0.8
  figures/stage2_amplification.png  chi = d ee_s/d ee_g at ee_g = 0 versus Delta_eff, and ee_s(ee_g) at k_BT/J = 3.31

Conventions as in stage2.py. Binder crossings: U4 = 1 - [<m^4>]/(3[<m^2>]^2); the crossing of U4(La) and U4(Lb) is the
highest-T sign change of U4(La) - U4(Lb), refined by a cubic through the six nearest grid points (linear interpolation
on the 0.025 grid sits 0.0025 below the exact clean T_c; the cubic recovers it). Errors: bootstrap over realisations.
Equilibration flags (main/weak): a (config, L, T) cell is flagged when the cold-start <|m|> drifts between the windows
(n/4, n/2] and (n/2, n] by more than 3 SE, or when hot and cold starts on the same realisations differ by more than
3 SE and more than 0.01, or when at least 2 (and at least 10 %) of the hot/cold pairs differ by more than 0.05 in <|m|>
(the G3 per-realisation criterion; it matters for the weak set's 5 hot pairs).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "code"))
from mc_square import TC_EXACT, onsager_m0  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_hpc")
OUT = os.path.join(HERE, "analysis")
FIG = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)
load = lambda s: [json.loads(x) for x in open(os.path.join(RES, f"{s}.jsonl")) if x.strip()]  # noqa: E731
rng = np.random.default_rng(20261207)
REPORT = []


def say(s=""):
    print(s)
    REPORT.append(s)


def se(x, axis=0):
    x = np.asarray(x, float)
    return x.std(axis, ddof=1) / np.sqrt(x.shape[axis])


# ---------------------------------------------------------------- T_c(p)
def U4(R):
    m2 = np.mean([r["m2"] for r in R], 0)
    m4 = np.mean([r["m4"] for r in R], 0)
    return 1 - m4 / (3 * m2 ** 2)


def crossing(Ua, Ub, Ts):
    d = Ua - Ub  # > 0 above T_c
    j = np.nonzero((d[:-1] <= 0) & (d[1:] > 0))[0]
    if not j.size:
        return np.nan
    i = j[-1]
    t0 = Ts[i] - d[i] * (Ts[i + 1] - Ts[i]) / (d[i + 1] - d[i])
    sel = np.argsort(np.abs(Ts - t0))[:6]
    r = np.roots(np.polyfit(Ts[sel] - t0, d[sel], 3))
    r = r[np.isreal(r)].real
    r = r[np.abs(r) < 2 * (Ts[1] - Ts[0])]
    return float(t0 + r[np.argmin(np.abs(r))]) if r.size else float(t0)


def tc_table(rows, prefix, ps, start=None, nboot=300):
    out = {}
    for p in ps:
        R = {L: [r for r in rows if r["config"] == f"{prefix}_p{p}" and r["L"] == L and (start is None or r["start"] == start)]
             for L in (16, 32, 64)}
        Ts = np.array(R[16][0]["T"])
        U = {L: U4(R[L]) for L in R}
        e = {"T": Ts.tolist(), "U4": {L: U[L].tolist() for L in U}, "n": len(R[16])}
        for a, b in ((16, 32), (32, 64)):
            n = len(R[a])
            bs = [crossing(U4([R[a][i] for i in rng.integers(0, n, n)]), U4([R[b][i] for i in rng.integers(0, n, n)]), Ts)
                  for _ in range(nboot)]
            e[f"{a}/{b}"] = (crossing(U[a], U[b], Ts), float(np.nanstd(bs)))
        out[p] = e
    return out


say("== Dilution-only T_c(p): Binder crossings (cubic), bootstrap SE ==")
tcf = tc_table(load("tc_fine"), "tcf", (1.0, 0.95, 0.9, 0.85, 0.8, 0.75))
tcc_rows = load("tc_cold")
tcu = tc_table(tcc_rows, "tcu", (0.85, 0.8, 0.75, 0.7), start="up")
for name, tab, note in (("hot starts, fine grid (150 realisations, 1e5 sweeps, 2e5 at L = 64)", tcf, ""),
                        ("ordered starts (100 realisations, 1e5 sweeps, 2e5 at L = 64)", tcu, "")):
    say(f"  {name}")
    for p, e in tab.items():
        say(f"    p = {p:4.2f}: 16/32 {e['16/32'][0]:.4f} ± {e['16/32'][1]:.4f}   32/64 {e['32/64'][0]:.4f} ± {e['32/64'][1]:.4f}")
say(f"  exact clean T_c = {TC_EXACT:.4f}")
# hot bracket for the ordered-start set, at the 32/64 crossing, L = 64
say("  tc_cold hot-start bracket (k < 20), L = 64, <m^2>_hot - <m^2>_up at the grid point nearest the 32/64 crossing:")
for p, e in tcu.items():
    up = {r["k"]: r for r in tcc_rows if r["config"] == f"tcu_p{p}" and r["L"] == 64 and r["start"] == "up"}
    hot = [r for r in tcc_rows if r["config"] == f"tcu_p{p}" and r["L"] == 64 and r["start"] == "hot"]
    i = int(np.argmin(np.abs(np.array(e["T"]) - e["32/64"][0])))
    d = np.array([h["m2"][i] - up[h["k"]]["m2"][i] for h in hot])
    say(f"    p = {p:4.2f}, T = {e['T'][i]:.3f}: {d.mean():+.4f} ± {se(d):.4f}")

# ---------------------------------------------------------------- main / weak
say()
say("== Finite-T domain state (main: Delta_eff 1.1/1.3; weak: 0.5/0.75); cold starts from the exact ground state ==")
FT = {}
for set_ in ("main", "weak"):
    G = defaultdict(list)
    for r in load(set_):
        G[(r["config"], r["L"], r["start"])].append(r)
    for cfg in sorted({k[0] for k in G}):
        for L in (32, 64, 128):
            C = G[(cfg, L, "cold")]
            Ts = np.array(C[0]["T"])
            am = np.array([r["am"] for r in C])
            dr = np.array([np.array(r["am"]) - np.array(r["am_w0"]) for r in C])
            zdr = dr.mean(0) / np.maximum(se(dr), 1e-12)
            flag = np.abs(zdr) > 3
            hc = {}
            Hs = {r["k"]: r for r in G[(cfg, L, "hot")]}
            Cs = {r["k"]: r for r in C}
            if Hs:
                for j, T in enumerate(next(iter(Hs.values()))["T"]):
                    ic = int(np.argmin(np.abs(Ts - T)))
                    d = np.array([Hs[k]["am"][j] - Cs[k]["am"][ic] for k in Hs])
                    s = max(se(d), 1e-12)
                    hc[float(T)] = (float(d.mean()), float(s), int(np.sum(np.abs(d) > 0.05)), int(d.size))
                    nd = int(np.sum(np.abs(d) > 0.05))
                    if (abs(d.mean()) > 3 * s and abs(d.mean()) > 0.01) or (nd >= 2 and nd >= 0.1 * d.size):
                        flag[ic] = True
            m2 = np.mean([r["m2"] for r in C], 0)
            m4 = np.mean([r["m4"] for r in C], 0)
            c0 = C[0]
            FT[(cfg, L)] = dict(set=set_, family=c0["family"], p=c0["p"], Deff=c0["Deff"], L=L, n=len(C), T=Ts.tolist(),
                                am=am.mean(0).tolist(), am_se=se(am).tolist(), q=np.mean([r["q"] for r in C], 0).tolist(),
                                U4=(1 - m4 / (3 * m2 ** 2)).tolist(), drift_z=zdr.tolist(), flag=flag.tolist(),
                                hot_cold=hc, m_gs=float(np.mean(np.abs([r["m_gs"] for r in C]))))
            bad = [f"{t:g}" for t, f in zip(Ts, flag) if f]
            i15, i20 = 0, int(np.argmin(np.abs(Ts - 2.0)))
            hcs = "; ".join(f"T{t:g} {v[0]:+.3f}±{v[1]:.3f} ({v[2]}/{v[3]})" for t, v in hc.items())
            say(f"  {cfg:24s} L={L:3d}  |m_gs| {FT[(cfg, L)]['m_gs']:.3f}  <|m|>(T_min) {am.mean(0)[i15]:.3f}  (2.0) "
                f"{am.mean(0)[i20]:.3f}  (3.31) {am.mean(0)[-1]:.3f} | hot-cold {hcs} | flagged T: {','.join(bad) or '-'}")

# ---------------------------------------------------------------- amplification
say()
say("== Amplification susceptibility chi = N_occ(<m^2> - <m>^2), hot start, H = 0 (50 realisations) ==")
AMP = defaultdict(dict)
G = defaultdict(list)
for r in load("amp"):
    G[(r["family"], r["p"], r["Deff"], r["L"])].append(r)
for k, R in sorted(G.items()):
    c = np.array([r["n_occ"] * (np.array(r["m2"]) - np.array(r["m"]) ** 2) for r in R])
    AMP[k] = dict(T=R[0]["T"], chi=c.mean(0).tolist(), se=se(c).tolist())
Tamp = AMP[("gauss", 1.0, 0.0, 128)]["T"]
for fam in ("gauss", "lines_l20"):
    for p in (1.0, 0.9, 0.8, 0.7):
        Ds = sorted({k[2] for k in AMP if k[0] == fam and k[1] == p})
        if Ds:
            say(f"  {fam:9s} p={p:3.1f} L=128, chi at T=3.31 by Delta_eff: " +
                "  ".join(f"{D:.2f}:{AMP[(fam, p, D, 128)]['chi'][-1]:.2f}" for D in Ds))
say("  L = 64 vs 128 at T = 3.31, largest |difference| / combined SE: " + f"{max(abs(AMP[(f, p, D, 64)]['chi'][-1] - AMP[(f, p, D, 128)]['chi'][-1]) / np.hypot(AMP[(f, p, D, 64)]['se'][-1], AMP[(f, p, D, 128)]['se'][-1]) for (f, p, D, L) in AMP if L == 128):.1f}")

# ---------------------------------------------------------------- ee_s(ee_g)
say()
say("== ee_s(ee_g) at k_BT/J = 3.31, L = 128, Gaussian fields, 20 realisations ==")
EES = {}
G = defaultdict(list)
for r in load("ees"):
    G[(r["p"], r["Deff"])].append(r)
for k, R in sorted(G.items()):
    H = np.array(R[0]["H"])
    eeg = np.tanh(H / 3.31)
    m = np.array([r["m"] for r in R])
    o = np.argsort(eeg)
    EES[k] = dict(eeg=eeg[o].tolist(), ees=m.mean(0)[o].tolist(), se=se(m)[o].tolist())
    say(f"  p={k[0]} Delta_eff={k[1]}: " + " ".join(f"{g:+.3f}->{s:+.3f}" for g, s in zip(EES[k]['eeg'], EES[k]['ees'])))

json.dump(dict(tc_fine={str(p): {k: v for k, v in e.items() if k != "U4"} for p, e in tcf.items()},
               tc_cold={str(p): {k: v for k, v in e.items() if k != "U4"} for p, e in tcu.items()},
               finite_T={f"{c}|{L}": {k: v for k, v in e.items() if k != "hot_cold"} | {"hot_cold": {str(t): v for t, v in e["hot_cold"].items()}}
                         for (c, L), e in FT.items()},
               amp={"|".join(map(str, k)): v for k, v in AMP.items()},
               ees={f"{p}|{D}": v for (p, D), v in EES.items()}),
          open(os.path.join(OUT, "s2_summary.json"), "w"), indent=1)
open(os.path.join(OUT, "s2_report.txt"), "w").write("\n".join(REPORT) + "\n")

# ================================================================ figures
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GREY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})
LCOL = {16: BLUE, 32: BLUE, 64: ORANGE, 128: AQUA}

# ---- figure 1: T_c(p)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
a = ax[0]
for tab, col, mk, dx, lab in ((tcf, BLUE, "o", -0.004, "hot starts, fine grid"), (tcu, ORANGE, "s", 0.004, "ordered starts")):
    ps = np.array(list(tab))
    for pair, filled in (("32/64", True), ("16/32", False)):
        y = np.array([tab[p][pair][0] for p in ps])
        e = np.array([tab[p][pair][1] for p in ps])
        a.errorbar(ps + dx + (0 if filled else 2 * dx), y, e, fmt=mk, ms=5.5 if filled else 4, color=col, lw=1,
                   mfc=col if filled else "white", label=f"{lab}, L {pair}")
a.plot([1.0], [TC_EXACT], marker="*", ms=11, color=INK, ls="none", label="exact clean $T_c$")
a.set(xlabel="occupied-site fraction $p$", ylabel="$k_BT_c/J$", title="(a) Site-diluted Ising $T_c(p)$, Binder crossings")
a.legend(fontsize=7.5, loc="upper left")
b = ax[1]
p0 = 0.8
for L, col, mk in ((16, BLUE, "o"), (32, ORANGE, "s"), (64, AQUA, "^")):
    b.plot(tcf[p0]["T"], tcf[p0]["U4"][L], "-" + mk, ms=4.5, lw=1.2, color=col, label=f"L = {L}, hot starts")
    b.plot(tcu[p0]["T"], tcu[p0]["U4"][L], "--" + mk, ms=4.5, lw=1, color=col, mfc="white", label=f"L = {L}, ordered starts")
for tab, ls in ((tcf, "-"), (tcu, "--")):
    b.axvline(tab[p0]["32/64"][0], color=GREY, lw=0.8, ls=ls)
b.set(xlabel="$k_BT/J$", ylabel="$U_4$", title=f"(b) Binder cumulant at p = {p0}")
b.legend(fontsize=7, loc="lower left", ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "stage2_tc_p.png"), dpi=200)
plt.close(fig)

# ---- figure 2: finite-T <|m|>
_tif = os.path.join(HERE, "analysis", "ti_summary.json")
TIS = json.load(open(_tif))["per_config"] if os.path.exists(_tif) else {}
if TIS:
    say("\nEquilibrium from PT + thermodynamic integration [A10, A11] (stage2/ti_analyze.py) replaces the flagged cells:")
    for key, s in sorted(TIS.items()):
        T_ = np.array(s["T"])
        pick = [int(np.argmin(np.abs(T_ - x))) for x in (T_[0], 1.8, 2.0) if T_[0] - 1e-9 <= x <= T_[-1] + 1e-9]
        say(f"  {key:30s} " + "  ".join(f"T{T_[i]:.2f}: {s['am'][i]:.3f}±{s['am_se'][i]:.3f} (f_ord {s['f_ord'][i]:.2f})"
                                       for i in sorted(set(pick))))
fams = (("gauss", 1.0, "point fields, p = 1"), ("lines_l20", 1.0, "kink lines (ℓ = 20), p = 1"),
        ("gauss", 0.8, "point fields, p = 0.8"), ("lines_l20", 0.8, "kink lines (ℓ = 20), p = 0.8"))
fig, ax = plt.subplots(2, 4, figsize=(15, 7.2), sharex=True, sharey=True)
Tcl = np.linspace(1.5, TC_EXACT, 200)
for i, D in enumerate((1.1, 1.3)):
    for j, (fam, p, ttl) in enumerate(fams):
        a = ax[i, j]
        a.plot(Tcl, [onsager_m0(t) for t in Tcl], color=GREY, lw=1.2, label="clean, $L\\to\\infty$ (Onsager)")
        cfg = f"main_{fam}_p{p}_D{D}"
        for L in (32, 64, 128):
            e = FT[(cfg, L)]
            T, m, s, f = map(np.array, (e["T"], e["am"], e["am_se"], e["flag"]))
            a.plot(T, m, "-", color=LCOL[L], lw=1.2)
            a.errorbar(T[~f], m[~f], s[~f], fmt="o", ms=3.5, color=LCOL[L], lw=1, label=f"L = {L}")
            if f.any():
                a.plot(T[f], m[f], "o", ms=5, mfc="white", color=LCOL[L])
            tis = TIS.get(f"{cfg}|{L}")
            if tis:
                a.plot(tis["T"], tis["am"], "-", color=LCOL[L], lw=3.2, alpha=0.45,
                       label="equilibrium, PT + TI" if L == 128 else None)
        a.set_yscale("log")
        a.set_ylim(0.008, 1.3)
        a.axvline(TC_EXACT, color=INK, lw=0.6, ls=":")
        a.set_title(f"{ttl}, $\\Delta_{{\\rm eff}}$ = {D}", fontsize=9)
        if j == 0:
            a.set_ylabel("disorder-averaged $\\langle|m|\\rangle$")
        if i == 1:
            a.set_xlabel("$k_BT/J$")
ax[0, 0].legend(fontsize=7.5, loc="lower left")
ax[0, 1].legend(fontsize=7.5, loc="lower left")
fig.text(0.01, 0.005, "Cold starts from the exact ground state, 200 realisations, 10⁵ sweeps. Open markers: not equilibrated "
         "(cold start still drifting by > 3 SE between windows, or hot ≠ cold start on the same realisations).\n"
         "Dotted: clean $T_c$. Thick translucent lines: equilibrium from parallel tempering + thermodynamic integration "
         "[A10, A11].",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(os.path.join(FIG, "stage2_finite_T.png"), dpi=200)
plt.close(fig)

# ---- figure 3: amplification
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0))
a = ax[0]
PCOL = {1.0: BLUE, 0.9: ORANGE, 0.8: AQUA, 0.7: YELLOW}
for fam, ls, mk in (("gauss", "-", "o"), ("lines_l20", "--", "s")):
    for p, col in PCOL.items():
        Ds = sorted({k[2] for k in AMP if k[0] == fam and k[1] == p and k[3] == 128})
        if not Ds:
            continue
        y = [AMP[(fam, p, D, 128)]["chi"][-1] for D in Ds]
        e = [AMP[(fam, p, D, 128)]["se"][-1] for D in Ds]
        a.errorbar(Ds, y, e, fmt=ls + mk, ms=4.5, lw=1.2, color=col, mfc=col if fam == "gauss" else "white",
                   label=f"{'points' if fam == 'gauss' else 'kink lines'}, p = {p}")
a.set(xlabel="$\\Delta_{\\rm eff}/J$", ylabel="$\\chi = d\\,ee_s/d\\,ee_g$ at $ee_g = 0$",
      title="(a) Amplification at $k_BT/J$ = 3.31 (460 K), L = 128")
a.set_ylim(0, None)
a.legend(fontsize=7.5, loc="lower left", ncol=2)
b = ax[1]
DCOL = {0.0: BLUE, 0.5: ORANGE, 1.1: AQUA, 1.3: YELLOW}
for (p, D), e in sorted(EES.items()):
    b.errorbar(e["eeg"], e["ees"], e["se"], fmt=("-o" if p == 1.0 else "--s"), ms=4, lw=1.1, color=DCOL[D],
               mfc=DCOL[D] if p == 1.0 else "white", label=f"p = {p}, $\\Delta_{{\\rm eff}}$ = {D}")
g = np.linspace(-0.4, 0.65, 50)
b.plot(g, g, color=GREY, lw=0.8, ls=":", label="no amplification")
b.axhline(0, color=GREY, lw=0.6)
b.axvline(0, color=GREY, lw=0.6)
b.set(xlabel="gas-phase $ee_g$", ylabel="surface $ee_s$", title="(b) $ee_s(ee_g)$ at $k_BT/J$ = 3.31, L = 128")
b.legend(fontsize=7, loc="lower right", ncol=1)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "stage2_amplification.png"), dpi=200)
plt.close(fig)
print("figures written: stage2_tc_p.png, stage2_finite_T.png, stage2_amplification.png")
