"""Analyse gate G2 (results/g2.jsonl) -> results/g2_summary.json, results/g2_analyze.txt, figures/gate_g2_clean_baseline.png."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from mc_square import TC_EXACT, onsager_energy, onsager_m0  # noqa: E402

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures", "gate_g2_clean_baseline.png")
RT_460 = 8.314462618e-3 * 460.0  # kJ/mol

# Entropy 24, 565 (2022) Fig. 2A, from the PDF's vector markers: experiment (black squares) and their 100x100 MC (red circles)
EXPT = np.array([[-0.3558, -0.8997], [-0.1625, -0.7069], [0.0519, 0.4132], [0.1386, 0.5799], [0.2191, 0.7598],
                 [0.3447, 0.8832], [0.6237, 0.8852], [0.6320, 0.9176]])
PAPER_MC = np.array([[-0.3558, -0.9105], [-0.1622, -0.8056], [0.0522, 0.4756], [0.1386, 0.7895], [0.2194, 0.8492],
                     [0.3450, 0.9238], [0.6237, 0.9687], [0.6320, 0.9727]])

rows = [json.loads(line) for line in open(os.path.join(RES, "g2.jsonl")) if line.strip()]
out, txt = {}, []


def p(s=""):
    print(s)
    txt.append(s)


def group(part, keys, val):
    g = defaultdict(list)
    for r in rows:
        if r["part"] == part:
            g[tuple(r[k] for k in keys)].append(val(r))
    return {k: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan, len(v)) for k, v in g.items()}


# --- (a) Onsager ---------------------------------------------------------------------------------------------------
p("(a) L = 128, cold start: <|m|> and E per spin vs Onsager")
am = group("onsager", ["T"], lambda r: r["am"])
en = group("onsager", ["T"], lambda r: r["E"])
ons = []
for (T,), (m, dm, n) in sorted(am.items()):
    e, de, _ = en[(T,)]
    m0, u0 = float(onsager_m0(T)), float(onsager_energy(T))
    ons.append(dict(T=T, am=m, am_err=dm, m0=m0, E=e, E_err=de, u0=u0, n=n))
    p(f"  T={T:5.2f}  <|m|>={m:.5f}±{dm:.5f}  m0={m0:.5f}  diff={m - m0:+.5f}   E={e:.5f}±{de:.5f}  u={u0:.5f}  diff={e - u0:+.5f}")
out["onsager"] = ons

# --- (b) Binder crossings --------------------------------------------------------------------------------------------
p("\n(b) Binder cumulant U4 = 1 - <m^4>/(3<m^2>^2), hot start")
seeds = defaultdict(dict)
for r in rows:
    if r["part"] == "binder":
        seeds[(r["L"], r["T"])][r["seed"]] = 1 - r["m4"] / (3 * r["m2"] ** 2)
Ls = sorted({k[0] for k in seeds})
Ts = sorted({k[1] for k in seeds})
U = {L: np.array([[seeds[(L, T)].get(s, np.nan) for s in range(6)] for T in Ts]) for L in Ls}
binder = {L: dict(T=Ts, U=np.nanmean(U[L], 1).tolist(),
                  err=(np.nanstd(U[L], 1, ddof=1) / np.sqrt(np.sum(~np.isnan(U[L]), 1))).tolist()) for L in Ls}
for L in Ls:
    p(f"  L={L:3d}: " + "  ".join(f"{T:.2f}:{u:.4f}±{e:.4f}" for T, u, e in zip(Ts, binder[L]["U"], binder[L]["err"])))


def crossing(Ua, Ub, Ts):
    """Root of U4(La) - U4(Lb) from a quadratic through the points within 0.03 J of the bracketing pair
    (U4 curves over the full 2.22-2.32 window, so a global straight line biases the root low)."""
    d = np.nanmean(Ua, 1) - np.nanmean(Ub, 1)
    k = np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if k.size == 0:
        return np.nan
    t0 = 0.5 * (Ts[k[0]] + Ts[k[0] + 1])
    sel = np.abs(Ts - t0) <= 0.035
    c = np.polyfit(Ts[sel] - t0, d[sel], 2 if sel.sum() >= 4 else 1)
    r = np.roots(c)
    r = r[np.isreal(r)].real
    return float(t0 + r[np.argmin(np.abs(r))])


rng = np.random.default_rng(0)
cross = {}
for La, Lb in zip(Ls[:-1], Ls[1:]):
    if np.isnan(U[La]).all() or np.isnan(U[Lb]).all():
        continue
    tc = crossing(U[La], U[Lb], np.array(Ts))
    boot = []
    for _ in range(2000):
        ia, ib = rng.integers(0, 6, 6), rng.integers(0, 6, 6)
        boot.append(crossing(U[La][:, ia], U[Lb][:, ib], np.array(Ts)))
    cross[f"{La}-{Lb}"] = (float(tc), float(np.std(boot)))
    p(f"  crossing L={La}/{Lb}: T = {tc:.4f} ± {np.std(boot):.4f}   (exact T_c = {TC_EXACT:.4f})")
out["binder"] = binder
out["binder_crossings"] = cross

# --- (c) ee_s(ee_g) ---------------------------------------------------------------------------------------------------
p("\n(c) ee_s(ee_g) at L = 100 (Entropy 2022 lattice)")
ees = group("ees", ["conv", "L", "T", "eeg"], lambda r: r["m"])


def curve(conv, L, T):
    pts = sorted((k[3], v[0], v[1]) for k, v in ees.items() if k[:3] == (conv, L, T))
    return np.array(pts) if pts else np.zeros((0, 3))


def score(c):
    """chi^2 = sum over the 8 experimental points of (ee_s^expt - ee_s^model)^2, and the RMS deviation."""
    if c.shape[0] == 0:
        return np.nan, np.nan
    d = []
    for g, s in EXPT:
        k = np.argmin(np.abs(c[:, 0] - g))
        if abs(c[k, 0] - g) < 1e-3:
            d.append(s - c[k, 1])
    d = np.array(d)
    return float((d ** 2).sum()), float(np.sqrt((d ** 2).mean())) if d.size == len(EXPT) else np.nan


chi_paper = float(((EXPT[:, 1] - PAPER_MC[:, 1]) ** 2).sum())
p(f"  Their published MC (red circles) vs experiment: chi2 = {chi_paper:.4f}, RMS = {np.sqrt(chi_paper / 8):.4f}")
curves = {}
for conv, T, lab in (("A", 3.31, "A  J=DDE/2, h=T artanh(ee_g)  [project]"), ("C", 3.31, "C  J=DDE/2, h=2T artanh(ee_g)"),
                     ("B", 1.655, "B  J=DDE,   h=2T artanh(ee_g)  [Eq. 4 literal]")):
    c = curve(conv, 100, T)
    chi, rms = score(c)
    dpaper = [float(c[np.argmin(np.abs(c[:, 0] - g)), 1] - s) for g, s in PAPER_MC] if c.shape[0] else []
    rms_paper = float(np.sqrt(np.mean(np.square(dpaper)))) if dpaper else np.nan
    curves[conv] = dict(T=T, eeg=c[:, 0].tolist(), ees=c[:, 1].tolist(), err=c[:, 2].tolist(), chi2_expt=chi,
                        rms_expt=rms, rms_vs_paper_mc=rms_paper)
    p(f"  {lab}: chi2 vs expt = {chi:.4f} (RMS {rms:.4f}); RMS vs their MC = {rms_paper:.4f}")
    for g, s, e in c:
        p(f"      ee_g={g:+.4f}  ee_s={s:+.4f} ± {e:.4f}")
cA128 = curve("A", 128, 3.31)
if cA128.shape[0]:
    cA100 = curve("A", 100, 3.31)
    dif = [abs(s - cA100[np.argmin(np.abs(cA100[:, 0] - g)), 1]) for g, s, _ in cA128]
    p(f"  finite size, convention A: max |ee_s(L=128) - ee_s(L=100)| = {max(dif):.4f}")
    out["fs_max_diff_A"] = float(max(dif))
out["curves"] = curves
out["chi2_paper_mc_vs_expt"] = chi_paper

# --- (d) T/J scan under the project convention --------------------------------------------------------------------
p("\n(d) best T/J under the project convention (A), L = 100")
scan = []
for T in sorted({k[2] for k in ees if k[0] == "A" and k[1] == 100}):
    chi, rms = score(curve("A", 100, T))
    scan.append((T, chi, rms))
    p(f"  T/J={T:.2f}  T/Tc={T / TC_EXACT:.3f}  DDE={2 * RT_460 / T:.3f} kJ/mol  chi2={chi:.4f}  RMS={rms:.4f}")
scan = np.array([s for s in scan if np.isfinite(s[1])])
if scan.shape[0] >= 3:
    k = int(np.argmin(scan[:, 1]))
    lo, hi = max(0, k - 2), min(scan.shape[0], k + 3)
    c = np.polyfit(scan[lo:hi, 0], scan[lo:hi, 1], 2)
    tbest = -c[1] / (2 * c[0]) if c[0] > 0 else scan[k, 0]
    p(f"  best fit: T/J = {tbest:.3f}  (T/Tc = {tbest / TC_EXACT:.3f}, DDE_exch = {2 * RT_460 / tbest:.3f} kJ/mol, "
      f"J = {RT_460 / tbest * 1000 / 96.485:.2f} meV), chi2_min ~ {np.polyval(c, tbest):.4f}; grid minimum at T/J = {scan[k, 0]:.2f}")
    out["scan"] = scan.tolist()
    out["best_TJ"] = float(tbest)
    out["best_DDE"] = float(2 * RT_460 / tbest)

json.dump(out, open(os.path.join(RES, "g2_summary.json"), "w"), indent=1)
open(os.path.join(RES, "g2_analyze.txt"), "w").write("\n".join(txt) + "\n")

# --- figure ----------------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S1, S2, S3, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "axes.labelcolor": INK, "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
fig, ax = plt.subplots(2, 2, figsize=(10, 8))

a = ax[0, 0]
Tf = np.linspace(0.8, 2.269, 300)
a.plot(Tf, onsager_m0(Tf), color=INK, lw=1.5, label="Onsager $m_0(T)$")
o = [r for r in ons if r["T"] < 2.3]
a.errorbar([r["T"] for r in o], [r["am"] for r in o], [r["am_err"] for r in o], fmt="o", ms=5, color=S1, label="MC, L = 128")
a.axvline(TC_EXACT, color=GREY, lw=0.8, ls=":")
a.set(xlabel="$k_BT/J$", ylabel=r"$\langle|m|\rangle$", title="(a) Spontaneous magnetisation", xlim=(0.8, 2.5), ylim=(0, 1.05))
a.legend(loc="lower left")

b = ax[0, 1]
for L, col, mk in zip(Ls, (S1, S2, S3), ("o", "s", "^")):
    b.errorbar(binder[L]["T"], binder[L]["U"], binder[L]["err"], fmt=mk + "-", ms=5, lw=1, color=col, label=f"L = {L}")
b.axvline(TC_EXACT, color=GREY, lw=0.8, ls=":")
b.set(xlabel="$k_BT/J$", ylabel="$U_4$", title="(b) Binder cumulant (dotted: exact $T_c$ = 2.269 J)")
b.text(0.03, 0.05, "crossings: " + ", ".join(f"{k} at {v[0]:.4f}" for k, v in cross.items()), transform=b.transAxes,
       fontsize=8, color="#444444")
b.legend(loc="upper right")

c = ax[1, 0]
xx = np.linspace(-1, 1, 3)
c.plot(xx, xx, color=GREY, lw=0.8, ls="--")
c.plot(EXPT[:, 0], EXPT[:, 1], "s", ms=7, color=INK, label="Experiment (Entropy 2022 Fig. 2A)")
c.plot(PAPER_MC[:, 0], PAPER_MC[:, 1], "o", ms=7, mfc="none", mec=GREY, mew=1.2, label="Their MC (100×100)")
for conv, col, mk, lab in (("A", S1, "D", "A: project convention, $k_BT/J$ = 3.31"), ("C", S2, "v", "C: $h = 2k_BT$ artanh, $k_BT/J$ = 3.31"),
                           ("B", S3, "^", "B: Eq. 4 literal, $k_BT/J$ = 1.66")):
    cv = curves.get(conv)
    if cv and cv["eeg"]:
        keep = [i for i, g in enumerate(cv["eeg"]) if not (conv == "B" and g == 0.0)]  # B is below T_c: h = 0 has no sign
        c.errorbar([cv["eeg"][i] for i in keep], [cv["ees"][i] for i in keep], [cv["err"][i] for i in keep],
                   fmt=mk + "-", ms=5, lw=1, color=col, label=lab)
if "best_TJ" in out:
    tb = min({k[2] for k in ees if k[0] == "A" and k[1] == 100}, key=lambda t: abs(t - out["best_TJ"]))
    cb = curve("A", 100, tb)
    if abs(tb - 3.31) > 1e-9:
        c.plot(cb[:, 0], cb[:, 1], "--", lw=1.2, color=S1, label=f"A at best grid $k_BT/J$ = {tb:.2f}")
c.set(xlabel="$ee_g$", ylabel="$ee_s$", title="(c) Amplification at 460 K, L = 100", xlim=(-0.45, 0.7), ylim=(-1.02, 1.02))
c.legend(loc="lower right", fontsize=7.5)

d = ax[1, 1]
if scan.shape[0]:
    d.plot(scan[:, 0], scan[:, 1], "o-", ms=5, lw=1.2, color=S1)
    d.axvline(3.31, color=GREY, lw=0.8, ls="--")
    d.text(3.30, d.get_ylim()[1] * 0.80, "Dutta & Gellman fit\n(DDE = 2.31 kJ/mol) ", color=GREY, fontsize=8, va="top", ha="right")
    d.axvline(TC_EXACT, color=GREY, lw=0.8, ls=":")
    d.text(TC_EXACT + 0.01, d.get_ylim()[1] * 0.70, "$T_c$", color=GREY, fontsize=8, va="top")
    if "best_TJ" in out:
        d.axvline(out["best_TJ"], color=S1, lw=0.8)
        d.text(out["best_TJ"] - 0.02, d.get_ylim()[1] * 0.55, f"best fit {out['best_TJ']:.2f}\n(DDE = {out['best_DDE']:.2f}) ",
               color=S1, fontsize=8, va="top", ha="right")
    sec = d.secondary_xaxis("top", functions=(lambda t: 2 * RT_460 / np.maximum(t, 1e-3), lambda e: 2 * RT_460 / np.maximum(e, 1e-3)))
    sec.set_xlabel(r"$\Delta\Delta E_{exch}$ (kJ/mol) at 460 K", color="#666666")
d.set(xlabel="$k_BT/J$ at 460 K", ylabel=r"$\chi^2=\sum_i (ee_s^{expt}-ee_s^{MC})^2$", title="(d) Refit under the project convention")
fig.tight_layout()
fig.savefig(FIG, dpi=200)
print("figure:", FIG)
