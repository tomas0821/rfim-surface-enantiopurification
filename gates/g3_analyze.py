"""Analyse gate G3 (results/g3.jsonl) -> results/g3_summary.json, results/g3_analyze.txt, figures/gate_g3_equilibration.png.

Gate criteria (plan §4), evaluated at T = 1.0 and 1.5:
  (i)   hot and cold starts agree: paired disorder-averaged difference of <|m|> and <E> over the last log-bin is within
        3 standard errors (realisation-to-realisation scatter of the paired difference);
  (ii)  no realisation disagrees: none has |<|m|>_hot - <|m|>_cold| > 0.05 at more than 4 sigma (sigma from tau_int,
        a lower bound when tau is comparable to the bin, so this test is lenient);
  (iii) the last three log-bins agree for both starts (no drift beyond 3 standard errors);
  (iv)  the T -> 0 extrapolation of cold-start <|m|> matches the exact ground-state |m| (reported, not a pass/fail on its own).
"""
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures", "gate_g3_equilibration.png")

rows = [json.loads(line) for line in open(os.path.join(RES, "g3.jsonl")) if line.strip()]
by = defaultdict(dict)
for r in rows:
    by[(r["r"], r["T"])][r["start"]] = r
pairs = {k: v for k, v in by.items() if "hot" in v and "cold" in v}
Ts = sorted({k[1] for k in pairs})
txt, out = [], {"T": {}}


def p(s=""):
    print(s)
    txt.append(s)


def mse(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(x.size)


p(f"G3: L = 64, Delta = 0.65, {len({k[0] for k in pairs})} realisations, {len(pairs)} hot/cold pairs")
gs_m = np.array([abs(v["cold"]["m_gs"]) for k, v in pairs.items() if k[1] == Ts[0]])
gs_dev = max(abs(v["cold"]["E_gs"] - v["cold"]["E_gs_cut"]) for v in pairs.values())
p(f"exact ground states: <|m_gs|> = {gs_m.mean():.5f} (min {gs_m.min():.4f}); |E(real fields) - E(discretised cut)| <= "
  f"{gs_dev:.1e} per site (field rounding; the solver asserts energy = cut exactly in integers)")
verdict = {}
for T in Ts:
    P = [v for k, v in pairs.items() if k[1] == T]
    d = {}
    for q in ("am", "E"):
        hot = np.array([[v["hot"][f"{q}_b{b}"] for b in range(3)] for v in P])
        cold = np.array([[v["cold"][f"{q}_b{b}"] for b in range(3)] for v in P])
        diff = hot[:, 2] - cold[:, 2]
        dm, de = mse(diff)
        drift = {s: [mse(a[:, 2] - a[:, b]) for b in (0, 1)] for s, a in (("hot", hot), ("cold", cold))}
        d[q] = dict(hot=[mse(hot[:, b]) for b in range(3)], cold=[mse(cold[:, b]) for b in range(3)], diff=(dm, de),
                    drift=drift, per_real=diff.tolist())
    sig = [abs(v["hot"]["am_b2"] - v["cold"]["am_b2"]) / np.hypot(v["hot"]["am_err_b2"], v["cold"]["am_err_b2"]) for v in P]
    trapped = [i for i, x in enumerate(d["am"]["per_real"]) if abs(x) > 0.05 and sig[i] > 4]
    agree = all(abs(d[q]["diff"][0]) <= 3 * d[q]["diff"][1] + 1e-12 for q in ("am", "E"))
    nodrift = all(abs(m) <= 3 * e + 1e-12 for q in ("am", "E") for s in ("hot", "cold") for m, e in d[q]["drift"][s])
    ok = agree and not trapped and nodrift
    verdict[T] = ok
    p(f"\nT = {T}:")
    for q, lab in (("am", "<|m|>"), ("E", "<E>")):
        h, c = d[q]["hot"][2], d[q]["cold"][2]
        p(f"  {lab:6s} last bin: hot {h[0]:.5f}±{h[1]:.5f}  cold {c[0]:.5f}±{c[1]:.5f}  paired diff {d[q]['diff'][0]:+.5f}±{d[q]['diff'][1]:.5f}")
        for s in ("hot", "cold"):
            dr = d[q]["drift"][s]
            p(f"         drift ({s}): bin2-bin0 {dr[0][0]:+.5f}±{dr[0][1]:.5f}, bin2-bin1 {dr[1][0]:+.5f}±{dr[1][1]:.5f}")
    taus = [v[s]["am_tau_b2"] for v in P for s in ("hot", "cold")]
    p(f"  tau_int(|m|) in last bin: median {np.median(taus):.0f} sweeps, max {np.max(taus):.0f}")
    p(f"  disagreeing realisations (|d<|m|>| > 0.05 and > 4 sigma_tau): {len(trapped)} of {len(P)}")
    p(f"  GATE at T = {T}: {'PASS' if ok else 'FAIL'}  (agree={agree}, no drift={nodrift}, trapped={len(trapped)})"
      + ("" if T in (1.0, 1.5) else "   [extrapolation point; not a gate temperature]"))
    out["T"][str(T)] = dict(am_hot=d["am"]["hot"][2], am_cold=d["am"]["cold"][2], E_hot=d["E"]["hot"][2],
                            E_cold=d["E"]["cold"][2], diff_am=d["am"]["diff"], diff_E=d["E"]["diff"],
                            trapped=trapped, agree=agree, nodrift=nodrift, gate=ok,
                            tau_median=float(np.median(taus)), tau_max=float(np.max(taus)))

# T -> 0 extrapolation of cold-start <|m|>
cold = np.array([out["T"][str(T)]["am_cold"][0] for T in Ts])
lowT = [i for i, T in enumerate(Ts) if T <= 0.75]
if len(lowT) >= 2:
    c1 = np.polyfit(np.array(Ts)[lowT], cold[lowT], 1)
    c2 = np.polyfit(Ts, cold, 2)
    p(f"\nT -> 0 (cold starts; near-trivially met, since a cold start below T = 1 never leaves the ground state): linear (T <= 0.75) {np.polyval(c1, 0):.5f}, quadratic (all T) {np.polyval(c2, 0):.5f}, "
      f"exact <|m_gs|> = {gs_m.mean():.5f} ± {gs_m.std(ddof=1) / np.sqrt(gs_m.size):.5f}")
    out["extrap"] = dict(linear=float(np.polyval(c1, 0)), quadratic=float(np.polyval(c2, 0)), exact=float(gs_m.mean()))
out["gate"] = {str(T): verdict[T] for T in Ts if T in (1.0, 1.5)}
p(f"\nG3 verdict: " + ", ".join(f"T = {T}: {'PASS' if verdict[T] else 'FAIL'}" for T in Ts if T in (1.0, 1.5)))
json.dump(out, open(os.path.join(RES, "g3_summary.json"), "w"), indent=1)
open(os.path.join(RES, "g3_analyze.txt"), "w").write("\n".join(txt) + "\n")

# --- figure --------------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S1, S2, GREY, INK = "#257de0", "#f47230", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
a = ax[0]
for T, ls in ((1.0, "-"), (1.5, "--")):
    P = [v for k, v in pairs.items() if k[1] == T]
    t = np.array(P[0]["hot"]["trace_t"])
    for s, col in (("hot", S2), ("cold", S1)):
        y = np.mean([v[s]["trace_am"] for v in P], 0)
        a.plot(t, y, ls, color=col, lw=1.4, label=f"{s}, T = {T}")
for lo, hi in ((12500, 25000), (25000, 50000), (50000, 100000)):
    a.axvspan(lo, hi, color=GREY, alpha=0.08 if lo != 50000 else 0.16, lw=0)
a.set(xscale="log", xlabel="sweeps", ylabel=r"disorder-averaged $|m|$", title="(a) Hot vs cold (exact GS) start, L = 64")
a.legend(loc="lower right", fontsize=8)
b = ax[1]
for T, mk, col in ((1.0, "o", S1), (1.5, "s", S2)):
    P = [v for k, v in pairs.items() if k[1] == T]
    b.plot([v["cold"]["am_b2"] for v in P], [v["hot"]["am_b2"] for v in P], mk, ms=6, mfc="none", mec=col, label=f"T = {T}")
lim = b.get_xlim()[0], 1.0
b.plot(lim, lim, color=GREY, lw=0.8, ls="--")
b.set(xlabel=r"cold start $\langle|m|\rangle$, last bin", ylabel=r"hot start $\langle|m|\rangle$, last bin",
      title="(b) Per realisation, 50k–100k sweeps")
b.legend(loc="upper left")
c = ax[2]
for s, col, mk in (("cold", S1, "o"), ("hot", S2, "s")):
    c.errorbar(Ts, [out["T"][str(T)][f"am_{s}"][0] for T in Ts], [out["T"][str(T)][f"am_{s}"][1] for T in Ts],
               fmt=mk + "-", ms=5, lw=1, color=col, label=f"{s} start")
c.errorbar([0], [gs_m.mean()], [gs_m.std(ddof=1) / np.sqrt(gs_m.size)], fmt="D", ms=7, color=INK, label="exact ground state")
if "extrap" in out:
    tt = np.linspace(0, 0.75, 20)
    c.plot(tt, np.polyval(c1, tt), ":", color=S1, lw=1)
c.set(xlabel="$k_BT/J$", ylabel=r"$\langle|m|\rangle$", title=r"(c) $T\to 0$ against the exact $|m_{GS}|$")
c.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=200)
print("figure:", FIG)
