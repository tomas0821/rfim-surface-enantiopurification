"""Dilution-only T_c(p): our Binder crossings against Zinati, Gori & Codello, arXiv:2603.21303 (2026) [plan §3, C5].

Reference values (their Table 1, k_B = J = 1, same convention as ours: H = -J sum s_i s_j over distinct pairs):
    T_c(1) = 2.269185, T_c(0.9) = 1.901735(1), T_c(0.75) = 1.296417(4), T_c(0.6) = 0.44930(4); p_c = 0.592746.
Their linear-eigenvalue approximation (Eq. 5-6), accurate to ~0.5 % over the whole range:
    lambda_lin(p) = 1 + (lambda_c(1) - 1)(p - p_c)/(1 - p_c), lambda_c(1) = 1 + sqrt(2), T_lin = 1/artanh(1/lambda_lin).
Ours: stage2/analysis/s2_summary.json, 'tc_fine' (hot starts) and 'tc_cold' (ordered starts), crossings of the Binder
cumulant for L = 32/64 (and 16/32), cubic interpolation, bootstrap errors. No universality claim (plan §3).
Writes figures/stage2_tc_validation.png and prints the residuals.
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "figures")
S = json.load(open(os.path.join(HERE, "analysis", "s2_summary.json")))
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, MUTED = "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5})

PC = 0.592746
EXACT = {1.0: (2.269185, 0.0), 0.9: (1.901735, 1e-6), 0.75: (1.296417, 4e-6), 0.6: (0.44930, 4e-5)}
# Converged eigenvalues λ_c (5 significant digits) from ZGC Table 6, converted by λ_c = 1/tanh(1/T_c); reproduces
# their Table 1 at p = 0.9 and 0.75. Used for the "within 1.9 standard errors of the exact values" statement
# (citation check 2026-12-09); the figure still shows Table 1 only.
LAMBDA_T6 = {0.95: 2.24578, 0.9: 2.07386, 0.85: 1.89902, 0.8: 1.72202, 0.75: 1.54388, 0.7: 1.36628}
EXACT_T6 = {1.0: 2.269185, **{p: 1 / np.arctanh(1 / lam) for p, lam in LAMBDA_T6.items()}}


def t_lin(p):
    lam = 1 + np.sqrt(2) * (np.asarray(p, float) - PC) / (1 - PC)
    return 1 / np.arctanh(1 / lam)


def ours(key, pair):
    out = []
    for p, d in S[key].items():
        v = d.get(pair)
        if v and np.isfinite(v[0]):
            out.append((float(p), float(v[0]), float(v[1])))
    return np.array(sorted(out))


fine, cold = ours("tc_fine", "32/64"), ours("tc_cold", "32/64")
fine16, cold16 = ours("tc_fine", "16/32"), ours("tc_cold", "16/32")

print("p      ours (hot, 32/64)      ours (ordered, 32/64)   T_lin (ZGC Eq. 6)   exact (ZGC Tab. 1)")
for p in sorted({*fine[:, 0], *cold[:, 0]}, reverse=True):
    f = fine[fine[:, 0] == p]
    c = cold[cold[:, 0] == p]
    fs = f"{f[0, 1]:.4f} ± {f[0, 2]:.4f}" if len(f) else "-"
    cs = f"{c[0, 1]:.4f} ± {c[0, 2]:.4f}" if len(c) else "-"
    ex = f"{EXACT[p][0]:.6f}" if p in EXACT else "-"
    print(f"{p:.2f}   {fs:22s} {cs:22s}  {t_lin(p):.4f}             {ex}")
for name, arr in (("hot", fine), ("ordered", cold)):
    ref = np.array([EXACT[p][0] if p in EXACT else t_lin(p) for p in arr[:, 0]])
    z = (arr[:, 1] - ref) / arr[:, 2]
    print(f"{name:8s} starts: (ours - reference)/SE = " + ", ".join(f"p {p:.2f}: {x:+.1f}" for p, x in zip(arr[:, 0], z))
          + "   (reference: exact where tabulated, else T_lin)")

for name, arr in (("hot", fine), ("ordered", cold)):
    z = (arr[:, 1] - np.array([EXACT_T6[p] for p in arr[:, 0]])) / arr[:, 2]
    print(f"{name:8s} starts vs exact (ZGC Table 6): " + ", ".join(f"p {p:.2f}: {x:+.2f}" for p, x in zip(arr[:, 0], z)))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=(1.25, 1)))
pp = np.linspace(PC + 1e-4, 1, 400)
a = ax[0]
a.plot(pp, t_lin(pp), color=GREY, lw=1.4, label="Zinati–Gori–Codello, linear form (Eq. 6)")
pe = np.array(sorted(EXACT))
a.plot(pe, [EXACT[p][0] for p in pe], "s", ms=6, mfc="white", color=INK, label="Zinati–Gori–Codello, Table 1")
a.errorbar(fine[:, 0], fine[:, 1], fine[:, 2], fmt="o", color=PAL[0], ms=4.5, label="this work, hot starts (L 32/64)")
a.errorbar(cold[:, 0] + 0.004, cold[:, 1], cold[:, 2], fmt="^", color=PAL[1], ms=4.5,
           label="this work, ordered starts (L 32/64)")
a.axvline(PC, color=MUTED, lw=0.6, ls=":")
a.text(PC + 0.004, 0.1, "$p_c$", color=MUTED, fontsize=8)
a.set_xlim(0.58, 1.01)
a.set_ylim(0, 2.45)
a.set_xlabel("site occupation p")
a.set_ylabel("$k_BT_c/J$")
a.legend(fontsize=7.5, loc="upper left")
a.set_title("site-diluted Ising model, square lattice", fontsize=9)

b = ax[1]
b.axhline(0, color=GREY, lw=1.0)
for arr, arr16, col, mk, lab, dx in ((fine, fine16, PAL[0], "o", "hot starts", 0.0), (cold, cold16, PAL[1], "^", "ordered starts", 0.004)):
    b.errorbar(arr[:, 0] + dx, arr[:, 1] - t_lin(arr[:, 0]), arr[:, 2], fmt=mk, color=col, ms=4.5, label=f"{lab}, L 32/64")
    if len(arr16):
        b.errorbar(arr16[:, 0] + dx + 0.002, arr16[:, 1] - t_lin(arr16[:, 0]), arr16[:, 2], fmt=mk, color=col, ms=4,
                   mfc="white", lw=0.8, label=f"{lab}, L 16/32")
b.plot(pe, [EXACT[p][0] - t_lin(p) for p in pe], "s", ms=6, mfc="white", color=INK, label="exact (Table 1)")
b.set_xlim(0.68, 1.01)
b.set_xlabel("site occupation p")
b.set_ylabel("$T_c - T_c^{\\rm lin}$ (J)")
b.set_title("residual from the linear form", fontsize=9)
b.legend(fontsize=7, loc="lower right", ncol=1)
fig.text(0.01, 0.005, "Binder-cumulant crossings from Stage 2 (cubic interpolation, bootstrap errors). The comparison "
         "validates the simulation; it is not a universality claim.", fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(FIG, "stage2_tc_validation.png"), dpi=200)
print("figure: figures/stage2_tc_validation.png")
