"""Compare the G1 breakup data with Seppala & Alava, PRE 63, 066109 (2001), Fig. 2 (arXiv cond-mat/0102098v1, p. 11).

Their points were extracted from the vector markers of the arXiv PDF (frame-calibrated; legend markers dropped).
Writes figures/g1_vs_seppala_alava.png and results/compare_seppala_alava.txt.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SA_GAUSS = [(1.273, 100.0), (1.614, 200.0), (1.760, 299.9), (1.948, 400.1), (2.000, 470.1), (2.248, 799.8)]
SA_BIMOD = [(0.835, 30.0), (1.168, 60.0), (1.466, 100.0), (1.786, 200.1), (1.965, 250.0), (2.014, 300.0),
            (2.092, 350.0), (2.177, 399.9), (2.240, 469.9)]

g1 = json.load(open(os.path.join(HERE, "results", "g1_summary.json")))
ours = sorted((int(L), v["delta_b"], v["err"]) for L, v in g1["sizes"].items())
A, lnC = g1["fits"]["L>=32"]["A"], g1["fits"]["L>=32"]["lnC"]
lines = []
g = np.array(SA_GAUSS)
fa = np.polyfit(g[:, 0], np.log(g[:, 1]), 1)
cfix = np.exp(np.log(g[:, 1]) - A * g[:, 0])
lines.append(f"Seppala-Alava Gaussian, free fit: A = {fa[0]:.3f}, C = {np.exp(fa[1]):.2f}")
lines.append(f"Seppala-Alava Gaussian, C at our A = {A:.3f}: {cfix.mean():.2f} +- {cfix.std(ddof=1):.2f}; "
             f"ours C = {np.exp(lnC):.2f}; ratio of L_b (ours/theirs) = {np.exp(lnC) / cfix.mean():.3f}")
# the same gap as a field shift: their Delta at our L
for u, Lb in SA_GAUSS:
    d_ours = np.sqrt(A / (np.log(Lb) - lnC))
    lines.append(f"  L = {Lb:5.0f}: their Delta = {u ** -0.5:.4f}, ours (fit) = {d_ours:.4f}, ratio {u ** -0.5 / d_ours:.4f}")
print("\n".join(lines))
open(os.path.join(HERE, "results", "compare_seppala_alava.txt"), "w").write("\n".join(lines) + "\n")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S1, S2, GREY, INK = "#257de0", "#f47230", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
fig, ax = plt.subplots(figsize=(6.4, 4.4))
L = np.array([o[0] for o in ours], float)
d = np.array([o[1] for o in ours])
de = np.array([o[2] for o in ours])
ax.errorbar(1 / d ** 2, L, xerr=2 * de / d ** 3, fmt="o", ms=6, color=S1, label="This work (G1), Gaussian, $P_{FM}=1/2$")
u = np.linspace(0.6, 2.4, 50)
ax.plot(u, np.exp(lnC + A * u), "-", color=S1, lw=1.2, label=f"fit L ≥ 32: A = {A:.2f}, C = {np.exp(lnC):.1f}")
ax.plot(g[:, 0], g[:, 1], "s", ms=7, mfc="none", mec=INK, mew=1.2, label="Seppälä & Alava 2001, Gaussian")
ax.plot(u, np.exp(np.log(cfix.mean()) + A * u), "--", color=INK, lw=1, label=f"same A, C = {cfix.mean():.1f}")
b = np.array(SA_BIMOD)
ax.plot(b[:, 0], b[:, 1], "o", ms=6, color=GREY, label="Seppälä & Alava 2001, bimodal")
ax.set(yscale="log", xlabel=r"$(J/\Delta)^2$", ylabel="breakup length $L_b$", xlim=(0.55, 2.4), ylim=(10, 1200),
       title="Breakup length: same slope, prefactor 0.71×")
ax.legend(loc="upper left", fontsize=7.5)
fig.tight_layout()
out = os.path.join(HERE, "..", "figures", "g1_vs_seppala_alava.png")
fig.savefig(out, dpi=200)
print("figure:", out)
