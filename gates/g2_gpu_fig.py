"""Figure for the G2-GPU gate: python3 g2_gpu_fig.py <tag>  (reads results/g2_gpu_raw_<tag>.npz and the CPU references)
-> figures/gate_g2_gpu_<tag>.png
(a) deviation from Onsager's exact <|m|> and E per spin at L = 128, GPU (filled) and CPU G2 (open);
(b) Binder cumulant U4(T) at L = 16, 32, 64 on the GPU, with T_c;
(c) every GPU - CPU comparison as a z-score: clean-lattice moments (a), ee_s(ee_g) at T = 3.31 (c), the G3b protocol on the
    same 24 realisations (d), dilution + fields + H on the same 16 realisations (e). Open markers in (d) and (e): |z| > 4 but
    the difference is below the G3b materiality floor.
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from mc_square import TC_EXACT, onsager_energy, onsager_m0  # noqa: E402

tag = sys.argv[1] if len(sys.argv) > 1 else "rtx3050"
RES = os.path.join(HERE, "results")
raw = np.load(os.path.join(RES, f"g2_gpu_raw_{tag}.npz"))
summ = json.load(open(os.path.join(RES, f"g2_gpu_summary_{tag}.json")))
FIG = os.path.join(HERE, "..", "figures", f"gate_g2_gpu_{tag}.png")
load = lambda n: [json.loads(x) for x in open(os.path.join(RES, n)) if x.strip()]  # noqa: E731
g2, g3b, dil = load("g2.jsonl"), load("g3b.jsonl"), load("g2gpu_cpu_dilution.jsonl")
FLOOR = {"am": 0.002, "q": 0.002, "E": 5e-4, "m": 0.002}


def mse(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(x.size)


Z = defaultdict(list)  # part -> list of (z, floor_pass)
# (a) clean moments vs CPU
cpu = defaultdict(lambda: defaultdict(list))
for r in g2:
    if r["part"] == "onsager":
        cpu[r["T"]]["am"].append(r["am"]), cpu[r["T"]]["E"].append(r["E"])
Ta = raw["a_T"]
devs = []
for i, T in enumerate(Ta):
    for q, arr in (("am", raw["a_am"]), ("E", raw["a_E"])):
        gm, gs = mse(arr[i])
        c = np.array(cpu[float(T)][q])
        Z["(a) L=128 moments"].append(((gm - c.mean()) / np.hypot(gs, c.std(ddof=1) / np.sqrt(c.size)), False))
# (c) ee_s
cpu_c = defaultdict(list)
for r in g2:
    if r["part"] == "ees" and r["conv"] == "A" and r["L"] == 100 and abs(r["T"] - 3.31) < 1e-9:
        cpu_c[r["eeg"]].append(r["m"])
for i, g in enumerate(raw["c_eeg"]):
    gm, gs = mse(raw["c_m"][i])
    c = np.array(cpu_c[float(g)])
    Z["(c) ee_s, T=3.31"].append(((gm - c.mean()) / np.hypot(gs, c.std(ddof=1) / np.sqrt(c.size)), False))
# (d) G3b paired
cpu_d = {(r["r"], r["Delta"], r["T"], r["start"]): r for r in g3b}
keys = [tuple(k.split("|")) for k in raw["d_keys"]]
keys = [(int(a), float(b), float(c), d) for a, b, c, d in keys]
cells = defaultdict(lambda: defaultdict(list))
for i, k in enumerate(keys):
    for q in ("am", "E", "q"):
        cells[k[1:]][q].append(raw[f"d_{q}"][i] - cpu_d[k][f"{q}_b2"])
for cell, qs in cells.items():
    for q, d in qs.items():
        md, sd = mse(d)
        Z["(d) G3b paired"].append((md / sd, abs(md) <= FLOOR[q]))
# (e) dilution paired
CASES, R = ((1.75, 0.0), (2.5, 0.0), (2.5, 0.2)), 16
cpu_e = {(r["r"], r["T"], r["H"]): r for r in dil}
ek = [(r, T, H) for T, H in CASES for r in range(R)]
for T, H in CASES:
    for q in ("m", "am", "E"):
        d = [raw[f"e_{q}"][i] - cpu_e[k][q] for i, k in enumerate(ek) if k[1] == T and k[2] == H]
        md, sd = mse(d)
        Z["(e) dilution paired"].append((md / sd, abs(md) <= FLOOR[q]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
# (a)
a = ax[0]
for q, col, mk, exact, Tsel in (("am", BLUE, "o", onsager_m0, lambda T: T <= 2.0),
                                ("E", ORANGE, "s", onsager_energy, lambda T: T <= 2.0 or T >= 2.5)):
    Ts = [T for T in Ta if Tsel(T)]
    g = [mse(raw[f"a_{q}"][list(Ta).index(T)]) for T in Ts]
    c = [mse(cpu[float(T)][q]) for T in Ts]
    ex = [float(exact(T)) for T in Ts]
    lab = "<|m|> − m₀" if q == "am" else "E − u"
    a.errorbar(np.array(Ts) - 0.012, [x[0] - e for x, e in zip(g, ex)], [x[1] for x in g], fmt=mk, ms=5, color=col,
               lw=1, label=f"{lab}, GPU")
    a.errorbar(np.array(Ts) + 0.012, [x[0] - e for x, e in zip(c, ex)], [x[1] for x in c], fmt=mk, ms=5, mfc="white",
               color=col, lw=1, label=f"{lab}, CPU (G2)")
a.axhline(0, color=GREY, lw=0.8)
a.set(xlabel="$k_BT/J$", ylabel="deviation from Onsager (per spin)", title="(a) Clean lattice, L = 128, cold start")
a.legend(fontsize=7.5, loc="lower left")
# (b)
b = ax[1]
Tb = raw["b_T"]
for L, col, mk in ((16, BLUE, "o"), (32, ORANGE, "s"), (64, GREEN, "^")):
    U = raw[f"b_U{L}"]
    b.errorbar(Tb, np.nanmean(U, 1), np.nanstd(U, 1, ddof=1) / np.sqrt(U.shape[1]), fmt="-" + mk, ms=4.5, lw=1.2,
               color=col, label=f"L = {L}")
b.axvline(TC_EXACT, color=INK, lw=0.8, ls=":")
b.text(TC_EXACT, 0.995, " $T_c$", transform=b.get_xaxis_transform(), va="top", fontsize=8, color=INK)
cr = summ.get("b", {}).get("crossings", {})
b.text(0.03, 0.05, "crossings\n" + "\n".join(f"L {k.replace('-', '/')}: {v[0]:.4f} ± {v[1]:.4f}" for k, v in cr.items()),
       transform=b.transAxes, fontsize=7.5, va="bottom")
b.set(xlabel="$k_BT/J$", ylabel="$U_4$", title="(b) Binder cumulant on the GPU, hot start")
b.legend(fontsize=8, loc="upper right")
# (c)
c = ax[2]
parts = list(Z)
rng = np.random.default_rng(1)
for j, part in enumerate(parts):
    z = np.array([x[0] for x in Z[part]])
    fl = np.array([x[1] for x in Z[part]])
    xj = j + rng.uniform(-0.18, 0.18, z.size)
    strict = (np.abs(z) <= 4) | ~fl
    c.plot(xj[strict], z[strict], "o", ms=4.5, color=BLUE, alpha=0.85)
    c.plot(xj[~strict], z[~strict], "o", ms=4.5, mfc="white", color=BLUE)
c.axhspan(-4, 4, color=GREY, alpha=0.12, lw=0)
c.axhline(0, color=GREY, lw=0.8)
c.set_xticks(range(len(parts)), [p.replace(" ", "\n", 1) for p in parts], fontsize=8)
c.set(ylabel="z = (GPU − CPU) / SE", title="(c) Every GPU − CPU comparison (band: |z| ≤ 4)")
fig.suptitle(f"G2-GPU re-validation on {summ['device']['name']} ({'PASSED' if not summ['fails'] else 'FAILED'})",
             fontsize=10, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FIG, dpi=200)
print("figure:", FIG, {p: f"max|z| {max(abs(x[0]) for x in Z[p]):.2f} (n={len(Z[p])})" for p in parts})
