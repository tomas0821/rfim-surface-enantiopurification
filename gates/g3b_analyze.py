"""Analyse G3b (results/g3b.jsonl) -> results/g3b_summary.json, results/g3b_analyze.txt, figures/gate_g3b_dynamics.png.

Per (Delta, T), the G3 criteria applied to the last log-bin (100k-200k sweeps):
  (i)   hot and cold starts agree in the disorder average of <|m|>, <E> and q_gs (paired difference within 3 SE);
  (ii)  no realisation disagrees: |d<|m|>| or |d q_gs| > 0.05 at more than 4 sigma_tau;
  (iii) no drift between the last two bins (50k-100k vs 100k-200k) beyond 3 SE, for either start.
(i) and (iii) also need the difference to be material: above 0.002 in |m| and q_gs, 5e-4 in E per site (the Stage 2
precision target; with tau ~ 10 sweeps the standard errors become so small that 1e-4 differences would otherwise fail).
G3's failures were 0.1-0.9 in |m|, far above this floor.
q_gs is the overlap with the exact ground state: under a random field it resolves which domains a run sits in, so it
is stricter than |m| once L > L_b (Delta = 1.1 and 1.3 at L = 64).
"""
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "..", "figures", "gate_g3b_dynamics.png")
rows = [json.loads(x) for x in open(os.path.join(RES, "g3b.jsonl")) if x.strip()]
pairs = defaultdict(dict)
for r in rows:
    pairs[(r["Delta"], r["T"], r["r"])][r["start"]] = r
pairs = {k: v for k, v in pairs.items() if len(v) == 2}
Ds = sorted({k[0] for k in pairs})
Ts = sorted({k[1] for k in pairs})
txt, out = [], {}
FLOOR = {"am": 0.002, "q": 0.002, "E": 5e-4}


def p(s=""):
    print(s)
    txt.append(s)


def mse(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else np.nan


p(f"G3b: L = 64, {len(pairs)} complete hot/cold pairs; Delta {Ds}; T {Ts}; last bin 100k-200k sweeps")
for D in Ds:
    for T in Ts:
        P = [v for k, v in pairs.items() if k[0] == D and k[1] == T]
        if len(P) < 2:
            continue
        res = dict(n=len(P))
        agree, nodrift = True, True
        for q in ("am", "E", "q"):
            d = np.array([v["hot"][f"{q}_b2"] - v["cold"][f"{q}_b2"] for v in P])
            m, e = mse(d)
            res[f"d_{q}"] = (m, e)
            agree &= (abs(m) <= 3 * e + 1e-12) or (abs(m) <= FLOOR[q])
            for s in ("hot", "cold"):
                dr = mse([v[s][f"{q}_b2"] - v[s][f"{q}_b1"] for v in P])
                res[f"drift_{q}_{s}"] = dr
                nodrift &= (abs(dr[0]) <= 3 * dr[1] + 1e-12) or (abs(dr[0]) <= FLOOR[q])
        bad = []
        for i, v in enumerate(P):
            for q in ("am", "q"):
                dd = v["hot"][f"{q}_b2"] - v["cold"][f"{q}_b2"]
                sg = np.hypot(v["hot"][f"{q}_err_b2"], v["cold"][f"{q}_err_b2"])
                if abs(dd) > 0.05 and abs(dd) > 4 * sg:
                    bad.append(v["hot"]["r"])
                    break
        taus = [v[s]["am_tau_b2"] for v in P for s in ("hot", "cold")]
        res.update(disagree=sorted(set(bad)), agree=bool(agree), nodrift=bool(nodrift),
                   ok=bool(agree and nodrift and not bad), tau_med=float(np.median(taus)), tau_max=float(np.max(taus)),
                   am_hot=mse([v["hot"]["am_b2"] for v in P]), am_cold=mse([v["cold"]["am_b2"] for v in P]),
                   q_hot=mse([v["hot"]["q_b2"] for v in P]), q_cold=mse([v["cold"]["q_b2"] for v in P]),
                   wall_s=float(np.mean([v[s]["wall_s"] for v in P for s in ("hot", "cold")])))
        out[f"{D}|{T}"] = res
        p(f"Delta = {D:4.2f}, T = {T:4.2f}: {'PASS' if res['ok'] else 'FAIL'}  "
          f"<|m|> hot {res['am_hot'][0]:.3f} cold {res['am_cold'][0]:.3f} (diff {res['d_am'][0]:+.4f}±{res['d_am'][1]:.4f}); "
          f"q_gs hot {res['q_hot'][0]:.3f} cold {res['q_cold'][0]:.3f}; dE {res['d_E'][0]:+.5f}±{res['d_E'][1]:.5f}; "
          f"disagreeing {len(res['disagree'])}/{len(P)}; drift ok {res['nodrift']}; tau med {res['tau_med']:.0f}, "
          f"max {res['tau_max']:.0f} sweeps")
json.dump(out, open(os.path.join(RES, "g3b_summary.json"), "w"), indent=1)
open(os.path.join(RES, "g3b_analyze.txt"), "w").write("\n".join(txt) + "\n")

# --- figure -----------------------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TCOL = {1.5: "#257de0", 1.75: "#f47230", 2.0: "#00b894"}
TMK = {1.5: "o", 1.75: "s", 2.0: "^"}
GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "legend.frameon": False})
fig, ax = plt.subplots(1, len(Ds) + 1, figsize=(4.1 * (len(Ds) + 1), 4))
for j, D in enumerate(Ds):
    a = ax[j]
    for T in Ts:
        P = [v for k, v in pairs.items() if k[0] == D and k[1] == T]
        a.plot([v["cold"]["q_b2"] for v in P], [v["hot"]["q_b2"] for v in P], TMK[T], ms=5.5, mfc="none",
               mec=TCOL[T], mew=1.2, label=f"T = {T}")
    lo = min(a.get_xlim()[0], a.get_ylim()[0])
    a.plot([lo, 1], [lo, 1], color=GREY, lw=0.8, ls="--")
    a.set(xlabel=r"cold start $q_{GS}$", ylabel=r"hot start $q_{GS}$" if j == 0 else None,
          title=f"({'abc'[j]}) Δ = {D}: overlap with the ground state")
    if j == 0:
        a.legend(loc="upper left", fontsize=8)
b = ax[-1]
for D, mk, col, dy in zip(Ds, ("o", "s", "D"), ("#257de0", "#f47230", "#00b894"), (0.0, 0.08, -0.08)):
    xs = [T for T in Ts if f"{D}|{T}" in out]  # small vertical offsets keep coincident zero lines visible
    b.plot(xs, [len(out[f"{D}|{T}"]["disagree"]) + dy for T in xs], "-" + mk, ms=6, lw=1.4, color=col, label=f"Δ = {D}")
b.set(xlabel="$k_BT/J$", ylabel="disagreeing realisations (of 24)", title="(d) Hot vs cold disagreements, 2×10⁵ sweeps",
      xticks=Ts)
b.set_ylim(bottom=-0.5)
b.legend(loc="upper right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG, dpi=200)
print("figure:", FIG)
