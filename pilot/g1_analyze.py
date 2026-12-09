"""Analyse the G1 pilot: Delta_b(L) = median Delta*, fit ln L_b = ln C + A / Delta^2, bootstrap errors,
P_FM(256, Delta) at the plan's G1 strengths, Seppala-Alava anchors, Stage-1 window check, extras."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
rng = np.random.default_rng(1)
NB = 2000

def load(name):
    """Read results/<name>.jsonl (incremental) or results/<name>.json; [] if neither exists."""
    fj = os.path.join(R, name + ".jsonl")
    if os.path.exists(fj):
        return [json.loads(x) for x in open(fj) if x.strip()]
    fn = os.path.join(R, name + ".json")
    return json.load(open(fn)) if os.path.exists(fn) else []


pts = load("g1_point") + load("g1_point_512")
by = {}
for L, k, d, n, t in pts:
    by.setdefault(L, []).append((d, n, t))
Ls = sorted(by)
D = {L: np.array([x[0] for x in by[L]]) for L in Ls}


def fit(Lsel, med):
    x = np.log(np.array(Lsel, float))
    y = 1.0 / np.array([med[L] for L in Lsel]) ** 2
    b, a = np.polyfit(x, y, 1)  # y = a + b x  ->  ln L = (y - a)/b
    A = 1.0 / b
    return A, -a / b  # A, ln C


med = {L: np.median(D[L]) for L in Ls}
boot = {L: np.array([np.median(rng.choice(D[L], D[L].size)) for _ in range(NB)]) for L in Ls}
sig = {L: boot[L].std() for L in Ls}

out = {"sizes": {}, "fits": {}}
print("L     n    Delta_b(L)   +-      mean solves  s/realisation")
for L in Ls:
    ns = np.mean([x[1] for x in by[L]])
    ts = np.mean([x[2] for x in by[L]])
    print(f"{L:4d} {D[L].size:4d}   {med[L]:.4f}    {sig[L]:.4f}    {ns:5.2f}      {ts:7.3f}")
    out["sizes"][L] = dict(n=int(D[L].size), delta_b=med[L], err=sig[L], solves=ns, sec=ts)

for lo in (16, 32, 64):
    Lsel = [L for L in Ls if L >= lo]
    A, lnC = fit(Lsel, med)
    bs = np.array([fit(Lsel, {L: boot[L][i] for L in Lsel}) for i in range(NB)])
    out["fits"][f"L>={lo}"] = dict(A=A, A_err=bs[:, 0].std(), C=np.exp(lnC), lnC=lnC, lnC_err=bs[:, 1].std(),
                                   A_ci=list(np.percentile(bs[:, 0], [2.5, 97.5])))
    print(f"fit L>={lo:3d}: A = {A:.3f} +- {bs[:, 0].std():.3f} (95% {np.percentile(bs[:, 0], 2.5):.2f}-"
          f"{np.percentile(bs[:, 0], 97.5):.2f}),  C = {np.exp(lnC):.2f} (ln C = {lnC:.2f} +- {bs[:, 1].std():.2f})")

# zero-prefactor form used in the plan: ln L_b = A/Delta^2 -> apparent A(L) = Delta_b(L)^2 ln L
print("plan's form (C = 1): apparent A(L) = Delta_b^2 ln L:",
      ", ".join(f"{L}:{med[L] ** 2 * np.log(L):.2f}" for L in Ls))
out["apparent_A_noC"] = {L: med[L] ** 2 * np.log(L) for L in Ls}

main = out["fits"]["L>=32"]
A, C = main["A"], main["C"]
Lb = lambda d: C * np.exp(A / d ** 2)  # noqa: E731
print(f"Seppala-Alava anchors: L_b(0.8862) = {Lb(0.8862):.0f} (theirs 100);  L_b(0.6670) = {Lb(0.667):.0f} (theirs 800)")
out["anchors"] = {"0.8862": Lb(0.8862), "0.6670": Lb(0.667)}

# plan's literal G1 quantity: P_FM(256, Delta)
d256 = D[256]
out["P_FM_256"] = {}
for d in (0.6, 0.7, 0.8, 1.0):
    p = np.mean(d256 > d)
    e = np.sqrt(p * (1 - p) / d256.size)
    out["P_FM_256"][d] = (p, e)
    print(f"P_FM(256, {d}) = {p:.3f} +- {e:.3f}")

print("Stage-1 strengths in the plan -> L_b from this fit:",
      ", ".join(f"{d}:{Lb(d):.0f}" for d in (0.62, 0.66, 0.72, 0.80, 0.95, 1.10)))
out["stage1_window"] = {d: Lb(d) for d in (0.62, 0.66, 0.72, 0.80, 0.95, 1.10)}
print("Strengths giving L_b = 25, 50, 100, 200, 400, 800:",
      ", ".join(f"{t}:{np.sqrt(A / np.log(t / C)):.3f}" for t in (25, 50, 100, 200, 400, 800)))

# ---- extras
ex = {}
dil = load("extra_dilution")
if dil:
    for p in sorted({r[1] for r in dil}, reverse=True):
        v = np.array([r[3] for r in dil if r[1] == p])
        fb = np.mean([r[6] for r in dil if r[1] == p])
        bsm = np.array([np.median(rng.choice(v, v.size)) for _ in range(NB)])
        ex[f"p={p}"] = (np.median(v), bsm.std(), fb)
        print(f"dilution L=128 p={p}: Delta_b(largest cluster) = {np.median(v):.4f} +- {bsm.std():.4f}"
              f"   (largest cluster holds {fb:.3f} of sites)")
lin = load("extra_lines")
if lin:
    for ell in sorted({r[2] for r in lin}):
        v = np.array([r[4] for r in lin if r[2] == ell])
        W = lin[0][1]
        rho = 1.0 / W
        bsm = np.array([np.median(rng.choice(v, v.size)) for _ in range(NB)])
        hk = np.median(v)
        ex[f"l={ell}"] = (hk, bsm.std(), np.sqrt(rho * ell) * hk, np.sqrt(rho * ell) * bsm.std())
        print(f"lines L=128 rho={rho} l={ell:3d}: h_k* = {hk:.4f} +- {bsm.std():.4f}  ->  "
              f"Delta_eff* = sqrt(rho l) h_k* = {np.sqrt(rho * ell) * hk:.4f} +- {np.sqrt(rho * ell) * bsm.std():.4f}"
              f"   (point Gaussian Delta_b(128) = {med[128]:.4f})")
out["extras"] = ex
json.dump(out, open(os.path.join(R, "g1_summary.json"), "w"), indent=1, default=float)

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
dgrid = np.linspace(0.4, 2.0, 400)
for L in Ls:
    ax[0].plot(dgrid, [np.mean(D[L] > d) for d in dgrid], lw=1.2, label=f"L={L}")
ax[0].axhline(0.5, color="k", lw=0.6, ls=":")
ax[0].set_xlabel(r"random-field strength $\Delta/J$")
ax[0].set_ylabel(r"$P_{FM}(L,\Delta)$ = P(enantiopure ground state)")
ax[0].legend(fontsize=7, ncol=2)
x = np.array([1 / med[L] ** 2 for L in Ls])
xe = np.array([2 * sig[L] / med[L] ** 3 for L in Ls])
ax[1].errorbar(x, Ls, xerr=xe, fmt="o", ms=4, label="this pilot: $\\Delta_b(L)$ = median $\\Delta^*$")
xx = np.linspace(0.2, 2.6, 50)
ax[1].plot(xx, C * np.exp(A * xx), "-", lw=1, label=f"fit L≥32: A={A:.2f}, C={C:.1f}")
ax[1].plot([1 / 0.8862 ** 2, 1 / 0.667 ** 2], [100, 800], "s", mfc="none", ms=8, color="C3",
           label="Seppälä & Alava 2001 (two quoted points)")
ax[1].set_yscale("log")
ax[1].set_xlabel(r"$(J/\Delta)^2$")
ax[1].set_ylabel(r"breakup length $L_b$")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "g1_fig.png"), dpi=130)
print("figure: g1_fig.png")
