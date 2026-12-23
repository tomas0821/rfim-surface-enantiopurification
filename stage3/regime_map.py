"""Regime map in physical units (plan §6 figure 8; decisions of 2026-12-07).

Breakup length from the Stage 1 fits, per kink-line length ℓ (no Δ_eff collapse across ℓ is assumed):
    ln L_b = ln C_ℓ + A_ℓ J² / Δ_eff²,   Δ_eff² = ρ ℓ h_k²
  ℓ = 1  random-sign point kinks (fit 'kinks_r0.3'; Gaussian points give the same A: 1.87)
  ℓ = 5, 20, 50  same-sign kink lines along [10] (fits 'lines_l5', 'lines_l20', 'lines_l50'; ρ = 0.1 in the fits)
Central law for point fields: A = 1.87 ± 0.05, C = 7.2 (Gaussian, L ≥ 128); systematic band from the drift of the fit
with the smallest size used (A 1.85 at L ≥ 256 to 2.09 at L ≥ 16, each with its own C).

The map is a T = 0 statement (an upper bound on the domain size at finite T). The dashed boundaries apply the approximate
finite-T correction: 2J in the exponent replaced by Onsager's interface tension σ(T), i.e. A → A (σ(T)/2J)², tested against
the Stage 2 TI + PT melting temperatures (round 3: only 4 of 10 line cells discriminate, where the estimate is
0.03-0.10 J low; 0.29 J low for point fields at L = 64): an indicative, probably conservative boundary.

Physical inputs (PLAN_EVIDENCE.md C6, C14; revised in referee round 1, 2026-12-07): J = 12.0 meV (139 K, T_c = 315 K);
h_k/J ≈ 0.11 propylene oxide, 0.22-0.47 3-methylcyclohexanone (ΔΔE/2 from 0.5-1.1 kJ/mol: 0.5 on Cu(531), Huang 2008; 0.84 on Cu(643), Horvath & Gellman 2002; 0.63-1.08 on seven chiral Cu surfaces, Gellman et al. 2017, Table 1; upper end raised from 1.0 by the 2026-12-09 citation check), ≈ 6 cysteine/Au (Greber et al. 2006, DFT). Aspartic acid:
1.24-1.49 at Cu(3,1,17)-type kinks (competitive-Langmuir ΔΔG = 3.15 ± 0.29 kJ/mol at 460 K, Yun & Gellman 2013, no
aggregation on that surface, Yun & Gellman 2016; h_k = ΔΔG/2 per kink-bound molecule), and < 0.13 at the (111)-terrace
kinks of Cu{653} (ΔΔG < 0.3 kJ/mol, Yun & Gellman 2016), drawn as an upper bound.
ρ = kinks per adsorption site = κ_s d² / (a D): κ_s the kink fraction per step atom (2 exp(-ε/k_BT) with ε = 113-129 meV,
Giesen 2001: 0.014-0.025 at 300 K, equilibrium below T_c), d = 0.5-1 nm the adsorption-site size, a = 0.256 nm the Cu
step-atom spacing, D the step spacing (0.208 nm / tan θ: 24-119 nm for a 0.1-0.5° miscut; 1-3 nm on vicinal surfaces).
Flat (111): 1.1e-4 - 4.1e-3; vicinal: 4.6e-3 - 0.098. Kinks quenched from 460 K (8-12 %) would raise ρ by about 5x.
For the kink-line panel the same bars are an upper envelope: they assume every kink sits in a same-sign segment.
Panel (c), vacancies (an extension: the base model is saturation coverage). Δ_eff is per occupied site and the boundary
in (a, b) moves to h_k f(p), f(p) = Δ_b(p; L)/Δ_b(1; L) with Δ_b(p; L) = sqrt(A(p)/ln(L/C(p))) from the domain(5 %) fits of
the dilution grids at p = 1, 0.9, 0.8, 0.7 (stage1/dilution_cap_fig.py → stage1/analysis/dilution_cap.json; Gaussian
points stand for point kinks, ℓ = 20 lines for kink lines). Measured A(p) ≈ A(1) κ²/p, κ the min-cut wall tension ratio.

Writes figures/regime_map.png and stage3/regime_map.json (boundaries and the named-system L_b ranges).
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
S1 = json.load(open(os.path.join(ROOT, "stage1", "analysis", "s1_summary.json")))

PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY, INK, MUTED = "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "lines.linewidth": 1.6, "lines.markersize": 5})


def fit(name):
    f = S1["breakup"][name]["fit"]
    return f["A"], f["C"]


FITS = {1: fit("kinks_r0.3"), 5: fit("lines_l5"), 20: fit("lines_l20"), 50: fit("lines_l50")}
A_G, C_G = fit("gauss")
DRIFT = [(d["A"], d["C"]) for d in S1["gauss_A_drift"]]
DIL = json.load(open(os.path.join(ROOT, "stage1", "analysis", "dilution_cap.json")))
PS = (1.0, 0.9, 0.8, 0.7)


def f_dil(fam, L):
    A = np.array([DIL[fam]["A"][str(p)][0] for p in PS])
    C = np.array([DIL[fam]["C"][str(p)] for p in PS])
    d = np.sqrt(A / np.log(L / C))
    return d / d[0]
T_REP = 1.5            # representative temperature for the finite-T boundary, in J (≈ 210 K)
L_TARGET = 1e3         # boundary drawn where L_b = 10^3 sites (≈ 0.5-1 µm at 0.5-1 nm per adsorption site)


def sigma_ratio2(T):
    """(σ(T)/2J)², Onsager's interface tension of the clean square-lattice Ising model."""
    return ((2 + T * np.log(np.tanh(1 / T))) / 2) ** 2 if T > 0 else 1.0


def log10_Lb(rho, hk, ell, A, C, T=0.0):
    d2 = rho * ell * hk ** 2
    return (np.log(C) + A * sigma_ratio2(T) / d2) / np.log(10)


def hk_boundary(rho, ell, A, C, L=L_TARGET, T=0.0):
    """h_k/J at which L_b = L: Δ_eff² = A (σ/2J)² / ln(L/C)."""
    return np.sqrt(A * sigma_ratio2(T) / np.log(L / C) / (rho * ell))


MOLECULES = [("PO", 0.11, 0.11), ("3-MCH", 0.22, 0.47), ("Asp, Cu(3,1,17)-type kinks", 1.24, 1.49),
             ("Asp, (111)-terrace kinks (bound)", 0.13, 0.13), ("ML", 1.46, 1.70), ("Cys/Au", 6.0, 6.0)]
# methyl lactate/Cu(643): kink TPD peaks 287/275 K (Fleming, King & Kadodwala, JPCC 112, 18299 (2008), SI) -> ΔΔE_des
# 3.4-3.9 kJ/mol (Redhead; 3.92 in Fleming's thesis) -> h_k/J 1.46-1.70; (111) terraces; lateral interaction unknown.
# Re-added in referee round 3 (2026-12-08) after the source was verified.
A_SITE, D_SITE, KAPPA = 0.256, (0.5, 1.0), (0.014, 0.025)


def rho_site(kappa, d, D):
    return kappa * d * d / (A_SITE * D)


D_FLAT = (0.208 / np.tan(np.radians(0.1)), 0.208 / np.tan(np.radians(0.5)))
SURFACES = [("flat (111), 0.1–0.5° miscut", rho_site(KAPPA[0], D_SITE[0], D_FLAT[0]), rho_site(KAPPA[1], D_SITE[1], D_FLAT[1])),
            ("vicinal, steps 1–3 nm apart", rho_site(KAPPA[0], D_SITE[0], 3.0), rho_site(KAPPA[1], D_SITE[1], 1.0))]

rho = np.logspace(-5, 0, 400)
hk = np.logspace(np.log10(0.05), np.log10(10), 400)
R, Hk = np.meshgrid(rho, hk)

out = {"fits": {str(k): dict(A=v[0], C=v[1]) for k, v in FITS.items()}, "gauss": dict(A=A_G, C=C_G),
       "T_rep": T_REP, "sigma_ratio2_T_rep": sigma_ratio2(T_REP), "L_target_sites": L_TARGET,
       "boundary_Delta_eff": {}, "systems": []}
for ell, (A, C) in FITS.items():
    out["boundary_Delta_eff"][str(ell)] = dict(T0=float(np.sqrt(A / np.log(L_TARGET / C))),
                                               T_rep=float(np.sqrt(A * sigma_ratio2(T_REP) / np.log(L_TARGET / C))))
VICINAL_ONLY = ("Asp, Cu(3,1,17)-type kinks",)   # (100)-terrace kinks: cannot occur on flat (111) crystals (Yun & Gellman 2016)
for mname, h1, h2 in MOLECULES:
    for sname, r1, r2 in SURFACES:
        if mname in VICINAL_ONLY and sname.startswith("flat"):
            continue
        for ell in (1, 20):
            A, C = FITS[ell]
            lo = log10_Lb(r2, h2, ell, A, C)   # most disordered corner
            hi = log10_Lb(r1, h1, ell, A, C)
            lo_T = log10_Lb(r2, h2, ell, A, C, T_REP)
            out["systems"].append(dict(molecule=mname, surface=sname, ell=ell, log10_Lb_min=float(lo),
                                       log10_Lb_max=float(hi), log10_Lb_min_T_rep=float(lo_T),
                                       frozen_kinks=bool(h2 > 2)))

# ---------------------------------------------------------------------------------------------- figure ---------------
BINS = [-np.inf, 2, 4, 6, 9, np.inf]
RAMP = ["#1f4f8f", "#3f78c4", "#7fa9dd", "#bcd3ef", "#eef4fb"]   # dark = small domains (broken), light = robust
BIN_LAB = ["< 10²: broken at the nanoscale", "10²–10⁴", "10⁴–10⁶ (µm–mm)", "10⁶–10⁹", "> 10⁹: beyond any crystal"]
cmap, norm = ListedColormap(RAMP), BoundaryNorm([-1e9, 2, 4, 6, 9, 1e9], 5)
PAPER = bool(os.environ.get("PAPER"))
out["vacancies"] = {}


def draw(paper):
    fs, fs_s = (8, 6.8) if paper else (9, 7.5)
    if paper:
        plt.rcParams.update({"font.size": fs, "lines.linewidth": 1.1, "lines.markersize": 3.5})
        fig = plt.figure(figsize=(5.0, 5.2))
        gs = fig.add_gridspec(2, 2, height_ratios=(1, 0.78), wspace=0.08, hspace=0.42,
                              left=0.105, right=0.965, top=0.965, bottom=0.085)
        ax = [fig.add_subplot(gs[0, 0])]
        ax.append(fig.add_subplot(gs[0, 1], sharey=ax[0]))
        c = fig.add_subplot(gs[1, 0])
        lg = fig.add_subplot(gs[1, 1])
        lg.axis("off")
    else:
        fig = plt.figure(figsize=(17.0, 5.6))
        gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.6), wspace=0.62)
        ax = [fig.add_subplot(gs[0])]
        ax.append(fig.add_subplot(gs[1], sharey=ax[0]))
        c = fig.add_subplot(gs[2])
    plt.setp(ax[1].get_yticklabels(), visible=False)
    titles = ((r"$\bf{(a)}$ point kinks", r"$\bf{(b)}$ kink lines, ℓ = 20") if paper else
              ("(a) random-sign point kinks (ℓ = 1), T = 0",
               "(b) same-sign kink lines, ℓ = 20 (forced kinks on misoriented steps), T = 0"))
    for j, (ell, ttl) in enumerate(zip((1, 20), titles)):
        a = ax[j]
        A, C = FITS[ell]
        Z = np.clip(log10_Lb(R, Hk, ell, A, C), -1, 50)
        a.contourf(R, Hk, Z, levels=[-1e9, 2, 4, 6, 9, 1e9], cmap=cmap, norm=norm)
        a.contour(R, Hk, Z, levels=[2, 4, 6, 9], colors="white", linewidths=0.6)
        a.plot(rho, hk_boundary(rho, ell, A, C), color=INK, lw=1.2, label="$L_b=10^3$, $T=0$")
        a.plot(rho, hk_boundary(rho, ell, A, C, T=T_REP), color=INK, lw=1.2, ls="--",
               label=f"$L_b=10^3$, $T={T_REP:g}J$ (approx.)")
        if ell == 20:
            for e2, col in ((5, PAL[1]), (50, PAL[6])):
                A2, C2 = FITS[e2]
                yb = hk_boundary(rho, e2, A2, C2)
                a.plot(rho, yb, color=col, lw=1.0)
                i = np.argmin(np.abs(rho - (0.2 if paper else 0.05)))
                a.text(rho[i], yb[i], f"ℓ={e2}", color=INK, fontsize=fs_s - 0.6, ha="center", va="center",
                       bbox=dict(facecolor="white", edgecolor=col, lw=0.6, pad=0.8))
        a.axhspan(2, 10, facecolor="none", hatch="////", edgecolor=GREY, lw=0)
        a.text(1.3e-5, 2.3, r"$h_k>2J$: local pinning", fontsize=fs_s, color=INK, zorder=5,
               bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
        for k, (sname, r1, r2) in enumerate(SURFACES):
            a.axvspan(r1, r2, ymin=0.0, ymax=0.03, color=INK if k else MUTED, lw=0, alpha=0.9)
            if not paper:
                a.text(np.sqrt(r1 * r2), 0.056, sname, ha="center", va="bottom", fontsize=7.5, color=INK)
        if paper:
            a.text(np.sqrt(SURFACES[0][1] * SURFACES[0][2]), 0.058, "flat", ha="center", va="bottom", fontsize=fs_s, color=INK)
            a.text(np.sqrt(SURFACES[1][1] * SURFACES[1][2]), 0.058, "vicinal", ha="center", va="bottom", fontsize=fs_s, color=INK)
        for mname, h1, h2 in MOLECULES:
            y = np.sqrt(h1 * h2)
            if mname in VICINAL_ONLY:   # hypothetical: Cu(3,1,17) kink field with the Cu(111) J, vicinal range only
                rv = rho[(rho >= SURFACES[1][1]) & (rho <= SURFACES[1][2])]
                a.fill_between(rv, h1, h2, facecolor=PAL[3], alpha=0.18, edgecolor=PAL[3], lw=0.8, ls="--")
            elif mname == "ML":
                a.axhspan(h1, h2, facecolor=PAL[5], alpha=0.22, edgecolor=PAL[5], lw=0.8)
            elif h2 > h1:
                a.axhspan(h1, h2, facecolor=PAL[3], alpha=0.18, edgecolor=PAL[3], lw=0.8)
            else:
                a.axhline(h1, color=PAL[3], lw=0.9, ls=":" if "bound" in mname else "-")
            if (j == 1 and not paper) or (j == 0 and paper):
                if paper:
                    short = {"Asp, Cu(3,1,17)-type kinks": "Asp (3,1,17)", "Asp, (111)-terrace kinks (bound)": "Asp (111), bound",
                             "ML": "ML (643)"}
                    below = mname in ("PO", "Asp, Cu(3,1,17)-type kinks", "ML")
                    xt = SURFACES[1][1] * 0.8 if mname in VICINAL_ONLY else 1.25e-5
                    a.text(xt, y / 1.07 if below else y * 1.06, short.get(mname, mname), va="top" if below else "bottom",
                           ha="right" if mname in VICINAL_ONLY else "left", fontsize=fs_s - 0.4, color=INK)
                else:
                    a.text(1.02, y, mname, transform=a.get_yaxis_transform(), va="center", fontsize=8, color=INK)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(1e-5, 1)
        a.set_ylim(0.05, 10)
        a.set_xticks([1e-4, 1e-2, 1] if paper else [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
        a.set_xlabel(r"kink density $\rho$ (per site)")
        a.set_title(ttl, fontsize=fs, loc="left" if paper else "center")
    ax[0].set_ylabel(r"kink field $h_k/J$")
    for fam, mk, lab, col in (("gauss", "o", "points", PAL[0]), ("lines_l20", "s", "lines ℓ = 20", PAL[1])):
        for Lt, ls in ((1e3, "-"), (1e6, ":")):
            f = f_dil(fam, Lt)
            c.plot(PS, f, mk + ls, color=col, mfc=col if Lt == 1e3 else "white",
                   label=f"{lab}, $L_b=10^{{{3 if Lt == 1e3 else 6}}}$")
            out["vacancies"][f"{fam}|{Lt:.0e}"] = dict(zip(map(str, PS), map(float, f)))
    c.set_xlim(1.02, 0.68)
    c.set_ylim(0, 1.05)
    c.set_xlabel("site occupation $p$")
    c.set_ylabel(r"boundary shift $f(p)$")
    c.set_title(r"$\bf{(c)}$ vacancies" if paper else "(c) vacancies", fontsize=fs, loc="left" if paper else "center")
    c.legend(fontsize=fs_s - 0.4, loc="lower left", handlelength=2.2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cc) for cc in RAMP]
    if paper:
        h1, l1 = ax[0].get_legend_handles_labels()
        lg.legend(handles + h1, BIN_LAB + l1, loc="center", fontsize=fs_s, title="breakup length $L_b$ (lattice spacings)",
                  title_fontsize=fs_s + 0.4, handlelength=1.6)
    else:
        ax[0].legend(loc="lower left", fontsize=7.5, bbox_to_anchor=(0.0, 0.158))
        fig.legend(handles, BIN_LAB, loc="lower center", ncol=5, fontsize=8,
                   title="breakup length $L_b$ (lattice spacings; 1 spacing ≈ 0.5–1 nm)", title_fontsize=8, bbox_to_anchor=(0.5, -0.01))
        fig.text(0.01, -0.035, "Stage 1 fits ln L_b = ln C_ℓ + A_ℓ J²/Δ_eff², Δ_eff² = ρℓh_k², per ℓ (point kinks: A 1.87, C 8.6; "
                 "lines ℓ = 5/20/50: A 2.03/2.26/2.74). ρ per adsorption site (κ_s d²/aD, equilibrium kinks at 300 K). The T = 0 "
                 "boundary at 10³ sites lies inside the simulated range.\nDashed: approximate finite-T boundary, A → A(σ(T)/2J)² "
                 "(Onsager interface tension; ± 0.3 J). Bands: h_k of named molecules; bars: ρ of surface types (line panel: upper "
                 "envelope). Valid below T_c = 315 K.", fontsize=7, color=MUTED)
        fig.subplots_adjust(left=0.05, right=0.985, top=0.93, bottom=0.17)
    path = (os.path.join(ROOT, "manuscript", "figures", "fig10_regime_map.png") if paper
            else os.path.join(FIG, "regime_map.png"))
    fig.savefig(path, dpi=300 if paper else 200, bbox_inches=None if paper else "tight")
    plt.close(fig)
    return path




def draw_paper_r1():
    """Fig. 10 of the revision (referee points R2.1, R2.2, R2.5): an illustration in units of J. Colors stop at 10^4, the
    range the fits support; molecules sit in a side strip (thick: h_k with the Asp/Cu(111) J; thin: J three times larger
    or smaller); panel (c) shows the L_b = 10^3 boundary only."""
    fs, fs_s = 8, 6.8
    plt.rcParams.update({"font.size": fs, "lines.linewidth": 1.1, "lines.markersize": 3.5})
    fig = plt.figure(figsize=(5.0, 5.2))
    top = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.52), wspace=0.07, left=0.125, right=0.985, top=0.962, bottom=0.525)
    bot = fig.add_gridspec(1, 2, width_ratios=(1, 1.12), wspace=0.08, left=0.125, right=0.985, top=0.365, bottom=0.085)
    a0 = fig.add_subplot(top[0])
    ax = [a0, fig.add_subplot(top[1], sharey=a0)]
    st = fig.add_subplot(top[2], sharey=a0)
    c, lg = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])
    lg.axis("off")
    ramp = [RAMP[0], RAMP[1], RAMP[3], RAMP[4]]
    labs = ["$<10^2$", "$10^2$\u2013$10^3$", "$10^3$\u2013$10^4$", "$>10^4$ (beyond the range of the data)"]
    lev = [-1e9, 2, 3, 4, 1e9]
    for a, ell, ttl in zip(ax, (1, 20), (r"$\bf{(a)}$ point kinks", "$\\bf{(b)}$ kink lines, \u2113 = 20")):
        A, C = FITS[ell]
        a.contourf(R, Hk, np.clip(log10_Lb(R, Hk, ell, A, C), -1, 50), levels=lev, cmap=ListedColormap(ramp), norm=BoundaryNorm(lev, 4))
        a.plot(rho, hk_boundary(rho, ell, A, C), color=INK, lw=1.2, label="$L_b=10^3$, $T=0$")
        a.plot(rho, hk_boundary(rho, ell, A, C, T=T_REP), color=INK, lw=1.2, ls="--", label=f"$L_b=10^3$, $T={T_REP:g}J$ (indicative)")
        if ell == 20:
            for e2, col in ((5, PAL[1]), (50, PAL[6])):
                yb = hk_boundary(rho, e2, *FITS[e2])
                a.plot(rho, yb, color=col, lw=1.0)
                i = np.argmin(np.abs(rho - (2e-3 if e2 == 5 else 0.3)))
                a.text(rho[i], yb[i], f"\u2113={e2}", color=INK, fontsize=fs_s - 0.6, ha="center", va="center",
                       bbox=dict(facecolor="white", edgecolor=col, lw=0.6, pad=0.8))
        a.axhspan(2, 10, facecolor="none", hatch="////", edgecolor=GREY, lw=0)
        a.text(1.3e-5, 2.3, r"$h_k>2J$: local pinning", fontsize=fs_s, color=INK, zorder=5,
               bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
        for (_, r1, r2), lab in zip(SURFACES, ("flat", "vicinal")):
            a.axvspan(r1, r2, ymin=0.0, ymax=0.025, color=INK, lw=0)
            a.text(np.sqrt(r1 * r2), 0.058, lab, ha="center", va="bottom", fontsize=fs_s, color=INK)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-5, 1); a.set_ylim(0.05, 10)
        a.set_xticks([1e-4, 1e-2, 1])
        a.set_xlabel(r"kink density $\rho$ (per site)")
        a.set_title(ttl, fontsize=fs, loc="left")
    ax[0].set_ylabel(r"kink field $h_k/J$")
    plt.setp(ax[1].get_yticklabels(), visible=False)
    for x, (lab, h1, h2) in enumerate((("PO", 0.11, 0.11), ("Asp*", 0.13, 0.13), ("3-MCH", 0.22, 0.47), ("Asp/ML", 1.24, 1.70), ("Cys", 6.0, 6.0))):
        lo, hi = max(h1 / 3, 0.05), min(h2 * 3, 10)
        st.plot([x, x], [lo, hi], color=MUTED, lw=0.9, solid_capstyle="butt")
        if h2 > h1:
            st.plot([x, x], [h1, h2], color=INK, lw=4, solid_capstyle="butt")
        else:
            st.plot([x], [h1], "v" if "*" in lab else "o", color=INK, ms=4)
    st.set_xlim(-0.6, 4.6)
    st.set_xticks(range(5)); st.set_xticklabels(["PO", "Asp*", "3-MCH", "Asp/ML", "Cys"], rotation=90, fontsize=fs_s)
    st.tick_params(axis="x", length=0); st.tick_params(axis="y", which="both", length=0)
    plt.setp(st.get_yticklabels(), visible=False)
    st.spines["left"].set_visible(False)
    st.set_title("for orientation", fontsize=fs_s, loc="left")
    for fam, mk, lab, col in (("gauss", "o", "point fields", PAL[0]), ("lines_l20", "s", "lines, \u2113 = 20", PAL[1])):
        f = f_dil(fam, 1e3)
        c.plot(PS, f, mk + "-", color=col, label=lab)
        out["vacancies"][f"{fam}|1e+03"] = dict(zip(map(str, PS), map(float, f)))
    c.set_xlim(1.02, 0.68); c.set_ylim(0, 1.05)
    c.set_xlabel("site occupation $p$"); c.set_ylabel(r"boundary shift $f(p)$")
    c.set_title(r"$\bf{(c)}$ vacancies, $L_b=10^3$", fontsize=fs, loc="left")
    c.legend(fontsize=fs_s, loc="lower left", handlelength=2.0)
    h, l = ax[0].get_legend_handles_labels()
    lg.legend([plt.Rectangle((0, 0), 1, 1, fc=k, ec=GREY, lw=0.4) for k in ramp] + h, labs + l, loc="center left", fontsize=fs_s,
              title="breakup length $L_b$ (lattice spacings)", title_fontsize=fs_s + 0.4, handlelength=1.8, alignment="left")
    path = os.path.join(ROOT, "manuscript", "figures", "fig10_regime_map.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def draw_paper_r1b():
    """Fig. 10 of the revision (referee points R2.1, R2.2, R2.5): an illustration in units of J. Colors stop at 10^4, the
    range the fits support; molecules sit in a side strip (thick: h_k with the Asp/Cu(111) J; thin: J three times larger
    or smaller); panel (c) shows the L_b = 10^3 boundary only."""
    fs, fs_s = 8, 6.8
    plt.rcParams.update({"font.size": fs, "lines.linewidth": 1.1, "lines.markersize": 3.5})
    fig = plt.figure(figsize=(5.0, 3.55))
    top = fig.add_gridspec(1, 3, width_ratios=(1, 1, 0.52), wspace=0.07, left=0.125, right=0.985, top=0.945, bottom=0.375)
    a0 = fig.add_subplot(top[0])
    ax = [a0, fig.add_subplot(top[1], sharey=a0)]
    st = fig.add_subplot(top[2], sharey=a0)
    ramp = [RAMP[0], RAMP[1], RAMP[3], RAMP[4]]
    labs = ["$<10^2$", "$10^2$\u2013$10^3$", "$10^3$\u2013$10^4$", "$>10^4$ (beyond the range of the data)"]
    lev = [-1e9, 2, 3, 4, 1e9]
    for a, ell, ttl in zip(ax, (1, 20), (r"$\bf{(a)}$ point kinks", "$\\bf{(b)}$ kink lines, \u2113 = 20")):
        A, C = FITS[ell]
        a.contourf(R, Hk, np.clip(log10_Lb(R, Hk, ell, A, C), -1, 50), levels=lev, cmap=ListedColormap(ramp), norm=BoundaryNorm(lev, 4))
        a.plot(rho, hk_boundary(rho, ell, A, C), color=INK, lw=1.2, label="$L_b=10^3$, $T=0$")
        a.plot(rho, hk_boundary(rho, ell, A, C, T=T_REP), color=INK, lw=1.2, ls="--", label=f"$L_b=10^3$, $T={T_REP:g}J$ (indicative)")
        fv = float(f_dil("gauss" if ell == 1 else "lines_l20", 1e3)[list(PS).index(0.8)])
        a.plot(rho, fv * hk_boundary(rho, ell, A, C), color=INK, lw=1.2, ls=":", label="$L_b=10^3$, $T=0$, 20 % vacancies")
        if ell == 20:
            for e2, col in ((5, PAL[1]), (50, PAL[6])):
                yb = hk_boundary(rho, e2, *FITS[e2])
                a.plot(rho, yb, color=col, lw=1.0)
                i = np.argmin(np.abs(rho - (2e-3 if e2 == 5 else 0.3)))
                a.text(rho[i], yb[i], f"\u2113={e2}", color=INK, fontsize=fs_s - 0.6, ha="center", va="center",
                       bbox=dict(facecolor="white", edgecolor=col, lw=0.6, pad=0.8))
        a.axhspan(2, 10, facecolor="none", hatch="////", edgecolor=GREY, lw=0)
        a.text(1.3e-5, 2.3, r"$h_k>2J$: local pinning", fontsize=fs_s, color=INK, zorder=5,
               bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.9))
        for (_, r1, r2), lab in zip(SURFACES, ("flat", "vicinal")):
            a.axvspan(r1, r2, ymin=0.0, ymax=0.025, color=INK, lw=0)
            a.text(np.sqrt(r1 * r2), 0.058, lab, ha="center", va="bottom", fontsize=fs_s, color=INK)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-5, 1); a.set_ylim(0.05, 10)
        a.set_xticks([1e-4, 1e-2, 1])
        a.set_xlabel(r"kink density $\rho$ (per site)")
        a.set_title(ttl, fontsize=fs, loc="left")
    ax[0].set_ylabel(r"kink field $h_k/J$")
    plt.setp(ax[1].get_yticklabels(), visible=False)
    for x, (lab, h1, h2) in enumerate((("PO", 0.11, 0.11), ("Asp*", 0.13, 0.13), ("3-MCH", 0.22, 0.47), ("Asp/ML", 1.24, 1.70), ("Cys", 6.0, 6.0))):
        lo, hi = max(h1 / 3, 0.05), min(h2 * 3, 10)
        st.plot([x, x], [lo, hi], color=MUTED, lw=0.9, solid_capstyle="butt")
        if h2 > h1:
            st.plot([x, x], [h1, h2], color=INK, lw=4, solid_capstyle="butt")
        else:
            st.plot([x], [h1], "v" if "*" in lab else "o", color=INK, ms=4)
    st.set_xlim(-0.6, 4.6)
    st.set_xticks(range(5)); st.set_xticklabels(["PO", "Asp*", "3-MCH", "Asp/ML", "Cys"], rotation=90, fontsize=fs_s)
    st.tick_params(axis="x", length=0); st.tick_params(axis="y", which="both", length=0)
    plt.setp(st.get_yticklabels(), visible=False)
    st.spines["left"].set_visible(False)
    st.set_title("for orientation", fontsize=fs_s, loc="left")
    for fam in ("gauss", "lines_l20"):
        out["vacancies"][f"{fam}|1e+03"] = dict(zip(map(str, PS), map(float, f_dil(fam, 1e3))))
    h, l = ax[0].get_legend_handles_labels()
    lgd = [plt.Rectangle((0, 0), 1, 1, fc=k, ec=GREY, lw=0.4) for k in ramp]
    fig.legend(lgd, labs, loc="lower left", bbox_to_anchor=(0.03, 0.0), fontsize=fs_s, handlelength=1.6, labelspacing=0.3,
               title="$L_b$ (lattice spacings)", title_fontsize=fs_s, alignment="left")
    fig.legend(h, l, loc="lower left", bbox_to_anchor=(0.54, 0.0), fontsize=fs_s, handlelength=2.0, labelspacing=0.3,
               title="boundaries", title_fontsize=fs_s, alignment="left")
    path = os.path.join(ROOT, "manuscript", "figures", "fig08_regime_map.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


print("figure:", draw_paper_r1b() if PAPER else draw(False))

drift_rel = {}
for Lt in (1e3, 1e6, 1e9):
    hs = [np.sqrt(Ad / np.log(Lt / Cd)) for Ad, Cd in DRIFT]
    drift_rel[f"{Lt:.0e}"] = float(max(hs) / min(hs) - 1)
out["drift_boundary_spread_rel"] = drift_rel
json.dump(out, open(os.path.join(HERE, "regime_map.json"), "w"), indent=1)
print("drift of A: relative spread of the point-field boundary Δ_eff at L_b = 10³/10⁶/10⁹ sites: "
      + ", ".join(f"{v * 100:.1f} %" for v in drift_rel.values()))
print(f"fits: " + ", ".join(f"ℓ={k}: A {v[0]:.2f} C {v[1]:.1f}" for k, v in FITS.items()))
print(f"(σ(T)/2J)² at T = {T_REP}: {sigma_ratio2(T_REP):.3f}")
for k, v in out["boundary_Delta_eff"].items():
    print(f"ℓ = {k:>2s}: boundary Δ_eff (L_b = 10³ sites) {v['T0']:.3f} at T = 0, {v['T_rep']:.3f} at T = {T_REP}")
for s in out["systems"]:
    print(f"{s['molecule']:22s} {s['surface']:30s} ℓ={s['ell']:2d}  log10 L_b {s['log10_Lb_min']:10.3g} … "
          f"{s['log10_Lb_max']:10.3g}   (T = {T_REP}: min {s['log10_Lb_min_T_rep']:.3g})"
          + ("  [frozen kinks]" if s["frozen_kinks"] else ""))
