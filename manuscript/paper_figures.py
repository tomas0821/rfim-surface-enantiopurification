"""Print-size manuscript figures (R1): every figure exactly 5.0 in wide (IJMPC text width), drawn from stored data.

    ~/.venvs/umlip/bin/python manuscript/paper_figures.py [fig01 fig02 fig04 ...]     (default: all below)

Nothing is recomputed: every number comes from the files the analysis scripts wrote.
  fig01_model.png         model sketch (make_figures.fig_model, redrawn)
  fig02_validation.png    (a) Onsager m0(T), (b) Binder cumulants, (c) ee_s(ee_g) vs experiment, (d) T_c(p) vs ZGC
                          [gates/results/g2_summary.json, stage2/analysis/s2_summary.json]
  fig04_breakup.png       Gaussian point-field breakup [stage1/results_hpc/gauss.jsonl, stage1/analysis/s1_summary.json,
                          pilot/results/g1_summary.json]                                  (as stage1/s1_analyze.py)
  fig05_lines.png         kink-line crossover [s1_summary.json 'breakup']                (as stage1/s1_analyze.py)
  fig06_dilution.png      vacancies [s1_summary.json 'dilution', stage1/results_local/, stage1/analysis/dilution_cap.json]
                                                                                          (as stage1/dilution_cap_fig.py)
  fig07_response.png      T = 0 field response on the log grid + Sethna branches [s1_summary.json 'amplification_log',
                          'amplification']                                                (as stage1/s1_analyze.py)
  fig08_finite_T_lines.png  kink-line columns of stage2/ti_analyze.py's figure [stage2/analysis/ti_summary.json,
                          stage2/results_hpc/main.jsonl]; fig08() takes L = 128 from analysis_pt128x (ladder to T = 0.8) and adds L = 256 from analysis_pt256
  fig09_above_Tc.png      chi(Delta_eff) and ee_s(ee_g) above T_c [s2_summary.json]      (as stage2/s2_analyze.py)
fig03_snapshots.png is drawn by stage1/snapshots_fig.py (PAPER=1, rfim venv); fig10 (regime map) by stage3/regime_map.py.
Style: Arial (DejaVu Sans if absent), axis labels 8 pt, ticks/legends 7 pt, panel letters 8 pt bold, Okabe-Ito colours,
300 dpi, bbox_inches=None so the width stays 5.0 in.
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.join(ROOT, "code"))
from mc_square import TC_EXACT, onsager_m0  # noqa: E402

WIDTH = 5.0
DPI = 300

# ------------------------------------------------------------------------------------------------ style --------------
for _f in glob.glob(os.path.expanduser("~/.local/share/fonts/arial/*.ttf")):
    fm.fontManager.addfont(_f)
FAM = "Arial" if any(f.name == "Arial" for f in fm.fontManager.ttflist) else "DejaVu Sans"
INK, MUTED, GREY = "#1a1a1a", "#4d4d4d", "#8c8c8c"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FAM, "DejaVu Sans"], "font.size": 7,
    "mathtext.fontset": "custom" if FAM == "Arial" else "dejavusans", "mathtext.rm": FAM, "mathtext.it": f"{FAM}:italic",
    "mathtext.bf": f"{FAM}:bold", "mathtext.sf": FAM, "mathtext.fallback": "stixsans",
    "axes.labelsize": 8, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "legend.title_fontsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.labelpad": 2.0, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "lines.linewidth": 1.1, "lines.markersize": 3.6, "errorbar.capsize": 0,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.4, "legend.labelspacing": 0.25,
    "legend.columnspacing": 0.9, "legend.borderaxespad": 0.3, "legend.borderpad": 0.2,
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
})

# Okabe-Ito; each quantity keeps one colour across all figures
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", blue="#0072B2", verm="#D55E00",
          purple="#CC79A7")
LCOL = {16: OI["black"], 32: OI["sky"], 64: OI["purple"], 128: OI["blue"], 256: OI["verm"], 512: OI["green"],
        1024: OI["orange"]}                                                     # lattice size L
PCOL = {1.0: OI["blue"], 0.9: OI["verm"], 0.8: OI["green"], 0.7: OI["orange"]}   # site occupation p
ECOL = {1: OI["blue"], 5: OI["verm"], 10: OI["green"], 20: OI["orange"], 50: OI["purple"]}  # kink-line length ell
R_COL, S_COL = "#257de0", "#f47230"   # enantiomers s = +1 / -1 (majority / minority), as in stage1/snapshots_fig.py
DEFF = r"$\Delta_{\rm eff}$"
EB = dict(elinewidth=0.8, capsize=0)


def jload(*p):
    return json.load(open(os.path.join(ROOT, *p)))


def jsonl(*p):
    return [json.loads(x) for x in open(os.path.join(ROOT, *p)) if x.strip()]


def newfig(h, **kw):
    fig = plt.figure(figsize=(WIDTH, h), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, wspace=0.02, hspace=0.02)
    return fig


def panel(ax, letter, desc=None):
    """Bold 8 pt letter at the top left of the axes, optional 7 pt descriptor on the same baseline."""
    ax.set_title(f"({letter})", loc="left", fontsize=8, fontweight="bold", pad=3, color=INK)
    if desc:
        ax.annotate(desc, xy=(0, 1), xycoords="axes fraction", xytext=(15, 3), textcoords="offset points",
                    ha="left", va="baseline", fontsize=7, color=INK, annotation_clip=False)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches=None, facecolor="white")
    Image.open(path).convert("RGB").save(path, dpi=(DPI, DPI))  # opaque white background, no alpha channel
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"{name}: {w:.2f} x {h:.2f} in")


def log2_L_axis(ax, Ls):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(L) for L in Ls])
    ax.minorticks_off()


# ------------------------------------------------------------------------------------------------ fig 1: model --------
def fig01():
    rng = np.random.default_rng(7)  # same sketch as make_figures.fig_model
    NX, NY = 26, 10
    steps = [2.5, 5.5, 8.5]
    s = np.ones((NY, NX), int)
    yy, xx = np.mgrid[0:NY, 0:NX]
    s[((xx - 19) ** 2 / 16 + (yy - 4.0) ** 2 / 4) < 1] = -1
    vac = rng.random((NY, NX)) < 0.06
    x0, x1, y0, y1 = -2.3, 34.2, -1.75, 9.5
    H = WIDTH * (y1 - y0) / (x1 - x0)
    # (a) OVITO render of a stepped fcc(111) surface (manuscript/render_surface.py, structviz venv), if present
    render = os.path.join(HERE, "figures", "fig01a_surface.png")
    HT = 0.0
    if os.path.exists(render):
        img = np.asarray(Image.open(render).convert("RGB"))
        meta = json.load(open(os.path.join(HERE, "figures", "fig01a_surface.json")))
        cl, cr, ct, cb = 70, 40, 40, 25                                  # crop the ragged slab borders (px)
        img = img[ct:img.shape[0] - cb, cl:img.shape[1] - cr]
        fx0, fw = (-0.6 - x0) / (x1 - x0), (NX - 0.4 + 0.6) / (x1 - x0)  # same horizontal span as the lattice in (b)
        hi = WIDTH * fw * img.shape[0] / img.shape[1]
        GAP = 0.10
        HT = hi + 0.16 + GAP
    fig = plt.figure(figsize=(WIDTH, H + HT))
    ax = fig.add_axes([0, 0, 1, H / (H + HT)])
    if HT:
        ai = fig.add_axes([fx0, (H + GAP) / (H + HT), fw, hi / (H + HT)])
        ai.imshow(img, interpolation="lanczos")
        ai.axis("off")
        ny, nx = img.shape[:2]

        def yfrac(name):                                                 # image row of a step edge -> axes fraction
            return 1 - (meta["anchors"][name][1] - ct) / ny

        tx_a = 1.0 + (NX - 0.1 - (NX - 0.4)) / (x1 - x0) / fw
        for name, lab in (("straight", "straight step\n(achiral)"),
                          ("stair", "misoriented segment:\nkinks of one handedness"),
                          ("rough", "thermal kinks:\nboth handednesses")):
            ai.text(tx_a, yfrac("stair_mid" if name == "stair" else name), lab, transform=ai.transAxes, fontsize=7, va="center", ha="left", color=INK,
                    linespacing=1.1, clip_on=False)
        fig.text(0.008, 1 - 0.02 / (H + HT), "(a)", fontsize=8, fontweight="bold", va="top", color=INK)
        fig.text(0.008, (H + 0.02) / (H + HT), "(b)", fontsize=8, fontweight="bold", va="top", color=INK)
    for i, y in enumerate(steps):
        if i == 2:  # straight step, dashed, with a gap for the J' label
            for xa, xb in ((-0.6, 23.12), (23.98, NX - 0.4)):
                ax.plot([xa, xb], [y, y], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
        else:
            ax.plot([-0.6, NX - 0.4], [y, y], color=INK, lw=0.9, zorder=1)
    for y in range(NY):
        for x in range(NX):
            if vac[y, x]:
                ax.plot(x, y, "x", color=GREY, ms=3.6, mew=0.8, zorder=3)
            else:
                ax.plot(x, y, "o", ms=5.2, color=R_COL if s[y, x] > 0 else S_COL, mec="white", mew=0.3, zorder=3)
    for x, sg in ((2, 1), (6, -1), (9, 1), (13, -1), (17, -1), (22, 1)):   # random-sign point kinks, step row y = 3
        ax.plot(x, 2, marker="^" if sg > 0 else "v", ms=8.0, mfc="none", mec=INK, mew=0.9, zorder=4)
    ax.add_patch(Rectangle((4.55, 4.6), 10.9, 0.8, fc="none", ec="#6a4ce2", lw=1.3, zorder=4))
    for x in range(5, 16):                                                # same-sign kink line, step row y = 7
        ax.plot(x, 5, marker="^", ms=5.6, mfc="#6a4ce2", mec="#6a4ce2", zorder=4)
    tx = NX - 0.1
    ax.text(tx, 2.0, "random-sign\npoint kinks", fontsize=7, va="center", ha="left", color=INK, linespacing=1.1)
    ax.text(tx, 5.0, "same-sign kink line\n($\\ell$ sites, one sign)", fontsize=7, va="center", ha="left", color=INK,
            linespacing=1.1)
    ax.text(tx, 8.5, "straight step\n(achiral)", fontsize=7, va="center", ha="left", color=INK, linespacing=1.1)
    ax.plot([1, 2], [1, 1], color=INK, lw=2.0, zorder=2)                  # coupling J
    ax.text(1.5, 0.28, "$J$", ha="center", va="center", fontsize=8, color=INK)
    ax.plot([23, 23], [8, 9], color=OI["green"], lw=2.4, zorder=2)       # coupling J' across a step
    ax.text(23.5, 8.42, "$J'$", ha="center", va="center", fontsize=8, color=INK, zorder=6)
    ax.annotate("", xy=(-1.2, 2.5), xytext=(-1.2, 5.5), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.8))
    ax.text(-1.55, 4.0, "$W$", ha="right", va="center", fontsize=8, color=INK)
    yl = -1.15
    ax.text(-0.3, yl, "uniform field $h + h_0$ on every site", fontsize=7, va="center", color=INK)
    ax.plot(13.6, yl, "o", ms=5.2, color=R_COL)
    ax.text(14.1, yl, "$s = +1$", fontsize=7, va="center", color=INK)
    ax.plot(17.6, yl, "o", ms=5.2, color=S_COL)
    ax.text(18.1, yl, "$s = -1$", fontsize=7, va="center", color=INK)
    ax.plot(21.7, yl, "x", color=GREY, ms=3.6, mew=0.8)
    ax.text(22.2, yl, "vacancy ($p < 1$)", fontsize=7, va="center", color=INK)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    save(fig, "fig01_model.png")


# ------------------------------------------------------------------------------------------- fig 2: validation --------
EXPT = np.array([[-0.3558, -0.8997], [-0.1625, -0.7069], [0.0519, 0.4132], [0.1386, 0.5799], [0.2191, 0.7598],
                 [0.3447, 0.8832], [0.6237, 0.8852], [0.6320, 0.9176]])  # Entropy 2022 Fig. 2A (make_figures.EXPT)
PC = 0.592746
ZGC_EXACT = {1.0: 2.269185, 0.9: 1.901735, 0.75: 1.296417, 0.6: 0.44930}


def t_lin(p):
    lam = 1 + np.sqrt(2) * (np.asarray(p, float) - PC) / (1 - PC)
    return 1 / np.arctanh(1 / lam)


def fig02():
    G = jload("gates", "results", "g2_summary.json")
    S2 = jload("stage2", "analysis", "s2_summary.json")
    fig = newfig(3.9)
    ax = fig.subplots(2, 2)
    a = ax[0, 0]
    Tf = np.linspace(0.8, TC_EXACT, 400)
    a.plot(Tf, onsager_m0(Tf), color=INK, lw=1.1, label="Onsager $m_0(T)$")
    o = [r for r in G["onsager"] if r["T"] < 2.3]
    a.plot([r["T"] for r in o], [r["am"] for r in o], "o", color=LCOL[128], ms=4, label="Monte Carlo, $L$ = 128")
    a.axvline(TC_EXACT, color=GREY, lw=0.7, ls=":")
    a.set(xlabel="$k_BT/J$", ylabel=r"$\langle|m|\rangle$", xlim=(0.8, 2.5), ylim=(0, 1.05))
    a.legend(loc="lower left")
    panel(a, "a", "clean model")
    b = ax[0, 1]
    for (L, d), mk in zip(sorted(G["binder"].items(), key=lambda kv: int(kv[0])), ("o", "s", "^")):
        b.errorbar(d["T"], d["U"], d["err"], fmt=mk + "-", ms=3.4, lw=0.9, color=LCOL[int(L)], label=f"$L$ = {L}", **EB)
    b.axvline(TC_EXACT, color=GREY, lw=0.7, ls=":")
    b.set(xlabel="$k_BT/J$", ylabel="Binder cumulant $U_4$")
    b.legend(loc="lower left")
    panel(b, "b", "clean model")
    c = ax[1, 0]
    xx = np.linspace(-1, 1, 3)
    c.plot(xx, xx, color=GREY, lw=0.8, ls="--", label=r"$\mathrm{ee}_s = \mathrm{ee}_g$")
    c.plot(EXPT[:, 0], EXPT[:, 1], "s", ms=4.2, color=INK, label="experiment, Asp/Cu(111)")
    cv = G["curves"]["A"]
    c.errorbar(cv["eeg"], cv["ees"], cv["err"], fmt="D-", ms=3.4, lw=0.9, color=OI["blue"],
               label="model, $k_BT/J$ = 3.31", **EB)
    c.set(xlabel=r"gas-phase $\mathrm{ee}_g$", ylabel=r"surface $\mathrm{ee}_s$", xlim=(-0.45, 0.7), ylim=(-1.02, 1.02))
    c.legend(loc="lower right")
    panel(c, "c", "460 K, $L$ = 100")
    d = ax[1, 1]
    pp = np.linspace(PC + 1e-4, 1, 400)
    d.plot(pp, t_lin(pp), color=GREY, lw=1.1, label="Zinati et al., linear")
    pe = np.array(sorted(ZGC_EXACT))
    d.plot(pe, [ZGC_EXACT[p] for p in pe], "s", ms=4.5, mfc="white", mew=0.9, color=INK, label="Zinati et al., exact")
    for key, col, mk, lab, dx in (("tc_fine", OI["blue"], "o", "disordered starts", 0.0),
                                  ("tc_cold", OI["verm"], "^", "ordered starts", 0.005)):
        arr = np.array(sorted((float(p), v["32/64"][0], v["32/64"][1]) for p, v in S2[key].items() if v.get("32/64")))
        d.errorbar(arr[:, 0] + dx, arr[:, 1], arr[:, 2], fmt=mk, color=col, ms=3.6, label=lab, **EB)
    d.axvline(PC, color=MUTED, lw=0.6, ls=":")
    d.text(PC + 0.006, 0.1, "$p_c$", color=MUTED, fontsize=7)
    d.set(xlabel="site occupation $p$", ylabel="$k_BT_c(p)/J$", xlim=(0.58, 1.01), ylim=(0, 2.45))
    d.legend(loc="lower right")
    panel(d, "d", "site-diluted model")
    save(fig, "fig02_validation.png")
    return dict(best_TJ=G["best_TJ"])


# --------------------------------------------------------------------------------------------- fig 4: breakup ---------
def fig04():
    S1 = jload("stage1", "analysis", "s1_summary.json")
    g1 = jload("pilot", "results", "g1_summary.json")["sizes"]
    rows = jsonl("stage1", "results_hpc", "gauss.jsonl")
    fig = newfig(2.05)
    ax = fig.subplots(1, 3)
    a = ax[0]
    x = np.linspace(0.45, 1.22, 500)
    for L in sorted({r["L"] for r in rows}):
        v = np.array([r["deff_star"] for r in rows if r["L"] == L])
        a.plot(x, [np.mean(v > xx) for xx in x], color=LCOL[L], lw=1.1, label=f"$L$ = {L}")
    a.axhline(0.5, color=GREY, lw=0.6, ls=":")
    a.set(xlabel=r"$\Delta_{\rm eff}/J$", ylabel=r"$P_{\rm FM}$", xlim=(0.42, 1.24), ylim=(-0.03, 1.05))
    a.legend(loc="upper right", handlelength=1.2)
    panel(a, "a", "Gaussian point fields")
    b = ax[1]
    hm, hf = [], []
    for name, col, lab in (("gauss", OI["blue"], "Gaussian points"), ("kinks_r0.3", OI["verm"], r"point kinks, $\rho$ = 0.3")):
        t = S1["breakup"][name]["sizes"]
        Ls = sorted(t, key=int)
        hm.append(b.errorbar([1 / t[L]["Delta_b"] ** 2 for L in Ls], [int(L) for L in Ls],
                             xerr=[2 * t[L]["err"] / t[L]["Delta_b"] ** 3 for L in Ls], fmt="o", color=col, ms=3.8,
                             label=lab, zorder=3, **EB))
    hm.append(b.plot([1 / v["delta_b"] ** 2 for v in g1.values()], [int(k) for k in g1], "s", mfc="none", mew=0.8,
                     color=GREY, ms=3.4, label="pilot, $L$ = 16–362")[0])
    fit = S1["breakup"]["gauss"]["fit"]
    f32 = [r for r in S1["gauss_A_drift"] if r["Lmin"] == 32][0]
    xx = np.linspace(0.6, 4.2, 100)
    hf.append(b.plot(xx, fit["C"] * np.exp(fit["A"] * xx), color=OI["blue"], lw=0.9,
                     label=f"fit $L \\geq$ 128: $A$ = {fit['A']:.2f}")[0])
    hf.append(b.plot(xx, f32["C"] * np.exp(f32["A"] * xx), color=GREY, lw=0.9, ls="--",
                     label=f"fit $L \\geq$ 32: $A$ = {f32['A']:.2f}")[0])
    b.set_yscale("log")
    b.set(xlim=(0.6, 2.9), ylim=(10, 2500), xlabel=r"$J^2/\Delta_b^2$", ylabel="$L_b$")
    lg = b.legend(handles=hm, loc="upper left", handlelength=1.0)
    b.add_artist(lg)
    b.legend(handles=hf, loc="lower right", handlelength=1.6)
    panel(b, "b", r"$L_b = C\,e^{AJ^2/\Delta_b^2}$")
    c = ax[2]
    dr = S1["gauss_A_drift"]
    c.axhspan(1.9, 2.3, color=GREY, alpha=0.18, lw=0)
    c.text(16, 2.285, "Seppälä & Alava:\n2.1 ± 0.2", fontsize=7, color=MUTED, va="top", linespacing=1.1)
    c.errorbar([r["Lmin"] for r in dr], [r["A"] for r in dr], [r["A_err"] for r in dr], fmt="o-", color=OI["blue"],
               ms=3.6, lw=1.0, **EB)
    c.set_xscale("log")
    c.set_xticks([16, 32, 64, 128, 256])
    c.set_xticklabels(["16", "32", "64", "128", "256"])
    c.minorticks_off()
    c.set(xlabel=r"smallest $L$ in the fit", ylabel="fitted $A$", ylim=(1.76, 2.33))
    panel(c, "c")
    save(fig, "fig04_breakup.png")


# ----------------------------------------------------------------------------------------- fig 5: kink lines ---------
def fig05():
    B = jload("stage1", "analysis", "s1_summary.json")["breakup"]
    fig = newfig(2.1)
    ax = fig.subplots(1, 3)
    Ls4 = [128, 256, 512, 1024]
    hs = []
    t = B["gauss"]["sizes"]
    Ls = sorted(t, key=int)
    hs.append(ax[0].plot([int(L) for L in Ls], [t[L]["Delta_b"] for L in Ls], "s--", color=GREY, mfc="white", mew=0.8,
                         ms=3.4, lw=0.9, label="Gaussian points")[0])
    for ell in (1, 5, 10, 20, 50):
        d = B[f"lines_l{ell}"]
        t = d["sizes"]
        Ls = sorted(t, key=int)
        col = ECOL[ell]
        h = ax[0].errorbar([int(L) for L in Ls], [t[L]["Delta_b"] for L in Ls], [t[L]["err"] for L in Ls], fmt="o-",
                           color=col, ms=3.4, lw=1.0, label=f"$\\ell$ = {ell}", **EB)
        ax[1].errorbar([int(L) for L in Ls], [t[L]["hk_b"] for L in Ls], [t[L]["err"] / d["s_eff"] for L in Ls],
                       fmt="o-", color=col, ms=3.4, lw=1.0, **EB)
        hs.append(h)
    a = ax[0]
    log2_L_axis(a, Ls4)
    a.set(xlabel="$L$", ylabel=r"$\Delta_{\rm eff}$ at breakup", ylim=(0.55, 2.08))
    panel(a, "a")
    b = ax[1]
    log2_L_axis(b, Ls4)
    b.axhline(2.0, color=GREY, lw=0.7, ls=":")
    b.text(118, 1.95, "$h_k = 2J$", fontsize=7, color=MUTED, ha="left", va="top")
    b.set(xlabel="$L$", ylabel=r"$h_k/J$ at breakup", ylim=(0.38, 2.42))
    panel(b, "b", r"$\rho$ = 0.1, $W$ = 8")
    fig.legend(handles=hs, loc="outside upper left", ncol=6, handlelength=1.8, columnspacing=1.1)
    c = ax[2]
    for name, col, lab in (("lines_l20", ECOL[20], "$J>0$, [10]"), ("lines_l20_11", OI["black"], "$J>0$, [11]\n(= $J<0$, [11])"),
                           ("jneg_l20_10", OI["sky"], "$J<0$, [10]")):
        d = B[name]
        t = d["sizes"]
        Ls = sorted(t, key=int)
        c.errorbar([int(L) for L in Ls], [t[L]["hk_b"] for L in Ls], [t[L]["err"] / d["s_eff"] for L in Ls], fmt="o-",
                   color=col, ms=3.4, lw=1.0, label=lab, **EB)
    log2_L_axis(c, Ls4)
    c.text(140, 2.86, "local flip at $h_k = 3|J|$", fontsize=7, color=MUTED, va="top")
    c.set(xlabel="$L$", ylabel=r"$h_k/J$ at breakup", ylim=(0.4, 3.15))
    c.legend(loc="center right", bbox_to_anchor=(1.0, 0.54))
    panel(c, "c", "$\\ell$ = 20")
    save(fig, "fig05_lines.png")


# ------------------------------------------------------------------------------------------- fig 6: dilution ---------
def fig06():
    S1 = jload("stage1", "analysis", "s1_summary.json")["dilution"]
    DC = jload("stage1", "analysis", "dilution_cap.json")
    PS = (1.0, 0.9, 0.8, 0.7)
    LS = (128, 256, 512)
    tau = {p: DC["kappa"][str(p)] for p in PS}   # wall-tension ratio sigma_0(p)/sigma_0(1) (tau in the paper)
    am512 = {}
    for fam in ("gauss", "lines_l20"):
        R = [r for r in jsonl("stage1", "results_local", f"dil_{fam}_p1.0.jsonl") if r["L"] == 512]
        am512[(fam, 1.0)] = (np.array(R[0]["grid_Deff"]), np.array([r["am"] for r in R]).mean(0))
        for p in PS[1:]:
            d = S1[f"dil_{fam}_p{p}"]["sizes"]["512"]
            am512[(fam, p)] = (np.array(d["grid"]), np.array(d["am"]))
    FAMS = (("gauss", "o", "-", "points"), ("lines_l20", "s", "--", "kink lines, $\\ell$ = 20"))
    fig = newfig(2.1)
    ax = fig.subplots(1, 3)
    a = ax[0]
    DMAX_LINES = 2.0  # beyond it the degenerate kink-line ground states make |m| depend on the solver's tie-break
    for fam, mk, ls, lab in FAMS:
        for p in PS:
            g, m = am512[(fam, p)]
            keep = g <= DMAX_LINES + 1e-9 if fam != "gauss" else np.ones(g.size, bool)
            a.plot(g[keep], m[keep], color=PCOL[p], ls=ls, lw=1.0)
    a.set_xscale("log")
    a.set(xlim=(0.04, 2.3), ylim=(-0.02, 1.03), xlabel=r"$\Delta_{\rm eff}/J$ (per occupied site)",
          ylabel=r"$\langle|\mathrm{ee}_s|\rangle$, largest cluster")
    panel(a, "a", "$L$ = 512, $T$ = 0")
    b = ax[1]
    xl = np.log(np.geomspace(100, 650.0, 200))  # dense: a line in ln L is curved on the log y-axis
    for fam, mk, ls, lab in FAMS:
        for p in PS:
            d5 = np.array([DC[fam]["d5"][str(p)][str(L)] for L in LS])
            y, e = 1 / d5[:, 0] ** 2, 2 * d5[:, 1] / d5[:, 0] ** 3
            b.errorbar(np.log(LS), y, e, fmt=mk, color=PCOL[p], mfc=PCOL[p] if fam == "gauss" else "white", mew=0.9,
                       ms=3.6, **EB)
            A, C = DC[fam]["A"][str(p)][0], DC[fam]["C"][str(p)]
            b.plot(xl, (xl - np.log(C)) / A, color=PCOL[p], ls=ls, lw=0.9)
    b.set_yscale("log")
    b.set_xticks(np.log(LS))
    b.set_xticklabels([str(L) for L in LS])
    b.set_xticks([], minor=True)
    b.set(xlabel="$L$", ylabel=r"$J^2/\Delta_b^2$", xlim=(xl[0], xl[-1]))
    panel(b, "b", "5 % domain criterion")
    c = ax[2]
    pp = np.array(PS)
    for fam, mk, ls, lab in FAMS:
        r = np.array([DC[fam]["ratio"][str(p)] for p in PS])
        c.errorbar(pp + (0.006 if fam != "gauss" else 0), r[:, 0], r[:, 1], fmt=mk, color=INK,
                   mfc=INK if fam == "gauss" else "white", mew=0.9, ms=3.8, **EB)
    tt = np.array([tau[p] for p in PS])
    hc = [Line2D([], [], marker="o", ls="none", color=INK, ms=3.8, label="$A(p)/A(1)$"),
          c.plot(pp, tt ** 2 / pp, "-", color=OI["purple"], lw=1.1, label=r"$\tau^2/p$")[0],
          c.plot(pp, tt ** 2, ":", color=GREY, lw=1.0, label=r"$\tau^2$")[0],
          c.plot(pp, tt, "^", color=GREY, ms=3.8, label=r"$\tau$")[0]]
    c.set_yscale("log")
    c.set(ylim=(0.008, 1.5), xlabel="site occupation $p$", ylabel="ratio to $p$ = 1")
    c.legend(handles=hc, loc="lower right", handlelength=1.4)
    panel(c, "c", "breakup exponent")
    hs = [Line2D([], [], color=PCOL[p], lw=1.4, label=f"$p$ = {p}") for p in PS]
    hs += [Line2D([], [], color=INK, ls="-", marker="o", ms=3.6, lw=1.0, label="points"),
           Line2D([], [], color=INK, ls="--", marker="s", mfc="white", ms=3.6, lw=1.0, label="kink lines, $\\ell$ = 20")]
    fig.legend(handles=hs, loc="outside upper center", ncol=6, handlelength=1.9, columnspacing=1.2)
    save(fig, "fig06_dilution.png")


# ------------------------------------------------------------------------------- fig 7: T = 0 field response ---------
def fig07():
    S1 = jload("stage1", "analysis", "s1_summary.json")
    AL, AM = S1["amplification_log"], S1["amplification"]
    fig = newfig(3.95)
    gs = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0])]
    spec = (("amplog_gauss_D0.86", "a", f"points, {DEFF} = 0.86"), ("amplog_gauss_D1.15", "b", f"points, {DEFF} = 1.15"),
            ("amplog_dil_p0.8_D0.35", "c", f"$p$ = 0.8, {DEFF} = 0.35"),
            ("amplog_lines_l20_D0.86", "d", f"lines $\\ell$ = 20, {DEFF} = 0.86"))
    for a, (name, letter, desc) in zip(axes, spec):
        for L, d in sorted(AL[name].items(), key=lambda kv: int(kv[0])):
            Hp, mo, se = map(np.array, (d["H"], d["m_odd"], d["m_odd_se"]))
            a.fill_between(Hp, mo - se, mo + se, color=LCOL[int(L)], alpha=0.22, lw=0)
            a.plot(Hp, mo, "-o", ms=1.6, color=LCOL[int(L)], lw=0.9, label=f"$L$ = {L}")
        a.set_xscale("log")
        a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
        a.set(ylim=(-0.02, 1.03), xlabel="$H/J$")
        panel(a, letter, desc)
    for a in axes[1:3]:
        a.set_yticklabels([])
    axes[0].set_ylabel(r"$\mathrm{ee}_s = m_{\rm odd}(H)$")
    axes[3].set_ylabel(r"$\mathrm{ee}_s = m_{\rm odd}(H)$")
    axes[0].legend(loc="upper left", handlelength=1.2)
    e = fig.add_subplot(gs[1, 1])
    sty = (("amp_gauss_D0.86", OI["black"], f"points, {DEFF} = 0.86"),
           ("amp_gauss_D1.15", GREY, f"points, {DEFF} = 1.15"),
           ("amp_dil_p0.8_D0.35", OI["purple"], f"$p$ = 0.8, points, {DEFF} = 0.35"),
           ("amp_lines_l20_D0.86", OI["sky"], f"lines $\\ell$ = 20, {DEFF} = 0.86"))
    hl = []
    coerc = {}
    for name, col, lab in sty:
        Lm = max(AM[name], key=int)
        d = AM[name][Lm]
        e.plot(d["H_sethna"], d["m_up"], color=col, lw=1.0)
        e.plot(d["H_sethna"], d["m_down"], color=col, lw=1.0, ls="--")
        hl.append(Line2D([], [], color=col, lw=1.4, label=lab))
        coerc[name] = (int(Lm), d["Hc_down"], d["Hc_up"])
    e.set(xlim=(-4, 4), ylim=(-1.08, 1.08), xlabel="$H/J$", ylabel=r"$m = \mathrm{ee}_s$")
    e.set_xticks([-4, -2, 0, 2, 4])
    panel(e, "e", "Sethna branches")
    f = fig.add_subplot(gs[1, 2])
    f.axis("off")
    hl += [Line2D([], [], color=INK, lw=1.0, label="increasing $H$"),
           Line2D([], [], color=INK, lw=1.0, ls="--", label="decreasing $H$")]
    f.legend(handles=hl, loc="center left", bbox_to_anchor=(-0.08, 0.5), handlelength=1.8, labelspacing=0.5,
             title=f"panel (e), $L$ = {max(v[0] for v in coerc.values())}", alignment="left")
    save(fig, "fig07_response.png")
    return coerc


# ---------------------------------------------------------------------------- fig 8: finite-T kink lines (TI) --------
def _plain_cold(cfg, L, ks):
    path = os.path.join(ROOT, "stage2", "results_hpc", "main.jsonl")
    if not os.path.exists(path):
        return None
    T, am = None, []
    tag = f'"{cfg}"'
    for x in open(path):
        if tag not in x or '"cold"' not in x:
            continue
        r = json.loads(x)
        if r["config"] == cfg and r["L"] == L and r["start"] == "cold" and r["k"] in ks:
            T = r["T"]
            am.append(r["am"])
    return (np.array(T), np.mean(am, 0)) if am else None


FIG08_EXTRA = (os.path.join(ROOT, "stage2", "analysis_pt128x", "ti_summary.json"),  # L = 128, ladder to T = 0.8
               os.path.join(ROOT, "stage2", "analysis_pt256", "ti_summary.json"))   # L = 256


def fig08(summary=os.path.join(ROOT, "stage2", "analysis", "ti_summary.json"), extra=FIG08_EXTRA,
          out="fig08_finite_T_lines.png"):
    """Kink-line columns (Delta_eff 1.1, 1.3; p = 1) of stage2/ti_analyze.py's figure. Top: equilibrium <|m|>(T) from
    PT + TI (solid, errors; band where the T = 0 entropy is unknown) with the plain cold starts (dashed, same
    realisations, stage2/results_hpc/main.jsonl). Bottom: fraction of realisations with equilibrium <|m|> >= 0.8.
    `extra`: further ti_summary.json files (same format, written with TI_OUT), applied in order: a (config, L) cell in
    them replaces the one in `summary` (the extended-ladder L = 128 run supersedes the first) or adds a size (L = 256)."""
    S = json.load(open(summary))
    PC_, PR = dict(S["per_config"]), dict(S["per_realisation"])
    for f in ([extra] if isinstance(extra, str) else (extra or ())):
        if os.path.exists(f):
            E = json.load(open(f))
            PC_.update(E["per_config"])
            PR.update(E["per_realisation"])
    cfgs = ("main_lines_l20_p1.0_D1.1", "main_lines_l20_p1.0_D1.3")
    fig = newfig(3.85)
    ax = fig.subplots(2, 2, sharex=True)
    Ls_seen, tmin = set(), 1.5
    for j, cfg in enumerate(cfgs):
        series = [(L, PC_[f"{cfg}|{L}"], L <= 128) for L in (32, 64, 128, 256) if f"{cfg}|{L}" in PC_]
        for L, s, base in series:
            col = LCOL.get(L, OI["verm"])
            T = np.array(s["T"])
            tmin = min(tmin, T.min())
            Ls_seen.add(L)
            if np.any(np.array(s["am_hi"]) - np.array(s["am_lo"]) > 1e-4):
                ax[0, j].fill_between(T, s["am_lo"], s["am_hi"], color=col, alpha=0.18, lw=0)
            ax[0, j].errorbar(T, s["am"], s["am_se"], fmt="-o", ms=1.8, lw=1.0, color=col, **EB)
            ax[1, j].plot(T, s["f_ord"], "-", color=col, lw=1.1)
            if base:
                ks = {int(k.split("|")[2]) for k in PR if k.startswith(f"{cfg}|{L}|")}
                pc = _plain_cold(cfg, L, ks)
                if pc is not None:
                    keep = pc[0] <= T.max() + 0.06
                    ax[0, j].plot(pc[0][keep], pc[1][keep], "--", color=col, lw=0.9)
        D = cfg.split("_D")[-1]
        panel(ax[0, j], "ab"[j], f"kink lines $\\ell$ = 20, {DEFF} = {D}")
        panel(ax[1, j], "cd"[j])
        ax[0, j].set_ylim(0, 1.02)
        ax[1, j].set_ylim(-0.02, 1.02)
        ax[1, j].set_xlabel("$k_BT/J$")
    ax[0, 0].set_xlim(tmin - 0.04, 2.24)
    ax[0, 0].set_ylabel(r"$\langle|m|\rangle$")
    ax[1, 0].set_ylabel(r"fraction with $\langle|m|\rangle \geq 0.8$")
    for a in (ax[0, 1], ax[1, 1]):
        a.set_yticklabels([])
    hs = [Line2D([], [], color=LCOL.get(L, OI["verm"]), lw=1.4, label=f"$L$ = {L}") for L in sorted(Ls_seen)]
    hs += [Line2D([], [], color=INK, lw=1.0, marker="o", ms=1.8, label="equilibrium (PT + TI)"),
           Line2D([], [], color=INK, lw=0.9, ls="--", label="plain cold start")]
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs), handlelength=1.8, columnspacing=1.1)
    save(fig, out)


def fig08_wall():
    """Fig. 8 of the revision: walled runs (stage2/analysis_wall/wall_summary.json), L = 32, 64, 128; same layout as fig08."""
    S = jload("stage2", "analysis_wall", "wall_summary.json")
    fig = newfig(3.85)
    ax = fig.subplots(2, 2, sharex=True)
    for j, D in enumerate(("1.1", "1.3")):
        cfg = f"main_lines_l20_p1.0_D{D}"
        for L in (32, 64, 128):
            s, col = S[f"{cfg}|{L}"], LCOL[L]
            T = np.array(s["T"])
            if np.any(np.array(s["am_hi"]) - np.array(s["am_lo"]) > 1e-4):
                ax[0, j].fill_between(T, s["am_lo"], s["am_hi"], color=col, alpha=0.18, lw=0)
            ax[0, j].errorbar(T, s["am"], s["am_se"], fmt="-o", ms=1.8, lw=1.0, color=col, **EB)
            ax[1, j].plot(T, s["f_ord"], "-", color=col, lw=1.1)
            pc = _plain_cold(cfg, L, set(range(s["n"])))
            keep = pc[0] <= T.max() + 0.06
            ax[0, j].plot(pc[0][keep], pc[1][keep], "--", color=col, lw=0.9)
        panel(ax[0, j], "ab"[j], f"kink lines $\\ell$ = 20, {DEFF} = {D}")
        panel(ax[1, j], "cd"[j])
        ax[0, j].set_ylim(0, 1.02)
        ax[1, j].set_ylim(-0.02, 1.02)
        ax[1, j].set_xlabel("$k_BT/J$")
    ax[0, 0].set_xlim(0.76, 2.24)
    ax[0, 0].set_ylabel(r"$\langle|m|\rangle$")
    ax[1, 0].set_ylabel(r"fraction with $\langle|m|\rangle \geq 0.8$")
    for a in (ax[0, 1], ax[1, 1]):
        a.set_yticklabels([])
    hs = [Line2D([], [], color=LCOL[L], lw=1.4, label=f"$L$ = {L}") for L in (32, 64, 128)]
    hs += [Line2D([], [], color=INK, lw=1.0, marker="o", ms=1.8, label="equilibrium (PT + TI)"),
           Line2D([], [], color=INK, lw=0.9, ls="--", label="plain cold start")]
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs), handlelength=1.8, columnspacing=1.1)
    save(fig, "fig08_finite_T_lines.png")


# ----------------------------------------------------------------------------------------- fig 9: above T_c ----------
def fig09():
    S2 = jload("stage2", "analysis", "s2_summary.json")
    AMP = {tuple(k.split("|")): v for k, v in S2["amp"].items()}
    fig = newfig(2.1)
    ax = fig.subplots(1, 2)
    a = ax[0]
    out = {}
    for fam, ls, mk in (("gauss", "-", "o"), ("lines_l20", "--", "s")):
        for p, col in PCOL.items():
            Ds = sorted({float(k[2]) for k in AMP if k[0] == fam and float(k[1]) == p and k[3] == "128"})
            if not Ds:
                continue
            key = lambda D: (fam, str(p), str(D), "128")  # noqa: E731
            y = [AMP[key(D)]["chi"][-1] for D in Ds]
            e = [AMP[key(D)]["se"][-1] for D in Ds]
            a.errorbar(Ds, y, e, fmt=ls + mk, ms=3.4, lw=1.0, color=col, mfc=col if fam == "gauss" else "white",
                       mew=0.9, **EB)
            out[(fam, p)] = dict(zip(Ds, y))
    a.set(xlabel=r"$\Delta_{\rm eff}/J$", ylabel=r"$\chi = d\,\mathrm{ee}_s/d\,\mathrm{ee}_g$ at $\mathrm{ee}_g = 0$",
          ylim=(0, 8.0), xlim=(-0.06, 1.56))
    hs = [Line2D([], [], color=PCOL[p], lw=1.4, label=f"$p$ = {p}") for p in PCOL]
    hs += [Line2D([], [], color=INK, ls="-", marker="o", ms=3.4, lw=1.0, label="points"),
           Line2D([], [], color=INK, ls="--", marker="s", mfc="white", ms=3.4, lw=1.0, label="kink lines")]
    a.legend(handles=[hs[0], hs[3], hs[1], hs[4], hs[2], hs[5]], loc="lower left", ncol=3, handlelength=1.5,
             columnspacing=0.8, borderaxespad=0.1)
    panel(a, "a", "$k_BT/J$ = 3.31, $L$ = 128")
    b = ax[1]
    cmap = plt.get_cmap("viridis")
    DCOL = {0.0: cmap(0.0), 1.1: cmap(0.62)}
    g = np.linspace(-0.45, 0.7, 50)
    b.plot(g, g, color=GREY, lw=0.8, ls="--")
    b.axhline(0, color=GREY, lw=0.5)
    b.axvline(0, color=GREY, lw=0.5)
    for k, e in sorted(S2["ees"].items()):
        p, D = map(float, k.split("|"))
        if D not in DCOL:
            continue
        b.errorbar(e["eeg"], e["ees"], e["se"], fmt=("-o" if p == 1.0 else ":D"), ms=3.0, lw=1.0, color=DCOL[D],
                   mfc=DCOL[D] if p == 1.0 else "white", mew=0.9, **EB)
    b.set(xlabel=r"gas-phase $\mathrm{ee}_g$", ylabel=r"surface $\mathrm{ee}_s$", xlim=(-0.45, 0.7), ylim=(-1.0, 1.02))
    hd = [Line2D([], [], color=DCOL[D], lw=1.4, label=f"{D:g}") for D in DCOL]
    lg = b.legend(handles=hd, loc="upper left", title=DEFF, handlelength=1.3, alignment="left")
    b.add_artist(lg)
    hp = [Line2D([], [], color=INK, ls="-", marker="o", ms=3.0, lw=1.0, label="$p$ = 1"),
          Line2D([], [], color=INK, ls=":", marker="D", mfc="white", ms=3.0, lw=1.0, label="$p$ = 0.8"),
          Line2D([], [], color=GREY, ls="--", lw=0.8, label="no amplification")]
    b.legend(handles=hp, loc="lower right", handlelength=1.8)
    panel(b, "b", "Gaussian points, $L$ = 128")
    save(fig, "fig09_above_Tc.png")
    return out


# ================================================================ revision 1: shortened figures (2026-12-22) ========
def fig03_r1():
    """Breakup: old Fig. 4a, b (point fields) and Fig. 5a, b (kink lines) in one 2 x 2 figure."""
    S1 = jload("stage1", "analysis", "s1_summary.json")
    B = S1["breakup"]
    g1 = jload("pilot", "results", "g1_summary.json")["sizes"]
    rows = jsonl("stage1", "results_hpc", "gauss.jsonl")
    fig = newfig(3.45)
    ax = fig.subplots(2, 2)
    a = ax[0, 0]
    x = np.linspace(0.45, 1.22, 500)
    for L in sorted({r["L"] for r in rows}):
        v = np.array([r["deff_star"] for r in rows if r["L"] == L])
        a.plot(x, [np.mean(v > xx) for xx in x], color=LCOL[L], lw=1.1, label=f"$L$ = {L}")
    a.axhline(0.5, color=GREY, lw=0.6, ls=":")
    a.set(xlabel=r"$\Delta/J$", ylabel=r"$P_{\rm FM}$", xlim=(0.42, 1.24), ylim=(-0.03, 1.05))
    a.legend(loc="upper right", handlelength=1.2)
    panel(a, "a", "Gaussian point fields")
    b = ax[0, 1]
    hm = []
    for name, col, lab in (("gauss", OI["blue"], "Gaussian points"), ("kinks_r0.3", OI["verm"], r"point kinks, $\rho$ = 0.3")):
        t = B[name]["sizes"]
        Ls = sorted(t, key=int)
        hm.append(b.errorbar([1 / t[L]["Delta_b"] ** 2 for L in Ls], [int(L) for L in Ls],
                             xerr=[2 * t[L]["err"] / t[L]["Delta_b"] ** 3 for L in Ls], fmt="o", color=col, ms=3.8,
                             label=lab, zorder=3, **EB))
    hm.append(b.plot([1 / v["delta_b"] ** 2 for v in g1.values()], [int(k) for k in g1], "s", mfc="none", mew=0.8,
                     color=GREY, ms=3.4, label="pilot, $L$ = 16\u2013362")[0])
    fit = B["gauss"]["fit"]
    xx = np.linspace(0.6, 4.2, 100)
    hf = b.plot(xx, fit["C"] * np.exp(fit["A"] * xx), color=OI["blue"], lw=0.9, label=f"fit $L \\geq$ 128: $A$ = {fit['A']:.2f}")
    b.set_yscale("log")
    b.set(xlim=(0.6, 2.9), ylim=(10, 2500), xlabel=r"$J^2/\Delta_b^2$", ylabel="$L_b$")
    b.add_artist(b.legend(handles=hm, loc="upper left", handlelength=1.0))
    b.legend(handles=hf, loc="lower right", handlelength=1.6)
    panel(b, "b", "point fields")
    Ls4 = [128, 256, 512, 1024]
    c, d = ax[1]
    t = B["gauss"]["sizes"]
    Ls = sorted(t, key=int)
    hs = [c.plot([int(L) for L in Ls], [t[L]["Delta_b"] for L in Ls], "s--", color=GREY, mfc="white", mew=0.8, ms=3.4, lw=0.9,
                 label="Gaussian")[0]]
    for ell in (1, 5, 10, 20, 50):
        q = B[f"lines_l{ell}"]
        t = q["sizes"]
        Ls = sorted(t, key=int)
        hs.append(c.errorbar([int(L) for L in Ls], [t[L]["Delta_b"] for L in Ls], [t[L]["err"] for L in Ls], fmt="o-",
                             color=ECOL[ell], ms=3.4, lw=1.0, label=f"$\\ell$ = {ell}", **EB))
        d.errorbar([int(L) for L in Ls], [t[L]["hk_b"] for L in Ls], [t[L]["err"] / q["s_eff"] for L in Ls], fmt="o-",
                   color=ECOL[ell], ms=3.4, lw=1.0, **EB)
    for z in (c, d):
        log2_L_axis(z, Ls4)
        z.set_xlabel("$L$")
    c.set(ylabel=r"$\Delta_{\rm eff}/J$ at breakup", ylim=(0.55, 2.08))
    c.legend(handles=hs, loc="upper right", ncol=2, handlelength=1.6)
    panel(c, "c", r"kinks on steps, $\rho$ = 0.1")
    d.axhline(2.0, color=GREY, lw=0.7, ls=":")
    d.text(1050, 2.04, "$h_k = 2J$", fontsize=7, color=MUTED, ha="right", va="bottom")
    d.set(ylabel=r"$h_k/J$ at breakup", ylim=(0.38, 2.42))
    panel(d, "d", "same data, kink field")
    save(fig, "fig03_breakup.png")


def fig05_r1():
    """T = 0 response: one broken and one unbroken layer (old Fig. 7a, d)."""
    AL = jload("stage1", "analysis", "s1_summary.json")["amplification_log"]
    fig = newfig(1.75)
    ax = fig.subplots(1, 2, sharey=True)
    for a, (name, letter, desc) in zip(ax, (("amplog_gauss_D0.86", "a", f"broken: points, {DEFF} = 0.86$J$"),
                                            ("amplog_lines_l20_D0.86", "b", f"mostly unbroken: lines, {DEFF} = 0.86$J$"))):
        for L, d in sorted(AL[name].items(), key=lambda kv: int(kv[0])):
            Hp, mo, se = map(np.array, (d["H"], d["m_odd"], d["m_odd_se"]))
            a.fill_between(Hp, mo - se, mo + se, color=LCOL[int(L)], alpha=0.22, lw=0)
            a.plot(Hp, mo, "-o", ms=1.6, color=LCOL[int(L)], lw=0.9, label=f"$L$ = {L}")
        a.set_xscale("log")
        a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1])
        a.set(ylim=(-0.02, 1.03), xlabel="$H/J$")
        panel(a, letter, desc)
    ax[0].set_ylabel(r"$\mathrm{ee}_s = m_{\rm odd}(H)$")
    ax[0].legend(loc="upper left", handlelength=1.2)
    save(fig, "fig05_response.png")


def fig06_r1():
    """Finite T, kink lines at Delta_eff = 1.1: old Fig. 8a, c (walled runs)."""
    S = jload("stage2", "analysis_wall", "wall_summary.json")
    fig = newfig(1.95)
    a, c = fig.subplots(1, 2, sharex=True)
    cfg = "main_lines_l20_p1.0_D1.1"
    for L in (32, 64, 128):
        s, col = S[f"{cfg}|{L}"], LCOL[L]
        T = np.array(s["T"])
        if np.any(np.array(s["am_hi"]) - np.array(s["am_lo"]) > 1e-4):
            a.fill_between(T, s["am_lo"], s["am_hi"], color=col, alpha=0.18, lw=0)
        a.errorbar(T, s["am"], s["am_se"], fmt="-o", ms=1.8, lw=1.0, color=col, **EB)
        c.plot(T, s["f_ord"], "-", color=col, lw=1.1)
        pc = _plain_cold(cfg, L, set(range(s["n"])))
        keep = pc[0] <= T.max() + 0.06
        a.plot(pc[0][keep], pc[1][keep], "--", color=col, lw=0.9)
    panel(a, "a")
    panel(c, "b")
    a.set(ylim=(0, 1.02), xlabel="$k_BT/J$", xlim=(0.76, 2.24), ylabel=r"$\langle|m|\rangle$")
    c.set(ylim=(-0.02, 1.02), xlabel="$k_BT/J$", ylabel=r"fraction with $\langle|m|\rangle \geq 0.8$")
    hs = [Line2D([], [], color=LCOL[L], lw=1.4, label=f"$L$ = {L}") for L in (32, 64, 128)]
    hs += [Line2D([], [], color=INK, lw=1.0, marker="o", ms=1.8, label="equilibrium"),
           Line2D([], [], color=INK, lw=0.9, ls="--", label="plain cold start")]
    fig.legend(handles=hs, loc="outside upper center", ncol=len(hs), handlelength=1.8, columnspacing=1.1)
    save(fig, "fig06_finite_T.png")


def fig04_r1():
    S1 = jload("stage1", "analysis", "s1_summary.json")["dilution"]
    DC = jload("stage1", "analysis", "dilution_cap.json")
    PS = (1.0, 0.9, 0.8, 0.7)
    LS = (128, 256, 512)
    tau = {p: DC["kappa"][str(p)] for p in PS}   # wall-tension ratio sigma_0(p)/sigma_0(1) (tau in the paper)
    am512 = {}
    for fam in ("gauss", "lines_l20"):
        R = [r for r in jsonl("stage1", "results_local", f"dil_{fam}_p1.0.jsonl") if r["L"] == 512]
        am512[(fam, 1.0)] = (np.array(R[0]["grid_Deff"]), np.array([r["am"] for r in R]).mean(0))
        for p in PS[1:]:
            d = S1[f"dil_{fam}_p{p}"]["sizes"]["512"]
            am512[(fam, p)] = (np.array(d["grid"]), np.array(d["am"]))
    FAMS = (("gauss", "o", "-", "points"), ("lines_l20", "s", "--", "kink lines, $\\ell$ = 20"))
    fig = newfig(1.95)
    ax = fig.subplots(1, 3)
    a = ax[0]
    DMAX_LINES = 2.0  # beyond it the degenerate kink-line ground states make |m| depend on the solver's tie-break
    for fam, mk, ls, lab in FAMS:
        for p in PS:
            g, m = am512[(fam, p)]
            keep = g <= DMAX_LINES + 1e-9 if fam != "gauss" else np.ones(g.size, bool)
            a.plot(g[keep], m[keep], color=PCOL[p], ls=ls, lw=1.0)
    a.set_xscale("log")
    a.set(xlim=(0.04, 2.3), ylim=(-0.02, 1.03), xlabel=r"$\Delta_{\rm eff}/J$ (per occupied site)",
          ylabel=r"$\langle|\mathrm{ee}_s|\rangle$, largest cluster")
    panel(a, "a", "$L$ = 512, $T$ = 0")
    b = ax[1]
    xl = np.log(np.geomspace(100, 650.0, 200))  # dense: a line in ln L is curved on the log y-axis
    for fam, mk, ls, lab in FAMS:
        for p in PS:
            d5 = np.array([DC[fam]["d5"][str(p)][str(L)] for L in LS])
            y, e = 1 / d5[:, 0] ** 2, 2 * d5[:, 1] / d5[:, 0] ** 3
            b.errorbar(np.log(LS), y, e, fmt=mk, color=PCOL[p], mfc=PCOL[p] if fam == "gauss" else "white", mew=0.9,
                       ms=3.6, **EB)
            A, C = DC[fam]["A"][str(p)][0], DC[fam]["C"][str(p)]
            b.plot(xl, (xl - np.log(C)) / A, color=PCOL[p], ls=ls, lw=0.9)
    b.set_yscale("log")
    b.set_xticks(np.log(LS))
    b.set_xticklabels([str(L) for L in LS])
    b.set_xticks([], minor=True)
    b.set(xlabel="$L$", ylabel=r"$J^2/\Delta_b^2$", xlim=(xl[0], xl[-1]))
    panel(b, "b", "5 % domain criterion")
    c = ax[2]
    pp = np.array(PS)
    for fam, mk, ls, lab in FAMS:
        r = np.array([DC[fam]["ratio"][str(p)] for p in PS])
        c.errorbar(pp + (0.006 if fam != "gauss" else 0), r[:, 0], r[:, 1], fmt=mk, color=INK,
                   mfc=INK if fam == "gauss" else "white", mew=0.9, ms=3.8, **EB)
    tt = np.array([tau[p] for p in PS])
    hc = [Line2D([], [], marker="o", ls="none", color=INK, ms=3.8, label="$A(p)/A(1)$"),
          c.plot(pp, tt ** 2 / pp, "-", color=OI["purple"], lw=1.1, label=r"$\tau^2/p$")[0],
          c.plot(pp, tt ** 2, ":", color=GREY, lw=1.0, label=r"$\tau^2$")[0],
          c.plot(pp, tt, "^", color=GREY, ms=3.8, label=r"$\tau$")[0]]
    c.set_yscale("log")
    c.set(ylim=(0.008, 1.5), xlabel="site occupation $p$", ylabel="ratio to $p$ = 1")
    c.legend(handles=hc, loc="lower right", handlelength=1.4)
    panel(c, "c", "breakup exponent")
    hs = [Line2D([], [], color=PCOL[p], lw=1.4, label=f"$p$ = {p}") for p in PS]
    hs += [Line2D([], [], color=INK, ls="-", marker="o", ms=3.6, lw=1.0, label="points"),
           Line2D([], [], color=INK, ls="--", marker="s", mfc="white", ms=3.6, lw=1.0, label="kink lines, $\\ell$ = 20")]
    fig.legend(handles=hs, loc="outside upper center", ncol=6, handlelength=1.9, columnspacing=1.2)
    save(fig, "fig04_dilution.png")


def fig07_r1():
    S2 = jload("stage2", "analysis", "s2_summary.json")
    AMP = {tuple(k.split("|")): v for k, v in S2["amp"].items()}
    fig = newfig(2.0)
    ax = fig.subplots(1, 2)
    a = ax[0]
    out = {}
    for fam, ls, mk in (("gauss", "-", "o"), ("lines_l20", "--", "s")):
        for p, col in PCOL.items():
            Ds = sorted({float(k[2]) for k in AMP if k[0] == fam and float(k[1]) == p and k[3] == "128"})
            if not Ds:
                continue
            key = lambda D: (fam, str(p), str(D), "128")  # noqa: E731
            y = [AMP[key(D)]["chi"][-1] for D in Ds]
            e = [AMP[key(D)]["se"][-1] for D in Ds]
            a.errorbar(Ds, y, e, fmt=ls + mk, ms=3.4, lw=1.0, color=col, mfc=col if fam == "gauss" else "white",
                       mew=0.9, **EB)
            out[(fam, p)] = dict(zip(Ds, y))
    a.set(xlabel=r"$\Delta_{\rm eff}/J$", ylabel=r"$\chi = d\,\mathrm{ee}_s/d\,\mathrm{ee}_g$ at $\mathrm{ee}_g = 0$",
          ylim=(0, 8.0), xlim=(-0.06, 1.56))
    hs = [Line2D([], [], color=PCOL[p], lw=1.4, label=f"$p$ = {p}") for p in PCOL]
    hs += [Line2D([], [], color=INK, ls="-", marker="o", ms=3.4, lw=1.0, label="points"),
           Line2D([], [], color=INK, ls="--", marker="s", mfc="white", ms=3.4, lw=1.0, label="kink lines")]
    a.legend(handles=[hs[0], hs[3], hs[1], hs[4], hs[2], hs[5]], loc="lower left", ncol=3, handlelength=1.5,
             columnspacing=0.8, borderaxespad=0.1)
    panel(a, "a", "$k_BT/J$ = 3.31, $L$ = 128")
    b = ax[1]
    cmap = plt.get_cmap("viridis")
    DCOL = {0.0: cmap(0.0), 1.1: cmap(0.62)}
    g = np.linspace(-0.45, 0.7, 50)
    b.plot(g, g, color=GREY, lw=0.8, ls="--")
    b.axhline(0, color=GREY, lw=0.5)
    b.axvline(0, color=GREY, lw=0.5)
    for k, e in sorted(S2["ees"].items()):
        p, D = map(float, k.split("|"))
        if D not in DCOL:
            continue
        b.errorbar(e["eeg"], e["ees"], e["se"], fmt=("-o" if p == 1.0 else ":D"), ms=3.0, lw=1.0, color=DCOL[D],
                   mfc=DCOL[D] if p == 1.0 else "white", mew=0.9, **EB)
    b.set(xlabel=r"gas-phase $\mathrm{ee}_g$", ylabel=r"surface $\mathrm{ee}_s$", xlim=(-0.45, 0.7), ylim=(-1.0, 1.02))
    hd = [Line2D([], [], color=DCOL[D], lw=1.4, label=f"{D:g}") for D in DCOL]
    lg = b.legend(handles=hd, loc="upper left", title=DEFF, handlelength=1.3, alignment="left")
    b.add_artist(lg)
    b.plot(EXPT[:, 0], EXPT[:, 1], "s", ms=4.4, mfc="none", mec=OI["verm"], mew=1.0, zorder=5)
    hp = [Line2D([], [], color=OI["verm"], ls="none", marker="s", mfc="none", ms=4.4, label="Asp/Cu(111), exp."),
          Line2D([], [], color=INK, ls="-", marker="o", ms=3.0, lw=1.0, label="$p$ = 1"),
          Line2D([], [], color=INK, ls=":", marker="D", mfc="white", ms=3.0, lw=1.0, label="$p$ = 0.8"),
          Line2D([], [], color=GREY, ls="--", lw=0.8, label="no amplification")]
    b.legend(handles=hp, loc="lower right", handlelength=1.8)
    panel(b, "b", "Gaussian points, $L$ = 128")
    save(fig, "fig07_above_Tc.png")
    return out


# figures of the revision (numbered as in the text); fig02 (stage1/snapshots_fig.py) and fig08 (stage3/regime_map.py) come from PAPER=1 runs
FIGS = dict(fig01=fig01, fig03=fig03_r1, fig04=fig04_r1, fig05=fig05_r1, fig06=fig06_r1, fig07=fig07_r1)
# figures of the submitted version, kept for the archive
OLD_FIGS = dict(old02=fig02, old04=fig04, old05=fig05, old06=fig06, old07=fig07, old08=fig08_wall, old08_submitted=fig08, old09=fig09)

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(f"font: {FAM}")
    for name in (sys.argv[1:] or FIGS):
        r = {**FIGS, **OLD_FIGS}[name]()
        if r:
            print(f"  {name} numbers: {r}")
