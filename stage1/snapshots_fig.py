"""Ground-state snapshots at fixed Δ_eff (plan §6 figure 3): exact T = 0 ground states, L = 256, realisation k = 0 of
each Stage 1 config (same seeds as stage1.py, so these are the stored snapshot realisations).

Top row, all at Δ_eff = 1.05: Gaussian points; random-sign point kinks (ρ = 0.3, h_k = 1.92 J); kink lines ℓ = 5, 20, 50
along [10] (ρ = 0.1). Bottom row: kink lines at Δ_eff = 1.6, where they break at L = 256 (ℓ = 20 and 50 along [10],
ℓ = 20 along [11]); 20 % vacancies + Gaussian points at Δ_eff = 0.35 (ground state on the largest cluster, as in
Stage 1); decoupled terraces (J' = 0 across steps every W = 8 rows) + Gaussian points at Δ_eff = 1.05.
Run with the PyMaxflow venv:  ~/.venvs/rfim/bin/python stage1/snapshots_fig.py
Writes figures/stage1_snapshots.png and prints |m| and the minority fraction per panel.
PAPER=1: same ground states, drawn at print size for the manuscript (5.0 in wide, 3 x 4 grid, Arial 7-8 pt, 300 dpi)
-> manuscript/figures/fig03_snapshots.png (style as manuscript/paper_figures.py).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import stage1 as S  # noqa: E402
import disorder as D  # noqa: E402
from rfim_gs import ground_state, largest_cluster, square_bonds  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

L, K = 256, 0
PANELS = [("gauss", "Gaussian point fields", 1.05), ("kinks_r0.3", "random-sign point kinks, ρ = 0.3", 1.05),
          ("lines_l5", "kink lines ℓ = 5 [10]", 1.05), ("lines_l20", "kink lines ℓ = 20 [10]", 1.05),
          ("lines_l50", "kink lines ℓ = 50 [10]", 1.05),
          ("lines_l20", "kink lines ℓ = 20 [10]", 1.6), ("lines_l50", "kink lines ℓ = 50 [10]", 1.6),
          ("lines_l20_11", "kink lines ℓ = 20 [11]", 1.6), ("dil_gauss_p0.8", "20 % vacancies + point fields", 0.35),
          ("jp0.0_W8", "decoupled terraces (J′ = 0, W = 8)", 1.05)]
FIT = {"gauss": (1.873, 7.23), "kinks_r0.3": (1.867, 8.55), "lines_l5": (2.028, 20.2), "lines_l20": (2.258, 46.9),
       "lines_l50": (2.736, 68.9), "lines_l20_11": (2.858, 54.4)}
INK, MUTED = "#191919", "#666666"
# +1 / -1 enantiomer, vacancy, occupied but outside the largest cluster
CMAP = ListedColormap(["#f47230", "#257de0", "#ffffff", "#b8b8b8"])

PAPER = bool(os.environ.get("PAPER"))
if PAPER:  # print size for the manuscript (5.0 in wide, 3 x 4 grid, Arial 7-8 pt); computation unchanged
    import glob  # noqa: E402
    from matplotlib import font_manager as fm  # noqa: E402

    for _f in glob.glob(os.path.expanduser("~/.local/share/fonts/arial/*.ttf")):
        fm.fontManager.addfont(_f)
    _fam = "Arial" if any(f.name == "Arial" for f in fm.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [_fam, "DejaVu Sans"], "font.size": 7,
                         "mathtext.fontset": "custom" if _fam == "Arial" else "dejavusans", "mathtext.rm": _fam,
                         "mathtext.it": f"{_fam}:italic", "mathtext.bf": f"{_fam}:bold", "mathtext.fallback": "stixsans"})
    PW, GAPX, LM = 1.16, 0.1, 0.03            # panel width, column gap, left margin (in)
    TB, GAPY, TM = 0.44, 0.12, 0.03           # title block above each image, row gap, top margin (in)
    FW = 5.0
    FH = TM + 3 * (TB + PW) + 2 * GAPY + 0.03
    fig = plt.figure(figsize=(FW, FH))
    pos = [(r, c) for r in range(3) for c in range(4)]
    AX = [fig.add_axes([(LM + c * (PW + GAPX)) / FW, (FH - TM - (r + 1) * (TB + PW) - r * GAPY + 0) / FH, PW / FW, PW / FH])
          for r, c in pos[:len(PANELS)]]
    NAMES = ["Gaussian points", "point kinks, $\\rho$ = 0.3", "lines $\\ell$ = 5, [10]", "lines $\\ell$ = 20, [10]",
             "lines $\\ell$ = 50, [10]", "lines $\\ell$ = 20, [10]", "lines $\\ell$ = 50, [10]", "lines $\\ell$ = 20, [11]",
             "20 % vacancies", "decoupled terraces"]
else:
    fig, ax = plt.subplots(2, 5, figsize=(15, 8.4))
    AX = ax.ravel()
bonds = square_bonds(L)
for jp, (a, (name, ttl, DEFF)) in enumerate(zip(AX, PANELS)):
    cfg = S.CONFIGS[name]
    d = D.build(L, S.seed_of(cfg, L, K), **cfg["build"])
    z, J, occ = d.h, d.J, d.occ
    lam = DEFF / float(np.sqrt(d.meta["Delta_eff2"]))
    region = largest_cluster(L, occ, bonds) if not occ.all() else None
    s, _, _ = ground_state(L, lam * z, J=J, occ=region, bonds=bonds)
    img = np.where(s > 0, 1, 0).astype(int)
    if region is not None:
        img = np.where(~occ, 2, np.where(region, img, 3))
    reg = region if region is not None else np.ones(L * L, bool)
    m = s[reg].sum() / reg.sum()
    if m < 0:  # show the majority as the same colour in every panel
        img = np.where(img == 1, 0, np.where(img == 0, 1, img))
    a.imshow(img.reshape(L, L), cmap=CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
    a.set_xticks([])
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor(MUTED)
        sp.set_linewidth(0.6)
    sub = f"Δ_eff = {DEFF};  |m| = {abs(m):.2f}"
    if name in FIT:
        A, C = FIT[name]
        sub += f";  $L_b$ ≈ {C * np.exp(A / DEFF ** 2):.0f}"
    if cfg["build"]["field"] in ("kink_lines", "point_kinks"):
        sub += f"\n$h_k$ = {lam:.2f} J"
    if PAPER:  # three left-aligned lines: (letter) name / Delta_eff, |m| / L_b, h_k
        l3 = []
        if name in FIT:
            A, C = FIT[name]
            l3.append(f"$L_b$ ≈ {C * np.exp(A / DEFF ** 2):.0f}")
        if cfg["build"]["field"] in ("kink_lines", "point_kinks"):
            l3.append(f"$h_k$ = {lam:.2f}$J$")
        if name.startswith("jp0.0"):
            l3.append("$J'$ = 0, $W$ = 8")
        if name.startswith("dil_"):
            l3.append("point fields")
        lines = [f"$\\Delta_{{\\rm eff}}$ = {DEFF},  $|m|$ = {abs(m):.2f}", ", ".join(l3)]
        kw = dict(xycoords="axes fraction", textcoords="offset points", ha="left", va="baseline", color=INK,
                  annotation_clip=False)
        for i, t in enumerate(lines[::-1]):
            if t:
                a.annotate(t, xy=(0, 1), xytext=(0, 3.5 + 8.6 * i), fontsize=7, **kw)
        a.annotate(f"({'abcdefghij'[jp]})", xy=(0, 1), xytext=(0, 3.5 + 8.6 * 2), fontsize=8, fontweight="bold", **kw)
        a.annotate(NAMES[jp], xy=(0, 1), xytext=(15, 3.5 + 8.6 * 2), fontsize=7, **kw)
    else:
        a.set_title(f"{ttl}\n{sub}", fontsize=8.5, color=INK)
    print(f"{name:16s} D {DEFF:4.2f} |m| {abs(m):.3f}  minority {np.mean(s[reg] != np.sign(m)):.3f}  lambda {lam:.3f}")
handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec=MUTED, lw=0.5) for c in ("#257de0", "#f47230", "#ffffff", "#b8b8b8")]
LABELS = ["majority enantiomer", "minority enantiomer", "vacancy", "outside the largest cluster"]
if PAPER:  # legend in the two free slots of the last row
    x0 = (LM + 2 * (PW + GAPX)) / FW
    y0 = (FH - TM - 3 * (TB + PW) - 2 * GAPY) / FH
    lax = fig.add_axes([x0, y0, (2 * PW + GAPX) / FW, PW / FH])
    lax.axis("off")
    lax.legend(handles, LABELS, loc="center left", fontsize=7, frameon=False, handlelength=1.6, handleheight=1.1,
               labelspacing=0.6, title=f"$L$ = {L}, $T$ = 0, one realization per panel", title_fontsize=7,
               alignment="left")
else:
    fig.legend(handles, LABELS, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
if not PAPER:
    fig.suptitle(f"Exact ground states, T = 0, L = {L} (one realization each; L_b from the Stage 1 fits; Δ_eff² = ρℓh_k²). "
                 "Top: equal Δ_eff = 1.05. Bottom: kink lines where they break, dilution, decoupled terraces.",
                 fontsize=9.5, color=INK)
if PAPER:  # exactly 5.0 in wide: no tight bbox
    _out = os.path.join(ROOT, "manuscript", "figures", "fig03_snapshots.png")
    fig.savefig(_out, dpi=300, bbox_inches=None, facecolor="white")
    from PIL import Image  # noqa: E402

    Image.open(_out).convert("RGB").save(_out, dpi=(300, 300))  # opaque white, no alpha
    print(f"figure: manuscript/figures/fig03_snapshots.png ({FW:.2f} x {FH:.2f} in)")
else:
    fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.07, hspace=0.38, wspace=0.06)
    fig.savefig(os.path.join(ROOT, "figures", "stage1_snapshots.png"), dpi=200, bbox_inches=None)
    print("figure: figures/stage1_snapshots.png")
