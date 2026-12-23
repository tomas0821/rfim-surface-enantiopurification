"""sigma(T) estimate against the walled T*_m (revision; L = 256 finite-T results dropped). Medians: analysis_wall/wall_summary.json; fits: Table 3."""
import json, os, numpy as np
from scipy.optimize import brentq
S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis_wall", "wall_summary.json")))
s2 = lambda T: 1.0 if T <= 0 else (1 + .5 * T * np.log(np.tanh(1 / T))) ** 2
F = {"lines": (2.26, 46.9), "gauss": (1.87, 7.2)}
for k, v in S.items():
    c, L = k.split("|"); L = int(L); fam = "lines" if "lines" in c else "gauss"; D = float(c.split("_D")[1]); A, C = F[fam]
    if L == 32: continue
    f = lambda T: np.log(C) + A * s2(T) / D ** 2; Tm = v["median"]
    try: Te = brentq(lambda T: f(T) - np.log(L), 1e-3, 2.2691)
    except ValueError: Te = float("nan")
    print(f"{fam} D={D:4.2f} L={L:3d} T*_m={Tm:.3f}+-{v['median_se']:.3f} est={Te:.3f} est-meas={Te-Tm:+.2f}  L_b(est at T*_m)/L={np.exp(f(Tm))/L:.2f}  L_b(T=0)={np.exp(f(0)):.0f}  L_b(0)/L={np.exp(f(0))/L:.1f}")
for k, v in S.items():
    d = np.array(v["am_hi"]) - np.array(v["am_lo"]); i = d.argmax(); t = np.array(v["tstar_m"]); n = v["n"]
    print(k, "band max", round(d[i], 3), "at T", v["T"][i], "| at 1.5:", [round(float(np.interp(1.5, v["T"], v[q])), 3) for q in ("am_lo", "am", "am_hi")], "| IQR", np.percentile(t, [25, 75]).round(3), "| aligned", n - v["n_broken_gs"], "below", v["below_ladder"])
