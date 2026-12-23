"""Ladders for the walled rerun (IJMPC revision R2.6, R1.7): pt_ladders_x128.json plus main L = 64 lines extended to T = 0.8 and
weak lines Delta_eff 0.75, L = 128, to T = 1.2. Same rule as build_ladders_x128.py (kappa 0.8, ordered-branch sigma_E x 1.3)."""
import json, os
import numpy as np
S2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stage2")
LAD = json.load(open(os.path.join(S2, "pt_ladders_x128.json")))
EXT = {("main_lines_l20_p1.0_D1.1", 64): 0.8, ("main_lines_l20_p1.0_D1.3", 64): 0.8, ("weak_lines_l20_D0.75", 128): 1.2}
O = {}
for x in open(os.path.join(S2, "results_pt", "ti.jsonl")):
    r = json.loads(x)
    if r["branch"] == "ord" and (r["config"], r["L"]) in EXT: O.setdefault((r["config"], r["L"]), []).append(r)
for (c, L), lo in EXT.items():
    old = LAD[f"{c}|{L}"]["T"]; R = O[c, L]; To = np.array(R[0]["T"]); o = np.argsort(To)
    sg = R[0]["n_occ"] * np.sqrt(np.maximum(np.mean([np.array(r["E2"]) - np.array(r["E"]) ** 2 for r in R], 0), 1e-12)) * 1.3
    sig = lambda T: float(np.exp(np.interp(T, To[o], np.log(sg[o]))))
    lad = [lo]
    for t1 in [float(t) for t in To[o] if lo + 1e-9 < t < old[0] - 1e-9] + [old[0]]:
        t0 = lad[-1]; k = int(np.ceil((1 / t0 - 1 / t1) * max(sig(t0), sig(t1)) / 0.8))
        lad += [float(1 / b) for b in np.linspace(1 / t0, 1 / t1, k + 1)[1:]]
    new = [round(t, 6) for t in lad[:-1]] + list(old); assert all(b > a for a, b in zip(new, new[1:]))
    LAD[f"{c}|{L}"] = dict(T=new, kappa=0.8, note=f"extended to T = {lo}"); print(c, L, len(old), "->", len(new))
json.dump(LAD, open(os.path.join(S2, "pt_ladders_wall.json"), "w"), indent=1)
