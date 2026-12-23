"""Independent check of the walled T*_m: layers whose OLD unwalled hot and cold PT agree at every T from the <|m|> = 0.8 crossing
upward give T*_m directly, without integration. Also the effect of the broken-ground-state layers on mean <|m|>."""
import glob, os, sys, numpy as np
from collections import defaultdict
R = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, R)
import ti_analyze_wall as W
old = defaultdict(dict)
for d in ("results_pt", "results_pt128x"):
    for r in W.rows(glob.glob(f"{R}{d}/pt.jsonl")): old[r["config"], r["L"], r["k"], d][r["start"]] = r
res = defaultdict(list); brk = defaultdict(list); seen = defaultdict(set)
for (c, L, k, d), q in sorted(old.items()):
    r = W.D.get((c, L, k), {})
    if len(r) < 3 or len(q) < 2: continue
    A = W.solve(r["ord"], r["high"], r["pt"]); x = np.array(q["hot"]["T"]); h, cc = (np.array(q[s]["am"]) for s in ("hot", "cold")); a = (h + cc) / 2
    g = (abs(h - cc) < .03) & (abs(np.array(q["hot"]["E"]) - np.array(q["cold"]["E"])) < .002); g = np.array([g[i:].all() for i in range(len(x))])
    seen[c, L].add(k); al = abs(r["ord"]["m_gs"]) >= .9
    if not al: brk[c, L] += list((np.interp(x, A["T"], A["am"]) - a)[g & (x >= A["T"][0])]); continue
    i = np.nonzero((a[:-1] >= .8) & (a[1:] < .8) & g[:-1])[0]
    if i.size: i = i[-1]; res[c, L].append((k, d, A["t"], x[i] + (a[i] - .8) * (x[i + 1] - x[i]) / (a[i] - a[i + 1])))
for key in sorted(seen):
    v = res[key]; e = np.array([w - u for *_, w, u in v])
    s = f"{key[0][-9:]} L={key[1]}: {len(v)} converged crossings among {len(seen[key])} layers"
    if len(v): s += f"; walled - direct T*_m: median {np.median(e):+.4f}, mean {e.mean():+.4f}, range {e.min():+.3f} {e.max():+.3f}; |diff|>0.03: " + ", ".join(f"k{k} {w:.3f}/{u:.3f}" for k, _, w, u in v if abs(w - u) > .03)
    if brk[key]: s += f"; broken-GS layers d<|m|> mean {np.mean(brk[key]):+.3f}"
    print(s)
