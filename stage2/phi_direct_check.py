"""Phi by integration (walled) against ln[P/(1-P)] read directly from the unwalled hot PT: P from <|m|>, <E> and <q> between the walled averages of the
two regions. Uses layers whose unwalled PT made many round trips, at temperatures where P is measurable (0.05-0.95) and the regions differ."""
import glob, os, sys, numpy as np
from collections import defaultdict
R = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, R)
import ti_analyze_wall as W
old = {}
for d in ("results_pt", "results_pt128x"):
    for r in W.rows(glob.glob(f"{R}{d}/pt.jsonl")): old[r["config"], r["L"], r["k"], r["start"], d] = r
out = defaultdict(list); lay = defaultdict(set)
for (c, L, k, st, d), q in old.items():
    if (c, L, k) not in W.D or q["trips"] < 100: continue
    r = W.D[c, L, k]; A = W.solve(r["ord"], r["high"], r["pt"]); x = np.array(q["T"]); To = np.array(r["ord"]["T"]); s = np.argsort(To)
    for i, T in enumerate(x):
        if T < A["T"][0] - 1e-6: continue
        P = []
        for ob in ("am", "E", "q"):
            o_, b_ = np.interp(T, To[s], np.array(r["ord"][ob])[s]), np.interp(T, A["T"], r["pt"][ob])
            if abs(o_ - b_) > {"am": .3, "E": .03, "q": .5}[ob]: P.append((q[ob][i] - b_) / (o_ - b_))
        if len(P) == 3 and np.ptp(P) < .1 and .05 < np.mean(P) < .95:
            p = np.mean(P); out[c[-8:], L].append((k, st, T, np.log(p / (1 - p)), np.interp(T, A["T"], A["phi"]), min(q["trips"], 1e9)))
        lay[c[-8:], L].add(k)
for key, v in sorted(out.items()):
    per = defaultdict(list)
    for k, st, T, a, b, tr in v: per[k].append(b - a)
    m = np.array([np.mean(x) for x in per.values()]); ks = np.array(list(per))
    print(key, f"layers with >=100 round trips {len(lay[key])}, testable {len(m)}: Phi(integrated) - Phi(direct): median {np.median(m):+.2f}, IQR {np.percentile(m,25):+.2f} {np.percentile(m,75):+.2f}, |d|>2 in {np.sum(abs(m)>2)}: " + " ".join(f"k{a}:{b:+.1f}" for a, b in sorted(zip(ks, m), key=lambda z: -abs(z[1]))[:10] if abs(b) > 2))

# ---- which side is wrong? In a tempering run with n replicas trapped in the ordered region, the ordered occupations over the ladder sum to the
# integer n and, for n = 1, are distributed as exp(Phi_i); in equilibrium the sum is sum_i w_i with w_i from Phi and need not be an integer.
print("\nladder sum of P (unwalled), per half of the run (_w0: second quarter), against sum of w (walled)")
def Pam(q, r, A, suf=""):
    x = np.array(q["T"]); To = np.array(r["ord"]["T"]); s = np.argsort(To); m = x >= A["T"][0] - 1e-6; x = x[m]
    o_, b_ = np.interp(x, To[s], np.array(r["ord"]["am"])[s]), np.interp(x, A["T"], r["pt"]["am"]); g = abs(o_ - b_) > .3
    P = np.where(g, (np.array(q["am" + suf])[m] - b_) / np.where(g, o_ - b_, 1), 0); return x[g], np.clip(P[g], 0, 1), np.interp(x[g], A["T"], A["w"]), np.interp(x[g], A["T"], A["phi"])
fr = defaultdict(list)
for key, v in sorted(out.items()):
    per = defaultdict(list)
    for k, st, T, a, b, tr in v: per[k].append(b - a)
    for k, z in per.items():
        c = [n for n in {kk[0] for kk in W.D} if n.endswith(key[0])][0]; r = W.D[c, key[1], k]; A = W.solve(r["ord"], r["high"], r["pt"]); bad = abs(np.mean(z)) > 2; txt = []
        for d in ("results_pt", "results_pt128x"):
            for st in ("hot", "cold"):
                q = old.get((c, key[1], k, st, d))
                if q is None: continue
                x, P, w, ph = Pam(q, r, A); P0 = Pam(q, r, A, "_w0")[1]; S = P.sum(); fr[key[1], "outlier" if bad else "agree"].append(abs(S - round(S)))
                pred = np.exp(ph - ph.max()); pred /= pred.sum(); txt.append(f"{st}: sum P {P0.sum():.2f},{S:.2f}" + (f" P {np.round(P[:4],2)} exp(Phi) {np.round(pred[:4],2)}" if round(S) == 1 else ""))
        if bad: print(key, f"k{k} dPhi {np.mean(z):+.1f} sum w {A['w'].sum():.3f} | " + " | ".join(txt))
for a, b in sorted(fr.items()): print(a, "n", len(b), "distance of sum P from an integer: median %.3f, 90%% %.3f (random: 0.25, 0.45)" % (np.median(b), np.percentile(b, 90)))
