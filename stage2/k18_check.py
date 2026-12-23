"""L = 128, layer 18 (Deff 1.1, 1.3): unwalled hot/cold tempering against walled Phi. Two states: ground-state basin (|m| ~ 0.98) and a partly
reversed state (|m| ~ 0.7). Occupation of the first per ladder slot, summed over the ladder: an integer means trapped replicas."""
import glob, os, sys, numpy as np
R = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, R)
import ti_analyze_wall as W
for D in ("1.1", "1.3"):
    key = (f"main_lines_l20_p1.0_D{D}", 128, 18); r = W.D[key]; A = W.solve(r["ord"], r["high"], r["pt"]); o = r["ord"]; To = np.array(o["T"]); s = np.argsort(To)
    print(D, "walled T*_m %.3f" % A["t"])
    for d in ("results_pt", "results_pt128x"):
        for q in W.rows(glob.glob(f"{R}{d}/pt.jsonl")):
            if (q["config"], q["L"], q["k"]) != key: continue
            x = np.array(q["T"]); lo = np.interp(x, A["T"], r["pt"]["am"]); m = x < 1.72 + (.1 if D == "1.1" else 0)
            hi = .985 - .02 * np.clip((x - 1.4) / .25, 0, 1); 
            for suf, lab in (("_w0", "2nd quarter"), ("", "2nd half")):
                a = np.array(q["am" + suf]); base = np.minimum(lo + .04, .74); P = np.clip((a - base) / (hi - base), 0, 1) * m
                print(f"  {d:15s} {q['start']:4s} {lab:11s} trips {q['trips']:.0f} sum P(ground-state basin) {P.sum():.2f} of {m.sum()} slots | |m| at " + " ".join(f"{t:.2f}:{np.interp(t, x, a):.2f}" for t in (1.5, 1.55, 1.58, 1.6, 1.63, 1.66, 1.7, 1.75, 1.8) if t >= x[0]))
    print("  walled          sum w", round(float((A["w"] * (A["T"] < 1.72 + (.1 if D == '1.1' else 0))).sum()), 2), "ord |m| " + " ".join(f"{t:.2f}:{np.interp(t, To[s], np.array(o['am'])[s]):.2f}" for t in (1.5, 1.6, 1.63, 1.66, 1.7, 1.75, 1.8)), "| eq " + " ".join(f"{t:.2f}:{np.interp(t, A['T'], A['am']):.2f}" for t in (1.5, 1.55, 1.6, 1.7, 1.75, 1.8)))
