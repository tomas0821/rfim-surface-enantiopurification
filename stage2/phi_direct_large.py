"""L >= 64: where the direct probability of the ordered region (unrestricted tempering) disagrees with the integrated Phi, are the unrestricted
runs themselves equilibrated? Compares the ordered occupation summed over the ladder between hot and cold starts and between run parts."""
import io, contextlib, os, sys, re
R = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, R)
BUF = io.StringIO()
with contextlib.redirect_stdout(BUF): exec(open(R + "phi_direct_check.py").read())
from collections import defaultdict
res = defaultdict(list)
for l in BUF.getvalue().split("\n"):
    m = re.match(r"\('([^']+)', (\d+)\) k(\d+) dPhi ([-+.\d]+)", l)
    if not m: continue
    r = {s: tuple(map(float, v.split(","))) for s, v in re.findall(r"(hot|cold): sum P ([\d.]+,[\d.]+)", l)}
    res[int(m[2])].append((m[1], int(m[3]), float(m[4]), r))
for L, v in sorted(res.items()):
    both = [x for x in v if len(x[3]) == 2]
    print(L, "outliers", len(v), "| with hot and cold", len(both), "of which hot, cold occupations differ by > 0.5 replica:", sum(abs(x[3]["hot"][1] - x[3]["cold"][1]) > .5 for x in both),
          "| hot only", len(v) - len(both), "of which changed by > 30% between run parts:", sum(abs(x[3]["hot"][1] - x[3]["hot"][0]) > .3 * max(x[3]["hot"]) for x in v if len(x[3]) == 1))
