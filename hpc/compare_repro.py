"""Cluster vs workstation reproducibility of Stage 1 records: python3 compare_repro.py <ref_dir> <test_dir>.
Every realisation of every config must match field by field (integers and strings exactly, floats to 1e-9 relative,
NaN with NaN); only the timing field 'sec' is skipped. Exit 1 on any mismatch, so afterok holds production back."""
import glob
import json
import math
import os
import sys

ref, test = sys.argv[1], sys.argv[2]
SKIP = {"sec"}


def same(x, y, path, bad):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) - SKIP != set(y) - SKIP:
            bad.append(f"{path}: keys differ")
        for k in set(x) & set(y) - SKIP:
            same(x[k], y[k], f"{path}.{k}", bad)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            bad.append(f"{path}: lengths {len(x)} vs {len(y)}")
        for i, (u, v) in enumerate(zip(x, y)):
            same(u, v, f"{path}[{i}]", bad)
    elif isinstance(x, float) or isinstance(y, float):
        if x is None or y is None:
            ok = x is y
        elif math.isnan(x) or math.isnan(y):
            ok = math.isnan(x) and math.isnan(y)
        else:
            ok = math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
        if not ok:
            bad.append(f"{path}: {x!r} vs {y!r}")
    elif x != y:
        bad.append(f"{path}: {x!r} vs {y!r}")


bad, n = [], 0
for f in sorted(glob.glob(os.path.join(ref, "*.jsonl"))):
    name = os.path.basename(f)
    if name == "errors.jsonl":
        continue
    load = lambda p: {(r["L"], r["k"]): r for r in map(json.loads, open(p)) if r}  # noqa: E731
    a = load(f)
    g = os.path.join(test, name)
    b = load(g) if os.path.exists(g) else {}
    if set(a) != set(b):
        bad.append(f"{name}: realisations {sorted(a)} vs {sorted(b)}")
    for key in set(a) & set(b):
        same(a[key], b[key], f"{name}{key}", bad)
        n += 1
if os.path.exists(os.path.join(test, "errors.jsonl")):
    bad.append("errors.jsonl present in the test run")
print(f"reproducibility: {n} realisations compared, {len(bad)} mismatches")
for x in bad[:20]:
    print("  ", x)
sys.exit(1 if bad or n == 0 else 0)
