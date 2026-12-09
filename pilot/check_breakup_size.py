"""What flips first? Size of the minority region in the largest cluster just above Delta*, and how many
of its spins have <= 1 occupied neighbour (dangling ends). Distinguishes local weak-link flips from
Imry-Ma domains. Also: total solve count of the G1 run (energy == cut asserted in each)."""
import json
import numpy as np
from rfim_gs import ground_state, square_bonds, largest_cluster

L = 128
bi, bj = square_bonds(L)
dil = [json.loads(x) for x in open("results/extra_dilution.jsonl")]
for p in (1.0, 0.9, 0.8):
    rows = sorted([r for r in dil if r[1] == p], key=lambda r: r[2])[:30]
    sizes, dang = [], []
    for r in rows:
        k, dstar = r[2], r[3]
        rng = np.random.default_rng([2027, int(round(p * 100)), L, k])
        occ = rng.random(L * L) < p
        z = rng.normal(size=L * L)
        big = largest_cluster(L, occ)
        s, _, _ = ground_state(L, 1.02 * dstar * z, occ=big)
        maj = np.sign(s[big].sum())
        mino = big & (s == -maj)
        deg = np.bincount(bi[big[bi] & big[bj]], minlength=L * L) + np.bincount(bj[big[bi] & big[bj]], minlength=L * L)
        sizes.append(mino.sum())
        dang.append(np.mean(deg[mino] <= 1) if mino.any() else np.nan)
    sizes = np.array(sizes)
    print(f"p={p}: first flipped region at 1.02*Delta*: median {np.median(sizes):.0f} spins "
          f"(min {sizes.min()}, max {sizes.max()}), fraction single-spin {np.mean(sizes == 1):.2f}, "
          f"mean share of dangling (<=1 nbr) spins in it {np.nanmean(dang):.2f}")
pts = [json.loads(x) for x in open("results/g1_point.jsonl")]
print("G1 run: realisations", len(pts), " max-flow solves", int(sum(r[3] for r in pts)))
for Lx in (96, 128):
    v = np.array([r[2] for r in pts if r[0] == Lx])
    print(f"P_FM({Lx}, 0.8862) = {np.mean(v > 0.8862):.3f}")
