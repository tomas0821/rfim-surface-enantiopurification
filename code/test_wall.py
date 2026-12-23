"""Hard-wall ensembles (Batch.set_wall, PT.set_wall) against exact enumeration on 4 x 4 (2^16 states).
1. PT inside each region (q > 0.7, q <= 0.7): <m>, <|m|>, <m^2>, <E>, <E^2> at 8 temperatures; |z| < 4.5, chi^2/n < 1.6.
2. The whole procedure: integrate <E>_br from beta = 0 and <E>_ord from the ground state; Phi = ln(Z_ord/Z_br) against
   the exact value, and w O_ord + (1-w) O_br against the exact full <|m|>.
3. Negative control: the same data with an unrestricted hot chain must miss the exact <|m|> (the double counting)."""
import sys
import numpy as np, torch
from test_pt_gpu import cases, KEYS, TS, L, N, DEV
from mc_gpu import Batch
from pt_gpu import PT
from ti import beta_F_high, beta_F_low, high_grid
torch.set_num_threads(4)
idx = np.arange(2 ** N); S = (((idx[:, None] >> np.arange(N)) & 1) * 2 - 1).astype(float)
def tab(h, occ):
    s = S * occ; q = s.reshape(-1, L, L)
    b = (q * np.roll(q, -1, 1)).sum((1, 2)) + (q * np.roll(q, -1, 2)).sum((1, 2))
    return s, -b - s @ h
def avg(E, m, n, sel, T):
    e, mm = E[sel], m[sel]; w = np.exp(-(e - E.min()) / T); Z = w.sum(); w = w / Z
    return np.array([(w * x).sum() for x in (mm, abs(mm), mm ** 2, e / n, (e / n) ** 2)]), np.log(Z)
ok = True; zs = []; R = 1000
for name, (h, occ) in cases().items():
    s, E = tab(h, occ); n = occ.sum(); m = s.sum(1) / n; g = s[E.argmin()].copy(); g[~occ] = 1
    inside = s @ (g * occ) > np.floor(0.7 * n + 1e-9)
    H, O, G = np.tile(h, (R, 1)), np.tile(occ, (R, 1)), np.tile(g, (R, 1)); dat = {}
    for side, sel in (("ord", inside), ("br", ~inside)):
        pt = PT(L, H, TS, occ=O, device=DEV, seed=3).set_spins(G if side == "ord" else -G).set_wall(G, side)
        r = pt.run(1500, every=5, block=150, ex_every=1); pt.check(); assert bool(pt.bt._inside(pt.bt.s).all())
        w = {k: r[k][5:].mean(0) for k in KEYS}; ex = np.array([avg(E, m, n, sel, T)[0] for T in TS]).T
        z = np.array([(w[k].mean(0) - x) / np.maximum(w[k].std(0, ddof=1) / R ** .5, 1e-12) for k, x in zip(KEYS, ex)])
        good = np.array([w[k].std(0) > 1e-9 for k in KEYS]); zs.append(z[good]); dat[side] = {k: w[k].mean(0) for k in KEYS}
        print(f"1. {name:9s} {side:3s}: max|z| {abs(z[good]).max():.2f} chi2/n {(z[good]**2).mean():.2f}")
    bg = high_grid(1 / TS[-1], 0.02)[1:]; Tl = np.r_[TS[:1] - np.arange(1, 10) * 0.05]
    def plain(Ts, side, start):
        k = 600; b = Batch(L, np.tile(h, (k * len(Ts), 1)), np.repeat(Ts, k), occ=np.tile(occ, (k * len(Ts), 1)), device=DEV, seed=9)
        b.set_spins(np.tile(start, (k * len(Ts), 1)))
        if side: b.set_wall(np.tile(g, (k * len(Ts), 1)), side)
        return b.run(600, every=5, block=200)["E"][1:].mean(0).reshape(len(Ts), k).mean(1) * n
    full = [avg(E, m, n, slice(None), T)[0][1] for T in TS]
    # finite 4 x 4 region: exact infinite-T constant ln(number of states) and <E> at beta = 0 of the region
    dup = 2.0 ** (N - n)
    def F_br(side, hot):
        sel = ~inside if side else slice(None); e0 = E[sel].mean()
        b = np.r_[bg, 1 / TS[::-1]]; e = np.r_[plain(1 / bg, side, -g), hot[::-1] * n]
        b, i = np.unique(np.round(b, 9), return_index=True); e = e[i]
        return beta_F_high(b, e - e0, 0, 1 / TS) + e0 / TS - np.log(E[sel].size / dup)
    To = np.r_[TS, Tl]; eo = np.r_[dat["ord"]["E"] * n, plain(Tl, "ord", g)]; i = np.argsort(1 / To)
    F_o = beta_F_low((1 / To)[i], eo[i], E.min(), 1 / TS)
    phi = F_br("br", dat["br"]["E"]) - F_o
    exact = np.array([avg(E, m, n, inside, T)[1] - avg(E, m, n, ~inside, T)[1] for T in TS])
    mix = lambda p, br: dat["ord"]["am"] / (1 + np.exp(-p)) + br / (1 + np.exp(p))
    d1, d2 = abs(phi - exact).max(), abs(mix(phi, dat["br"]["am"]) - full).max()
    f = PT(L, H, TS, occ=O, device=DEV, seed=5).set_spins("hot").run(1500, every=5, block=150, ex_every=1)
    hot = {k: f[k][5:].mean((0, 1)) for k in ("am", "E")}
    d3 = abs(mix(F_br(None, hot["E"]) - F_o, hot["am"]) - full).max()
    print(f"2. {name:9s}: max |Phi - exact| {d1:.3f}; <|m|> error {d2:.4f}   3. unrestricted (submitted formula): {d3:.4f}")
    ok &= d1 < 0.05 and d2 < 0.005 and d3 > 2 * d2
z = np.concatenate(zs); ok &= abs(z).max() < 4.5 and (z ** 2).mean() < 1.6
print(f"all {z.size}: max|z| {abs(z).max():.2f} chi2/n {(z**2).mean():.2f}", "WALL TESTS PASSED" if ok else "WALL TESTS FAILED"); sys.exit(not ok)
