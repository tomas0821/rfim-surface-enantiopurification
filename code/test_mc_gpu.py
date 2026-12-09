"""Tests of the GPU kernel (code/mc_gpu.py) against the validated CPU kernel (code/mc_square.py):
python3 test_mc_gpu.py   (uses the GPU when torch sees one, else the CPU)

1. Exact trajectories: in float64, with the random numbers supplied from outside, Batch.sweep reproduces, spin for
   spin over 60 sweeps, a replica of mc_square.Model.sweep (its colour index sets, nbsum, hflat and acceptance rule)
   fed the same uniforms, on systems with vacancies, Gaussian fields, per-system T and uniform H, J = 1 and J = 0.7.
2. Observables: Batch.measure equals Model.magnetisation / Model.energy on the same states to 1e-12, and the overlap
   with a reference equals the direct numpy value.
3. run() block means equal a hand loop of sweep + measure with the same generator state; window() is aligned.
4. float32 dynamics against float64 with the same uniforms: the fraction of differing acceptance decisions is
   consistent with rounding (< 1e-5), and (if torch.compile works here) the compiled kernel matches eager float32.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mc_gpu import Batch, window  # noqa: E402
from mc_square import Model  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(20261207)
print(f"device: {torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'}; torch {torch.__version__}")


def instance(B, L, p=0.8):
    h = rng.normal(0, rng.uniform(0.3, 2.0, (B, 1)), (B, L * L))
    occ = rng.random((B, L * L)) < np.where(np.arange(B)[:, None] % 2 == 0, 1.0, p)
    T = rng.uniform(1.0, 3.5, B)
    H = rng.uniform(-0.5, 0.5, B)
    return h, occ, T, H


def cpu_sweep(model, s, beta, r):
    """mc_square.Model.sweep with the uniforms r (L, L) per colour supplied instead of drawn."""
    flat = s.reshape(-1)
    for c, idx in enumerate(model.colour):
        nb = model.nbsum(s).reshape(-1)[idx]
        sv = flat[idx]
        dE = 2.0 * sv * (model.J * nb + model.hflat[idx])
        acc = (dE <= 0.0) | (r[c].reshape(-1)[idx] < np.exp(-beta * dE))
        flat[idx[acc]] = -sv[acc]


# ---------------------------------------------------------------------------------------------------------- 1 ------
for J, L, B in ((1.0, 16, 12), (0.7, 24, 8), (1.0, 32, 6)):
    h, occ, T, H = instance(B, L)
    bt = Batch(L, h, T, occ=occ, H=H, J=J, device=dev, dtype=torch.float64).set_spins("hot")
    s0 = bt.spins()
    models = [Model(L, J=J, h=H[b], hi=h[b].reshape(L, L), occ=occ[b].reshape(L, L)) for b in range(B)]
    states = [s0[b].reshape(L, L).astype(np.int8).copy() for b in range(B)]
    nflip = 0
    for t in range(60):
        U = rng.random((2, B, L, L))
        Ut = torch.as_tensor(U, device=dev)
        before = bt.spins()
        bt.sweep(1, randoms=lambda c: Ut[c])
        for b in range(B):
            cpu_sweep(models[b], states[b], 1.0 / T[b], U[:, b])
        g = bt.spins()
        nflip += int((g != before).sum())
        cpu = np.stack([x.reshape(-1) for x in states])
        assert np.array_equal(g, cpu), (J, L, t, int((g != cpu).sum()))
    assert np.all(g[~occ] == 0)
    print(f"1. J={J}, L={L}, B={B}: 60 sweeps identical to the mc_square sweep with the same uniforms "
          f"({nflip} flips; vacancies stay 0)")

# ---------------------------------------------------------------------------------------------------------- 2 ------
L, B = 32, 10
h, occ, T, H = instance(B, L)
bt = Batch(L, h, T, occ=occ, H=H, device=dev, dtype=torch.float64).set_spins("hot").sweep(20)
S = bt.spins()
ref = np.where(rng.random((B, L * L)) < 0.5, -1, 1)
m, E, q = bt.measure(bt.ref_tensor(ref))
for b in range(B):
    M = Model(L, J=1.0, h=H[b], hi=h[b].reshape(L, L), occ=occ[b].reshape(L, L))
    sb = S[b].reshape(L, L)
    assert abs(m[b].item() - M.magnetisation(sb)) < 1e-12
    assert abs(E[b].item() - M.energy(sb)) < 1e-12, (E[b].item(), M.energy(sb))
    assert abs(q[b].item() - (S[b] * ref[b]).sum() / occ[b].sum()) < 1e-12
print(f"2. measure(): m, E and q equal mc_square / numpy on {B} diluted systems with fields (to 1e-12)")

# ---------------------------------------------------------------------------------------------------------- 3 ------
L, B = 16, 5
h, occ, T, H = instance(B, L)
a = Batch(L, h, T, occ=occ, H=H, device=dev, seed=5).set_spins("hot")
b_ = Batch(L, h, T, occ=occ, H=H, device=dev, seed=5).set_spins("hot")
ref = np.sign(rng.normal(size=(B, L * L)))
res = a.run(400, every=10, block=100, ref=ref)
R = b_.ref_tensor(ref)
hand = {k: [] for k in ("m", "am", "E", "q")}
for t in range(40):
    b_.sweep(10)
    m, E, q = b_.measure(R)
    hand["m"].append(m.cpu().numpy()), hand["am"].append(m.abs().cpu().numpy())
    hand["E"].append(E.cpu().numpy()), hand["q"].append(q.cpu().numpy())
for k in hand:
    x = np.array(hand[k]).reshape(4, 10, B).mean(1)
    assert np.allclose(res[k], x, rtol=0, atol=1e-12), k
w = window(res, 200, 400)
assert np.allclose(w["E"], np.array(hand["E"])[20:].mean(0), atol=1e-12)
print("3. run() block means equal a hand loop of sweep + measure; window((200, 400]) aligned")

# ---------------------------------------------------------------------------------------------------------- 4 ------
L, B = 64, 16
h, occ, T, H = instance(B, L)
T = rng.uniform(1.5, 3.3, B)
b64 = Batch(L, h, T, occ=occ, H=H, device=dev, dtype=torch.float64).set_spins("hot")
b32 = Batch(L, h, T, occ=occ, H=H, device=dev, dtype=torch.float32)
b32.set_spins(b64.spins())
diff, n = 0, 0
for t in range(30):
    U = torch.rand(2, B, L, L, device=dev, dtype=torch.float64)
    s_before = b64.s.clone()
    b64.sweep(1, randoms=lambda c: U[c])
    b32.s = s_before.to(torch.float32)  # same start each sweep: count decisions, not diverged trajectories
    b32.sweep(1, randoms=lambda c: U[c].to(torch.float32))
    diff += int((b32.s.to(torch.float64) != b64.s).sum())
    n += int(occ.sum())
print(f"4. float32 vs float64 dynamics, same uniforms: {diff} of {n} site updates differ ({diff / n:.1e})")
assert diff / n < 1e-5
if dev == "cuda":
    try:
        bc = Batch(L, h, T, occ=occ, H=H, device=dev, compile=True).set_spins("hot")
        be = Batch(L, h, T, occ=occ, H=H, device=dev, compile=False)
        be.set_spins(bc.spins())
        d2 = 0
        for t in range(30):
            U = torch.rand(2, B, L, L, device=dev)
            s0 = bc.s.clone()
            bc.sweep(1, randoms=lambda c: U[c])
            be.s = s0
            be.sweep(1, randoms=lambda c: U[c])
            d2 += int((bc.s != be.s).sum())
        print(f"   torch.compile kernel vs eager (float32, same uniforms): {d2} of {n} site updates differ")
        assert d2 / n < 1e-5
    except AssertionError:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"   torch.compile unavailable here ({type(e).__name__}); eager kernel only")
print("all GPU kernel tests passed")
