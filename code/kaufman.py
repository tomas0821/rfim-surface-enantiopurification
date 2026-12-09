"""Exact partition function of the zero-field 2D Ising model on an L x L torus (Kaufman 1949; in the form of Ferdinand
& Fisher 1969), for validating thermodynamic integration [A11].

    Z = 1/2 (2 sinh 2K)^(N/2) (Z1 + Z2 + Z3 + Z4),   K = J / k_BT,  N = L^2,
    Z1 = prod_{r=0}^{L-1} 2 cosh(L g_{2r+1} / 2),   Z2 = prod 2 sinh(L g_{2r+1} / 2),
    Z3 = prod_{r=0}^{L-1} 2 cosh(L g_{2r} / 2),     Z4 = prod 2 sinh(L g_{2r} / 2),
    cosh g_k = cosh 2K coth 2K - cos(pi k / L)  (k >= 1, g_k > 0),   g_0 = 2K + ln tanh K  (sign kept: < 0 above T_c).

Same convention as the project: H = -J sum_<ij> s_i s_j over distinct pairs, so Z = sum exp(K sum s_i s_j).
log_Z works in logs with signs (Z4 changes sign at T_c); energy() is -d ln Z / d beta by a centred difference.
"""
import numpy as np


def _log_terms(L, K):
    k = np.arange(2 * L)
    c = np.cosh(2 * K) / np.tanh(2 * K) - np.cos(np.pi * k / L)
    g = np.arccosh(np.maximum(c, 1.0))
    g[0] = 2 * K + np.log(np.tanh(K))
    odd, even = g[1::2], g[0::2]
    x_odd, x_even = L * odd / 2, L * even / 2

    def lcosh(x):
        x = np.abs(x)
        return x + np.log1p(np.exp(-2 * x)) - np.log(2.0)

    def lsinh(x):  # log|sinh x| and sign
        ax = np.abs(x)
        return ax + np.log(-np.expm1(-2 * ax)) - np.log(2.0), np.sign(x)

    l1 = np.sum(np.log(2.0) + lcosh(x_odd))
    a2, s2 = lsinh(x_odd)
    l2, sg2 = np.sum(np.log(2.0) + a2), np.prod(s2)
    l3 = np.sum(np.log(2.0) + lcosh(x_even))
    a4, s4 = lsinh(x_even)
    l4, sg4 = np.sum(np.log(2.0) + a4), np.prod(s4)
    return [(l1, 1.0), (l2, sg2), (l3, 1.0), (l4, sg4)]


def log_Z(L, beta, J=1.0):
    K = beta * J
    terms = _log_terms(L, K)
    mx = max(t[0] for t in terms)
    s = sum(sg * np.exp(l - mx) for l, sg in terms)
    return -np.log(2.0) + (L * L / 2) * np.log(2 * np.sinh(2 * K)) + mx + np.log(s)


def energy(L, beta, J=1.0, d=1e-5):
    """Exact <E> (total) = -d ln Z / d beta."""
    return -(log_Z(L, beta + d, J) - log_Z(L, beta - d, J)) / (2 * d)


if __name__ == "__main__":
    # check against exact enumeration on 4 x 4
    L, N = 4, 16
    idx = np.arange(2 ** N, dtype=np.int64)
    S = ((((idx[:, None] >> np.arange(N)) & 1) * 2 - 1).astype(float)).reshape(-1, L, L)
    bonds = (S * np.roll(S, -1, 1)).sum((1, 2)) + (S * np.roll(S, -1, 2)).sum((1, 2))
    worst = 0.0
    for T in (0.8, 1.5, 2.0, 2.269, 2.6, 4.0):
        lz = np.log(np.sum(np.exp(bonds / T - bonds.max() / T))) + bonds.max() / T
        worst = max(worst, abs(log_Z(L, 1 / T) - lz))
        print(f"T = {T}: ln Z Kaufman {log_Z(L, 1 / T):.10f}  enumeration {lz:.10f}")
    print(f"max |difference| {worst:.2e} -> {'PASS' if worst < 1e-8 else 'FAIL'}")
