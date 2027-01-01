"""Functions shared by the checks and the figures: the closed formulas for the weights, and states and operators built from the spins."""
import itertools as it
import math
from fractions import Fraction as Fr
from math import comb, factorial

import numpy as np

rng = np.random.default_rng(2)


# ---------------------------------------------------------------- closed formulas; tj is twice the total spin
def mult(n, tj):
    """number of times the total spin j occurs in n spins 1/2, Eq. (mult)"""
    if tj < 0 or tj > n or (n - tj) % 2:
        return 0
    r = (n - tj) // 2
    return comb(n, r) - (comb(n, r - 1) if r else 0)


def weights(N, k):
    """p_j of Eq. (rhok), exact"""
    return {tj: Fr(mult(k, tj) * mult(N - k, tj), mult(N, 0)) for tj in range(k % 2, k + 1, 2)}


def weights_inf(k):
    return {tj: Fr((tj + 1) * mult(k, tj), 2**k) for tj in range(k % 2, k + 1, 2)}


def entropy(p):
    return sum(-float(x) * math.log(float(x) / (tj + 1)**2) for tj, x in p.items() if x)


# ---------------------------------------------------------------- the spins themselves
def swap(n, a, b):
    p = list(range(n)); p[a], p[b] = p[b], p[a]
    return np.eye(2**n).reshape((2,) * n + (2**n,)).transpose(p + [n]).reshape(2**n, 2**n)


def singlets(n):
    """orthonormal real basis of total spin 0 of n spins 1/2, by diagonalising the sum of all swaps at S_z = 0"""
    idx = [s for s in range(2**n) if bin(s).count('1') == n // 2]; pos = {s: i for i, s in enumerate(idx)}
    H = np.zeros((len(idx),) * 2)
    for s in idx:
        for a, b in it.combinations(range(n), 2):
            H[pos[s if (s >> a & 1) == (s >> b & 1) else s ^ (1 << a) ^ (1 << b)], pos[s]] += 1
    w, v = np.linalg.eigh(H)
    out = np.zeros((2**n, int(sum(abs(w - n * (n - 4) / 4) < 1e-8)))); out[idx] = v[:, abs(w - n * (n - 4) / 4) < 1e-8]
    return out


def permuted(F, N, order):
    """F[A, B] with the pairs taken in the given order"""
    return F.reshape((2,) * (2 * N)).transpose(list(order) + [N + x for x in order]).reshape(2**N, 2**N)


def act(F, N, t, OA, OB):
    """OA on the spins A and OB on the spins B of the pairs t"""
    k = len(t); order = list(t) + [x for x in range(N) if x not in t]
    X = permuted(F, N, order).reshape(2**k, 2**(N - k), 2**k, 2**(N - k))
    X = np.einsum('ab,bcde->acde', OA, X); X = np.einsum('de,acef->acdf', OB, X)
    return permuted(X.reshape(2**N, 2**N), N, np.argsort(order))


def ok(name, a, b, tol=1e-10):
    assert np.allclose(a, b, atol=tol, rtol=tol), (name, a, b)
    print(f'  ok  {name}')


unit = lambda n: (lambda z: z / np.linalg.norm(z))(rng.normal(size=n) + 1j * rng.normal(size=n))
haar = lambda n: np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]


def invariant_state(N):
    """Phi of Eq. (Phi) as a matrix [spins A, spins B]"""
    M = singlets(N)
    return M @ M.T / math.sqrt(M.shape[1])
