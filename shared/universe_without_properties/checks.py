#!/usr/bin/env python3
"""Checks for "Quantum mechanics from a universe without properties".

python3 checks.py    (numpy only, a few seconds)

The statements are tested without their proofs. A line is printed for each, and the
program ends with an error if one of them fails.
"""
import functools
import itertools
import math
from collections import Counter
from fractions import Fraction
from functools import lru_cache

import numpy as np

rng = np.random.default_rng(20261228)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("ok    " if ok else "FAILS ") + name + (f"  [{detail}]" if detail else ""))


# ---------------------------------------------------------------- counting with characters of the permutations

def partitions(n, largest=None, rows=None):
    largest = n if largest is None else largest
    if n == 0:
        yield ()
        return
    if rows == 0:
        return
    for p in range(min(n, largest), 0, -1):
        for rest in partitions(n - p, p, None if rows is None else rows - 1):
            yield (p,) + rest


@lru_cache(None)
def character(shape, cycles):
    """Character of the symmetric group (Murnaghan-Nakayama rule)."""
    if not cycles:
        return 1 if sum(shape) == 0 else 0
    k, rest, rows = cycles[0], cycles[1:], len(shape)
    beta = [shape[i] + rows - 1 - i for i in range(rows)]
    total = 0
    for b in beta:
        c = b - k
        if c >= 0 and c not in beta:
            sign = (-1) ** sum(1 for x in beta if c < x < b)
            new = sorted([x for x in beta if x != b] + [c], reverse=True)
            total += sign * character(tuple(new[i] - (rows - 1 - i) for i in range(rows)), rest)
    return total


def ways(m, d, n):
    """Number of states of n identical relations of m systems with d levels that are the same in all names, SU(d)."""
    if n % d:
        return 0
    shape = (n // d,) * d
    total = Fraction(0)
    for mu in partitions(n):
        z = 1
        for part, mult in Counter(mu).items():
            z *= part ** mult * math.factorial(mult)
        total += Fraction(character(shape, mu) ** m, z)
    assert total.denominator == 1
    return int(total)


def theorem_2():
    print("\nTheorem 2: the elementary relation")
    for r in (0.0, 0.3, 1.0):
        x = np.diag(np.sqrt([(1 + r) / 2, (1 - r) / 2])).astype(complex)
        s = np.array([0, 1, -1, 0]) / np.sqrt(2)
        got = []
        for _ in range(3):
            y = haar_su2() @ x @ haar_su2().T
            rho = y @ y.conj().T
            got.append((s @ np.kron(rho, rho) @ s).real)
        check(f"r = {r}: fraction of two systems A in a singlet, (1 - r^2)/4, the same in all names", np.allclose(got, (1 - r * r) / 4), f"{got[0]:.4f}")
    ranks = [r for m in (3, 4, 5) for r in itertools.product(range(1, 7), repeat=m) if all(q * q == np.prod(r) for q in r)]
    check("levels with r_a^2 = product of all r for three to five members: only one level each", all(set(r) == {1} for r in ranks))
    for m, dims in ((3, (2, 2, 2)), (3, (2, 3, 6)), (3, (3, 3, 3)), (4, (2, 2, 2, 2)), (4, (3, 3, 3, 3))):
        least = min(largest_relation(random_matrix(dims, False), m - 1) for _ in range(200))
        check(f"{m} systems with {dims} levels, 200 pure states: in each some {m - 1} are related without the last", least > 1e-3, f"smallest {least:.3f}")
    x = np.zeros((3,) * 4)
    for i, j in itertools.product(range(3), repeat=2):
        x[i, j, (i + j) % 3, (i + 2 * j) % 3] = 1
    check("four three-level systems in the sum of |i, j, i+j, i+2j>: no two are related, but three are", largest_relation(x, 2) < 1e-12 and largest_relation(x, 3) > 0.1)
    pauli = (S1, S2, S3)
    triple = sum(levi(i, j, k) * functools.reduce(np.kron, (pauli[i], pauli[j], pauli[k])) for i, j, k in itertools.permutations(range(3)))
    rho = np.eye(8) / 8 + triple / (16 * np.sqrt(3))
    two = [np.einsum(rho.reshape((2,) * 6), sub).reshape(4, 4) for sub in ([0, 1, 2, 3, 4, 2], [0, 1, 2, 3, 1, 5], [0, 1, 2, 0, 4, 5])]
    check("the state has to be pure: a mixture of three spins in which only all three are related", np.linalg.eigvalsh(rho)[0] > -1e-12 and all(np.allclose(r, np.eye(4) / 4) for r in two) and np.isclose(np.trace(rho @ triple).real, np.sqrt(3)))
    for m, d in ((2, 2), (3, 3), (4, 2), (4, 4), (6, 2), (6, 3)):
        v = common_invariants(m, d)
        x = v @ random_matrix((v.shape[1],), False)
        x = (x / np.linalg.norm(x)).reshape((d,) * m)
        total, related = 0, 0
        for a, b in itertools.combinations(range(m), 2):
            y = np.moveaxis(x, (a, b), (0, 1)).reshape(d * d, -1)
            r = y @ y.conj().T
            total += 2 * sum(np.trace(r @ np.kron(g, g)).real for g in generators(d))
            related = max(related, np.linalg.norm(r - np.eye(d * d) / d ** 2))
        check(f"{m} alike systems with {d} levels: sum over pairs of T_a.T_b is -m(d^2-1)/2d, so two of them are related", np.isclose(total, -m * (d * d - 1) / (2 * d)) and related > 0.1, f"{v.shape[1]} states, sum {total:.3f}")
    for d in (2, 3, 4):  # comparison of the members by the relation alone: maps a -> alpha a^T + beta tr(a) with the unit going into the unit
        shifts = [np.kron(np.kron(h.conj(), h), np.kron(h, h.conj())) - np.eye(d ** 4) for h in (haar_su(d) for _ in range(3))]
        kept = d ** 4 - np.linalg.matrix_rank(np.vstack(shifts), tol=1e-9)
        a, b, e = random_matrix((d, d), False), random_matrix((d, d), False), np.eye(d)
        gamma = lambda m, beta: (1 - beta * d) * m.T + beta * np.trace(m) * e
        off = lambda beta: np.linalg.norm(gamma(a @ b, beta) - gamma(a, beta) @ gamma(b, beta))
        good = [round(float(q), 3) for q in np.linspace(-2, 2, 401) if off(q) < 1e-9]
        check(f"d = {d}: the relation determines two independent maps between the members, and one that preserves products exists only for d = 2", kept == 2 and good == ([1.0] if d == 2 else []), f"beta = {good}")
    check("  for d = 2 it gives opposite values, a -> sigma_2 a sigma_2", (lambda a: np.allclose(np.trace(a) * ONE - a.T, S2 @ a @ S2))(random_matrix((2, 2), False)))
    far = {}
    for d in (1, 2, 3, 4):  # the exchange that the relation determines, E = 1 + c |x><x| with |1 + c| = 1
        x = np.eye(d).ravel() / np.sqrt(d)
        best = 9.0
        for w in np.exp(1j * np.linspace(0, 2 * np.pi, 721)):
            e = np.eye(d * d) + (w - 1) * np.outer(x, x)
            best = min(best, np.linalg.norm(np.linalg.svd(e.reshape((d,) * 4).transpose(0, 2, 1, 3).reshape(d * d, d * d), compute_uv=False) - 1))
        far[d] = best
    check("the relation determines an exchange of its members only for d = 1 and 2 (coefficients all of modulus one)", far[1] < 1e-9 and far[2] < 1e-9 and min(far[3], far[4]) > 1, ", ".join(f"{k}: {v:.2f}" for k, v in far.items()))
    x, a = np.eye(2).ravel() / np.sqrt(2), random_matrix((2, 2), False)
    e = np.eye(4) - 2 * np.outer(x, x)
    check("  for d = 2 it takes a into sigma_2 a sigma_2 and changes the sign of the state", np.allclose(e @ np.kron(a, ONE) @ e.conj().T, np.kron(ONE, S2 @ a @ S2)) and np.allclose(e @ x, -x))
    rho = random_state(4, False)
    flip = np.eye(16).reshape((4,) * 4).transpose(1, 0, 2, 3).reshape(16, 16)
    check("two pairs in the same mixed state: the exchange has both values, with the weights (1 +- tr rho^2)/2", np.isclose(np.trace(np.kron(rho, rho) @ (np.eye(16) - flip)).real / 2, (1 - np.trace(rho @ rho).real) / 2) and np.trace(rho @ rho).real < 0.99)
    check("two alike systems have a state that is the same in all common names only for d = 2", [common_invariants(2, d).shape[1] for d in (2, 3, 4, 5)] == [1, 0, 0, 0])
    check("Proposition 2: one state for every even N", all(ways(2, 2, n) == 1 for n in range(2, 17, 2)))


def levi(i, j, k):
    """Sign of the permutation i, j, k of 0, 1, 2."""
    return (j - i) * (k - i) * (k - j) / 2


def largest_relation(x, n):
    """Largest distance between the state of n members of the pure state x and the product of their single states."""
    x, m, worst = x / np.linalg.norm(x), x.ndim, 0
    state = lambda a: (lambda y: y @ y.conj().T)(np.moveaxis(x, a, range(len(a))).reshape(int(np.prod([x.shape[q] for q in a])), -1))
    for a in itertools.combinations(range(m), n):
        worst = max(worst, np.linalg.norm(state(a) - functools.reduce(np.kron, [state((q,)) for q in a])))
    return worst


def generators(d):
    """Generators of SU(d) with tr T_i T_j = delta_ij / 2."""
    out = []
    for i in range(d):
        for j in range(i + 1, d):
            a, b = np.zeros((d, d), complex), np.zeros((d, d), complex)
            a[i, j] = a[j, i] = 0.5
            b[i, j], b[j, i] = -0.5j, 0.5j
            out += [a, b]
    for q in range(1, d):
        out.append(np.diag([1.0] * q + [-q] + [0] * (d - q - 1)).astype(complex) / np.sqrt(2 * q * (q + 1)))
    return out


def common_invariants(m, d):
    """States of m systems with d levels that do not change if all are renamed together."""
    total = 0
    for g in generators(d):
        t = sum(functools.reduce(np.kron, [g if q == a else np.eye(d) for q in range(m)]) for a in range(m))
        total = total + t @ t
    w, v = np.linalg.eigh(total)
    return v[:, w < 1e-9]


# ---------------------------------------------------------------- explicit states

S1 = np.array([[0, 1], [1, 0]], complex)
S2 = np.array([[0, -1j], [1j, 0]])
S3 = np.diag([1, -1]).astype(complex)
ONE = np.eye(2, dtype=complex)


def haar_su2():
    v = rng.normal(size=4)
    v /= np.linalg.norm(v)
    return v[0] * ONE + 1j * (v[1] * S1 + v[2] * S2 + v[3] * S3)


def rotation():
    t = rng.uniform(0, 2 * np.pi)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], complex)


def haar_su(d):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    q = q * (np.diag(r) / abs(np.diag(r)))
    return q / np.linalg.det(q) ** (1 / d)


class Symmetric:
    """States of n units with D levels that do not change when units are exchanged, in the basis of occupations."""

    def __init__(self, n, dim):
        keys = {k: i for i, k in enumerate(itertools.combinations_with_replacement(range(dim), n))}
        self.n, self.dim = n, dim
        self.key = np.array([keys[tuple(sorted(t))] for t in itertools.product(range(dim), repeat=n)])
        self.count = np.bincount(self.key, minlength=len(keys))
        self.size = len(keys)

    def tensor(self, v):
        return (v[self.key] / np.sqrt(self.count[self.key])).reshape((self.dim,) * self.n)

    def vector(self, t):
        t = t.reshape(-1)
        return (np.bincount(self.key, weights=t.real, minlength=self.size) + 1j * np.bincount(self.key, weights=t.imag, minlength=self.size)) / np.sqrt(self.count)

    def represent(self, u):
        out = np.zeros((self.size, self.size), complex)
        for j in range(self.size):
            t = self.tensor(np.eye(self.size)[j].astype(complex))
            for a in range(self.n):
                t = np.moveaxis(np.tensordot(u, t, axes=(1, a)), 0, a)
            out[:, j] = self.vector(t)
        return out

    def fixed(self, elements):
        m = np.zeros((self.size, self.size), complex)
        for u in elements:
            a = self.represent(u) - np.eye(self.size)
            m += a.conj().T @ a
        w, v = np.linalg.eigh(m)
        return v[:, w < 1e-9]


def singlet_fractions(sp, vs):
    """Eigenvalues of the fraction of two A systems found in a singlet, within the space spanned by vs."""
    n = sp.n
    s = np.array([0, 1, -1, 0]) / np.sqrt(2)
    proj = np.outer(s, s).reshape(2, 2, 2, 2)
    ts = [sp.tensor(vs[:, i]).reshape((2, 2) * n) for i in range(vs.shape[1])]
    f = np.array([[np.vdot(x, np.moveaxis(np.tensordot(proj, y, axes=([2, 3], [0, 2])), [0, 1], [0, 2])) for y in ts] for x in ts])
    return np.linalg.eigvalsh(f)


def explicit_states():
    print("\nExplicit states of the whole")
    for n in (2, 4, 6):
        sp = Symmetric(n, 4)
        both = lambda g: [np.kron(g(), ONE) for _ in range(5)] + [np.kron(ONE, g()) for _ in range(5)]
        c, r = sp.fixed(both(haar_su2)), sp.fixed(both(rotation))
        fc, fr = singlet_fractions(sp, c), singlet_fractions(sp, r)
        want = sorted(0.25 - (j * (j + 1) - 0.75 * n) / (n * (n - 1)) for j in range(n // 2 + 1))
        turned = np.moveaxis(sp.tensor(c[:, 0]).reshape((2, 2) * n), [0, 1], [1, 0])
        check(f"N = {n}: exchange of the two members of one pair has the mean 1/2 in Phi", np.isclose(np.vdot(sp.tensor(c[:, 0]).reshape((2, 2) * n), turned).real, 0.5))
        check(f"N = {n}: one state is the same in all names, singlet fraction (N+2)/4(N-1)", c.shape[1] == 1 and np.allclose(fc, (n + 2) / (4 * (n - 1))), f"{fc[0]:.4f}")
        check(f"N = {n}: total spin j = 0 to N/2, fraction 1/4 - [j(j+1) - 3N/4]/N(N-1)", r.shape[1] == n // 2 + 1 and np.allclose(fr, want), ", ".join(f"{x:.4f}" for x in fr))
    for d, want in ((1, [1, 1, 1]), (2, [1, 0, 2]), (3, [0, 1, 0]), (4, [0, 0, 1])):
        got = []
        for m in (2, 3, 4):
            acc = 0
            for _ in range(5):
                h = haar_su(d) if d > 1 else np.eye(1)
                big = np.eye(1)
                for _ in range(m):
                    big = np.kron(big, h)
                a = big - np.eye(d ** m)
                acc = acc + a.conj().T @ a
            got.append(int((np.linalg.eigvalsh(acc) < 1e-9).sum()))
        check(f"alike members, d = {d}: states of m = 2, 3, 4 systems that are the same in all names", got == want, str(got))
    spread = []
    for n in (4, 6):                                          # one species: product of singlets, two species: Phi
        s2 = np.array([[0, 1], [-1, 0]]) / np.sqrt(2)
        sp = Symmetric(n, 4)
        prod = functools.reduce(np.multiply.outer, [s2] * n)
        phi = sp.tensor(sp.fixed([np.kron(haar_su2(), ONE) for _ in range(5)] + [np.kron(ONE, haar_su2()) for _ in range(5)])[:, 0]).reshape((2, 2) * n)
        pair = lambda x: np.linalg.norm(np.tensordot(s2, x, axes=([0, 1], [0, 1]))) ** 2
        spread.append((round(pair(prod), 6), round(pair(phi), 6)))
    check("a pair is a singlet always in the product of singlets, and with the frequency 1/4 in Phi", spread == [(1, 0.25)] * 2)


# ---------------------------------------------------------------- quantum theory from the statement

def dims(n, beta):
    """Real dimension of the Hermitian n x n matrices over the reals, complex numbers, quaternions (beta = 1, 2, 4)."""
    return n + beta * n * (n - 1) // 2


def random_matrix(shape, real):
    x = rng.normal(size=shape)
    return x.astype(complex) if real else x + 1j * rng.normal(size=shape)


def random_isometry(n, k, real):
    return np.linalg.qr(random_matrix((n, n), real))[0][:, :k]


def random_state(r, real):
    a = random_matrix((r, r), real)
    m = a @ a.conj().T
    return m / np.trace(m).real


def power(m, x):
    w, v = np.linalg.eigh(m)
    return (v * w ** x) @ v.conj().T


def hermitian_basis(r, real):
    out = []
    for i in range(r):
        for j in range(i, r):
            m = np.zeros((r, r), complex)
            m[i, j] = m[j, i] = 1
            out.append(m)
            if not real and i != j:
                m = np.zeros((r, r), complex)
                m[i, j], m[j, i] = 1j, -1j
                out.append(m)
    return out


def left(psi, f):
    """State in which X is left if f is found on X' (psi[i, j]: amplitudes of XX')."""
    return psi @ f.T @ psi.conj().T


def premises():
    print("Theorem 1: quantum theory from the statement")
    rs = range(2, 200)
    check("products of outcomes fit for real, fill the space for complex, do not fit for quaternionic amplitudes",
          all(dims(r, 1) ** 2 < dims(r * r, 1) and dims(r, 2) ** 2 == dims(r * r, 2) and dims(r, 4) ** 2 - dims(r * r, 4) == 2 * r * r * (r - 1) ** 2 for r in rs),
          f"two levels: {dims(2,1)**2}/{dims(4,1)}, {dims(2,2)**2}/{dims(4,2)}, {dims(2,4)**2}/{dims(4,4)}")
    for real in (True, False):
        name = "real" if real else "complex"
        for r in (2, 3):
            a, b = random_state(r, real), random_state(r, real)
            basis = hermitian_basis(r, real)
            # pure states of X and a larger block R with the same part on X differ by a change of R
            big = r + 2
            p1 = power(a, .5) @ random_isometry(big, r, real).conj().T
            p2 = power(a, .5) @ random_isometry(big, r, real).conj().T
            u, _, vh = np.linalg.svd(p1.conj().T @ p2)
            w = u @ vh
            same = np.allclose(p1 @ p1.conj().T, a) and np.allclose(p1 @ w, p2) and np.allclose(w @ w.conj().T, np.eye(big)) and (not real or np.allclose(w.imag, 0))
            check(f"{name}, {r} levels: same part, then equal up to a change of the rest", same)
            # Lemma 2, by its own construction: record on M, purification, change of the rest
            psi = power(a, .5)
            a1 = random_state(r, real)
            p = 0.7 / np.linalg.eigvalsh(power(a, -.5) @ a1 @ power(a, -.5)).max()
            a0 = (a - p * a1) / (1 - p)
            sigma = p * np.kron(a1, np.diag([1.0, 0])) + (1 - p) * np.kron(a0, np.diag([0, 1.0]))
            w, v = np.linalg.eigh(sigma)
            gamma = ((v * np.sqrt(np.clip(w, 0, None))) @ v.T).reshape(r, 2, r, 2)          # X M X' M'
            gamma = gamma.reshape(r, -1)
            eta = random_matrix((2, 2), real)
            eta /= np.linalg.norm(eta)
            prod = np.einsum("ij,kl->ikjl", psi, eta).reshape(r, -1)                          # same order
            u, _, vh = np.linalg.svd(prod.conj().T @ gamma)
            t = u @ vh
            moved = np.allclose(prod @ t, gamma)
            e = np.kron(np.diag([1.0, 0]), np.eye(2 * r))                                      # e on M, order M X' M'
            h = (t @ e.T @ t.conj().T).reshape(2, r, 2, 2, r, 2)                               # transpose of the effect before the change
            f = np.einsum("kl,kjlabc,ac->jb", eta, h, eta.conj()).T
            ev = np.linalg.eigvalsh(f)
            check(f"{name}, {r} levels: every decomposition is found by an effect on the partner (Lemma 2)",
                  moved and np.allclose(left(psi, f), p * a1) and ev.min() > -1e-10 and ev.max() < 1 + 1e-10)
            m = np.array([np.concatenate([left(psi, x).real.ravel(), left(psi, x).imag.ravel()]) for x in basis])
            check(f"{name}, {r} levels: the map from effects to states is one-to-one", np.linalg.matrix_rank(m) == len(basis))
            tr = lambda x: power(b, .5) @ power(a, -.5) @ x @ power(a, -.5) @ power(b, .5)
            vec = random_matrix((r,), real)
            image = np.linalg.eigvalsh(tr(np.outer(vec, vec.conj())))
            check(f"{name}, {r} levels: a map of the cone takes one state into another (homogeneous)", np.allclose(tr(a), b) and image[0] > -1e-10 and abs(image[-2]) < 1e-10)
            # Lemma 3: the vector sum sqrt(l_j)|jj> has the prescribed part; any pure state is of this form
            sig = random_matrix((r, r), real)
            sig /= np.linalg.norm(sig)
            beta = sig.T @ sig.conj()
            lam, fr = np.linalg.eigh(beta)
            rho = (np.sqrt(lam)[:, None] * fr.T)                                               # frame of X: standard
            part = rho.T @ rho.conj()
            u, _, vh = np.linalg.svd(sig @ rho.conj().T)
            check(f"{name}, {r} levels: every pure state is a change of X applied to sum of |jj>", np.allclose(part, beta) and np.allclose(u @ vh @ rho, sig))
    # fermionic modes: one mode is a label, all else holds
    a1 = np.kron([[0, 1], [0, 0]], np.eye(2))
    a2 = np.kron(np.diag([1.0, -1]), [[0, 1], [0, 0]])
    n1, n2 = a1.T @ a1, a2.T @ a2
    parity = np.diag([1.0, -1, -1, 1])
    p = 0.3
    even, odd = np.array([np.sqrt(1 - p), 0, 0, np.sqrt(p)]), np.array([0, np.sqrt(1 - p), np.sqrt(p), 0])
    flip = 1j * (a2.T - a2)                                                                    # odd change of mode 2
    ops = [np.eye(4), n1, n2, n1 @ n2, a1.T @ a2 + a2.T @ a1, 1j * (a1.T @ a2 - a2.T @ a1), a1.T @ a2.T + a2 @ a1, 1j * (a1.T @ a2.T - a2 @ a1)]
    check("fermionic modes: a mixed mode is part of a pure state, two such states differ by a change of the other mode, parity is a label",
          np.isclose(even @ n1 @ even, p) and np.isclose(odd @ n1 @ odd, p) and np.isclose(abs(odd @ flip @ even), 1)
          and np.allclose(flip @ n1, n1 @ flip) and np.allclose(flip @ flip.conj().T, np.eye(4)) and all(np.allclose(parity @ x, x @ parity) for x in ops))
    sing = np.array([0, 1, -1, 0], complex) / np.sqrt(2)
    check("equal values in all directions have probability -1/2 in the singlet state", np.isclose((sing.conj() @ (np.eye(4) + sum(np.kron(s, s) for s in (S1, S2, S3))) @ sing).real / 4, -0.5))


def rule():
    print("\nProposition 1: the rule")
    for d in (2, 3):
        v = np.zeros(d, complex)
        v[:2] = np.array([1, 1j]) / np.sqrt(2)
        p = np.outer(v, v.conj())
        tilde = lambda e: np.kron(e, p) + np.kron(e.conj(), p.conj())
        herm = lambda: (lambda a: (a + a.conj().T) / 2)(random_matrix((d, d), False))
        e, f, rho, one = herm(), herm(), random_state(d, False), np.eye(d)
        u = random_isometry(d, d, False)
        check(f"d = {d}: relative to one more system the real theory has all complex outcomes, states and changes",
              np.allclose(tilde(e).imag, 0) and np.allclose(tilde(e), tilde(e).T) and np.allclose(tilde(e) @ tilde(f), tilde(e @ f))
              and np.isclose(np.trace(tilde(rho) @ tilde(e)) / 2, np.trace(rho @ e)) and np.allclose(tilde(u).imag, 0)
              and np.allclose(tilde(u) @ tilde(u).T, tilde(one)))
        two, real, state = (p + p.conj()).real, e.real, tilde(rho) / 2               # R is found in the two levels of P and its conjugate
        check(f"d = {d}: in these cases a real outcome is the outcome that the block has by itself",
              np.allclose(tilde(real), np.kron(real, two)) and np.isclose(np.trace(state @ tilde(real)), np.trace(state @ np.kron(real, one))) and np.allclose(two @ two, two))
        root = tilde(1j * one).real
        check(f"d = {d}: i is a real matrix of the rule alone with the square -1 on these levels", np.allclose(root @ root, -np.kron(one, two)) and np.allclose(root, np.kron(one, (1j * p - 1j * p.conj()).real)))
        rest = np.kron(one, np.eye(d) - (p + p.conj()).real)
        check(f"d = {d}: with the identity on the rest of R the change is orthogonal", np.allclose((tilde(u) + rest) @ (tilde(u) + rest).T, np.eye(d * d)))
        a, b = tilde(np.kron(e, one)), tilde(np.kron(one, f))
        check(f"d = {d}: outcomes on two blocks commute and multiply", np.allclose(a @ b, b @ a) and np.allclose(a @ b, tilde(np.kron(e, f))))
    j = np.array([[0.0, 1], [-1, 0]])
    x, z, one = S1.real, S3.real, np.eye(2)
    roots, other = (np.kron(j, one), np.kron(x, j), np.kron(z, j)), np.kron(j, z)
    first, second = lambda r: np.kron(np.kron(j, one), r), lambda r: np.kron(np.kron(one, j), r)
    commute = lambda a, b: np.allclose(a @ b, b @ a)
    check("a larger rule has several roots of -1: two systems that use different ones that anticommute exclude each other",
          all(np.allclose(r @ r, -np.eye(4)) and commute(first(r), second(r)) for r in roots) and not commute(first(roots[0]), second(roots[1])))
    both = roots[0] @ other
    check("two roots that commute differ by an outcome on the rule alone", commute(first(roots[0]), second(other)) and np.allclose(both, both.T)
          and np.allclose(np.kron(j, other), np.kron(j, roots[0]) @ np.kron(one, -both)))
    swap3 = lambda i, k: np.eye(8).reshape((2,) * 6).transpose([{i: k, k: i}.get(q, q) for q in range(3)] + [3, 4, 5]).reshape(8, 8)
    turn = lambda i: np.cos(0.3) * np.eye(8) + 1j * np.sin(0.3) * swap3(i, 2)
    told = lambda i, m: turn(i) @ functools.reduce(np.kron, [m if q == i else np.eye(2) for q in range(3)]) @ turn(i).conj().T
    check("a rule has to leave a system's own outcomes as they are: one that turns them with itself keeps products and exchanges, but two systems then exclude each other",
          np.allclose(told(0, S1 @ S3), told(0, S1) @ told(0, S3)) and np.allclose(swap3(0, 1) @ told(0, S1) @ swap3(0, 1), told(1, S1)) and not commute(told(0, S1), told(1, S3)) and not np.allclose(told(0, S1), np.kron(S1, np.eye(4))))
    shift, part, three = np.roll(np.eye(3), 1, axis=0), np.diag([1.0, 1, 0]), np.eye(3)
    ask = lambda t, k: (lambda a: a + a.T)(functools.reduce(np.kron, (*t, k)))
    pairs = [(ask((shift, three), k), ask((three, shift), k)) for k in (shift.T, shift.T @ part)]
    n, spin = 4, lambda a, b: np.eye(16).reshape((2,) * 8).transpose([{a: b, b: a}.get(q, q) for q in range(4)] + list(range(4, 8))).reshape(16, 16)
    every = [spin(a, b) for a, b in itertools.combinations(range(n), 2)]                   # exchanges of any two of the spins A1 B1 A2 B2
    asked = [(lambda m: m + m.T)(sum(rng.normal() * p for p in every) + sum(rng.normal() * p @ q for p in every for q in every)) for _ in range(2)]
    pair = np.array([0, 1, -1, 0]) / np.sqrt(2)
    both = lambda a, b: functools.reduce(np.kron, (a, b, a, b))
    told = lambda o, g: both(g, ONE) @ o @ both(g, ONE).conj().T
    turned = lambda g: both(g, ONE) @ np.kron(pair, pair)
    g, h, k = haar_su2(), haar_su2(), haar_su2()
    check("Theorem 3(c): questions that compare all spins need no outside rule if the pairs translate them, and keep products and frequencies",
          np.allclose(told(asked[0], h @ g @ k.conj().T), both(h, k) @ told(asked[0], g) @ both(h, k).conj().T) and np.allclose(told(asked[0], g) @ told(asked[1], g), told(asked[0] @ asked[1], g))
          and np.allclose([np.vdot(turned(q), told(asked[0], q) @ turned(q)) for q in (g, h, k)], np.vdot(turned(ONE), asked[0] @ turned(ONE))))
    change = lambda g: np.kron(np.kron(g, g.conj().T), np.eye(4)) @ spin(0, 1)
    check("exchange of the members of one pair, translated by the rule: needs no outside rule and changes only the sign of the state",
          np.allclose(change(h @ g @ k.conj().T), both(h, k) @ change(g) @ both(h, k).conj().T) and np.allclose(change(g) @ turned(g), -turned(g)))
    angle = (np.arange(4000) + 0.5) * np.pi / 4000
    found = [np.average(np.cos(angle) ** 2, weights=np.cos(angle) ** (2 * m) * np.sin(angle) ** 2) for m in (0, 1, 10, 1000)]
    check("M pairs as the rule: a further pair is in the singlet with the probability 1 - 3/(2M + 4)", np.allclose(found, [1 - 3 / (2 * m + 4) for m in (0, 1, 10, 1000)]))
    check("three labels: with a rule that preserves products two systems are separate, with a part of it they are not", commute(*pairs[0]) and not commute(*pairs[1]))


def label_operators(orders, signs, n):
    """Operators T[alpha][i] that add the generator alpha to the label of system i of n, one level for each label.
    signs[alpha] = -1: fermionic. The phases of the basis vectors are random, and those of the changes up to the choice in step (iii)."""
    one = list(itertools.product(*(range(k) for k in orders)))
    lists = list(itertools.product(one, repeat=n))
    index = {l: q for q, l in enumerate(lists)}
    odd = lambda a: sum(x for x, s in zip(a, signs) if s < 0) % 2
    basis = np.exp(2j * np.pi * rng.random(len(lists)))
    ops = []
    for alpha, k in enumerate(orders):
        phase = {a: np.exp(2j * np.pi * rng.random()) for a in one}
        for a in one:                                   # step (iii): one phase in each cycle a, a + s, a + 2s, ... is chosen
            if a[alpha] == 0:
                cycle = [a[:alpha] + (q,) + a[alpha + 1:] for q in range(k)]
                phase[a] /= np.prod([phase[b] for b in cycle])
        row = []
        for i in range(n):
            m = np.zeros((len(lists),) * 2, complex)
            for l in lists:
                b = list(l[i])
                b[alpha] = (b[alpha] + 1) % k
                new = l[:i] + (tuple(b),) + l[i + 1:]
                s = (-1) ** sum(odd(a) for a in l[:i]) if signs[alpha] < 0 else 1
                m[index[new], index[l]] = s * phase[l[i]] * basis[index[new]] / basis[index[l]]
            row.append(m)
        ops.append(row)
    total = [tuple(sum(a[q] for a in l) % k for q, k in enumerate(orders)) for l in lists]
    return one, lists, ops, total


def factor(m, total):
    """The number that m is on the vectors of each total label, or None if it is not one."""
    out = []
    for c in sorted(set(total)):
        s = [q for q, x in enumerate(total) if x == c]
        b = m[np.ix_(s, s)]
        if not np.allclose(b, b[0, 0] * np.eye(len(s))):
            return None
        out.append(b[0, 0])
    return np.array(out)


def labels():
    print("\nLemma 7: labels relative to a rule")
    inv = lambda m: m.conj().T
    com = lambda a, b: a @ b @ inv(a) @ inv(b)
    for orders, signs, n in (((2,), (1,), 5), ((3,), (1,), 5), ((4,), (1,), 4), ((2, 2), (1, 1), 4), ((2,), (-1,), 5), ((4,), (-1,), 4), ((2, 2), (-1, 1), 4)):
        one, lists, ops, total = label_operators(orders, signs, n)
        k = len(one)
        d = lambda alpha, i, j: ops[alpha][i] @ inv(ops[alpha][j])
        good = True
        for alpha, order in enumerate(orders):
            good &= all(np.allclose(factor(com(d(alpha, 0, 1), d(beta, 2, 3)), total), 1) for beta in range(len(orders)))
            good &= np.allclose(factor(com(d(alpha, 0, 1), d(alpha, 1, 2)), total), signs[alpha])
            good &= factor(np.linalg.matrix_power(d(alpha, 0, 1), order), total) is not None
            good &= np.allclose(factor(com(d(alpha, 0, 3), d(alpha, 1, 3)), total), signs[alpha])
        name = " x ".join(map(str, orders)) + " labels" + (", fermionic" if -1 in signs else "")
        check(f"{name}: disjoint pairs commute, a common system gives the sign {min(signs):+d}, powers are factors", good)
        if min(signs) > 0:
            sel = [q for q, x in enumerate(total) if x == total[0]]
            rules = [n - 1 - a for a in range(len(orders))]
            def algebra(i):
                out = []
                for a in one:
                    p = np.array([1.0 * (l[i] == a) for l in lists])
                    for power in one:
                        m = np.diag(p).astype(complex)
                        for alpha, e in enumerate(power):
                            m = m @ np.linalg.matrix_power(d(alpha, i, rules[alpha]), e)
                        out.append(m[np.ix_(sel, sel)])
                return out
            x, y = algebra(0), algebra(1)
            rank = lambda ms: np.linalg.matrix_rank(np.array([m.ravel() for m in ms]))
            r = rank(x)
            closed = r == rank(x + [a @ b for a in x for b in x[:: max(1, len(x) // 4)]])
            check(f"{name}: relative to the rule each system has all {k} x {k} matrices, two systems commute and have all {k * k} x {k * k}",
                  r == k * k and closed and all(np.allclose(a @ b, b @ a) for a in x for b in y) and rank([a @ b for a in x for b in y]) == k ** 4)


def swap(i, j, n):
    out = np.zeros((2 ** n, 2 ** n))
    for b in itertools.product((0, 1), repeat=n):
        c = list(b)
        c[i], c[j] = c[j], c[i]
        out[int("".join(map(str, c)), 2), int("".join(map(str, b)), 2)] = 1
    return out


# ---------------------------------------------------------------- the state of the whole and frequencies

def singlets(n):
    """Real orthonormal basis of total spin zero of n spins, and the swaps restricted to it."""
    total = sum(swap(a, b, n) for a, b in itertools.combinations(range(n), 2))
    w, v = np.linalg.eigh(total)
    return v[:, np.isclose(w, w.min())]


def whole():
    print("\nTheorems 3 to 5: the whole and frequencies")
    for n in (4, 6):
        m = singlets(n)
        dim = m.shape[1]
        check(f"N = {n}: number of singlets", dim == math.comb(n, n // 2) - math.comb(n, n // 2 - 1), str(dim))
        phi = np.eye(dim) / np.sqrt(dim)                       # Phi as a matrix, A index first, B index second
        rep = {(a, b): m.T @ swap(a, b, n) @ m for a, b in itertools.combinations(range(n), 2)}
        get = lambda a, b: rep[(min(a, b), max(a, b))]
        # qubit of three spins with total spin 1/2: operators written with the three swaps
        half = lambda x, y, z: np.eye(dim) - sym3(get, x, y, z, dim)
        small = singlets(4)
        srep = {(a, b): small.T @ swap(a, b, 4) @ small for a, b in itertools.combinations(range(3), 2)}
        sget = lambda a, b: srep[(min(a, b), max(a, b))]
        paulis_small = pauli_from_swaps(sget, 0, 1, 2)
        ni, nf = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        state = lambda paul, v, idn: (idn + sum(c * q for c, q in zip(v, paul))) / 2
        # evolution generated by a sum of swaps acts as a rotation; compute T in the two-dimensional space
        ham_c = rng.normal(size=3)
        evo = lambda g, x, y, z: expm_h(ham_c[0] * g(x, y) + ham_c[1] * g(y, z) + ham_c[2] * g(x, z))
        us = evo(sget, 0, 1, 2)
        pi_s, pf_s = state(paulis_small, ni, np.eye(2)), state(paulis_small, nf, np.eye(2))
        t = np.trace(us @ pi_s @ us.conj().T @ pf_s).real
        lhs, rhs = np.zeros((dim, dim), complex), np.zeros((dim, dim), complex)
        blocks = list(itertools.permutations(range(n), 3))
        for x, y, z in blocks:
            h = half(x, y, z)
            pa = pauli_from_swaps(get, x, y, z)
            u = evo(get, x, y, z)
            pi_, pf_ = state(pa, ni, h), state(pa, nf, h)
            qf = u.conj().T @ pf_ @ u
            conj_i = pi_.conj()
            lhs += qf @ phi @ conj_i.T                          # (Q_f(U) on A) (P_i* on B)
            rhs += phi @ conj_i.T
        lhs, rhs = lhs / len(blocks), rhs / len(blocks)
        q = np.vdot(phi, rhs).real
        check(f"N = {n}: mean over {len(blocks)} blocks, Q_fi Phi = |<f|U|i>|^2 Q_i Phi", np.allclose(lhs, t * rhs), f"T = {t:.4f}")
        check(f"N = {n}: Phi is an eigenstate of the frequency of i", np.allclose(rhs, q * phi) and np.isclose(q, (n + 2) / (4 * (n - 1))), f"q = {q:.4f}")
        u = expm_h(sum(rng.normal() * get(a, b) for a, b in itertools.combinations(range(3), 2)))
        check(f"N = {n}: (U x U*) Phi = Phi", np.allclose(u @ phi @ u.conj().T, phi))
    check("fractions in a singlet for 4, 6, 10 pairs", [Fraction(n + 2, 4 * (n - 1)) for n in (4, 6, 10)] == [Fraction(1, 2), Fraction(2, 5), Fraction(1, 3)])
    grid = (np.arange(200000) + 0.5) * np.pi / 200000
    ok = True
    for big in (0, 1, 2, 5, 20):
        w = np.cos(grid) ** (2 * big) * np.sin(grid) ** 2
        ok &= np.isclose((w * (1 - np.cos(2 * grid))).sum() / w.sum() / 3, 1 / (big + 2))
    check("equal values after M pairs define the rule: 1/(M+2)", ok)
    catalan = lambda n: math.comb(n, n // 2) - (math.comb(n, n // 2 - 1) if n else 0)
    joint = [catalan(n - 4) / catalan(n) for n in (10, 100, 1000)]
    check("two disjoint couples become independent, limit 1/16", abs(joint[-1] - 1 / 16) < 1e-3 and joint[0] > joint[1] > joint[2] > 1 / 16, ", ".join(f"{x:.4f}" for x in joint))
    q, blocks_n = 0.25, (100, 1000, 10000)
    tail = []
    for big in blocks_n:
        logs = [math.lgamma(big + 1) - math.lgamma(k + 1) - math.lgamma(big - k + 1) + k * math.log(q) + (big - k) * math.log(1 - q) for k in range(big + 1)]
        tail.append(sum(math.exp(x) for k, x in enumerate(logs) if abs(k / big - q) > 0.02))
    check("weight of the terms with another frequency vanishes, within the bound", tail[2] < 1e-5 and all(t <= 2 * math.exp(-2 * 0.02 ** 2 * b) for t, b in zip(tail, blocks_n)), ", ".join(f"{x:.2g}" for x in tail))
    v = [np.array([1.0, 0]), np.array([-0.5, math.sqrt(3) / 2]), np.array([-0.5, -math.sqrt(3) / 2])]
    check("Bell: different questions agree in 1/4 of the blocks, below 1/3", all(np.isclose((v[a] @ v[b]) ** 2, 1 / 4) for a, b in ((0, 1), (1, 2), (0, 2))))


def time():
    print("\nTheorem 6: a system and a clock")
    def rule(system, clock, e, late):  # (a) what the best linear rule for the state of S between two readings leaves unexplained
        sums, now, then = (np.array(system)[:, None] + np.array(clock)).ravel(), [], []
        for _ in range(3 * len(system)**2):
            q = np.zeros((len(sums), len(sums)), complex)
            for x in set(sums):
                i = np.where(sums == x)[0]
                h = rng.normal(size=(len(i), len(i))) + 1j * rng.normal(size=(len(i), len(i)))
                q[np.ix_(i, i)] = h + h.conj().T
            q = q.reshape(len(system), len(clock), len(system), len(clock))
            now.append(np.einsum("iajb,ba->ij", q, np.outer(e, e.conj())).ravel())
            then.append(np.einsum("iajb,ba->ij", q, late if late.ndim == 2 else np.outer(late, late.conj())).ravel())
        now, then = np.array(now), np.array(then)
        return np.linalg.norm(now @ np.linalg.lstsq(now, then, rcond=1e-10)[0] - then) / np.linalg.norm(then)
    steps, reading = np.arange(6), random_isometry(6, 1, False)[:, 0]
    check("a rule for the state of the system exists between two readings of a clock that differ by exp(-iKt)", max(rule([0, 1, 3], steps, reading, np.exp(-1j * t * steps) * reading) for t in (0.7, 2.9)) < 1e-9)
    several = [np.exp(-1j * t * steps) * reading for t in (0.4, 1.1, 2.6)]
    check("  and also if the later reading is a mean over t", rule([0, 1, 3], steps, reading, sum(w * np.outer(x, x.conj()) for w, x in zip((0.5, 0.3, 0.2), several))) < 1e-9)
    check("  and between no others: other phases, other weights, a pointer", min(rule([0, 1, 3], steps, reading, np.exp(-0.2j * steps**2) * reading), rule([0, 1, 3], steps, reading, random_isometry(6, 1, False)[:, 0]), rule([0, 1, 3], [0] * 6, reading, random_isometry(6, 1, False)[:, 0])) > 0.05)
    largest = 0
    for _ in range(4000):  # (c) any two projectors as property and record
        d = rng.integers(2, 6)
        p = np.exp(-rng.uniform(0, 3, d))
        p /= p.sum()
        half, w = np.diag(np.sqrt(p)), random_isometry(d, rng.integers(1, d), False)
        q = w @ w.conj().T
        h = q + 0.2 * rng.normal() * (lambda x: x + x.conj().T)(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
        near = np.linalg.eigh(h)[1][:, -w.shape[1]:]
        x, t, norm = q @ half - half @ near @ near.conj().T, rng.choice([0.3, 1, 4]), np.trace(q @ half @ half).real
        turn, state = np.diag(np.exp(1j * np.log(p) * t)), q @ half @ half @ q / norm
        largest = max(largest, np.abs(np.linalg.eigvalsh(turn @ state @ turn.conj().T - state)).sum() / (4 * math.sqrt(1 + t * t) * np.linalg.norm(x) / math.sqrt(norm)))
    check(f"an imperfect record gives the law up to 4 sqrt(1+t^2) sqrt(delta) (largest part of it in 4000 cases {largest:.2f})", 0.2 < largest <= 1)
    levels, n = np.array([0, 1, 3, 4]), 16
    v = random_isometry(4, 4, False)
    ks, kd = v @ np.diag(0.1 * levels) @ v.conj().T, 0.1 * np.diag(np.arange(n))
    flow = lambda k, t: expm_h(t * k)
    weight = lambda k: (lambda w, u: (u * np.exp(-w)) @ u.conj().T / np.exp(-w).sum())(*np.linalg.eigh(k))
    rho = np.kron(weight(ks), weight(kd))
    root = np.kron((v * np.sqrt(np.exp(-0.1 * levels))) @ v.conj().T, np.diag(np.sqrt(np.exp(-0.1 * np.arange(n)))))
    total, a = (levels[:, None] + np.arange(n)).ravel(), np.zeros((4 * n, 4 * n), complex)
    for x in set(total):  # a random projector for each sum of the levels
        i = np.where(total == x)[0]
        u = random_isometry(len(i), max(1, len(i) // 2), False)
        a[np.ix_(i, i)] = u @ u.conj().T
    a = np.kron(v, np.eye(n)) @ a @ np.kron(v, np.eye(n)).conj().T
    b = np.linalg.inv(root) @ a @ root
    check("a property of a part commutes with its state and has a projector of the rest as its partner", np.allclose(a @ rho, rho @ a) and np.allclose(b, b.conj().T) and np.allclose(b @ b, b))
    c = random_isometry(4 * n, 3, False)
    c = c @ c.conj().T
    check("  a random projector has none", np.linalg.norm(np.linalg.inv(root) @ c @ root - (np.linalg.inv(root) @ c @ root).conj().T) > 0.1)
    e = random_isometry(n, 1, False)
    shown = lambda t: np.einsum("iajb,ba->ij", (rho @ a).reshape(4, n, 4, n), flow(kd, t) @ e @ e.conj().T @ flow(kd, t).conj().T)
    check("the state of the system changes with the reading by exp(-iKt), and all readings are equally frequent", all(np.allclose(shown(t), flow(ks, t) @ shown(0) @ flow(ks, t).conj().T) for t in (1.0, 7.5, 40.0)) and np.linalg.norm(shown(7.5) - shown(0)) > 0.01 * np.trace(shown(0)).real)
    phi = random_isometry(4, 1, False)[:, 0]
    h = sum((v.conj().T @ phi)[i] * np.kron(v[:, i], np.eye(n)[9 - levels[i]]) for i in range(4))
    all_levels = np.ones(n) / np.sqrt(n)
    at = lambda t: np.einsum("ia,a->i", h.reshape(4, n), (flow(kd, t) @ all_levels).conj()) * np.sqrt(n)
    check("every pure state of the system occurs at t = 0 for a suitable property", np.allclose(np.outer(h, h.conj()) @ rho, rho @ np.outer(h, h.conj())) and np.isclose(abs(np.vdot(phi, at(0))), 1) and np.isclose(abs(np.vdot(flow(ks, 9.0) @ phi, at(9.0))), 1))


def sym3(get, x, y, z, dim):
    """Projector on total spin 3/2 of three spins, from the permutations."""
    a, b, c = get(x, y), get(y, z), get(x, z)
    return (np.eye(dim) + a + b + c + a @ b + b @ a) / 6


def pauli_from_swaps(get, x, y, z):
    """Three anticommuting reflections on the multiplicity space of total spin 1/2 (zero on spin 3/2)."""
    dim = get(x, y).shape[0]
    h = np.eye(dim) - sym3(get, x, y, z, dim)
    a, b, c = get(x, y), get(y, z), get(x, z)
    s3 = h @ (-a) @ h
    s1 = h @ (b - c) @ h / math.sqrt(3)
    return s1, -1j * s3 @ s1, s3


def expm_h(h):
    w, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * w)) @ v.conj().T


if __name__ == "__main__":
    premises()
    rule()
    labels()
    theorem_2()
    explicit_states()
    whole()
    time()
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks hold")
    raise SystemExit(0 if all(RESULTS) else 1)
