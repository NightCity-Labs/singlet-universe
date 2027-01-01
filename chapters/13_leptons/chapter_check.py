"""Every number of chapter 13 and tests of its derivations: python3 chapter_check.py (numpy, scipy; about half a minute). Writes numbers.json for figures.py.

Part 1: the exchange of the transported spin with one of the four spins of the family, with explicit spins (Secs. II and III).
Part 2: the rest, the neutrinos, and the choice of their final state (Secs. IV and VI).
Part 3: the masses and the mixing (Secs. V and VII and Appendix A). There the matrix is 2K = 1 - H.
Part 4: numbers that occur in the chapter alone.
"""
import functools
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve

HERE = os.path.dirname(os.path.abspath(__file__))
PI, EPS = math.pi, 1 / (8 * math.pi)
ALPHA = 1 / 137.035999177
ME, MMU, MTAU, DTAU = .51099895069, 105.6583755, 1776.93, .09           # MeV
SHARE = EPS ** 2 / 6
done = [0, 0]


def check(what, ok, note=''):
    done[1] += 1
    done[0] += bool(ok)
    print(('ok    ' if ok else 'WRONG ') + what + (f'   [{note}]' if note else ''))


def spins():
    HALF = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]


    class Spins:
        def __init__(self, n):
            self.n, self.one = n, np.eye(2 ** n)
            self.s = [[self.put(k, a) for a in range(3)] for k in range(n)]

        def put(self, k, a):
            m = np.eye(1)
            for q in range(self.n):
                m = np.kron(m, HALF[a] if q == k else np.eye(2))
            return m

        def vec(self, ks):
            return [sum(self.s[k][a] for k in ks) for a in range(3)]

        def sq(self, ks):
            return sum(v @ v for v in self.vec(ks)).real

        def swap(self, i, j):
            return self.one / 2 + 2 * sum(self.s[i][a] @ self.s[j][a] for a in range(3)).real

        def space(self, conditions, basis=None):
            """the states with the given eigenvalues of the given operators, as columns"""
            b = self.one if basis is None else basis
            u, w, vt = np.linalg.svd(np.vstack([(m - v * self.one) @ b for m, v in conditions]))
            return b @ vt[np.concatenate([w, np.zeros(len(vt) - len(w))]) < 1e-9].T


    FOUR, OTHERS, B, F_, U = (0, 1, 2, 3), (0, 1, 2), 3, 4, 5
    s = np.ones(3) / math.sqrt(3)
    NOT_S = np.eye(3) - np.outer(s, s)


    def families(q, base):
        """|j>: b forms a triplet with the spin j and the two others form a triplet; signs such that |s> is their sum"""
        sym = q.space([(q.swap(0, 1), 1), (q.swap(1, 2), 1)], base)
        out = []
        for j in OTHERS:
            k, l = (x for x in OTHERS if x != j)
            out.append(q.space([(q.swap(B, j), 1), (q.swap(k, l), 1)], base)[:, 0])
        out = np.array(out).T
        return out * np.sign(out.T @ sym[:, 0]), sym


    print('-- five spins with total spin 1/2')
    q5 = Spins(5)
    m = [(q5.sq(range(5)), .75), (q5.vec(range(5))[2].real, .5)]
    one, zero = q5.space(m + [(q5.sq(FOUR), 2)]), q5.space(m + [(q5.sq(FOUR), 0)])
    J, sym = families(q5, one)
    check('three states with total spin 1 of the four and two with total spin 0', one.shape[1] == 3 and zero.shape[1] == 2)
    check('the states |j> are orthonormal and |s> is their symmetric sum', np.allclose(J.T @ J, np.eye(3)) and np.allclose(abs(J @ s @ sym[:, 0]), 1))
    Pfb = q5.swap(F_, B)
    R, leak = J.T @ Pfb @ J, zero.T @ Pfb @ J
    pair = [q5.swap(B, j) @ q5.swap(*[x for x in OTHERS if x != j]) for j in OTHERS]
    check('the exchange of b with j times that of the two others is 1 on |j> and -1 on the two other states', all(np.allclose(J.T @ x @ J, 2 * np.diag(np.eye(3)[j]) - np.eye(3)) for j, x in enumerate(pair)))
    check('the exchange with b on the families: 0 on the diagonal and 1/2 elsewhere', np.allclose(R, (np.ones((3, 3)) - np.eye(3)) / 2))
    check('the singlet projector (1 - P_fb)/2 on the families is 3/4 (1 - |s><s|)', np.allclose(J.T @ (q5.one - Pfb) @ J / 2, .75 * NOT_S))
    check('of the norm of each row 1/2 stays with total spin 1 of the four and 1/2 goes to total spin 0', np.allclose((R ** 2).sum(0), .5) and np.allclose((leak ** 2).sum(0), .5))
    tot = sum((q5.one - q5.swap(F_, x)) / 2 for x in FOUR)
    check('summed over the four partners the projectors are the number 2 on the families', np.allclose(tot @ J, 2 * J))

    print('-- the surroundings weaken the exchange term: P_fb (1 - Sigma_x) with surroundings that return is (1 - eps) P_fb')
    def _weaker(n):
        dims = [2] * 5 + [n]; j_ = (n - 1) / 2; m_ = np.arange(j_, -j_ - 1, -1); up_ = np.diag(np.sqrt(j_ * (j_ + 1) - m_[1:] * (m_[1:] + 1)), 1)
        gen = lambda d: [(np.array([[0, 1], [1, 0]]) / 2 + 0j), np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5]) + 0j] if d == 2 else [(up_ + up_.T) / 2 + 0j, (up_ - up_.T) / 2j, np.diag(m_) + 0j]
        def at_(x, k):
            r = np.eye(1)
            for i, d in enumerate(dims): r = np.kron(r, x if i == k else np.eye(d))
            return r
        S_ = [[at_(x, k) for x in gen(dims[k])] for k in range(6)]; one = np.eye(32 * n); dot_ = lambda a, b: sum(x @ y for x, y in zip(S_[a], S_[b]))
        P_ = one / 2 + 2 * dot_(0, 1); back = lambda O: np.einsum('aibi->ab', O.reshape(32, n, 32, n)) / n
        return all(np.allclose(back(P_ @ (one - (one + 4 * dot_(x, 5)) / n)), (1 - 1 / n) * back(P_)) and np.allclose(back((one - (one + 4 * dot_(x, 5)) / n) @ P_), (1 - 1 / n) * back(P_)) for x in range(5))
    check('for each of the five spins, surroundings with 2, 3, 4 states', all(_weaker(n) for n in (2, 3, 4)))
    print('-- the return of the surroundings: the five spins act through their total spin')
    def big(n):                                                      # the three components of a spin with n states
        j = (n - 1) / 2; z = j - np.arange(n); up = np.diag(np.sqrt(j * (j + 1) - z[1:] * (z[1:] + 1)), 1)
        return [(up + up.T) / 2, (up - up.T) / 2j, np.diag(z)]
    whole = q5.vec(range(5)); ok = okc = True
    for n in (2, 3, 6):
        S = (np.eye(32 * n) + 4 * sum(np.kron(w, g) for w, g in zip(whole, big(n)))) / n
        mean = lambda x: np.einsum('aibi->ab', x.reshape(32, n, 32, n)) / n                     # state of the surroundings without a direction
        ok &= np.allclose(J.T @ mean(S) @ J, np.eye(3) / n) and np.allclose(J.T @ mean(S @ (S - np.eye(32 * n) / n)) @ J, (1 - 1 / n ** 2) * np.eye(3))
        for x in range(5):
            for y in range(5):
                gx, gy = (4 / n * sum(np.kron(q5.s[i][a], big(n)[a]) for a in range(3)) for i in (x, y)); okc &= np.allclose(mean(gx @ gy), (1 - 1 / n ** 2) * 4 / 3 * sum(q5.s[x][a] @ q5.s[y][a] for a in range(3)))
    check('amplitude of the return 1 - eps^2 for every family, with all correlations of the five spins', ok)
    check('for two single spins x and y it is (1 - eps^2) 4/3 s_x.s_y', okc)
    three = 4 / 3 * J.T @ q5.sq(OTHERS) @ J
    check('in the electron the three equivalent spins contribute 5 and the terms with f and b -4', np.isclose(s @ three @ s, 5) and np.allclose(4 / 3 * J.T @ sum(v @ v for v in whole) @ J, np.eye(3)))

    print('-- the two reflections')
    C = np.roll(np.eye(3), 1, axis=0)
    A = (C - C.T) / math.sqrt(3)                                     # real and antisymmetric, a rotation by 90 degrees on the doublet
    W0 = leak.T / math.sqrt(.75)                                     # total spin 0 -> doublet of the families, commutes with the permutations
    check('the return W0 is an isometry onto the doublet', np.allclose(W0.T @ W0, np.eye(2)) and np.allclose(W0 @ W0.T, NOT_S))
    base = np.hstack([J, zero])
    red = lambda x: (base.T @ x @ base).real
    t = q5.vec(OTHERS)
    dot = lambda a, b: q5.one / 2 + 2 * sum(x @ y for x, y in zip(a, b)).real
    Pft, Ptb = dot(q5.s[F_], t), dot(t, q5.s[B])
    D3 = base @ np.block([[NOT_S, np.zeros((3, 2))], [np.zeros((2, 3)), np.eye(2)]])  # total spin 1/2 of the three others
    P1, P2, P3 = (D3.T @ x @ D3 for x in (Pfb, Pft, Ptb))
    E = D3.T @ D3
    check('f, b and the spin t = 1/2 of the three others: three reflections with the sum zero', all(np.allclose(x @ x, E) for x in (P1, P2, P3)) and np.allclose(P1 + P2 + P3, 0))
    check('P_tb is +1 for total spin 1 of the four and -1 for total spin 0', np.allclose(P3, np.diag([1, 1, 1, -1, -1]) @ E))
    D = (P2 - P1) / math.sqrt(3)
    check('D = (P_ft - P_fb)/sqrt3 is a reflection that anticommutes with P_tb', np.allclose(D @ D, E) and np.allclose(D @ P3 + P3 @ D, 0))
    om = np.exp(2j * math.pi / 3)
    ek = [np.array([1, om ** k, om ** (2 * k)]) / math.sqrt(3) for k in range(3)]
    rel = {}
    for k in (1, 2):
        i = np.concatenate([ek[k], np.zeros(2)])
        for sign in (1, -1):
            f = i + sign * D @ i
            rel[k, sign] = np.vdot(f, P1 @ i) / np.vdot(f, i)
            rel[k, sign, 'overlap'] = abs(np.vdot(f, i)) ** 2 / np.vdot(f, f).real
    check('its eigenstates have the overlap 1/sqrt2 with the states of the families', all(np.isclose(rel[k, x, 'overlap'], .5) for k in (1, 2) for x in (1, -1)))
    levels = (-.5 - math.sqrt(3) / 2, -.5 + math.sqrt(3) / 2)
    check('the relative amplitude of P_fb is -1.366 for D = 1 and 0.366 for D = -1', all(np.isclose(rel[k, 1], levels[0]) and np.isclose(rel[k, -1], levels[1]) for k in (1, 2)))

    print('-- the return of the part with total spin 0')
    Hof = lambda W: R + W @ leak
    chi = 1j * A
    H = Hof(chi @ W0)
    K = lambda h: np.linalg.svd((np.eye(3) - h) / 2)[1] ** 2
    check('returned with i times the cyclic rotation: rows of unit norm, zero diagonal, Hermitian, eigenvalues 1, 0.366, -1.366', np.allclose((abs(H) ** 2).sum(0), 1) and np.allclose(np.diag(H), 0) and np.allclose(H, H.conj().T)
          and np.allclose(np.linalg.eigvalsh(H), sorted((*levels, 1))))
    k_ = np.linalg.eigvalsh(np.eye(3) - H)
    check("Koide's ratio 2/3", np.isclose((k_ ** 2).sum() / k_.sum() ** 2, 2 / 3))
    # every isometry that commutes with the cyclic permutations: phases on the two cyclic states
    ret = lambda a, b: np.exp(1j * a) * np.outer(ek[1], ek[1].conj()) + np.exp(1j * b) * np.outer(ek[2], ek[2].conj())
    rng, ok_norm, ok_diag, ok_mass = np.random.default_rng(1), True, True, True
    for _ in range(300):
        a, b = rng.uniform(0, 2 * math.pi, 2)
        h = Hof(ret(a, b) @ W0)
        ok_norm &= np.isclose((abs(h) ** 2).sum(), 3 + 2 * np.real(np.trace(R.T @ (h - R)))) and np.allclose(np.diag(h), (np.exp(1j * a) + np.exp(1j * b)) / math.sqrt(12))
        h = Hof(ret(a, a + math.pi) @ W0)
        ok_diag &= np.allclose(np.diag(h), 0) and np.allclose((abs(h) ** 2).sum(0), 1)
        c = 3 * math.sqrt(3) / 8 * abs(math.cos(a))
        ok_mass &= np.allclose(np.sort(K(h)), [0, .75 - c, .75 + c])
    check('a cyclic isometry has two phases; the diagonal is zero only if they are opposite', ok_norm and ok_diag)
    check('every return with zero diagonal gives rows of unit norm', ok_diag)
    check('masses 0 and 3/4 -+ (3 sqrt3/8) cos a, with a the phase: the sum is fixed, the energy is lowest for a = 0 or pi, where H is Hermitian', ok_mass)
    two = lambda t: .75 - 3 * math.sqrt(3) / 8 * np.cos(t)
    ok_pair = all(np.allclose(np.sort(K(Hof(ret(x, y) @ W0))), np.sort([0, two(x), two(y)])) for x, y in rng.uniform(0, 2 * math.pi, (40, 2)))
    check('two independent phases give the masses 3/4 - (3 sqrt3/8) cos of each, between 0.1005 and 1.3995', ok_pair and np.allclose([two(0), two(math.pi)], [.1005, 1.3995], atol=5e-5))
    energy = lambda m1, m2, p: -2 * (np.sqrt(p * p + m1 ** 2) + np.sqrt(p * p + m2 ** 2))
    x, y = two(rng.uniform(0, 2 * math.pi, 20000)), two(rng.uniform(0, 2 * math.pi, 20000)); lo, hi = two(0), two(math.pi); moment = (.03, .1, .3, 1, 3, 10, 30)
    check('at a fixed sum of the masses no pair of phases has a lower energy than the odd return, at seven momenta', all((energy(x / (x + y), y / (x + y), p) >= energy(lo / 1.5, hi / 1.5, p) - 1e-12).all() for p in moment))
    root = np.sqrt(x * x + y * y)
    check('at a fixed m_0 or a fixed sum of the squares two equal masses have the lowest energy; at a fixed sum they have the highest', all((energy(x, y, p) >= energy(hi, hi, p) - 1e-12).all() and (energy(x / root, y / root, p) >= energy(math.sqrt(.5), math.sqrt(.5), p) - 1e-12).all()
          and (energy(x / (x + y), y / (x + y), p) <= energy(.5, .5, p) + 1e-12).all() for p in moment))
    check('a return that commutes with all permutations gives two equal masses and a diagonal that is not zero', all(np.isclose(*np.sort(K(Hof(np.exp(1j * a) * W0)))[1:]) and abs(np.diag(Hof(np.exp(1j * a) * W0))[0]) > .5 for a in (0, .7, math.pi / 2, math.pi)))

    # the four partners: the family space in one basis for all, K_x for the partner x
    Kx = []
    for x in FOUR:
        o3 = [y for y in FOUR if y != x]
        out = []
        for j in o3:
            k, l = (y for y in o3 if y != j)
            out.append(q5.space([(q5.swap(x, j), 1), (q5.swap(k, l), 1)], one)[:, 0])
        out = np.array(out).T
        sx = q5.space([(q5.swap(o3[0], o3[1]), 1), (q5.swap(o3[1], o3[2]), 1)], one)[:, 0]
        G = J.T @ (out * np.sign(out.T @ sx))
        k_ = G @ (np.eye(3) - H) @ G.T / 2
        Kx.append(k_.conj().T @ k_)
    energy = lambda M, p: -np.sqrt(p * p + np.linalg.eigvalsh(M).clip(0) ** 2).sum()
    ok = all(np.isclose(np.trace(x).real, 1.5) for x in Kx)
    for _ in range(300):
        pr = rng.dirichlet(np.ones(4) * .5)
        ok &= all(energy(sum(a * x for a, x in zip(pr, Kx)), p) >= energy(Kx[0], p) - 1e-12 for p in (.03, .3, 3, 30))
    check('a mixture of the four partners has the same sum of the masses and a higher energy at every momentum', ok)

    swaps = [q5.swap(*[x for x in OTHERS if x != j]) for j in OTHERS]
    check('the part that leaves |j> is even under the exchange of the two spins other than b and j', all(np.allclose(zero.T @ x @ zero @ leak[:, j], leak[:, j]) for j, x in enumerate(swaps)))
    odd = np.vstack([np.kron(np.eye(2), J.T @ x @ J) + np.kron((zero.T @ x @ zero).T, np.eye(3)) for x in swaps])
    null = np.linalg.svd(odd)[2][np.linalg.svd(odd, compute_uv=False) < 1e-9]
    Wodd = null[0].reshape(2, 3).T * math.sqrt(2)
    check('there is one return that is odd under all three exchanges, the cyclic rotation of W0, with zero diagonal and rows of unit norm for every phase', len(null) == 1 and np.allclose(abs(np.sum(Wodd * (A @ W0))), 2)
          and all(np.allclose(np.diag(Hof(np.exp(1j * x) * Wodd)), 0) and np.allclose((abs(Hof(np.exp(1j * x) * Wodd)) ** 2).sum(0), 1) for x in np.linspace(0, 6, 13)))
    triple = sum(q5.s[0][a] @ (q5.s[1][(a + 1) % 3] @ q5.s[2][(a + 2) % 3] - q5.s[1][(a + 2) % 3] @ q5.s[2][(a + 1) % 3]) for a in range(3))
    Ht = J.T @ (Pfb + 2 * triple) @ J
    check('H = P_fb + 2 s1.(s2 x s3) on the families, and the triple product is a commutator of two exchanges', (np.allclose(Ht, H) or np.allclose(Ht, H.conj())) and np.allclose(q5.swap(0, 1) @ q5.swap(1, 2) - q5.swap(1, 2) @ q5.swap(0, 1), -4j * triple))
    dbl = np.linalg.eigh(NOT_S)[1][:, 1:]                           # the doublet of the families
    alg = [dbl.T @ (J.T @ x @ J) @ dbl for x in swaps]
    act = np.array([np.kron(x, x) for x in alg])                    # M -> x M x
    inv = [np.linalg.matrix_rank(np.vstack([y - sg * np.eye(4) for y in act]), tol=1e-9) for sg in (1, -1)]
    check('on the doublet one operator is even under all exchanges, the number 1, and one is odd, the triple product; the sum of the exchanges is zero', inv == [3, 3] and np.allclose(sum(alg), 0) and np.allclose(alg[0] @ (dbl.T @ J.T @ triple @ J @ dbl) @ alg[0], -dbl.T @ J.T @ triple @ J @ dbl))
    def parts(m):
        """the return from total spin 0 of the four to the families in the operator m: its even part, its odd part, and the rest"""
        x = J.T @ m @ zero
        e, o = np.vdot(W0, x) / 2, np.vdot(A @ W0, x) / 2
        return e, o, np.linalg.norm(x - e * W0 - o * A @ W0)


    def modes(ks):
        """each of the four modes, sigma_1, sigma_2, sigma_3 and 1, on a different one of the four spins, antisymmetric in the modes"""
        out = 0
        for p in itertools.permutations(range(4)):
            o = np.linalg.det(np.eye(4)[list(p)]) * q5.one
            for k, mode in zip(ks, p):
                o = o if mode == 3 else o @ (2 * q5.s[k][mode])
            out = out + o
        return out


    Pf = [q5.swap(F_, k) for k in OTHERS]
    both = sum(Pf[k] @ Pf[l] for k in OTHERS for l in OTHERS if k != l)
    diff = sum(Pf[k] @ Pf[(k + 1) % 3] - Pf[(k + 1) % 3] @ Pf[k] for k in OTHERS)
    check('one exchange of f, and two different ones added over both orders, give an even return; the difference of the orders an odd one', all(abs(parts(x)[0]) > .1 and abs(parts(x)[1]) + parts(x)[2] < 1e-9 for x in (Pfb, sum(Pf), both)) and abs(parts(diff)[1]) > .1 and abs(parts(diff)[0]) + parts(diff)[2] < 1e-9)
    M4 = modes((F_, *OTHERS))
    check('four modes on f and the three others: Hermitian, odd under every exchange of these four, and an odd return with a real coefficient of i A W0', np.allclose(M4, M4.conj().T) and all(np.allclose(q5.swap(x, y) @ M4 @ q5.swap(x, y), -M4) for x, y in itertools.combinations((F_, *OTHERS), 2))
          and abs(parts(M4)[1].real) + abs(parts(M4)[0]) + parts(M4)[2] < 1e-9 and abs(parts(M4)[1].imag) > .1)
    grid = [(x, y) for x in np.linspace(0, 2 * math.pi, 41) for y in np.linspace(0, 2 * math.pi, 41)]
    low = min(grid, key=lambda g: -np.sqrt(1 + K(Hof(ret(*g) @ W0)) ** 2).sum())
    check('without the zero diagonal the lowest energy has both phases pi and two equal masses of 1.3995', np.allclose(low, math.pi) and np.allclose(np.sort(K(Hof(ret(math.pi, math.pi) @ W0))), [0, 1.3995, 1.3995], atol=1e-4))
    sgn = np.diag([1, 1, 1, -1, -1.])
    check('P_tb interchanges P_fb and P_ft, and reverses D', np.allclose(sgn @ P1 @ sgn, P2) and np.allclose(sgn @ D @ sgn, -D))
    i = np.concatenate([ek[1], np.zeros(2)]); f = i - D @ i
    check('for the one final state D = -1 the three exchanges have the relative amplitudes 1, 0.366, -1.366', np.allclose([np.vdot(f, x @ i) / np.vdot(f, i) for x in (P3, P1, P2)], [1, levels[1], levels[0]]))

    print('-- six spins with total spin 0, the last one the unpaired spin u of the vacuum')
    q6 = Spins(6)
    tot0 = [(q6.sq(range(6)), 0)]
    one6, zero6 = q6.space(tot0 + [(q6.sq(FOUR), 2)]), q6.space(tot0 + [(q6.sq(FOUR), 0)])
    J6, sym6 = families(q6, one6)
    sing = lambda i, j: (q6.one - q6.swap(i, j)) / 2
    check('three states with total spin 1 of the four and two with total spin 0', one6.shape[1] == 3 and zero6.shape[1] == 2)
    check('f and u are in a triplet for every family: the projector on their singlet gives zero', np.allclose(sing(F_, U) @ J6, 0))
    check('f and u are in a singlet if the four have total spin 0', np.allclose(sing(F_, U) @ zero6, zero6))
    X = sing(F_, B) @ J6
    check('the singlet of f with b: 3/4 (1 - |s><s|) again', np.allclose(X.T @ X, .75 * NOT_S))
    check('after it u and the three others have total spin 0, and the three others total spin 1/2', np.allclose(q6.sq((*OTHERS, U)) @ X, 0) and np.allclose(q6.sq(OTHERS) @ X, .75 * X))
    check('for |s> the three others have total spin 3/2, so u cannot compensate them', np.allclose(q6.sq(OTHERS) @ J6 @ s, 3.75 * J6 @ s))


def neutrinos():
    rng = np.random.default_rng(3)
    # spins
    sx, sy, sz = np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])
    def op(a, i, n): return np.kron(np.kron(np.eye(2 ** i), a), np.eye(2 ** (n - i - 1)))
    S = [sum(op(a, i, 4) for i in range(4)) for a in (sx, sy, sz)]
    J2 = sum(a @ a for a in S)
    val = np.linalg.eigvalsh(J2)
    check('four spins 1/2 have total spin 1 in three ways', round((abs(val - 2) < 1e-9).sum() / 3) == 3)
    swap = lambda i, j, n: np.eye(2 ** n) / 2 + 2 * sum(op(a, i, n) @ op(a, j, n) for a in (sx, sy, sz))
    w, v = np.linalg.eigh(J2 + 10 * S[2])
    top = v[:, abs(w - 12) < 1e-9]                               # J = 1, m = 1: the three-dimensional multiplicity space
    chi = lambda g: np.trace(top.conj().T @ g @ top).real
    c3 = swap(0, 1, 4) @ swap(1, 2, 4)
    check('under permutations of the three positions they transform like the three positions (up to the sign of an odd one)', top.shape[1] == 3 and np.isclose(chi(c3), 0) and np.isclose(abs(chi(swap(0, 1, 4))), 1),
          f'characters 3, {chi(swap(0, 1, 4)):.3f}, {chi(c3):.3f}')

    # the exchange amplitude: one reversed spin among the positions 1, 2, 3 and the transported spin 4, amplitudes that add up to zero
    fam = {1: np.array([-1, 1, 1, -1]) / 2, 2: np.array([1, -1, 1, -1]) / 2, 3: np.array([1, 1, -1, -1]) / 2}
    def ex(i, j, a):
        a = a.copy(); a[[i - 1, j - 1]] = a[[j - 1, i - 1]]; return a
    check('the family states are orthonormal, |j> is even under P_4j and under the exchange of the two others, P_4k|j> = -|m>',
          np.allclose([[fam[i] @ fam[j] for i in fam] for j in fam], np.eye(3)) and all(np.allclose(ex(4, j, fam[j]), fam[j]) and np.allclose(ex(k, m, fam[j]), fam[j]) and np.allclose(ex(4, k, fam[j]), -fam[m]) for j, k, m in itertools.permutations((1, 2, 3))))
    psi = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); Hr = np.zeros((3, 3), complex)
    for j in fam:
        v_ = sum(psi[k, j] * ex(4, k, fam[j]).astype(complex) for k in fam if k != j); Hr[:, j - 1] = [fam[k] @ v_ for k in fam]
    check('H_jj = 0, and the norm of a column is the norm of the amplitudes psi_kj', np.allclose(np.diag(Hr), 0) and np.allclose((abs(Hr) ** 2).sum(0), [sum(abs(psi[k, j]) ** 2 for k in fam if k != j) for j in fam]))
    rows = []
    for k in range(3):
        for t in range(2):
            m = np.zeros((3, 3)); m[k if t else slice(None), slice(None) if t else k] = 1; rows.append(m.ravel())
    rows += [np.outer(np.eye(3)[k], np.eye(3)[k]).ravel() for k in range(3)]
    null = np.linalg.svd(np.array(rows))[2][np.linalg.matrix_rank(np.array(rows)):]
    Cy = np.roll(np.eye(3), 1, axis=0)
    check('zero diagonal and equal sums of rows and columns leave one number, along C - C^-1', len(null) == 1 and np.isclose(abs(null[0] @ (Cy - Cy.T).ravel()), np.linalg.norm(Cy - Cy.T)))

    # the two exchange operators
    def refl(x): return np.array([[math.cos(x), math.sin(x)], [math.sin(x), -math.cos(x)]])
    Z3, X3, Y3 = refl(0), refl(2 * math.pi / 3), refl(-2 * math.pi / 3)      # P_ta, P_sa, P_st on the doublet
    L2, D2 = X3 + Y3, (Y3 - X3) / math.sqrt(3)
    check('on the doublet the three exchanges add up to zero, L = -P_ta, L^2 = D^2 = 1, LD + DL = 0', np.allclose(X3 + Y3 + Z3, 0) and np.allclose(L2, -Z3) and np.allclose(L2 @ L2, np.eye(2)) and np.allclose(D2 @ D2, np.eye(2)) and np.allclose(L2 @ D2 + D2 @ L2, 0))
    lv, Lv = np.linalg.eigh(L2); dv, Dv = np.linalg.eigh(D2)
    check('every eigenstate of the one has the overlap 1/sqrt2 with every eigenstate of the other', np.allclose((Lv.T @ Dv) ** 2, .5))
    W3 = np.exp(2j * math.pi * np.outer(range(3), range(3)) / 3) / math.sqrt(3)
    C = np.roll(np.eye(3), 1, axis=0)
    s = np.ones(3) / math.sqrt(3)
    def share(i, f, mir=(Z3, X3, Y3)): return np.array([np.vdot(f, m @ i) / np.vdot(f, i) for m in mir])
    def Hof(p): return W3 @ np.diag(p) @ W3.conj().T
    ok = True
    for _ in range(400):
        i, f = (np.array([math.cos(x), math.sin(x)]) for x in rng.uniform(0, math.pi, 2)); o = (i @ f) ** 2
        if o < 1e-3: continue
        p = share(i, f); h = Hof(p); K = (1 - p) / 2
        ok &= np.allclose(np.diag(h), 0) and np.allclose((abs(h) ** 2).sum(0), 1 / (2 * o)) and np.allclose(h, h.conj().T) and np.isclose((K ** 2).sum() / K.sum() ** 2, 1 / 3 + 1 / (6 * o)) and np.isclose(K.sum(), 1.5) and np.allclose(h @ C, C @ h)
    check('for any two real states: H circulant and Hermitian, zero diagonal, rows 1/2<f|i>^2, tr K^2/(tr K)^2 = 1/3 + 1/6<f|i>^2, tr K = 3/2', ok)
    sets = {l: [np.sort(((1 - share(Lv[:, 0 if l < 0 else 1], Dv[:, k])) / 2) ** 2) for k in (0, 1)] for l in (-1, 1)}
    check('masses 0, 0.1005, 1.3995 and 0.0335, 0.4665, 1, the same for both final states, sums 3/2, squares 63/32 and 39/32', np.allclose(sets[-1], [[0, .1005, 1.3995]] * 2, atol=1e-4) and np.allclose(sets[1], [[.0335, .4665, 1]] * 2, atol=1e-4)
          and all(np.isclose(x.sum(), 1.5) for v in sets.values() for x in v) and np.isclose((sets[-1][0] ** 2).sum(), 63 / 32) and np.isclose((sets[1][0] ** 2).sum(), 39 / 32))
    check('the energy is lower for L = -1 at every momentum', all(np.sqrt(p * p + sets[-1][0] ** 2).sum() > np.sqrt(p * p + sets[1][0] ** 2).sum() for p in np.geomspace(1e-3, 1e3, 200)))
    h1 = [Hof(share(Lv[:, 0], Dv[:, k])) for k in (0, 1)]
    check('H|s> = |s>, x = (1 +- i)/2, and the two final states are related by complex conjugation and by an odd permutation', all(np.allclose(h @ s, s) and np.isclose(h[1, 0].real, .5) and np.isclose(abs(h[1, 0].imag), .5) for h in h1) and np.allclose(h1[0].conj(), h1[1])
          and np.allclose(np.eye(3)[[0, 2, 1]] @ h1[0] @ np.eye(3)[[0, 2, 1]], h1[1]))
    def angle(g):                                                  # two reflections at the angle g between their directions
        i, f = np.array([1., 0]), np.array([math.cos(g / 2), math.sin(g / 2)]); K = (1 - share(i, f)) / 2; return (K ** 2).sum() / K.sum() ** 2
    check('80, 90 and 100 degrees between the operators: 0.617, 2/3, 0.737', np.allclose([angle(math.radians(g)) for g in (80, 90, 100)], (.617, 2 / 3, .737), atol=6e-4))

    EPS = 1 / (8 * math.pi)
    def turned(d):                                                 # the rest turns both operators by d, so their eigenstates by d/2
        r = np.array([[math.cos(d / 2), -math.sin(d / 2)], [math.sin(d / 2), math.cos(d / 2)]]); return r @ Lv[:, 0], r @ Dv[:, 1]
    def turn_for(q):
        lo, hi = 0., math.pi / 4
        for _ in range(80):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if math.cos(mid) - math.sin(mid) > q else (lo, mid)
        return lo
    ok = True
    for q in (.99, 1 - EPS, .9, .6):
        for sg in (1, -1):
            p = share(*turned(sg * turn_for(q)))
            if np.isclose(p[0], q): h = Hof(p); ok &= np.allclose(h @ s, q * s) and np.allclose((abs(h) ** 2).sum(0), 1) and np.isclose((((1 - p) / 2) ** 2).sum() / ((1 - p) / 2).sum() ** 2, 2 / 3); break
        else: ok = False
    check('a rotation of both operators by delta gives H|s> = (cos delta - sin delta)|s>, keeps the unit norm and Koide', ok, f'delta = {math.degrees(turn_for(1 - EPS)):.2f} degrees')
    G3 = X3 @ Y3
    check('real operators on the doublet that commute with the cyclic permutations: two, the rotations and their multiples', 4 - np.linalg.matrix_rank(np.array([(lambda e: (e @ G3 - G3 @ e).ravel())(e_) for e_ in np.eye(4).reshape(4, 2, 2)])) == 2)
    def m2(q):                                                     # masses for the eigenvalue q of H on |s>, unit rows
        a, b = 1 + q / 2, math.sqrt(3) * math.sqrt(.5 - q * q / 4); return np.sort([((1 - q) / 2) ** 2, ((a + b) / 2) ** 2, ((a - b) / 2) ** 2])[::-1]
    check('fraction of the electron eps^2/6', np.isclose(m2(1 - EPS)[2] / m2(1 - EPS).sum(), EPS ** 2 / 6))
    def koide(m): return m.sum() / np.sqrt(m).sum() ** 2
    Hq = [Hof(share(*turned(x * turn_for(1 - EPS)))) for x in (1, -1)]
    Hq = [h for h in Hq if np.isclose((s @ h @ s).real, 1 - EPS)][0]
    kk = np.linalg.eigvalsh(np.eye(3) - (1 - EPS ** 2) * Hq) ** 2
    check('a factor 1 - lambda^2 on H alone violates Koide by 1.6e-3', round(abs(koide(kk) * 1.5 - 1) * 1e4) == 16, f'{koide(kk):.5f}')
    fac = []
    for _ in range(100):                                           # a part of the field removed: states sum_i u_i phi_i with sum phi_i = 0
        phi = rng.normal(size=(3, 6)) + 1j * rng.normal(size=(3, 6)); phi -= phi.mean(0); g_ = phi.conj() @ phi.T
        on = lambda a, b: np.sum(((a - b) * np.eye(3) + b) * g_).real
        fac.append(on(.3, -.7) / on(1, .5))
    check('an operator on the spins that treats the positions alike is one number times the norm, for every field', np.ptp(fac) < 1e-9)

    # the correlation with the rest
    ok = True
    for J2_ in (1, 2, 3, 6):                                    # rest of total spin J = J2_/2
        J = J2_ / 2; m = np.arange(J, -J - 1, -1); d = len(m)
        jz = np.diag(m); jp = np.diag([math.sqrt(J * (J + 1) - x * (x + 1)) for x in m[1:]], 1); jx, jy = (jp + jp.T) / 2, (jp - jp.T) / 2j
        Sg = (np.eye(2 * d) + 4 * sum(np.kron(a, b) for a, b in zip((sx, sy, sz), (jx, jy, jz)))) / (2 * J + 1)
        ok &= np.allclose(Sg @ Sg, np.eye(2 * d)) and np.allclose(np.einsum('iaib->ab', Sg.reshape(2, d, 2, d)) / 2, np.eye(d) / (2 * J + 1))
    check('for a rest of fixed J: Sigma^2 = 1, and the part that does not act on the spin is 1/(2J+1)', ok)
    check('2J+1 = 25 and 27 with the probabilities 0.934 and 0.066 have the mean 8 pi', round((27 - 1 / EPS) / 2, 3) == .934 and round((1 / EPS - 25) / 2, 3) == .066)
    R = 1.7; T = 1 / (2 * math.pi * R); lam = (T / 8) / (1 / (2 * R))
    ok = True
    for J in (1, 2):                                               # spin 1/2, rest J, others 1/2 and J, total spin zero
        def spin(j):
            m = np.arange(j, -j - 1, -1); jp = np.diag([math.sqrt(j * (j + 1) - x * (x + 1)) for x in m[1:]], 1); return [(jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(m)]
        ds = (2, 2 * J + 1, 2, 2 * J + 1); sp = [spin(.5), spin(J), spin(.5), spin(J)]; one_ = np.eye(1)
        def put(k, x):
            o = one_
            for n in range(4): o = np.kron(o, sp[k][x] if n == k else np.eye(ds[n]))
            return o
        F = [[put(k, x) for x in range(3)] for k in range(4)]; tot2 = sum(sum(F[k][x] for k in range(4)) @ sum(F[k][x] for k in range(4)) for x in range(3)).real
        ev, U_ = np.linalg.eigh(tot2); z0 = U_[:, ev < 1e-8]; ps = z0 @ rng.normal(size=z0.shape[1])
        Sg = (np.eye(len(ps)) + 4 * sum(F[0][x] @ F[1][x] for x in range(3)).real) / (2 * J + 1); K2 = sum((F[2][x] + F[3][x]) @ (F[2][x] + F[3][x]) for x in range(3)).real
        lo, hi = (J - .5) * (J + .5), (J + .5) * (J + 1.5); ok &= np.allclose(Sg @ ps, 2 * (K2 @ ps - lo * ps) / (hi - lo) - ps)
    check('with total spin zero the orientation of the spin and the rest is the total spin of all others', ok)
    check('lambda = (T/8)/(1/2R) = 1/8 pi for any radius', np.isclose(lam, EPS), f'{lam:.6f}')
    d = 6; psi = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); psi /= np.linalg.norm(psi); h = rng.normal(size=(d, d)); h = h + h.T
    q_, _ = np.linalg.qr(rng.normal(size=(d, d))); B = [q_[:, :2] @ q_[:, :2].T, q_[:, 2:] @ q_[:, 2:].T]
    check('a measurement by the rest leaves the mean energy of a part', np.isclose(sum(np.trace(h @ psi @ b @ psi.conj().T) for b in B), np.trace(h @ psi @ psi.conj().T)))
    # the neutrinos: one reversed spin among four, amplitudes that add up to zero, order s, t, alpha, beta
    u = lambda *a: np.array(a, float) / np.linalg.norm(a)
    el, cc, zz, bb, n1 = u(1, 1, 1, -3), u(1, 0, -1, 0), u(1, -2, 1, 0), u(1, -1, 1, -1), u(0, 1, 0, -1)
    def X(i, j):
        m = np.eye(4); m[[i, j]] = m[[j, i]]; return m
    one = [sum(op(sx - 1j * sy, i, 4)[:, 0] * a[i] for i in range(4)) for a in (el, cc, zz)]      # the states of four real spins
    check('one reversed spin with amplitudes that add to zero is total spin 1, and an exchange of spins exchanges the amplitudes',
          all(np.allclose(J2 @ q, 2 * q) for q in one) and all(np.allclose(swap(i, j, 4) @ sum(op(sx - 1j * sy, k, 4)[:, 0] * a[k] for k in range(4)), sum(op(sx - 1j * sy, k, 4)[:, 0] * (X(i, j) @ a)[k] for k in range(4))) for a in (el, cc, zz, bb, n1) for i, j in ((0, 1), (0, 2), (1, 3))))
    pos = {'el': u(1, 1, 1), 'c': u(1, 0, -1), 'z': -u(1, -2, 1), 'b': u(0, 1, 0), 'n1': u(1, 0, 1)}
    T = np.outer(pos['el'], el) + np.outer(pos['c'], cc) + np.outer(pos['z'], zz)
    check('the same states in the basis of the positions', np.allclose(T @ bb, pos['b']) and np.allclose(T @ n1, pos['n1']) and np.isclose(np.linalg.norm(T @ bb), 1))
    W = (np.eye(4) + X(1, 3)) / 2
    check('the weight (1 + P_t beta)/2 is zero on nu_1 and one on c, b', np.allclose(W @ n1, 0) and np.allclose(W @ cc, cc) and np.allclose(W @ bb, bb))
    Bp = np.array([cc, zz]).T
    Lm, Rm = Bp.T @ (X(0, 2) + X(0, 1)) @ Bp, Bp.T @ (X(0, 1) - X(0, 2)) @ Bp / math.sqrt(3)
    check('L = -P_t alpha on the plane, and P_st - P_s alpha is the only symmetric operator there that is odd under it', np.allclose(Lm, -Bp.T @ X(1, 2) @ Bp) and np.linalg.matrix_rank(np.array([(lambda e: (e @ Lm + Lm @ e).ravel())(np.array(e_, float)) for e_ in ([[1, 0], [0, 0]], [[0, 0], [0, 1]], [[0, 1], [1, 0]])])) == 2)
    check('L^2 = R^2 = 1 and LR + RL = 0 on the plane of c and z', np.allclose(Lm @ Lm, np.eye(2)) and np.allclose(Rm @ Rm, np.eye(2)) and np.allclose(Lm @ Rm + Rm @ Lm, 0))
    wl, vl = np.linalg.eigh(Lm); n3 = np.array([math.cos(math.pi / 12), -math.sin(math.pi / 12)])
    li = [vl[:, k] * np.sign(vl[:, k] @ n3) for k in (0, 1)]; ni = [(q + n3) / np.linalg.norm(q + n3) for q in li]
    check('R = 1 on cos 15 c - sin 15 z, overlaps 1/sqrt2, and the heavy states at 22.5 degrees on either side', np.allclose(Rm @ n3, n3) and np.allclose([q @ n3 for q in li], 1 / math.sqrt(2)) and np.isclose(ni[0] @ ni[1], 1 / math.sqrt(2)) and np.allclose([q @ n3 for q in ni], math.cos(math.pi / 8)))
    mD = sum(np.outer(q, w_) for q, w_ in zip(li, ni))
    Bq = np.array([pos['c'], pos['b']]).T
    check('the transition is cos(pi/8) + sin(pi/8) R, symmetric, and with V on both sides the light masses stay', np.allclose(mD, math.cos(math.pi / 8) * np.eye(2) + math.sin(math.pi / 8) * Rm) and np.allclose((Bq @ mD @ Bq.T) @ (Bq @ mD @ Bq.T).T, (Bq @ mD) @ (Bq @ mD).T) and np.allclose(np.linalg.eigvalsh(mD), (.5412, 1.3066), atol=1e-4))
    pq, rq = .5 + math.sqrt(3) / 4 / math.sqrt(2), 1 - math.sqrt(3) / 2 / math.sqrt(2)
    check('m_D m_D^T = 1 + R/sqrt2, and the mass matrix in the basis |j>', np.allclose(mD @ mD.T, np.eye(2) + Rm / math.sqrt(2)) and np.allclose(Bq @ mD @ mD.T @ Bq.T, [[pq, -.25, -pq], [-.25, rq, .25], [-pq, .25, pq]]))
    # the exchange energy across the horizon: 1/4 T times the sum of P, and 1/8 T (n_A - n_B)^2
    cst = lambda na, nb: -na * nb / 4 - (-(na ** 2) / 2 - nb ** 2 / 2) / 4 - (na - nb) ** 2 / 8
    check('-n_A n_B/4 is 1/4 of the sums of P, which are -n^2/2, and (n_A - n_B)^2/8', all(abs(cst(a_, b_)) < 1e-12 for a_ in range(1, 9) for b_ in range(1, 9)))
    ok = True
    for S_ in (0, .5, 1, 1.5): ok &= np.isclose(-2 * S_ * (S_ + 1), -((2 * S_ + 1) ** 2 - 1) / 2)
    check('the sum of P over the pairs across the horizon is -n^2/2 up to a constant', ok)
    hor = lambda na, nb: (-na * na / 8 - nb * nb / 8, (na - nb) ** 2 / 8)
    ok = True
    for n_ in range(1, 30):                                       # a spin added to equal multiplets, parallel with (1 + 1/n)/2
        q_ = (1 + 1 / n_) / 2; ch = [q_ * x + (1 - q_) * y - z for x, y, z in zip(hor(n_ + 1, n_), hor(n_ - 1, n_), hor(n_, n_))]
        ok &= np.allclose(ch, (-3 / 8, 1 / 8))
    check('a spin added to equal multiplets changes the two parts by -3T/8 and T/8 on average, for every n', ok)
    ok = True
    for K_ in (2, 3, 4):                                           # a spin (the first) without correlation beside K others in any state: exchange with one strength 1/n for each of them, in units of 1/R
        idx = np.arange(2 ** (K_ + 1)).reshape((2,) * (K_ + 1)); ex_ = sum(np.eye(2 ** (K_ + 1))[np.swapaxes(idx, 0, c_).ravel()] - np.eye(2 ** (K_ + 1)) / 2 for c_ in range(1, K_ + 1))
        a_ = rng.normal(size=(2 ** K_, 2 ** K_)); rest_ = a_ @ a_.T / np.trace(a_ @ a_.T); ok &= abs(np.trace(np.kron(np.eye(2) / 2, rest_) @ ex_)) < 1e-12
        lv_ = np.unique(np.round(2 * np.linalg.eigvalsh(ex_ + np.eye(2 ** (K_ + 1)) / 2), 9)); ok &= set(np.abs(lv_)) <= {2 * j_ + 1 for j_ in np.arange(K_ % 2 / 2, K_ / 2 + 1)}
    check('the mean exchange energy of a spin without correlation is zero for every state of the others; with the constant 1/2n the levels are +-1/2 (2J+1)/n; for n = 8 pi the constant is T/8', ok and np.isclose(1 / (2 * 8 * math.pi), 1 / (2 * math.pi) / 8))
    ok = True
    for J2_ in (1, 2, 3, 4):                                      # two spins 1/2 in a triplet and a rest of spin J without correlation
        d = J2_ + 1; J_ = J2_ / 2; m_ = J_ - np.arange(d); up = np.diag([math.sqrt(J_ * (J_ + 1) - x * (x + 1)) for x in m_[1:]], 1)
        Jv = [(up + up.T) / 2, (up - up.T) / 2j, np.diag(m_)]; h_ = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
        S1 = (np.eye(4 * d) + 4 * sum(np.kron(np.kron(h_[x], np.eye(2)), Jv[x]) for x in range(3))) / d; S2 = (np.eye(4 * d) + 4 * sum(np.kron(np.kron(np.eye(2), h_[x]), Jv[x]) for x in range(3))) / d
        trip = (np.eye(4) + np.eye(4)[[0, 2, 1, 3]]) / 2 / 3; ok &= np.isclose(np.trace(np.kron(trip, np.eye(d) / d) @ S1 @ S2).real - 1 / d ** 2, (1 - 1 / d ** 2) / 3)
    check('two spins in a triplet: overlap (1 - lambda^2)/3 in place of zero', ok)
    # the interaction after the transition from the correlations c, -c, 0 of three spins
    ok = True
    sw = lambda i, j: np.real(swap(i, j, 3))
    Pst, Psa, Pta = sw(0, 1), sw(0, 2), sw(1, 2)
    def expm(m):
        w_, v_ = np.linalg.eigh(m); return v_ @ np.diag(np.exp(w_)) @ v_.T
    q32 = (Pst + Psa + Pta) / 3                                    # the projector on total spin 3/2
    for c_ in (.05, .2, .4):                                       # maximum entropy with given mean values of the exchanges; c is at most sqrt3/4
        for want, op_ in (((.5 + c_, .5 - c_, .5), Pst - Psa), ((.5 - c_, .5 - c_, .5), Psa + Pst)):
            def state(l): r_ = expm(l[0] * Pst + l[1] * Psa + l[2] * Pta); return r_ / np.trace(r_)
            sol, _, ier, _ = fsolve(lambda l: [np.trace(state(l) @ x) - y for x, y in zip((Pst, Psa, Pta), want)], [0, 0, 0], full_output=True)
            rho_ = state(sol); Q_ = np.eye(8) - q32
            d_ = Q_ @ rho_ @ Q_; ok &= ier == 1 and np.allclose(d_ @ op_ - op_ @ d_, 0, atol=1e-7)
    def split(want):
        sol = fsolve(lambda l: [np.trace(state(l) @ x) - y for x, y in zip((Pst, Psa, Pta), want)], [0, 0, 0]); w_ = np.linalg.eigvalsh(sum(l * x for l, x in zip(sol, (Pst, Psa, Pta)))); return np.ptp(np.unique(w_.round(6))[[k for k, v in enumerate(np.unique(w_.round(6))) if (abs(w_ - v) < 1e-5).sum() == 2]])
    check('for equal strength of the correlations the two splittings are different', all(abs(split((.5 - c_, .5 - c_, .5)) - split((.5 - c_, .5 + c_, .5))) > 1e-3 for c_ in (.05, .2, .4)), str([(round(split((.5 - c_, .5 - c_, .5)), 3), round(split((.5 - c_, .5 + c_, .5)), 3)) for c_ in (.05, .2, .4)]))
    check('correlations c, -c, 0: on the doublet the state is a function of P_st - P_sa, for c, c, 0 of P_st + P_sa, for every strength', ok)
    allx = sum(X(i, j) for i in range(4) for j in range(i))
    fam3 = np.array([el, cc, zz]).T
    check('the sum of all six exchanges is 2 on the three families', np.allclose(fam3.T @ allx @ fam3, 2 * np.eye(3)))
    ok = True
    for l_ in li:                                                  # repeated transitions and reverse transitions
        t_ = np.outer(n3, l_) + np.outer(l_, n3); w_ = np.sort(abs(np.linalg.eigvalsh(t_)))
        v_ = rng.normal(size=2)
        for _ in range(40): v_ = t_ @ v_; v_ /= np.linalg.norm(v_)
        ok &= np.isclose(w_[0] / w_[1], (math.sqrt(2) - 1) / (math.sqrt(2) + 1)) and np.isclose(abs(v_ @ l_), math.cos(math.pi / 8)) and np.isclose(abs(v_ @ n3), math.cos(math.pi / 8))
    check('repeated transitions lead to the state half way, with the factor 0.17 for each', ok)
    check('under the exchange of sigma and alpha c is odd, d and b are even, and it commutes with P_t beta', np.allclose(X(0, 2) @ cc, -cc) and np.allclose(X(0, 2) @ zz, zz) and np.allclose(X(0, 2) @ bb, bb) and np.allclose(X(0, 2) @ X(1, 3), X(1, 3) @ X(0, 2)))
    kk2 = W3 @ np.diag(((1 - share(Lv[:, 0], Dv[:, 1])) / 2) ** 2) @ W3.conj().T; pl_ = np.array([u(1, 0, -1), u(1, -2, 1)]).T
    check('K^2 vanishes on |s> and is 3/4 on every real state of the doublet', np.allclose(kk2 @ s, 0) and np.allclose((pl_.T @ kk2 @ pl_).real, .75 * np.eye(2)))
    Vm = lambda D, V: V @ D @ V.T
    proj = np.array([[1, 0], [0, math.sqrt(2 / 3)]])
    check('(1 + P_t beta)/2 maps c to c and d to sqrt(2/3) b', np.allclose(W @ cc, cc) and np.allclose(W @ zz, math.sqrt(2 / 3) * bb))
    F3 = np.array([[1, 1, 1], [1, np.exp(2j * math.pi / 3), np.exp(4j * math.pi / 3)], [1, np.exp(4j * math.pi / 3), np.exp(2j * math.pi / 3)]]) / math.sqrt(3)
    def nu(D):
        e, v = np.linalg.eigh(Bq @ D @ Bq.T); u_ = F3.conj().T @ v; return (e[1] / e[2]) ** 2, abs(u_[0, 2]) ** 2
    D1 = np.eye(2) + Rm / math.sqrt(2)
    check('with the projection instead of the isometry 0.0142 and 0.0134', np.allclose(np.round(nu(proj @ D1 @ proj), 4), (.0142, .0134)), f'{nu(proj @ D1 @ proj)}')
    even = lambda f, sg=1: [(q * np.sign(q @ f) + sg * f) / np.linalg.norm(q * np.sign(q @ f) + sg * f) for q in li]
    mm = lambda ns: sum(np.outer(li[i], li[j]) * (ns[i] @ ns[j]) for i in (0, 1) for j in (0, 1))
    n2_ = np.array([math.sin(math.pi / 12), math.cos(math.pi / 12)])
    el3 = np.ones(3) / math.sqrt(3); off = lambda M: np.trace(M) - el3 @ Bq @ M @ Bq.T @ el3
    sgn = [np.sign(q @ n2_) for q in li]
    other = sum(np.outer(sgn[i] * li[i], sgn[j] * li[j]) * (even(n2_)[i] @ even(n2_)[j]) for i in (0, 1) for j in (0, 1))
    Kc = W3 @ np.diag((1 - share(Lv[:, 0], Dv[:, 1])) / 2) @ W3.conj().T
    k4 = np.linalg.matrix_power(Kc, 4); pl4 = np.array([u(1, 0, -1), u(1, -2, 1)]).T
    check('K^4 vanishes on |s> and is one number on the real states orthogonal to it', np.allclose(k4 @ s, 0) and np.allclose((pl4.T @ k4 @ pl4).real, (pl4.T @ k4 @ pl4).real[0, 0] * np.eye(2)))
    check('squares of the light masses on the coupled states: 2.908 for D = 1 and 2.092 for D = -1; of the Dirac masses 1.871 and 1.463', np.allclose([off(D1 @ D1), off(other @ other), off(mD @ mD.T), off(other)], [2.908, 2.092, 1.871, 1.463], atol=6e-4))
    # energy of the mixing with the heavy states, eq. (mix), with the loop on the Dirac matrix fixed at a scale; units of mu_0
    lnMR, lnM3 = math.log(7.05 / 4.27), math.log(2.97e16 / 4.27e10)
    wt = lambda q: math.exp(3 * q) / math.sqrt(math.exp(2 * q) + 1) / (math.exp(2 * (q - lnMR)) + 1)
    co = lambda q: 1.5 / (math.exp(2 * (q - lnMR)) + 1)     # above M_WR: 1 + 1 from the wave functions, -2 from the vertex
    qs = np.linspace(-8, lnM3, 4001); W_ = np.array([wt(q) for q in qs]); I_ = np.concatenate([[0], np.cumsum((np.array([co(q) for q in qs])[1:] + np.array([co(q) for q in qs])[:-1]) / 2 * np.diff(qs))])
    grow = lambda ref: np.sum(W_ * (np.interp(ref, qs, I_) - I_)) / np.sum(W_)     # mean increase of the coupled states; the energy goes with minus this
    check('the energy comes from momenta above M_WR (98%), and is lower for D = 1 if the amplitudes are fixed at M_3, higher if at M_WR or mu_0', W_[qs > lnMR].sum() / W_.sum() > .97 and grow(lnM3) > 0 and grow(lnMR) < 0 and grow(0) < 0, f'{grow(lnM3):.1f} {grow(lnMR):.1f} {grow(0):.1f}')
    check('amplitudes at M_3: larger at every lower momentum, so the sign does not depend on the weight', np.all(I_[-1] - I_[:-1] > 0) and '5\\times10^{13}' not in TEXT13)
    Yn = np.array([[.3, .2, -.1], [.2, .5, .4], [-.1, .4, .9]]); Ye = Kc @ Kc; run_ = -Ye @ Ye @ Yn + Yn @ Ye @ Ye     # +1 left, +1 right, -2 vertex
    check('above M_WR the running is a commutator and tr Y_nu^2 stays', abs(np.trace(run_ @ Yn + Yn @ run_)) < 1e-12)
    def light_heavy(d):
        w_, V_ = np.linalg.eigh(d); m_ = np.zeros((4, 4)); m_[:2, 2:] = .1 * V_ @ np.diag(np.sqrt(w_)) @ V_.T; m_[2:, :2] = m_[:2, 2:].T; m_[2:, 2:] = np.eye(2); return np.linalg.eigvalsh(m_)
    check('all masses, light and heavy, are the same for the two states', np.allclose(light_heavy(D1), light_heavy(other)))
    en = {}
    for nm, x_ in (('s', 0), ('t', 1), ('a', 2)):                  # the pair of beta exchanged with that of s, t or alpha
        U_, S_, Vt_ = np.linalg.svd((np.eye(4) + X(x_, 3)) / 2 @ Bp, full_matrices=False)
        for e_ in (1, -1):
            M_ = (U_ @ Vt_) @ (np.eye(2) + e_ * Rm / math.sqrt(2)) @ (U_ @ Vt_).T; en[nm, e_] = 2 - el @ M_ @ el
    check('coupling 1.871 for t with D = 1 and alpha with D = -1, 1.667 for sigma, 1.463 for the two others', all(np.isclose(en[k_], v_, atol=6e-4) for k_, v_ in {('t', 1): 1.871, ('a', -1): 1.871, ('s', 1): 1.667, ('s', -1): 1.667, ('t', -1): 1.463, ('a', 1): 1.463}.items()))
    check('the weights of |s> in the heavier neutrino: 0.022 and 0.311, in the massless one 2/3', np.isclose((el @ bb) ** 2 * math.sin(math.pi / 12) ** 2, .0223, atol=1e-4) and np.isclose((el @ bb) ** 2 * math.cos(math.pi / 12) ** 2, .311, atol=1e-3) and np.isclose((el @ n1) ** 2, 2 / 3))
    check('the end D = -1 gives the same masses, and the coupling orthogonal to the electron prefers D = 1 (1.871 against 1.463)', np.allclose(np.linalg.eigvalsh(other), np.linalg.eigvalsh(D1)) and np.allclose(other, np.eye(2) - Rm / math.sqrt(2)) and (round(off(D1), 3), round(off(other), 3)) == (1.871, 1.463), f'{off(D1):.3f} {off(other):.3f}')
    check('the odd combination gives 1 - D/sqrt2', np.allclose(mm(even(n3, -1)), np.eye(2) - Rm / math.sqrt(2)))
    mix_ = [even(n3)[0], (li[1] * np.sign(li[1] @ n2_) + n2_) / np.linalg.norm(li[1] * np.sign(li[1] @ n2_) + n2_)]
    check('different ends give orthogonal heavy states and equal masses', np.isclose(mix_[0] @ mix_[1], 0))
    Vq = Bq @ Bp.T; pm = lambda i, j: np.eye(3)[[{i: j, j: i}.get(k, k) for k in range(3)]]
    check('the exchanges of s, t, alpha on the plane, carried over, are the three reflections at 120 degrees', all(np.allclose(Bp.T @ X(*q) @ Bp, y) for q, y in (((0, 2), np.diag([-1., 1])), ((0, 1), np.array([[1, -math.sqrt(3)], [-math.sqrt(3), -1]]) / 2), ((1, 2), np.array([[1, math.sqrt(3)], [math.sqrt(3), -1]]) / 2))))


TEXT13 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chapter.tex')).read()


def masses():
    # ---------------------------------------------------------------- 1 the matrix
    print('-- the matrix')
    C = np.roll(np.eye(3), 1, axis=0)                           # C|k> = |k+1>
    P = np.eye(3)[[0, 2, 1]]                                    # exchange of two families
    s = np.ones(3) / math.sqrt(3)
    om = np.exp(2j * PI / 3)
    rng = np.random.default_rng(5)
    G = [rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)) for _ in range(4)]
    Y = sum(np.linalg.matrix_power(C, n) @ G[0] @ np.linalg.matrix_power(C.T, n) for n in range(3)) / 3
    Y = (Y + P @ Y.conj() @ P) / 2
    check('invariance under Z_3 and under an exchange combined with CP leaves a Hermitian circulant matrix',
          np.allclose(Y, Y.conj().T) and np.allclose(C @ Y, Y @ C) and abs(Y[0, 1].imag) > 1e-3)
    basis = [(np.eye(3)), C + C.T, 1j * (C - C.T)]
    check('with three real parameters', all(np.allclose(P @ b.conj() @ P, b) for b in basis) and np.linalg.matrix_rank(np.array([b.flatten() for b in basis])) == 3)


    def H(eps):
        re = (1 - eps) / 2
        x = re + 1j * math.sqrt(.5 - re * re)
        return x * C + np.conj(x) * C.T


    def roots(eps):
        """eigenvalues of 1 - H: electron, muon, tau"""
        d = math.sqrt(3) / 2 * math.sqrt(1 + 2 * eps - eps * eps)
        return np.array([eps, (3 - eps) / 2 - d, (3 - eps) / 2 + d])


    h = H(EPS)
    K = np.eye(3) - h
    check('H is Hermitian, zero on the diagonal, with rows of unit norm and H s = (1 - eps) s',
          np.allclose(h, h.conj().T) and np.allclose(np.diag(h), 0) and np.allclose((abs(h) ** 2).sum(1), 1) and np.allclose(h @ s, (1 - EPS) * s))
    check('closed form of the eigenvalues, for any eps', all(np.allclose(np.sort(np.linalg.eigvalsh(np.eye(3) - H(e))), np.sort(roots(e))) for e in (0, EPS, .1, .3)))
    F = np.array([[1, 1, 1], [1, om, om ** 2], [1, om ** 2, om]]) / math.sqrt(3)
    D = F.conj().T @ K @ F
    check('the Fourier matrix diagonalizes K, and the electron is the symmetric state', np.allclose(D, np.diag(np.diag(D))) and np.isclose(D[0, 0].real, EPS))
    x = h[1, 0]
    check('the printed matrix, and columns 2 and 3 with the eigenvalues omega^2 and omega of C are the muon and the tau',
          np.allclose(K, [[1, -x.conjugate(), -x], [-x, 1, -x.conjugate()], [-x.conjugate(), -x, 1]]) and np.isclose(x, (1 - EPS + 1j * math.sqrt(1 + 2 * EPS - EPS ** 2)) / 2)
          and np.allclose(C @ F[:, 1], om ** 2 * F[:, 1]) and np.allclose(C @ F[:, 2], om * F[:, 2]) and np.allclose(np.diag(D).real, roots(EPS)))
    N = G[1] - G[1].conj() * 1j
    Y0 = sum(np.linalg.matrix_power(C, n) @ N @ np.linalg.matrix_power(C.T, n) for n in range(3)) / 3
    Y0 = (Y0 + P @ Y0 @ P) / 2
    sv = np.linalg.svd(Y0)[1]
    check('without CP two masses are degenerate', min(abs(sv[0] - sv[1]), abs(sv[1] - sv[2])) < 1e-12)
    r = roots(EPS)
    check('the eigenvalues add up to 3 and their squares to 6, for any eps', all(np.isclose(roots(e).sum(), 3) and np.isclose((roots(e) ** 2).sum(), 6) for e in (0, EPS, .2)))
    check('eigenvalues 0.03979, 0.58094, 2.37927', np.allclose(r, [.03979, .58094, 2.37927], atol=6e-6), f'{r.round(6)}')
    m = r ** 2
    RATIO0 = (m[1] / m[0], m[2] / m[1])
    check('ratios of the matrix alone: 213.18 and 16.773', (round(RATIO0[0], 2), round(RATIO0[1], 3)) == (213.18, 16.773), '%.4f %.5f' % RATIO0)
    check('eps = 0: massless electron, sqrt(m_mu/m_tau) = 2 - sqrt3 = tan 15 deg, ratio 1/13.93', np.isclose(roots(0)[1] / roots(0)[2], 2 - math.sqrt(3))
          and np.isclose(math.tan(PI / 12), 2 - math.sqrt(3)) and round((2 + math.sqrt(3)) ** 2, 2) == 13.93)
    check('the symmetric state is the lightest for eps < 1 - 1/sqrt2 = 0.29', np.isclose(roots(1 - 1 / math.sqrt(2))[0], roots(1 - 1 / math.sqrt(2))[1]) and roots(.28)[0] < roots(.28)[1])
    phase = lambda e: PI / 3 - math.acos((1 - e) / math.sqrt(2))
    check('K is positive up to eps = (3 - sqrt3)/2', np.isclose(roots((3 - math.sqrt(3)) / 2)[1], 0))
    check('K_n = 1 + sqrt2 cos(phi + 2 pi n/3), n = 0, 1, 2 for tau, e, mu, with phi = pi/3 - arccos((1 - eps)/sqrt2)',
          np.allclose([1 + math.sqrt(2) * math.cos(phase(EPS) + 2 * PI * n / 3) for n in (1, 2, 0)], r))
    check('phi = 0.2228, and pi/12 - eps = 0.2220 to first order', (round(phase(EPS), 4), round(PI / 12 - EPS, 4)) == (.2228, .2220), f'{phase(EPS):.6f}')
    check('the electron has the part eps^2/6 = 1/(384 pi^2) of the trace', np.isclose(m[0] / m.sum(), SHARE) and np.isclose(SHARE, 1 / (384 * PI ** 2)), f'{SHARE:.6e}')

    # ---------------------------------------------------------------- 2 measured masses
    print('-- the measured masses')
    M = np.array([ME, MMU, MTAU])
    Q = lambda x: x.sum() / np.sqrt(x).sum() ** 2
    dQ = abs(Q(np.array([ME, MMU, MTAU + DTAU])) - Q(M))
    check('A fit of the angle gives 0.22222 at rest', round(phase(math.sqrt(6 * ME / M.sum())), 5) == .22222)
    corr = [1 - math.exp(-1.5 * ALPHA / PI * math.log(x / ME)) for x in (MMU, MTAU)]
    check('at fixed running masses the ratios are lowered by 1.8% and 2.8%', [round(100 * c, 1) for c in corr] == [1.8, 2.8], f'{corr}')
    check('Koide: 0.666664(5)', (round(Q(M), 6), round(dQ, 6)) == (.666664, .000005), f'{Q(M):.7f} +- {dQ:.7f}')
    check('ratios 206.768 and 16.8177(9)', (round(MMU / ME, 3), round(MTAU / MMU, 4), round(DTAU / MMU, 4)) == (206.768, 16.8177, .0009))
    at_rest = M[0] / M.sum() / SHARE
    check('the electron\'s part at rest is 1.0284 of 1/384 pi^2', round(at_rest, 4) == 1.0284, f'{at_rest:.6f}')


    # ---------------------------------------------------------------- 3 from masses at rest to masses at one scale
    def w(t):
        """weight of the photon momentum Q^2 = t M^2 in the mass at rest, per d ln Q^2, in units of alpha/pi"""
        q = math.sqrt(1 + 4 / t)
        return 1 / (1 + q) + 1 / (1 + q) ** 2


    def lepton(Q2, mass):
        """one-loop Delta alpha(-Q^2) of a lepton, in units of alpha/pi"""
        z = 4 * mass * mass / Q2
        if z > 400:
            return Q2 / (15 * mass * mass)
        b = math.sqrt(1 + z)
        return (-5 / 3 + z + (1 - z / 2) * b * math.log((b + 1) ** 2 / z)) / 3


    def hadrons(Q2, scale=1., R=3.5):
        """Delta alpha_had(-Q^2) in units of alpha/pi: Pade form of the lattice result up to 7 GeV^2, then R constant. Q2 in MeV^2"""
        pade = lambda x: (.1094 * x + .093 * x * x + .0039 * x ** 3) / (1 + 2.85 * x + 1.03 * x * x + .0166 * x ** 3)
        x = Q2 * 1e-6
        return 4 * PI ** 2 * scale * pade(min(x, 7.)) + (R / 3 * math.log(x / 7) if x > 7 else 0.)


    def shift(a, b, order, scale=1., R=3.5):
        """ln(M_a/M_b) at rest less ln(m_a/m_b) at one scale. Order 1: alpha. Order 2: with the vacuum polarization once. Order 3: resummed"""
        A = ALPHA / PI
        first = 1.5 * A * math.log(b / a)
        if order == 1:
            return first

        def f(u):
            Q2 = math.exp(u)
            d = A * (sum(lepton(Q2, x) for x in M) + hadrons(Q2, scale, R))
            return (d if order == 2 else d / (1 - d)) * (w(Q2 / a ** 2) - w(Q2 / b ** 2))
        pts = [2 * math.log(x) for x in (1e-4, 1e-2, .1, ME, 10., MMU, 400., 1000., MTAU, 1e3 * math.sqrt(7), 1e4, 1e5, 1e7, 1e9)]
        return first + A * sum(quad(f, p, q, epsrel=1e-10, limit=200)[0] for p, q in zip(pts[:-1], pts[1:])) + 3 / 16 * A * A * math.log(b / a)


    print('-- the kernel, against the known two-loop constants')
    z2 = PI ** 2 / 6
    one = quad(lambda u: w(math.exp(u + 5)) - w(math.exp(u)), -70, 45, epsrel=1e-12, limit=500, points=[-5, 0])[0]
    check('one loop: 3/4 of the logarithm of the masses squared', np.isclose(one, 3.75, atol=1e-9))
    two = sum(quad(lambda u: (u - 5 / 3) * (w(math.exp(u + 5)) - w(math.exp(u))), p, q, epsrel=1e-12, limit=300)[0] for p, q in ((-70, -20), (-20, -5), (-5, 0), (0, 10), (10, 45))) / 3
    exact = -5 / 3 - .75 * 25 / 6 - 5 * (10 / 3) / 16              # a(M) - (3/4) int a - gamma_1 int, for M1^2 = e^-5 M2^2
    check('two loops, one massless fermion: as from the pole mass and the anomalous dimension', np.isclose(two, exact, atol=1e-9), f'{two:.9f} {exact:.9f}')

    print('-- the share at one scale')
    part = lambda t, o, **k: 1 / (1 + MMU / ME * math.exp(shift(ME, MMU, o, **k)) + t / ME * math.exp(shift(ME, t, o, **k))) / SHARE
    p1, p2, p3 = (part(MTAU, o) for o in (1, 2, 3))
    err = abs(part(MTAU + DTAU, 3) - p3)
    check('measured masses at one scale: 384 pi^2 times the share is 1.0002, 1.0000 with the vacuum polarization', (round(p1, 4), round(p3, 5), round(err, 5)) == (1.0002, 1.0, .00005), f'{p1:.6f} {p2:.7f} {p3:.7f} +- {err:.7f}')
    inv = 1 / math.sqrt(6 * p3 * SHARE)
    check('read as 1/eps: 25.1327(6), where 8 pi = 25.1327', round(inv, 4) == round(8 * PI, 4) == 25.1327 and round(inv * err / 2, 4) == .0006, f'{inv:.6f} +- {inv * err / 2:.6f}, 8 pi = {8 * PI:.6f}')


    def solve(order, **k):
        """norm condition for the pole masses, electron fraction for running masses: eps_p/eps, m_mu/m_e, m_tau/m_mu, phi"""
        m0 = M.sum() / 6

        def f(e):
            x = m0 * roots(e) ** 2
            return 1 / (1 + sum(x[i] / x[0] * math.exp(shift(x[0], x[i], order, **k)) for i in (1, 2))) - SHARE
        e = brentq(f, .95 * EPS, 1.05 * EPS, xtol=1e-14)
        x = roots(e) ** 2
        return e / EPS, x[1] / x[0], x[2] / x[1], phase(e)


    S1, S2, S3 = solve(1), solve(2), solve(3)
    vary = [solve(3, **k) for k in (dict(scale=1.03), dict(scale=.97), dict(R=3.), dict(R=4.))]
    hadr = max(abs(v[1] - S3[1]) for v in vary)
    print('      orders:', *(f'{x[0]:.6f} {x[1]:.4f} {x[2]:.5f} {x[3]:.7f};' for x in (S1, S2, S3)), f' hadrons +-{hadr:.4f}')
    check('first order: 206.81 and 16.8178', (round(S1[1], 2), round(S1[2], 4)) == (206.81, 16.8178))
    check('with the vacuum polarization: 206.764 and 16.8181', (round(S3[1], 3), round(S3[2], 4)) == (206.764, 16.8181) and abs(S3[1] - S2[1]) < .001 and hadr < .001)
    check('deviations +3.1e-2, +1.8e-4, -2.1e-5', [f'{q / (MMU / ME) - 1:+.1e}' for q in (RATIO0[0], S1[1], S3[1])] == ['+3.1e-02', '+1.8e-04', '-2.1e-05'], f'{(S3[1] / (MMU / ME) - 1) * 1e6:.1f} in a million')
    lnx = lambda e: 3 * ALPHA / 4 / PI * float((roots(e) ** 2 / 6 * np.log(roots(e) ** 2 / roots(e)[0] ** 2)).sum())
    check('closed form ln(eps_rest/eps) = (3 alpha/4 pi) sum p_k ln(M_k/M_e), 1.4%', abs(math.log(S1[0]) - lnx(EPS * S1[0])) < 2e-5 and round(100 * (S1[0] - 1), 1) == 1.4, f'{lnx(EPS):.6f} {math.log(S1[0]):.6f}')
    check('phase at rest 0.22222, measured 0.22222', round(S3[3], 5) == round(phase(math.sqrt(6 * ME / M.sum())), 5) == .22222, f'{S3[3]:.7f} {phase(math.sqrt(6 * ME / M.sum())):.7f}, 2/9 = {2 / 9:.7f}')

    print('-- the mass of the tau, from the electron and the muon')
    koide = brentq(lambda t: Q(np.array([ME, MMU, t])) - 2 / 3, 1700, 1850)
    share = [brentq(lambda t: part(t, o) - 1, 1700, 1850) for o in (1, 2, 3)]
    check('from Koide\'s relation 1776.969 MeV', round(koide, 3) == 1776.969, f'{koide:.4f}')
    check('from the share 1776.93 MeV', round(share[2], 2) == 1776.93, f'{share[0]:.3f} {share[1]:.3f} {share[2]:.3f}')
    check('they differ by 0.04 MeV, 2 parts in 10^5', round(koide - share[2], 2) == .04 and round((koide / share[2] - 1) * 1e5) == 2, f'{(koide - share[2]) * 1e3:.0f} keV')
    check('Belle II, 1777.09(14)', abs(1777.09 - koide) < .14 and abs(1777.09 - share[2]) < 2 * .14)

    print('-- the other choices')
    x = m / m[0] * ME
    for _ in range(60):
        x = np.array([ME] + [m[i] / m[0] * ME * math.exp(-shift(ME, x[i], 3)) for i in (1, 2)])
    BOTH = (x[1] / x[0], x[2] / x[1])
    check('all conditions at one scale: 209.2 and 16.61, Koide at rest 0.6655', (round(BOTH[0], 1), round(BOTH[1], 2), round(Q(x), 4)) == (209.2, 16.61, .6655), '%.3f %.4f %.5f' % (*BOTH, Q(x)))
    run = M * np.exp([0, shift(ME, MMU, 3), shift(ME, MTAU, 3)])
    check('Koide\'s ratio of the measured masses at one scale: 0.6678', round(Q(run), 4) == .6678, f'{Q(run):.5f}')
    had = [solve(3)[1], None]
    _h = hadrons
    hadrons = lambda *a, **k: 0.
    had[1] = solve(3)[1]
    hadrons = _h
    check('the hadronic vacuum polarization changes m_mu/m_e by 3 parts in 10^5', round(abs(had[0] / had[1] - 1) * 1e5) == 3, f'{(had[0] / had[1] - 1) * 1e5:.2f}')
    eig = np.sqrt(run).sum() / 3 / math.sqrt(run[0])
    check('the eigenvalue of H for the running masses would give eps larger by 0.1%', round(100 * (8 * PI / eig - 1), 1) == .1, f'1/eps = {eig:.3f}')

    print('-- two reflections and the vacuum energy')
    def refl(x): return np.array([[math.cos(x), math.sin(x)], [math.sin(x), -math.cos(x)]])
    Pk = [refl(2 * PI * k / 3) for k in range(3)]; Rf = (Pk[1] - Pk[2]) / math.sqrt(3)
    check('P_k^2 = 1, sum zero, R^2 = 1, P_1 R + R P_1 = 0', all(np.allclose(p_ @ p_, np.eye(2)) for p_ in Pk + [Rf]) and np.allclose(sum(Pk), 0) and np.allclose(Pk[0] @ Rf + Rf @ Pk[0], 0))
    four = np.array([[om ** (j_ * k_) for k_ in range(3)] for j_ in range(3)]) / math.sqrt(3)
    rel = lambda i_, f_, mir=Pk: np.array([f_ @ (np.eye(2) - p_) @ i_ / (f_ @ i_) for p_ in mir])
    Kof = lambda k_: four @ np.diag(k_) @ four.conj().T
    rng2, fine = np.random.default_rng(2), True
    for _ in range(500):
        i_, f_ = (np.array([math.cos(x), math.sin(x)]) for x in rng2.uniform(0, PI, 2)); o_ = (i_ @ f_) ** 2
        if o_ < 1e-3: continue
        k_ = rel(i_, f_); H_ = np.eye(3) - Kof(k_)
        fine &= np.allclose(np.diag(H_), 0) and np.allclose(H_, H_.conj().T) and np.allclose((abs(H_) ** 2).sum(0), 1 / (2 * o_)) and np.isclose((k_ ** 2).sum() / k_.sum() ** 2, 1 / 3 + 1 / (6 * o_))
    check('for any two real states: zero diagonal, Hermitian, rows 1/(2 <f|i>^2), and the ratio 1/3 + 1/(6 <f|i>^2)', fine)
    ei = [np.linalg.eigh(m_)[1] for m_ in (Pk[0], Rf)]
    plus, minus = [[np.sort(rel(ei[0][:, a_], ei[1][:, b_]) ** 2) for b_ in (0, 1)] for a_ in (1, 0)]
    check('overlaps 1/sqrt2, masses 0, 0.402, 5.598 and 0.134, 1.866, 4, equal sums, squares 63 : 39', np.allclose((ei[0].T @ ei[1]) ** 2, .5) and np.allclose(plus, [[0, .402, 5.598]] * 2, atol=6e-4) and np.allclose(minus, [[.134, 1.866, 4]] * 2, atol=6e-4)
          and np.isclose(plus[0].sum(), 6) and np.isclose(minus[0].sum(), 6) and np.isclose((plus[0] ** 2).sum() / (minus[0] ** 2).sum(), 63 / 39))
    check('the energy is lower for P_1 = 1 at every momentum', all(np.sqrt(p * p + plus[0] ** 2).sum() > np.sqrt(p * p + minus[0] ** 2).sum() for p in np.geomspace(1e-3, 1e3, 200)))
    Hs = [np.eye(3) - Kof(rel(ei[0][:, 1], ei[1][:, b_])) for b_ in (0, 1)]
    check('the two eigenstates of R give x and x*, exchanged by an odd permutation and by CP', np.allclose(Hs[0].conj(), Hs[1]) and np.allclose(P @ Hs[0] @ P, Hs[1]) and np.isclose(abs(Hs[0][1, 0]) ** 2, .5) and np.isclose(Hs[0][1, 0].real, .5))
    QA = lambda g: (lambda k_: (k_ ** 2).sum() / k_.sum() ** 2)(rel(np.array([1., 0]), np.array([math.cos(g / 2), math.sin(g / 2)])))
    check('80 and 100 degrees between the reflections: 0.617 and 0.737', (round(QA(math.radians(80)), 3), round(QA(math.radians(100)), 3)) == (.617, .737))
    dl = brentq(lambda x: math.cos(x) - math.sin(x) - 1 + EPS, 0, .5)
    turn = lambda x: np.array([[math.cos(x / 2), -math.sin(x / 2)], [math.sin(x / 2), math.cos(x / 2)]])
    ks = [rel(turn(sg * dl) @ ei[0][:, 1], turn(sg * dl) @ ei[1][:, 1]) for sg in (1, -1)]; k_ = [x for x in ks if np.isclose(x[0], EPS)][0]
    check('a rotation of both by 2.24 degrees gives K_e = 1/8 pi and the eigenvalues of 1 - H', round(math.degrees(dl), 2) == 2.24 and np.allclose(np.sort(k_), [.03979, .58094, 2.37927], atol=1e-5))
    angle = lambda k_: math.degrees(math.atan2(math.sqrt(3) * (k_[1] - k_[2]), 2 * k_[0] - k_[1] - k_[2]))
    check('the vector of the roots turns about (1,1,1) by the same angle', round(abs(abs(angle(k_)) - abs(angle(rel(ei[0][:, 1], ei[1][:, 1])))), 2) == 2.24)
    s3m = np.array([[.5, math.sqrt(3) / 2], [math.sqrt(3) / 2, -.5]]); s1m, s2m = np.diag([-1., 1]), np.array([[1, -math.sqrt(3)], [-math.sqrt(3), -1]]) / 2; nu3 = np.array([math.cos(PI / 12), -math.sin(PI / 12)])
    check('neutrinos: sigma_3 and (sigma_1 - sigma_2)/sqrt3 anticommute, nu_3 is an eigenstate of the second', np.allclose(s1m @ s2m @ s1m, s3m) and np.allclose(s3m @ (s1m - s2m) + (s1m - s2m) @ s3m, 0) and np.allclose(abs(nu3 @ (s1m - s2m) @ nu3 / math.sqrt(3)), 1))

    print('-- the fourth assignment, the Yukawa coupling of the tau, and other second conditions')
    v = fsolve(lambda v: [Q(np.array([ME, v[0] * ME * math.exp(shift(ME, v[0] * ME, 3)), v[1] * ME * math.exp(shift(ME, v[1] * ME, 3))])) - 2 / 3, 1 / (1 + v[0] + v[1]) / SHARE - 1], [215, 3570])
    check('norm for running masses, electron for pole masses: 215.7 and 16.56', (round(v[0], 1), round(v[1] / v[0], 2)) == (215.7, 16.56), '%.3f %.4f' % (v[0], v[1] / v[0]))
    yt = math.sqrt(2) * MTAU / 246220
    gain = lambda L: 3 * yt ** 2 / 32 / PI ** 2 * math.log(L / 91.19)
    MR_ = 1.22089e19 / math.sqrt(3) / (4 * math.sqrt(PI) / 3) ** 22 * math.sqrt(math.e); LOOP = gain(MR_)
    check('y_tau = 0.0102, the loop from the Z to M_WR takes 2.0e-5 of the tau mass and 7e-8 of the muon mass', round(yt, 4) == .0102 and f'{LOOP:.1e}' == '2.0e-05' and f'{LOOP * (MMU / MTAU) ** 2:.0e}' == '7e-08' and f'{gain(1e10):.1e}' == '1.8e-05')


    def with_yukawa(norm, electron, share=1.):
        """the tau (and by its smaller coupling the muon) heavier by these relative amounts in the condition named"""
        q = np.array([0, (MMU / MTAU) ** 2, 1])
        m0 = M.sum() / 6
        pole = lambda e: m0 * roots(e) ** 2 / (1 + norm * q)
        f = lambda e: 1 / (1 + sum(pole(e)[i] / pole(e)[0] * (1 + electron * q[i]) * math.exp(shift(pole(e)[0], pole(e)[i], 3)) for i in (1, 2))) - SHARE * share
        x = pole(brentq(f, .95 * EPS, 1.05 * EPS, xtol=1e-14))
        tau = brentq(lambda t: Q(np.array([ME, MMU, t]) * (1 + norm * q)) - 2 / 3, 1700, 1850)
        return x[1] / x[0], tau, x[2] / x[1]


    inel, inno, inbo = with_yukawa(0, LOOP), with_yukawa(LOOP, 0), with_yukawa(LOOP, LOOP)
    check('the mass at rest contains the loop and the mass in the site does not: 206.760', round(inel[0], 3) == 206.760, f'{inel[0]:.4f}')
    check('in both conditions: 206.764, as without the loop', round(inbo[0], 3) == 206.764, f'{inbo[0]:.4f}')
    check('the norm for the masses without the reduction, the electron with it: 206.768(1) and 16.8177, measured 206.7683 and 16.8177(9)', round(inno[0], 3) == 206.768 and round(inno[2], 4) == 16.8177 and abs(inno[0] - MMU / ME) < .0002, f'{inno[0]:.5f} {inno[2]:.5f}, measured {MMU / ME:.5f}')
    p27 = (EPS - 1 / 25) / (1 / 27 - 1 / 25); fixed = with_yukawa(LOOP, 0, ((1 - p27) / 625 + p27 / 729) / EPS ** 2)[0]
    check('surroundings that keep the sizes 25 and 27, read at the same size in both species: electron 3.7e-4 heavier, ratio 206.69', round(((1 - p27) / 625 + p27 / 729) / EPS ** 2 * 1e4 - 1e4, 1) == 3.7 and round(fixed, 2) == 206.69, f'{fixed:.4f}')
    ends = [with_yukawa(gain(MR_) - gain(x), 0)[0] for x in (80360 / 1e3, 125.13)]
    check('the loop ends at M_W or m_H in place of M_Z: +-0.0001', max(abs(x - inno[0]) for x in ends) < 1.5e-4, str(ends))
    check('tau from the electron and the muon: 1776.93 MeV from both conditions, 1776.97 from Koide without the loop', round(inno[1], 2) == round(share[2], 2) == 1776.93 and abs(inno[1] - share[2]) < .001 and round(koide, 2) == 1776.97, f'{inno[1]:.4f} {share[2]:.4f} {koide:.4f}')
    scale0 = 2 / 3 * (M * (1 + LOOP * np.array([0, (MMU / MTAU) ** 2, 1]))).sum(); m0c = 1.22089e22 / 3 * (4 * math.sqrt(PI) / 3) ** -45 / (16 * PI) * (1 - EPS ** 2) ** 2
    check('measured scale with the loop put back 1255.42(6) MeV, -1(5) in 10^5 from the calculated one', round(scale0, 2) == 1255.42 and round((scale0 / m0c - 1) * 1e5) == -1 and round(2 / 3 * DTAU / m0c * 1e5) == 5, f'{scale0:.4f} {m0c:.4f}')
    part_ = inno[0] * inno[2] / (1 + inno[0] * (1 + inno[2])); sum_ = 1.5 * m0c / (1 + LOOP * part_); el_ = sum_ / (1 + inno[0] * (1 + inno[2]))
    dev = [el_ / ME - 1, el_ * inno[0] / MMU - 1, el_ * inno[0] * inno[2] / MTAU - 1]
    check('calculated sum of the pole masses 3/2 of 1255.41 MeV, 1883.12 MeV; each mass within 1e-5, the uncertainty of the Planck mass', round(sum_ / 1.5, 2) == 1255.41 and round(sum_, 2) == 1883.12 and max(map(abs, dev)) < 1.05e-5, str([f'{x:+.1e}' for x in dev]))


    print('-- what a field leaves of the transition between the two chiralities')
    def lowest(h, keep):
        i_ = np.flatnonzero(keep); v_ = np.zeros(len(h)); v_[i_] = np.linalg.eigh(h[np.ix_(i_, i_)])[1][:, 0]; return v_
    e_ = lambda i, j: np.outer(np.arange(3) == i, np.arange(3) == j) * 1.; bos = np.diag(np.sqrt([1, 2, 3.]), 1); i4, nn = np.eye(4), np.diag(np.arange(4.))
    kr = lambda *x: functools.reduce(np.kron, x)
    over = []
    for g_ in (.1, .6, 1.5):                                      # quanta that both chiralities emit alike, two modes
        h_ = kr(np.eye(3), nn, i4) + 1.3 * kr(np.eye(3), i4, nn) + g_ * kr(np.eye(3), bos + bos.T, i4) + .7 * g_ * kr(np.eye(3), i4, bos + bos.T); chi_ = np.repeat(np.arange(3), 16)
        l_, r_ = lowest(h_, chi_ == 0), lowest(h_, chi_ == 1); over.append((abs(r_ @ kr(e_(0, 1) + e_(1, 0), i4, i4) @ l_), 1 - l_[0] ** 2))
    check('quanta that leave the chirality and are emitted alike: overlap 1 at every strength', all(abs(o - 1) < 1e-12 for o, q in over) and over[-1][1] > .8, f'quanta present with {over[0][1]:.2f} to {over[-1][1]:.2f}')
    num = [kr(np.eye(3), *(nn if i == k else i4 for i in range(3))) for k in range(3)]; lep = np.repeat(np.arange(3), 64); na_, nb_, nc_ = (np.diag(x).astype(int) for x in num)
    for g_ in (.02, .1):                                          # left (0) emits a and becomes right (1); right emits b and becomes left, or c and becomes the other member (2)
        v_ = g_ * (kr(e_(1, 0), bos.T, i4, i4) + kr(e_(1, 0), i4, bos, i4) + kr(e_(2, 1), i4, i4, bos.T)); h_ = sum(num) + v_ + v_.T; q_ = np.where(lep == 1, 1, 0) - na_ + nb_ + nc_
        l_, r_ = lowest(h_, q_ == 0), lowest(h_, q_ == 1); o = abs(r_ @ kr(e_(0, 1) + e_(1, 0), i4, i4, i4) @ l_); bare = lambda x, c: 1 - (x[(lep == c) & (na_ == nb_) & (nc_ == 0)] ** 2).sum(); pl, pr = bare(l_, 0), bare(r_, 1)
        check(f'quanta that reverse the chirality, coupling {g_}: overlap sqrt((1 - p_L)(1 - p_R)), p_R = 2 p_L', abs(o - math.sqrt((1 - pl) * (1 - pr))) < pl * pr and abs(pr / pl - 2) < 10 * g_ ** 2 + 1e-3, f'{o:.7f} {math.sqrt((1 - pl) * (1 - pr)):.7f}, p_R/p_L = {pr / pl:.3f}')
    def with_eigenvalue():
        """the condition on the running masses as the eigenvalue of H, sqrt(m_e) = eps/3 of the sum of the square roots, in place of the electron's fraction"""
        pole = lambda e: M.sum() / 6 * roots(e) ** 2
        rel = lambda e: [1] + [math.sqrt(pole(e)[i] / pole(e)[0] * math.exp(shift(pole(e)[0], pole(e)[i], 3))) for i in (1, 2)]
        x = pole(brentq(lambda e: 1 / sum(rel(e)) - EPS / 3, .95 * EPS, 1.05 * EPS, xtol=1e-14))
        return x[1] / x[0]


    wev = with_eigenvalue()
    check('with the eigenvalue in place of the fraction for the running masses: 207.16', round(wev, 2) == 207.16, f'{wev:.4f}')
    e2 = brentq(lambda e: roots(e).prod() / 27 - 1 / 486, .02, .08)
    e9 = 1 - math.sqrt(2) * math.cos(PI / 3 - 2 / 9)
    other = [(roots(e)[1] / roots(e)[0]) ** 2 for e in (e2, e9)]
    check('Koide 1/486: 208.11, +6.5e-3; phi = 2/9: 206.770, +1.0e-5', [round(other[0], 2), round(other[1], 3)] == [208.11, 206.770] and [f'{q / (MMU / ME) - 1:+.1e}' for q in other] == ['+6.5e-03', '+9.8e-06'], f'{other[0]:.3f} {other[1]:.4f}')
    check('scale m* = 1/6 of the sum: 313.85 MeV', round(M.sum() / 6, 2) == 313.85, f'{M.sum() / 6:.3f}')
    A3 = ALPHA / PI
    check('the two-loop term without a closed loop: -0.002, the vacuum polarization 2 parts in 10^4', abs(S3[1] - S1[1]) / S3[1] < 2.1e-4 and .001 < 3 / 16 * A3 ** 2 * math.log(MTAU / ME) * S3[1] * 1.2 < .003)
    check('error 0.001 in the ratio is 0.01 MeV in the tau mass', round(.001 / (S3[1]) * MTAU * 1.05, 2) == .01)

    print('-- the sign of cos beta from the loops of the charged leptons')
    sq2 = math.sqrt(.5)
    cst, bst, sst = np.array([sq2, 0, -sq2]), np.array([0., 1, 0]), np.ones(3) / math.sqrt(3)
    nu = lambda t: (math.cos(t) * cst - math.sin(t) * bst, math.sin(t) * cst + math.cos(t) * bst)
    hv, lt = nu(PI / 12)
    perp = lambda M_: np.trace(M_) - sst @ M_ @ sst
    mats = [(1 + sg * sq2) * np.outer(hv, hv) + (1 - sg * sq2) * np.outer(lt, lt) for sg in (1, -1)]
    check('m_D m_D^T orthogonal to |s>: 1.871 for cos beta > 0 and 1.463 for cos beta < 0, squares of the light masses 2.908 and 2.092', np.allclose([perp(x) for x in mats], [1.871, 1.463], atol=6e-4) and np.allclose([perp(x @ x) for x in mats], [2.908, 2.092], atol=6e-4))
    check('for cos beta < 0 the heavier state has sin^2 theta_13 = 0.31', round(float((sst @ lt) ** 2), 2) == .31 and round(float((sst @ hv) ** 2), 4) == .0223)

    print('-- the neutrinos')
    s2_, s3_ = math.sqrt(2), math.sqrt(3)
    cv, bv, n1v = np.array([1, 0, -1]) / s2_, np.array([0, 1, 0.]), np.array([1, 0, 1]) / s2_
    G1, X13 = np.eye(3) - 2 * np.outer(n1v, n1v), np.eye(3)[[2, 1, 0]]
    grp = [np.eye(3)]
    for g in grp:                                                # the list grows until it is closed
        for q in (C, G1):
            if not any(np.allclose(g @ q, y) for y in grp):
                grp.append(g @ q)
    check('the reflection and the cyclic permutation generate a group of 24 elements, S_4, which contains P13',  any(np.allclose(g, X13) or np.allclose(g, -X13) for g in grp) and len(grp) == 24 and sorted({round(float(np.trace(g))) for g in grp}) == [-1, 0, 1, 3])
    p13, p12 = np.diag([-1., 1]), np.array([[1, -s3_], [-s3_, -1]]) / 2
    p23 = p13 @ p12 @ p13
    l1, l2 = np.array([s3_, 1]) / 2, np.array([1, -s3_]) / 2
    check('the doublet: exchanges square to one, a cyclic permutation has the order 3, l1 even and l2 odd under P23', all(np.allclose(q @ q, np.eye(2)) for q in (p12, p13, p23)) and np.allclose(np.linalg.matrix_power(p12 @ p13, 3), np.eye(2))
          and np.allclose(p23 @ l1, l1) and np.allclose(p23 @ l2, -l2))
    Bm = np.array([cv, bv]).T
    def neutrino(cb): return Bm @ (np.outer(l1, l1) + np.outer(l2, l2) + cb * (np.outer(l1, l2) + np.outer(l2, l1))) @ Bm.T
    n3, n2 = math.cos(PI / 12) * cv - math.sin(PI / 12) * bv, math.sin(PI / 12) * cv + math.cos(PI / 12) * bv
    check('for every overlap the eigenvectors are the sum and the difference, with masses 1 +- cos beta and m2/m3 = tan^2(beta/2)',
          all(np.allclose(neutrino(q) @ n3, (1 + q) * n3) and np.allclose(neutrino(q) @ n2, (1 - q) * n2) and np.allclose(neutrino(q) @ n1v, 0) and np.isclose((1 - q) / (1 + q), math.tan(math.acos(q) / 2) ** 2) for q in (.2, 1 / s2_, .9)))
    check('the bisectors of the angles between l1, l2 and nu3 enclose 45 degrees', np.isclose((lambda x, y: x @ y / np.linalg.norm(x) / np.linalg.norm(y))(l1 + [math.cos(PI / 12), -math.sin(PI / 12)], l2 + [math.cos(PI / 12), -math.sin(PI / 12)]), 1 / s2_)
          and np.isclose(l1 @ [math.cos(PI / 12), -math.sin(PI / 12)], 1 / s2_) and np.isclose(l2 @ [math.cos(PI / 12), -math.sin(PI / 12)], 1 / s2_))
    pp, rr = .5 + s3_ / 4 / s2_, 1 - s3_ / 2 / s2_
    check('the matrix, p = 0.806, r = 0.388', np.allclose(neutrino(1 / s2_), [[pp, -.25, -pp], [-.25, rr, .25], [-pp, .25, pp]]) and (round(pp, 3), round(rr, 3)) == (.806, .388))
    U = F.conj().T @ np.array([n1v, n2, n3]).T
    S13 = abs(U[0, 2]) ** 2; S12 = abs(U[0, 1]) ** 2 / (1 - S13); S23 = abs(U[1, 2]) ** 2 / (1 - S13)
    Jc = np.imag(U[0, 0] * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0]))
    sind = Jc / math.sqrt(S12 * (1 - S12) * S23 * (1 - S23) * S13) / (1 - S13)
    check('|U_e|^2 = 2/3, (2 + sqrt3)/12, (2 - sqrt3)/12', np.allclose(abs(U[0]) ** 2, [2 / 3, (2 + s3_) / 12, (2 - s3_) / 12]))
    check('sin^2 theta_13 = 0.0223, theta_12 = (17 + 8 sqrt3)/97 = 0.3181, theta_23 = 45 deg, delta = 270 deg, |J| = 1/12 sqrt6 = 0.034', round(S13, 4) == .0223 and np.isclose(S12, (17 + 8 * s3_) / 97) and round(S12, 4) == .3181 and np.isclose(S23, .5)
          and np.isclose(sind, -1) and np.isclose(abs(Jc), 1 / 12 / math.sqrt(6)) and round(abs(Jc), 3) == .034, f'sin delta {sind:.3f}')
    Uc = F @ np.array([n1v, n2, n3]).T
    check('with x* delta = 90 deg', np.imag(Uc[0, 0] * Uc[1, 1] * np.conj(Uc[0, 1]) * np.conj(Uc[1, 0])) > 0)
    tq = math.tan(PI / 8) ** 2
    check('m2/m3 = 3 - 2 sqrt2, ratio 17 - 12 sqrt2 = 0.02944, and Alikhanov\'s relation', np.isclose(tq, 3 - 2 * s2_) and np.isclose(tq ** 2, 17 - 12 * s2_) and round(tq ** 2, 5) == .02944 and np.isclose((1 + tq) / (1 - tq), s2_))
    D31, D21 = 2.514e-3, 7.451e-5                                # NuFit 7.0, normal ordering: +- 0.015e-3, 0.070e-5; JUNO 2.509(26)e-3, 7.388(78)e-5
    ratio = lambda a, ea, b, eb: (a / b, a / b * math.hypot(ea / a, eb / b))
    q1, q2 = ratio(D21, .070e-5, D31, .015e-3), ratio(7.388e-5, .078e-5, 2.509e-3, .026e-3)
    check('measured ratios 0.02964(33) and 0.02945(44)', (round(q1[0], 5), round(q1[1], 5), round(q2[0], 5), round(q2[1], 5)) == (.02964, .00033, .02945, .00044), f'pulls {(tq ** 2 - q1[0]) / q1[1]:.1f} {(tq ** 2 - q2[0]) / q2[1]:.1f}')
    check('the solar angle is 2.3 sigma from JUNO and 2.6 from the global fit', (round((S12 - .3036) / .0064, 1), round((S12 - .3039) / .0054, 1)) == (2.3, 2.6))
    check('with the measured reactor angle the TM1 relation gives 0.318', round(1 - 2 / 3 / (1 - .0224), 3) == .318)
    m3_ = math.sqrt(D31) * 1e3; m2_ = tq * m3_
    check('masses 8.60 and 50.1, sum 58.7, m_bb 3.8 meV', (round(m2_, 2), round(m3_, 1), round(m2_ + m3_, 1)) == (8.60, 50.1, 58.7) and round(abs((U[0] ** 2 * [0, m2_, m3_]).sum()), 1) == 3.8, f'{abs((U[0] ** 2 * [0, m2_, m3_]).sum()):.3f}')
    # the choices that belong to the assumption, and the comparison with other matrices
    def angles(x, y, cb, W=F):                                   # equal couplings to x and y, overlap cb; the states in the order of their masses
        ev, V = np.linalg.eigh(Bm @ (np.outer(x, x) + np.outer(y, y) + cb * (np.outer(x, y) + np.outer(y, x))) @ Bm.T); V = W.conj().T @ V
        a13 = abs(V[0, 2]) ** 2; a12 = abs(V[0, 1]) ** 2 / (1 - a13); a23 = abs(V[1, 2]) ** 2 / (1 - a13)
        jj = np.imag(V[0, 0] * V[1, 1] * np.conj(V[0, 1]) * np.conj(V[1, 0]))
        return a12, a13, a23, (ev[1] / ev[2]) ** 2, jj
    fam = [q for q in ([np.eye(3)[list(o)] for o in ((1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1))]) if np.allclose(q @ n1v, n1v)]
    check('of the permutations of the families only P13 leaves nu1 invariant, and it is sigma_1 in the plane', len(fam) == 1 and np.allclose(fam[0], X13) and np.allclose(Bm.T @ X13 @ Bm, p13))
    Fd = np.array([cv, np.array([-1, 2, -1]) / math.sqrt(6)]).T; ex = lambda i, j: np.eye(3)[[{i: j, j: i}.get(k, k) for k in range(3)]]
    check('on the plane orthogonal to s, with (-1,2,-1)/sqrt6 in place of b, P13, P23, P12 are sigma_1, sigma_2, sigma_3', all(np.allclose(Fd.T @ ex(*q) @ Fd, y) for q, y in (((0, 2), p13), ((1, 2), p12), ((0, 1), p23))))
    check('sigma_3 with the overlap 1/sqrt2 gives the values of the text', np.allclose(angles(l1, l2, 1 / s2_)[:4], (S12, S13, .5, 17 - 12 * s2_)))
    check('the overlap -1/sqrt2 gives sin^2 theta_13 = 0.31', round(angles(l1, l2, -1 / s2_)[1], 2) == .31)
    e2, o2 = [p13 @ q for q in (l1, l2)]
    check('the states of sigma_2 give the same angles and masses with the opposite sign of J, those of sigma_1 give 1/6',
          np.allclose(p12 @ e2, e2) and np.allclose(p12 @ o2, -o2) and any(np.allclose(angles(e2, q * o2, 1 / s2_)[:4], (S12, S13, .5, 17 - 12 * s2_)) and np.isclose(angles(e2, q * o2, 1 / s2_)[4], -angles(l1, l2, 1 / s2_)[4]) for q in (1, -1))
          and np.isclose(angles(np.array([0, 1.]), np.array([1., 0]), 1 / s2_)[1], 1 / 6))
    check('two orthogonal heavy states with the inverse mass matrix 1 + cos beta (..): mass ratio 5.8', round((1 + 1 / s2_) / (1 - 1 / s2_), 1) == 5.8)
    G_ = np.array([[1, 1 / s2_], [1 / s2_, 1]]); check('det G/(tr G)^2 = 1/8', np.isclose(np.linalg.det(G_) / np.trace(G_) ** 2, 1 / 8))
    Mf = F.conj().T @ neutrino(1 / s2_) @ F.conj(); et = 1.5 * YT ** 2 / 16 / PI ** 2 * math.log(1e14 / 91.19) if 'YT' in globals() else 1.5 * .0102 ** 2 / 16 / PI ** 2 * math.log(1e14 / 91.19)
    def mix(M):
        ev, V = np.linalg.eigh(M @ M.conj().T); a13 = abs(V[0, 2]) ** 2
        return np.array([abs(V[0, 1]) ** 2 / (1 - a13), a13, abs(V[1, 2]) ** 2 / (1 - a13), ev[1] / ev[2]])
    run = np.diag([1, 1, 1 + et]); dv = abs(mix(run @ Mf @ run) / mix(Mf) - 1)
    check('running from 10^14 GeV in the standard model changes the predictions by at most 3e-5', dv.max() < 3.1e-5, f'{dv.max():.1e}')
    check('delta: 270 is 63 degrees and 2.6 errors above 207 + 24, 90 is outside the 3 sigma range 117 to 406', 270 - 207 == 63 and round(63 / 24, 1) == 2.6 and not any(117 <= 90 + 360 * q <= 406 for q in (0, 1)) and 117 <= 270 <= 406)
    check('with half the error of JUNO the difference is 4.5 sigma', round((S12 - .3036) / .0032, 1) == 4.5)
    check('King and Zhou: 7.807 and 34.50 degrees are 0.0185 and 0.321', (round(math.sin(math.radians(7.807)) ** 2, 4), round(math.sin(math.radians(34.5)) ** 2, 3)) == (.0185, .321))

    json.dump(dict(alone=RATIO0, both=BOTH, mixed=(inno[0], inno[2]), measured=(MMU / ME, MTAU / MMU), eps=EPS, s12=S12, s13=S13), open(os.path.join(HERE, 'numbers.json'), 'w'))

    common = np.array([1, math.exp(shift(ME, MMU, 3)), math.exp(shift(ME, MTAU, 3))])
    kd = lambda x: x.sum() / np.sqrt(x).sum() ** 2 - 2 / 3
    tau = brentq(lambda t: kd(np.array([ME, MMU, t]) * np.array([1, common[1], math.exp(shift(ME, t, 3))])), 1500, 1900)
    check('Koide for running masses at a common scale: m_tau = 1756.6 MeV', round(tau, 1) == 1756.6, f'{tau:.2f}')
    mom = lambda lo, hi: quad(lambda u_: w(math.exp(u_) / ME ** 2) - w(math.exp(u_) / MTAU ** 2), 2 * math.log(lo), 2 * math.log(hi), limit=400)[0]
    check('88% of the difference from photon momenta between m_e and m_tau', round(100 * mom(ME, MTAU) / mom(1e-6, 1e9)) == 88, f'{mom(ME, MTAU) / mom(1e-6, 1e9):.3f}')
    check('m_c/m_s would change by 4% with the photon between 2 GeV and M_3', round(100 * 3 * ALPHA / 2 / PI * (4 / 9 - 1 / 9) * math.log(2.97e16 / 2)) == 4)


def two_transitions():
    print('-- the patterns of the two transitions of a neutrino')
    v_ = lambda *a: np.array(a, float) / np.linalg.norm(a); s_, c_, d_ = v_(1, 1, 1, -3), v_(1, 0, -1, 0), v_(1, -2, 1, 0); b_ = np.array([c_, d_]).T      # amplitudes for the spins 3, 2, 1, b
    def x_(i, j): m = np.eye(4); m[[i, j]] = m[[j, i]]; return m
    lv = np.linalg.eigh(b_.T @ (x_(0, 2) + x_(0, 1)) @ b_)[1]; dv = np.linalg.eigh(b_.T @ (x_(0, 1) - x_(0, 2)) @ b_)[1]
    check('c has the weights 3/4 and 1/4 on L = -1 and 1, and none on s', np.allclose((lv.T @ [1, 0]) ** 2, [.75, .25]) and abs(c_ @ s_) < 1e-12)
    def half_(a, r): r = r * np.sign(a @ r); return (a + r) / np.linalg.norm(a + r)
    def part(k, pair, sign=(1, 1)):
        u, w, vt = np.linalg.svd((np.eye(4) + x_(*pair)) / 2 @ b_, full_matrices=False); g = w > 1e-9; m = u[:, g] @ vt[g]
        out = []
        for i in (0, 1):
            y = m @ np.outer(lv[:, i], half_(lv[:, i], dv[:, 1 if k[i] > 0 else 0])) @ m.T; out.append(sign[i] * (np.trace(y) - s_ @ y @ s_) / 2)
        return out
    val = {(b, k): sum(part(k, (b, 3))) for b in range(3) for k in itertools.product((1, -1), repeat=2)}
    check('table of the patterns: 0.825 for one end D = 1 with the spin 2 and its mirror image, 0.770, 0.715', all(abs(val[q] - .825) < 6e-4 for q in ((1, (1, 1)), (2, (-1, -1)))) and all(abs(val[q] - .715) < 6e-4 for q in ((1, (-1, -1)), (2, (1, 1)))) and sum(abs(x - .770) < 6e-4 for x in val.values()) == 8)
    check('each transition by itself: 0.451 and 0.396, 0.374 and 0.319', np.allclose(part((1, 1), (1, 3)), [.451, .374], atol=6e-4) and np.allclose(part((-1, -1), (1, 3)), [.396, .319], atol=6e-4))
    check('closed form of the largest element; 0.077 for opposite signs; at most 0.628 at the other end', abs(val[1, (1, 1)] - (5 / 3 * math.cos(PI / 8) + math.sin(PI / 8) / 2 / math.sqrt(3)) / 2) < 1e-12 and abs(sum(part((1, 1), (1, 3), (1, -1))) - .077) < 6e-4 and round(max(sum(part(k, (0, 2))) for k in itertools.product((1, -1), repeat=2)), 3) == .628)
    f_ = lambda p: math.e / (p * p + math.e); w_ = lambda p: math.sqrt(p * p + 1); g_ = lambda p: p * (1 - p * w_(p)) / (2 * w_(p) ** 3 * (p + w_(p))) * f_(p) ** 2
    net = quad(g_, 0, 1)[0] + quad(g_, 1, np.inf)[0]; low = quad(g_, 0, .786151)[0]
    check('the masses of the neutrinos alone: one end below 0.786 mu_0, equal masses in the sum, which cancels to 1%', abs(.786151 * w_(.786151) - 1) < 1e-5 and net < 0 and abs(net) / (2 * low - net) < .015, f'{net:.5f}')
    check('exponent of the loops of the charged leptons in the patch of level 4: 2e-37', f'{8 * PI ** 2 / 3 * (970 / 2.97e16) ** 4 * 7e15:.0e}' == '2e-37')
    gap = 3 * 2.214e5 * 1.18 * 60.33 * (val[1, (1, 1)] - val[0, (1, 1)]); e_ = [gap * a * b for a, b in ((1.7e-3, .0121), (1.7e-3, .0674), (2.9e-3, .1473))]
    check('exponents of the exchange of the heavy vector: 54, 300, 1100', round(e_[0]) == 54 and round(e_[1], -2) == 300 and round(e_[2], -2) == 1100, str(np.round(e_)))
    sw = lambda n, i, j: np.array([[1. if all(b[k] == a[{i: j, j: i}.get(k, k)] for k in range(n)) else 0. for a in itertools.product((0, 1), repeat=n)] for b in itertools.product((0, 1), repeat=n)]); I32 = np.eye(32)
    q_ = (I32 - sw(5, 0, 3)) @ (I32 - sw(5, 1, 4)) / 4; check('the exchanges after a transition: P_3\'1 = 1 - P_31 and P_3\'2\' = P_32', np.allclose(sw(5, 3, 2) @ q_, (I32 - sw(5, 0, 2)) @ q_) and np.allclose(sw(5, 3, 4) @ q_, sw(5, 0, 1) @ q_))


def permanent_vacuum():
    print('-- what a permanent vacuum can fix')
    r2, r3 = math.sqrt(2), math.sqrt(3); I2, I4, I32 = np.eye(2), np.eye(4), np.eye(32); eq = lambda a, b: np.allclose(a, b, atol=1e-10)
    sw = lambda n, i, j: np.array([[1. if all(b[k] == a[{i: j, j: i}.get(k, k)] for k in range(n)) else 0. for a in itertools.product((0, 1), repeat=n)] for b in itertools.product((0, 1), repeat=n)])
    tot = lambda q: sum(sw(5, i, j) - I32 / 2 for i, j in itertools.combinations(q, 2)) + .75 * len(q) * I32
    null = lambda m: (lambda u: u[2][np.sum(u[1] > 1e-9):].T)(np.linalg.svd(m)); up = np.diag([sum(.5 - x for x in b) for b in itertools.product((0, 1), repeat=5)])
    w = null(np.vstack([tot((0, 1, 2)) - .75 * I32, tot(range(5)) - .75 * I32, up - .5 * I32])); at = lambda m: w.T @ m @ w      # spins 1, 2, 3, b, f
    fb, fq, qb = at(sw(5, 4, 3)), at(sum(sw(5, 4, k) for k in range(3)) - I32), at(sum(sw(5, 3, k) for k in range(3)) - I32); turn = at(sw(5, 0, 1) @ sw(5, 1, 2)); order = (turn - turn.T) / (1j * r3); R_ = (fq - fb) / r3
    fam, q_ = (I4 + qb) / 2, (I4 - fb) / 2; found = {}
    for deg in range(0, 181, 5):
        x = math.radians(deg); O = order @ (math.cos(x) * R_ + math.sin(x) * 1j * R_ @ qb); m = np.sort(np.linalg.eigvalsh(fam @ q_ @ (I4 + O) @ q_ @ fam))[-2:]
        good = eq(O @ O, I4) and eq(fam @ O @ fam, 0 * I4) and all(eq(at(sw(5, i, j)) @ O @ at(sw(5, i, j)), -O) for i, j in ((0, 1), (1, 2), (0, 2))) and eq(m, .75 * (1 + np.array([-1, 1]) * r3 / 2 * abs(math.cos(x))))
        found[deg] = (good, eq(O @ R_, R_ @ O), eq(O.conj(), O) or eq(O.conj(), -O))
    check('charged leptons: one phase is open; only 0 and 180 degrees commute with the interaction after the transition; CP keeps two vacua at 0, 90, 180', all(v[0] for v in found.values()) and [d for d, v in found.items() if v[1]] == [0, 180] and [d for d, v in found.items() if v[2]] == [0, 90, 180])
    both_ = [(d, r) for d in range(0, 180, 5) for r in range(0, 181, 5) for O, B in [(order @ (math.cos(math.radians(r)) * R_ + math.sin(math.radians(r)) * 1j * R_ @ qb), math.cos(math.radians(d)) * qb + math.sin(math.radians(d)) * R_)] if eq(O @ B, B @ O)]
    check('of all sums of exchanges that treat the three alike only R commutes with such an O', both_ == [(90, 0), (90, 180)])
    ko = lambda t: (ME + MMU + t) / (math.sqrt(ME) + math.sqrt(MMU) + math.sqrt(t)) ** 2; check('the measured masses leave at most 0.3 degrees', abs(math.degrees(math.sqrt(2 * (1 - 1.5 * ko(MTAU - .09)))) - .27) < .03, f'{ko(MTAU):.6f}')
    v_ = lambda *a: np.array(a, float) / np.linalg.norm(a); el, pl = v_(1, 1, 1, -3), np.array([v_(1, 0, -1, 0), v_(1, -2, 1, 0)]).T; lo = lambda m: pl.T @ m @ pl      # amplitudes for the spins 3, 2, 1, b
    def x_(i, j): m = np.eye(4); m[[i, j]] = m[[j, i]]; return m
    L, D, Z = lo(x_(0, 1) + x_(0, 2)), lo(x_(0, 1) - x_(0, 2)) / r3, lo(x_(1, 2)); cyc = np.zeros((4, 4)); cyc[[1, 2, 0, 3], [0, 1, 2, 3]] = 1; G = lo(cyc - cyc.T) / (1j * r3); st = np.linalg.eigh(L)[1].T; mark = lambda y: math.cos(y) * D + math.sin(y) * G
    check('neutrinos: the two vacua are (1 +- S)/2 with one free angle, each start is found in either with 1/2, and S is a real sum of exchanges for 0 alone', eq(L, -Z) and all(eq(mark(y) @ mark(y), I2) and eq(mark(y) @ Z, -Z @ mark(y)) and all(abs(a @ mark(y) @ a) < 1e-12 for a in st) for y in np.linspace(0, 3, 40)) and eq(G.conj(), -G) and eq(D.conj(), D))
    f3 = null(np.vstack([tot((0, 1, 2, 3)) - 2 * I32, tot(range(5)) - .75 * I32, up - .5 * I32])); summed = 0
    for b in range(4):
        i, j, k = [x for x in range(4) if x != b]; cy = sw(5, i, j) @ sw(5, j, k); q = [b, i, j, k]; summed = summed + (-1) ** sum(q[x] > q[y] for x, y in itertools.combinations(range(4), 2)) * f3.T @ (cy - cy.T) @ f3
    check('the cyclic orders of the three others add up to zero over the four partners', f3.shape[1] == 3 and eq(summed, np.zeros((3, 3))))
    ev = np.linalg.eigh(D)[1]; odds = lambda v, i, j: (1 - (pl @ v) @ x_(i, j) @ (pl @ v)) / 2
    check('odds of a singlet of 3 with 1 and with 2: 3/4 and 1/4 before, 0.933 and 0.067 after for D = 1', eq([odds(st[0], 0, 2), odds(st[0], 0, 1), odds(st[1], 0, 2), odds(st[1], 0, 1)], [.75, .75, .25, .25]) and np.allclose([odds(ev[:, 1], 0, 2), odds(ev[:, 1], 0, 1), odds(ev[:, 0], 0, 1)], [.933, .067, .933], atol=5e-4))
    e = ev[:, 1]; a = st[0] * np.sign(st[0] @ e); lv = np.linalg.eigvalsh(np.outer(e, a) + np.outer(a, e)); n = (a + e) / np.linalg.norm(a + e); E = (I2 + D) / 2; N = np.outer(n, n)
    check('the step and the way back: eigenvalues 1/sqrt2 +- 1, ratio 0.17; the state half way is found again with 3/4', eq(sorted(lv), [1 / r2 - 1, 1 / r2 + 1]) and abs(-lv.min() / lv.max() - .1716) < 5e-5 and abs(np.trace(N @ (E @ N @ E + (I2 - E) @ N @ (I2 - E))) - .75) < 1e-12)
    ang = lambda q: math.degrees(math.asin((1 - math.sqrt(q)) / (1 + math.sqrt(q)))) / 2; check('measured angle between l and n: 22.50(8) degrees', abs(ang(.02945) - 22.50) < .005 and abs(ang(.02945) - ang(.02989) - .08) < .005, f'{ang(.02945):.2f} {ang(.02945) - ang(.02989):.3f}')
    J = np.array([[.5, .5, -.5, -.5], [.5, -.5, .5, -.5], [-.5, .5, .5, -.5]]); w3 = np.exp(2j * PI / 3); F = np.array([[1, 1, 1], [1, w3, w3 ** 2], [1, w3 ** 2, w3]]) / r3; part = lambda y: (np.trace(y) - el @ y @ el) / 2
    iso = lambda f: (lambda u: u[0] @ u[2])(np.linalg.svd(f @ pl, full_matrices=False)); V = iso((I4 + x_(1, 3)) / 2); t0 = math.cos(PI / 8) * I2 + math.sin(PI / 8) * D
    def turned(y):
        b = np.linalg.eigh(mark(y))[1][:, 1]; ns = [s_ + b * np.vdot(b, s_) / abs(np.vdot(b, s_)) for s_ in st]; m = V @ sum(np.outer(s_, k.conj()) / np.linalg.norm(k) for s_, k in zip(st, ns)) @ V.T; g = np.linalg.svd(J @ m @ m.T @ J.T)[1]
        return max((F[:, k].conj() @ J @ m @ J.T @ F[:, k]).real for k in (1, 2)), g[1] / g[0]
    grid = np.radians(np.arange(0, 90.01, .25)); val = [turned(y) for y in grid]; k = int(np.argmax([x[0] for x in val])); check('the energy alone would turn the end by 80 degrees, m_2/m_3 = 0.71; the measured ratio leaves 6 degrees', abs(math.degrees(grid[k]) - 80) < 1 and abs(val[k][1] - .71) < .01 and turned(math.radians(5.8))[1] ** 2 < .02989 < turned(math.radians(6.2))[1] ** 2, f'{math.degrees(grid[k]):.1f} {val[k][1]:.3f}')
    s_ = V.T @ el; free = [(I2 - np.outer(s_, s_)) @ x for x in st]; o_ = abs(free[0] @ free[1]) / np.linalg.norm(free[0]) / np.linalg.norm(free[1]); check('the state half way turned freely: 0.49', abs((1 - o_) / (1 + o_) - .49) < .005)
    both = iso(I4 - (I4 - x_(1, 3)) / 4 - (I4 - x_(0, 2)) / 4); gone = null(np.vstack([both.T, np.ones(4)]))[:, 0]; check('electron in the massless neutrino: 2/3 at X, 0.93 for both ends alike, 0.681(6) measured', abs((gone @ el) ** 2 - .926) < 1e-3 and abs((1 - .0224) * (1 - .3036) - .681) < 5e-4 and abs((1 - .0224) * .0064 - .006) < 5e-4)
    table = {}
    for s, l, j, o in itertools.permutations(range(4)):
        c_ = np.zeros(4); c_[s], c_[j] = 1, -1; d_ = np.zeros(4); d_[s], d_[j], d_[l] = 1, 1, -2; pp = np.array([c_ / np.linalg.norm(c_), d_ / np.linalg.norm(d_)]).T; Dd = pp.T @ (x_(s, l) - x_(s, j)) @ pp / r3
        for k in (l, j, s):
            u, _, vt = np.linalg.svd((I4 + x_(k, o)) / 2 @ pp, full_matrices=False); m = u @ vt; y = lambda f: part(m @ (math.cos(f) * I2 + math.sin(f) * Dd) @ m.T)
            for f, what in ((PI / 8, 'end, D=1'), (-PI / 8, 'end, D=-1'), (PI / 4, 'state between, D=1'), (-PI / 4, 'state between, D=-1')):
                table.setdefault(round(y(f), 4), []).append((what, {s, j} if f > 0 else {s, l}, {k, o}))
            table.setdefault(round((y(PI / 8) + y(-PI / 8)) / 2, 4), []).append(('nothing', set(), {k, o}))
    top = sorted(table)[::-1]; check('360 patterns: 0.825 for the couples alone, then 0.770', sum(map(len, table.values())) == 360 and top[0] == .8251 and top[1] == .7699 and len(table[top[0]]) == 24 and all(w_[0].startswith('end') and not (w_[1] & w_[2]) and 3 in w_[2] for w_ in table[top[0]]))


def couples_and_sign():
    print('-- the couples determine the position, the vacuum one sign, the same as for an upper quark')
    sys.path.insert(0, os.path.join(HERE, '..', '14_quarks')); import running as R
    r2, r3 = math.sqrt(2), math.sqrt(3); I2, I4 = np.eye(2), np.eye(4); eq = lambda a, b: np.allclose(a, b, atol=1e-10); v_ = lambda *a: np.array(a, float) / np.linalg.norm(a)
    J = np.array([[-.5, .5, .5, -.5], [.5, -.5, .5, -.5], [.5, .5, -.5, -.5]])[[2, 1, 0]]; F = np.array([R.s, R.plus, R.minus]).T; w3 = np.exp(2j * PI / 3)      # amplitudes of the spins 3, 2, 1, b; the charged leptons
    def x_(i, j): m = np.eye(4); m[[i, j]] = m[[j, i]]; return m
    def dirac(s, l, a):                                          # s changes places with l and is then with a; l is beside b
        c, d = np.zeros(4), np.zeros(4); c[s], c[a] = 1, -1; d[s], d[a], d[l] = 1, 1, -2; pl = np.array([c / r2, d / math.sqrt(6)]).T
        u, _, vt = np.linalg.svd((I4 + x_(l, 3)) / 2 @ pl, full_matrices=False); m = J @ u @ vt; return m @ (math.cos(PI / 8) * I2 + math.sin(PI / 8) * pl.T @ (x_(s, l) - x_(s, a)) @ pl / r3) @ m.T
    def mix(M): v, u = np.linalg.eigh(M @ M.conj().T); U = F.conj().T @ u; m = np.sqrt(np.maximum(v, 0)); s13 = abs(U[0, 2]) ** 2; return m / m[2], s13, abs(U[0, 1]) ** 2 / (1 - s13), (U[0, 1] * U[1, 2] * U[0, 2].conj() * U[1, 1].conj()).imag
    six = list(itertools.permutations(range(3))); Y = {r: dirac(*r) for r in six}; even = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]; got = {r: mix(y @ y.T) for r, y in Y.items()}
    check('six choices of the roles: one set of masses and angles, J = -1/(12 sqrt6) for the three cyclic ones and + for the others', all(np.allclose([g[0][1], g[1], g[2]], [3 - 2 * r2, (2 - r3) / 12, (17 + 8 * r3) / 97], atol=1e-7) and abs(g[3] + (1 if r in even else -1) / (12 * math.sqrt(6))) < 1e-9 for r, g in got.items()))
    pl = np.array([v_(1, 0, -1, 0), v_(1, -2, 1, 0)]).T; lo = lambda m: pl.T @ m @ pl; P32, P31, P21 = lo(x_(0, 1)), lo(x_(0, 2)), lo(x_(1, 2)); D = (P32 - P31) / r3; cyc = np.zeros((4, 4)); cyc[[1, 2, 0, 3], [0, 1, 2, 3]] = 1; turn, G = lo(cyc), lo(cyc - cyc.T) / (1j * r3)
    rot = [np.linalg.matrix_power(turn, k) @ D @ np.linalg.matrix_power(turn, k).T for k in range(3)]; check('six vacua have a third of a projector each', eq(sum((I2 + x * d) / 2 for d in rot for x in (1, -1)), 3 * I2))
    check('two vacua add up to 1 if the couples single out the spin 3, and not for 2 or 1', [eq((I2 + D) / 2 + p @ (I2 + D) @ p / 2, I2) for p in (P21, P31, P32)] == [True, False, False])
    both = {x: sum(np.kron(np.diag(np.eye(3)[k]), (I2 + x * rot[k]) / 2) for k in range(3)) for x in (1, -1)}; go, sw = np.kron(np.roll(np.eye(3), 1, 0), turn), np.kron(np.eye(3)[[0, 2, 1]], P21)
    check('with the couples permuted as well a cyclic permutation leaves both vacua and an odd one exchanges them', eq(both[1] + both[-1], np.eye(6)) and all(eq(go @ e @ go.T, e) for e in both.values()) and eq(sw @ both[1] @ sw.T, both[-1]))
    rows = np.array([(lambda z: np.r_[z.real.ravel(), z.imag.ravel()])(P21 @ m @ P21 - m.conj()) for m in (I2, P21, D, G)]); u, sv, vt = np.linalg.svd(rows.T); free = vt[np.sum(sv > 1e-10):]; check('unchanged by the exchange of 1 and 2 together with CP: no part of D', free.shape[0] == 3 and eq(free[:, 2], 0))
    start, end = np.linalg.eigh(P31 + P32)[1].T, np.linalg.eigh(D)[1][:, 1]; odds = lambda v, i, j: (1 - (pl @ v) @ x_(i, j) @ (pl @ v)) / 2
    check('before: 3 has the same relation to 2 and 1; after: the couple 3, 1 in a singlet with 0.933, the couple 2, b with 0.022', all(abs(odds(v, 0, 1) - odds(v, 0, 2)) < 1e-12 for v in start) and np.allclose([odds(end, 0, 2), odds(end, 1, 3)], [.933, .022], atol=5e-4))
    Pi = [np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]]) for a in (0, 2 * PI / 3, 4 * PI / 3)]; X = [np.kron(p, p) for p in Pi]; om = I2.ravel() / r2; col = np.linalg.svd(om[None, :])[2][1:].T
    A = np.array([(col.T @ m @ col).ravel() for m in [I4] + X]).T; check('the unit operator and three exchanges are independent on the colors: a value 1 on each color is the unit operator, 1 on the lepton', np.linalg.matrix_rank(A) == 4 and eq(np.linalg.lstsq(A, np.eye(3).ravel(), rcond=None)[0], [1, 0, 0, 0]))
    m = {n: mix(sum(Y[r] @ Y[r].T for r in rs) / len(rs)) for n, rs in (('sign', [(0, 1, 2), (0, 2, 1)]), ('couples', even))}; check('no sign: 0.12 : 0.82 : 1 and theta_12 = 0; no couples: equal masses', np.allclose(m['sign'][0], [.12, .82, 1], atol=5e-3) and m['sign'][2] < 1e-9 and abs(m['couples'][0][1] - 1) < 1e-9, str(np.round(m['sign'][0], 3)))
    b = R.solve(); Yu, Yd = b['at_R']; nu, mir = Y[0, 1, 2], Y[0, 2, 1]
    def jar(h1, h2): a, u = np.linalg.eigh(h1 @ h1.conj().T); c, w = np.linalg.eigh(h2 @ h2.conj().T); V = u.conj().T @ w; return (V[0, 1] * V[1, 2] * V[0, 2].conj() * V[1, 1].conj()).imag
    check('J > 0 for the quarks and < 0 for the leptons with the same end, the reverse for the mirror images', jar(Yu, Yd) > 0 and mix(nu @ nu.T)[3] < 0 and mix(mir @ mir.T)[3] > 0)
    lep = b['F'] * b['lep_R']; y0 = 2 / 3 * lep.sum(); Nu = R.texture(*lep, 0., e=1.)[1]; C = np.roll(np.eye(3), 1, 0); val = {(k, x): np.trace(Nu @ np.linalg.matrix_power(C, k) @ n @ np.linalg.matrix_power(C, k).T).real / y0 for x, n in ((1, nu), (-1, mir)) for k in range(3)}
    unit = 3 * 8 * PI ** 2 / 3 * 970 ** 4 * 4.7 / (16 * PI ** 2) ** 2 * (y0 / b["F"]) ** 2 * 1.18; ex = lambda gap: (unit * 1.7e-3 * .0121 * gap, unit * 2.9e-3 * .1473 * gap); near = val[0, 1] - sorted(val.values())[-2]; own = val[0, 1] - val[0, -1]
    check('second family: 0.113 and 0.041 for the two signs, exponent 1.2 to 24; 0.2 to 4 among six states', abs(val[0, 1] - .113) < 5e-4 and abs(val[0, -1] - .041) < 5e-4 and round(ex(own)[0], 1) == 1.2 and round(ex(own)[1]) == 24 and round(ex(near)[0], 1) == .2 and round(ex(near)[1]) == 4, f'{ex(own)[0]:.2f} {ex(own)[1]:.1f} {ex(near)[0]:.2f} {ex(near)[1]:.1f}')
    full = J @ (I4 - np.ones((4, 4)) / 4) @ (I4 + x_(1, 3)) @ (I4 - np.ones((4, 4)) / 4) @ J.T / 2; check('the trace of the square is the same with an end and without one', abs(np.trace(nu @ nu) - 2) < 1e-9 and abs(np.trace(full @ full) - 2) < 1e-9)


def end_of_partner():
    print('-- the exchange with the vacuum at the end of the partner b')
    r2 = math.sqrt(2); I4 = np.eye(4); fam = I4 - np.ones((4, 4)) / 4; el = np.array([1, 1, 1, -3]) / math.sqrt(12); odd = lambda i, j: (I4[i] - I4[j]) / r2          # amplitudes of the spins 3, 2, 1, b
    def x_(i, j): m = np.eye(4); m[[i, j]] = m[[j, i]]; return m
    low = [np.array([-2, 1, 1, 0]) / math.sqrt(6), np.array([0, 1, -1, 0]) / r2, el]; law = x_(0, 1) + x_(0, 2)
    check('interaction before: -1, 1 and 2 on the electron', all(np.allclose(fam @ law @ v, k * v) for k, v in zip((-1, 1, 2), low)))
    w = lambda q: [round((q @ v) ** 2, 12) for v in low]; check('weights 3/4, 1/4, 0 for the exchange at X and 1/12, 1/4, 2/3 at Y', np.allclose(w(odd(0, 2)), [3 / 4, 1 / 4, 0]) and np.allclose(w(odd(1, 3)), [1 / 12, 1 / 4, 2 / 3]))
    check('electron in the massless neutrino: 2/3 for each pair with b, zero for the others', all(np.isclose((el @ odd(i, j)) ** 2, 2 / 3 if j == 3 else 0) for i, j in itertools.combinations(range(4), 2)))
    k4 = sum(k ** 4 for k in (0, (3 - math.sqrt(3)) / 4, (3 + math.sqrt(3)) / 4)); check('tr K^4 = 63/32 for one partner, 3/4 for four; exponent 3e5', np.isclose(k4, 63 / 32) and round(2.214e5 * (k4 - .75) / 1e5) == 3, f'{2.214e5 * (k4 - .75):.3g}')


def sites_exchanged():
    print('-- the exchange of two sites with eight explicit spins f, 3, 2, 1, b, u and the couple of u')
    lower = np.array([[0, 0], [1., 0]]); e = np.eye(2)
    def low(v): return sum(np.moveaxis(np.tensordot(lower, v, (1, k)), 0, k) for k in range(4))
    def state(a):                                                # the four at S = 1, with f 1/2, with u total spin zero, and the couple of u in a singlet
        top = np.zeros((2,) * 4)
        for k, x in enumerate(a): top[tuple(int(i == k) for i in range(4))] = x
        top = top / np.linalg.norm(a); mid = low(top) / math.sqrt(2); bot = low(mid) / math.sqrt(2); out = np.multiply.outer
        p, m = math.sqrt(2 / 3) * out(e[1], top) - math.sqrt(1 / 3) * out(e[0], mid), math.sqrt(1 / 3) * out(e[1], mid) - math.sqrt(2 / 3) * out(e[0], bot)
        return out((out(p, e[1]) - out(m, e[0])) / math.sqrt(2), (out(e[0], e[1]) - out(e[1], e[0])) / math.sqrt(2))
    b = [state(a) for a in ((0, 1, 0, -1), (1, 0, -1, 0), (1, -1, 1, -1))]; f_u, X = [(0, 5)], [(2, 6), (4, 7)]                     # nu_1, c, z
    def el(pairs):
        def go(v):
            for i, j in pairs: v = np.swapaxes(v, i, j)
            return v
        return np.array([[(x * go(y)).sum() for y in b] for x in b])
    check('three orthonormal families; exchange of f and u alone: 1 for each', np.allclose(el([]), np.eye(3)) and np.allclose(el(f_u), np.eye(3)))
    check('exchange with the couples: 1 on nu_1 and zero on c and z', np.allclose(el(f_u + X), np.diag([1, 0, 0])))


def size_of_neutrinos():
    """the unit of the Dirac matrix and the scale at which it holds, the evolution at two loops, and the loops of the right-handed W and Z"""
    print('-- the size of the neutrino masses')
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'couplings')); import couplings as cp
    K = cp.K; MPl, u = 1.220890e19, 4 * math.sqrt(PI) / 3; Gam = MPl / 3 / u ** 45; mu0 = MPl / math.sqrt(3) / u ** 22; MR = math.sqrt(math.e) * mu0; M3 = MPl / u ** 7; eps = 1 / (8 * PI); unit = Gam / 16 / PI
    sp = lambda n: (lambda m, U: [(U + U.T) / 2, (U - U.T) / 2j, np.diag(m)])(np.arange(n) * -1. + (n - 1) / 2, np.diag(np.sqrt(np.arange(1, n) * (n - np.arange(1, n))), 1))
    ok = True
    for n in range(2, 8):                                        # Sigma_F for a spin 1/2 and surroundings with n states that are not correlated with it
        S = (np.eye(2 * n) + 4 * sum(np.kron(a, b) for a, b in zip(sp(2), sp(n)))) / n; mean = lambda O: np.einsum('aibi->ab', O.reshape(2, n, 2, n)) / n
        ok &= np.allclose(mean(S), np.eye(2) / n) and np.allclose(mean(S @ (S - np.eye(2 * n) / n)), (1 - 1 / n ** 2) * np.eye(2)) and np.allclose(mean(S @ S), np.eye(2))
    check('return of the surroundings: 1 - eps^2 with a record, 1 without one', ok)
    pole, run = (.51099895e-3, .1056583755, 1.77693), (2.77713e-6, 5.85042e-4, .99378e-2); two = lambda m: 4 / 9 * sum(math.sqrt(x) for x in m) ** 2 / (2 / 3 * sum(m)) - 1
    check('the unit from the sum and from tr K: equal for the pole masses, 0.17% apart for running couplings', abs(two(pole)) < 2e-5 and f'{100 * abs(two(run)):.2f}' == '0.17', f'{two(pole):.1e} {two(run):.5f}')
    check('unit 1259.4 MeV, 37.1 meV; exchange with a condensed spin at M_3: 6e-12', round(1e3 * unit, 1) == 1259.4 and round(unit ** 2 / mu0 * 1e12, 1) == 37.1 and f'{MR ** 2 / (M3 ** 2 + MR ** 2):.0e}' == '6e-12')
    p = lambda y: 1 / (1 + math.exp(2 * PI * y)); check('2 sqrt(p(1 - p)) = 1/cosh(pi mu_0 R): 0.4% at 2/mu_0, 0.02% at 3/mu_0', all(np.isclose(2 * math.sqrt(p(y) * (1 - p(y))), 1 / math.cosh(PI * y)) for y in (1, 2, 3)) and [f'{100 / math.cosh(PI * y):.1g}' for y in (2, 3)] == ['0.4', '0.02'])
    N = 50; coh = lambda q: (lambda v: v / np.linalg.norm(v))(np.array([q ** k / math.sqrt(math.factorial(k)) for k in range(N)])); mode = lambda s, q, w: coh(s * q) @ (coh(q) / (1 + w * np.arange(N)))
    check('one mode: fast exp(-q^2) for both, slow 1 and exp(-2 q^2), ratio 1 - 2 q^2/(1 + w/mu_0)', all(np.isclose(mode(s, .3, 1e7), math.exp(-.09), atol=1e-6) for s in (1, -1)) and np.isclose(mode(1, .3, 1e-7), 1, atol=1e-6) and np.isclose(mode(-1, .3, 1e-7), math.exp(-.18), atol=1e-6)
          and all(np.isclose((1 - mode(-1, 1e-3, w) / mode(1, 1e-3, w)) / 2e-6, 1 / (1 + w), atol=1e-5) for w in (.1, 1, 10)))
    check('equally many modes per interval of ln w: no further constant', abs(quad(lambda t: 1 / (1 + math.exp(t)), -20, 60, limit=300)[0] - 20) < 1e-6)
    at = cp.at_200(172.60, 125.13); up_, dn_ = cp.run_sm(at, 200., 1e11), cp.run_sm(at, 200., 160.); f = lambda t: up_(t) if t > math.log(200.) else dn_(t)
    def slope(t):                                                # d ln(kappa)/d ln(mu), V = lambda |H|^4; Ibarra, Leister, Zhang, eqs. (20) and (21)
        x = f(t); A, B, G, h, d, e, L = .6 * x[0] ** 2, x[1] ** 2, x[2] ** 2, x[3] ** 2, x[4] ** 2, x[5] ** 2, x[6]; T = 3 * h + 3 * d + e
        return K * (4 * L - 3 * B + 2 * T), -K * K * (129 / 8 * A * A + 83 / 4 * A * B + 169 / 24 * B * B + 4 * L * (A + 7 * L + 2 * T) - 15 / 4 * B * T - 40 * G * (h + d) - 5 / 12 * A * (17 * h + 5 * d + 15 * e) + 1.5 * h * h), 40 * K * K * G * h
    def low(q0):                                                 # kappa at q0 times (246.22 GeV)^2/2 over the mass at rest: one-loop constants in the Landau gauge
        x = f(math.log(q0)); A, B, h, L = .6 * x[0] ** 2, x[1] ** 2, x[3] ** 2, x[6]; v = cp.VEV; F = lambda m: m * (math.log(m / q0 ** 2) - 1)
        for _ in range(20):
            Z, W, X, Tq = (A + B) * v * v / 4, B * v * v / 4, 2 * L * v * v, h * v * v / 2; r = F(Tq) / Tq
            v = cp.VEV * math.sqrt(1 + K * (.75 * (B - A) * (F(Z) - F(W)) / (Z - W) + .75 * ((4 * B - 24 * L) * F(W) - B * F(X)) / (X - W) + 3 * h * r - (3 * B + A) / 8 + 1.5 * h - L) + x[2] ** 2 * h * (8 * PI ** 2 / 6 - 17 - 16 * r - 12 * r * r) * K * K)
        return (v / cp.VEV) ** 2 * (1 + K * (X * (math.log(X / q0 ** 2) - 1) / v ** 2 - (A + B) / 4 * (3 * math.log(q0 ** 2 / Z) + 1) + 1.5 * ((A + B) / 4 + B / 2)))
    lg = math.log(mu0); I = lambda i, q0: quad(lambda t: slope(t)[i], math.log(q0), lg, limit=300)[0]; one, sec, glu = (I(i, 172.6) for i in range(3)); fac = math.exp(one + sec) / low(172.6); fac2 = math.exp(I(0, 230.) + I(1, 230.)) / low(230.)
    check('evolution: 1.251 at one loop, 1.264 at two, changed by less than 0.1% by the constants, the same if they are applied at 230 GeV; the second loop mainly by gluons', [f'{x:.3f}' for x in (math.exp(one), math.exp(one + sec), fac)] == ['1.251', '1.264', '1.264'] and abs(low(172.6) - 1) < 1e-3 and abs(fac2 / fac - 1) < 5e-4 and .9 < glu / sec < 1.2, f'{math.exp(one):.4f} {math.exp(one + sec):.4f} {fac:.4f} {fac2:.4f}')
    # the right-handed W and Z at one loop, MS-bar at mu_0, squared masses in units of mu_0^2; q_N = g_Z/2, q_L = g_B^2/2g_Z, light Higgs field q_N - q_L; the Goldstone fields couple with the mass of N
    x = f(math.log(MR)); gY, gR = .6 * x[0] ** 2, x[1] ** 2; gB = 1 / (1 / gY - 1 / gR); gZ = gR + gB; qN, qL = math.sqrt(gZ) / 2, gB / 2 / math.sqrt(gZ); qH = qN - qL
    A0 = lambda m: m * (1 - math.log(m)) if m else 0.
    def B0(p, a, b):
        if p == 0 and a == 0: return 1 - math.log(b)
        pts = [z.real for z in np.roots([p, a - b - p, b]) if abs(z.imag) < 1e-12 and 0 < z.real < 1] if p else None
        return -quad(lambda t: math.log(abs(t * a + (1 - t) * b - t * (1 - t) * p) + 1e-300), 0, 1, points=pts or None, limit=400)[0]
    pk = lambda p, m, b: .5 * ((m + p - b) * B0(p, m, b) + A0(b) - A0(m)); Xx = lambda p, m, b: .25 * (A0(b) * (1 + (m - p) / b) + (m - p) ** 2 * (B0(p, m, b) - B0(p, m, 0)) / b - b * B0(p, m, b) - A0(m))
    KL = lambda p, m, b: (pk(p, m, b) + 2 * Xx(p, m, b)) / p - 1; KF = lambda p, m, b: 2 * pk(p, m, b) / p - 1; KS = lambda p, m, b: pk(p, m, b) / p
    def landau(z, w):
        tie = lambda p: -qN ** 2 * (3 * B0(p, 1, z) - 2) + gZ / z * B0(p, 1, 0); leg = qN ** 2 * KL(1, 1, z) + gZ / z * KS(1, 1, 0) + gR / 2 * KL(1, 0, w) + gR / 2 / w * KS(1, 0, 0)
        return -3 * qL ** 2 * math.log(z) / (z - 1) + 2 * qL * qN * (3 * B0(0, 1, z) - 2) + tie(1) - tie(0) - leg + 1.5 * qL ** 2 + qH ** 2 * (2.5 - 3 * math.log(z)) + gR / 2 * (2.5 - 3 * math.log(w))
    def feynman(z, w):
        tie = lambda p: -qN ** 2 * (4 * B0(p, 1, z) - 2) + gZ / z * B0(p, 1, z); leg = qN ** 2 * KF(1, 1, z) + gZ / z * KS(1, 1, z) + gR / 2 * KF(1, 0, w) + gR / 2 / w * KS(1, 0, w)
        return -(4 * qL ** 2 + 2 * qL * qH + qH ** 2) * math.log(z) / (z - 1) + 2 * (qL * qN * (4 * B0(0, 1, z) - 2) + qN * qH * B0(0, 1, z) - qL * qH * B0(0, 0, z) + gR / 2 * B0(0, 0, w)) + tie(1) - tie(0) - leg + qL ** 2 * (.5 + math.log(z)) + qH ** 2 * (1.5 - 2 * math.log(z)) + gR / 2 * (1.5 - 2 * math.log(w))
    e_ = math.e; WZ = 1 + K * landau(e_, e_); x = f(lg); A, B, h, L = .6 * x[0] ** 2, x[1] ** 2, x[3] ** 2, x[6]; light = K * ((A + B) / 4 + 2 * L); at_MR = .5 * K * (6 * h - 4.5 * B - 1.5 * A)
    check('W_R and Z_R: 0.997 for a running coupling, equal in the Landau and the Feynman gauge, also for other masses; light bosons 0.08%; the unit at M_WR 0.02%', f'{WZ:.3f}' == '0.997' and np.isclose(landau(e_, e_), feynman(e_, e_), atol=1e-5) and np.isclose(landau(3., 7.), feynman(3., 7.), atol=1e-5)
          and f'{100 * light:.2f}' == '0.08' and f'{100 * abs(at_MR):.2f}' == '0.02', f'{WZ:.5f} {light:.5f} {at_MR:.5f}')
    r = 1 / math.sqrt(2); m3 = lambda d, g: (1 + r) * d * d / mu0 * 1e12 / g; top, bot = 1 + light, WZ + at_MR; best = m3(unit, fac); y0 = 2 / 3 * x[5] * (1 + .0588 + .0003); charged = y0 * cp.VEV / math.sqrt(2); m0 = unit * (1 - eps ** 2) ** 2
    check('the unit contains the loops of W_R and Z_R, the light bosons add 0.08%: m_3 = 50.1(1), m_2 = 8.60(2) meV, Delta m^2_31 = 2.51(1)e-3, sum 58.7(1)', all(round(x, 1) == 50.1 and f'{x * math.tan(PI / 8) ** 2:.2f}' in ('8.60', '8.61', '8.59') and abs(x ** 2 / 1e3 - 2.51) < .01 and abs(x * (1 + math.tan(PI / 8) ** 2) - 58.7) < .05 for x in (best, best * top)), f'{best:.2f} {best * top:.2f}')
    check('if the unit were a running coupling: m_3 = 49.9 to 50.0', 49.9 < best * bot < 50., f'{best * bot:.2f}')
    check('m_nu = 29.35 meV; couplings alike at M_3: 1.4% below the masses at rest and 48.4 meV; the unit at rest 63.4 meV', round(best / (1 + r), 2) == 29.35 and f'{100 * (1 - charged / m0):.1f}' == '1.4' and round(m3(charged, fac), 1) == 48.4 and round(m3(unit, 1.), 1) == 63.4, f'{charged / m0:.5f} {m3(charged, fac):.2f} {m3(unit, 1.):.2f}')
    check('m_bb = 3.8 meV with the calculated masses', round(1 / 3 * math.cos(PI / 12) ** 2 * 8.60 + 1 / 3 * math.sin(PI / 12) ** 2 * 50.1, 1) == 3.8)


def beside_a_pair():
    """a neutrino beside a condensed pair: the exchange with both spins; and the exchange of the states before and after a transition"""
    print('-- beside a condensed pair, and the exchange of the states before and after')
    up, dn = np.array([1., 0]), np.array([0, 1.]); low1 = np.array([[0, 0], [1., 0]]); cl = (np.multiply.outer(up, dn) - np.multiply.outer(dn, up)) / math.sqrt(2)
    put = lambda o, k, v: np.moveaxis(np.tensordot(o, v, (1, k)), 0, k); low = lambda v: sum(put(low1, k, v) for k in range(4))
    amp = {k: np.array(v) / np.linalg.norm(v) for k, v in {'n1': (0, 1, 0, -1), 'c': (1, 0, -1, 0), 'z': (1, -1, 1, -1), 'd': (1, -2, 1, 0)}.items()}
    def five(a):
        top = np.zeros((2,) * 4)
        for k, x in enumerate(a): top[tuple(int(q == k) for q in range(4))] = x
        return math.sqrt(2 / 3) * np.multiply.outer(dn, top) - math.sqrt(1 / 3) * np.multiply.outer(up, low(top) / math.sqrt(2))
    def swaps(v, e):
        for i, j in e: v = np.swapaxes(v, i, j)
        return v
    F, S2, Bq, Cq, Dq = 0, 2, 4, 5, 6; base = [np.multiply.outer(np.multiply.outer(np.multiply.outer(five(amp[n]), cl), cl), cl) for n in ('n1', 'c', 'z')]
    one = [(F, Cq), (S2, 7), (Bq, 8)]; two = [(F, Dq), (S2, 9), (Bq, 10)]; el = lambda e: np.array([[np.vdot(x, swaps(y, e)) for y in base] for x in base])
    check('eleven spins: one spin of a condensed pair gives 1/2 for nu_1, both give 1, and 0 for c and z', np.allclose(el(one), np.diag([.5, 0, 0])) and np.allclose(el(one) + el(two), np.diag([1, 0, 0])) and np.linalg.norm(base[0] - swaps(base[0], one) - swaps(base[0], two)) < 1e-12)
    W = (np.eye(4) + np.eye(4)[[0, 3, 2, 1]]) / 2; A = np.array([[amp[a] @ W @ amp[b] for b in 'cd'] for a in 'cz']); H = np.block([[np.zeros((2, 2)), A.T], [A, np.zeros((2, 2))]])
    e, u = np.linalg.eigh(H); E = u @ np.diag(np.sign(e)) @ u.T
    check('the exchange E = sign h with the amplitudes 1 and (2/3)^1/2: E^2 = 1, c to c and d to z with the amplitude 1', np.allclose(A, np.diag([1, math.sqrt(2 / 3)])) and np.allclose(E @ E, np.eye(4)) and np.allclose(E[2:, :2], np.eye(2)))


def one_sign():
    """the sign of the end has at most two unrecorded cases, a + b X, and is the same for a lepton and a quark"""
    print('-- the sign of the end for a lepton and a quark')
    grid = np.linspace(-1, 1, 401); far = max((abs((a + b) - ((a + b) + 2 * (a - b)) / 3) for a in grid for b in grid if abs(a + b) <= 1 + 1e-12 and abs(a - b) <= 1 + 1e-12 and abs(abs((a + b) + 2 * (a - b)) / 3 - 1) < 1e-9), default=9.)
    check('S = a + bX between -1 and 1 with the mean 1 or -1 over the colors has b = 0', far < 1e-9)


def labels():
    print('-- numbers of theorems and propositions in other chapters')
    import re
    def number(path, label):
        n = dict(theorem=0, proposition=0)
        for m in re.finditer(r'\\begin\{(theorem|proposition)\}\s*(?:\\label\{([^}]*)\})?', open(os.path.join(HERE, path)).read()):
            n[m.group(1)] += 1
            if m.group(2) == label:
                return n[m.group(1)]
    tex = open(os.path.join(HERE, 'chapter.tex')).read()
    for name, path, label in (('nineFamilies', '../09_gauge_forces/chapter.tex', 'th:families'), ('elevenReal', '../11_condensate/chapter.tex', 'prop:real'), ('twelveAbove', '../12_couplings/chapter.tex', 'prop:above'),
                              ('twelveYukawa', '../12_couplings/chapter.tex', 'th:yukawa')):
        want = re.search(r'\\newcommand\{\\' + name + r'\}\{(\d+)\}', tex).group(1)
        check(f'{label} is number {want}', number(path, label) == int(want))


def second_round():
    print('-- the idea, the three energies, and the example for the neutrinos')
    gam = 1.22089e19 / 3 * (4 * math.sqrt(math.pi) / 3) ** -45; size = lambda g: 1e3 * g / (16 * math.pi) * (1 - EPS ** 2) ** 2
    check('scale 1255.43 MeV; 941.6 MeV with 3/4 of the rate; the measured sum of the three masses is 1883.10 MeV', abs(size(gam) - 1255.43) < .01 and abs(size(.75 * gam) - 941.6) < .05 and abs(ME + MMU + MTAU - 1883.10) < .01, f'{size(gam):.2f} {size(.75 * gam):.2f} {ME + MMU + MTAU:.2f}')
    sy = np.ones(3) / math.sqrt(3)
    stay = -np.eye(3) / 2 + 1.5 * np.outer(sy, sy)                     # P_fb in the family space
    full = stay + math.sqrt(3) / 2 * (np.outer(ep := np.exp(2j * math.pi * np.arange(3) / 3) / math.sqrt(3), ep.conj()) - np.outer(ep.conj(), ep))
    ratio = lambda H: (np.trace((np.eye(3) - H) @ (np.eye(3) - H)) / np.trace(np.eye(3) - H) ** 2).real
    check('ratio 1/3 without exchange, 1/2 without the return, 2/3 with it', np.allclose([ratio(np.zeros((3, 3))), ratio(stay), ratio(full)], [1 / 3, 1 / 2, 2 / 3]))
    lone = np.linalg.eigvalsh((np.eye(3) - stay) / 2)
    check('without the return the muon and the tau have equal eigenvalues of (1 - P)/2, 3/4', np.allclose(lone, [0, .75, .75]))
    T, R = 1 / (2 * math.pi), 1.
    check('T/8 divided by 1/2R is 1/(8 pi); 1/2R = pi T', np.isclose(T / 8 / (1 / (2 * R)), 1 / (8 * math.pi)) and np.isclose(1 / (2 * R), math.pi * T))
    four = dict(c=np.array([1, 0, -1, 0]) / math.sqrt(2), d=np.array([1, -2, 1, 0]) / math.sqrt(6), z=np.array([1, -1, 1, -1]) / 2, n1=np.array([0, 1, 0, -1]) / math.sqrt(2))
    sw = lambda i, j: np.eye(4)[[j if k == i else i if k == j else k for k in range(4)]]
    P2b, P31, P32 = sw(1, 3), sw(0, 2), sw(0, 1)
    check('P_2b: c and z even, nu_1 odd', np.allclose(P2b @ four['c'], four['c']) and np.allclose(P2b @ four['z'], four['z']) and np.allclose(P2b @ four['n1'], -four['n1']))
    B = np.array([four['c'], four['d']]).T
    L, D = B.T @ (P31 + P32) @ B, B.T @ (P32 - P31) @ B / math.sqrt(3)
    check('the matrices of L and D in the plane of c and d', np.allclose(L, -np.array([[1, math.sqrt(3)], [math.sqrt(3), -1]]) / 2) and np.allclose(D, np.array([[math.sqrt(3), -1], [-1, -math.sqrt(3)]]) / 2) and np.allclose(B.T @ P31 @ B, np.diag([-1, 1])))
    v = lambda a: np.array([math.cos(math.radians(a)), math.sin(math.radians(a))])
    check('eigenvalue 1 at -15 and -60 degrees', np.allclose(D @ v(-15), v(-15)) and np.allclose(L @ v(-60), v(-60)))
    c, z, n1 = np.array([1, 0, -1]) / math.sqrt(2), np.array([0, 1, 0]), np.array([1, 0, 1]) / math.sqrt(2)
    n3, n2 = math.cos(math.pi / 12) * c - math.sin(math.pi / 12) * z, math.sin(math.pi / 12) * c + math.cos(math.pi / 12) * z
    check('nu_3 and nu_2 in the basis |j>, overlaps with the electron', np.allclose(n3, [.683, -.259, -.683], atol=5e-4) and np.allclose(n2, [.183, .966, -.183], atol=5e-4) and np.allclose([sy @ n3, sy @ n2, sy @ n1], [-.149, .558, .816], atol=6e-4) and np.allclose([(sy @ x) ** 2 for x in (n1, n2, n3)], [.667, .311, .022], atol=5e-4))
    q = (1 - 1 / math.sqrt(2)) / (1 + 1 / math.sqrt(2))
    check('m_2/m_3 = 0.1716, square 0.0294, m_2 = 8.60 meV', np.isclose(q, .1716, atol=5e-5) and np.isclose(q * q, .0294, atol=5e-5) and abs(q * 50.1 - 8.60) < .005)


def chapter():
    print('-- numbers of the chapter')
    e, M = EPS, np.array([ME, MMU, MTAU])
    k = lambda q: (q / 2, (3 - q) / 4 - math.sqrt(3) / 4 * math.sqrt(1 + 2 * q - q * q), (3 - q) / 4 + math.sqrt(3) / 4 * math.sqrt(1 + 2 * q - q * q))
    check('eigenvalues of K: 0.01989, 0.29047, 1.18963, with the sums 3/2 of K and K^2', np.allclose(k(e), (.01989, .29047, 1.18963), atol=5.01e-6) and np.isclose(sum(k(e)), 1.5) and np.isclose(sum(x * x for x in k(e)), 1.5))
    check('the electron is the lightest up to 1 - 1/sqrt2', np.isclose(k(1 - 1 / math.sqrt(2))[0], k(1 - 1 / math.sqrt(2))[1]) and k(.2)[0] < k(.2)[1])
    three = np.array([[-1, 1, 1, -1], [1, -1, 1, -1], [1, 1, -1, -1]]) / 2
    sy = np.array([1, 1, 1, -3]) / math.sqrt(12)
    check('the amplitudes of |j> and |s>: orthonormal, sum, and b reversed in |s> with probability 3/4', np.allclose(three @ three.T, np.eye(3)) and np.allclose(three.sum(0) / math.sqrt(3), sy) and np.isclose(sy[3] ** 2, .75))
    c, d, z, n1 = np.array([1, 0, -1, 0]) / math.sqrt(2), np.array([1, -2, 1, 0]) / math.sqrt(6), np.array([1, -1, 1, -1]) / 2, np.array([0, 1, 0, -1]) / math.sqrt(2)
    inj = lambda v: three[:, [2, 1, 0, 3]] @ v                   # sigma, t, alpha are the spins 3, 2, 1
    check('the states of the neutrinos in the basis |j>', np.allclose(inj(c), np.array([1, 0, -1]) / math.sqrt(2)) and np.allclose(inj(d), -np.array([1, -2, 1]) / math.sqrt(6)) and np.allclose(inj(z), (0, 1, 0)) and np.allclose(inj(n1), np.array([1, 0, 1]) / math.sqrt(2)))
    mp, u = 1.220890e22, 4 * math.sqrt(PI) / 3                    # MeV
    gam = mp / 3 / u ** 45
    m0 = gam / 16 / PI * (1 - e * e) ** 2
    check('Gamma = 63.3 GeV, m_0 = 1255.43 MeV, measured 1255.40(6), without the factor 1259.42', round(gam / 1e3, 1) == 63.3 and round(m0, 2) == 1255.43 and round(2 / 3 * M.sum(), 2) == 1255.40 and round(2 / 3 * DTAU, 2) == .06 and round(gam / 16 / PI, 2) == 1259.42, f'{gam / 1e3:.3f} {m0:.3f} {2 / 3 * M.sum():.3f}')
    p = M / M.sum()
    t = sum(x * math.log(y / ME) for x, y in zip(p, M))
    ep = e * math.exp(3 * ALPHA / 4 / PI * t)
    r = k(ep)
    check('first order by hand: 7.99, 1.742e-3, 1.0140, 14.381, 4.101, 206.8 and 16.82', round(t, 2) == 7.99 and round(3 * ALPHA / 4 / PI * 1e3, 3) == 1.742 and round(ep / e, 4) == 1.0140 and round(r[1] / r[0], 3) == 14.381 and round(r[2] / r[1], 3) == 4.101 and round((r[1] / r[0]) ** 2, 1) == 206.8 and round((r[2] / r[1]) ** 2, 2) == 16.82)
    q = lambda x: x.sum() / np.sqrt(x).sum() ** 2
    ang = lambda x: brentq(lambda g: 1 / 3 + 1 / (6 * math.cos(math.radians(g) / 2) ** 2) - q(x), 80, 100)
    check('the angle from the measured masses: 89.9996(9) degrees', round(ang(M), 4) == 89.9996 and round(ang(M + np.array([0, 0, DTAU])) - ang(M), 4) == .0009)
    check('left-hand side of Koide: 0.666664(5)', round(q(M), 6) == .666664 and round(q(M + np.array([0, 0, DTAU])) - q(M), 6) == .000005)
    check('range of eps: K_mu = 0 at (3 - sqrt3)/2', abs((3 - (3 - math.sqrt(3)) / 2) / 4 - math.sqrt(3) / 4 * math.sqrt(1 + (3 - math.sqrt(3)) - ((3 - math.sqrt(3)) / 2) ** 2)) < 1e-12)
    check('p_mu = 0.0561, p_tau = 0.9436, logarithms 5.33 and 8.15', round(p[1], 4) == .0561 and round(p[2], 4) == .9436 and round(math.log(MMU / ME), 2) == 5.33 and round(math.log(MTAU / ME), 2) == 8.15)
    check('2.36327^45 = 6.429e16, 0.99684, 3/2 m_0 = 1883.15 and 1883.10(9)', round(u, 5) == 2.36327 and round(u ** 45 / 1e16, 3) == 6.429 and round((1 - e * e) ** 2, 5) == .99684 and round(1.5 * m0, 2) == 1883.15 and round(M.sum(), 2) == 1883.10)
    h_ = np.diag([1, -.5 + 4 / math.sqrt(6) * math.sqrt(3) / 4, -.5 - 4 / math.sqrt(6) * math.sqrt(3) / 4])
    kk_ = np.linalg.eigvalsh(np.eye(3) - h_) / 2
    check('coefficient 4/sqrt6 of the triple product: 0.611', round((kk_ ** 2).sum() / kk_.sum() ** 2, 3) == .611)
    s12, s13 = .3039, .0224
    check('measured |U_e1|^2 is 0.68', round((1 - s12) * (1 - s13), 2) == .68)
    c25 = (28 - 54 * e) / 26; c23 = (26 * c25 - 50 * e) / 24; change = (27 - 1 / e) / 2 * (26 / 50 * (1 - c25 ** 2) + 24 / 50 * (1 - c23 ** 2)) + (1 / e - 25) / 2 * 26 / 54 * (1 - c25 ** 2)
    check('25 and 27 with one mean value 1/8 pi of Sigma: the size changes in 1% of the actions', 0 < c23 < 1 and 0 < c25 < 1 and round(100 * change) == 1, f'{100 * change:.2f}%')


def no_information():
    """the vacuum contains no information on the family: Koide's relation, the interaction after a transition, the pair that a neutrino exchanges, the mass ratio, and the size of the masses"""
    from scipy.optimize import minimize
    print('-- a vacuum without information on the family')
    pauli = [np.array([[0, 1], [1, 0]], complex) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5]).astype(complex)]
    def on(o, i):
        m = np.eye(1)
        for k in range(5): m = np.kron(m, o if k == i else np.eye(2))
        return m
    sp = [[on(o, i) for o in pauli] for i in range(5)]           # 0 is f, 1 to 3 are the equivalent spins, 4 is b
    tot = lambda ids: sum(x @ x for x in (sum(sp[i][c] for i in ids) for c in range(3)))
    z = sum(sp[i][2] for i in range(5)); w, v = np.linalg.eigh(tot(range(5)) + 100 * (z - .5 * np.eye(32)) @ (z - .5 * np.eye(32))); W = v[:, abs(w - .75) < 1e-6]
    r = lambda A: W.conj().T @ A @ W; ex = lambda i, j: r(.5 * np.eye(32) + 2 * sum(sp[i][c] @ sp[j][c] for c in range(3)))
    w, v = np.linalg.eigh(r(tot((1, 2, 3, 4)))); Fm, Dm = v[:, abs(w - 2) < 1e-6], v[:, abs(w) < 1e-6]; one = np.eye(5); Pi = Fm @ Fm.conj().T; Q = (one - ex(0, 4)) / 2
    check('three families, two states without a lepton, and three singlets with the probability 1/2 in the mean', Fm.shape[1] == 3 and Dm.shape[1] == 2 and np.isclose(np.trace(Pi @ Q).real, 1.5))
    masses_ = lambda O: np.sort(np.linalg.eigvalsh(Fm.conj().T @ Q @ (one + O) @ Q @ Fm))
    cyc = ex(1, 2) @ ex(2, 3); order = (cyc - cyc.conj().T) / 2j                                      # 2 s1.(s2 x s3)
    trip = r(2 * sum(sp[1][a] @ (sp[2][b] @ sp[3][c] - sp[2][c] @ sp[3][b]) for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))); check('2 s1.(s2 x s3) is the imaginary part of a cyclic permutation', np.allclose(trip, order) or np.allclose(trip, -order))
    G_ = 2 / math.sqrt(3) * order; half = (order @ order) * 4 / 3; q = r(sum(sp[i][c] @ sum(sp[j][c] for j in (1, 2, 3)) * 1. for i in (0,) for c in range(3))); Rf = (.5 * half + 2 * half @ q - half @ ex(0, 4)) / math.sqrt(3); O = G_ @ Rf
    check('O is the product of the order and the reflection: O^2 = 1 on the doublets, no information on the family, odd under each exchange, even under a cyclic permutation', np.allclose(O @ O, half) and np.allclose(Pi @ O @ Pi, 0) and all(np.allclose(ex(i, j) @ O @ ex(i, j), -O) for i, j in ((1, 2), (2, 3), (3, 1))) and np.allclose(cyc @ O @ cyc.conj().T, O))
    lim = np.sort(masses_(O)); check('it gives 0, 0.1005, 1.3995, for both signs, and Koide', np.allclose(lim, masses_(-O)) and np.allclose(lim, [0, .75 - 3 * math.sqrt(3) / 8, .75 + 3 * math.sqrt(3) / 8]) and np.isclose(lim.sum() / np.sqrt(abs(lim)).sum() ** 2, 2 / 3))
    form = Pi @ Q @ Pi @ (one + order); check('the mass matrix is the singlet projector times 1 -+ 2 s1.(s2 x s3)', np.allclose(np.sort(np.linalg.eigvals(Fm.conj().T @ form @ Fm).real), lim) and any(np.allclose(Pi @ Q @ (one + a * O) @ Q @ Pi, Pi @ Q @ Pi @ (one + b * order)) for a in (1, -1) for b in (1, -1)))
    B_ = np.hstack([Fm, Dm]); rng = np.random.default_rng(1); best = 0; qv = np.linalg.eigh(Q)[1][:, -2:]
    def norm_(par):                                              # the largest change of a mass, 3/4 (1 + x): x is an eigenvalue of O on the two states on which Q projects
        zc = (par[:6] + 1j * par[6:12]).reshape(3, 2); y = np.array([[par[12], par[13] + 1j * par[14]], [par[13] - 1j * par[14], par[15]]])
        o = np.block([[np.zeros((3, 3)), zc], [zc.conj().T, y]]); o = B_ @ (o / max(np.linalg.norm(o, 2), 1e-9)) @ B_.conj().T; return -np.linalg.norm(qv.conj().T @ o @ qv, 2)
    for _ in range(12): best = min(best, minimize(norm_, rng.normal(size=16), method='BFGS').fun)
    check('no operator without information on the family changes a mass by more than the factor sqrt3/2', -best < math.sqrt(3) / 2 + 1e-7 and -best > math.sqrt(3) / 2 - 1e-4, f'{-best:.6f}')
    n = 8 * PI; check('levels n/R and horizon T n^2/4 are equal for n = 8 pi: 25.13 and 632 entries', np.isclose(n, n * n / 8 / PI) and round(n, 2) == 25.13 and round(n * n) == 632 and np.isclose((1 + 1 / n) / 4 - (1 - 1 / n) / 4, 1 / 16 / PI))
    v_ = lambda *a: np.array(a, float) / np.linalg.norm(a); c_, d_, s_ = v_(1, 0, -1, 0), v_(1, -2, 1, 0), v_(1, 1, 1, -3); bas = np.array([c_, d_]).T      # amplitudes for the spins 3, 2, 1, b
    def X_(a, b): m = np.eye(4); m[[a, b]] = m[[b, a]]; return m
    D_ = (X_(0, 1) - X_(0, 2)) / math.sqrt(3); res = {}
    for pair in ((1, 3), (0, 3), (2, 3), (0, 1), (1, 2), (0, 2)):
        uu, sv, vt = np.linalg.svd((np.eye(4) + X_(*pair)) / 2 @ bas, full_matrices=False)
        for sg in (1, -1):
            ev, vec = np.linalg.eigh(uu @ vt @ (np.eye(2) + sg * bas.T @ D_ @ bas / math.sqrt(2)) @ (uu @ vt).T); res[pair, sg] = None if sv[-1] < 1e-9 else sum(ev * (vec.T @ s_) ** 2)
    check('without b one state of the doublet is lost; with b the sums m |U_e|^2 are 0.129, 0.333, 0.538, and the lowest is the spin 2 with D = 1 or its mirror image', all(res[k, sg] is None for k in ((0, 1), (1, 2), (0, 2)) for sg in (1, -1))
          and np.allclose([res[(1, 3), 1], res[(2, 3), -1], res[(0, 3), 1], res[(0, 3), -1], res[(1, 3), -1], res[(2, 3), 1]], [.1292, .1292, 1 / 3, 1 / 3, .5375, .5375], atol=1e-4))
    odd = lambda a, b: v_(*[(k == a) * 1. - (k == b) for k in range(4)]); check('the electron in a state that is odd under one exchange: 2/3 with b, 0 without', all(np.isclose((s_ @ odd(a, 3)) ** 2, 2 / 3) for a in (0, 1, 2)) and all(np.isclose(s_ @ odd(a, b), 0) for a, b in ((0, 1), (1, 2), (0, 2))))
    ph = math.atan(math.sqrt(2) - 1); t_ = np.array([[math.cos(ph), math.sin(ph)], [math.sin(ph), math.cos(ph)]]); check('equal overlaps with the states before and after: pi/8, masses 1 -+ 1/sqrt2', np.isclose(ph, PI / 8) and np.isclose(t_[0, 0], t_[:, 0].sum() / math.sqrt(2)) and np.allclose(np.linalg.eigvalsh(t_ @ t_), [1 - 1 / math.sqrt(2), 1 + 1 / math.sqrt(2)]))
    al_ = np.linspace(.01, 1.56, 3111); as_ = np.cos(np.pi / 4 + al_ / 2) - np.sin(al_ / 2); check('two equal steps give a symmetric matrix only if the end state has equal overlaps with the two states before', (np.diff(np.sign(as_)) != 0).sum() == 1 and abs(np.degrees(al_[np.argmin(abs(as_))]) - 45) < .03)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'couplings')); import couplings as cp
    mu0 = 1.220890e19 / math.sqrt(3) / (4 * math.sqrt(PI) / 3) ** 22; f = cp.run_sm(cp.at_200(172.60, 125.13), 200., 1e11); lg = math.log(mu0)
    y0 = 2 / 3 * f(lg)[5] * (1 + .0588 + .0003)                 # used below for the energy density; the size of the masses is in size_of_neutrinos
    rg_ = np.random.default_rng(5); n_ = 1500000; pt = lambda: (lambda v: v / np.linalg.norm(v, axis=1)[:, None] * (rg_.random(n_)**(1 / 3))[:, None])(rg_.normal(size=(n_, 3)))
    p_, q_ = pt(), pt(); P_, Q_, k_ = np.linalg.norm(p_, axis=1), np.linalg.norm(q_, axis=1), np.linalg.norm(p_ + q_, axis=1)            # fermion, antifermion and Higgs boson with total momentum zero, all below M_3 = 1
    c2 = 4 * (4 * math.pi / 3)**2 / (2 * math.pi)**6 * np.where(k_ < 1, 2 * (P_ * Q_ - (p_ * q_).sum(1)) / (8 * P_ * Q_ * k_) / (P_ + Q_ + k_), 0).mean()   # doublet of two, particle and antiparticle
    R43 = (4 * math.sqrt(math.pi) / 3)**8; sel = lambda d: 8 * math.pi**2 / 3 * c2 * d * y0**2 * R43**4
    check('energy density of second order -4.7/(16 pi^2)^2 tr Y^2 M_3^4; R_4 = 970/M_3; a factor e for 4e-14 M_3^4', abs(c2 * (16 * math.pi**2)**2 - 4.7) < .05 and round(R43, -1) == 970 and f'{3 / (8 * math.pi**2) / R43**4:.0e}' == '4e-14', f'{c2 * (16 * math.pi**2)**2:.3f} {R43:.0f}')
    check('exponents in a patch of level 4: 2e5 for the charged leptons, 7e6 for the route of the strange and the charm quark', f'{sel(63 / 32 - 9 / 8):.0e}' == '2e+05' and f'{sel(3 * 10.2):.0e}' == '7e+06', f'{sel(63 / 32 - 9 / 8):.0f} {sel(3 * 10.2):.0f}')
    check('horizon at the condensation over 1/M_WR: 3e6', f'{7.05e10 / 2.5e4:.0e}' == '3e+06')


def partners():
    """Secs. III and IV A: no other spin can be the partner, the two species act alike, and what a permanent vacuum can distinguish."""
    print('-- partners, the two species, and the order')
    S = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
    def swap(v, i, j, n):                                            # exchange of the spins i and j in the columns of v
        w = v.reshape([2] * n + [-1]); ax = list(range(n + 1)); ax[i], ax[j] = j, i
        return w.transpose(ax).reshape(2 ** n, -1)
    # the space of six spins with total spin zero and in it the exchanges
    n = 6; one = np.eye(2 ** n); tot = sum((swap(one, i, j, n) - one / 2) / 2 for i, j in itertools.combinations(range(n), 2)) + n * .75 * one / 2
    w, v = np.linalg.eigh(tot); Z = v[:, abs(w) < 1e-9]                # tot is half the square of the total spin
    P = lambda i, j: Z.T @ swap(Z, i, j, n)
    F, B, U = 4, 3, 5                                                # 0, 1, 2 the equivalent spins, 3 the partner, 4 the transported spin, 5 the unpaired spin of the vacuum
    check('six spins have total spin zero in five states, three families and two', Z.shape[1] == 5 and np.isclose(np.trace((np.eye(5) + P(F, U)) / 2), 3))
    Pi, Q = (np.eye(5) + P(F, U)) / 2, (np.eye(5) - P(F, B)) / 2

    # a spin c whose partner d is another spin: the singlet of f and c leaves d in the place of f
    c, d = 6, 7; sing = np.array([0, 1, -1, 0]) / math.sqrt(2); ok = True
    for a in range(5):
        psi = np.kron(Z[:, a], sing)[:, None]
        out = (psi - swap(psi, F, c, 8)) / 2
        ok &= np.allclose(out, -.5 * swap(np.kron(Z[:, a], sing)[:, None], F, d, 8)) or np.allclose(out, .5 * swap(psi, F, d, 8))
    check('the singlet of f with a spin c of another singlet (c, d) is 1/2 times the same state with d in the place of f, for every state', ok)

    # both species of six pairs
    Phi = np.eye(5) / math.sqrt(5)                                   # amplitude of |a>_A |b>_B in the invariant state
    ok = all(np.allclose(P(i, j) @ Phi, Phi @ P(i, j).T) and np.allclose(P(i, j) @ Phi @ P(i, j).T, Phi) for i, j in itertools.combinations(range(6), 2))
    check('exchange of two A spins and of the B spins of the same pairs: the same effect on the state of six pairs, and no effect together', ok)
    after = Phi @ Q.T                                                # f and b of the species B in a singlet
    check('if f and b of one species are in a singlet, those of the other are, and the projector on it changes nothing', np.allclose(Q @ after, after))
    check('the transition of both species in the invariant state is the operator Pi Q Pi, whatever the species', np.allclose(Pi @ Q @ Phi @ Q.T @ Pi * math.sqrt(5), Pi @ Q @ Pi))
    other = (np.eye(5) - P(F, 0)) / 2
    check('with different partners in the two species the transition would have less than the full strength', np.trace(Pi @ other @ Q @ Pi) < np.trace(Pi @ Q @ Pi) - .1, f'{np.trace(Pi @ other @ Q @ Pi):.3f} against {np.trace(Pi @ Q @ Pi):.3f}')

    # effects of a permanent vacuum on the four states in which the three spins have total spin 1/2
    three = (P(0, 1) + P(1, 2) + P(0, 2)); w, v = np.linalg.eigh(three); D = v[:, abs(w) < 1e-9]
    check('the three equivalent spins have total spin 1/2 in four of the five states', D.shape[1] == 4)
    p12, p23, p31 = (D.T @ x @ D for x in (P(0, 1), P(1, 2), P(0, 2))); pi = D.T @ Pi @ D; q = D.T @ Q @ D
    cyc = (p12 @ p23 - p23 @ p12) / (1j * math.sqrt(3))              # the order of the three spins, +1 or -1
    rot = D.T @ (P(F, 0) + P(F, 1) + P(F, 2)) @ D                    # f with the total spin of the three, up to a constant
    x3 = D.T @ (P(B, 0) + P(B, 1) + P(B, 2)) @ D
    unit = lambda x: (x - np.trace(x) / 4 * np.eye(4)) / np.sqrt(np.linalg.eigvalsh((x - np.trace(x) / 4 * np.eye(4)) @ (x - np.trace(x) / 4 * np.eye(4))).max())
    kind = 2 * pi - np.eye(4); refl = unit(unit(rot) - np.trace(unit(rot) @ kind) / 4 * kind)
    check('the reflection that interchanges total spin 1 and 0 of the four: square 1, no part on the families, even under all exchanges', np.allclose(refl @ refl, np.eye(4)) and np.allclose(pi @ refl @ pi, 0) and all(np.allclose(refl @ x, x @ refl) for x in (p12, p23, p31)))
    def masses(e, p):
        return np.sort(np.linalg.eigvalsh(pi @ q @ e @ q @ pi / p))[-2:]
    two = [(np.eye(4) + k * cyc @ refl) / 2 for k in (1, -1)]
    check('two vacua, one for each order: projectors, orthogonal, sum 1, interchanged by every exchange, no information on the family', all(np.allclose(e @ e, e) and np.allclose(pi @ e @ pi, pi / 2) for e in two) and np.allclose(two[0] @ two[1], 0) and all(np.allclose(x @ two[0] @ x, two[1]) for x in (p12, p23, p31)))
    check('their masses are 0.1005 and 1.3995', np.allclose(masses(two[0], .5), [.75 - 3 * math.sqrt(3) / 8, .75 + 3 * math.sqrt(3) / 8]))
    three_ = [(np.eye(4) + x @ refl) / 3 for x in (p12, p23, p31)]
    check('three vacua, one for each spin: the same masses, sum 1, no information on the family', np.allclose(sum(three_), np.eye(4)) and all(np.allclose(masses(e, 1 / 3), masses(two[0], .5)) and np.allclose(pi @ e @ pi, pi / 3) for e in three_))
    check('but they are not permanent: applied again the same effect has the probability 2/3, and three equal projectors on four states do not exist', all(np.allclose(e @ e, 2 / 3 * e) for e in three_) and 4 % 3 != 0)
    ang = np.linspace(0, math.pi, 9); turn = 1j * kind @ refl
    ok = all(np.allclose(masses((np.eye(4) + cyc @ (math.cos(a) * refl + math.sin(a) * turn)) / 2, .5), [.75 - 3 * math.sqrt(3) / 8 * abs(math.cos(a)), .75 + 3 * math.sqrt(3) / 8 * abs(math.cos(a))]) for a in ang)
    check('every permanent vacuum with two orders: one phase a, masses 3/4 -+ (3 sqrt3/8) |cos a|', ok and np.allclose(turn @ turn, np.eye(4)) and np.allclose(pi @ turn @ pi, 0))

    # orientation of the three spins to the surroundings
    def roots(top):                                                  # H|s> = top |s>, zero diagonal, rows of unit norm
        re = top / 2; im = math.sqrt(.5 - re * re); th = 2 * math.pi / 3
        h = [top] + [2 * (re * math.cos(th) - k * im * math.sin(th)) for k in (1, -1)]
        return np.sort([((1 - x) / 2) ** 2 for x in h])
    par, anti = roots(1 - EPS), roots(-1 - EPS)
    ok = np.isclose(par.sum(), 1.5) and np.isclose(anti.sum(), 1.5) and all(np.sqrt(k * k + par ** 2).sum() > np.sqrt(k * k + anti ** 2).sum() for k in np.geomspace(.01, 100, 9))
    check('of the two orientations to the surroundings the parallel one has the lower energy at the same sum of the masses, at nine momenta', ok, f'{par.round(4)} against {anti.round(4)}')


def one_end():
    """Sec. VII A to C: the couples at the two ends, the factor 1 - P, and the states that take part"""
    print('-- the neutrino at one end')
    r2, r3 = math.sqrt(2), math.sqrt(3); one = np.eye(3)
    amp = dict(s=np.array([1, 1, 1, -3]) / math.sqrt(12), c=np.array([1, 0, -1, 0]) / r2, d=np.array([1, -2, 1, 0]) / math.sqrt(6))      # which of the spins 3, 2, 1, b is reversed
    vec = dict(s=np.ones(3) / r3, c=np.array([1, 0, -1]) / r2, d=-np.array([1, -2, 1]) / math.sqrt(6))
    J = sum(np.outer(vec[k], amp[k]) for k in 'scd'); s, c, d = (vec[k] for k in 'scd'); z = np.array([0, 1, 0.]); nu1 = np.array([1, 0, 1]) / r2
    def P(i, j):
        p = np.eye(4); p[[i, j]] = p[[j, i]]; return J @ p @ J.T
    P2b, P31, P32, P21 = P(1, 3), P(0, 2), P(0, 1), P(1, 2)
    SX, SY = (one - P2b) / 2, (one - P31) / 2                        # singlets of the couples X = (2, b) and Y = (3, 1)
    check('singlet at X is nu_1, singlet at Y is c, and z has triplets at both ends', np.allclose(SX, np.outer(nu1, nu1)) and np.allclose(SY, np.outer(c, c)) and np.allclose(SX @ z, 0) and np.allclose(SY @ z, 0))
    check('1 - P with P the singlet at X is (1 + P_2b)/2, the projector on c and z', np.allclose(one - SX, (one + P2b) / 2) and np.allclose(one - SX, np.outer(c, c) + np.outer(z, z)))
    check('exchange at X with the probability p, at Y with 1 - p: factors p, 1 - p, 1, with the sum 2', all(np.allclose(np.linalg.eigvalsh(p * (one - SX) + (1 - p) * (one - SY)), sorted((p, 1 - p, 1))) for p in (0, .2, .5, .9)))
    check('singlet of f and b as half the sum of the singlets of two of the three spins', np.allclose(.75 * (one - np.outer(s, s)), sum((one - x) / 2 for x in (P21, P32, P31)) / 2))
    PD = np.outer(c, c) + np.outer(d, d); L, D = PD @ (P31 + P32) @ PD, PD @ (P32 - P31) @ PD / r3
    w, u = np.linalg.eigh(L + 5 * np.outer(s, s)); l1, l2 = u[:, 0], u[:, 1]; w, u = np.linalg.eigh(D + 5 * np.outer(s, s))
    check('the triplet and the singlet of the spins 2 and 1 have equal overlaps with the eigenstates of D, and D interchanges them', np.allclose(P21 @ l1, l1) and np.allclose(P21 @ l2, -l2) and np.allclose((u[:, :2].T @ np.array([l1, l2]).T) ** 2, .5) and np.isclose(abs(l2 @ D @ l1), 1))
    ph = PI / 8; V, T = np.outer(c, c) + np.outer(z, d), one - SX
    def light(m):
        w, u = np.linalg.eigh((m @ m.T) @ (m @ m.T).conj().T); return np.sqrt(abs(w)), u
    def cost(m):
        w, u = light(m); return float(w @ abs(s @ u) ** 2)
    t = lambda k, R: V @ (math.cos(ph) * PD + k * math.sin(ph) * R) @ V.T
    D31, D23 = PD @ (P32 - P21) @ PD / r3, PD @ (P31 - P21) @ PD / r3
    costs = [cost(t(1, D)), cost(t(1, D31)), cost(t(-1, D))]
    check('sum of m_i |<s|nu_i>|^2: 0.129, 0.333, 0.537, and the mirror image 0.129', np.allclose(costs, (.129, .333, .537), atol=6e-4) and np.isclose(cost(t(-1, D23)), costs[0]), ' '.join(f'{x:.3f}' for x in costs))
    check('with the exchange at the other end the electron is in the massive states and the sum is at least 1 - 1/sqrt2 = 0.293', np.allclose(SY @ s, 0) and 1 - 1 / r2 > costs[0])
    ratio = [(lambda w: w[1] / w[2])(light(T @ (math.cos(ph) * PD + math.sin(ph) * D + n * np.outer(s, s)) @ T)[0]) for n in (1, math.cos(ph))]
    m = light(t(1, D))[0]
    check('m_2/m_3 = 0.1716; if |s> takes part with the strength 1 or cos(pi/8) it is 0.28 or 0.26', np.isclose(m[1] / m[2], 3 - 2 * r2) and np.allclose(ratio, (.279, .261), atol=6e-4), f'{ratio[0]:.3f} {ratio[1]:.3f}')
    check('with one recorded partner the strength is 3/4 and the heaviest neutrino has 28 meV in place of 50', round(50 * .75 ** 2) == 28)
    G = PD @ (np.roll(one, 1, 0) - np.roll(one, -1, 0)) @ PD / (1j * r3); e = [np.exp(2j * PI * k * np.arange(3) / 3) / r3 for k in (1, 2)]
    Y2 = 1.3995 ** 2 * np.outer(e[1], e[1].conj()) + .1005 ** 2 * np.outer(e[0], e[0].conj()); en = lambda R: -np.trace(t(1, R) @ t(1, R).conj().T @ Y2).real
    check('a complex state with the order of the tau would have a lower energy than the real one', min(en(G), en(-G)) < en(D) < min(en(D31), en(-D)), f'{min(en(G), en(-G)):.2f} against {en(D):.2f}')


def unstable():
    """the W: the pole s_p = M^2/(1 + i Gamma/M) of a Breit-Wigner form with an energy-dependent width"""
    M, G = 80.3625, 2.085; s0 = M * M / (1 + 1j * G / M)
    check('W: the square root of the real part of the pole is 27 MeV below the mass parameter', round(1e3 * (M - math.sqrt(s0.real))) == 27, f'{1e3 * (M - math.sqrt(s0.real)):.1f} MeV')


def divided_pair():
    """the energy of a pair that the horizon divides: what exchanges take from the entries, the lepton as a whole, a recorded direction, and the unit"""
    print('-- the energy of a divided pair')
    from fractions import Fraction as Q
    sp = lambda n: (lambda m, U: [(U + U.T) / 2, (U - U.T) / 2j, np.diag(m)])(np.arange(n) * -1. + (n - 1) / 2, np.diag(np.sqrt(np.arange(1, n) * (n - np.arange(1, n))), 1))
    put = lambda sizes, k: [functools.reduce(np.kron, [c if i == k else np.eye(x) for i, x in enumerate(sizes)]) for c in sp(sizes[k])]
    sq = lambda s, part: sum((lambda o: o @ o)(sum(s[i][c] for i in part)) for c in range(3)).real
    def dim(m): e, v = np.linalg.eigh(m); return v @ np.diag(np.sqrt(4 * e.clip(0) + 1)) @ v.T
    N, g = 6, np.random.default_rng(2); s = [put([2] * N, k) for k in range(N)]; e, v = np.linalg.eigh(sq(s, range(N))); Z = v[:, e < 1e-8]; d = Z.shape[1]; ok = d == 5
    for k in (1, 2, 3):
        n = Z.T @ dim(sq(s, range(k))) @ Z
        for _ in range(20):
            U = np.linalg.qr(g.normal(size=(d, d)) + 1j * g.normal(size=(d, d)))[0]; m = U.conj().T @ n @ U
            ok &= np.allclose(np.linalg.eigvalsh(m), np.linalg.eigvalsh(n)) and np.isclose(np.trace(m @ n.T).real, np.trace(n @ n) - (np.trace(m @ m) + np.trace(n @ n) - 2 * np.trace(m @ n.T)).real / 2)
    check('Lemma (a): exchanges leave the distributions of n_A and n_B and take (n_A - n_B)^2/2 of the entries', ok)
    ok = True; f = lambda S: Q(4, 3) * S * (S + 1)
    for S2, J2 in ((a, b) for a in range(6) for b in range(a, 30)):
        n = J2 + 1; x = [Q(k) for k in range(-S2, S2 + 1, 2)]; w = [(n + y) / (n * (S2 + 1)) for y in x]
        ok &= sum(w) == 1 and sum(a * b * b for a, b in zip(w, x)) == f(Q(S2, 2)) and sum(a * b for a, b in zip(w, x)) == f(Q(S2, 2)) / n
    check('Lemma (b): the two mean values for S up to 5/2 and every surroundings (exact)', ok)
    check('energies in T/8: singlet 0, one spin 1, two without correlation 2', f(Q(0)) == 0 and f(Q(1, 2)) == 1 and (f(Q(0)) + 3 * f(Q(1))) / 4 == 2)
    s = [put([2] * 5 + [3], k) for k in range(6)]; e, v = np.linalg.eigh(sq(s, range(1, 5)) + 10 * sq(s, range(5))); fam = v[:, abs(e - 9.5) < 1e-8]; x = dim(sq(s, range(6))) - 3 * np.eye(96)
    check('the five spins of a lepton: (n_A - n_B)^2 = 1 in all three families', fam.shape[1] == 18 and np.allclose(x @ x @ fam, fam))
    check('one of the two spins inside, less both or none: T/8 Sigma_A Sigma_B', all(1 - (a - b) ** 2 / 2 == a * b for a in (1, -1) for b in (1, -1)))
    check('an added spin brings one entry in the mean', all((n + 1) / (2 * n) * n * (n + 1) + (n - 1) / (2 * n) * n * (n - 1) - n * n == 1 for n in map(Q, range(1, 40))))
    root = lambda S2: brentq(lambda n: sum((n + y) / n * (PI * y - y * y / 8) for y in range(-S2, S2 + 1, 2)), 6, 999)
    check('recorded, 1/2R for each step, and not recorded: equal at n = 8 pi for every S', np.allclose([root(k) for k in range(1, 6)], 8 * PI))
    G = 1.22089e19 / 3 * (4 * math.sqrt(PI) / 3) ** -45 * 1e3
    check('with T/4 the sum of the masses would be twice as large, 3766 MeV', round(1.5 * G / 8 / PI * (1 - EPS ** 2) ** 2) == 3766, f'{1.5 * G / 8 / PI * (1 - EPS ** 2) ** 2:.1f}')


def what_an_exchange_changes():
    """beside the surroundings an exchange changes a position by 1 - eps, or 1 + eps, and what follows for the matrix H"""
    print('-- what an exchange changes')
    sp = lambda n: (lambda m, U: [(U + U.T) / 2, (U - U.T) / 2j, np.diag(m)])(np.arange(n) * -1. + (n - 1) / 2, np.diag(np.sqrt(np.arange(1, n) * (n - np.arange(1, n))), 1))
    put = lambda sizes, k: [functools.reduce(np.kron, [c if i == k else np.eye(x) for i, x in enumerate(sizes)]) for c in sp(sizes[k])]
    dot = lambda a, b: sum(x @ y for x, y in zip(a, b)).real; ok = half = True
    for n in range(2, 8):
        s = [put([2, 2, 2, n], k) for k in range(4)]; one = np.eye(8 * n); t = [sum(x[c] for x in s) for c in range(3)]; e, v = np.linalg.eigh(100 * dot(t, t) + t[2].real); P = lambda a, b: one / 2 + 2 * dot(s[a], s[b])
        for sg in (1, -1):
            K = (n - 1 + sg) / 2; V = v[:, abs(e - 100 * K * (K + 1) - K) < 1e-6]
            if V.shape[1] != 3: continue
            u = np.linalg.eigh(V.T @ (one + 4 * dot(s[0], s[3])) @ V / n)[1]; k0 = V @ u[:, 0 if sg > 0 else 2]; at = [k0, P(0, 1) @ k0, P(0, 2) @ k0]; X = (P(0, 1) + P(1, 2) + P(0, 2) - one) / 2
            ok &= all(np.isclose(at[i] @ at[j], sg / n) and np.isclose(at[i] @ (P(i, j) - one) @ at[j], 1 - sg / n) for i, j in ((0, 1), (0, 2), (1, 2)))
            half &= all(np.allclose(X @ at[k], (at[(k + 1) % 3] + at[(k + 2) % 3]) / 2) for k in range(3))
    check('Lemma: overlap eps or -eps, amplitude of the change 1 - eps or 1 + eps, for surroundings of 2 to 7 states', ok)
    check('beside the surroundings P_fb takes each position to the two others by halves', half)
    check('mean of the two cases 1 - eps^2', np.isclose((1 + EPS) * (1 - EPS), 1 - EPS ** 2))
    s = [put([2] * 5 + [3], k) for k in range(6)]; F = [sum(s[k][c] for k in range(5)) for c in range(3)]; S = np.eye(96) + 4 * dot(F, s[5])
    check('the relation of the total spin to the surroundings commutes with all exchanges of the five spins', all(np.allclose(S @ dot(s[a], s[b]), dot(s[a], s[b]) @ S) for a, b in itertools.combinations(range(5), 2)))
    C = np.roll(np.eye(3), 1, 0)
    def K_(q, stay=0.): x = q / 2 + .5j * math.sqrt(2 - 2 * stay ** 2 - q * q); return np.linalg.eigvalsh((np.eye(3) * (1 - stay) - x * C - np.conj(x) * C.T) / 2)
    k = np.sort(K_(1 - EPS)); check('zero diagonal, unit rows, real part (1 - eps)/2: m_mu/m_e = 213.18', round((k[1] / k[0]) ** 2, 2) == 213.18 and np.isclose(k[0], EPS / 2))
    check('no mass of the electron if the direct term is smaller by eps as well', min(abs(K_(1 - EPS, EPS))) < 1e-12)
    check('sum of the squares of the masses 2.010 for 1 - eps and 1.920 for 1 + eps', [round((K_(1 - x) ** 4).sum(), 3) for x in (EPS, -EPS)] == [2.010, 1.920])
    check('K_e is T/8 divided by 1/R, and of 1/2R the exchange has 1 - eps', np.isclose(k[0], 1 / 16 / PI) and np.isclose((.5 - 1 / 16 / PI) / .5, 1 - EPS))


def electron_and_vacuum():
    """the electron reaches no closed state by itself, it closes with a spin of the vacuum with the amplitude 1/2, and what the surroundings read"""
    print('-- the electron closes with the vacuum')
    sp = lambda n: (lambda m, U: [(U + U.T) / 2, (U - U.T) / 2j, np.diag(m)])(np.arange(n) * -1. + (n - 1) / 2, np.diag(np.sqrt(np.arange(1, n) * (n - np.arange(1, n))), 1))
    put = lambda sizes, k: [functools.reduce(np.kron, [c if i == k else np.eye(x) for i, x in enumerate(sizes)]) for c in sp(sizes[k])]
    dot = lambda a, b: sum(x @ y for x, y in zip(a, b)).real
    def tools(sizes):
        s = [put(sizes, k) for k in range(len(sizes))]; al = lambda part: [sum(s[i][c] for i in part) for c in range(3)]
        def st(*cond): M = sum((dot(al(p), al(p)) - v * np.eye(len(s[0][0]))) @ (dot(al(p), al(p)) - v * np.eye(len(s[0][0]))) * 10 ** k for k, (p, v) in enumerate(cond)); e, w = np.linalg.eigh(M); return w[:, e < 1e-7]
        return s, al, st
    g = np.random.default_rng(5); s, al, st = tools([2] * 6 + [2]); three = al((2, 3, 4)); el, cl = st((range(6), 0), ((1, 2, 3, 4), 2), ((2, 3, 4), 3.75)), st(((0, 1), 0), ((2, 3, 4, 5), 0))
    ops = [dot(s[0], s[1]), dot(s[0], three), dot(s[1], three), dot(s[5], three), dot(s[0], s[6]), dot(s[1], s[6]), dot(three, s[6]), dot(s[5], s[6]), dot(s[1], s[5])]; most = 0
    for _ in range(30):
        v = el
        for _ in range(g.integers(1, 8)): v = sum(x * o for x, o in zip(g.normal(size=len(ops)), ops)) @ v; v = v / np.linalg.norm(v)
        most = max(most, abs(cl.T @ v).max())
    check('no closed state is reached from the electron while the three spins are equivalent, in any order and with the surroundings', most < 1e-10 and cl.shape[1] == 4 and el.shape[1] == 2, f'{most:.0e}')
    s, al, st = tools([2] * 8); F = al(range(5)); one = np.eye(256); beg = st((range(5), .75), ((1, 2, 3, 4), 2), ((6, 7), 0), (range(6), 0)); fin = one / 4 @ beg - dot(F, s[6]) @ beg
    check('with a spin of the vacuum: amplitude 1/2 in all three families, and all spins are in singlets', beg.shape[1] == 3 and np.allclose(fin.T @ fin, np.eye(3) / 4) and np.allclose(dot(al((7, 5)), al((7, 5))) @ fin, 0) and all(np.allclose(4 * fin.T @ dot(s[a], s[b]) @ fin, beg.T @ dot(s[a], s[b]) @ beg) for a, b in itertools.combinations(range(5), 2)))
    ok = True
    for n in (2, 3, 4, 5):
        s, al, st = tools([2, 2, 2, 2, n]); beg = st(((0, 1), 0), ((2, 3), 0)); fin = beg / 2 - 2 * dot(s[0], s[2]) @ beg; read = (np.eye(16 * n) + 4 * dot(s[0], s[4])) / n
        ok &= np.allclose(fin.T @ read @ fin, np.eye(n) / n) and np.isclose(np.trace(fin.T @ read @ beg) / n, .5 / n)
    check('in a singlet the reading has the mean 1/n in every state of the surroundings, and one chirality has 1/2n', ok)
    s, al, st = tools([2] * 5 + [3]); F = al(range(5)); fam = st((range(5), .75), ((1, 2, 3, 4), 2)); S = (np.eye(96) + 4 * dot(F, s[5])) / 3; Q = np.eye(96) / 4 - dot(s[0], s[1])
    check('after a singlet of f and b the three others have total spin 1/2 and keep the relation', np.allclose(dot(al((2, 3, 4)), al((2, 3, 4))) @ Q @ fam, .75 * Q @ fam) and np.allclose(fam.T @ S @ Q @ S @ fam, fam.T @ Q @ fam))
    m0 = 1.22089e19 / 3 * (4 * math.sqrt(PI) / 3) ** -45 / 16 / PI * 1e3 * (1 - EPS ** 2) ** 2
    check('m_e = m_0 eps^2/4 = 0.4969 MeV; 314 MeV if both chiralities are read together', round(m0 * EPS ** 2 / 4, 4) == .4969 and round(m0 / 4) == 314, f'{m0 * EPS ** 2 / 4:.4f} {m0 / 4:.1f}')


if __name__ == '__main__':
    spins()
    neutrinos()
    masses()
    second_round()
    no_information()
    chapter()
    partners()
    one_end()
    unstable()
    labels()
    one_sign()
    size_of_neutrinos()
    beside_a_pair()
    two_transitions()
    permanent_vacuum()
    couples_and_sign()
    end_of_partner()
    sites_exchanged()
    divided_pair()
    what_an_exchange_changes()
    electron_and_vacuum()
    print(f'\n{done[0]} of {done[1]}')
