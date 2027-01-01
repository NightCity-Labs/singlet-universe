"""Every number and algebraic step of the chapter 2: python3 chapter_check.py (about half a minute). The closed formulas are
checked by shared/singlet/paper_numbers.py and the general statements by shared/universe_without_properties/checks.py. Both run first."""
import itertools as it, math, os, runpy, sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); UP = os.path.join(HERE, '..', '..', 'shared'); SRC = os.path.join(UP, 'singlet'); sys.path.insert(0, SRC)
import subprocess
whole = subprocess.run([sys.executable, '-B', os.path.join(UP, 'universe_without_properties', 'checks.py')], capture_output=True, text=True, check=True)
print('universe without properties:', whole.stdout.strip().splitlines()[-1])
runpy.run_path(os.path.join(SRC, 'paper_numbers.py'))
from spins import act, entropy, invariant_state, mult, ok, singlets, swap, weights, weights_inf

print('Chapter 2, what is new in it'); rng = np.random.default_rng(5)
N = 6; M = singlets(N); v = M @ rng.normal(size=M.shape[1]); v /= np.linalg.norm(v)                         # any singlet, pairs not equivalent
c = np.array([[0 if a == b else -4 / 3 * (v @ (swap(N, a, b) - np.eye(2**N) / 2) @ v) / 2 for b in range(N)] for a in range(N)])
ok('Eq. (sumrule), a random singlet of six spins', c.sum(1), np.ones(N))
for k in (1, 2, 3):
    J2 = .75 * k + 2 * sum(v @ (swap(N, a, b) - np.eye(2**N) / 2) @ v / 2 for a, b in it.combinations(range(k), 2)); ok(f'Eq. (entries), {k} of six spins', 4 * J2 + 1, 1 + 3 * c[:k, k:].sum())
for n in (4, 10, 50): assert all(sum(x * (t + 1)**2 for t, x in weights(n, k).items()) == 1 + Fr(3 * k * (n - k), n - 1) for k in range(1, n))
print('  ok  Eq. (entries) for k pairs in Phi')

s = np.array([0, 1, -1, 0]) / math.sqrt(2); one = np.kron(s, s)                                              # four pairs
two = np.zeros(16); T = [np.array([1, 0, 0, 0.]), np.array([0, 1, 1, 0]) / math.sqrt(2), np.array([0, 0, 0, 1.])]
two = (np.kron(T[0], T[2]) - np.kron(T[1], T[1]) + np.kron(T[2], T[0])) / math.sqrt(3); B = np.array([one, two]); P = {ab: swap(4, *ab) for ab in it.combinations(range(4), 2)}
ok('Eq. (four)', (np.outer(one, one) + np.outer(two, two)) / math.sqrt(2), invariant_state(4))
m = [B @ P[ab] @ B.T for ab in ((0, 1), (1, 2), (2, 3))]; sg = np.sign(m[1][0, 1]); D = np.diag([1, sg]); m = [D @ x @ D for x in m]
ok('Eq. (foursw)', m, [np.diag([-1, 1.]), [[.5, math.sqrt(3) / 2], [math.sqrt(3) / 2, -.5]], np.diag([-1, 1.])])
w = np.linalg.eigvalsh(sum(np.kron(x, x) for x in m)); ok('one invariant vector', [w[-1], w[-2] < 3 - 1e-6], [3, True])
for name, x in (('1', one), ('2', two)): ok(f'state {name}: singlets among the six subsets', [sum((1 - x @ q @ x) / 2 for q in P.values()) / 6], [.5])
ok('state 1, spins 2 and 3 in a singlet', (1 - one @ P[1, 2] @ one) / 2, .25); assert weights(4, 2) == {0: Fr(1, 2), 2: Fr(1, 2)}

T = Fr(1, 4)                                                                                                # Table of sizes
for n, row in ((4, (1, Fr(1, 2), Fr(1, 8))), (6, (Fr(4, 5), Fr(2, 5), Fr(1, 10))), (10, (Fr(2, 3), Fr(1, 3), Fr(1, 12)))):
    p = weights(n, 3)[1]; assert (p, p / 2, p / 2 * T) == row; print(f'  ok  N={n}: p, q_i, q_fi =', *map(str, row))
assert weights_inf(3)[1] == Fr(1, 2)
F = invariant_state(4).astype(complex); S12 = (np.eye(8) - swap(3, 0, 1)) / 2; tot = sum(swap(3, a, b) for a, b in it.combinations(range(3), 2)); half = np.eye(8) - tot @ tot / 9
P23 = swap(3, 1, 2); U = (np.eye(8) + P23) / 2 * np.exp(-1j * math.pi / 4) + (np.eye(8) - P23) / 2 * np.exp(3j * math.pi / 4); Qi = half @ S12; Qf = U.conj().T @ Qi @ U
bl = list(it.permutations(range(4), 3)); ok('four pairs, 24 blocks: 12 start in i', sum(act(F, 4, t, np.eye(8), Qi) for t in bl), 12 * F); ok('   and 3 also end in i', sum(act(F, 4, t, Qf, Qi) for t in bl), 3 * F)
print(f'  one partition of 300 pairs: {100 * float(weights(300, 3)[1]) / 2:.2f} start in i; of 25, {25 / 4} end in i, deviation {math.sqrt(25 * 3 / 16):.3f}')
S1, S2 = entropy(weights_inf(1)), entropy(weights_inf(2)); print(f'  entropy of one pair {S1:.4f}, of two {S2:.4f}, twice one {2 * S1:.4f}, difference {2 * S1 - S2:.4f}')
ok('two independent pairs: equal total spins', .25**2 + .75**2, 5 / 8); 
from scipy.integrate import quad                                                                       # M pairs in |g0>: the next pair has equal outcomes with the probability 1/(M+2)
for M in (0, 1, 2, 7, 40):
    f = lambda h: quad(lambda x: np.sin(x)**2 * np.cos(x)**(2 * M) * h(x), 0, np.pi, limit=400, points=[.3, np.pi - .3])[0]
    ok(f'M={M}: mean sin^2 and equal outcomes', [f(lambda x: np.sin(x)**2) / f(lambda x: 1), f(lambda x: (1 - np.cos(2 * x)) / 3) / f(lambda x: 1)], [3 / (2 * M + 4), 1 / (M + 2)])
def phi_(N):                                                                                           # Proposition 2: partners recorded in Phi leave the other pairs in Phi
    S = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
    T = [sum(np.kron(np.kron(np.eye(2**a), m), np.eye(2**(N - a - 1))) for a in range(N)) for m in S]
    e, v = np.linalg.eigh(sum(t @ t for t in T).real); m = v[:, e < 1e-6]; return m @ m.T / np.sqrt(m.shape[1])
cat = lambda n: math.comb(n, n // 2) - (math.comb(n, n // 2 - 1) if n else 0); s_ = np.array([0, 1, -1, 0]) / np.sqrt(2)
for N in (4, 6, 8):
    for q in range(1, N // 2):
        X = np.eye(2**(N - 2 * q)); v = np.ones(1)
        for _ in range(q): X = np.kron(np.outer(s_, s_), X); v = np.kron(v, s_)
        st = X @ phi_(N); ok(f'N={N}, {q} couples: frequency and state', [np.sum(st**2), np.sum(st * np.kron(np.outer(v, v), phi_(N - 2 * q))) / np.sqrt(np.sum(st**2))], [cat(N - 2 * q) / cat(N), 1])
    f = (N + 2) / 4 / (N - 1); ok('  mean correlation after a test', f - (1 - f) / 3, 1 / (N - 1))
# Eq. (rfraction): pairs with the weights (1 + r)/2 and (1 - r)/2
def su2():
    q = rng.normal(size=4); q /= np.linalg.norm(q); return np.array([[q[0] + 1j * q[3], q[2] + 1j * q[1]], [-q[2] + 1j * q[1], q[0] - 1j * q[3]]])
pair = (np.eye(4) - swap(2, 0, 1)) / 2
for r in (0, .2, .5, 1):
    x = np.array([[0, math.sqrt((1 + r) / 2)], [-math.sqrt((1 - r) / 2), 0]]); got = []
    for _ in range(3): y = su2() @ x @ su2().T; one_ = y @ y.conj().T; got.append(np.trace(np.kron(one_, one_) @ pair).real)
    ok(f'r={r}: two A spins of different pairs in a singlet, the same in all names', got, [(1 - r * r) / 4] * 3)
z = (lambda a: a / np.linalg.norm(a))(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))); u_, w_, v_ = np.linalg.svd(z)
ok('a pair and its complex conjugate have the same weights', w_, np.linalg.svd(z.conj())[1])
# Eq. (count) and Eq. (jfraction): the fraction of singlets in a state of N spins with total spin j
frac = lambda N, j: .25 - (j * (j + 1) - .75 * N) / (N * (N - 1))
for N in (4, 6, 8):
    tot = sum((np.eye(2**N) - swap(N, a, b)) / 2 for a, b in it.combinations(range(N), 2)) / (N * (N - 1) / 2)
    ev = np.linalg.eigvalsh(tot); val = np.array([frac(N, j) for j in range(N // 2 + 1)]); near = np.abs(ev[:, None] - val).argmin(1)
    ok(f'N={N}: the fraction has one value for each total spin', np.append(ev, len(set(near))), np.append(val[near], N // 2 + 1))
    ok('   and (N+2)/4(N-1) for total spin zero', frac(N, 0), (N + 2) / 4 / (N - 1))
assert abs(frac(10**7, .15 * 10**7) - (1 - .09) / 4) < 1e-7
print(f'  300 pairs {frac(300, 0):.6f}, 302 pairs {frac(302, 0):.6f}, r = 0.2 {(1 - .04) / 4}'); assert (f'{frac(300, 0):.6f}', f'{frac(302, 0):.6f}') == ('0.252508', '0.252492')
# Theorem 5: three disjoint blocks of two pairs after an operation on the first
Q2 = np.einsum('aceg,bf,dh->abcdefgh', pair.reshape(2, 2, 2, 2), np.eye(2), np.eye(2)).reshape(16, 16) - np.eye(16) / 4
X = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16)); L, good, spread, norm = 3, True, 0, 0
for _ in range(200):
    v = (lambda y: np.kron(y, y))((su2() @ s_.reshape(2, 2)).reshape(4)); a = X @ v
    T = np.einsum('i,j,k->ijk', a, v, v); D = (np.einsum('li,ijk->ljk', Q2, T) + np.einsum('lj,ijk->ilk', Q2, T) + np.einsum('lk,ijk->ijl', Q2, T)) / L
    w = np.vdot(a, a).real; good &= np.isclose(np.vdot(D, D).real, (w * (L - 1) * 3 / 16 + np.vdot(Q2 @ a, Q2 @ a).real) / L**2); spread += np.vdot(D, D).real; norm += w
ok('Theorem 5: blocks without the operation give q(1-q) each, no terms between two blocks', good, True); print(f'  spread {spread / norm:.4f}, q(1-q)/L = {3 / 16 / L:.4f}')
# Sec. "The names of the pairs": N pairs with total spin zero of each species have d^2 states if the pairs can be told apart, and one if all outcomes treat them alike
def invariants(N):
    tot = 0
    for p in it.permutations(range(N)):
        seen, poly = set(), {0: 1}
        for i in range(N):
            l = 0
            while i not in seen: seen.add(i); i = p[i]; l += 1
            if l:
                q = {}
                for k, a in poly.items(): q[k + l] = q.get(k + l, 0) + a; q[k - l] = q.get(k - l, 0) + a
                poly = q
        tot += (poly.get(0, 0) - poly.get(2, 0))**2
    return tot / math.factorial(N)
for N in (2, 4, 6): ok(f'N={N}: d^2 = {mult(N, 0)**2} states with names, one without', [mult(N, 0)**2, invariants(N)], [{2: 1, 4: 4, 6: 25}[N], 1])
print('chapter 2: all statements hold')
