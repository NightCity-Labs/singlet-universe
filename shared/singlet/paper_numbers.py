"""Every number and formula of singlet.tex, computed twice where possible: from the closed formulas, and from the 2N spins themselves
without using any theorem (N up to 8). Each line is asserted. Run: python3 paper_numbers.py (about 20 seconds)."""
import itertools as it
import math
from fractions import Fraction as Fr
from math import comb, factorial

import numpy as np

from spins import act, entropy, haar, mult, ok, rng, singlets, swap, unit, weights, weights_inf

PHI = {}

print('Secs. II and V: the state')
for N in (2, 4, 6, 8):
    M = singlets(N); d = M.shape[1]; assert d == mult(N, 0) == comb(N, N // 2) // (N // 2 + 1)
    PHI[N] = M @ M.T / math.sqrt(d)
    R = [M.T @ M.reshape((2,) * N + (d,)).swapaxes(a, a + 1).reshape(2**N, d) for a in range(N - 1)]   # neighbour swaps on the singlets
    w = np.linalg.eigvalsh(sum(np.kron(r, r) for r in R))
    inv, alt = int(sum(abs(w - (N - 1)) < 1e-8)), int(sum(abs(w + (N - 1)) < 1e-8))
    print(f'  N={N}: d={d}, invariant vectors {inv}, alternating vectors {alt}'); assert inv == 1 and alt == (N == 4)
    one = int(sum(abs(np.linalg.eigvalsh(sum(R)) - (N - 1)) < 1e-8)); assert one == 0                    # a single species has none
    F = PHI[N]; Pa = F.reshape((2,) * (2 * N)).swapaxes(0, 1).reshape(2**N, -1); Pb = F.reshape((2,) * (2 * N)).swapaxes(N, N + 1).reshape(2**N, -1)
    ok('Eq. (exchange), P^A Phi = P^B Phi', Pa, Pb)
    ss = (np.sum(F * Pa) - .5) / 2; ok('Eq. (corr), <s_a.s_b> = -3/4(N-1)', ss, -.75 / (N - 1))
    # <(s.s)_A (s.s)_B> from (P-1/2)/2 on both species
    both = (np.sum(F * Pa.reshape((2,) * (2 * N)).swapaxes(N, N + 1).reshape(2**N, -1)) - np.sum(F * Pa) + .25) / 4
    ok('Eq. (nematic), 3(N+1)/16(N-1)', both, 3 * (N + 1) / (16 * (N - 1)))
    x = rng.normal(size=4); x /= np.linalg.norm(x)
    g = np.array([[x[0] + 1j * x[3], x[2] + 1j * x[1]], [-x[2] + 1j * x[1], x[0] - 1j * x[3]]]) @ np.array([[0, 1], [-1, 0]]) / math.sqrt(2)  # g applied to the singlet
    G = np.array([[1]])
    for _ in range(N): G = np.kron(G, g)
    ok('Eq. (integral), <g...g|Phi> = (d/2^N)^(1/2)', np.sum(G.conj() * F), math.sqrt(d / 2**N))
for m in (3, 4):                                                                                          # more than two species
    ch = [(1, 2), (6, 0), (3, 2), (8, -1), (6, 0)]                                                         # S_4 on the singlets of four spins
    print(f'  {m} species: invariant vectors at N=2: {(1 + (-1)**m) // 2}, at N=4: {sum(n * c**m for n, c in ch) // 24}')
for N in range(2, 22, 2):                                                                                 # norm of (a+.a+)^(N/2)|0>, Eq. (boson)
    n, s = N // 2, 0
    for m in it.product(range(n + 1), repeat=3):
        if sum(m) <= n:
            q = m + (n - sum(m),); c = factorial(n) // math.prod(map(factorial, q)); s += c * c * math.prod(factorial(2 * y) for y in q)
    assert s * mult(N, 0) == 2**N * factorial(N)
print('  ok  Eq. (boson), norm for N up to 20')

print('Secs. III and V: reduced density matrices')
for N in (4, 6, 8):
    for k in (1, 2, 3):
        T = PHI[N].reshape(2**k, 2**(N - k), 2**k, 2**(N - k)).transpose(0, 2, 1, 3).reshape(4**k, -1)
        w = np.linalg.eigvalsh(T @ T.T); w = np.sort(w[w > 1e-11]); p = weights(N, k); assert sum(p.values()) == 1
        ok(f'Eq. (rhok), spectrum, N={N}, k={k}', w, sorted(float(x) / (tj + 1)**2 for tj, x in p.items() if x for _ in range((tj + 1)**2)))
for N in range(4, 80, 2):
    for k in range(1, N):
        p = weights(N, k)
        assert sum(x * (tj + 1)**2 for tj, x in p.items()) == 1 + Fr(3 * k * (N - k), N - 1)               # Eq. (meanj)
    assert weights(N, 2)[0] == Fr(N + 2, 4 * (N - 1)) and weights(N, 3)[1] == Fr(N + 2, 2 * (N - 1))
print('  ok  Eq. (meanj) (App. C) and the entries k=2, 3 of Table I, N up to 78')
for k in (1, 2, 3, 4):
    f = lambda p: ', '.join(f'j={tj}/2: {x}' for tj, x in p.items())
    print(f'  k={k}: N=6  [{f(weights(6, k))}] S={entropy(weights(6, k)):.3f};  N->inf [{f(weights_inf(k))}] S={entropy(weights_inf(k)):.3f}')
dist = lambda N, k: .5 * sum(abs(float(x - weights_inf(k)[tj])) for tj, x in weights(N, k).items())
mad = 2 * 1.5**1.5 * math.exp(-1.5) / math.gamma(1.5) * 2                                                  # mean |x^2 - 3| of a Maxwell distribution
print(f'  distance to the limit, N/k times: ' + ', '.join(f'{dist(N, k) * N / k:.4f} (k={k}, N={N})' for k, N in ((2, 2000), (10, 4000), (40, 4000), (60, 12000))) + f'; limit {mad / 4:.4f}')
c = 1.5 - 1.5 * math.log(2) + .5 * math.log(math.pi)
print(f'  S_k - (3/2) ln k: ' + ', '.join(f'{entropy(weights_inf(k)) - 1.5 * math.log(k):.4f} (k={k})' for k in (10, 100, 1000)) + f'; constant {c:.4f}')
kk, NN = 300, 900
print(f'  S_k at k={kk}, N={NN}: {entropy(weights(NN, kk)):.4f}, Eq. (entropy) {1.5 * math.log(kk * (NN - kk) / NN) + c:.4f}')

print("Sec. IV: Born's rule, three pairs with random i, f, U")
P12, P23, I8 = swap(3, 0, 1), swap(3, 1, 2), np.eye(8)
S = P12 + P23 + swap(3, 0, 2); half = I8 - S @ S / 9                                                      # projector on spin 1/2: the three swaps add to 0 there, to 3 on 3/2
cc, oo = half @ (I8 - P12) / 2, half @ (I8 + P12) / 2; oc = 2 / math.sqrt(3) * oo @ P23 @ cc
lift = lambda X: X[0, 0] * cc + X[1, 1] * oo + X[1, 0] * oc + X[0, 1] * oc.T                              # 2 x 2 matrix on the multiplicity space
for N in (4, 6):
    F = PHI[N].astype(complex); i, f, U = unit(2), unit(2), haar(2); q = abs(f.conj() @ U @ i)**2
    QA, QB = lift(U.conj().T @ np.outer(f, f.conj()) @ U), lift(np.outer(i.conj(), i)); pi = float(weights(N, 3)[1]) / 2
    blocks = list(it.permutations(range(N), 3))
    ok(f'Theorem 4, Eq. (start) for i and f, N={N}, over all {len(blocks)} ordered blocks', sum(act(F, N, t, QA, QB) for t in blocks) / len(blocks), pi * q * F)
    ok(f'Theorem 4, Eq. (start) for i, N={N}', sum(act(F, N, t, I8, QB) for t in blocks) / len(blocks), pi * F)
    print(f'      for one block alone it is no eigenvalue equation: residual {np.linalg.norm(act(F, N, (0, 1, 2), QA, QB) - pi * q * F):.3f}')
QA6, QB6 = QA, QB
Fc = F.astype(complex); bl = ((0, 1, 2), (3, 4, 5)); X1, X2 = (act(Fc, 6, t, I8, QB) for t in bl); X12 = act(X1, 6, bl[1], I8, QB); parts = {2: X12, 1: X1 + X2 - 2 * X12}
for n, G in parts.items():                                                                                 # components of Phi in which n of the two blocks start in i
    nfi = sum(act(G, 6, t, QA, QB) for t in bl); ok(f'Eq. (variance), component with {n} of two blocks starting in i', np.linalg.norm(nfi / n - q * G)**2, q * (1 - q) / n * np.linalg.norm(G)**2)
ok('mean number of blocks that start in i, L p_j/m_j', np.vdot(F, X1 + X2).real, 2 * pi)
ok('two blocks of three in N=6 have the same total spin', act(act(Fc, 6, bl[0], half, I8), 6, bl[1], I8 - half, I8), 0 * F)
QA2, QB2, U2 = [], [], haar(2); i2, f2 = unit(2), unit(2)                                                  # different questions to the two groups
A2, B2 = lift(U2.conj().T @ np.outer(f2, f2.conj()) @ U2), lift(np.outer(i2.conj(), i2)); q2 = abs(f2.conj() @ U2 @ i2)**2
both = np.vdot(F, act(act(F, 6, (0, 1, 2), QA, QB), 6, (3, 4, 5), A2, B2)).real; starts = np.vdot(F, act(act(F, 6, (0, 1, 2), I8, QB), 6, (3, 4, 5), I8, B2)).real
ok('Sec. IV D, two disjoint blocks independent given the initial states', both / starts, q * q2)
assert all(2 * weights(N, 3)[1] / 2 > Fr(1, 2) for N in range(4, 200, 2)); print('  ok  weight of j=1/2 in three pairs above 1/2 for every N')
s12 = np.array([1, 0]); m23 = np.array([[.5, math.sqrt(3) / 2], [math.sqrt(3) / 2, -.5]])                 # P_23 on (singlet 12, triplet 12)
for Jt in (.3, 1.1, math.pi, 5.):
    ev = math.cos(Jt / 2) * np.eye(2) - 1j * math.sin(Jt / 2) * m23; assert abs(abs(s12 @ ev @ s12)**2 - (1 - .75 * math.sin(Jt / 2)**2)) < 1e-12
print('  ok  Eq. (osc), exchange oscillation, minimum 1/4 at Jt = pi')
a1, a2 = lift(np.diag([1., 0])), lift((np.eye(2) - m23) / 2); same = lambda a, b: np.vdot(PHI[6], act(PHI[6], 6, (0, 1, 2), a, b) + act(PHI[6], 6, (0, 1, 2), half - a, half - b)) / float(weights(6, 3)[1])
print(f'  agreement of A and B about singlets: same two spins {same(a1, a1):.4f}, different {same(a1, a2):.4f}')

for _ in range(3):                                                                                        # Phi is an eigenstate for every invariant Q on two pairs, commuting or not
    c = rng.normal(size=4); X2 = swap(2, 0, 1); parts = ((np.eye(4), np.eye(4)), (X2, np.eye(4)), (np.eye(4), X2), (X2, X2)); G6 = PHI[6]
    v = sum(x * act(G6, 6, t, a, b) for t in it.permutations(range(6), 2) for x, (a, b) in zip(c, parts)) / 30; ok('Theorem 4, random invariant operator on two pairs', v, np.sum(G6 * v) * G6)

print('Sec. IV A and C: the stationary evolution, and joint frequencies of two blocks')
N = 6; J = np.triu(rng.normal(size=(N, N)), 1); F = PHI[N]; sw = lambda G, a, b: G.reshape((2,) * (2 * N)).swapaxes(a, b).reshape(2**N, 2**N)
ok('Eq. (HAB), H annihilates Phi for random couplings', sum(J[a, b] * (sw(F, a, b) - sw(F, N + a, N + b)) for a, b in it.combinations(range(N), 2)) / 2, 0 * F)
joint = np.vdot(F, act(act(F.astype(complex), 6, (0, 1, 2), QA6, QB6), 6, (3, 4, 5), A2, B2)).real
full = sum(act(act(F.astype(complex), 6, o[:3], QA6, QB6), 6, o[3:], A2, B2) for o in it.permutations(range(N))) / 720
ok('joint frequency of outcomes in two blocks, all 720 orders', full, joint * F); ok('   and it is the product given the initial states', joint / starts, q * q2)
for k in (2, 3, 4):
    N = 200000; e = max(abs((float(x / weights_inf(k)[tj]) - 1) * 2 * N - (3 * k + 1 - (tj + 1)**2)) for tj, x in weights(N, k).items()); assert e < 1e-3
    print(f'  ok  Eq. (correction), k={k}; distance to the limit times N: {sum(float(x) * abs(3 * k + 1 - (tj + 1)**2) for tj, x in weights_inf(k).items()) / 4:.4f}')

print("Sec. IV B: Theorem 3 in random symmetric states, and the example of six spins")
for N in (3, 4, 5):
    F = 0
    for _ in range(3):
        ms = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(N)]
        for o in it.permutations(range(N)):
            X = np.array([[1]])
            for x in o: X = np.kron(X, ms[x])
            F = F + X
    F = F / np.linalg.norm(F); i, f, U = unit(2), unit(2), haar(2); T = abs(f.conj() @ U @ i)**2
    QA, QB = lift(U.conj().T @ np.outer(f, f.conj()) @ U), lift(np.outer(i.conj(), i))
    for name, blocks in (('all blocks', list(it.permutations(range(N), 3))), ('the orders of one block', list(it.permutations(range(3))))):
        ok(f'Theorem 3, symmetric state of {N} pairs, mean over {name}', sum(act(F, N, t, QA, QB) - T * act(F, N, t, I8, QB) for t in blocks) / len(blocks), 0 * F)
sing = lambda a, b: (PHI[6] - PHI[6].reshape((2,) * 12).swapaxes(a, b).reshape(64, 64)) / 2
ok('fraction of singlets among the 15 pairs of six spins is 2/5', sum(sing(a, b) for a, b in it.combinations(range(6), 2)) / 15, .4 * PHI[6])
st = np.array([[0, 1], [-1, 0]]) / math.sqrt(2)                                                           # fraction of the pairs in the state |s>, Sec. VI
for N in (2, 4, 6):
    G = PHI[N].reshape((2,) * (2 * N)); tot = 0
    for a in range(N): tot = tot + np.moveaxis(np.tensordot(st, np.tensordot(st, G, axes=([0, 1], [a, N + a])), axes=0), [0, 1], [a, N + a])
    mean = np.sum(G * tot) / N; ok(f'pairs in |s>, N={N}: mean 1/4, variance (N+4)/16N', (mean, np.sum(tot * tot) / N**2 - mean**2), (.25, (N + 4) / (16 * N)))

S12, S34, S56 = [(lambda G, a=a, b=b: (G - G.reshape((2,) * 12).swapaxes(a, b).reshape(64, 64)) / 2) for a, b in ((0, 1), (2, 3), (4, 5))]
G0 = PHI[6]; e1 = sum(np.sum(G0 * S(G0)) for S in (S12, S34, S56)); e2 = np.sum(G0 * S12(S34(G0))) + np.sum(G0 * S12(S56(G0))) + np.sum(G0 * S34(S56(G0))); e3 = np.sum(G0 * S12(S34(S56(G0))))
ok('six spins in one division: weights of 0, 1, 2, 3 singlets', (1 - e1 + e2 - e3, e1 - 2 * e2 + 3 * e3, e2 - 3 * e3, e3), (.2, .6, 0, .2))
for _ in range(2):                                                                                         # Q invariant under the rotations of A only, arbitrary on B
    XB = rng.normal(size=(4, 4)); v = sum(act(G0, 6, t, a, XB @ b) for t in it.permutations(range(6), 2) for a, b in ((np.eye(4), np.eye(4)), (.7 * swap(2, 0, 1), np.eye(4)))) / 30
    ok('Theorem 4, outcome invariant under the rotations of one species', v, np.sum(G0 * v) * G0)
m1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); m1 /= np.linalg.norm(m1); F = np.array([[1]])
for _ in range(5): F = np.kron(F, m1)
bs = list(it.permutations(range(5), 3)); Qi = sum(act(F, 5, t, I8, QB) for t in bs) / 60; mi = np.vdot(F, Qi).real
ok('Theorem 3 in the product of 5 copies of a pair state', sum(act(F, 5, t, QA, QB) for t in bs) / 60, T * Qi); print(f'      where the frequency of i is {mi:.3f} with the standard deviation {math.sqrt(np.linalg.norm(Qi)**2 - mi**2):.3f}')
def dim(lam):                                                                                              # hook lengths
    lam = [x for x in lam if x]; col = [sum(1 for y in lam if y > c) for c in range(lam[0])] if lam else []
    return factorial(sum(lam)) // math.prod(lam[a] - c + col[c] - a - 1 for a in range(len(lam)) for c in range(lam[a]))
for D0 in range(2, 8):
    for n in range(2, 9):
        rect = [n] * D0; rest = rect[:]; rest[-1] -= 2; rest[-2] -= 1
        w = Fr(2 * dim(rest), dim(rect)) if min(rest) >= 0 else Fr(0); assert w == Fr(2 * (n * n - 1) * (D0 * D0 - 1), 3 * (n * D0 - 1) * (n * D0 - 2)) and w > Fr(1, 2)
print('  ok  Theorem 5 for D levels: weight of the mixed representation of three pairs above 1/2 for N = nD >= 2D')

print('Sec. IV E: clock; Sec. VI: SU(3)')
r, D0 = 4, 3; UT = [haar(D0) for _ in range(r)]; W = np.zeros((r * D0,) * 2, complex)
for t in range(r): W[t * D0:(t + 1) * D0, t * D0:(t + 1) * D0] = UT[t]
C = haar(r); X = W @ np.kron(C, np.eye(D0)) @ W.conj().T; i, f = unit(D0), unit(D0)
psi0 = unit(D0); hist = np.concatenate([UT[t] @ psi0 for t in range(r)]) / math.sqrt(r)
ok('Eq. (history), one reading of the clock', [abs(np.kron(np.eye(r)[t], f.conj()) @ hist)**2 for t in range(r)], [abs(f.conj() @ UT[t] @ psi0)**2 / r for t in range(r)])
ok('Eq. (clock), two readings', [abs(np.kron(np.eye(r)[t], f.conj()) @ X @ np.kron(np.eye(r)[s], i))**2 for t in range(r) for s in range(r)],
   [abs(C[t, s] * (f.conj() @ UT[t] @ UT[s].conj().T @ i))**2 for t in range(r) for s in range(r)])
for N in (3, 6):                                                                                          # singlets of N three-level systems: common kernel of the generators E_ij
    K = np.zeros((3**N,) * 2)
    for a, b in ((0, 1), (1, 2)):
        E3 = np.zeros((3, 3)); E3[a, b] = 1; G = sum(np.kron(np.kron(np.eye(3**n), E3), np.eye(3**(N - 1 - n))) for n in range(N)); K += G.T @ G + G @ G.T
    w, v = np.linalg.eigh(K); M = v[:, w < 1e-8]; d = M.shape[1]
    R = [M.T @ M.reshape((3,) * N + (d,)).swapaxes(a, a + 1).reshape(3**N, d) for a in range(N - 1)]
    inv = int(sum(abs(np.linalg.eigvalsh(sum(np.kron(q, q) for q in R)) - (N - 1)) < 1e-8)); print(f'  SU(3), N={N}: d={d}, invariant vectors {inv}'); assert inv == 1

print("Fig. 2")
N = 300; m = N // 3; n = m * float(weights(N, 3)[1]) / 2
print(f'  N={N}: {m} blocks of three, {n:.1f} start in the singlet of spins 1 and 2')
