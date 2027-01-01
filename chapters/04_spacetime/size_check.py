"""Checks of the subsection of chapter 4 on the size of a subsystem, the frequencies of the sizes and Propositions 1 and 2: python3 size_check.py (some seconds)."""
import itertools
import math
from functools import reduce

import numpy as np

rng, bad = np.random.default_rng(11), 0
kron = lambda *a: reduce(np.kron, a)


def ok(name, a, b=True):
    global bad
    good = np.allclose(a, b, atol=1e-9); bad += not good; print(('ok   ' if good else 'FAIL ') + name)


def symmetric(d, M):
    """The symmetric states of M systems with d states, and how many systems are in each state."""
    occ, cols = [o for o in itertools.product(range(M + 1), repeat=d) if sum(o) == M], []
    for o in occ:
        v = np.zeros(d**M)
        for p in set(itertools.permutations(sum(([i] * n for i, n in enumerate(o)), []))): v[sum(x * d**(M - 1 - j) for j, x in enumerate(p))] = 1
        cols.append(v / np.linalg.norm(v))
    return np.array(cols).T, occ


def on_all(m, d, M): return sum(kron(*[m if j == a else np.eye(d) for j in range(M)]) for a in range(M))


def span(gens, n):
    """Dimension of the algebra that the matrices generate."""
    basis, new = [np.eye(n).ravel() / math.sqrt(n)], [np.eye(n)]
    while new:
        more = []
        for a, g in itertools.product(new, gens):
            x = (a @ g).ravel()
            for _ in range(2): x = x - np.array(basis).T @ (np.array(basis) @ x)
            if np.linalg.norm(x) > 1e-9: basis.append(x / np.linalg.norm(x)); more.append(basis[-1].reshape(n, n))
        new = more
    return len(basis)


for h, M in ((1, 5), (2, 4), (4, 3)):
    ok(f'{M} identical pairs with {h} states, in C or not: the sizes k = 0 to {M} fill the space', math.comb(2 * h + M - 1, M), sum(math.comb(h + k - 1, k) * math.comb(h + M - k - 1, M - k) for k in range(M + 1)))
M = 5; V, occ = symmetric(2, M); V = V[:, np.argsort([o[0] for o in occ])]; W = V.T @ on_all(np.array([[0, 0], [1, 0.]]), 2, M) @ V
ok('Eq. (transfer): W |k> = sqrt(k (M-k+1)) |k-1>', W, np.diag([math.sqrt(k * (M - k + 1)) for k in range(1, M + 1)], 1))
S = W @ np.diag([0] + [1 / math.sqrt(k * (M - k + 1)) for k in range(1, M + 1)]); ok('S |k> = |k-1>', S, np.eye(M + 1, k=1))
ok('mean of S: M/(M+1) in the equal superposition, 0 in the mixture', [np.ones(M + 1) @ S @ np.ones(M + 1) / (M + 1), np.trace(S) / (M + 1)], [M / (M + 1), 0])
for M in (2, 3):
    d = 4; V, _ = symmetric(d, M); n = V.shape[1]; one = np.diag([1., 1, 0, 0])
    part = lambda a, b: (lambda x: x + x.T)(a @ rng.normal(size=(4, 4)) @ b); lift = lambda x: V.T @ on_all(x, d, M) @ V
    own = [lift(part(p, p)) for p in (one, one, np.eye(4) - one, np.eye(4) - one)]; move = lift(np.kron(np.array([[0, 0], [1, 0.]]), np.eye(2)))
    ok(f'Proposition 1, {M} pairs: without a transfer one block for each size, with it all operators', [span(own, n), span(own + [move, move.T], n)], [sum((math.comb(k + 1, k) * math.comb(M - k + 1, M - k))**2 for k in range(M + 1)), n * n])
s = np.array([0, 1, -1, 0]) / math.sqrt(2); z = np.kron(np.diag([1., -1]), np.eye(2)); t0 = z @ s; M = 3
P = kron(*[np.outer(s, s) + np.outer(t0, t0)] * M); w = on_all(np.outer(s, t0), 4, M); ok('example: sigma_3 of all A spins is W + W^+', P @ on_all(z, 4, M) @ P, P @ (w + w.T) @ P)
up = kron(*[np.array([0, 1., 0, 0])] * M); ok('  all A up, all B down: size k with the probability binom(M,k)/2^M', [sum(kron(*[t0 if a in c else s for a in range(M)]) @ up for c in itertools.combinations(range(M), k))**2 / math.comb(M, k) for k in range(M + 1)], [math.comb(M, k) / 2**M for k in range(M + 1)])
# the count is a factor of its own, for every symmetric state of the pairs
M, d = 3, 3; Vp, _ = symmetric(d, M); Vc, oc = symmetric(2, M); V8, _ = symmetric(2 * d, M)
def counted(k, psi):  # |Psi_k>: the count in the state with k pairs in C, times the state psi of the pairs, as a state of M pairs with 2 x d states
    x = np.kron(Vc[:, [o[0] for o in oc].index(k)], Vp @ psi).reshape((2,) * M + (d,) * M)
    return x.transpose([i for a in range(M) for i in (a, M + a)]).ravel()
psi = rng.normal(size=Vp.shape[1]); w = on_all(np.kron(np.array([[0, 0], [1, 0.]]), np.eye(d)), 2 * d, M); obs = on_all(np.kron(np.eye(2), (lambda x: x + x.T)(rng.normal(size=(d, d)))), 2 * d, M)
ok('Eq. (count): |k> x |Psi> is a state of identical pairs', all(np.allclose(V8 @ (V8.T @ counted(k, psi)), counted(k, psi)) for k in range(M + 1)))
ok('  W acts on the count alone, for any symmetric state Psi', [w @ counted(k, psi) for k in range(1, M + 1)], [math.sqrt(k * (M - k + 1)) * counted(k - 1, psi) for k in range(1, M + 1)])
ok('  the observables of the spins do not act on the count', all(abs(counted(j, psi) @ obs @ counted(k, psi) - (j == k) * (counted(0, psi) @ obs @ counted(0, psi))) < 1e-9 for j in range(M + 1) for k in range(M + 1)))
# the frequencies: one pair less changes nothing
q = .9; p = (1 - q) * q**np.arange(900); less = lambda p: p[1:] / (1 - p[0])
ok('Eq. (sizes): one pair less, the same frequencies for p_k ~ |lambda|^2k', less(p)[:800], p[:800])
poi = np.array([math.exp(-40 + k * math.log(40) - math.lgamma(k + 1)) for k in range(900)]); ok('  not for a Poisson distribution', np.abs(less(poi) - poi[:-1]).max() > .003)
union = np.convolve(p, p)[:900]; x = less(union) / union[:-1]; ok('  not for two independent subsystems together: the frequency of the size 0 changes by 2/(2 - q)', x[0], 2 / (2 - q)); r = .3
part_of = np.array([sum(p[k] * math.comb(k, j) * r**j * (1 - r)**(k - j) for k in range(j, 400)) for j in range(12)]); ok('  but for a part of a single one, with q r / (1 - (1 - r) q)', part_of[1:] / part_of[:-1], q * r / (1 - (1 - r) * q))
for n, K in ((2, 5), (3, 6), (4, 6)):
    cfg = [c for c in itertools.product(range(K + 1), repeat=n) if sum(c) == K]; ok(f'{n} subsystems with {K} pairs in all: mean of S_1 S_2^+ is K/(K+n-1)', sum((c[0] - 1, c[1] + 1) + c[2:] in set(cfg) for c in cfg) / len(cfg), K / (K + n - 1))
ways = lambda n, K: math.comb(K + n - 1, n - 1); size1 = lambda n, K: np.array([ways(n - 1, K - k) / ways(n, K) for k in range(300)])
ok('  the sizes of one of 1000 subsystems do not tell K from K + 1', np.abs(size1(1000, 49000) - size1(1000, 49001)).sum() / 2 < 2e-5)
# several subsystems: the state of the counts that a transfer between any two changes by a factor only
def counts(n, K, mu):  # number of states v with v(.. k_i + 1 .. k_j - 1 ..) = mu[i, j] v(.. k_i .. k_j ..)
    cfg = {c: a for a, c in enumerate(c for c in itertools.product(range(K + 1), repeat=n) if sum(c) == K)}; rows = []
    for c, i, j in itertools.product(cfg, range(n), range(n)):
        if i != j and c[j]: d = list(c); d[i] += 1; d[j] -= 1; r = np.zeros(len(cfg), complex); r[cfg[tuple(d)]] += 1; r[cfg[c]] -= mu[i, j]; rows.append(r)
    return len(cfg) - np.linalg.matrix_rank(np.array(rows), tol=1e-9)
ph = np.exp(1j * rng.uniform(0, 6, 3)); ok('three subsystems, 5 pairs: one state of the counts if the factors are ratios of phases, none otherwise', [counts(3, 5, np.outer(ph, 1 / ph)), counts(3, 5, np.exp(1j * rng.uniform(0, 6, (3, 3))))], [1, 0])
own = np.mean(np.exp(1j * (rng.uniform(0, 2 * np.pi, 200000) - rng.uniform(0, 2 * np.pi, 200000)))); ok('  with a phase of its own for each the mean of S_1 S_2^+ would vanish', abs(own) < .01)
# the point of C when both species of another subsystem D are found at the phase eta, N + N' recorded
Nm, K = 12, 40; got = []; Nm = K + 1
for eta in (0., .9, 2.):
    both = np.array([[1. if a + b == K else 0. for b in range(K + 1)] for a in range(Nm)]); c = both @ np.exp(-1j * eta * np.arange(K + 1)); want = np.exp(1j * eta * np.arange(Nm)); got.append(abs(np.vdot(want, c)) / np.linalg.norm(want) / np.linalg.norm(c))
ok('C is at the phase of the clock D if N + N\' is recorded and both species of D are read', got, 1)
M = 6; k = np.arange(1, M + 1); X = np.diag(np.sqrt(k * (M - k + 1)), 1); X = X + X.T; top = np.linalg.eigh(X)[1][:, -1]
ok('W: exp(i th (W + W^+)) preserves every norm and its largest invariant state prefers the size M/2', top**2, [math.comb(M, i) / 2**M for i in range(M + 1)])
lam = .98; v = lam**np.arange(4000); v /= np.linalg.norm(v); ok('mean of S is lambda, and |lambda|^2 = 1 - |v_0|^2', [v[:-1] @ v[1:], 1 - v[0]**2], [lam, lam**2])
ok('  a pair more changes the state by the part |v_0| of the norm', np.linalg.norm(np.append(0, v[:-1]) - v * (v[:-1] @ v[1:])), v[0], )
def in_R(M, m, l2=.98):  # probability that m given pairs of M are all in R
    k = np.arange(M - m + 1); w = l2**np.arange(M + 1); return sum(w[:M - m + 1] * np.prod([(M - k - i) / (M - i) for i in range(m)], 0)) / w.sum()
ok('three given pairs of 500, 5000 and 50000 are all in R', np.round([in_R(M, 3) for M in (500, 5000, 50000)], 3), [.758, .971, .997])
mult = lambda k, N: 0 if (k - N) % 2 or N > k else math.comb(k, (k - N) // 2) - (math.comb(k, (k - N) // 2 - 1) if k - N >= 2 else 0)
steps = lambda p, n=12: -np.diff(np.log([sum(p[k] * mult(k, N) / 2.0**k for k in range(N, len(p))) for N in range(n)]))
ok('Proposition 4: with these frequencies the density matrix is exp(-eps N)', steps([.98**k for k in range(900)]), math.acosh(1 / .98))
P = steps([math.exp(-100 + k * math.log(100) - math.lgamma(k + 1)) for k in range(400)], 32); U2 = steps(np.array([(k + 1) * .98**k for k in range(900)]), 32); ok('  two subsystems together: no common step', np.abs(U2[[0, 10, 30]] - [-.491, .115, .170]).max() < 6e-4)
ok('  Poisson distribution with the mean 100: steps at N = 0, 10, 30', np.round(P[[0, 10, 30]], 2), [-.68, .03, .28])
# a pair taken from C at the phase eta, on explicit spins (g = 1)
sx = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
def turn(k, f):  # f(N) of k spins A
    J = [on_all(s, 2, k) for s in sx] if k else [np.zeros((1, 1))]; e, U = np.linalg.eigh(sum(j @ j for j in J)); return (U * f(np.rint(np.sqrt(1 + 4 * e) - 1))) @ U.conj().T
for eta in (.3, 1.1):
    got = [np.einsum('iaja->ij', (turn(k, lambda N: np.exp(1j * eta * N)) / 2**(k / 2)).reshape(2**(k - 1), 2, 2**(k - 1), 2)) / 2**.5 for k in (2, 3, 4)]
    want = [turn(k - 1, lambda N: np.exp(1j * eta * N) * (np.cos(eta) + 1j * np.sin(eta) / (N + 1))) / 2**((k - 1) / 2) for k in (2, 3, 4)]
    ok(f'a pair taken from C at eta = {eta}: amplitude cos(eta) + i sin(eta)/(N+1) for the state |g>', max(np.abs(a - b).max() for a, b in zip(got, want)), 0)
worst = 0; ec, ed = .05, .013  # a clock with other steps: for each N the nearest level of the clock
for eta in (.3, 1., 2.): near = np.rint((40 * ec - ec * np.arange(40)) / ed); s = eta / ec; worst = max(worst, np.abs(np.angle(np.exp(1j * (ed * near * s + eta * np.arange(40) - 40 * eta)))).max() / (eta * ed / 2 / ec))
ok('  for a clock with other steps the phase has an error of at most eta eps_D / 2 eps_C', .8 < worst <= 1.0001)
# proper time: the overlap of near points and the motion by the flow, for small Omega in any state of motion
sig = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])]; form = lambda v: sum(a * b for a, b in zip(v, sig)); det = np.linalg.det
def fn(m, f): e, U = np.linalg.eigh(m); return (U * f(e)) @ U.conj().T
def overlap(X, Y): o = np.eye(2); return math.sqrt(det(o - X.conj().T @ X).real * det(o - Y.conj().T @ Y).real) / abs(det(o - X.conj().T @ Y))
worst = 0
for _ in range(200):
    v = rng.normal(size=3); v *= rng.uniform(0, .9) / np.linalg.norm(v); Om = 1e-4 * form([1, *v]); L = math.sqrt(det(Om).real); g = fn(form(rng.normal(size=4)), lambda e: np.exp(1j * e)); Z = fn(Om, lambda e: np.exp(-e / 2)) @ g
    w = form(rng.normal(size=4)); w = w - Om * np.trace(np.linalg.solve(Om, w)).real / 2; w = w * 1e-4 * rng.uniform(.3, 3); near = fn(Om, lambda e: np.exp(-e / 2)) @ fn(w, lambda e: np.exp(1j * e)) @ g; s = rng.uniform(.2, 3); later = fn(Om, lambda e: np.exp(-1j * e * s)) @ Z
    worst = max(worst, abs(overlap(Z, near) * (1 - det(w).real / L**2) - 1), abs(overlap(Z, later) * (1 + s * s) - 1), abs(math.sqrt(det(Om * s).real) / (L * s) - 1))
ok('Eqs. (length) and (propertime): overlap 1/(1 + ds^2/L^2) at equal times, 1/(1 + s^2) after the modular time s, proper time L s', worst < 2e-3)
# the flow of a patch: the same motion for every cutoff, the resolved length in the metric of de Sitter space is kept, proper time sqrt(1 - r^2) dt at the distance r (H_0 = 1)
o = np.eye(2); patch = lambda Z, T: (math.cosh(T / 2) * Z + 1j * math.sinh(T / 2) * o) @ np.linalg.inv(-1j * math.sinh(T / 2) * Z + math.cosh(T / 2) * o)
def parts(Z): U, S, V = np.linalg.svd(Z); return -2 * U @ np.diag(np.log(S)) @ U.conj().T, U @ V
phase = lambda u: np.angle(det(u)) / 2; far, size, rate = 0, 0, 0
for _ in range(200):
    v = rng.normal(size=3); v *= rng.uniform(0, .8) / np.linalg.norm(v); Om = 1e-4 * rng.uniform(.3, 3) * form([1, *v]); n = rng.normal(size=3); n /= np.linalg.norm(n); chi, eta, T = rng.uniform(0, .6), rng.uniform(-.4, .4), rng.uniform(-1, 1)
    u = np.exp(1j * eta) * fn(form([0, *n]), lambda e: np.exp(-1j * chi * e)); Om1, u1 = parts(patch(fn(Om, lambda e: np.exp(-e / 2)) @ u, T)); far = max(far, np.linalg.norm(u1 - patch(u, T)))
    size = max(size, abs(math.sqrt(det(Om1).real / det(Om).real) * math.cos(eta) / math.cos(phase(u1)) - 1)); w = -1j * u.conj().T @ (patch(u, 1e-5) - patch(u, -1e-5)) / 2e-5; rate = max(rate, abs(det(w).real / math.cos(eta)**2 - 1 + (math.sin(chi) / math.cos(eta))**2))
ok('flow of a patch: every point moves alike for every cutoff, its resolved length is kept, and the proper time is sqrt(1 - r^2) dt', max(far, size) < 1e-3 and rate < 1e-8)
ok('  the overlap on the line of the observer has the period 2 pi i for the helicities 0, 1/2, 1, 3/2, 2 with the sign of the statistics', [(np.sinh(.35 + 1j * np.pi - 1e-12j)**(-2 * (h + 1)) / np.sinh(.35 + 0j)**(-2 * (h + 1))).real for h in (0, .5, 1, 1.5, 2)], [1, -1, 1, -1, 1])
print('size of a subsystem: ' + ('all statements hold' if not bad else f'{bad} FAILED')); raise SystemExit(bool(bad))
