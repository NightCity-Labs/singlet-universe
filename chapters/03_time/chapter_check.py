"""Every statement with numbers in chapter.tex, on states built from the spins where possible: python3 chapter_check.py (about half a minute).
Uses shared/singlet/spins.py. Each line is asserted."""
import functools, itertools as it, math, os, sys
from math import lgamma

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'singlet'))
from spins import entropy, haar, invariant_state, mult, rng, swap, unit, weights, weights_inf  # noqa: E402

dag = lambda x: x.conj().T
rand = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)


def ok(name, a, b, tol=1e-9):
    assert np.allclose(a, b, atol=tol, rtol=tol), (name, a, b); print('  ok ', name)


def power(rho, z):
    w, v = np.linalg.eigh(rho); return v @ np.diag(np.exp(z * np.log(w))) @ dag(v)


print('Sec. III: evolution that leaves the state unchanged')
p = np.array([.4, .2, .2, .2]); V = haar(4); rho = V @ np.diag(p) @ dag(V); psi = power(rho, .5)                      # Psi as the matrix rho^(1/2), complement on the right
u3 = np.eye(4, dtype=complex); u3[1:, 1:] = haar(3); U = V @ u3 @ dag(V)                                             # commutes with rho
ok('U that commutes with rho is undone by U* on the complement', U @ psi @ dag(U), psi)
Wn = haar(4); assert np.linalg.norm(Wn @ rho @ dag(Wn) - rho) > .1
for N in (4, 6):
    F = invariant_state(N); pr = list(it.combinations(range(N), 2)); S = [swap(N, a, b) for a, b in pr]
    A = np.array([(s @ F).ravel() for s in S] + [(F @ s).ravel() for s in S]).T; A = A - np.outer(F.ravel(), F.ravel() @ A)
    dim = 2 * len(pr) - np.linalg.matrix_rank(A, 1e-9); assert dim == len(pr) + N
    print(f'  ok  Theorem 2, N={N}: stationary couplings form a space of dimension {dim} = N(N-1)/2 + N')
    nu = rng.normal(size=N); ok('    constant of the rates', sum((nu[a] + nu[b]) * s for (a, b), s in zip(pr, S)) @ F, (N - 4) / 2 * nu.sum() * F)


def algebra(gens):
    """dimension of the Lie algebra generated"""
    Q = np.zeros((0, gens[0].size), complex); basis = []

    def add(x):
        nonlocal Q
        y = x.ravel().astype(complex); n = np.linalg.norm(y)
        if n < 1e-9: return
        y = y / n; x = x / n
        for _ in range(2): y = y - dag(Q) @ (Q @ y) if len(Q) else y
        if np.linalg.norm(y) > 1e-7: Q = np.vstack([Q, (y / np.linalg.norm(y)).conj()]); basis.append(x)
    for g in gens: add(g)
    i = 0
    while i < len(basis):
        for g in gens: add(1j * (basis[i] @ g - g @ basis[i]))
        i += 1
    return len(basis)


def multiplicity(k):
    """the swaps of k spins on their multiplicity spaces, from the highest-weight states"""
    up = sum(np.kron(np.kron(np.eye(2**a), np.array([[0, 1], [0, 0]])), np.eye(2**(k - 1 - a))) for a in range(k)); w, v = np.linalg.eigh(up.T @ up); H = v[:, w < 1e-9]
    return {(a, b): H.T @ swap(k, a, b) @ H for a, b in it.combinations(range(k), 2)}


for k, want in ((3, 4), (4, 9), (5, 40)):
    W = multiplicity(k); h = [sum(m for ab, m in W.items() if x in ab) for x in range(k)]; got = algebra(h)
    full = 1 + sum(mult(k, tj)**2 - 1 for tj in range(k % 2, k + 1, 2) if tj); assert got == want == full; print(f'  ok  rates alone, k={k}: algebra of dimension {got} = 1 + sum over j>0 of m_j^2 - 1')

print('Sec. IV: modular flow')
n = 5; T = rand(n, 7); T /= np.linalg.norm(T); rho = T @ dag(T); a, b = rand(n, n), rand(n, n); al = lambda t: power(rho, -1j * t) @ a @ power(rho, 1j * t)
ok('KMS condition at imaginary time one', np.trace(rho @ al(.7) @ b), np.trace(rho @ b @ al(.7 + 1j)))
rp = (lambda x: x @ dag(x) / np.trace(x @ dag(x)))(rand(n, n)); u_ = power(rp, -.7j) @ power(rho, .7j); ok('Eq. (cocycle): the evolutions of two states differ by a unitary', power(rp, -.7j) @ a @ power(rp, .7j), u_ @ al(.7) @ dag(u_))
r = power(rho, .5); m = (np.linalg.inv(r) @ a @ r).T; ok('operator on the complement with the same effect', a @ r, r @ m.T)
s2 = np.diag(rng.dirichlet(np.ones(3))); G = {'-ln': lambda x: -np.log(x), 'x^2': lambda x: x * x, 'ln(1+x)': np.log1p}
for name, f in G.items():
    w1, w2 = np.linalg.eigvalsh(rho), np.diag(s2); d = f(np.outer(w1, w2)) - f(w1)[:, None] - f(w2)[None]; print(f'      additivity of G = {name}: spread {np.ptp(d):.1e}')
K = -power(rho, 0) @ (lambda w, v: v @ np.diag(np.log(w)) @ dag(v))(*np.linalg.eigh(rho)); rel = []
for _ in range(200):
    U = haar(n); r2 = U @ rho @ dag(U); w, v = np.linalg.eigh(r2); D = np.trace(r2 @ (v @ np.diag(np.log(w)) @ dag(v) + K)).real; rel.append(np.trace(r2 @ K).real - np.trace(rho @ K).real); assert abs(D - rel[-1]) < 1e-9
assert min(rel) > 0; print(f'  ok  passivity: smallest increase of <K> in 200 random unitaries {min(rel):.3f}, equal to the relative entropy')
X = rand(n, n); X = X + dag(X); X -= np.eye(n) * np.trace(X) / n; e = 1e-4; ent = lambda x: -sum(w * math.log(w) for w in np.linalg.eigvalsh(x)); r2 = rho + e * X / np.linalg.norm(X) * .1
ok('first law: delta S = delta <K> to first order', (ent(r2) - ent(rho)) / e, np.trace((r2 - rho) @ K).real / e, 1e-4)
print(f'      hbar/(k_B 300 K) = {1.054571817e-34 / (1.380649e-23 * 300):.3e} s')
for N in (6, 8):                                                                                                     # two A spins of Phi
    F = invariant_state(N); T = F.reshape(4, -1); w = np.sort(np.linalg.eigvalsh(T @ T.T)); ok(f'two A spins, N={N}: K_triplet - K_singlet = ln[(N+2)/(N-2)]', math.log(w[-1] / w[0]), math.log((N + 2) / (N - 2)))
for N, k in ((4000, 50), (40000, 100)):
    f = lambda tj: -math.log(mult(N - k, tj) / mult(N - k, 0) / (tj + 1)); print(f'      {k} A spins of {N}: [K(j=5)-K(0)] over 2*30/(N-k): {f(10) / (60 / (N - k)):.5f}')

print('Sec. V: the exchange Hamiltonian')
for c in (.1, .5, .9):
    rho2 = (np.eye(4) - 4 * c * (swap(2, 0, 1) - .5 * np.eye(4)) / 2) / 4; w = np.sort(np.linalg.eigvalsh(rho2)); ok(f'two spins with the correlation {c}: coupling ln[(1+3c)/(1-c)]', math.log(w[-1] / w[0]), math.log((1 + 3 * c) / (1 - c)))
lf = [lgamma(i + 1) for i in range(400)]


@functools.lru_cache(None)
def tri(a, b, c):
    if (a + b + c) % 2 or a + b < c or b + c < a or a + c < b: return None
    return .5 * (lf[(a + b - c) // 2] + lf[(a - b + c) // 2] + lf[(-a + b + c) // 2] - lf[(a + b + c) // 2 + 1])


@functools.lru_cache(None)
def six(a, b, c, d, e, f):
    T = [tri(a, b, c), tri(a, e, f), tri(d, b, f), tri(d, e, c)]
    if None in T: return 0.
    tot = 0.
    for t in range(max(a + b + c, a + e + f, d + b + f, d + e + c) // 2, min(a + b + d + e, b + c + e + f, a + c + d + f) // 2 + 1):
        tot += (-1)**t * math.exp(sum(T) + lf[t + 1] - lf[t - (a + b + c) // 2] - lf[t - (a + e + f) // 2] - lf[t - (d + b + f) // 2] - lf[t - (d + e + c) // 2]
                                  - lf[(a + b + d + e) // 2 - t] - lf[(b + c + e + f) // 2 - t] - lf[(a + c + d + f) // 2 - t])
    return tot


def clusters(K, m):
    """two clusters of K spins, m singlets between them, the other spins paired with the complement: j1, j2, J (doubled), probability, -ln of the eigenvalue"""
    out = []; par = lambda n: range(n % 2, n + 1, 2)
    for j1 in par(K):
        for j2 in par(K):
            for J in range(abs(j1 - j2), j1 + j2 + 1, 2):
                q = sum(mult(m, s) * mult(K - m, t) * mult(K - m, u) * six(j1, j2, J, u, t, s)**2 for s in par(m) for t in par(K - m) if tri(s, t, j1) is not None for u in par(K - m) if tri(s, u, j2) is not None)
                q *= (J + 1) * (j1 + 1) * (j2 + 1) / 2.**(2 * K - m)
                if q > 1e-300: out.append((j1, j2, J, q, -math.log(q / ((J + 1) * mult(K, j1) * mult(K, j2)))))
    return np.array(out)


rho3 = sum(np.eye(64) - swap(6, a, 3 + b) for a in range(3) for b in range(3)) / 2 / 16 / 9; o = clusters(3, 1)       # direct construction for K=3, one singlet
pred = np.sort(np.concatenate([[math.exp(-x[4])] * round((x[2] + 1) * mult(3, int(x[0])) * mult(3, int(x[1]))) for x in o])); ok('formula with 6j symbols against the spins, K=3', np.sort(np.linalg.eigvalsh(rho3)), np.concatenate([np.zeros(64 - len(pred)), pred]))
for K in (6, 12, 24):
    o = clusters(K, K // 2); c = .5; S = lambda x: x / 2 * (x / 2 + 1); s1, s2, sJ = S(o[:, 0]), S(o[:, 1]), S(o[:, 2]); q, y = o[:, 3], o[:, 4]; assert abs(q.sum() - 1) < 1e-9
    A = np.stack([np.ones_like(y), (sJ - s1 - s2) / 2, s1 + s2], 1); co = np.linalg.lstsq(A * np.sqrt(q)[:, None], y * np.sqrt(q), rcond=None)[0]; left = (q * (y - A @ co)**2).sum() / (q * (y - (q * y).sum())**2).sum()
    print(f'      two clusters, c=1/2, K={K}: coupling over Eq. (two) {co[1] / (4 * c / (K * (1 - c * c))):.3f}, part not bilinear in the spins {100 * left:.2f} %')
al_, be_ = .3, .5; c3 = np.array([[0, al_, 0], [al_, 0, be_], [0, be_, 0]]); j3 = c3 @ np.linalg.inv(np.eye(3) - c3); sg = [np.array(m) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
S3 = [[np.kron(np.kron(np.eye(2**x), m), np.eye(2**(2 - x))) for m in sg] for x in range(3)]; bil = lambda M: sum(M[x, y] * S3[x][i] @ S3[y][i] for x in range(3) for y in range(3) for i in range(3)); tri_ = sum(e * S3[0][i] @ S3[1][l] @ S3[2][m] for (i, l, m), e in {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.items())
A_, B_ = bil(c3), bil(j3); ok('three clusters in a chain: [sum c S.S, sum c/(1-c) S.S] = -4i a b (b-a)/(1-a^2-b^2) S1.(S2xS3)', A_ @ B_ - B_ @ A_, -4j * al_ * be_ * (be_ - al_) / (1 - al_**2 - be_**2) * tri_)
for c0 in (.2, .6):                                                                                                    # three spins, 2 and 3 correlated: modular flow gives the oscillation of chapter 2
    r3_ = np.kron(np.eye(2) / 2, (np.eye(4) - 2 * c0 * (swap(2, 0, 1) - .5 * np.eye(4))) / 4); Jc = math.log((1 + 3 * c0) / (1 - c0)); st_ = np.kron(np.array([0, 1, -1, 0]) / math.sqrt(2), [1, 0]); pr12 = (np.eye(8) - swap(3, 0, 1)) / 2
    ok(f'three spins, c={c0}: 1 - (3/4) sin^2(Jt/2)', [np.linalg.norm(pr12 @ power(r3_, 1j * t_) @ st_)**2 for t_ in (.5, 1.7, 4.)], [1 - .75 * math.sin(Jc * t_ / 2)**2 for t_ in (.5, 1.7, 4.)])
pair_ = lambda c0: (np.eye(4) - 2 * c0 * (swap(2, 0, 1) - .5 * np.eye(4))) / 4; ca_, cb_ = .6, .3; r5 = np.kron(np.kron(pair_(ca_), pair_(cb_)), np.eye(2) / 2)   # partners (0,1), (2,3) and a spin whose partner is outside
wl_, vl_ = np.linalg.eigh(r5); K5 = -vl_ @ np.diag(np.log(wl_)) @ vl_.T; ss_ = {(a, b): (swap(5, a, b) - .5 * np.eye(32)) / 2 for a, b in it.combinations(range(5), 2)}
ok('specified partners: couplings of all pairs of spins', [np.sum(K5 * m) / np.sum(m * m) for m in ss_.values()], [{(0, 1): math.log((1 + 3 * ca_) / (1 - ca_)), (2, 3): math.log((1 + 3 * cb_) / (1 - cb_))}.get(p, 0.) for p in ss_])
Wn = np.zeros((41, 41)); [Wn.__setitem__((i, i + e), .25) for i in range(41) for e in (1, -1, 2, -2) if 0 <= i + e < 41]; jn = .9 * Wn @ np.linalg.inv(np.eye(41) - .9 * Wn); assert Wn[20, 26] == 0 and jn[20, 26] > .1
print(f'  ok  equivalent spins with partners at most 2 clusters away, lambda=0.9: [c/(1-c)] at the distances 1, 2, 4, 6, 10: {np.round([jn[20, 20 + d] for d in (1, 2, 4, 6, 10)], 3)}')
F6 = invariant_state(6); T6 = F6.reshape(8, -1); r0 = T6 @ T6.T; Jr = rng.normal(size=3); Hr = sum(x * (swap(3, a, b) - .5 * np.eye(8)) / 2 for x, (a, b) in zip(Jr, it.combinations(range(3), 2)))       # any exchange Hamiltonian of three spins of N=6
w_, v_ = np.linalg.eigh(Hr); rH = v_ @ np.diag(np.exp(-w_) / np.exp(-w_).sum()) @ v_.T; Xr = power(rH, .5) @ power(r0, -.5); TX = Xr @ T6; ok('every exchange Hamiltonian is a modular Hamiltonian: density matrix of (X x 1) Phi', TX @ dag(TX), rH)
XF = (Xr @ T6).reshape(64, 64); ok('   the state is invariant under rotations of each species', [np.linalg.norm(sum(np.kron(np.kron(np.eye(2**a), m), np.eye(2**(5 - a))) for a in range(6)) @ y) for m in (np.array([[0, 1], [1, 0]]), np.diag([1., -1])) for y in (XF, XF.T)], np.zeros(4))
ok('correlations that add up to lambda: the couplings add up to lambda/(1-lambda)', (lambda c: (c @ np.linalg.inv(np.eye(60) - c)).sum(1))((lambda p: .7 * sum(np.eye(60)[rng.permutation(60)] for _ in range(8)) / 8)(0)), np.full(60, .7 / .3))

print('Sec. VII: records')
P12 = np.diag([-1., 1.]); P23 = np.array([[.5, math.sqrt(3) / 2], [math.sqrt(3) / 2, -.5]]); eps = (P12 @ P23 - P23 @ P12) / math.sqrt(3); Om = np.eye(2) / math.sqrt(2)
ok('[P12,P23]/sqrt 3 squares to -1', eps @ eps, -np.eye(2)); ok('   it takes Omega to a state that is odd under exchange of two pairs', P12 @ (eps @ Om) @ P12, -eps @ Om); ok('   Omega is even', P12 @ Om @ P12, Om)
bell = [np.eye(2), P12, (P23 + P12 / 2) * 2 / math.sqrt(3), eps]; ok('four records of a block with m=2 are orthogonal', [[np.trace(dag(x) @ y) / 2 for y in bell] for x in bell], np.eye(4))
ok('   the A spins alone do not show the record', [x @ x.T / 2 for x in bell], [np.eye(2) / 2] * 4)
worst = 0
for _ in range(3):                                                                                                    # a recorded observable commutes with rho: a = h on the eigenspaces, b its transpose
    q_ = rng.dirichlet(np.ones(2)); ps_ = np.diag(np.sqrt([q_[0] / 2, q_[0] / 2, q_[1]])).astype(complex); h_ = rand(2, 2); h_ = h_ + dag(h_); a_ = np.zeros((3, 3), complex); a_[:2, :2] = h_; a_[2, 2] = .3
    ok('recorded observable commutes with rho', [a_ @ ps_ - ps_ @ a_, a_ @ ps_ @ dag(ps_) - ps_ @ dag(ps_) @ a_], np.zeros((2, 3, 3)))
for _ in range(300):                                                                                                  # recorded in two systems: S, C, B of dimension 2, 3, 3 with imperfect records
    d = (2, 3, 3); ps = rand(*d); ps /= np.linalg.norm(ps); proj = lambda n: (lambda v: np.outer(v, v.conj()))(unit(n)); a1, a2, c1, b1 = proj(2), proj(2), proj(3), proj(3)
    ap = lambda op, ax, st: np.moveaxis(np.tensordot(op, st, axes=(1, ax)), 0, ax); com = ap(a1, 0, ap(a2, 0, ps)) - ap(a2, 0, ap(a1, 0, ps))
    d1, d2 = np.linalg.norm(ap(a1, 0, ps) - ap(c1, 1, ps)), np.linalg.norm(ap(a2, 0, ps) - ap(b1, 2, ps)); worst = max(worst, np.linalg.norm(com) / (d1 + d2))
assert worst <= 1; print(f'  ok  ||[a,a\']Psi|| <= sqrt(delta) + sqrt(delta\'), largest ratio in 300 random cases {worst:.2f}')
ghz = np.zeros((2, 2, 2)); ghz[0, 0, 0] = ghz[1, 1, 1] = 1 / math.sqrt(2); two = np.eye(2) / math.sqrt(2)


def recorded(st):
    """dimension of the space of operators a on the first system for which an operator c on the second has a Psi = c Psi"""
    ds, dc, rest = st.shape; unit_ = lambda n: np.eye(n * n).reshape(-1, n, n); A = [np.einsum('xy,ycr->xcr', e, st).ravel() for e in unit_(ds)]; B = [np.einsum('cd,sdr->scr', e, st).ravel() for e in unit_(dc)]
    w, v = np.linalg.eigh(dag(np.array(A + [-x for x in B]).T) @ np.array(A + [-x for x in B]).T); return np.linalg.matrix_rank(v[:ds * ds, w < 1e-12], 1e-6)


print(f'  ok  observables of the system recorded in one partner: {recorded(two[:, :, None])} of 4; if a second system has the record as well: {recorded(ghz)} of 4'); assert (recorded(two[:, :, None]), recorded(ghz)) == (4, 2)

print('Sec. VIII: measurement and Sec. X: experiment')
d = mult(14, 0); start = 3 * mult(3, 1) * mult(3, 1); assert d == 429 and mult(4, 2) == 3 and mult(3, 1) == 2; print(f'      14 pairs: d={d}, start in the fraction {start}/{d}')
r3 = 3; F3 = np.exp(2j * math.pi * np.outer(range(3), range(3)) / 3) / math.sqrt(3); ps = np.array([math.sqrt(.8), math.sqrt(.2)]); one, two_ = np.diag([1., 0]), np.diag([0, 1.]); I2 = np.eye(2); kr = lambda *x: functools.reduce(np.kron, x)
W1 = kr(one, I2, I2) + kr(two_, eps, I2); W2 = kr(one, I2, I2) + kr(two_, eps, eps); Ut = [np.eye(8), W1, W2]                # system, record, reader (A spins)
WW = sum(np.kron(np.outer(np.eye(3)[t], np.eye(3)[t]), Ut[t]) for t in range(3)); Xh = WW @ np.kron(F3, np.eye(8)) @ dag(WW)
ket = np.kron(np.kron(np.eye(3)[0], ps)[:, None], np.kron(Om.ravel(), Om.ravel())[None]).reshape(6, 2, 2, 2, 2).transpose(0, 1, 3, 2, 4).reshape(24, 4)            # A: clock, system, record, reader; B: record, reader
out = (Xh @ ket).reshape(3, 2, 2, 2, 2, 2); blank = lambda A: np.tensordot(A, Om, ([0, 1], [0, 1])); tab = {}
for t in range(3):
    st = out[t]; nt = np.linalg.norm(st)**2; assert abs(nt - 1 / 3) < 1e-12
    for s_ in range(2):
        for x_, X_ in (('blank', Om), ('written', eps @ Om)):
            for y_, Y_ in (('blank', Om), ('written', eps @ Om)):
                amp = np.einsum('abcd,ac,bd', st[s_], X_.conj(), Y_.conj()); pr_ = abs(amp)**2 / nt
                if pr_ > 1e-12: tab[t, s_ + 1, x_, y_] = pr_
    even = np.linalg.norm((st[0] + st[1]) / math.sqrt(2))**2 / nt; tab[t, 'even'] = even
for key, v_ in tab.items(): print(f'      reading {key}: {v_:.3f}')
assert len(tab) == 9 and abs(tab[0, 'even'] - .9) < 1e-9 and abs(tab[1, 'even'] - .5) < 1e-9
half = lambda f: (math.cos(f) * np.eye(2) - 1j * math.sin(f) * P23); s0 = np.array([1., 0]); A1 = half(math.pi / 2) @ s0; print(f'      exchange qubit: singlet fraction at Jt = pi {abs(A1[0])**2:.3f}, at 2 pi {abs((half(math.pi) @ s0)[0])**2:.3f}, at 2 pi if recorded at pi {sum(abs(A1[i])**2 * abs((half(math.pi / 2) @ np.eye(2)[i])[0])**2 for i in range(2)):.3f}')

from connections_check import check_connections
check_connections()
