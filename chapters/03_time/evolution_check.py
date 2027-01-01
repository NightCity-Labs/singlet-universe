"""Checks of the sections of chapter 3 on the properties of a part and on evolution relative to a clock (Lemma, Theorem 3): python3 evolution_check.py (seconds)."""
import itertools
import math
from functools import reduce

import numpy as np

rng, bad = np.random.default_rng(12), 0
kron, dag = lambda *a: reduce(np.kron, a), lambda m: m.conj().T


def ok(name, a, b=True, tol=1e-9):
    global bad
    good = np.allclose(a, b, atol=tol); bad += not good; print(('ok   ' if good else 'FAIL ') + name)


def haar(n): q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))); return q * (np.diag(r) / abs(np.diag(r)))
def fun(m, f): e, u = np.linalg.eigh(m); return u @ np.diag(f(e)) @ dag(u)
def flow(K, t): return fun(K, lambda e: np.exp(-1j * e * t))
def state(K): r = fun(K, lambda e: np.exp(-e)); return r / np.trace(r)
def proj(v): v = v / np.linalg.norm(v); return np.outer(v, v.conj())
def given(rho, a, E, n):  # state of S, not normalized, if S and D have the property a and E is found on D
    return np.einsum('iajb,ba->ij', (a @ rho @ a).reshape(n, len(E), n, len(E)), E)


# Lemma: a property is recorded if and only if it commutes with rho. The state of the whole is the matrix rho^(1/2), the complement acts from the right.
n = 6; V = haar(n); rho = V @ np.diag([.3, .3, .2, .1, .05, .05]) @ dag(V); root = fun(rho, np.sqrt)
a = proj(V[:, :2] @ haar(2)[:, 0]) + proj(V[:, 3]); b = np.linalg.inv(root) @ a @ root; ok('Lemma: a projector that commutes with rho has a projector as its partner', [b, b @ b], [dag(b), b])
w = proj(haar(n)[:, 0]); b = np.linalg.inv(root) @ w @ root; ok('  the partner of another projector is not Hermitian', np.linalg.norm(b - dag(b)) > .05)
best = min(np.linalg.norm(w @ root - root @ proj(haar(n)[:, 0])) for _ in range(500)); ok('  and none of 500 projectors of the complement always agrees with it', best > .05)

# Theorem 3(b): random properties of a system and a clock
eps, nD = .05, 30; k = np.array([0, 1, 3, 4, 8]); VS = haar(5); KS = VS @ np.diag(eps * k) @ dag(VS); KD = eps * np.diag(np.arange(nD)); R = np.kron(state(KS), state(KD)); level = (k[:, None] + np.arange(nD)).ravel()
B = np.kron(VS, np.eye(nD)); a = np.zeros((5 * nD,) * 2, complex)
for x in set(level): i = np.where(level == x)[0]; u = haar(len(i))[:, :max(1, len(i) // 2)]; a[np.ix_(i, i)] = u @ dag(u)
a = B @ a @ dag(B); ok('a random property of system and clock commutes with rho', a @ R, R @ a)
E = lambda t, n=nD: proj(np.exp(-1j * eps * np.arange(n) * t)); s0 = given(R, a, E(0), 5); moved = 0
for t in (3., 17., 40.): s, U = given(R, a, E(t), 5), flow(KS, t); ok(f'Theorem 3(b), t = {t:g}: Schroedinger equation with -ln rho_S, frequency of the reading unchanged', s, U @ s0 @ dag(U)); moved = max(moved, np.abs(s - s0).max() / np.trace(s0).real)
ok('  and the state of S changes', moved > .01)
X = (lambda m: m + dag(m))(rng.normal(size=(nD, nD)) + 1j * rng.normal(size=(nD, nD))); E0 = proj(np.linalg.eigh(X)[1][:, 0]); U, W = flow(KS, 9.), flow(KD, 9.)
ok('  the same for a reading of any form', given(R, a, W @ E0 @ dag(W), 5), U @ given(R, a, E0, 5) @ dag(U))

# Theorem 3(c): every initial state
psi = haar(5)[:, 0]; c = dag(VS) @ psi; h = sum(c[i] * np.kron(VS[:, i], np.eye(nD)[20 - k[i]]) for i in range(5)); f = proj(h)
ok('Theorem 3(c): a property with the system in any given state at t = 0', [f @ R - R @ f, given(R, f, E(0), 5) / np.trace(given(R, f, E(0), 5)) @ proj(psi) @ np.eye(5)][1], proj(psi)); ok('  it commutes with rho and occurs', [np.linalg.norm(f @ R - R @ f) < 1e-12, np.trace(R @ f).real > 1e-6])
ok('  and at t the system is in U(t) psi', [np.vdot(flow(KS, t) @ psi, given(R, f, E(t), 5) @ flow(KS, t) @ psi).real / np.trace(given(R, f, E(t), 5)).real for t in (5., 33.)], 1)

# Theorem 3(a): between which sharp readings e and e1 of a clock is there one linear rule for the state of S, for all properties of S and D?
def rule(kS, *steps):  # steps: for each clock its levels, a reading and the later one (a vector if sharp, or a matrix); what the best rule for all of them leaves, as a part of the whole
    x, y = [], []; mat = lambda v: np.outer(v, np.conj(v)) if np.ndim(v) == 1 else v
    for kD, e, e1 in steps:
        lev = np.round((np.array(kS, float)[:, None] + np.array(kD, float)).ravel(), 9)
        for _ in range(3 * len(kS)**2):
            a = np.zeros((len(lev),) * 2, complex)
            for l in set(lev): i = np.where(lev == l)[0]; h = rng.normal(size=(len(i),) * 2) + 1j * rng.normal(size=(len(i),) * 2); a[np.ix_(i, i)] = h + dag(h)
            a = a.reshape(len(kS), len(kD), len(kS), len(kD)); x.append(np.einsum('iajb,ba->ij', a, mat(e)).ravel()); y.append(np.einsum('iajb,ba->ij', a, mat(e1)).ravel())
    x, y = np.array(x), np.array(y); return np.linalg.norm(x @ np.linalg.lstsq(x, y, rcond=1e-10)[0] - y) / np.linalg.norm(y)
n7 = np.arange(7); e = haar(7)[:, 0]
ok('Theorem 3(a): there is a rule for the state of S between the readings e and exp(-iKt) e', [rule([0, 1, 2, 4], (n7, e, np.exp(-1j * t * n7) * e)) for t in (.83, 2.4)], 0)
ok('  and none if the phases are not linear in the levels, or the weights differ', min([rule([0, 1, 2, 4], (n7, e, np.exp(-1j * f) * e)) for f in (.1 * n7**2, rng.uniform(0, 6, 7), np.sqrt(n7))] + [rule([0, 1, 2, 4], (n7, e, haar(7)[:, 0]))]) > .05)
k2, e = [0, 0, 1, 1, 2, 2], haar(6)[:, 0]; ok('  a turn within the levels of the clock is no later reading, only the flow is', [rule([0, 1], (k2, e, np.exp(-.7j * np.array(k2)) * e)) < 1e-9, rule([0, 1], (k2, e, np.kron(np.eye(3), haar(2)) @ e)) > .05], True)
e = haar(4)[:, 0]; ok('  a pointer has no other reading with a rule', [rule([0, 1, 2], ([0] * 4, e, e)) < 1e-9, rule([0, 1, 2], ([0] * 4, e, haar(4)[:, 0])) > .05, rule([0, 1, 2], ([0] * 4, np.eye(4)[0], np.eye(4)[1])) > .05], True)
n6, e5, e6 = np.arange(6), haar(7)[:, 0], haar(6)[:, 0]; at = lambda n, v, t: np.exp(-1j * t * n) * v; w = rng.dirichlet(np.ones(4)); ts = rng.uniform(0, 6, 4); mean = lambda n, v, w: sum(p * np.outer(at(n, v, t), at(n, v, t).conj()) for p, t in zip(w, ts))
ok('  two clocks have one rule if both advance by the same t', rule([0, 1, 2, 4], (n7, e5, at(n7, e5, .8)), (n6, e6, at(n6, e6, .8))), 0); ok('    and none if they advance by different t', rule([0, 1, 2, 4], (n7, e5, at(n7, e5, .8)), (n6, e6, at(n6, e6, 1.1))) > .02)
ok('  a mean over t with one distribution for both clocks is a step as well', rule([0, 1, 2, 4], (n7, e5, mean(n7, e5, w)), (n6, e6, mean(n6, e6, w))), 0); ok('    and not with two distributions', rule([0, 1, 2, 4], (n7, e5, mean(n7, e5, w)), (n6, e6, mean(n6, e6, w[::-1]))) > .01)
r = np.exp(-.3 * n7); e = np.ones(7) / math.sqrt(7); partner = lambda t: np.sqrt(r) * (np.exp(-.3j * n7 * t) * e).conj(); late = np.exp(.3j * n7 * 5) * partner(0)
ok('  if the clock shows t, its partner in the complement shows -t', partner(5), late)

# a pointer with a density matrix proportional to 1: S can be in any state for each of its values, and it does not change with time
nP = 4; phi = [haar(5)[:, 0] for _ in range(nP)]; h = sum(np.kron(sum((dag(VS) @ phi[x])[i] * np.kron(VS[:, i], np.eye(nD)[20 - k[i]]) for i in range(5)), np.eye(nP)[x]) for x in range(nP)); f = proj(h); RP = np.kron(R, np.eye(nP) / nP)
got = [given(RP, f, np.kron(E(0), proj(np.eye(nP)[x])), 5) for x in range(nP)]; ok('a pointer: S in any state phi_x when the clock shows 0 and the pointer x is a property', [np.linalg.norm(f @ RP - RP @ f)] + [abs(np.vdot(phi[x], g @ phi[x]) / np.trace(g)) - 1 for x, g in enumerate(got)], 0)

# facts: what is recorded in each of two separate parts commutes, what has one record need not
flat = np.eye(2).ravel() / math.sqrt(2); sig = [np.array([[0, 1], [1, 0]]), np.diag([1, -1])]; ok('one spin of a singlet: two outcomes that exclude each other, and both have a record', [np.linalg.norm(np.kron(p, np.eye(2)) @ flat - np.kron(np.eye(2), p.T) @ flat) for p in ((np.eye(2) + s) / 2 for s in sig)], 0)

X, Z, I2 = np.array([[0, 1], [1, 0.]]), np.diag([1., -1]), np.eye(2); five = lambda d: kron(*[d.get(i, I2) for i in range(5)])   # a spin 0 and the spins 1 to 4 on a square
gen = [five({0: Z, 1: Z, 2: Z}), five({0: X, 1: X, 3: X}), five({1: X, 2: X, 3: X, 4: X}), five({1: Z, 2: Z, 3: Z, 4: Z}), five({1: Z, 3: Z})]; code = reduce(np.matmul, [(np.eye(32) + g) / 2 for g in gen]); code = np.linalg.eigh(code)[1][:, -1]
same = lambda a, b: np.linalg.norm((a - b) @ code); ok('facts need one division of the world: Z of a spin recorded in 12 and in 34, X in 13 and in 24', [same(five({0: Z}), five({1: Z, 2: Z})), same(five({0: Z}), five({3: Z, 4: Z})), same(five({0: X}), five({1: X, 3: X})), same(five({0: X}), five({2: X, 4: X}))], 0)
cz, cx = (np.eye(32) + five({0: Z})) / 2, (np.eye(32) + five({0: X})) / 2; ok('  and the two exclude each other', np.linalg.norm((cz @ cx - cx @ cz) @ code), .5)

# Theorem 3(d): records that are not perfect
top = [0, 0]
for _ in range(20000):
    n = rng.integers(2, 6); p = np.exp(-rng.uniform(0, rng.choice([.2, 2, 8]), n)); p /= p.sum(); r = np.diag(np.sqrt(p)); v = haar(n)[:, :rng.integers(1, n)]; a_ = v @ dag(v); mode = rng.integers(3)
    h = a_ if mode == 0 else (lambda x: x + dag(x))(r @ a_ @ np.linalg.inv(r)) / 2 if mode == 1 else a_ + .1 * (lambda x: x + dag(x))(rng.normal(size=(n, n)))
    u = np.linalg.eigh(h)[1][:, -v.shape[1]:]; x = a_ @ r - r @ u @ dag(u); t = rng.choice([.1, .5, 1, 3, 10]); U = np.diag(np.exp(1j * np.log(p) * t)); f0 = np.trace(a_ @ r @ r).real; s = a_ @ r @ r @ a_ / f0; lim = math.sqrt(1 + t * t) * np.linalg.norm(x)
    top = np.maximum(top, [np.linalg.norm((U @ a_ - a_ @ U) @ r) / (2 * lim), abs(np.linalg.eigvalsh(U @ s @ dag(U) - s)).sum() / (4 * lim / math.sqrt(f0))])
ok('Theorem 3(d): the bound for any record holds in 20000 random cases', max(top) <= 1); print('     largest part of the limit, for |[U,a] rho^1/2| and for the trace norm:', np.round(top, 3))
S3 = np.array([0, .33, .71]); cl = .1; near = np.rint(S3 / cl).astype(int); mD = 40; c3 = haar(3)[:, 0]; h = sum(c3[i] * np.kron(np.eye(3)[i], np.eye(mD)[20 - near[i]]) for i in range(3)); Rn = np.kron(state(np.diag(S3)), state(cl * np.diag(np.arange(mD)))); f = proj(h); F = np.trace(f @ Rn).real; e = [given(Rn, f, proj(np.exp(-1j * cl * np.arange(mD) * t)) , 3) / F for t in (0., 2.)]; U = np.diag(np.exp(-2j * S3))
e = [x / np.trace(x).real for x in e]; gap = abs(np.linalg.eigvalsh(e[1] - U @ e[0] @ dag(U))).sum(); ok('  levels of S that do not fit: the state of S at a given reading, normalized, follows the law within eps |t|', 1e-4 < gap <= cl * 2)

# correlated system and clock: the deviation is at most 2 |V| t
KSD = np.kron(np.diag([0, .4]), np.eye(8)) + np.kron(np.eye(2), .4 * np.diag(np.arange(8))); X8 = np.diag(np.ones(7), 1); Rc = state(KSD + .02 * np.kron(np.array([[0, 1], [1, 0]]), X8 + X8.T)); red = Rc.reshape(2, 8, 2, 8); KK = np.kron(-fun(np.einsum('iaja->ij', red), np.log), np.eye(8)) + np.kron(np.eye(2), -fun(np.einsum('iaib->ab', red), np.log)); V2 = -fun(Rc, np.log) - KK; V2 = V2 - np.eye(16) * (np.linalg.eigvalsh(V2)[[0, -1]].mean()); w8 = np.linalg.eigh(Rc)[1]; dev = []
for i in range(16): a_ = proj(w8[:, i]); U0 = flow(KK, 3.); dev.append(abs(np.linalg.eigvalsh(U0 @ a_ @ dag(U0) - a_)).sum())
ok('correlated system and clock: deviation at most 2 |V| t', 1e-3 < max(dev) <= 2 * np.linalg.norm(V2, 2) * 3)
MI = lambda r: -sum(x * math.log(x) for x in np.linalg.eigvalsh(r) if x > 1e-15); info = MI(np.einsum('iaja->ij', red)) + MI(np.einsum('iaib->ab', red)) - MI(Rc); print('     mutual information %.1e, |V| = %.3f' % (info, np.linalg.norm(V2, 2)))

# two clocks
m = 5; e = np.arange(m) * .1; tot = (e[:, None, None] + e[None, :, None] + e[None, None, :]).ravel(); a2 = np.zeros((m**3,) * 2, complex)
for x in set(np.round(tot, 9)): i = np.where(np.isclose(tot, x))[0]; u = haar(len(i))[:, :max(1, len(i) // 2)]; a2[np.ix_(i, i)] = u @ dag(u)
q = lambda t: proj(np.exp(-1j * e * t)); two = lambda t1, t2: given(np.diag(np.exp(-tot)), a2, np.kron(q(t1), q(t2)), m); U = np.diag(np.exp(-1j * e * 7))
ok('two clocks: S evolves if both advance by the same time', two(10., 8.), U @ two(3., 1.) @ dag(U)); ok('  and not by this law if one clock is left behind', np.linalg.norm(two(10., 1.) - U @ two(3., 1.) @ dag(U)) > 1e-3 * np.trace(two(3., 1.)).real)

# the example of three spins, and the generator after an outcome
sx = [np.array([[0, 1], [1, 0]], complex) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5]).astype(complex)]
c = .05; J = math.log((1 + 3 * c) / (1 - c)); r3 = kron(np.eye(2) / 2, np.eye(4) / 4 - c * sum(np.kron(x, x) for x in sx)); K3 = -fun(r3, np.log); w, Q = np.linalg.eigh(K3); lev = np.rint((w - w[0]) / J).astype(int)
ok('three spins: -ln rho_S has the two levels 0 and J', np.sort(w - w[0]), [0, 0] + [J] * 6)
s12 = np.array([0, 1, -1, 0]) / math.sqrt(2); start = np.kron(s12, [1, 0]); d = 12; h = sum((dag(Q) @ start)[i] * np.kron(Q[:, i], np.eye(d)[6 - lev[i]]) for i in range(8)); f = proj(h); RD = state(J * np.diag(np.arange(d))); R3 = np.kron(r3, RD)
ok('  the relation to the clock is a property', f @ R3, R3 @ f); P = np.kron(np.outer(s12, s12), np.eye(2)); clock = lambda t: proj(np.exp(-1j * np.arange(d) * t))
ok('  fraction with 1 and 2 in a singlet when the clock shows t: 1 - 3/4 sin^2(Jt/2)', [np.trace(given(R3, f, clock(t), 8) @ P).real / np.trace(given(R3, f, clock(t), 8)).real for t in (0, 1, math.pi, 5)], [1 - .75 * math.sin(t / 2)**2 for t in (0, 1, math.pi, 5)])
ln = lambda m: (lambda e, u: u @ np.diag(np.where(e > 1e-13, np.log(np.maximum(e, 1e-300)), 0)) @ dag(u))(*np.linalg.eigh(m)); K = -ln(R); diff = -ln(a @ R @ a) - a @ K @ a
ok('Eq. (samegenerator): with the property a, -ln rho is the same on S and D together', diff, np.trace(diff) / np.trace(a) * a, 1e-7)

# a part S = (x, y) of a region P = (x, y, z) and a clock: relations recorded outside of P and D, and those recorded outside of S and D only
gap, m = .4, 4; KP = gap * np.kron(np.diag([0, 1]), np.eye(4)) + 1.3 * np.kron(np.eye(2), sum(np.kron(x, x) for x in sx)) + .7 * kron(np.eye(2), np.diag([0, 1]), np.eye(2)); rP = state(KP); rS = np.einsum('iaja->ij', rP.reshape(4, 2, 4, 2)); KSS = -fun(rS, np.log); own = np.linalg.eigvalsh(KSS); KDD = np.diag(np.concatenate([gap * np.arange(m), (own[1] - own[0]) * np.array([.5, 1.5]) + 7])); rD = state(KDD); nD_ = m + 2
def relations(rho, extra):  # all operators a of S and D with [a x 1, rho] = 0
    basis = np.eye((4 * nD_)**2).reshape(-1, 4 * nD_, 4 * nD_); cols = []
    for a in basis:
        A = a.reshape(4, nD_, 4, nD_); A = np.einsum('iajb,cd->icajdb', A, np.eye(extra)).reshape(4 * extra * nD_, -1); cols.append((A @ rho - rho @ A).ravel())
    w, v = np.linalg.eigh(np.array(cols) @ np.array(cols).conj().T); return [np.tensordot(v[:, i].conj(), basis, 1) for i in np.where(w < 1e-18)[0]]
def moved(a, t, larger):  # by how much the state of S differs from that at t = 0 moved by the flow of P or of S
    v = np.ones(nD_) / math.sqrt(nD_); E0, Et = proj(v), proj(np.exp(-1j * np.diag(KDD) * t) * v); f = lambda r, E, k: np.einsum('iajb,ba->ij', (np.einsum('iajb,cd->icajdb', a.reshape(4, nD_, 4, nD_), np.eye(k)).reshape(4 * k * nD_, -1) @ np.kron(r, rD)).reshape(4 * k, nD_, 4 * k, nD_), E)
    if not larger: U = flow(KSS, t); return np.linalg.norm(f(rS, Et, 1) - U @ f(rS, E0, 1) @ dag(U))
    U = flow(KP, t); part = lambda y: np.einsum('iaja->ij', y.reshape(4, 2, 4, 2)); return np.linalg.norm(part(f(rP, Et, 2)) - part(U @ f(rP, E0, 2) @ dag(U)))
outer, inner = relations(np.kron(rP, rD), 2), relations(np.kron(rS, rD), 1)
ok('Corollary: for relations recorded outside of the larger region its flow and that of the part agree', max(moved(a, 2.7, w) for a in outer for w in (0, 1)), 0); ok(f'  and only the flow of the part holds for those recorded within it ({len(outer)} and {len(inner)} relations)', [max(moved(a, 2.7, 0) for a in inner) < 1e-9, max(moved(a, 2.7, 1) for a in inner) > 1e-3], True)

# two connected frames with two spins each: known partners leave no levels, the connection alone does
sg = np.array([0, 1, -1, 0]) / math.sqrt(2); pair = lambda i, j: (lambda T: T.transpose(np.argsort([i, j] + [m for m in range(4) if m not in (i, j)])))(np.multiply.outer(sg.reshape(2, 2), sg.reshape(2, 2)))
known = pair(0, 2); other = pair(0, 3)
red2 = lambda T, keep: (lambda A: A @ dag(A))(np.transpose(T, keep + [m for m in range(4) if m not in keep]).reshape(4, 4)); SS = sum(np.kron(x, x) for x in sx)
ok('known partners: every part of the four spins has equal levels', [np.ptp([e for e in np.linalg.eigvalsh(red2(known, [i, j])) if e > 1e-12]) for i, j in itertools.combinations(range(4), 2)], 0)
mean = lambda keep: (red2(known, keep) + red2(other, keep)) / 2
r = mean([0, 2]); e = np.sort(np.linalg.eigvalsh(r)); ok('  two connected frames of two spins, mean over the arrangements: correlation 1/2 and coupling ln 5', [-4 / 3 * np.trace(r @ SS).real, math.log(e[-1] / e[0])], [1 / 2, math.log(5)])
ok('  the spins of one frame are in all their states with the same probability', mean([0, 1]), np.eye(4) / 4)

# whole pairs: a pure state that is even under the exchange of the pairs of a frame, with each species in the mean over the arrangements
def whole(frames, links):
    k = sum(frames); sets = np.split(np.arange(k), np.cumsum(frames)[:-1]); v = np.ones(()); move = lambda p, x: x.reshape((2,) * k + x.shape[1:]).transpose(list(p) + list(range(k, k + x.ndim - 1))).reshape(x.shape)
    for _ in links: v = np.multiply.outer(v, sg.reshape(2, 2))
    v = v.transpose(np.argsort(sum(links, ()))).ravel(); G = [sum(map(list, p), []) for p in itertools.product(*[itertools.permutations(x) for x in sets])]
    rho = sum(np.outer(move(g, v), move(g, v)) for g in G) / len(G); psi = fun(rho, lambda x: np.sqrt(np.maximum(x, 0))).real; even = max(np.linalg.norm(move(g, move(g, psi).T).T - psi) for g in G); K = frames[0]; x = psi.reshape(2**K, -1, 2**K, 2**(k - K)); r = np.einsum('iajb,kalb->ijkl', x, x).reshape(4**K, 4**K)
    return even, np.linalg.norm(psi @ psi.T - rho), np.linalg.matrix_rank(r, 1e-9), np.linalg.norm(np.einsum('iaja->ij', r.reshape(2**K, 2**K, 2**K, 2**K)) - np.eye(2**K) / 2**K)
found = [whole(*x) for x in (((2, 2), [(0, 2), (1, 3)]), ((3, 3), [(0, 3), (1, 4), (2, 5)]), ((2, 2, 2), [(0, 2), (1, 4), (3, 5)]))]
ok('whole pairs: the state is even under the exchange of pairs, and each species is in the mean over the arrangements', [x[i] for x in found for i in (0, 1, 3)], 0, 1e-6); ok('  the whole pairs of a frame have only the (K+1)(K+2)(K+3)/6 even states', [x[2] for x in found], [math.comb(k + 3, 3) for k in (2, 3, 2)])

# an outcome of the complement that is no record belongs to a moment
root = fun(np.kron(state(KS), np.eye(1)), np.sqrt); g, b = proj(haar(5)[:, 0]), proj(haar(5)[:, 1]); freq = lambda g, b: np.trace(dag(root) @ g @ root @ b.T).real; U = flow(KS, 1.7)
ok('any outcome b: nothing changes if it is shifted together with the part, and something does if it is not', [np.isclose(freq(U @ g @ dag(U), U.conj() @ b @ U.T), freq(g, b)), np.isclose(freq(U @ g @ dag(U), b), freq(g, b))], [True, False])

# levels of S that do not fit those of the clock
worst = []
for eps in (.2, .1, .05):
    top = 0
    for _ in range(200):
        x = np.sort(rng.uniform(0, 1.5, 3)); x -= x[0]; near = np.rint(x / eps).astype(int); c3 = haar(3)[:, 0]; tot = x + eps * (40 - near); p = abs(c3)**2; top = max(top, 2 * (p @ np.exp(-tot) - (p @ np.exp(-tot / 2))**2) / (p @ np.exp(-tot)))
    worst.append(top / eps**2)
ok('levels that do not fit: property and record disagree in at most eps^2/8 of the cases', max(worst) <= .125 * 1.02); print('     largest of 600 random cases, in units of eps^2:', np.round(worst, 4))
print('evolution relative to a clock: ' + ('all statements hold' if not bad else f'{bad} FAILED')); raise SystemExit(bool(bad))
