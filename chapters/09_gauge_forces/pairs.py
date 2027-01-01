"""The strength of the forces from the exchange of single pairs of spins (Sec. The coupling)."""
import itertools, math
from math import comb
import numpy as np
sg = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
on = lambda m, i, k: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(k - i - 1)))
bad = 0
def check(name, a, b, tol=1e-9):
    global bad; ok = np.allclose(a, b, atol=tol, rtol=0); bad += not ok; print("ok  " if ok else "NO  ", name)
for K in (2, 3, 4):                                                                             # added spin 0, the free spins 1 to K of the patch
    k = K + 1; J = [sum(on(s, b, k) for b in range(1, k)) / 2 for s in sg]; T = [j + on(s, 0, k) / 2 for j, s in zip(J, sg)]
    size = lambda v: (lambda w, u: u @ np.diag(np.sqrt(1 + 4 * w)) @ u.conj().T)(*np.linalg.eigh(sum(a @ a for a in v)))
    n, e = size(J), size(T) - size(J); y = np.eye(2**k) + 2 * sum(on(s, 0, k) @ j for s, j in zip(sg, J))
    check(f"K = {K}: the size changes by one, up or down", e @ e, np.eye(2**k)); check("   the exchange with all spins is the size of the patch times this change", y, n @ e)
    check("   mean square 1 + 3K for spins without correlations", np.trace(y @ y).real / 2**k, 1 + 3 * K)
K = 860; p = {K - 2 * i + 1: (comb(K, i) - (comb(K, i - 1) if i else 0)) * (K - 2 * i + 1) for i in range(K // 2 + 1)}; N = sum(p.values()); m = lambda f: float(sum(f(k) * v for k, v in p.items()) / N)
check("860 independent spins: mean of n 46.8, root of the mean of n^2 50.8", [m(lambda k: k), math.sqrt(m(lambda k: k * k))], [46.8, 50.8], 6e-2)
j3 = [sum(on(s, i, 3) for i in range(3)) / 2 for s in sg]; w, v = np.linalg.eigh(sum(a @ a for a in j3)); low = v[:, w < 1]; two = np.kron(low, low)
nine = .5 * sum(on(s, a, 6) @ on(s, 3 + b, 6) for s in sg for a in range(3) for b in range(3)); tot = 2 * sum(np.kron(a, a) for a in j3)
check("two sites: the nine exchanges of their A spins are one of the total spins", nine, tot); check("   it does not lead out of the lowest total spin", nine @ two, two @ (two.conj().T @ nine @ two))
P = lambda i, j: .5 * (np.eye(16) + sum(on(s, i, 4) @ on(s, j, 4) for s in sg)); A, B = P(0, 1), P(2, 3); C = (np.eye(16) - A) @ (np.eye(16) - B) / 4
check("two full sites: P_A + P_B - 1 = P_A P_B - 4 C_A C_B", A + B - np.eye(16), A @ B - 4 * C); check("   both kinds closed is even under the exchange of both", A @ B @ C, C)
def gens(d):
    for a, b in itertools.combinations_with_replacement(range(d), 2):
        t = np.zeros((d, d), complex)
        if a == b: t[a, a] = 2**-.5; yield t
        else: t[a, b] = t[b, a] = .5; yield t; t = np.zeros((d, d), complex); t[a, b], t[b, a] = -.5j, .5j; yield t
for d in (2, 4): check(f"exchange of {d} internal states = 2 sum of T x T", 2 * sum(np.kron(t, t) for t in gens(d)), np.eye(d * d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d * d, d * d))
z = (np.eye(4) / 2).reshape(-1); PA = np.kron(.5 * (np.eye(4) + sum(np.kron(s, s) for s in sg)), np.eye(4)); check("full site and type L: the exchange has no matrix element with all pairs whole", z @ (PA - .5 * np.eye(16)) @ z, 0)
def lowest(k):
    """k spins in their lowest total spin: spins x total spin x internal state"""
    jj = [sum(on(s, i, k) for i in range(k)) / 2 for s in sg]; w, v = np.linalg.eigh(sum(a @ a for a in jj)); q = v[:, w < (1e-6 if k % 2 == 0 else 1)]
    if k % 2 == 0: return q.reshape(2**k, 1, -1)
    e, u = np.linalg.eigh(q.conj().T @ jj[2] @ q); top = q @ u[:, e > 0]; return np.stack([top, (jj[0] - 1j * jj[1]) @ top], 1)
sing = np.array([[0, 1], [-1, 0]]) / math.sqrt(2)
def absorb(turn):
    """A site of type L (its A spins 0 to 2) takes up a quantum: the block b closes with the site, the total spin of the block a, closed on that of b and turned, is left."""
    t = lowest(3); c = np.array([[1.]])
    for _ in range(3): c = np.kron(c, sing)
    return np.einsum('xy,xsb,yuc,rs->rubc', c, t.conj(), t, turn @ sing)
w_ = absorb(np.eye(2))
for s in sg: check("a filled mode does not change the strength", np.einsum('rubc,rubd->cd', absorb(s).conj(), absorb(s)), np.einsum('rubc,rubd->cd', w_.conj(), w_))
rg = np.random.default_rng(2); turn_ = lambda d: np.linalg.qr(rg.normal(size=(d, d)) + 1j * rg.normal(size=(d, d)))[0]
for d in (2, 4): check(f"one state of two blocks with {d} internal states does not depend on the basis", d * d - np.linalg.matrix_rank(np.vstack([np.kron(u.conj(), u) - np.eye(d * d) for u in (turn_(d) for _ in range(6))]), tol=1e-9), 1)
def overlap(b_, shared):
    """The block b closes with a site of its type, singlet by singlet. b_: its A and B spins. shared: is the total spin of this species closed on that of the block that stays? Amplitude in front of a unitary matrix on the internal states."""
    out = 1.
    for k, s in zip(b_, shared):
        t = lowest(k); n, m = t.shape[1:]; c = np.array([[1.]])
        for _ in range(k): c = np.kron(c, sing)
        close = np.einsum('xy,xsb,yuc->subc', c, t.conj(), t.conj()); op = np.einsum('rs,subc->rubc', sing, close) if s else close
        out *= math.sqrt((abs(op)**2).sum() / (m * (n if s else 1)))                              # shared: the site keeps its spin, a number times the unit operator; else: one normalized singlet
    return out
w_l, q_l, q_f, g_f = overlap((3, 2), (1, 0)), overlap((3, 2), (1, 0)), overlap((3, 3), (1, 0)), overlap((3, 3), (1, 1))
check("overlaps 1/8 for a W and a quark at type L and for a quark at a full site, 1/16 for a gluon", [w_l, q_l, q_f, g_f], [1 / 8, 1 / 8, 1 / 8, 1 / 16])
check("   times the number of shared species they are equal", [1 * w_l, 1 * q_l, 1 * q_f, 2 * g_f], [1 / 8] * 4)
n_ = [1.5 * (4 * math.sqrt(math.pi) / 3)**(2**k) for k in range(5)]
check("the same argument at level 3 gives 1/1459; with 1/46.79 the energy would be 31 times too large", [n_[2], n_[3], n_[3] / n_[2]], [46.79, 1459.4, 31.19], .1)
# The block theorem and Lemma exchange. Phi for 8 pairs as a matrix: rows are the A spins, columns the B spins of the same pairs
N = 8; tot = [sum(on(s, i, N) for i in range(N)) / 2 for s in sg]; w, v = np.linalg.eigh(sum(a @ a for a in tot)); v = v[:, w < 1e-6]; Phi = (v @ v.conj().T).real / math.sqrt(v.shape[1])
def moved(p):
    """index of the states after the spin at the position i has gone to p[i]"""
    x = np.arange(2**N); y = sum(((x >> (N - 1 - i)) & 1) << (N - 1 - p[i]) for i in range(N)); back = np.empty_like(y); back[y] = x; return back
def site(ks):
    j = [sum(on(s, i, N) for i in ks) / 2 for s in sg]; w, u = np.linalg.eigh(sum(a @ a for a in j)); u = u[:, abs(w - .75) < 1e-6]; return j, (u @ u.conj().T).real
(jx, qx), (jy, qy) = site((0, 1, 2)), site((3, 4, 5)); Q = qx @ qy; T = Q / 2 + 2 * sum(a @ b for a, b in zip(jx, jy)).real @ Q          # T: exchange of the two total spins of one species
unit = lambda m: m / math.sqrt(float((abs(m)**2).sum())); number, off = {0: set(), 1: set(), 2: set(), 3: set()}, 0
for pi in itertools.permutations(range(6)):                                                     # the partner of the A spin i is the B spin at the position pi[i]; sites 0 to 2 and 3 to 5
    G = unit(Q @ Phi[:, moved(list(pi) + [6, 7])] @ Q); found = 0
    for a, b in itertools.product(itertools.permutations(range(3)), repeat=2):                  # correspondence of the A and of the B spins of the two sites
        ea, eb = [3 + a[i] for i in range(3)] + [a.index(i) for i in range(3)] + [6, 7], [3 + b[i] for i in range(3)] + [b.index(i) for i in range(3)] + [6, 7]
        if any(pi[ea[i]] != eb[pi[i]] for i in range(6)): continue                              # partners go over into partners
        found += 1; whole = G[moved(ea)][:, moved(eb)]; dirs = T @ G @ T; off = max(off, abs(whole - G).max(), abs(dirs - G).max(), abs(T @ whole @ T - G).max())
    number[sum(k > 2 for k in pi[:3])].add(found)
check("two full sites, all 720 ways in which their A and B spins belong together: with partners into partners the exchange of the sites, of the total spins and of the internal states is 1", off, 0)
check("   correspondences of this kind for 0, 1, 2, 3 divided pairs: 6, 2, 2, 6", [sorted(number[k]) for k in range(4)], [[6], [2], [2], [6]])
def trade(d): return np.eye(d * d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d * d, d * d)
six = np.arange(64).reshape([2] * 6); all_ = np.eye(64)[six.transpose(3, 4, 5, 0, 1, 2).ravel()]; f3 = lowest(3); f3 = np.stack([f3[:, k, :] / np.linalg.norm(f3[:, k, 0]) for k in (0, 1)], 1)     # spins x total spin x internal state
b2 = np.einsum('xia,yjb->xyijab', f3, f3).reshape(64, 16); on_b = lambda m: b2.conj().T @ m @ b2
check("two sites of type L: the nine exchanges are the exchange of the total spins less 1/2, and do nothing to the internal states", on_b(nine), np.kron(trade(2) - np.eye(4) / 2, np.eye(4)))
check("   the complete exchange of the blocks is that of the total spins times that of the internal states", on_b(all_), np.kron(trade(2), trade(2)))
check("   the nine exchanges commute with the permutations of the spins within a site", [nine @ m - m @ nine for m in (.5 * (np.eye(64) + sum(on(s, i, 6) @ on(s, i + 1, 6) for s in sg)) for i in (0, 1, 3, 4))], np.zeros((4, 64, 64)))
law, rng_ = A + B - np.eye(16), np.random.default_rng(1); at = lambda q: (q[0] * np.eye(2) + 1j * sum(x * s for x, s in zip(q[1:], sg))) / math.sqrt(2); both = lambda x, y: np.einsum('ik,jl->ijkl', at(x), at(y)).ravel(); res = []
for _ in range(100): x, y = rng_.normal(size=(2, 4)); x, y = x / np.linalg.norm(x), y / np.linalg.norm(y); res.append([abs(np.vdot(both(x, y), law @ both(x, y))), abs(np.vdot(both(y, x), law @ both(x, y)) - 1 + (x @ y)**2)])
check("full sites at 100 pairs of places: without an exchange of the places the mean is 0, the amplitude for it is 1 - (x.y)^2", np.max(res), 0)
check("   at orthogonal places the law exchanges the two sites and does nothing else", [law @ both(np.eye(4)[i], np.eye(4)[j]) - both(np.eye(4)[j], np.eye(4)[i]) for i in range(4) for j in range(4) if i != j], np.zeros((12, 16)))
check("a site whose total spins are in singlets elsewhere: nothing is left on the other site", np.einsum('axbyuxvy->abuv', law.reshape([2] * 8)), np.zeros([2] * 4)); check("   by the first term alone 1/4 would be left", np.einsum('axbyuxvy->abuv', (A @ B).reshape([2] * 8)).reshape(4, 4) / 4, np.eye(4) / 4)
for d in (2, 4): g_, one_ = list(gens(d)), np.eye(d); on3 = lambda t: (np.kron(np.kron(t, one_), one_), np.kron(np.kron(one_, t), one_), np.kron(np.kron(one_, one_), t)); check(f"three charges of U({d}): the square of the sum has 2 T x T for each two, which is their exchange", sum(sum(on3(t)) @ sum(on3(t)) for t in g_), 3 * d / 2 * np.eye(d**3) + sum(2 * sum(on3(t)[i] @ on3(t)[j] for t in g_) for i, j in ((0, 1), (0, 2), (1, 2))))
def two_fields(r, R, far):
    """energy of two equal charges of the extension R at the distance r: vector and scalar field, and the scalar at the charges, with its value `far` at large distance"""
    return 2 * .5 * (2 / R + 2 / r) + 2 * (far - 1 / R - 1 / r)
check("two equal charges: with the scalar given at large distance no force, with the scalar zero at the charges 2/r", [two_fields(5, 1, 3) - two_fields(50, 1, 3), two_fields(5, 1, 1 + 1 / 5) - 2, two_fields(50, 1, 1 + 1 / 50) - 2], [0, 2 / 5, 2 / 50])
low_ = np.linalg.eigh(sum(a @ a for a in j3)); low_ = low_[1][:, low_[0] < 1]; red = lambda m: low_.conj().T @ m @ low_
def closed(ms):
    """the operators ms without their traces, closed under commutators: a basis"""
    rank = lambda x: np.linalg.matrix_rank(np.array([np.concatenate([m.real.ravel(), m.imag.ravel()]) for m in x]), tol=1e-9); out = []
    for m in ms:
        m = m - np.trace(m) / 4 * np.eye(4)
        if rank(out + [m]) > len(out): out.append(m)
    first, more = len(out), True
    while more:
        more = False
        for a, b in itertools.combinations(list(out), 2):
            c = 1j * (a @ b - b @ a)
            if rank(out + [c]) > len(out): out.append(c); more = True
    return first, out
first, ten = closed([red(on(s, k, 3) / 2) for k in range(3) for s in sg]); alone = lambda x: len(x) - np.linalg.matrix_rank(np.concatenate([(lambda m: np.concatenate([m.real, m.imag]))(np.array([(b @ red(j) - red(j) @ b).ravel() for b in x]).T) for j in j3]), tol=1e-9)
triple = red(sum(e * on(sg[a], 0, 3) @ on(sg[b], 1, 3) @ on(sg[c], 2, 3) for a, b, c, e in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1))) / 8)
check("turns of single spins at a site: 9 of 15 operators, 10 with their commutators, of which 1 acts on the internal states alone", [first, len(ten), alone(ten)], [9, 10, 1])
check("   it is the triple product of the three spins", [len(closed(ten + [triple])[1]), max(abs(triple @ red(j) - red(j) @ triple).max() for j in j3) < 1e-12, abs(triple).max() > .1], [10, True, True])
left = (n_[3] / n_[2])**3 / 4                                                                   # one unpaired spin for the volume 2 pi^2 R_2^3, half of them A
check("7588 unpaired spins of each species that level 2 leaves in the first patch, and 860 supply the energy 1/2R with 1/n_2", [left, math.pi * n_[2]**2 / 8], [7588, 860], .6)
check("with 1/n_3 added to the forces 1/alpha would be 45.3", 1 / (1 / n_[2] + 1 / n_[3]), 45.3, .05)
check("the 16 states of one entry do not make the coupling run", sum(comb(4, k) * (-1)**k * (1 / 12 - (k / 2 - 1)**2) for k in range(5)), 0)
# Sec. "Which spins carry the force"
def two(i, j, N): o = lambda x, k: np.kron(np.kron(np.eye(2**k), x), np.eye(2**(N - 1 - k))); return sum(o(x, i) @ o(x, j) for x in (np.array([[0, 1], [1, 0]], complex) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5]).astype(complex)))
sp_ = []
for K_ in (1, 2, 3, 4): Y_ = sum(2 * two(0, b, K_ + 1) for b in range(1, K_ + 1)); sp_.append(2 * math.sqrt(np.trace(Y_ @ Y_).real / 2**(K_ + 1)))
check("spin added to a frame of K pairs with their partners outside: spread sqrt(3K), n^2 = 1 + 3K", sp_, [math.sqrt(3 * k) for k in (1, 2, 3, 4)])
sg_ = np.array([0, 1, -1, 0]) / math.sqrt(2); st_ = np.kron(np.kron([1, 0], sg_), sg_); check("two couples at the same distance: nothing", sum(2 * two(0, b, 5) for b in range(1, 5)) @ st_, np.zeros(32))
Jt_ = sum(two(a, b, 6) for a in range(6) for b in range(6)); ev_, ve_ = np.linalg.eigh(Jt_); Z_ = ve_[:, abs(ev_) < 1e-9]; et_ = np.random.default_rng(1).normal(size=6)
H_ = sum((et_[a] + et_[b]) * (2 * two(a, b, 6) + np.eye(64) / 2) for a in range(6) for b in range(a + 1, 6)); M_ = Z_.conj().T @ H_ @ Z_; check("exchange that does not depend on distance: a number, for any strengths", M_, np.eye(len(M_)) * et_.sum())
check("the field of the axes of a patch, 1/2 for each of the n^2/3 spins with partners outside, has the strength 1/n_3 at level 2, and the same at every level", [n_[k + 1] / (2 * n_[k]**2 / 3) for k in range(4)], [1.] * 4)
print("all checks hold" if not bad else f"{bad} fail"); assert not bad
