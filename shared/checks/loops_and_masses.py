"""The mass numbers from loops: tested.   python3 loops_and_masses.py   (a second, needs numpy)
1  one species of a site: its two ways are the two tables of four spins, and all traces are loops      2  lepton = Phi of four pairs, quark = the rest
3  the numbers of the masses and the charges      4  the charged leptons: one drawing, summed over the three pairs, against chapter 13
5  the second term of the quarks: the same drawing at one pair, against chapter 14      6  the first family
7  one angle: both drawings are one rotation, and whether the pair is told is the only difference
8  a told pair: closed or open in the family and at the site alike, and nothing tells which
9  the side to which it turns, and why it is that of the leptons"""
import itertools, sys
from fractions import Fraction as F
import numpy as np
ok = [0, 0]
def check(t, c): ok[0] += bool(c); ok[1] += 1; print(('PASS ' if c else 'FAIL ') + t)

# --- 1. tables of four spins 0 1 2 3 with lines from {0, 2} to {1, 3}: (01)(23) and (03)(12). A loop counts 2, a table has the norm 1: overlap 2^(loops - 2)
T = [{0: 1, 1: 0, 2: 3, 3: 2}, {0: 3, 3: 0, 1: 2, 2: 1}]
def loops(t, u):
    seen, n = set(), 0
    for s in range(4):
        if s not in seen:
            n += 1; x = s
            while x not in seen: seen.add(x); y = t[x]; seen.add(y); x = u[y]
    return n
mul = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(2)) for j in range(2)] for i in range(2)]; tr = lambda a: a[0][0] + a[1][1]; tp = lambda a: [list(r) for r in zip(*a)]
add = lambda *t: [[sum(c * a[i][j] for c, a in t) for j in range(2)] for i in range(2)]; I = [[F(1), F(0)], [F(0), F(1)]]
G = [[F(2)**(loops(t, u) - 2) for u in T] for t in T]; d = G[0][0] * G[1][1] - G[0][1]**2; Gi = [[G[1][1] / d, -G[0][1] / d], [-G[1][0] / d, G[0][0] / d]]
def C(a, b):                                                              # joins two lines with the factor 1/2 (rule 2), columns: what a table goes over to
    m = [[F(0)] * 2 for _ in range(2)]
    for i, t in enumerate(T):
        if t[a] == b: m[i][i] = F(1)
        else: m[[k for k, u in enumerate(T) if u[a] == b][0]][i] = F(1, 2)
    return m
C1, C2 = C(0, 1), C(1, 2); C3 = add((F(3, 2), I), (-1, C1), (-1, C2))     # three spins cannot be all different: C01 + C12 + C20 = 3/2 on singlets
check('one species: tr 1 = 2, tr C = 1, tr CC\' = 1/4 for each two pairs', tr(I) == 2 and all(tr(c) == 1 and mul(c, c) == c for c in (C1, C2, C3)) and tr(mul(C1, C2)) == tr(mul(C2, C3)) == tr(mul(C1, C3)) == F(1, 4))

# --- 2. Phi of four pairs: every table of couples with one amplitude. Its mean of X_A Y_B is tr(X Y^+)/2, the four ways together have tr X tr Y
adj = lambda a: mul(Gi, mul(tp(a), G)); lepton = lambda x, y: tr(mul(x, adj(y))) / 2; quark = lambda x, y: (tr(x) * tr(y) - lepton(x, y)) / 3
def table_state(p):
    v = np.zeros((2,) * 4)
    for b in itertools.product((0, 1), repeat=2):
        i = [0] * 4
        for (x, y), z in zip(p, b): i[x], i[y] = z, 1 - z
        v[tuple(i)] = (-1)**sum(b) / 2
    return v.ravel()
ps = [((0, 1), (2, 3)), ((0, 3), (1, 2)), ((0, 2), (1, 3))]; phi = sum(np.outer(table_state(p), table_state(p)) for p in ps); phi /= np.linalg.norm(phi)
def swap(a, b): m = np.arange(16).reshape((2,) * 4); return np.eye(16)[np.swapaxes(m, a, b).ravel()]
c = lambda a, b: (np.eye(16) - swap(a, b)) / 2; mean = lambda x, y: (phi * (x @ phi @ y.T)).sum()
P = lambda m: add((1, I), (-2, m)); words = {'1': (I, np.eye(16)), 'C': (C1, c(0, 1)), "CC'": (mul(C1, C2), c(0, 1) @ c(1, 2)), 'P': (P(C1), swap(0, 1)), "PP'": (mul(P(C1), P(C2)), swap(0, 1) @ swap(1, 2))}
check('the lepton is Phi of four pairs: the loops agree with the state itself for all pairs of words', all(abs(float(lepton(a, b)) - mean(x, y)) < 1e-12 for a, x in words.values() for b, y in words.values()))

# --- 3. the numbers
show = [('exchange of two pairs', P(C1)), ('a third of a turn', mul(P(C1), P(C2))), ('singlets in both species', C1), ('singlets at two places', mul(C1, C2))]
num = {n: (lepton(m, m), quark(m, m)) for n, m in show}; print('   ' + '; '.join(f'{n}: {a}, {b}' for n, (a, b) in num.items()))
check('lepton and quark: 1, -1/3; 1, 0; 1/2, 1/6; 1/8, -1/48', [num[n] for n, _ in show] == [(1, F(-1, 3)), (1, 0), (F(1, 2), F(1, 6)), (F(1, 8), F(-1, 48))])
kl, kq = num['exchange of two pairs']; half = lambda k: (1 + k * k) / 2; charge = lambda up, k: (up - k) / 2
check('half an exchange 1 and 5/9, the top 1 - kappa = 4/3 and nothing for a neutrino, charges 0, -1, 2/3, -1/3', (half(kl), half(kq), 1 - kq, 1 - kl) == (1, F(5, 9), F(4, 3), 0) and [charge(u, k) for k in (kl, kq) for u in (1, -1)] == [0, -1, F(2, 3), F(-1, 3)])

# --- 4. the family: four spins with total spin 1. One line is open, so an exchange permutes the four amplitudes of the reversed spin, and their sum is zero
s = np.array([1, 1, 1, -3]) / 12**.5; x = np.array([1, -1, 0, 0]) / 2**.5; y = np.array([1, 1, -2, 0]) / 6**.5; base = np.array([s, x, y]).T
def ex(a, b): m = np.eye(4); m[[a, b]] = m[[b, a]]; return base.T @ m @ base
one = np.eye(3); close = lambda a, b: (one - ex(a, b)) / 2; step = lambda a, b, k=1.: (one - 1j * k * ex(a, b)) / 2**.5; pairs = [(0, 1), (1, 2), (2, 0)]
draw = lambda j, sense: step(*pairs[(j + sense) % 3]) @ close(*pairs[j]) @ step(*pairs[(j + sense) % 3]).conj().T
M = {q: float(num['singlets in both species'][0]) * sum(draw(j, q) for j in range(3)) for q in (1, -1, 0)}; levels = {q: np.linalg.eigvalsh(m) for q, m in M.items()}; koide = lambda w: w.sum() / np.sqrt(np.clip(w, 0, None)).sum()**2
turn = ex(0, 1) @ ex(1, 2); book = {}
for sg in (1, -1): h = (1 + sg * 1j) / 2 * turn; k_ = (one - h - h.conj().T) / 2; book[sg] = k_ @ k_                            # chapter 13, Eq. (H), M = K^2
print('   levels of the leptons', np.round(levels[1], 6), 'Koide', round(koide(levels[1]), 9), '; with the pair\'s own exchange', np.round(levels[0], 6), round(koide(levels[0]), 6))
check('charged leptons: 1/2 x the sum over three pairs is the matrix K^2 of chapter 13, element by element, and the other sense is its mirror image', any(abs(M[1] - b).max() < 1e-12 for b in book.values()) and any(abs(M[-1] - b).max() < 1e-12 for b in book.values()) and abs(M[1] - M[-1]).max() > .1)
check('levels 0, 3/4 (1 - sqrt3/2), 3/4 (1 + sqrt3/2), so Koide\'s relation 2/3, with nothing minimized', np.allclose(levels[1], [0, .75 * (1 - 3**.5 / 2), .75 * (1 + 3**.5 / 2)]) and abs(koide(levels[1]) - 2 / 3) < 1e-12)

# --- 5. quarks: the same closing at one told pair, with the number of a quark and the pair's half exchange of family and site together (chapter 14, Eqs. (ends), (U), (N))
X, Y = np.eye(3)[1], np.eye(3)[2]; ep, em = (X + 1j * Y) / 2**.5, (X - 1j * Y) / 2**.5; kap = float(kq); g = float(num['singlets in both species'][1])
got = {}
for q, sg in (('lower', -1), ('upper', 1)):
    v = step(0, 1, kap) @ ((X + sg * Y) / 2**.5); N = g * np.outer(v, v.conj()); got[q] = sorted((abs(ep.conj() @ N @ ep), abs(em.conj() @ N @ em)))
v1 = step(0, 1, 1.) @ ((X - Y) / 2**.5); e_mu = np.linalg.eigh(M[1])[1][:, 1]; e_tau = np.linalg.eigh(M[1])[1][:, 2]; ends = sorted((abs(e_mu.conj() @ v1), abs(e_tau.conj() @ v1)))
check('second term of the quarks: 1/54 and 4/54 = 1/6 times the squares of the charges', all(np.allclose(w, [1 / 54, 4 / 54]) for w in got.values())); check('at kappa = 1 it ends in one of the two lepton states', np.allclose(ends, [0, 1]))

# --- 6. the first family closes with the fourth spin at one of three places. On the symmetric state sum_j C_4j / 2 = 1. The cross terms carry a third of a turn at the site
low = [close(3, j)[0] / 2 for j in range(3)]; upp = [(one - 2 * 0 - close(3, j))[0] / 2 for j in range(3)]; third = [float(z) for z in num['a third of a turn']]
total = sum(low); diag = lambda v: sum(a @ a for a in v); cross = lambda v: sum(a @ b for i, a in enumerate(v) for j, b in enumerate(v) if i != j)
E_low = diag(low) + np.array(third) * cross(low); E_up = diag(upp) + np.array(third) * cross(upp)
check('first family: 1 for the electron, 1/2 for the down, 1/4 for the up quark', abs(total[0] - 1) < 1e-12 and np.allclose(E_low, [1, .5]) and abs(E_up[1] - .25) < 1e-12)
# --- 7. on the two heavier families an exchange P with the number k turns a state by beta about the axis of P, sin(beta) = 2|k|/(1 + k^2). theta: angle between the state and this axis
ring = [np.array([np.cos(2 * np.pi * j / 3), np.sin(2 * np.pi * j / 3)]) for j in range(3)]; mirror = [np.eye(2) - 2 * np.outer(v, v) for v in ring]; tau = np.array([1, 1j]) / 2**.5
def share(v, k, ax): w = (np.eye(2) - 1j * k * mirror[ax]) @ v; t = abs(tau.conj() @ w)**2 / (w.conj() @ w).real; return max(t, 1 - t)
def theta(v, ax): return np.arccos(np.clip(v @ mirror[ax] @ v, -1, 1))
sinb = lambda k: 2 * abs(k) / (1 + k * k); q_ = np.random.default_rng(0); worst = 0
for _ in range(500): t, k = q_.uniform(0, np.pi), q_.uniform(-1, 1); v = np.array([np.cos(t), np.sin(t)]); worst = max(worst, abs(share(v, k, 0) - (1 + sinb(k) * np.sin(theta(v, 0))) / 2))
halfway = (ring[0] - np.array([-ring[0][1], ring[0][0]])) / 2**.5
check('one formula for both drawings: the shares of the two families are (1 +- sin(beta) sin(theta))/2', worst < 1e-12)
check('untold pair, exchange of another one: sin(theta) = sqrt3/2, the leptons; told pair, half way, its own exchange: sin(theta) = 1, the quarks with 4/5 and 1/5', abs(np.sin(theta(ring[0], 1)) - 3**.5 / 2) < 1e-12 and abs(np.sin(theta(halfway, 0)) - 1) < 1e-12 and abs(share(ring[0], 1, 1) - (1 + 3**.5 / 2) / 2) < 1e-12 and abs(share(halfway, kap, 0) - .8) < 1e-12)
ways = [np.kron(v, v) for v in (np.array([np.cos(np.pi * j / 3), np.sin(np.pi * j / 3)]) for j in range(3))]; L = np.array([1, 0, 0, 1]) / 2**.5; left = [v - (v @ L) * L for v in ways]
check('what a closing at the pair j leaves at the site: the same for the three pairs in a lepton, three different states with the overlap -1/2 in a quark', np.allclose([v @ L for v in ways], 2**-.5) and all(abs(left[i] @ left[j] / (left[i] @ left[i]) + .5) < 1e-12 for i, j in pairs))
un = float(num['singlets in both species'][0]) * sum(np.outer(v, v.conj()) for v in ((np.eye(2) - 1j * mirror[(j + 1) % 3]) @ ring[j] / 2**.5 for j in range(3))); lev, vec = np.linalg.eigh(un); five = float(half(kq))
other = [(ring[0] + z * np.array([-ring[0][1], ring[0][0]])) / 2**.5 for z in (1, -1)]; toldm = [g * np.outer(w, w.conj()) for w in ((np.eye(2) - 1j * kap * mirror[0]) @ v / 2**.5 for v in other)]
sq = {'both untold': (np.linalg.eigvalsh(five * un)**2).sum()} | {f'{n} untold, the other told': max((np.linalg.eigvalsh(five * lev[i] * np.outer(vec[:, i], vec[:, i].conj()) + t)**2).sum() for t in toldm) for i, n in enumerate(('second', 'heaviest'))}; print('   sum of squares of a lower quark: ' + ', '.join(f'{k} {v:.3f}' for k, v in sq.items()))
check('a quark can do both, and the lowest energy has the heaviest family untold and the second told', max(sq, key=sq.get) == 'heaviest untold, the other told')
# --- 8. basis closed, open for the pair in the family, by the A spins and by the B spins of the site
cl, op = np.eye(2); trip = lambda a, b, d: np.kron(np.kron(a, b), d); flip, u2 = np.diag([-1., 1.]), np.eye(2); names = np.vstack([trip(flip, flip, u2), trip(flip, u2, flip)] ) - np.vstack([np.eye(8)] * 2)
check('exchanging the two places in one species, in the family and at the site, leaves two states alone: all closed and all open', np.linalg.matrix_rank(names) == 6 and np.allclose(names @ trip(cl, cl, cl), 0) and np.allclose(names @ trip(op, op, op), 0))
rl = np.outer(np.kron(cl, cl) + np.kron(op, op), np.kron(cl, cl) + np.kron(op, op)) / 2; rq = (np.eye(4) - rl) / 3; over = lambda O, r: np.einsum('iajb,ba->ij', O.reshape(2, 4, 2, 4), r); hw = {z: (cl + z * op) / 2**.5 for z in (1, -1)}
alike = {z: (trip(cl, cl, cl) + z * trip(op, op, op)) / 2**.5 for z in (1, -1)}
check('with equal amplitudes and the sign z a quark is left at closed - z open with 1/6, half way, and the two signs give the two orthogonal ends', all(np.allclose(over(np.outer(v, v), rq), np.outer(hw[-z], hw[-z]) / 6) for z, v in alike.items()))
check('in the state of a lepton the same gives closed + z open with 1/2, the other end', all(np.allclose(over(np.outer(v, v), rl), np.outer(hw[z], hw[z]) / 2) for z, v in alike.items()))
# --- 9. the mean of |closed closed><open open| is kappa/2, that of the two diagonals (1 + kappa)/4. So kappa enters twice, by the sign of the end and by the sense of the turn, and drops out of the side
cc, oo = np.kron(cl, cl), np.kron(op, op); check('closed with closed (1 + kappa)/4, closed with open kappa/2, for lepton and quark', all(np.isclose(cc @ r @ cc, (1 + k) / 4) and np.isclose(oo @ r @ oo, (1 + k) / 4) and np.isclose(cc @ r @ oo, k / 2) for r, k in ((rl, 1), (rq, -1 / 3))))
quarter = [np.array([-v[1], v[0]]) for v in ring]; heavy = {q: np.linalg.eigh(sum((lambda w: np.outer(w, w.conj()))((np.eye(2) - 1j * mirror[(j + q) % 3]) @ ring[j]) for j in range(3)))[1][:, 1] for q in (1, -1)}
def on_tau(q, z, k): w = (np.eye(2) - 1j * k * mirror[0]) @ (ring[0] + np.sign(k) * z * quarter[0]); return abs(heavy[q].conj() @ w)**2 / (w.conj() @ w).real
ks = (1, .5, -.1, -1 / 3, -.6, -1); check('the told drawing turns to one side for every kappa: the share on the state of the tau is (1 + |sin beta|)/2 for one sign and (1 - |sin beta|)/2 for the other', all(np.isclose(on_tau(q, z, k), (1 + q * z * sinb(k)) / 2) for q in (1, -1) for z in (1, -1) for k in ks))
check('exchanging the names of the two places changes the sign and the cyclic order together, so one choice is left', all(np.isclose(on_tau(1, z, k), on_tau(-1, -z, k)) for z in (1, -1) for k in ks))
def told_sum(z): return [0.5 * np.outer(w, w.conj()) for w in ((np.eye(2) - 1j * mirror[j]) @ (ring[j] + z * quarter[j]) / 2 for j in range(3))]
check('kappa = 1: the three told drawings are one matrix, and their sum is 3/2, the sum of the lepton masses, on the state of the tau for one side and of the muon for the other', all(np.allclose(told_sum(z)[0], told_sum(z)[j]) for z in (1, -1) for j in (1, 2)) and all(np.isclose((heavy[q].conj() @ sum(told_sum(z)) @ heavy[q]).real, 1.5 if q == z else 0) and np.isclose(np.trace(sum(told_sum(z))).real, 1.5) for q in (1, -1) for z in (1, -1)))
print(f'\n{ok[0]} of {ok[1]} checks passed'); sys.exit(ok[0] != ok[1])
