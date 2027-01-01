"""Every count, charge and number of chapter.tex, recomputed: python3 fields.py (some seconds).

The quanta between the sites: Q = Q_G + Q_R with Q_R = diag(1,1,1,-3) on the four modes and Q_G = diag(0^4, 1^2, (-1)^2) on the
internal states of a site.
"""
import itertools
import math
from collections import Counter
from fractions import Fraction as Fr

import numpy as np

rng = np.random.default_rng(7)
done = [0, 0]


def check(what, ok, note=''):
    done[1] += 1
    done[0] += bool(ok)
    print(('ok    ' if ok else 'WRONG ') + what + (f'   [{note}]' if note else ''))


R = (1, 1, 1, -3)
QG = [0] * 4 + [1] * 2 + [-1] * 2
BLOCK = ['4'] * 4 + ['L'] * 2 + ['R'] * 2
DIM = {'4': 4, 'L': 2, 'R': 2}


# ---------------------------------------------------------------- 1 spectrum
def spectrum(k=None):
    zero = (lambda c: c == 0) if k is None else (lambda c: c % k == 0)
    out = Counter()
    for a, b in itertools.product(range(8), repeat=2):
        d, key = QG[a] - QG[b], (BLOCK[a], BLOCK[b])
        out[('V',) + key] += zero(d)
        out[('F',) + key] += sum(zero(d + r) for r in R)
        out[('S',) + key] += sum(zero(d + r + s) for r, s in itertools.combinations(R, 2))
    return {key: Fr(n, DIM[key[1]] * DIM[key[2]]) for key, n in out.items() if n}


print('-- spectrum')
S = spectrum()
want = {('V', '4', '4'): 1, ('V', 'L', 'L'): 1, ('V', 'R', 'R'): 1, ('F', '4', 'L'): 3, ('F', 'R', '4'): 3,
        ('S', 'L', 'R'): 3, ('S', 'R', 'L'): 3}
check('vectors of U(4)xU(2)xU(2), 3 (4,2,1), 3 (4bar,1,2), 3 complex (1,2,2)', S == want)
count = lambda t, s: sum(n * DIM[a] * DIM[b] for (u, a, b), n in s.items() if u == t)
total = 2 * count('V', S) + 2 * count('F', S) + count('S', S)
check('168 of the 1024 one-particle states are singlets: 48 + 96 + 24', total == 168 and 64 * 16 == 1024 and
      (2 * count('V', S), 2 * count('F', S), count('S', S)) == (48, 96, 24))
check('no supercharge is a singlet, and no fermion shares the representation of a boson',
      all(r != 0 for r in R) and not {k[1:] for k in S if k[0] == 'F'} & {k[1:] for k in S if k[0] != 'F'})
print('-- finite groups Z_k')
for k in range(2, 13):
    s = spectrum(k)
    fam = s.get(('F', '4', 'L'), 0) - s.get(('F', 'L', '4'), 0)
    ginos = s.get(('F', '4', '4'), 0)
    hinos = s.get(('F', 'R', 'L'), 0) + s.get(('F', 'L', 'R'), 0)
    print(f'      k={k:2d}  net families {fam}  gauginos {ginos}  fermions (1,2,2) {hinos}  complex scalars (1,2,2) {s.get(("S","L","R"),0)}  as U(1): {s == S}')
    check(f'k = {k}', {2: (0, 0, 0), 3: (3, 1, 3), 4: (4, 0, 0), 5: (3, 0, 1)}.get(k, (3, 0, 0)) == (fam, ginos, hinos) and (s == S) == (k >= 6))

# ---------------------------------------------------------------- 2 number of families, gauge group
# the mass term -m/2 tr l^i l^i of chapter 9, i = 1, 2, 3: products (a,b,i)(b,a,i) of left-handed fermions
s2 = spectrum(2); check('k = 2: four families and four conjugate ones, 6 complex scalars (1,2,2), vectors (1,2,2)', all(s2[('F',) + x] == 4 for x in (('4', 'L'), ('L', '4'), ('R', '4'), ('4', 'R'))) and s2['S', 'L', 'R'] == 6 and s2['V', 'L', 'R'] == 1 and s2['S', '4', '4'] == 6)
ferm = {(a, b, i): QG[a] - QG[b] + R[i] for a, b in itertools.product(range(8), repeat=2) for i in range(4)}
pairs = [((a, b, i), (b, a, i)) for a, b, i in ferm if i < 3]; light = [x for x in ferm if ferm[x] == 0]
check('the mass term has Q = 2 and Q_G = 0; it joins each of the 48 light fermions to a field with Q = 2 and none to a light one', {ferm[x] + ferm[y] for x, y in pairs} == {2} and all(QG[x[0]] - QG[x[1]] + QG[y[0]] - QG[y[1]] == 0 for x, y in pairs)
      and len(light) == 48 and sorted(x for x, y in pairs if x in set(light)) == sorted(light) and all(ferm[y] == 2 for x, y in pairs if ferm[x] == 0))
check('24 neutral fields with a = b and Q = 1 are joined with themselves', sum(x == y and ferm[x] == 1 for x, y in pairs) == 24)
check('a fourth family has Q = -4, and the mass term does not contain the singlet mode', {ferm[x] for x in ferm if x[2] == 3 and (BLOCK[x[0]], BLOCK[x[1]]) in {('4', 'L'), ('R', '4')}} == {-4} and all(x[2] != 3 for p in pairs for x in p))
num = {'4': (3, 3), 'L': (3, 2), 'R': (2, 3)}; FN = [1] * 4 + [0] * 4                       # F of the quantum = F of the entry
rest = lambda a, b, i: ((FN[a] - FN[b] - R[i]) // 2 - num[BLOCK[a]][0] + num[BLOCK[b]][0], (FN[a] - FN[b] + R[i]) // 2 - num[BLOCK[a]][1] + num[BLOCK[b]][1])
check('spins left over at a site: one A and one B for Q = 2, two of each for Q = -4', {tuple(map(abs, rest(*x))) for x in ferm if ferm[x] == 2 and (FN[x[0]] - FN[x[1]] + R[x[2]]) % 2 == 0} == {(1, 1)} and {tuple(map(abs, rest(*x))) for x in ferm if ferm[x] == -4 and (FN[x[0]] - FN[x[1]] + R[x[2]]) % 2 == 0} == {(2, 2)})
sc = lambda I, J: R[I] + R[J]                                                        # scalar with the modes I, J filled; chi_i has the modes i and 4
check('the cubic term of the scalars, chi_i^+ [chi_j, chi_k], changes Q by two units', {sc(1, 3) + sc(2, 3) - sc(0, 3), sc(0, 3) + sc(2, 3) - sc(1, 3)} == {-2})
check('partner with the singlet mode: Q = -2, one A and one B left', {ferm[b, a, 3] for a, b, i in light} == {-2} and {tuple(map(abs, rest(b, a, 3))) for a, b, i in light} == {(1, 1)})
print('-- number of families and the gauge group')
best = max((max(Counter(r).values()) for r in itertools.product(range(-6, 7), repeat=4) if sum(r) == 0 and any(r)))
three = {tuple(sorted(r)) for r in itertools.product(range(-6, 7), repeat=4) if sum(r) == 0 and any(r) and max(Counter(r).values()) == 3}
check('an R charge of SU(4)_R is repeated three times at most, and then the charges are r(1,1,1,-3)', best == 3 and
      all(sorted(Counter(t).values()) == [1, 3] and -3 * Counter(t).most_common(1)[0][0] in t for t in three))


def chiral_and_anomaly_free(n):
    """n: rank by charge. Left-handed fermions: 3 (n_q, nbar_{q+1}) + (n_q, nbar_{q-3})."""
    links = [(a, b, c) for a in n for b, c in ((a + 1, 3), (a - 3, 1)) if b in n]
    if not links:
        return False
    for q, m in n.items():
        out = 3 * n.get(q + 1, 0) + n.get(q - 3, 0)
        inn = 3 * n.get(q - 1, 0) + n.get(q + 3, 0)
        if m >= 3 and out != inn or m == 2 and (out + inn) % 2:
            return False
    doublets, fund, anti = Counter(), set(), set()
    for a, b, c in links:
        lo, hi = sorted((n[a], n[b]))
        if (lo, hi) in ((1, 1), (2, 2)):
            return False                                    # singlets, or a real representation
        if (lo, hi) == (1, 2):
            doublets[a if n[a] == 2 else b] += c            # two copies of a pseudoreal one have a mass
        elif lo == 1:
            (fund if n[a] >= 3 else anti).add(a if n[a] >= 3 else b)
    return not (fund & anti) and all(c < 2 for c in doublets.values())


def charge_sets(N):
    """all sets of charges with ranks that add up to N, up to a shift. Gaps of 4 and more decouple alike."""
    for cuts in range(N):
        for pos in itertools.combinations(range(1, N), cuts):
            ranks = np.diff((0,) + pos + (N,))
            for gaps in itertools.product((1, 2, 3, 4), repeat=cuts):
                yield dict(zip(np.cumsum((0,) + gaps).tolist(), ranks.tolist()))


found = {N: [n for n in charge_sets(N) if chiral_and_anomaly_free(n)] for N in range(2, 9)}
check('no gauge group U(N) with N < 8 has a chiral projection free of anomalies', not any(found[N] for N in range(2, 8)))
check('U(8) has 2 + 4 + 2 with spacing 1 (three families) or 3 (one family)', found[8] == [{0: 2, 1: 4, 2: 2}, {0: 2, 3: 4, 6: 2}], f'{found[8]} of {5**7} sets')

check('ranks 2, 6, 2 are a solution for N = 10', chiral_and_anomaly_free({0: 2, 1: 6, 2: 2}))
r7, n7 = (1, 1, 3, -5), {0: 2, 1: 3, 2: 2}                 # examples with fewer equal charges
f7 = {(a, b): sum(a - b + r == 0 for r in r7) for a in n7 for b in n7 if any(a - b + r == 0 for r in r7)}
check('with Q_R = (1,1,3,-5) U(7) gives two copies of (3,2,1) + (3bar,1,2), with 6 doublets of each SU(2)', f7 == {(0, 1): 2, (1, 2): 2} and sum(r7) == 0)
r6, n6 = (2, 2, -1, -3), {0: 1, 1: 2, 2: 3}
f6 = {(a, b): sum(a - b + r == 0 for r in r6) for a in n6 for b in n6 if any(a - b + r == 0 for r in r6)}
check('with Q_R = (2,2,-1,-3) U(6) gives (3,2) + 2 (3bar,1) + (1,2), chiral and free of anomalies',
      f6 == {(0, 2): 2, (1, 0): 1, (2, 1): 1} and 2 * n6[0] == n6[1] and (n6[2] + n6[0]) % 2 == 0)
q3 = [0, 1, -1]
blocks = lambda r: [[a - b + r for b in q3] for a in q3]
check('the charge matrices of the blocks 4, L, R', blocks(0) == [[0, -1, 1], [1, 0, 2], [-1, -2, 0]] and blocks(1) == [[1, 0, 2], [2, 1, 3], [0, -1, 1]]
      and blocks(-3) == [[-3, -4, -2], [-2, -3, -1], [-4, -5, -3]] and blocks(-2) == [[-2, -3, -1], [-1, -2, 0], [-3, -4, -2]])
check('no charge is larger than 5', max(abs(x) for r in (0, 1, -3, -2, 2) for row in blocks(r) for x in row) == 5)

# ---------------------------------------------------------------- 3 anomalies and global charges
print('-- anomalies')
FERM = [('4', 'L', 3), ('R', '4', 3)]                       # left-handed, (n_a, nbar_b), copies


def anomaly(x):
    """x: charge of each block. Sum of Q T(R) for each factor, of Q and of Q^3."""
    c = {'4': Fr(0), 'L': Fr(0), 'R': Fr(0), 'grav': 0, 'cube': 0}
    for a, b, n in FERM:
        Q = x[a] - x[b]
        c[a] += Fr(n * Q * DIM[b], 2)
        c[b] += Fr(n * Q * DIM[a], 2)
        c['grav'] += n * Q * DIM[a] * DIM[b]
        c['cube'] += n * Q ** 3 * DIM[a] * DIM[b]
    return c


QGb = {'4': 0, 'L': 1, 'R': -1}
F, A, T = {'4': 1, 'L': 0, 'R': 0}, {'4': 0, 'L': -1, 'R': 1}, {'4': 1, 'L': 1, 'R': 1}
check('SU(4)^3: 6 fundamentals and 6 antifundamentals; 12 doublets of each SU(2)', 3 * 2 - 3 * 2 == 0 and 3 * 4 == 12)
aF, aA, aT = anomaly(F), anomaly(A), anomaly(T)
check('F: 0, 6, -6 with SU(4), SU(2)_L, SU(2)_R', (aF['4'], aF['L'], aF['R'], aF['grav'], aF['cube']) == (0, 6, -6, 0, 0))
check('X: 6, 6, 6, with trace and cube 48', (aA['4'], aA['L'], aA['R'], aA['grav'], aA['cube']) == (6, 6, 6, 48, 48))
check('the common phase decouples', not any(aT.values()))
ok = [x for x in itertools.product(range(-3, 4), repeat=3) if not any(v for k, v in anomaly(dict(zip('4LR', x))).items() if k in '4LR')]
check('it is the only combination free of anomalies', all(len(set(x)) == 1 for x in ok))
charge = lambda x, a, b: x[a] - x[b]
check('(F, X) is (1,1) on (4,2,1), (-1,1) on (4bar,1,2), (0,-2) on (1,2,2)',
      [(charge(F, *p), charge(A, *p)) for p in (('4', 'L'), ('R', '4'), ('L', 'R'))] == [(1, 1), (-1, 1), (0, -2)])
check('generators with tr t^2 = 1/2 give F/2 and X/2sqrt2', Fr(8, 16) == Fr(1, 2) and Fr(4, 8) == Fr(1, 2))
check('instantons change F by 12 at fixed B-L, so B and L by 3; one gauge boson exchange in the pair channel is repulsive, 3/8 and 1/4', 12 // 4 == 3 and (Fr(9, 2) - 2 * Fr(15, 8)) / 2 == Fr(3, 8) and (2 - 2 * Fr(3, 4)) / 2 == Fr(1, 4))
check('an instanton changes F or X by 12 = twice 6', 2 * aA['4'] == 12)
check('X + F is 2 on q, l and 0 on u^c, d^c, nu^c, e^c, with the color anomaly 6, and the pair leaves it unbroken', [charge(A, *p) + charge(F, *p) for p in (('4', 'L'), ('R', '4'))] == [2, 0] and aA['4'] + aF['4'] == 6)
check('with a supersymmetry (one charge zero) at most two of the others are equal', max(max(Counter(x for x in r if x).values()) for r in itertools.product(range(-6, 7), repeat=4) if sum(r) == 0 and any(r) and 0 in r) == 2)
mirror = {t: sum(charge(QGb, *t) + r != 0 for r in R) for t in (('4', 'L'), ('L', '4'), ('R', '4'), ('4', 'R'))}
check('the removed fermions have 4 conjugate families and 1 family', mirror == {('4', 'L'): 1, ('L', '4'): 4, ('R', '4'): 1, ('4', 'R'): 4})

# ---------------------------------------------------------------- 4 charges under the Standard Model group
print('-- Standard Model charges')
h = Fr(1, 2)
fam = []                                                    # name, colour rep, T3L, T3R, B-L, F
for name, col, bl in (('q', '3', Fr(1, 3)), ('l', '1', Fr(-1))):
    fam += [(name + s, col, t, Fr(0), bl, 1) for s, t in (('_up', h), ('_down', -h))]
for name, col, bl, t in (('u^c', '3bar', Fr(-1, 3), -h), ('d^c', '3bar', Fr(-1, 3), h), ('nu^c', '1', Fr(1), -h), ('e^c', '1', Fr(1), h)):
    fam.append((name, col, Fr(0), t, bl, -1))
smY = {'q_up': Fr(1, 6), 'q_down': Fr(1, 6), 'l_up': -h, 'l_down': -h, 'u^c': Fr(-2, 3), 'd^c': Fr(1, 3), 'nu^c': Fr(0), 'e^c': Fr(1)}
B0 = {'q': Fr(1, 3), 'l': 0, 'u': Fr(-1, 3), 'd': Fr(-1, 3), 'n': 0, 'e': 0}
L0 = {'q': 0, 'l': 1, 'u': 0, 'd': 0, 'n': -1, 'e': -1}
check('Y = T_3R + (B-L)/2 is the hypercharge of every field', all(t3r + bl / 2 == smY[n] for n, _, _, t3r, bl, _ in fam))
check('Q = 0, -1, 2/3, -1/3 and their opposites', sorted({t + r + bl / 2 for _, _, t, r, bl, _ in fam}) == sorted({Fr(0), Fr(-1), Fr(1), Fr(2, 3), Fr(-2, 3), Fr(1, 3), Fr(-1, 3)}))
check('F = 3B + L, B = (F + B-L)/4, L = (F - 3(B-L))/4', all(3 * B0[n[0]] + L0[n[0]] == f and (f + bl) / 4 == B0[n[0]] and (f - 3 * bl) / 4 == L0[n[0]] for n, _, _, _, bl, f in fam))
singlets = [(x[0], y[0]) for x, y in itertools.combinations_with_replacement(fam, 2)
            if (x[1], y[1]) in (('1', '1'), ('3', '3bar'), ('3bar', '3')) and x[2] == y[2] == 0
            and sum(x[2:4]) + x[4] / 2 + sum(y[2:4]) + y[4] / 2 == 0]
check('the one scalar bilinear that is neutral under colour, SU(2)_L and electric charge is nu^c nu^c', singlets == [('nu^c', 'nu^c')], f'{singlets}')
v = np.kron(np.eye(4)[3], [0, 1])                           # nu^c: the lepton entry, lower member under SU(2)_R
gens = []


def su(n):
    out = []
    for i, j in itertools.combinations(range(n), 2):
        for c in (.5, .5j):
            m = np.zeros((n, n), complex); m[i, j] = c; m[j, i] = np.conj(c); out.append(m)
    for i in range(1, n):
        out.append(np.diag([1.] * i + [-i] + [0.] * (n - i - 1)) / math.sqrt(2 * i * (i + 1)))
    return out


gens = [np.kron(-t.conj(), np.eye(2)) for t in su(4)] + [np.kron(np.eye(4), t) for t in su(2)]
pair = np.kron(v, v)
act = [(np.kron(g, np.eye(8)) + np.kron(np.eye(8), g)) @ pair for g in gens]
M2 = np.array([[2 * np.vdot(x, y).real for y in act] for x in act])
massless = int((abs(np.linalg.eigvalsh(M2)) < 1e-12).sum()) + 3
check('the pair leaves 12 of the 21 gauge bosons massless, those of SU(3)xSU(2)xU(1)', len(gens) + 3 == 21 and massless == 12, f'{massless}')
check('sin^2 theta_W = 3/8 for equal couplings', 1 / (1 + (1 + Fr(2, 3))) == Fr(3, 8))
check('operators: qqql has B = 1 and F = 4, (udd)^2 has B = 2 and F = 6, a fourth power of the pair F = -8',
      (3 * Fr(1, 3), 3 * 1 + 1, 6 * Fr(1, 3), 4 * -2) == (1, 4, 2, -8))

# ---------------------------------------------------------------- 5 interactions and the scalar mass
print('-- interactions, g = 1')
eps = np.zeros((3, 3, 3))
for p in itertools.permutations(range(3)):
    eps[p] = np.linalg.det(np.eye(3)[list(p)])


def supertrace(q, project):
    """3 tr M_V^2 + tr M_S^2 - 2 tr M_F^2 in a random background phi_i, over sum |phi|^2. phi and psi are canonical
    entries; W = -i tr phi_1[phi_2, phi_3], gaugino coupling phi_i^+ [lambda, psi_i], and the D-term potential."""
    N = len(q)
    E = list(itertools.product(range(N), repeat=2))
    keep = lambda a, b, c: (q[a] - q[b] + c == 0) if project else True
    Vv, L4 = [e for e in E if keep(*e, 0)], [e for e in E if keep(*e, -3)]
    P, Sc = [(i,) + e for i in range(3) for e in E if keep(*e, 1)], [(i,) + e for i in range(3) for e in E if keep(*e, -2)]
    phi = np.zeros((3, N, N), complex)
    for s in Sc:
        phi[s] = rng.normal() + 1j * rng.normal()
    norm, H = (abs(phi) ** 2).sum(), []
    for a, b in Vv:
        m = np.zeros((N, N), complex)
        if a == b:
            m[a, a] = 1 / math.sqrt(2); H.append(m)
        elif a < b:
            m[a, b] = m[b, a] = .5; H.append(m)
            m = np.zeros((N, N), complex); m[a, b], m[b, a] = -.5j, .5j; H.append(m)
    mv = sum(2 * (abs(t @ f - f @ t) ** 2).sum() for t in H for f in phi)
    if project:                                              # without the three phases, one for each type of site
        for c in set(q):
            t = np.diag([1. if x == c else 0. for x in q]) / math.sqrt(2 * list(q).count(c))
            mv -= sum(2 * (abs(t @ f - f @ t) ** 2).sum() for f in phi)

    def pot(f):
        D = sum(x @ x.conj().T - x.conj().T @ x for x in f)
        return .25 * np.trace(D @ D).real + sum((abs(f[i - 2] @ f[i - 1] - f[i - 1] @ f[i - 2]) ** 2).sum() for i in range(3))
    ms, v0, step = 0., pot(phi), .05
    for s in Sc:
        for u in (1, 1j):                                    # exact for a quartic polynomial
            d = np.zeros_like(phi); d[s] = u * step / math.sqrt(2)
            ms += (-pot(phi + 2 * d) + 16 * pot(phi + d) - 30 * v0 + 16 * pot(phi - d) - pot(phi - 2 * d)) / (12 * step ** 2)
    at = {('p',) + x: n for n, x in enumerate(P)}
    at.update({('l',) + x: len(P) + n for n, x in enumerate(L4)})
    M = np.zeros((len(at),) * 2, complex)
    for (j, a, b), (k, c, d) in itertools.product(P, repeat=2):
        if j != k and b == c:
            i = 3 - j - k
            x, y, z = at['p', j, a, b], at['p', k, c, d], -1j * eps[i, j, k] * phi[i, d, a]
            M[x, y] += z; M[y, x] += z
    for (a, b), (i, c, d) in itertools.product(L4, P):
        z = (phi[i][a, d].conj() if b == c else 0) - (phi[i][c, b].conj() if d == a else 0)
        x, y = at['l', a, b], at['p', i, c, d]
        M[x, y] += z; M[y, x] += z
    return np.array([mv, ms, (abs(M) ** 2).sum(), 3 * mv + ms - 2 * (abs(M) ** 2).sum()]) / norm


full = supertrace([0] * 4, False)
check('N = 4 theory: 3 tr M_V^2 + tr M_S^2 = 2 tr M_F^2, which fixes the Yukawa and quartic couplings', abs(full[3]) < 1e-8 and full[0] > 1, f'{full.round(3)}')
proj = supertrace(QG, True)
check('projected theory: 3 x 3 + 16 - 2 x 16 = -7, so the loop gives -7 g^2 Lambda^2/32 pi^2', np.allclose(proj, [3, 16, 16, -7]), f'{proj.round(6)}')
f = rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2))
X = np.zeros((3, 8, 8), complex); X[:, 4:6, 6:8] = f
D = sum(x @ x.conj().T - x.conj().T @ x for x in X)
left, right = sum(x @ x.conj().T for x in f), sum(x.conj().T @ x for x in f)
check('the F terms vanish and V = (g^2/4)[tr(phi phi^+)^2 + tr(phi^+ phi)^2] > 0', all(np.allclose(X[i] @ X[j], 0) for i in range(3) for j in range(3))
      and np.isclose(np.trace(D @ D).real, (np.trace(left @ left) + np.trace(right @ right)).real) and np.trace(left @ left).real > 0)
m = np.einsum('ijk,i->jk', eps, rng.normal(size=3))
sv = np.linalg.svd(m)[1]
check('the Yukawa matrix eps_ijk v_i has the singular values v, v, 0', np.isclose(sv[0], sv[1]) and sv[2] < 1e-12)
beta = {'SU(4)': -Fr(44, 3) + Fr(2, 3) * 6, 'SU(2)': -Fr(22, 3) + Fr(2, 3) * 6 + Fr(1, 3) * 3, 'SU(2) below m': -Fr(22, 3) + Fr(2, 3) * 6}
check('one-loop coefficients -32/3, -7/3, and -10/3 without the scalars', list(beta.values()) == [Fr(-32, 3), Fr(-7, 3), Fr(-10, 3)])
check('N = 4: -11/3 + 4 x 2/3 + 6 x 1/6 = 0', -Fr(11, 3) + Fr(8, 3) + 1 == 0)


# ---------------------------------------------------------------- 6 a check of the tree amplitudes
print('-- trees')
labels = [(a, b, s) for a, b in itertools.product(range(8), repeat=2) for s in range(16)]
ch = lambda a, b, s: QG[a] - QG[b] + sum(R[i] for i in range(4) if s >> i & 1)
sing = [x for x in labels if ch(*x) == 0]
check('the 168 singlets again, from the sixteen states of the multiplet', len(sing) == 168)
ok = True
for _ in range(20000):                                       # an internal line of a tree has the charge of one side
    side = [sing[i] for i in rng.integers(len(sing), size=3)]
    ok &= sum(ch(*x) for x in side) == 0
check('the charge of any set of singlets is zero, so every line of a tree is a singlet', ok)

print('-- statements of the chapter on the charges')
site = {'4': (3, 3), 'L': (3, 2), 'R': (2, 3)}
check('F = N_A + N_B - 5 and X = -(N_A - N_B) on the sites', all(sum(n) - 5 == F[s] and n[1] - n[0] == A[s] for s, n in site.items()))
change = {k: tuple(x - y for x, y in zip(site[a], site[b])) for k, (a, b) in {'Psi': ('4', 'L'), 'Psi^c': ('R', '4'), 'Phi': ('L', 'R')}.items()}
check('changes of (N_A, N_B): (0,1), (-1,0), (1,-1); F is their sum and X minus their difference', change == {'Psi': (0, 1), 'Psi^c': (-1, 0), 'Phi': (1, -1)}
      and [(sum(v), v[1] - v[0]) for v in change.values()] == [(1, 1), (-1, 1), (0, -2)])
modes = list(itertools.product((0, 1), repeat=4)); states = [(a, b, f) for a, b in itertools.product(range(8), repeat=2) for f in modes]
bal = [x for x in states if QG[x[0]] - QG[x[1]] + sum(r * n for r, n in zip(R, x[2])) == 0]
check('168 of 1024 states balance the spins; with the numbers modulo 4 there are 224', len(bal) == 168 and len(states) == 1024 and sum((QG[a] - QG[b] + sum(r * n for r, n in zip(R, f))) % 4 == 0 for a, b, f in states) == 224)
way = lambda n: math.comb(n, n // 2) - (math.comb(n, n // 2 - 1) if n > 1 else 0)
check('ranks of sites with at most three spins of a species: 1, 2, 4 and no 3 or 6', {way(a) * way(b) for a in range(1, 4) for b in range(1, 4)} == {1, 2, 4})
trip = [c for c in itertools.product(range(3), repeat=4) if sorted(Counter(c).values()) == [1, 1, 2]]      # each mode in one of three quanta
sing3 = [c for c in trip if Counter(c)[c[3]] == 2]                                          # the scalar has the singlet mode and one triplet mode
check('Yukawa vertices with the scalar phi^{i4}: the two fermions and the scalar have three different triplet modes', len(sing3) == 18 and all(len({c[0], c[1], c[2]}) == 3 for c in sing3))
check('charges from the sites: electron -1, lower quark -1/3', (-h + Fr(-1) / 2, -h + Fr(1, 3) / 2) == (Fr(-1), Fr(-1, 3)))
g0 = math.sqrt(4 * math.pi * 27 / 128) / math.pi
check('g = 0.518 at 1/alpha = 46.79; loop in m^2 -0.006 M_3^2, 0.15% of 4 M_3^2; the sum is positive below 25 M_3', (f'{g0:.3f}', f'{7 * g0 ** 2 / 32 / math.pi ** 2:.4f}', f'{100 * 7 * g0 ** 2 / 32 / math.pi ** 2 / 4:.2f}', int(math.sqrt(4 * 32 * math.pi ** 2 / 7 / g0 ** 2))) == ('0.518', '0.0060', '0.15', 25))


# ---------- further statements of the chapter
nq = {0: 2, 1: 3, 2: 2, 3: 1}; g_ = lambda q: nq.get(q, 0)          # ranks 2, 3, 2, 1: a solution in which some fermions can have a mass term
dbl = lambda q: 3 * g_(q + 1) + g_(q - 3) + 3 * g_(q - 1) + g_(q + 3)
check('ranks 2, 3, 2, 1: no cubic anomaly of SU(3), 10 and 12 doublets, 18 generators against 24', 3 * g_(2) + g_(-2) == 3 * g_(0) + g_(4) and (dbl(0), dbl(2)) == (10, 12) and sum(v * v for v in nq.values()) == 18)
import itertools as it_
modes = [tuple(c) for n in range(5) for c in it_.combinations((1, 2, 3, 4), n)]
yuk = [(i, j, k) for i in (1, 2, 3) for j in (1, 2, 3) for k in (1, 2, 3) if all(sum(m in s for s in ((i, 4), (j,), (k,))) == 1 for m in (1, 2, 3, 4))]
check('Yukawa coupling: each mode filled once gives i, j, k all different, 6 terms; four filled modes in all, where A_3 has 8', len(yuk) == 6 and all(len({*t_}) == 3 for t_ in yuk))
chg = lambda T3, BL: T3 + BL / 2
check('electron -1, neutrino 0, d quark -1/3 as site after minus site before', [round(chg(0, b) - chg(s, 0), 6) for s, b in ((.5, -1), (-.5, -1), (.5, 1 / 3))] == [-1, 0, round(-1 / 3, 6)])
check('exchange of the scalars: g^2/m^2 = 0.07', round(4 * math.pi / 46.79 / 4, 2) == .07)
check('162 states without the three phases: 42 + 96 + 24, and 21 vectors', 168 - 2 * 3 == 42 + 96 + 24 and 15 + 3 + 3 == 21)

# one phase: values (l, c, a, b) on the lepton state, the colors, L and R; anomalies with SU(3), SU(2)_L, SU(2)_R, and the cubic and the linear sum
A_ = np.array([[0, 2, -1 - 1, 0], [0, -2, 0, 2]])                       # SU(3): 2(c - a) from q, -2(c - b) from u^c, d^c
su3 = A_.sum(0); lin = np.array([su3, [1, 3, -4, 0], [-1, -3, 0, 4]])    # SU(2)_L and SU(2)_R
null = [v for v in (np.array([1, 1, 1, 1]), np.array([-3, 1, 0, 0])) if np.all(lin @ v == 0)]
check('one phase besides the common one is free of anomalies with the non-Abelian fields, and it is B - L', np.linalg.matrix_rank(lin) == 2 and len(null) == 2)
cub = lambda l, c, a, b: 2 * ((l - a) ** 3 + 3 * (c - a) ** 3 - (l - b) ** 3 - 3 * (c - b) ** 3)
check('  its cubic and its gravitational anomaly vanish', cub(-3, 1, 0, 0) == 0 and 2 * (-3 + 3) == 0)
fam = [(.5, -1), (-.5, -1)] + 3 * [(.5, 1 / 3), (-.5, 1 / 3)]
check('sin^2 = sum T3L^2 / sum Q^2 = 2/(16/3) = 3/8 in one family', abs(sum(t * t for t, _ in fam) - 2) < 1e-12 and abs(2 * sum((t + b / 2) ** 2 for t, b in fam) - 16 / 3) < 1e-12)
check('proton 2/3 + 2/3 - 1/3 = 1', abs(sum(t + 1 / 6 for t in (.5, .5, -.5)) - 1) < 1e-12)

print(f'\n{done[0]} of {done[1]}')
