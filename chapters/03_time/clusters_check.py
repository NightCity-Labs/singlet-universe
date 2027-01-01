"""Theorem 4 of chapter 3 without a Gaussian law as an assumption.

The record gives the numbers m_xy of couples between clusters. The state is the mean over all
arrangements of the partners that agree with it. Then

  tr rho prod_x U(g_x)^{(x)n} = prod_x [chi(g_x)/2]^{l_x} prod_{x<y} [chi(g_x g_y^-1)/2]^{m_xy}

exactly, with l_x spins whose partners are outside. Part 1 checks this on explicit spins for three
clusters. Part 2 compares the exact levels of -ln rho of two clusters with the exchange Hamiltonian. Part 3 tests the
Lemma on the partners: arrangements with the same numbers go over into each other when the pairs of a
cluster are exchanged, and a record of single partners moves the state by at most ln(number of outcomes).
"""
import itertools, math
from functools import lru_cache
import numpy as np

ok = True
def check(name, good, text=''):
    global ok
    ok &= bool(good)
    print(('ok   ' if good else 'FAIL ') + name + '  ' + text)

# 1. explicit spins: three clusters of three spins, m_12 = 1, m_23 = 1, m_11 = 1 (2 spins), rest open
rng = np.random.default_rng(1)
def su2():
    v = rng.normal(size=4); v /= np.linalg.norm(v)
    a, b = v[0] + 1j*v[1], v[2] + 1j*v[3]
    return np.array([[a, b], [-b.conjugate(), a.conjugate()]])
n, C = 3, 3
base_pairs = [(0, 1), (2, 3), (4, 6)]            # inside 1; between 1 and 2; between 2 and 3
s = np.array([0, 1, -1, 0])/math.sqrt(2)
P = np.outer(s, s).reshape(2, 2, 2, 2)
def rho_of(pairs):
    N = n*C
    free = [i for i in range(N) if all(i not in p for p in pairs)]
    M = np.array(1.0); order = []
    for p in pairs:
        M = np.multiply.outer(M, P); order += [(p[0], 0), (p[1], 0), (p[0], 1), (p[1], 1)]
    for f in free:
        M = np.multiply.outer(M, np.eye(2)/2); order += [(f, 0), (f, 1)]
    perm = [order.index((i, k)) for k in (0, 1) for i in range(N)]
    return M.transpose(perm).reshape(2**N, 2**N)
rho = np.zeros((512, 512)); perms = list(itertools.permutations(range(3)))
picks = [(p, q, r) for p in perms for q in perms for r in perms]
for pqr in picks:
    pi = [3*x + pqr[x][k] for x in range(3) for k in range(3)]
    rho += rho_of([(pi[a], pi[b]) for a, b in base_pairs])
rho /= len(picks)
dev = 0
for _ in range(5):
    g = [su2() for _ in range(3)]
    U = np.array([[1.0]])
    for x in range(3):
        for _k in range(3): U = np.kron(U, g[x])
    h = lambda a: np.trace(a).real/2
    # open spins: none in 1, one in 2, two in 3
    W = h(g[1])*h(g[2])**2*h(g[0]@g[1].conj().T)*h(g[1]@g[2].conj().T)
    dev = max(dev, abs(np.trace(rho@U) - W))
check('generating function of the mean over all arrangements, three clusters', dev < 1e-12, f'deviation {dev:.1e}')

# 2. two clusters of n spins with m couples between them, exact levels
lf = [0.0]
for i in range(1, 2000): lf.append(lf[-1] + math.log(i))
def mult(J, k):                                   # ln of the multiplicity of the spin J/2 in k spins
    if J > k or (J - k) % 2: return None
    r = (k - J)//2
    return lf[k] - lf[r] - lf[k - r] + math.log((J + 1)/(k - r + 1))
def tri(a, b, c): return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0
def D(a, b, c): return .5*(lf[(a+b-c)//2] + lf[(a-b+c)//2] + lf[(-a+b+c)//2] - lf[(a+b+c)//2 + 1])
@lru_cache(None)
def sixj(a, b, c, d, e, f):                       # arguments are twice the spins
    if not (tri(a, b, c) and tri(a, e, f) and tri(d, b, f) and tri(d, e, c)): return 0.0
    lo = max(a+b+c, a+e+f, d+b+f, d+e+c)//2; hi = min(a+b+d+e, b+c+e+f, a+c+d+f)//2
    pre = D(a, b, c) + D(a, e, f) + D(d, b, f) + D(d, e, c); t = 0
    from fractions import Fraction
    F = math.factorial; S = 0
    for k in range(lo, hi + 1):
        S += (-1)**k*Fraction(F(k+1), F(k-(a+b+c)//2)*F(k-(a+e+f)//2)*F(k-(d+b+f)//2)*F(k-(d+e+c)//2)
                              *F((a+b+d+e)//2-k)*F((b+c+e+f)//2-k)*F((a+c+d+f)//2-k))
    if S == 0: return 0.0
    return math.copysign(math.exp(pre + math.log(abs(S.numerator)) - math.log(S.denominator)), S)
def prob(J, k):
    m = mult(J, k); return 0.0 if m is None else (J + 1)*math.exp(m - k*math.log(2))
def level(n, m, j1, j2, J):
    l = n - m; p = 0
    for a in range(m % 2, m + 1, 2):
        pa = prob(a, m)
        if pa < 1e-14: continue
        for b1 in range(abs(a - j1), min(l, a + j1) + 1, 2):
            for b2 in range(abs(a - j2), min(l, a + j2) + 1, 2):
                if not tri(b1, b2, J): continue
                p += pa*prob(b1, l)*prob(b2, l)*(j1+1)*(j2+1)/((a+1)*(b1+1)*(b2+1))*sixj(j1, j2, J, b2, b1, a)**2
    return -(math.log(p) - mult(j1, n) - mult(j2, n))
sq = lambda J: J*(J + 2)/4
res = []
for n in (8, 16, 32, 64):
    m = n//2; c = m/n; k = 2/n/(1 - c*c); d = []
    top = int(2*math.sqrt(n)*0.75)                # spins up to 0.75 sqrt(n)
    for j1 in range(n % 2, top + 1, 2):
        for j2 in range(j1, top + 1, 2):
            for J in range(j2 - j1, j1 + j2 + 1, 2):
                ex = k*(c*c*(sq(j1) + sq(j2)) + c*(sq(J) - sq(j1) - sq(j2)))
                d.append(level(n, m, j1, j2, J) - ex)
    d = np.array(d); w = (d.max() - d.min())/2; res.append(w)
    print(f'     n = {n:3d}, m = {m:3d}: {len(d):4d} levels, largest deviation {w:.4f}, times n {w*n:.2f}')
rat = [res[i]/res[i+1] for i in range(len(res) - 1)]
check('deviation from the exchange Hamiltonian falls as 1/n', all(1.6 < r < 2.4 for r in rat[1:]), 'ratios ' + ', '.join(f'{r:.2f}' for r in rat))

# 3. the Lemma on the partners
def matchings(v):                                 # all arrangements; a spin may be open
    if not v: yield (); return
    a, r = v[0], v[1:]
    yield from matchings(r)
    for i, b in enumerate(r):
        for m in matchings(r[:i] + r[i+1:]): yield ((a, b),) + m
sizes = (3, 2, 2); cl = [x for x, k in enumerate(sizes) for _ in range(k)]
allm = [frozenset(frozenset(p) for p in m) for m in matchings(tuple(range(7)))]
num = lambda m: tuple(sorted(tuple(sorted(cl[i] for i in p)) for p in m))
gens = [(0, 1), (1, 2), (3, 4), (5, 6)]
def orbit(m):
    seen, todo = {m}, [m]
    while todo:
        u = todo.pop()
        for a, b in gens:
            w = frozenset(frozenset(b if i == a else a if i == b else i for i in p) for p in u)
            if w not in seen: seen.add(w); todo.append(w)
    return seen
left, orbits = set(allm), 0
same = True
while left:
    o = orbit(next(iter(left))); left -= o; orbits += 1
    same &= len({num(m) for m in o}) == 1
check('arrangements with equal numbers are one class', same and orbits == len({num(m) for m in allm}),
      f'{len(allm)} arrangements of 7 spins in 3 clusters, {orbits} classes')

def rho8(pairs):                                  # two clusters of three spins
    N = 6; M = np.array(1.0); order = []
    for a, b in pairs:
        M = np.multiply.outer(M, P); order += [(a, 0), (b, 0), (a, 1), (b, 1)]
    for f in range(N):
        if all(f not in p for p in pairs): M = np.multiply.outer(M, np.eye(2)/2); order += [(f, 0), (f, 1)]
    return M.transpose([order.index((i, k)) for k in (0, 1) for i in range(N)]).reshape(64, 64)
arr = [tuple(zip(a, b)) for a in itertools.combinations(range(3), 2) for b in itertools.permutations((3, 4, 5), 2)]
def ent(r):
    w = np.linalg.eigvalsh(r); w = w[w > 1e-13]; return -(w*np.log(w)).sum()
groups = {}
for a in arr: groups.setdefault(dict(a).get(0), []).append(rho8(a))     # the record names the partner of spin 0
mean = sum(sum(g) for g in groups.values())/len(arr)
info = ent(mean) - sum(len(g)/len(arr)*ent(sum(g)/len(g)) for g in groups.values())
pr = [len(g)/len(arr) for g in groups.values()]; H = -sum(q*math.log(q) for q in pr)
check('a record of one partner moves the state by at most its own entropy', 0 < info <= H <= math.log(len(pr)),
      f'{info:.3f} <= {H:.3f} <= ln {len(pr)}')
K = math.exp(1 + 4*math.log(2))
check('largest frames whose partners a whole world could hold', 43 < K < 44, f'K = {K:.1f}')

print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
