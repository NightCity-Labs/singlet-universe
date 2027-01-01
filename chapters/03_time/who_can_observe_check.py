"""Examples of records and modular gaps in chapter 3. These examples do not classify all records.

The generator of a part is -ln rho. If all levels of rho that occur are equal, nothing changes in the part.
1. No record: the mean over all states of total spin zero of N spins. The levels of a part differ by an amount that vanishes for many spins.
2. Named singlets. 3. A specified rotation of a pair. 4. A whole fixed-spin sector taken uniformly. Subsets of other records can have gaps.
5. A count of singlets between two sets. 6. A triplet on each of two sets coupled to zero. Both give a gap.
"""
import itertools, math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
sing = np.array([0, 1, -1, 0])/math.sqrt(2)
def total(n): return sum((J := sum(np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1))) for i in range(n)))@J for m in s).real
def reduce_(rho, n, keep):
    r = rho.reshape([2]*2*n); drop = [i for i in range(n) if i not in keep]; m = n
    for d in sorted(drop, reverse=True): r = np.trace(r, axis1=d, axis2=d + m); m -= 1
    return r.reshape(2**m, 2**m)
def spread(rho):                                                              # range of the levels of -ln rho that occur
    w = np.linalg.eigvalsh(rho); w = w[w > 1e-12]; return math.log(w.max()/w.min())
def vec(pairs, n):                                                            # product of singlets for a list of partners
    v = np.array([1.]); order = [i for p in pairs for i in p]
    for _ in pairs: v = np.kron(v, sing)
    return v.reshape([2]*n).transpose(np.argsort(order)).reshape(-1)
def matchings(l):
    if not l: yield []; return
    for i in range(1, len(l)):
        for m in matchings(l[1:i] + l[i+1:]): yield [(l[0], l[i])] + m
free = []
for n in (4, 6, 8, 10):
    w, v = np.linalg.eigh(total(n)); Z = v[:, w < 1e-8]; free.append(spread(reduce_(Z@Z.T/Z.shape[1], n, (0, 1))))
check('no record: the levels approach each other', all(b < a for a, b in zip(free, free[1:])) and abs(free[-1] - math.log((1 + 3/9)/(1 - 1/9))) < 1e-9, ' '.join(f'{x:.3f}' for x in free) + f' for 4 to 10 spins; {math.log((1 + 3e-6)/(1 - 1e-6)):.0e} for a million')
n = 8; psi = vec([(0, 4), (1, 5), (2, 3), (6, 7)], n); flat = [spread(reduce_(np.outer(psi, psi), n, k)) for k in ((0, 1), (0, 1, 2), (0, 1, 2, 3))]
check('partners by name: all levels that occur are equal', max(flat) < 1e-9)
g = np.linalg.qr(np.random.default_rng(1).normal(size=(2, 2)) + 1j*np.random.default_rng(2).normal(size=(2, 2)))[0]; pair = (g/math.sqrt(2)).reshape(-1)
check('rotation of each pair: a spin of it has equal levels, the pair one state', spread(reduce_(np.outer(pair, pair.conj()), 2, (0,))) < 1e-12)
J = total(4); w, v = np.linalg.eigh(J); P = v[:, abs(w - 2) < 1e-8]; check('total spin of a set: equal levels', spread(P@P.T/P.shape[1]) < 1e-9)
def clusters(m):                                                              # two sets of m spins, every spin has its partner in the other set, nothing says which
    n = 2*m; rho = 0
    ms = list(itertools.permutations(range(m)))
    for p in ms: u = vec([(i, m + p[i]) for i in range(m)], n); rho = rho + np.outer(u, u)
    return spread(reduce_(rho/len(ms), n, (0, m)))
c = [clusters(m) for m in (2, 3, 4)]
check('numbers of couples between two sets: a spin of each has different levels', min(c) > .5, ' '.join(f'{x:.3f}' for x in c) + ' for 2 to 4 spins in each set')
plus, zero, minus = np.eye(4)[0], np.array([0,1,1,0])/math.sqrt(2), np.eye(4)[3]
triplets = (np.kron(plus,minus)-np.kron(zero,zero)+np.kron(minus,plus))/math.sqrt(3)
r = np.outer(triplets,triplets)
inside, across = [reduce_(r, 4, k) for k in ((0,1), (0,2))]
check('two triplets coupled to zero give an alternative record with gap ln 9',
      np.linalg.norm(total(4) @ triplets) < 1e-12 and
      abs(sing @ inside @ sing) < 1e-12 and
      abs(sing @ across @ sing - .75) < 1e-12 and abs(spread(across)-math.log(9)) < 1e-12)
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
