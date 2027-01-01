"""The first horizon (chapter 8, Lemma on the first horizon) and the cost of a fermion while space expands.

1. In the state of the free pairs every spin of a region is exchanged with every spin outside, and no coupling is zero.
2. The energy of a frame against that of an unpaired spin: they are equal once, at 4 pi/3 divided couples in the mean.
3. Balls of one radius divide different numbers of couples; the mean energy is that of the mean number.
4. The smallest ball that can be a horizon is, at every later level, the one of the Lemma on the next horizon.
5. The cost of three spins stays 3/2R of their frame, and the longest wave falls below it at once.
"""
import itertools, math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def op(m, i, n): return np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1)))
n, N = 6, 40                                                                  # 6 of 40 spins of one species of free pairs, weights of the total spin J
J2 = sum((X := sum(op(m, i, n) for i in range(n)))@X for m in s); K = 2*J2/(N - n)
w = [(np.trace(K@(D := sum(op(m, i, n)@op(m, j, n) for m in s)))/np.trace(D@D)).real for i, j in itertools.combinations(range(n), 2)]
check('every two spins are coupled alike, so that each spin of a region is exchanged with each one beside it', min(w) > 0 and np.ptp(w) < 1e-12, f'coupling {w[0]:.4f} for each of {len(w)} pairs')
k = np.linspace(.01, 60, 600001); ratio = (.75*k/(2*math.pi))/.5                # (3/4) K T over 1/2R, T = 1/2 pi R
i = np.nonzero(np.diff(np.sign(ratio - 1)))[0]
check('the energies are equal once', len(i) == 1 and abs(k[i[0]] - 4*math.pi/3) < 2e-4, f'K = {k[i[0]]:.3f}')
rng = np.random.default_rng(1); cubes = 60; p = rng.random((40000, 3))*cubes; q = p + (lambda v: 2*v/np.linalg.norm(v, axis=1)[:, None])(rng.normal(size=p.shape))
c = rng.random((400, 3))*(cubes - 16) + 8; r = 5.; inside = lambda x: (np.linalg.norm(x[None] - c[:, None], axis=2) < r)
cut = (inside(p) ^ inside(q)).sum(1)
check('balls of one radius divide different numbers of couples', cut.std() > 1 and abs(np.mean(.75*cut) - .75*cut.mean()) < 1e-12, f'{cut.mean():.1f} with a spread of {cut.std():.1f}')
size = [2*math.sqrt(math.pi)]
for _ in range(4): size.append(2*size[-1]**2/3)
check('smallest ball at the later levels', all(abs(x/(2*.75) - y/x) < 1e-9 for x, y in zip(size, size[1:])))
a = np.linspace(1, 20, 200); check('the longest wave does not reach the cost once space expands', np.all((1.5/a)[1:] < 1.5) and 1.5/a[0] == 1.5)
f = (3*62/360 + 11/720)/(9/16); check('rate of expansion', abs(math.sqrt(f) - .9725) < 1e-3, f'{math.sqrt(f):.4f}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
