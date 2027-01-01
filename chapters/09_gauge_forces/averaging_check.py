"""Chapter 9. Distinguish uniformly sampled subsets from hemispheres at fixed places.

The spin calculation tests both averaging operations without assuming which
one the field samples. The last checks use the scale recursion of chapter 8.
"""
import itertools, math
import numpy as np
from scipy.special import gammaln, logsumexp
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
N = 8
def op(m, i): return np.kron(np.kron(np.eye(2**i), m), np.eye(2**(N-i-1)))
S = [[op(x, i) for x in s] for i in range(N)]
dot = {}
def D(i, j):
    k = (min(i, j), max(i, j))
    if k not in dot: dot[k] = sum(S[i][x]@S[j][x] for x in range(3)).real
    return dot[k]
tot = .75*N*np.eye(2**N) + 2*sum(D(i, j) for i, j in itertools.combinations(range(N), 2))
w, v = np.linalg.eigh(tot); Z = v[:, w < 1e-6]                              # total spin zero
halves = list(itertools.combinations(range(N), N//2)); size = []
for h in halves:
    J2 = Z.T@(.75*len(h)*np.eye(2**N) + 2*sum(D(i, j) for i, j in itertools.combinations(h, 2)))@Z
    e, u = np.linalg.eigh(J2); size.append(u@np.diag(np.sqrt(1 + 4*np.maximum(e, 0)))@u.T)
mean = sum(size)/len(size); d = Z.shape[1]
check('the mean of the size over all halves is a number', np.allclose(mean, mean[0, 0]*np.eye(d)), f'{d} states, {mean[0,0]:.5f}')
com = max(np.abs(a@b - b@a).max() for a, b in itertools.combinations(size[:20], 2))
check('the sizes of overlapping halves do not commute', com > .1)
one = [np.ptp(np.linalg.eigvalsh(x)) for x in size]
check('one half has a spread of the size, the sum over all halves has none', min(one) > 1 and np.ptp(np.linalg.eigvalsh(mean)) < 1e-9)

# The normals of hemispheres of the eight points ±e_i have 16 equiprobable
# sign patterns. A point and its antipode are never in the same open half.
points = np.stack([sign * e for e in np.eye(4) for sign in (1, -1)])
cuts = [tuple(np.flatnonzero(points @ u > 0)) for u in itertools.product((1, -1), repeat=4)]
check('geometric halves are a strict subset', len(set(cuts)) == 16 and len(halves) == 70)
operators = dict(zip(halves, size))
geom = np.mean([operators[h] for h in cuts], axis=0)
free = np.eye(d) / d
check('free singlet gives the same expectation for every independent half',
      all(abs(np.trace(free @ A) - 18/7) < 1e-10 for A in size))
var = np.trace(free @ (geom - mean) @ (geom - mean))
check('averaging over great spheres need not give a scalar', abs(var - 22/147) < 1e-10,
      f'standard deviation {math.sqrt(var):.6f}')

# In a product of four opposite singlets each geometric half is maximally mixed.
pair = np.array([0., 1., -1., 0.]) / math.sqrt(2)
paired = Z.T @ np.kron(np.kron(pair, pair), np.kron(pair, pair))
check('opposite singlets distinguish the two measures',
      abs(paired @ geom @ paired - 27/8) < 1e-10 and abs(paired @ mean @ paired - 18/7) < 1e-10)

# Each point of an orthonormal frame on S³ gives a Bell pair, up to a
# common rotation and phases. Project both species separately, then trace B.
coeff = np.ones((1, 1))
for g in [np.eye(2)] + [2j * axis for axis in s]:
    coeff = np.kron(coeff, np.kron(g, -g) / 2)
projected = Z.T @ coeff @ Z
rho = projected @ projected.conj().T
rho /= np.trace(rho)
located = np.trace(rho @ geom).real
check('projected place states distinguish the two measures',
      abs(located - 810/287) < 1e-10 and abs(np.trace(rho @ mean) - 18/7) < 1e-10,
      f'hemispheres {located:.6f}, all subsets {18/7:.6f}')
def stats(N, k=None):
    """Total spin zero, k spins on one side, multiplicities counted on both."""
    if k is None:
        k = N//2
    m = np.arange(k % 2, min(k, N-k) + 1, 2)
    def lm(t):
        return (gammaln(t+1) + np.log(m+1)
                - gammaln((t-m)//2+1) - gammaln((t+m)//2+2))
    lw = lm(k) + lm(N-k)
    p = np.exp(lw - logsumexp(lw))
    n = m + 1.
    return (p*n).sum(), 1/(p/n).sum(), math.sqrt((p*n*n).sum()), (p*n*n).sum()/(p*n).sum()

def sign_mean(N):
    k = np.arange(N+1)
    lw = gammaln(N+1) - gammaln(k+1) - gammaln(N-k+1)
    return np.dot(np.exp(lw-logsumexp(lw)), [stats(N, i)[0] for i in k])

# Fix a generic normal. Independent sign flips preserve the projected state,
# but now allow all 256 subsets, including the empty and full sets.
flips = list(itertools.product((1, -1), repeat=N))
directions = points @ np.ones(4)
subsets = [tuple(np.flatnonzero(directions * signs > 0)) for signs in flips]
balance = [operators[h] for h in subsets if len(h) == N//2]
check('independent sign changes give every subset exactly once',
      len(set(subsets)) == 2**N and len(balance) == 70 and np.allclose(np.mean(balance, axis=0), mean))
def size_at(h):
    J2 = .75 * len(h) * np.eye(2**N)
    for i, j in itertools.combinations(h, 2):
        J2 += 2 * D(i, j)
    e, u = np.linalg.eigh(Z.T @ J2 @ Z)
    return (u * np.sqrt(1 + 4*np.maximum(e, 0))) @ u.T
signed = np.mean([size_at(h) for h in subsets], axis=0)
check('unrestricted hemisphere counts give the binomial mean',
      np.allclose(signed, sign_mean(N) * np.eye(d)) and abs(sign_mean(N) - 315/128) < 1e-10)
b = sign_mean(3440)
check('binomial mean for 3440 spins', abs(b - 46.80733884) < 1e-7, f'{b:.6f}')
check('the small section agrees with the formula', abs(stats(N)[0] - mean[0, 0]) < 1e-9)
a = stats(3440)
check('free mean for 3440 spins', abs(a[0] - 46.8141368) < 1e-7, f'mean {a[0]:.4f}, inverse of mean strength {a[1]:.1f}, root mean square {a[2]:.1f}, square over mean {a[3]:.1f}')

# Hold the last two steps fixed and change the starting value in Planck units.
pi = math.pi
for q in (1., 1.01, 1.2):
    levels = [2 * math.sqrt(pi * q)]
    for _ in range(4):
        levels.append(2 * levels[-1]**2 / 3)
    alpha = 1 / levels[2]
    mass3 = 2 * math.sqrt(pi) / levels[3]
    mu = math.sqrt(383/405) * 2 * math.sqrt(pi) / levels[4]
    check(f'late scale relations for S0/pi = {q}',
          math.isclose(mass3, 3 * math.sqrt(pi) * alpha**2, rel_tol=1e-12)
          and math.isclose(mu, 27/4 * math.sqrt(pi * 383/405) * alpha**4, rel_tol=1e-12))
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
