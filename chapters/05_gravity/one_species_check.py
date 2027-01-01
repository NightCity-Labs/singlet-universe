"""Why the turns of one species are counted, and what the spins and the fields of a horizon have to do with each other (chapter 5).

1. A frame of K coupled pairs, with the numbers of couples recorded and not the partners, is in the mean of (|g><g|)^K over all rotations g, as K free pairs are.
2. For a pair |g> a turn of the B spin is a turn of the A spin about the rotated axis, exactly.
3. How much of the turn of a B spin is a turn of its A spin together with a reading of the place on the other pairs of the frame: nothing if the partners are known, more and more with the number of pairs if they are not.
4. A turn leaves the density matrix of the spins as it is, so that with quanta of definite labels the spins and the quanta are a product.
5. The weight of a size n if the numbers q of divided couples have the weight q^s: n^(1+2s).
6. Fields that belong to no entry in the smallest length; the constant of today in the first horizons.
"""
import itertools, math
import numpy as np
from scipy.special import gammaln
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
P = [np.array(m, complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]; I2 = np.eye(2); eps = np.array([[0, 1], [-1, 0]], complex)
kron = lambda L: __import__('functools').reduce(np.kron, L)
def perm_op(n, p):                                                            # permutes n spins
    U = np.zeros((2**n,)*2)
    for s in itertools.product((0, 1), repeat=n): U[int(''.join(str(s[p[k]]) for k in range(n)), 2), int(''.join(map(str, s)), 2)] = 1
    return U
def mean_g(K):                                                                # mean of (|g><g|)^K: projector-valued integral over SU(2), exact quadrature in Euler angles
    N = 2*K + 2; x, w = np.polynomial.legendre.leggauss(N); R = np.zeros((4**K,)*2, complex)
    for a in range(N):
        for c in range(N):
            for t, wt in zip(x, w):
                b = math.acos(t); p, q = 4*math.pi*a/N, 2*math.pi*c/N
                g = np.diag([np.exp(-.5j*p), np.exp(.5j*p)])@np.array([[math.cos(b/2), -math.sin(b/2)], [math.sin(b/2), math.cos(b/2)]])@np.diag([np.exp(-.5j*q), np.exp(.5j*q)])
                v = kron([(g@eps/math.sqrt(2)).reshape(-1)]*K); R += wt/2/N/N*np.outer(v, v.conj())
    return R                                                                  # order a1 b1 a2 b2 ...
def frame(K):                                                                 # frame spins 0..K-1, their partners K..2K-1, mean over the K! arrangements
    n = 2*K; S = np.outer(eps.reshape(-1), eps.reshape(-1))/2; E = np.zeros((2**n,)*2)
    base = kron([S]*K)
    for m in itertools.permutations(range(K)):
        order = [0]*n
        for k in range(K): order[k] = 2*k; order[K + m[k]] = 2*k + 1
        U = perm_op(n, order); E = E + (U@base@U.T).real/math.factorial(K)
    w, v = np.linalg.eigh(E); M = v@np.diag(np.sqrt(np.clip(w, 0, None)))@v.T@kron([eps]*n)      # amplitude A spins x B spins, sqrt(E) on the singlet of all pairs
    M = M/np.linalg.norm(M); T = M.reshape((2**K,)*4); r = np.einsum('ioju,kolu->ijkl', T, T.conj())           # A_F, B_F
    r = r.reshape((2,)*(4*K)); idx = [j for k in range(K) for j in (k, K + k)]; return r.transpose(idx + [2*K + j for j in idx]).reshape(4**K, 4**K)
for K in (1, 2, 3): check(f'a frame of {K} coupled pairs is the mean over one rotation', np.allclose(frame(K), mean_g(K), atol=1e-7))
rng = np.random.default_rng(3); good = True
for _ in range(20):
    h = rng.normal(size=4); h /= np.linalg.norm(h); g = h[0]*I2 + 1j*sum(h[k+1]*P[k] for k in range(3)); v = g@eps
    for b in range(3):
        rot = [np.trace(P[a]@g@P[b]@g.conj().T).real/2 for a in range(3)]; good &= np.allclose(v@P[b].T, -sum(rot[a]*P[a]@v for a in range(3)))
check('turn of B = turn of A about the rotated axis', good)
def share(rho, K):                                                            # norm of the turn of b1 in the span of O_rest * turn of a1
    w, u = np.linalg.eigh(rho); k = w > 1e-12; V = u[:, k]*np.sqrt(w[k]); d = 4**(K - 1); R = V.reshape(4, d, -1); aT = [np.kron(p, I2) for p in P]; bT = np.kron(I2, P[2])
    cols = [np.einsum('ij,jrk->irk', t, R) for t in aT]; target = np.einsum('ij,jrk->irk', bT, R)
    # least squares over operators X_a on the rest: target ~ sum_a X_a cols_a ; rows r of the rest decouple
    A = np.concatenate([c.transpose(1, 0, 2).reshape(d, -1) for c in cols]).T; B = target.transpose(1, 0, 2).reshape(d, -1).T
    X, *_ = np.linalg.lstsq(A, B, rcond=1e-10); return np.linalg.norm(A@X)**2/np.linalg.norm(B)**2
known = share(np.eye(16)/16, 2); s_ = [share(mean_g(K), K) for K in (2, 3, 4, 5)]
check('partners known: the turn of B is a state of its own', known < 1e-12, f'{known:.1e}'); check('partners not known: more and more a turn of A', all(a < b for a, b in zip(s_, s_[1:])) and s_[0] > 0, ' '.join(f'{x:.3f}' for x in s_))
K = 3; W = [np.eye(8)] + [kron([I2]*i + [P[a]] + [I2]*(K - i - 1)) for i in range(K) for a in range(3)]; p = rng.random(10); p /= p.sum()
J = sum(p[k]*np.kron(np.diag(np.eye(10)[k]), W[k]@np.eye(8)/8@W[k].conj().T) for k in range(10)); check('spins and quanta of definite labels are a product', np.allclose(J, np.kron(np.diag(p), np.eye(8)/8)))
def size(s, n, top=400000):                                                    # sum over q of q^s 2^-q m_J(q) n with n = 2J + 1
    q = np.arange(n - 1, top, 2, dtype=float); q = q[q > 0]; lm = gammaln(q + 1) - gammaln((q + n - 1)/2 + 1) - gammaln((q - n + 1)/2 + 1) + np.log(n/((q + n + 1)/2)); t = n*np.exp(s*np.log(q) + lm - q*math.log(2)); return t.sum() + t[-1]*q[-1]/2/(.5 - s)      # with the tail q^(s - 3/2)
for s in (0, -.5, -1): e = math.log(size(s, 81)/size(s, 41))/math.log(81/41); check(f'weight q^{s}: power of n', abs(e - (1 + 2*s)) < .03, f'{e:.3f} against {1 + 2*s}')
unit = lambda Ns, Nw, Nv: (4/3*Ns + 4*Nw + 16*Nv)/40; MPl = 1.22089e19; mu = MPl**2/(4*1.3e24); n2 = 4*math.pi*(MPl/mu)**2; extra = unit(4, 45, 12)
check('one entry is one unit of C_T', abs(unit(6, 4, 1) - 1) < 1e-12); print(f'     fields of the Standard Model {extra:.1f} entries, a frame of today has {n2:.1e}: the smallest length changes by {extra/2/n2:.0e}')
check('the constant of today against the last horizon of the levels', (1.4e6/3.58e61)**2 < 1e-109, f'{(1.4e6/3.58e61)**2:.0e}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
