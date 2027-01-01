"""Two sets of pairs with no couple between them (chapter 18, a constant of the whole Universe has to follow from a law).

Phi for N pairs: every pair is one singlet of A and B relative to a common rotation, and the mean over the rotation is the state sum over j of sqrt(weight) |j j> between the A spins and the B spins, a singlet of all.
1. In Phi itself two sets of free pairs are correlated through the common rotation.
2. After a record that finds no couple between the sets (total spin zero of the A spins of set 1, and of the B spins) the state is a product: the first set has the same state for every state of the second.
3. With one couple left between the sets it is no product.
"""
import itertools, math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def total(n, sites):
    out = []
    for m in s:
        t = np.zeros((2**n,)*2, complex)
        for k in sites: t += np.kron(np.kron(np.eye(2**k), m), np.eye(2**(n - k - 1)))
        out.append(t)
    return out
def casimir(n, sites): return sum(t@t for t in total(n, sites))
def proj(n, sites, j):
    w, v = np.linalg.eigh(casimir(n, sites)); u = v[:, abs(w - j*(j + 1)) < 1e-9]; return u@u.conj().T
N1, N2 = 4, 2; N = N1 + N2                                                     # A spins 0..5 with their pair partners B 0..5; set 1 = pairs 0..3, set 2 = pairs 4, 5
P = proj(N, range(N), 0)                                                      # the mean over a common rotation of the B spins projects the A spins (and B) on the singlets of the algebra; Phi restricted to total spin zero of A
eps = np.array([[0, 1], [-1, 0]]); E = np.array([[1.]])
for _ in range(N): E = np.kron(E, eps)
psi = P@E; psi = psi/np.linalg.norm(psi)                                      # amplitude matrix, A spins (rows), B spins (columns)
def split(M): return M.reshape(2**N1, 2**N2, 2**N1, 2**N2).transpose(0, 2, 1, 3).reshape(4**N1, 4**N2)      # set 1 | set 2
rank = lambda M: int((np.linalg.svd(split(M), compute_uv=False) > 1e-10).sum())
check('free pairs of both sets are correlated through the common rotation', rank(psi) > 1, f'{rank(psi)} terms')
one, two = range(N1), range(N1, N)
Q0 = proj(N, one, 0)@proj(N, two, 0); cut = Q0@psi@Q0.T; p0 = np.linalg.norm(cut)**2; cut = cut/np.linalg.norm(cut)
check('no couple between the sets: a product', rank(cut) == 1, f'found with the probability {p0:.3f}')
r = split(cut); r1 = r@r.conj().T; rng = np.random.default_rng(1)
v = rng.normal(size=4**N2) + 1j*rng.normal(size=4**N2); c = r@v; c = np.outer(c, c.conj())/np.vdot(c, c)
check('whatever is found in the second set, the first is in the same state', np.allclose(c, r1))
Q1 = proj(N, one, 1)@proj(N, two, 1); lk = Q1@psi@Q1.T; lk = lk/np.linalg.norm(lk)
check('couples between the sets: no product', rank(lk) > 1, f'{rank(lk)} terms')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
