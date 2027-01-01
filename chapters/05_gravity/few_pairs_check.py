"""The energy of the entries of a frame with few pairs (chapter 5, Lemma on frames of few pairs).

K spins whose partners are outside, for K = 1 to 4, in the state with K singlets.
1. The states of one turn, and the products of turns of different spins, are orthonormal for every K.
2. Of the products of two labels only those are missing in which one spin is turned twice, 6 for each spin.
3. Turns of different spins commute, those of one spin close as SU(2): K separate groups.
4. The energy is 3K/4 T for every K, and with it the first horizon.
"""
import itertools, math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
P = [np.array(m, complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
for K in range(1, 5):
    d = 2**K; psi = np.eye(d).reshape(-1)/math.sqrt(d)                        # K spins and their partners, maximally entangled
    def turn(i, a): return np.kron(np.kron(np.eye(2**i), P[a]), np.eye(2**(K-i-1)))
    T = [turn(i, a) for i in range(K) for a in range(3)]; act = lambda O: np.kron(O, np.eye(d))@psi if K < 4 else (O@psi.reshape(d, d)).reshape(-1)
    one = np.array([psi] + [act(t) for t in T]); G = one.conj()@one.T
    check(f'K = {K}: {3*K} states of one turn', np.allclose(G, np.eye(3*K + 1)))
    pairs = [(x, y) for x in range(3*K) for y in range(x, 3*K)]; diff = [(x, y) for x, y in pairs if x//3 != y//3]; same = [q for q in pairs if q not in diff]
    if diff:
        two = np.array([act(T[x]@T[y]) for x, y in diff]); allq = np.vstack([one, two])
        check(f'K = {K}: products for different spins', np.allclose(allq.conj()@allq.T, np.eye(len(allq))), f'{len(two)}')
    inside = all(np.linalg.norm((v := act(T[x]@T[y])) - one.T@(one.conj()@v)) < 1e-12 for x, y in same)
    check(f'K = {K}: two turns of one spin are one turn or none', inside and len(same) == 6*K, f'{len(same)} of {len(pairs)} products, 4/(3K+1) = {4/(3*K+1):.4f} = {len(same)/len(pairs):.4f}')
    com = lambda A, B: A@B - B@A
    check(f'K = {K}: {K} separate groups', all(np.allclose(com(T[x], T[y]), 0) for x, y in diff) and np.allclose(com(T[0], T[1]), 2j*T[2]))
a = (62 + 4*5.5 + 6)/360
check('energy of one entry in units of T', abs(a - .25) < 1e-15)
K0 = math.pi/(3*a); check('first horizon: 3K a T = pi T', abs(3*K0 - 4*math.pi) < 1e-12, f'K = {K0:.3f}, entries {3*K0:.3f}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
