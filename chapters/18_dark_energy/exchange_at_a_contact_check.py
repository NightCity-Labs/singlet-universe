"""An exchange at a contact of six pairs in which the two species go to different sites (chapter 18, the spread over the families).
Spins of one species: sites 0..3, f = 4, u = 5, total spin zero (5 states).
"""
import itertools, math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
def swap(a, b, n=6):
    U = np.zeros((2**n,)*2)
    for s in itertools.product((0, 1), repeat=n): t = list(s); t[a], t[b] = t[b], t[a]; U[int(''.join(map(str, t)), 2), int(''.join(map(str, s)), 2)] = 1
    return U
S = {(a, b): swap(a, b) for a, b in itertools.combinations(range(6), 2)}
J2 = 6*.75*np.eye(64) + sum(U - .5*np.eye(64) for U in S.values()); w, v = np.linalg.eigh(J2); Z0 = v[:, abs(w) < 1e-9]; assert Z0.shape[1] == 5
P = lambda a, b: Z0.T@S[min(a, b), max(a, b)]@Z0
I = np.eye(5); q = (I + P(4, 5))/2; r3 = lambda M: M/np.linalg.norm(M)            # a state of both species is a 5 x 5 matrix A x B
def variance(M):                                                                # spread of the shared contact K on the side with spin 1
    i, j, k, l = sites; K1 = (I + P(i, j)@P(k, l))/2; k10 = q@K1@q
    f = lambda X: k10@X@(I - q) + (I - q)@X@k10.T; m = np.vdot(M, f(M)); return m, np.vdot(f(M), f(M)) - m*m
res = {'all': set(), 'full': set(), 'K': set(), 'V': set()}
for sites in itertools.permutations(range(4)):
    i, j, k, l = sites; B = I - (P(i, 5) + P(j, 5) + P(i, j))/3; assert np.allclose(B@B, B) and abs(np.trace(B) - 4) < 1e-9
    for name, C in (('all', r3(I)), ('full', r3(B))):
        out = P(4, i)@C@P(4, j).T; M = q@out@(I - q) + (I - q)@out@q; res[name].add(round(np.linalg.norm(M)**2, 9))
        m, V = variance(r3(M)); res['K'].add(round(m, 9)); res['V'].add(round(V, 9))
check('the shared contact of every open state: mean 1/3, spread 2/9', res['K'] == {round(1/3, 9)} and res['V'] == {round(2/9, 9)})
check('weight of the open states after an exchange', res['all'] == {.6} and res['full'] == {.75}, f"all singlets {res['all']}, two full sites {res['full']}")
MP = 1.22089e28; m2 = 8.60e-3; km = 3.0856775814913673e19/6.582119569e-16; R2 = m2*m2/(4*math.sqrt(math.pi)/3)/MP*km
for t, b in (('all singlets', .6), ('two full sites', .75), ('complete', 1)): print(f'     {t}: {math.sqrt(2/9*b)*R2:.1f} km/s/Mpc')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
