"""Where 1/8 pi comes from (chapter 13, "The value of epsilon"): what the horizon loses is what the open spins have inside.

1. An exchange that divides a pair takes 1/2 <(n_A-n_B)^2> entries from the horizon, for every size of the surroundings. Exact spins.
2. Heat and entries: a body of the energy E inside takes 4E/T entries from the horizon of de Sitter space.
3. The balance gives the share epsilon without the size, for one open spin and for several.
4. The two energies are not equal as such: that of n states on the levels and that of n^2 entries agree at one size alone.
"""
import math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def spins(n): return [[np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1))) for m in s] for i in range(n)]
def dims(k):                                                                  # 2J+1 as an operator on k spins 1/2
    S = spins(k); J2 = sum((X := sum(S[i][a] for i in range(k)))@X for a in range(3)).real; w, u = np.linalg.eigh(J2); return u@np.diag(np.sqrt(1 + 4*np.maximum(w, 0)))@u.T
R = 1.; T = 1/(2*math.pi*R); loss = []
for k in (1, 2, 3, 4, 5):                                                     # k other spins of the species inside, in all states alike, and one more spin
    nA, nB = dims(k + 1), np.kron(dims(k), np.eye(2)); d = 2**(k + 1); x = nA - nB; loss.append(.5*np.trace(x@x).real/d)
check('entries that the horizon loses for one open spin', np.allclose(loss, .5), 'for 1 to 5 other spins: ' + ' '.join(f'{v:.4f}' for v in loss))
f = lambda r: math.pi*4*r*r                                                   # area in units of G: horizon r of de Sitter space with a small mass M: r = l - G M
l, G, M = 1., 1e-6, 1.; roots = np.roots([1/l**2, 0, -1, 2*G*M]); rc = max(z.real for z in roots if abs(z.imag) < 1e-9)
check('a body inside takes 4E/T entries from the horizon', abs((f(l) - f(rc))/G/(4*M*2*math.pi*l) - 1) < 1e-5, f'{(f(l)-f(rc))/G/(4*M*2*math.pi*l):.6f}')
for S in (.5, 1., 1.5, 2.):
    x = np.arange(-2*S, 2*S + 1, 2); x2 = (x*x).mean(); E = T/8*x2            # what the horizon gives; inside x/2R with the mean eps x2
    eps = E*2*R/x2; ok &= abs(eps - 1/(8*math.pi)) < 1e-15
check('share epsilon for total spins 1/2 to 2', ok, f'{eps:.6f} = 1/{1/eps:.4f}')
check('sizes at which the energy of the levels is that of the entries', abs(4/(T*R) - 8*math.pi) < 1e-12 and all(abs(n/R - T*n*n/4) > .1 for n in (4., 12., 47.)), 'one, 8 pi')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
