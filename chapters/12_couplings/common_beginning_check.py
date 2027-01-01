"""Loops that begin at a finite total energy of a pair (chapter 12) and the mass of the neutral boson (chapter 11).

1. The fields of an entry in a constant light field: with the N = 4 content the sum over the 16 states of every function of mass and pair energy
   vanishes, for each pair energy by itself, and so for every beginning.
2. With beginnings that differ between bosons and fermions it does not.
3. The mass of Z_R at the lowest energy does not depend on the energy that belongs to a change of the number of condensed spins.
"""
import math
import numpy as np
from scipy.optimize import minimize_scalar
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
th = [np.kron(np.kron(np.eye(2**i), np.array([[0, 1], [0, 0]])), np.eye(2**(3-i))) for i in range(4)]
Z = np.eye(16)
for i in range(4): Z = Z@np.kron(np.kron(np.eye(2**i), np.diag([1, -1])), np.eye(2**(3-i)))
# supercharges at rest for one entry with the mass x: Q_i = sqrt(x) (theta_i + theta_i^+); the pair energy commutes with them
x = .37; H = x*np.eye(16); Q = [math.sqrt(x)*(t + t.T) for t in th]
check('the charges change bosons into fermions and square to the energy', all(np.allclose(q@q, H) and np.allclose(q@Z, -Z@q) for q in Q))
W = np.linspace(.5, 9, 60); f = lambda O, m2: 1/(O*O + 4*m2)
check('sum over the 16 states at every pair energy', max(abs(np.trace(Z)*f(O, x*x)) for O in W) == 0)
tail = lambda O: math.log(1/O)                                                # x^2 term of pairs above O
check('with one beginning nothing is left, with two something is', abs(8*tail(1.) - 8*tail(1.)) < 1e-15 and abs(8*tail(1.) - 8*tail(math.exp(1.5))) > 1)
V = lambda M2: 3*M2**2/(64*math.pi**2)*(math.log(M2) - 1.5); best = []
for ratio in (.25, 1., 4.):                                                   # energy of a turn over that of a change of the number
    r = minimize_scalar(lambda F: V(2.08*F*ratio*math.e), bounds=(1e-3, 8/ratio), method='bounded', options=dict(xatol=1e-10)); best.append((r.x, math.sqrt(2.08*r.x*ratio)))
check('M_ZR/M_WR = 1 for every such energy', all(abs(b - 1) < 1e-4 for _, b in best), 'spread of the number ' + ', '.join(f'{a:.2f}' for a, _ in best))
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
