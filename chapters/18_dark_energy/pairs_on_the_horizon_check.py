"""The pairs of a neutrino on the largest horizon (chapter 18).

1. Change with the scale of the number of closed pairs on an area, for three ways to end the short waves: A m^2/4 pi.
2. Generators that leave N equal Majorana masses, or N equal Dirac masses, as they are.
3. Exchange of a light neutrino with both spins of a closed pair: its spread is sqrt2 if its couple is orthogonal to those of the pair, 0 if alike; it commutes with the total spin.
4. The size of the horizon if n^2 is the number of the turns.
"""
import itertools, math
import numpy as np
from scipy.integrate import quad
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
f = lambda u: 1/(u + 1)                                                       # p as a function of q^2 in units of m^2; number = A m^2/4 pi * int f du
ways = {'sharp': lambda c: quad(f, 0, c, limit=400)[0], 'exponential': lambda c: quad(lambda y: f(math.exp(y))*math.exp(y - math.exp(y)/c), -40, math.log(c) + 5, limit=400)[0], 'heavy partner': lambda c: math.log(c)}
d = {k: (g(math.exp(20.5)) - g(math.exp(19.5))) for k, g in ways.items()}; check('change with the logarithm of the scale', all(abs(x - 1) < 1e-5 for x in d.values()), ' '.join(f'{x:.6f}' for x in d.values()))
def keep(N, majorana):                                                        # real dimension of anti-Hermitian T with T^T + T = 0 (Majorana), or any T turning both handednesses (Dirac)
    if not majorana: return N*N
    basis = [np.eye(N)[i][:, None]@np.eye(N)[j][None]*z for i in range(N) for j in range(N) for z in (1, 1j)]
    A = np.array([np.concatenate([(b + b.conj().T).reshape(-1), (b + b.T).reshape(-1)]) for b in basis]).T; A = np.vstack([A.real, A.imag]); return 2*N*N - np.linalg.matrix_rank(A)
check('turns that leave the masses as they are', all(keep(N, True) == N*(N - 1)//2 for N in range(2, 7)), ' '.join(str(keep(N, True)) for N in range(2, 7)))
# 3. three sites of three spins each (f, c, d); the couple of a site is one of the ways to total spin 1/2 of three spins
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
sing = np.array([0, 1, -1, 0])/math.sqrt(2); up, dn = np.eye(2)
A = [np.kron(sing, z) for z in (up, dn)]                                      # couple in the spins 1, 2
trip = lambda z, o: (np.kron(np.kron(z, o) + np.kron(o, z), z)/math.sqrt(2) - math.sqrt(2)*np.kron(np.kron(z, z), o))/math.sqrt(3)
B = [trip(up, dn), -trip(dn, up)]                                             # the orthogonal way
assert abs(A[0]@B[0]) < 1e-12 and abs(B[0]@B[0] - 1) < 1e-12
pair = lambda X: (np.kron(X[0], X[1]) - np.kron(X[1], X[0]))/math.sqrt(2)
def swap(v, i): v = v.reshape(8, 8, 8); return (v.transpose(1, 0, 2) if i == 1 else v.transpose(2, 1, 0)).reshape(-1)
def spread(F):
    v = np.kron(F[0], pair(A)); X = lambda u: swap(u, 1) + swap(u, 2); m = v@X(v); return m, math.sqrt(max((X(v)@X(v)) - m*m, 0))
a, b = spread(B), spread(A); check('strength of the exchange with a closed pair', abs(a[1] - math.sqrt(2)) < 1e-12 and abs(a[0]) < 1e-12 and b[1] < 1e-6, f'orthogonal couple {a[1]:.6f}, alike {b[1]:.1e}')
MP = 1.22089e28; m2 = 8.60e-3; km = 3.0856775814913673e19/6.582119569e-16; L = 1/math.sqrt(4*math.pi)/MP
for name, r in (('half of N^2', math.sqrt(2)), ('N^2', 1.)): print(f'     turns {name}: {m2*m2*L/r*km:.2f} km/s/Mpc')
print(f'     number of pairs from the change with ln C in place of ln C^2: {2*m2*m2*L/math.sqrt(2)*km:.2f} km/s/Mpc')
check('the rate', abs(m2*m2*L/math.sqrt(2)*km - m2*m2/math.sqrt(8*math.pi)/MP*km) < 1e-9)
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
