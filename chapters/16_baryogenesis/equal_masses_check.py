"""At which scale the three heavy neutrinos have equal masses (chapter 16, Proposition on the difference of the masses).

Six spins: four carry the family (total spin 1, three states), two are the A spin and its partner in the condensate.
Fields are modes with at most one quantum. A gauge field couples to all three families alike, the light field by a family matrix.
1. An operator on the A spin and its partner is a multiple of the unit matrix in the space of the families.
2. With a field that the families share the three energies at rest stay equal.
3. With the light field they differ by the sum over all of its modes, from the lowest to the highest.
4. Equal energies with the light field need a part of the binding that acts on the family: no operator that commutes with the
   permutations of the four spins supplies it.
"""
import itertools
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def op(m, i, n=6): return np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1)))
S = [[op(x, i) for x in s] for i in range(6)]
dot = lambda i, j: sum(S[i][x]@S[j][x] for x in range(3)).real
swap = lambda i, j: 2*dot(i, j) + .5*np.eye(64)
J2 = 3*np.eye(64) + 2*sum(dot(i, j) for i, j in itertools.combinations(range(4), 2))
Jz = sum(S[i][2] for i in range(4)).real; Kz = (S[4][2] + S[5][2]).real
bind = dot(4, 5)                                                              # A spin and partner: singlet
w, v = np.linalg.eigh(J2 + 10*(Jz - np.eye(64))@(Jz - np.eye(64)) + 100*(bind + .75*np.eye(64)))
F = v[:, np.abs(w - 2) < 1e-8]                                                # three states of the family
r = lambda X: F.T@X@F
check('three states of the family', F.shape[1] == 3)
b = r(bind); check('the binding is a multiple of the unit matrix', np.allclose(b, b[0, 0]*np.eye(3)), f'{b[0,0]:.3f}')
P = [r(swap(i, j)) for i, j in itertools.combinations(range(4), 2)]
null = np.linalg.svd(np.vstack([np.kron(p, np.eye(3)) - np.kron(np.eye(3), p.T) for p in P]))[1]
check('only multiples of the unit matrix commute with the permutations', (null < 1e-9).sum() == 1)
Y = .3*P[0] + .8*P[3] - .5*P[5]                                               # a family matrix made of exchanges
g = 2e-3; k = np.exp(np.linspace(0, 13, 14)); M = -100.
def low(family, modes):                                                       # exact, at most one quantum, energy k of a mode, vertex g sqrt(k)
    n = 3*(1 + len(modes)); H = np.zeros((n, n)); H[:3, :3] = M*np.eye(3)
    for a, q in enumerate(modes):
        i = 3*(a + 1); H[i:i+3, i:i+3] = (M + q)*np.eye(3); H[:3, i:i+3] = g*np.sqrt(q)*family; H[i:i+3, :3] = g*np.sqrt(q)*family.T
    return np.linalg.eigvalsh(H)[:3] - M
e = low(np.eye(3), k); check('a field that the families share leaves the energies equal', np.ptp(e) < 1e-15*4*k[-1], f'common shift {e[0]:.3e}, spread {np.ptp(e):.0e}, rounding {1e-16*k[-1]:.0e}')
e = low(Y, k); y2 = np.sort(np.linalg.eigvalsh(Y@Y.T))[::-1]
check('the light field separates them', np.allclose(e, -g*g*len(k)*y2, rtol=1e-4), f'{np.ptp(e):.3e}')
half = low(Y, k[:7]); check('every mode up to the highest contributes alike', abs(np.ptp(e)/np.ptp(half) - 2) < 1e-3, f'{np.ptp(e)/np.ptp(half):.4f} for twice the range of ln k')
A = Y@Y.T; rest = A - np.trace(A)/3*np.eye(3); proj = sum(np.sum(rest*c)*c for c in [np.eye(3)/3**.5])
check('no binding that is blind to the family cancels the difference', np.linalg.norm(rest) > .1 and np.linalg.norm(proj) < 1e-12)
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
