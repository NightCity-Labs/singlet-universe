"""The energy by which a spin costs more with its partner far away than with its partner in the same patch (chapter 9).

A spin is a charge in the fundamental representation of U(n) on a shell of radius R, its partner one in the conjugate representation.
Each couples to the vector field and with the same strength to one scalar field, which is zero at a large distance.
Units: alpha = 1, R = 1. The energy of a source rho of the scalar field is that of the field of lowest energy, -1/2 int rho phi.
"""
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
def generators(n):
    out = [np.diag([1.]*n)/np.sqrt(2*n)] + [np.diag([1.]*k + [-k] + [0.]*(n-k-1))/np.sqrt(2*k*(k+1)) for k in range(1, n)]
    for i in range(n):
        for j in range(i):
            a = np.zeros((n, n), complex); a[i, j] = a[j, i] = .5; b = np.zeros((n, n), complex); b[i, j] = -.5j; b[j, i] = .5j; out += [a, b]
    return [np.array(t, complex) for t in out]
def shells(d, m=300):                                                        # int rho1 rho2/|x-y| of two unit shells at the distance d, by Gauss integration
    x, w = np.polynomial.legendre.leggauss(m); r = np.sqrt(1 + d*d + 2*d*x); return .5*(w/np.maximum(r, 1)).sum()
self_ = shells(0.)
check('shell with itself, and at a distance', abs(self_ - 1) < 1e-9 and abs(shells(5.) - .2) < 1e-9)
for n in (2, 3, 5):
    T = generators(n); one = np.eye(n)
    a = [np.kron(t, one) for t in T]; b = [np.kron(one, -t.conj()) for t in T]                    # spin and partner
    s = np.eye(n).reshape(-1)/np.sqrt(n); mean = lambda X: (s@X@s).real
    C = mean(sum(x@x for x in a)); cross = mean(sum(x@y for x, y in zip(a, b)))
    check(f'n = {n}: charges', abs(C - n/2) < 1e-12 and abs(cross + n/2) < 1e-12, f'{C:.2f} {cross:.2f}')
    def energy(d):                                                            # singlet with its two shells at the distance d
        vector = .5*(2*C*self_ + 2*cross*shells(d)); scalar = -.5*(2*C*self_ - 2*cross*shells(d)); return vector, scalar
    v0, s0 = energy(0.); v1, s1 = energy(1e6)
    check(f'n = {n}: far minus near', abs(v1 + s1 - v0 - s0 - n) < 1e-4, f'{v1+s1-v0-s0:.4f} n-times {(v1+s1-v0-s0)/n:.4f}; vector alone {(v1-v0)/n:.4f}, scalar alone {(s1-s0)/n:.4f}')
    check(f'n = {n}: at a distance', abs(sum(energy(4.)) + n/4) < 1e-6, 'energy -n alpha/r')
print('energy n alpha/R against 1/R:  alpha = 1/n;  with the vector field alone 2/n')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
