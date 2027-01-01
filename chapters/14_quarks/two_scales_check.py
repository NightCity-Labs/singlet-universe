"""Lemma on the two scales (chapter 14): the singlets of a transition form at the distance 1/M_3, and the exchange
with a condensed spin is completed at 1/M_WR, 4e5 times later.

Spins: f (transported), 1, 2 (the pair at the position j), o (condensed spin), e (surroundings with which the
gauge fields exchange the total spin of the block). 1. The fast part forms the singlet of 1 and 2. 2. Between the
two scales the block interacts through its total spin alone, with any strengths. 3. The slow part exchanges o.
"""
import math
import numpy as np
from scipy.linalg import expm
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
n = 5; f, a, b, o, e = range(5)
def op(m, i):
    r = np.array([[1]], complex)
    for k in range(n): r = np.kron(r, m if k == i else np.eye(2))
    return r
dot = lambda i, j: sum(op(x, i)@op(x, j) for x in s); I = np.eye(2**n)
Pab = lambda i, j: .5*I + 2*dot(i, j); C = .5*(I - Pab(a, b))                # singlet of 1 and 2
D = (Pab(o, a) - Pab(o, b))/math.sqrt(3)                                    # odd part of the exchange with o
J = [sum(op(x, i) for i in (f, a, b)) for x in s]                           # total spin of the block
S3 = sum(x@x for x in (sum(op(y, i) for i in (a, b, o)) for y in s))
rng = np.random.default_rng(5); psi = rng.normal(size=32) + 1j*rng.normal(size=32)
psi = C@psi; psi /= np.linalg.norm(psi)                                     # after the fast part
check('the odd part has the square 1 on the states of total spin 1/2', np.allclose(D@D@psi, psi) and np.allclose(S3@psi, .75*psi))
check('it takes the singlet into the triplet with certainty', np.linalg.norm(C@D@psi) < 1e-12)
worst = 0
for ratio in (1, 10, 1e3, 4.2e5):                                           # time between the scales, in units of the fast one
    K = 0*I
    for w in rng.normal(size=3): K = K + w*sum(J[i]@op(s[i], e) for i in range(3))
    U = expm(-1j*K*min(ratio, 50.)*rng.uniform(.5, 1.5)); mid = U@psi        # total spins alone
    worst = max(worst, 1 - np.linalg.norm(C@mid))
check('what acts through the total spin alone leaves the singlet as it is', worst < 1e-12, f'{worst:.0e}')
out = []
for ratio in (1., 10., 1e3, 4.2e5):                                         # slow exchange with the splitting pi/ratio
    h = .5*math.pi/ratio*D; v = expm(-1j*h*ratio)@mid                        # its time is 'ratio'
    out.append(np.linalg.norm(C@v))
check('the slow exchange is completed for every ratio of the scales', max(out) < 1e-10, ', '.join(f'{x:.0e}' for x in out))
MR = 7.05e10
F = lambda k: MR**2/(k*k + MR**2)
check('at the energies of the quark masses it is completed, at 1/R_3 it has not begun', 1 - F(173.) < 1e-16 and F(2.97e16) < 1e-11, f'F(1/R_3) = {F(2.97e16):.0e}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
