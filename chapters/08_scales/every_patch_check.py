"""The energy of a patch at the end of a level does not depend on what the patch contains (chapter 8).

1. Thermal quanta of a Weyl field in a ball (hyperbolic space, T = 1/2 pi R, R = 1), volume cut at the
   distance l from the surface. The energy found together with an odd and with an even number of quanta.
2. The coefficient a counts massless fields. The contents that belong to one and to three unpaired spins in
   every patch, and the weight of the second in a space of N patches.
3. The unit operator on a spin gives no new state: three turns, and not four, are orthogonal to the state.
"""
import math
from fractions import Fraction as F
import numpy as np
from scipy.integrate import quad
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
g = lambda w: (w*w + .25)/math.pi**2                       # modes of a Weyl field per volume
n = lambda w: 1/(math.exp(2*math.pi*w) + 1)
ln = quad(lambda w: g(w)*math.log(math.tanh(math.pi*w)), 0, 12)[0]
e1 = quad(lambda w: g(w)*w*n(w), 0, 12)[0]
e2 = quad(lambda w: g(w)*w*n(w)/math.tanh(math.pi*w), 0, 12)[0]
check('mean sign of the number of quanta', abs(ln*2*math.pi + 7/96) < 1e-6, f'exponent {ln*2*math.pi:.6f} R^2/l^2, -7/96 = {-7/96:.6f}')
out = []
for l in (.3, .2, .1):
    V = 2*math.pi/l**2; s = math.exp(V*ln)                 # <(-1)^N>
    E, Es = V*e1, -V*e2*s                                  # <E>, <E (-1)^N>
    even, odd = (E + Es)/(1 + s), (E - Es)/(1 - s)
    out.append(abs(odd/even - 1)); print(f'     l = {l}: probability of odd {(1-s)/2:.4f}, energy odd/even {odd/even:.5f}')
check('the same energy with an odd and with an even number', out[-1] < 5e-3 and out[0] > out[1] > out[2])
a = lambda vectors: vectors*(F(62) + F(11, 2))/360
check('a for one and for three unpaired spins in every patch', (a(3), a(15)) == (F(9, 16), F(45, 16)), f'{a(3)}, {a(15)}')
n0 = math.sqrt(4*math.pi); w = math.exp(-2.25*(2*n0/3 - 1))
print(f'     weight of three spins in one patch after level 0: {w:.3f}; in every one of 100 patches: {w**100:.0e}')
mean = (float(a(3)) + w*float(a(15)))/(1 + w)
check('a mean of the two is no number of fields', all(abs(mean - float(a(k))) > 1e-3 for k in range(1, 16)), f'{mean:.4f} = {mean/float(a(3)):.2f} x 9/16')
rng = np.random.default_rng(0); psi = np.eye(2).reshape(4)/math.sqrt(2)   # a spin with its partner
S = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
v = np.array([np.kron(s, np.eye(2))@psi for s in S]); G = v.conj()@v.T
new = np.linalg.matrix_rank(np.vstack([psi, v])) - 1
check('one spin has three turned states beside the state itself', np.allclose(G, np.eye(4)) and new == 3)
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
