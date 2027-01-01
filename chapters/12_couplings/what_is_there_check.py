"""Four statements of chapters 9, 12, 13 and 14 on which states are there.

1. (12) A state that is allowed in one of several divisions lies in the space that all divisions allow, with the weight one. The mean of the
   divisions gives a state weights between 0 and 1, and by Eq. (share) a weight where a frame has no state.
2. (9)  A massless two-component fermion that is coupled to states of three particles alone stays massless at momentum zero.
3. (13) The exchange that is a function of an odd interaction and its own inverse is the isometry in the polar decomposition.
4. (14) Two cases that are recorded in many sets of spins exclude each other.
"""
import math
import numpy as np
from scipy.linalg import orth, polar
rng = np.random.default_rng(4); ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
B = [np.linalg.qr(rng.normal(size=(40, 6)))[0] for _ in range(4)]; U = orth(np.hstack(B)); P = U@U.T; M = sum(b@b.T for b in B)/4
v = B[2]@rng.normal(size=6); v /= np.linalg.norm(v)
check('weight in the allowed space and in the mean of the divisions', abs(v@P@v - 1) < 1e-12 and .2 < v@M@v < .9, f'{v@P@v:.3f} and {v@M@v:.3f}')
w = lambda x: 1 - 4/math.pi**2/x
check('the share has a weight below the gap and a negative one below 0.41', w(.5) > .1 and w(.4) < 0 and abs(4/math.pi**2 - .405) < 1e-3, f'{w(.5):.2f} at 0.5/R3')
# 2. self-energy p-slash A(p^2) from a continuum of three particles: the pole stays at p^2 = 0; with one partner of the other handedness it moves
s = np.linspace(1.2, 30, 4000); r = .02*(s - 1.2)**2/s**2/s; A = lambda q2: np.sum(r/(s - q2))*(s[1] - s[0])
check('states of three particles are finite at p = 0, so that p-slash (1 + A) vanishes only there', all(1 + A(x) > 1 and np.isfinite(A(x)) for x in np.linspace(-3, 1, 9)), f'A(0) = {A(0.):.4f}')
m = .3; H = lambda p: np.array([[p, m], [m, -p]]); check('with a partner of the opposite handedness there is one', abs(np.linalg.eigvalsh(H(0.))[1] - m) < 1e-12)
# 3
c = np.array([1, 0, 0.]); W = np.diag([1., math.sqrt(2/3)]); h = np.block([[np.zeros((2, 2)), W.T], [W, np.zeros((2, 2))]]); e, u = np.linalg.eigh(h); E = u@np.diag(np.sign(e))@u.T
check('sign of the interaction is the isometry', np.allclose(E@E, np.eye(4)) and np.allclose(E[2:, :2], polar(W)[0]) and np.allclose(E[2:, :2], np.eye(2)))
G = rng.normal(size=(2, 2)); G = G if np.linalg.det(G) else np.eye(2); h = np.block([[np.zeros((2, 2)), G.T], [G, np.zeros((2, 2))]]); e, u = np.linalg.eigh(h)
check('the same for any amplitude', np.allclose((u@np.diag(np.sign(e))@u.T)[2:, :2], polar(G)[0]))
# 4
sets = lambda q: math.log(.01)/math.log(abs(q)); check('sets that make the overlap of two positions smaller than a percent', sets(1/8) < 3 and sets(1 - 1e-6) < 5e6, f'{sets(1/8):.1f} for the overlap 1/8 in each, {sets(1-1e-6):.1e} if they differed by a part in a million')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
