"""The exchange that leaves the vacuum as it was (chapter 18, Proposition on the permanent vacuum).

1. Exchanges for which the vacuum (u, u) is stationary, 2H D u = eps S u = eps S^+ u, and that lose nothing: the whole weight is at H = eps/2b, whatever S does elsewhere.
2. The sign of D Pi + Pi D is one of them. With a loss the rate is lower by the same factor.
3. Hops at fixed size: squared overlap 0.62 after the time 1/H_* for a broad packet.
"""
import math
import numpy as np
from scipy.integrate import quad
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
rng = np.random.default_rng(1); n = 60; d = np.arange(1, n + 1.); D = np.diag(d)
for x in (.3, .8):
    u = np.sqrt(d*x**(d - 1)); u /= np.linalg.norm(u); b = np.linalg.norm(d*u); t = d*u/b
    w, V = np.linalg.eigh(np.outer(d*u, u) + np.outer(u, d*u)); g = np.where(abs(w) > 1e-9*abs(w).max(), np.sign(w), 1); T = V@np.diag(g)@V.T
    F = np.linalg.qr(np.column_stack([u, t, rng.normal(size=(n, n - 2))]))[0]; R = np.eye(n); R[2:, 2:] = np.linalg.qr(rng.normal(size=(n - 2, n - 2)))[0]; S = T@F@R@F.T      # the same on u and D u, anything elsewhere
    for X in (T, S):
        check('lossless, and the vacuum is stationary at both ends', np.allclose(X@X.T, np.eye(n)) and np.allclose(X@u, t) and np.allclose(X.T@u, t))
        K = np.diag(d**-.5)@X@np.diag(d**-.5); v = np.sqrt(d)*u; v /= np.linalg.norm(v); q, e, p = np.linalg.svd(K)
        check('its whole weight is at the rate 1/b', abs(sum((p@v)[abs(e*b - 1) < 1e-8]**2) - 1) < 1e-8)
    for c in (.9, .5):                                                         # a loss: the weight is at c/b
        v = np.sqrt(d)*u; v /= np.linalg.norm(v); q, e, p = np.linalg.svd(np.diag(d**-.5)@(c*S)@np.diag(d**-.5)); check('with a loss the rate is lower by the same factor', abs(sum((p@v)[abs(e*b - c) < 1e-8]**2) - 1) < 1e-8)
re, im = (quad(lambda y: .5*y*y*math.exp(-y)*f(math.sqrt(6)/y), 0, 80, limit=2000)[0] for f in (math.cos, math.sin))
check('hops at fixed size do not leave it stationary', abs(re*re + im*im - .617) < 2e-3, f'{re*re + im*im:.4f}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
