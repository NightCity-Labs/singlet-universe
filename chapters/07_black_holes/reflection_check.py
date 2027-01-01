"""Reversal on a marked set of frames and admissibility on the causal layer."""
from math import cos, exp, log, pi, sin, sqrt
from scipy.optimize import brentq
import numpy as np


def packet(k, delta):
    # A finite packet never reaches the auxiliary upper end of this array.
    n = 64
    j = np.arange(n)
    before = np.exp(1j*k*j) * np.where((j >= 14) & (j <= 46), np.sin(pi*(j-14)/32)**2, 0)
    before /= np.linalg.norm(before)
    left, right = before.copy(), np.zeros_like(before)
    for _ in range(n):
        assert right[-1] == 0
        left, right = np.r_[left[1:], 0], np.r_[np.exp(1j*delta)*left[0], right[:-1]]
        np.testing.assert_allclose(np.vdot(left, left)+np.vdot(right, right), 1)
    np.testing.assert_allclose(right, np.exp(1j*delta)*before[::-1], atol=1e-14)
    slope = np.angle(np.vdot(right[:-1], right[1:]))
    assert abs(np.exp(1j*slope) - np.exp(-1j*k)) < 1e-12


def layer(s):
    def f(x):
        return x**(4/3)*(log(2*(9*s/(4*x))**(1/3))-5/4)
    threshold = 1/(4*9**(1/3))
    x0 = brentq(lambda x: f(x)-threshold, .0001, .1, xtol=1e-15)
    for factor in [.999, 1, 1.001, 1.3]:
        x = x0 * factor
        # Independently minimize the incoming width w(t) via its derivative.
        t = brentq(lambda t: .75 - f(x)/(3*t**(4/3)), x, 2)
        width = .75*t + f(x)/t**(1/3)
        if factor == 1:
            assert abs(3*width-1) < 1e-11
        else:
            assert (3*width > 1) == (factor > 1)
        radius = (9*x*x*s/4)**(1/3)
        k = 1/(6*pi*x)
        assert abs(k*radius**1.5*4*pi/sqrt(s)-1) < 1e-12
        for delta in [0., .53, pi]:
            packet(k, delta)
    print("mu*tau, radians per couple", x0, 1/(6*pi*x0))
    return 1/(6*pi*x0)


if __name__ == '__main__':
    assert abs(layer(2953.25 / 6.658e-30)-3.00253) < 1e-5
    assert abs(layer(1.4852e-12 / 6.658e-30)-1.9034) < 1e-5
    # Trace the canonical one-form for a general anisotropic metric.
    rng = np.random.default_rng(42)
    for _ in range(20):
        h = rng.normal(size=3)
        g = np.exp(rng.normal(size=3))
        U = np.sqrt(g.prod())
        dU = rng.normal()
        dg = (2*dU/(3*U))*g
        K = -h
        q = U*np.dot((K.sum()-K)/g, dg)/(16*pi)
        assert abs(q + h.sum()*dU/(12*pi)) < 1e-13
    print("Packet, layer and canonical pressure checks passed")
