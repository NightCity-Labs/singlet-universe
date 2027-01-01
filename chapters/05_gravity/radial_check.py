"""Coherent and recorded returns through a moving spin cut (chapter 5)."""
import numpy as np
from numpy.testing import assert_allclose


def check(q, length):
    alpha = 1/np.sqrt(1-q)
    beta = np.sqrt(q)*alpha
    d = np.arange(1, length+1)
    off = -beta*np.sqrt(d[:-1]*d[1:])/2
    h = np.diag(alpha*d) + np.diag(off, 1) + np.diag(off, -1)
    energy, states = np.linalg.eigh(h)
    for t in (0, .35, 1.57, np.pi, 4.5, 2*np.pi):
        a = np.cos(t/2)+1j*alpha*np.sin(t/2)
        b = 1j*beta*np.sin(t/2)
        amps = np.sqrt(d)*(b/a)**(d-1)/a**2
        independent = states @ (np.exp(-1j*energy*t)*states[0])
        assert_allclose(independent, amps, atol=3e-12, rtol=0.)
        direct = np.sum(states[0]**2*np.exp(-2j*energy*t))
        assert_allclose(amps @ amps, direct, atol=3e-12)
        if t == np.pi:
            assert_allclose(abs(direct)**2, 1)
            recorded = np.sum(abs(amps)**4)
            assert_allclose(recorded, (1-q)*(1+q*q)/(1+q)**3)
            if q == .5:
                assert_allclose(recorded, 5/27)
            print("q, cutoff, recorded return", q, length, recorded)


if __name__ == '__main__':
    for q in (.13, .5, .76):
        for size in (280, 400):
            check(q, size)
