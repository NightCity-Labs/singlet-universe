"""One singlet supply, one incoming stream and the width of the first step.
Run with Python 3 and NumPy. No measured scale enters.
"""
from math import comb, erf, log, pi, sqrt
import numpy as np
from numpy.testing import assert_allclose as close

star = 2*sqrt(pi)
y0 = (star-3)/.75
sigma = sqrt(10+6*y0-star**2)


def weight_law(B, l):
    """Count singlets with K specified triples of spin 3/2.

    Each spin-1/2 triple gives two copies of the doublet. The quartet
    weight polynomial is (1+z)(1+z^2). Singlets count as weight zero minus
    weight one. Integer arithmetic includes all remaining spectator spins.
    """
    assert 2*l >= 3*B
    total = comb(2*l, l)//(l+1)
    coeff = [comb(2*(l-B), k) for k in range(2*(l-B)+1)]
    counts = []
    for k in range(B+1):
        m = l-B+k
        counts.append((coeff[m]-coeff[m-1])*2**(B-k)*comb(B, k))
        coeff = [a+b for a, b in zip(coeff+[0, 0], [0, 0]+coeff)]
    assert sum(counts) == total
    return np.array([a/total for a in counts])


def profile(B, weights, z):
    """Invert the characteristic function conditioned on each K."""
    y = (star+z/sqrt(B)-3)/.75
    assert 0 < y < 1
    t = np.exp(2j*pi*np.arange(2*B+1)/(2*B+1))
    low = 1-y/2+t*y/2
    high = y/8+t*(1-y/2)+3*y*t*t/8
    # Homogeneous polynomial evaluated without division near zeros.
    cf = weights[-1]
    a = 1.
    for p in weights[-2::-1]:
        a = a*low
        cf = cf*high+p*a
    prob = np.fft.fft(cf).real/len(t)
    sizes = 2+2*np.arange(len(t))/B
    close(prob.sum(), 1, atol=1e-12)
    assert prob.min() > -1e-12
    assert sqrt(B)*prob.max() < .9
    return prob[sizes >= star].sum()


def finite_supply():
    close(sigma, 1.339, atol=.0005)
    for y in np.linspace(0, 1, 21):
        p = np.array([.5-3*y/16, .5, 3*y/16])
        n = np.array([2., 4., 6.])
        close(p @ (1/n), 3/8-y/16)
        assert p @ n < 4*pi*(p @ (1/n))
    for B in (8, 24, 96, 384):
        for l in (3*B//2, 2*B, 4*B):
            weights = weight_law(B, l)
            k = np.arange(B+1)
            ref = np.array([comb(B, j)/2**B for j in range(B+1)])
            close(weights @ k/B, (l-2)/(2*l-1))
            close(weights @ (k*(k-1))/(B*(B-1)), (l*l-5*l+9)/((2*l-3)*(2*l-1)))
            assert np.abs(weights-ref).sum()/2 < sqrt(B)/l
            ratio = (l/(l-B+2*k))**1.5
            assert np.max(np.abs(weights/(ref*ratio)-1)) < 10/l
        weights = weight_law(B, 3*B//2)
        err = 0.
        for z in (-.5, 0., .5):
            prob = profile(B, weights, z)
            err = max(err, abs(prob-(1+erf(z/(sigma*sqrt(2))))/2))
        assert err < 2/sqrt(B)
        print(f'B={B:3d}  largest profile error {err:.6f}')


def history(q, qq):
    """Two true spin gates, with exact thermal empty-window weights."""
    eye = np.eye(128)
    def swap(i, j):
        ax = np.arange(128).reshape((2,)*7).swapaxes(i, j).ravel()
        return eye[ax]
    members = [0, 1, 4, 5, 6]
    size2 = 16*eye + sum(4*swap(i, j)-2*eye
                         for i in members for j in members if i > j)
    # A single cut fails the energy test only for size 2.
    closed = (size2-16*eye) @ (size2-36*eye)/(12*32)
    s = np.array([0., 1., -1., 0.])/sqrt(2)
    psi = np.kron(np.kron(s, s)[:, None], np.eye(8))/sqrt(8)
    def gate(theta):
        u = np.cos(theta)*eye-1j*np.sin(theta)*swap(1, 2)
        return eye-u.conj().T @ closed @ u
    t = np.arcsin(sqrt(y0))
    p, r = gate(t), gate(t+log(3)/(4*pi))
    assert np.linalg.norm(p @ r-r @ p) > .01
    def norm2(v):
        return np.vdot(v, v).real
    def survive(joint):
        total = 0.
        for a,b,w in [(0,0,joint), (0,1,q-joint), (1,0,q-joint),
                      (1,1,1-2*q+joint)]:
            v = (eye-b*r) @ ((eye-a*p) @ psi)
            assert norm2(psi-v) <= a*norm2(p @ psi)+b*norm2(r @ psi)+1e-14
            total += w*norm2(v)
        return total
    assert 0 < survive(qq) < survive(q*q) < 1


def one_stream():
    """Disjoint intervals of a single free thermal field are correlated."""
    xi, w = np.polynomial.legendre.leggauss(80)
    xi = 5*(xi+1)
    weight = 5*w/(2*pi*(1+np.exp(2*pi*xi)))
    gap = np.subtract.outer(xi, xi)
    for h in (.2, .5, 1.):
        C = h*np.sqrt(np.outer(weight, weight))*np.sinc(gap*h/(2*pi))
        Cnext = C*np.exp(1j*h*gap)
        both = 2*h*np.sqrt(np.outer(weight, weight))*np.sinc(gap*h/pi)
        close(C+Cnext, np.exp(1j*h*gap/2)*both, atol=1e-15)
        close(np.trace(C), h*log(2)/(4*pi*pi), rtol=2e-11)
        def empty(M):
            return np.linalg.det(np.eye(len(M))-M).real**16
        if h == 1.:
            history(empty(C), empty(both))
        close(empty(C+Cnext), empty(both), atol=1e-12)
        assert 0 < empty(both) < empty(C)**2 < np.exp(-32*np.trace(C))


if __name__ == '__main__':
    finite_supply()
    one_stream()
    print('Exact spin multiplicities, onset profile and two adjacent intervals passed.')
