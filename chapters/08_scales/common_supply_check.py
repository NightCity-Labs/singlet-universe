"""Common energy threshold versus one local record, Chapter 8.
Run with Python 3 and NumPy. No measured scale enters this calculation.
"""
from itertools import product
from math import asin, log, pi, sqrt
import numpy as np
from numpy.testing import assert_allclose as close

sizes = np.array([2, 4, 6])
star = 2*sqrt(pi)


def swap(n, i, j):
    idx = np.arange(2**n).reshape((2,)*n).swapaxes(i, j).ravel()
    return np.eye(2**n)[idx]


def spin_projectors(n, members):
    """Spectral projections of 1+4 J_cut^2, evaluated as polynomials."""
    eye = np.eye(2**n)
    size_sq = (1 + 3*len(members))*eye
    for i, j in product(members, repeat=2):
        if i > j:
            size_sq += 4*swap(n, i, j) - 2*eye
    values = np.arange(2, len(members)+2, 2)
    projections = []
    for a in values:
        p = eye.copy()
        for b in values:
            if b != a:
                p = p @ ((size_sq-b*b*eye)/(a*a-b*b))
        close(p @ p, p, atol=1e-14)
        projections.append(p)
    close(sum(projections), eye, atol=1e-14)
    return projections


# Four contact spins, followed by three inside spectators. Exterior
# spectator spins are traced out. Rows below retain the initial columns.
s = np.array([0., 1., -1., 0.])/sqrt(2)
d = np.kron(s, s)
e = swap(4, 1, 2) @ d
spectator = spin_projectors(3, [0, 1, 2])
cut = spin_projectors(7, [0, 1, 4, 5, 6])
half, three_halves = [p/np.trace(p) for p in spectator]
free = np.eye(8)/8
close((half + three_halves)/2, free, atol=1e-14)


def columns(theta):
    return np.kron((np.cos(theta)*d - 1j*np.sin(theta)*e)[:, None], np.eye(8))


def readings(theta, state):
    v = columns(theta)
    return np.array([np.trace(v.T.conj() @ p @ v @ state).real for p in cut])


def allowed(prob, count):
    # Coefficient of z^k corresponds to size 2 B + 2 k.
    law = np.polynomial.polynomial.polypow(prob, count, maxpower=None)
    close(law.sum(), 1, atol=2e-11, rtol=0)
    return law[(2+2*np.arange(len(law))/count) >= star].sum()


def check_marginals():
    for t in np.linspace(0, pi/2, 25):
        y = np.sin(t)**2
        a, b, p = [readings(t, rho) for rho in [half, three_halves, free]]
        close(p, (a+b)/2, atol=1e-14)
        close(a @ sizes, 2+y, atol=1e-14)
        close(b @ sizes, 4+y/2, atol=1e-14)
        close(p, [.5-3*y/16, .5, 3*y/16], atol=1e-14)
        close(p @ (sizes**2), 10+6*y)
        covariance = ((a @ sizes)**2+(b @ sizes)**2)/2 - (p @ sizes)**2
        close(covariance, (1-y/4)**2, atol=1e-14)
    close(readings(pi/2, half), [.5, .5, 0], atol=1e-14)
    close(readings(pi/2, three_halves), [1/8, 1/2, 3/8], atol=1e-14)


def check_supply():
    from fractions import Fraction
    from math import comb

    def multiplicity(n, twice_j):
        k = (n-twice_j)//2
        return (comb(n,k) if k >= 0 else 0) - (comb(n,k-1) if k>0 else 0)

    for l in range(3,120):
        total = multiplicity(2*l,0)
        p = Fraction(multiplicity(2*l-3,3),total)
        corr = Fraction(sum(multiplicity(2*l-6,j) for j in (0,2,4,6)), total)
        assert p == Fraction(l-2,2*l-1)
        assert corr-p*p == Fraction(3*(l+1),(2*l-3)*(2*l-1)**2)
    # Independent trace of the singlet projector on six spins.
    # Diagonalize 4 J^2 directly in the six-spin product space.
    area = 18*np.eye(64)+sum(4*swap(6,i,j)-2*np.eye(64)
                              for i in range(6) for j in range(i))
    eig, vec = np.linalg.eigh(area)
    v = vec[:,abs(eig)<1e-10]
    assert v.shape[1]==5
    rho = v@v.T/5
    J = spectator[1]
    close(np.trace(rho@np.kron(J,np.eye(8))), 1/5)
    close(np.trace(rho@np.kron(J,J)), 1/5)
    for t in (0., .41, 1.14, pi/2):
        N = sum(a*p for a,p in zip(sizes,cut))
        E = columns(t).conj().T @ N @ columns(t)
        y = np.sin(t)**2
        close(E, (2+y)*np.eye(8)+(2-y/2)*J, atol=1e-14)
        mean = np.trace(rho@np.kron(E,np.eye(8)))
        close(np.trace(rho@np.kron(E,E))-mean**2, (2-y/2)**2*4/25, atol=1e-14)


def check_limit():
    t0 = asin(sqrt((star-3)/.75))
    close(readings(t0, free) @ sizes, star)
    for t in [0.25, 1.48]:
        p, a, b = [readings(t, rho) for rho in [free, half, three_halves]]
        mean = p @ sizes
        for count in (1, 2, 10, 100, 1000):
            active = allowed(p, count)
            correlated = (allowed(a, count)+allowed(b, count))/2
            error = abs(active - int(mean >= star))
            assert error < (p @ sizes**2-mean**2)/(count*(mean-star)**2)+1e-12
            if count == 1000:
                assert error < 1e-5
                close(correlated, .5, atol=1e-10)
    # A finite collection of copies cannot separate below- and
    # above-threshold states perfectly. The Gram matrix below the
    # threshold already spans the symmetric power.
    for count in range(1, 6):
        angles = np.linspace(0, .95*t0, count+1)
        states = np.column_stack([columns(t)[:, 0] for t in angles])
        gram = (states.T.conj() @ states)**count
        assert np.min(np.linalg.eigvalsh(gram)) > 1e-8
        target = (states.T.conj() @ columns(1.48)[:, 0])**count
        close(target.conj() @ np.linalg.solve(gram, target), 1, atol=1e-8, rtol=0)


def test_two_readings():
    """Two-time survival with noncommuting projectors.

    The overlaps of two projected columns factor over regions. Form
    their Gram matrix in the product basis of sizes without constructing
    the spin Hilbert space of multiple regions.
    """
    t1, t2 = .57, 1.36
    v = columns(t1)
    u = np.eye(len(v))*np.cos(t2-t1) - 1j*np.sin(t2-t1)*swap(7, 1, 2)
    w = np.array([u @ p @ v for p in cut])
    g = np.array([[(w[i].conj()* (q @ w[j])).sum()/8
                   for i, j in product(range(3), repeat=2)] for q in cut]).reshape(3,3,3)
    close(g.sum(axis=(1,2)), readings(t2, free), atol=1e-14)
    close(g.sum(axis=0), np.diag(readings(t1, free)), atol=1e-14)
    # One unit of proper counting time. Compute the single-entry
    # no-count amplitude from the occupied modes, including all 16 streams.
    x, w = np.polynomial.legendre.leggauss(64)
    xi = 5*(x+1)
    m = w*5/(2*pi*(1+np.exp(2*pi*xi)))
    k = np.sqrt(np.outer(m,m))*np.sinc(np.subtract.outer(xi,xi)/(2*pi))
    a1 = np.linalg.det(np.eye(len(m))-k)**8
    close(1-a1*a1, .24678522838, atol=1e-10, rtol=0)
    for count in (1, 2, 3):
        nt = np.array([sum(v) for v in product(sizes, repeat=count)])
        gate = (nt >= count*star).astype(float)
        # One matrix built for each of the 3^B second outcomes.
        mats = [np.ones((1,1))]
        for _ in range(count):
            mats = [np.kron(a, b) for a in mats for b in g]
        acted = np.sum(mats, axis=0)
        allowed_next = np.einsum('i,ijk->jk', gate, mats)
        a = a1**count
        silent = 1-(1-a)*gate
        hit = np.sqrt(1-a*a)*gate
        p1 = (hit @ acted @ hit).real
        p2 = ((1-a*a)*silent @ allowed_next @ silent).real
        survival = (silent @ (acted-(1-a*a)*allowed_next) @ silent).real
        close(p1+p2+survival, 1, atol=1e-14)
        assert min(p1, p2, survival) > 0
        # The second conditional probability differs from the unmeasured one.
        p2_alone = (1-a*a)*allowed(readings(t2, free), count)
        assert abs(p2/(1-p1) - p2_alone) > 1e-6
        print(f"B={count}  first={p1:.7f}  second={p2:.7f}  neither={survival:.7f}")


if __name__ == "__main__":
    check_marginals()
    check_limit()
    check_supply()
    test_two_readings()
    print("Clock spectra, collective limit, shared record and successive readings passed.")
