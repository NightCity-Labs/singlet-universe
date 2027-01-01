"""Independent numerical checks of the Chapter 18 derivations. Run with Python 3 and NumPy."""
from math import comb, cos, exp, fsum, log, pi, sin, sqrt
from itertools import product

import numpy as np


def close(got, expected, rtol=2e-11, atol=0.0):
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


def frequency():
    """Compute the constituent contrast and the finite joint-sector logarithms."""
    c = np.array([1., 0., -1., 0.]) / sqrt(2)
    z = np.array([1., -1., 1., -1.]) / 2
    s, h = sin(pi / 12), cos(pi / 12)
    w = (4/3) * (.5 - np.square([s*c+h*z, h*c-s*z]))
    q = w[0, 2] - w[0, 0]
    close([q, w[1, 0]-w[1, 2]], [sqrt(2)/3]*2)
    lo, hi = np.sort(w[:, [0, 2]], axis=1).mean(axis=0)
    close([lo, hi], [1/6-q/2, 1/6+q/2])

    def finite(M):
        ell = M - 2

        def multiplicity(t):
            k = ell//2 - t
            return comb(ell, k) - comb(ell, k-1)

        def joint(j, l):
            count = sum(multiplicity(t) for t in range(abs(j-l), j+l+1))
            return count / ((2*j+1)*(2*l+1)*multiplicity(0))

        def f(weight):
            r, x = 1.5, .75
            a = (r+1+2*weight*x)/(2*r+1)
            return a*a*joint(2, 2) + 2*a*(1-a)*joint(2, 1) + (1-a)**2*joint(1, 1)

        ref = log(joint(0, 0)/joint(1, 0))
        close(ref, log((M+2)/(M-2)))
        return 2*log(f(lo)/f(hi))/ref

    ratios = [finite(M) for M in (32, 128, 512)]
    close(ratios, [1.19998931466, 1.36062611845, 1.40084920786], rtol=5e-10)
    print("Finite clock ratios at d = 5", ratios)
    return q


def area_and_returns(q):
    """Compare every first-return word up to 13 steps with the analytic sum."""
    area = np.array([1/sqrt(2), 1/sqrt(6), -1/sqrt(3)])
    close(area @ area, 1)
    close(area @ (area * [1, 1, -1]), 1/3)
    p = area[-1]**2
    close(np.linalg.norm(area * (np.array([0, 0, 1])-p)), q)
    # Work in units m_nu = 1. The entries are the two diagonal elements.
    steps = {sign: (sqrt(2) + sign*np.array([-1., 1.])) / sqrt(6)
             for sign in (-1, 1)}
    mass = sqrt(3)*steps[1]
    close(steps[1]**2+steps[-1]**2, np.ones(2))
    close(steps[1]*steps[-1], np.ones(2)/6)
    for j in range(7):
        count = 0
        for word in product((-1, 1), repeat=2*j+1):
            height = 1 + np.cumsum(word)
            if height[-1] or np.any(height[:-1] <= 0):
                continue
            amplitude = mass * np.prod([steps[t] for t in word], axis=0)
            close(amplitude, np.full(2, sqrt(3)/6**(j+1)))
            count += 1
        close(count, comb(2*j, j)//(j+1))
    weight = 3*fsum(comb(2*j, j)/(j+1)/36**(j+1) for j in range(32))
    close(weight, mass[0]**2)
    close(weight/mass[1]**2, (3-2*sqrt(2))**2)
    print("Returned weight in mass units, area variance", weight, p*(1-p))
    return sqrt(p*(1-p))


def four_corners():
    """Contract four edge singlets with the four corner singlets in the spinor basis."""
    singlet = np.array([[0., 1.], [-1., 0.]])/sqrt(2)
    for theta in (0., .0125, .7, pi):
        spinor = np.diag(np.exp(1j*theta*np.array([-1., 1.])/2))
        edges = [singlet @ spinor, singlet, singlet, singlet]
        amplitude = np.trace(np.linalg.multi_dot([edge @ singlet.T for edge in edges]))
        p4 = abs(amplitude)**2
        close(p4, (2+2*cos(theta))/256, atol=1e-16)
        close(64*p4, cos(theta/2)**2, atol=1e-15)


def radial():
    """Keep the incoming state fixed while changing the intermediate comparison."""
    d = np.arange(1., 97.)
    for x in (.12, .45, .68):
        u = (1-x)*np.sqrt(d * x**(d-1))
        u /= np.linalg.norm(u)
        mean, b = u @ (d*u), np.linalg.norm(d*u)
        close([mean, b*b], [(1+x)/(1-x), (1+4*x+x*x)/(1-x)**2], rtol=2e-10)
        C = np.outer(d*u, u) + np.outer(u, d*u)
        values, columns = np.linalg.eigh(C)
        close(values[[0, -1]], [mean-b, mean+b])
        v = np.sqrt(d/mean)*u
        # Both completions on the unused subspace must give the same visible line.
        for other in (-1, 1):
            signs = np.where(abs(values) < 1e-12, other, np.sign(values))
            S = (columns * signs) @ columns.T
            T = S / np.sqrt(np.outer(d, d))
            close(S @ u, d*u/b, atol=1e-13)
            close(T @ v, v/b, atol=1e-13)
        local = v/d
        assert np.linalg.norm(local - (local@v)*v) > .01

    def percentile(t):
        a, b = 0., 20.
        for _ in range(80):
            z = (a+b)/2
            w = sqrt(6)/z
            if exp(-w)*(1+w+w*w/2) < t:
                a = z
            else:
                b = z
        return 56.7*(a+b)/2

    values = [percentile(t) for t in (.16, .50, .84)]
    close(np.round(values, 1), [30., 51.9, 101.2])
    print("Local packet percentiles in km/s/Mpc", values)


def predictions(q, loop):
    """All dimensionful equations use GeV until the final conversion."""
    MP = 1.220890e19
    kmsmpc = 6.582119569e-25/3.0856775814914e19
    varrho = 4*sqrt(pi)/3
    # Chapter 13 evolution factor and fractional light boson correction.
    gamma = MP/(3*varrho**45)
    mu0 = MP/(sqrt(3)*varrho**22)
    m_unit = (gamma/(16*pi))**2/mu0/1.2644337374362764
    m0 = (1-1/sqrt(2))*m_unit
    m = m0*(1+.0007670724435543286)
    r = sqrt(2)/m
    n = 2*sqrt(pi)*MP*r
    T = 1/(2*pi*r)
    rho = (.5*T)/(4*pi*r**3/3)
    close(rho, 3*m**4/(64*pi**2))
    H = sqrt(8*pi*rho/(3*MP**2))
    rate = m*m/(varrho*MP)
    close([m/n, q*rate, loop*rate], [H]*3)
    G = MP**-2
    B = 2*pi*H**2/(15*G)
    close(B, m**4/60)
    for mass in (m, m*(3+2*sqrt(2))):
        F = 3*mass**2*H**2/16
        close(F/mass**2, (45*G/(32*pi))*B)
    masses = [m0, m, (3-2*sqrt(2))*sqrt(.002514)*1e-9, sqrt(.00007451)*1e-9]
    rates = [mass**2/(sqrt(8*pi)*MP*kmsmpc) for mass in masses]
    close(np.round(rates, 2), [56.61, 56.69, 56.68, 57.07])
    close((8.6e-12)**2/(sqrt(8*pi)*MP*kmsmpc), 56.6481, rtol=1e-6)
    observed = 68.17*sqrt(1-.3027)
    close(round(observed, 1), 56.9)
    print("Masses in meV", np.array(masses)*1e12)
    print("Predictions in km/s/Mpc", rates)
    print("Flat constant-density comparison in km/s/Mpc", observed)


if __name__ == "__main__":
    contrast = frequency()
    variance_root = area_and_returns(contrast)
    four_corners()
    radial()
    predictions(contrast, variance_root)
    print("All checks passed.")
