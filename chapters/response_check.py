"""Independent checks for the calculations shared by Chapters 5, 8, 14, 16, 18 and 20."""
from math import e, isclose, log, log1p, pi, sqrt
import json
from pathlib import Path

from scipy.integrate import quad


def close(got, target):
    if not isclose(got, target, rel_tol=2e-10, abs_tol=1e-14):
        raise AssertionError((got, target))


def printed(chapter, text):
    source, = Path(__file__).parent.glob(f'{chapter:02}_*/chapter.tex')
    if text not in source.read_text(encoding='utf8'):
        raise AssertionError((chapter, text))


def balls():
    # Dimensionless examples. Integrate the uniform part separately from
    # the central source, then eliminate the latter with two measurements.
    for G, mass, radius in [(0.01, 0.3, 0.5), (0.03, 0.16, 1.2)]:
        H2 = G * mass**4 / (8 * pi)
        rho = 3 * H2 / (8 * pi * G)
        for energy in (0, 0.002, 0.013):
            def count(r):
                def weight(x):
                    return (r*r - x*x) / (2*r)
                uniform = quad(lambda x: 4*pi*x*x*rho*weight(x), 0, r)[0]
                return (4*pi/3) * (energy*weight(0) + uniform)
            r = radius
            c = (count(2*r)/(2*r) - count(r)/r)/(7*r**3)
            close(c, mass**4 / 60)
            close((count(r)/r - c*r**3)*3/(2*pi), energy)
    for n in (5, 18):
        printed(n, 'm_2^4/60')


def first_horizon():
    a, varrho, planck = 9/16, 4*sqrt(pi)/3, 1.22089e19
    for q, a0, a1 in [(1, a, a), (1.01, a*1.01**2, a), (1.02, a, a*1.03)]:
        size = sqrt(q)
        for step in (a0, a1, a, a):
            size = size**2 * sqrt(a / step)
        qeff = q * sqrt(a / a0) * (a / a1)**0.25
        close(size, qeff**8)
        m4 = planck * varrho**(-15) / size
        close(m4**3 / (varrho*planck**2), planck * varrho**(-46) * qeff**(-24))
    for endpoint in (80.3625 + .0077, 80.3625 - .0077):
        printed(8, f'{(planck * varrho**(-46) / endpoint)**(1/24):.7f}')


def return_and_loop():
    p = 1/(24*pi)
    a, b = 1-p/2, sqrt(p - p*p/4)
    close(a*a + b*b, 1)
    k = -1/3
    link = (1+k)*(1-k*k)*b/16
    close(link, b/27)
    printed(14, f'{link:.8f}')
    for r in (1.01, 1.5, 4, e):
        integral = quad(lambda x: x*(log(r-1+x) - log1p(-x)), 0, 1, epsabs=1e-12, epsrel=1e-12)[0]
        close(integral, (log(r) + r + (r-1)**2 * log1p(-1/r)) / 2)
    printed(16, f'J(e)={integral:.5f}')


def rates():
    # Rounded inputs of the comparison chapter, radiation neglected.
    omega, Hvac = .144, 56.7
    H0 = sqrt(1e4 * omega + Hvac**2)
    printed(20, fr'H_0=\sqrt{{10^4\omega_{{\rm m}}+H_\Lambda^2}}={H0:.1f}')
    printed(20, f'{Hvac:.1f}(3)')
    printed(20, f'{68.17*sqrt(1-.3027):.1f}(3)')


def initial_expansion():
    # Integrate in scale factor rather than time. The substitution
    # u = sqrt(1 - 1/alpha**2) removes the singularity at the turn.
    f = 383/405
    for q in (3, 6):
        value = quad(lambda u: (1-u*u)**(q/2-1) / sqrt(2*f-1+(1-f)*u*u), 0, 1)[0]
        printed(11, f'{value:.3f}')
        if q == 3:
            printed(16, f'{value:.3f}')


if __name__ == '__main__':
    balls()
    first_horizon()
    return_and_loop()
    rates()
    initial_expansion()
    print('Two radii, first horizon, singlet return, loop, expansion rates and early intervals agree.')
