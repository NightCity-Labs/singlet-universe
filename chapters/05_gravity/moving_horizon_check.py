"""One conformal mode on the symmetric closed branch.
Compare the integrated null bundle with the homogeneous contact constraint.
Units: de Sitter radius 1. Run with Python 3 and SciPy.
"""
from math import cos, tan, sqrt, pi, isclose, cosh, sinh, sin
from scipy.integrate import quad, solve_ivp

V = 2*pi*pi


def close(got, expected, tolerance=1e-10):
    if not isclose(got, expected, rel_tol=tolerance, abs_tol=1e-13):
        raise AssertionError((got, expected))


def wave(n, m, s):
    def contraction(t):
        # Improved stress, vacuum subtracted, on the unit cylinder.
        q = n + m*cos(2*t)
        p = n - m*cos(2*t)
        ddq = -4*m*cos(2*t)
        return ((p+q)/2 + p/2 - ddq/6 - q/6)/V
    def integrand(t):
        return 2*pi*4*pi*cos(t)**2*(-sin(t)*cos(t))*contraction(t)
    h = quad(integrand, -s, 0)[0]
    window = n + m - (n+m*cos(2*s))*cos(s)**2
    return h, window


def bundle(n, s):
    # v = tan(t) is affine at zeroth order. S = (A-A(0))/(4G).
    def eq(v, state):
        return state[1], -(16*n/3)/(1+v*v)**3
    L = tan(s)
    sol = solve_ivp(eq, (0, -L), [0, 0], method='DOP853', rtol=2e-13, atol=1e-15)
    assert sol.success
    initial, slope = sol.y[:, -1]
    return -initial, L*slope


def closed(n, s, eps):
    # Full Friedmann evolution, no linear expansion in eps inside the ODE.
    # a'^2 = a^4 - a^2 + eps, a(0) is the larger turning radius.
    def eq(t, state):
        a, speed = state
        return speed, 2*a**3 - a
    a0 = sqrt((1+sqrt(1-4*eps))/2)
    sol = solve_ivp(eq, (0, -s), [a0, 0], method='DOP853', rtol=2e-13, atol=1e-15)
    assert sol.success
    a, speed = sol.y[:, -1]
    close(speed**2, a**4-a*a+eps, 1.e-9)
    G = eps*3*V/(8*pi*n)
    return (pi/G)*(a0*a0 - (a*cos(s))**2)


def sections():
    # Reconstruct the two null projections from finite boosts. The test
    # tensors include negative momentum, tension and a pure volume term.
    for rho, pressure, flux in ((1.1,.2,-.33),(.8,-.4,.15),(.7,-.7,0)):
        for b in (-.6,.15,1.1):
            a, d = cosh(b), sinh(b)
            tilted = (a*a+d*d)*flux + a*d*(rho+pressure)
            for sign in (-1, 1):
                kk = (tilted-(a*a+d*d)*flux)/(a*d) + 2*sign*flux
                close(kk, rho+pressure+2*sign*flux)
    # Subtract two spatial measurements to remove a constant background.
    for G in (.1,.8):
        curv = lambda rho: 16*pi*G*rho + 2.3
        close(8*pi*G*(.33-.08)/((curv(.33)-curv(.08))/2),1.)

def run():
    sections()
    n = 2/3
    for s in (.05, .2, .5, .8):
        plus, minus = wave(n, n, s), wave(n, -n, s)
        close(plus[0], minus[0])
        heat = 4*n/3 * (1-cos(s)**4)
        close(plus[0], heat)
        delta, edge = bundle(n, s)
        close(delta, 2*n/3*(3*s*tan(s)+sin(s)**2))
        close(edge - delta, heat)
        # Extrapolate the full closed solution to zero backreaction.
        eps = 2.e-4
        x, y, z = (closed(n, s, eps/d) for d in (1, 2, 4))
        extrapolated = (x - 6*y + 8*z)/3
        close(extrapolated, delta, 2.e-8)
        print(f's={s:.2f}  heat/T={heat:.9f}  fixed={plus[1]:+.8f},{minus[1]:+.8f}  area/4G={delta:.9f}  closed={extrapolated:.9f}')
    from pathlib import Path
    chapter=Path(__file__).with_name('chapter.tex').read_text(encoding='utf8')
    for printed, result in zip(('0.071598','0.068783'),(bundle(n,.2)[0],wave(n,n,.2)[0])):
        assert printed == f'{result:.6f}' and printed in chapter
    for printed, moment in (('+0.10317', n),('-0.05055', -n)):
        assert printed == f'{wave(n,moment,.2)[1]:+.5f}' and printed in chapter
    s = .001
    delta = bundle(n, s)[0]
    h = wave(n,n,s)[0]
    close(delta/s**2, 8*n/3, 1.e-6)
    close(h/s**2, 8*n/3, 1.e-6)
    close((delta-h)/s**4, 8*n/3, 1.e-6)
    print('Local coefficient, finite-cut identity and independent closed solutions agree.')


if __name__ == '__main__':
    run()
