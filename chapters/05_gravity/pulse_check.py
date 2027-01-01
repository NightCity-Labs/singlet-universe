"""Incoming null sheets for a specified radial source. Units R=1 and 2GE_2=1."""
from math import pi, sqrt
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar


def profile(r, width):
    return width / (2*pi*(width*width+r*r)**1.5)


def fraction(r, width):
    return quad(lambda x: 2*pi*x*profile(x, width), 0, r, epsabs=1e-13)[0]


def check():
    phi = (1+sqrt(5))/2
    for width in [1/sqrt(pi), 2., 40.]:
        assert abs(fraction(float('inf'), width)-1) < 1e-12
        minimum = minimize_scalar(lambda a: a/fraction(a, width),
                                  bounds=(.05*width, 8*width), method='bounded',
                                  options={'xatol': 1e-12})
        assert minimum.success
        assert abs(minimum.fun/width-phi**2.5) < 1e-12
        assert abs(minimum.x/width-sqrt(phi)) < 1e-6
        if width < 1:
            assert abs(minimum.fun-1.879) < .0005
            assert abs(minimum.x-.718) < .0005
            residual = lambda a: a-2*fraction(a, width)
            roots = (brentq(residual, .1, minimum.x), brentq(residual, minimum.x, 2))
            assert abs(roots[1]-1.061) < .0005
            for a in roots:
                assert abs((4*fraction(a, width)/a)**2-4) < 1e-10
            print("E*/E2, a*/R, roots at 2E2", minimum.fun, minimum.x, roots)
        # Compare several off-center disks with the centered integral.
        a = minimum.x
        for distance in (.1*width, width, 3*width):
            def strip(x):
                y = sqrt(max(a*a-x*x, 0.))
                z = width**2+(x-distance)**2
                return width*y/(pi*z*sqrt(z+y*y))
            assert quad(strip, -a, a)[0] < fraction(a, width)
    print("Pulse thresholds and profile checks passed")


if __name__ == '__main__':
    check()
