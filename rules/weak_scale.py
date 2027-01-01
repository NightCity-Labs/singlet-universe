"""Low-energy conversion for the linked calculation. Mass arguments in GeV.
It has two choices of scale and an approximation for electromagnetism.
"""
from math import exp, log, pi, sqrt
import math
import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq, root
import couplings as cp

K = cp.K
EPS = 1 / (8 * pi)
HAD = .02783
REF_ALPHA = 137.035999084
POLES = np.array([.5109989461e-3, .1056583745, 1.77686])
YREF = np.array([2.7963423115e-6, 5.8908805223e-4, .0100065524355])


def charged(unit, mr, mz, v, alpha_inv, had_scale=1.):
    """Chapter 13, with every charged mass in the vacuum polarization recalculated.
    Unit = Gamma_4/(16 pi). Inside the QED integrals masses are in MeV.
    """
    a = 1 / (pi * alpha_inv)
    scale = 1000 * unit * (1 - EPS**2)**2 / 4
    gain = 3 * log(mr / mz) / (16 * pi**2 * (v * 1000)**2)

    def spectrum(r):
        d = sqrt(3 * (1 + 2 * r - r*r)) / 2
        bare = scale * np.array([r, (3-r)/2-d, (3-r)/2+d])**2
        m = bare.copy()
        for _ in range(5):
            m[1:] = bare[1:] / (1 + gain * m[1:]**2)
        return m

    def lepton(q2, mass):
        z = 4 * mass**2 / q2
        if z > 400:
            return 4 / (15*z)
        b = sqrt(1 + z)
        return (-5/3 + z + (1-z/2) * b * log((b+1)**2/z)) / 3

    def hadrons(q2):
        x = q2 * 1e-6
        t = min(x, 7.)
        pade = (.1094*t + .093*t*t + .0039*t**3) / (1 + 2.85*t + 1.03*t*t + .0166*t**3)
        return had_scale * (4*pi**2 * pade + 3.5/3 * max(0., log(x/7)))

    def mismatch(r):
        m = spectrum(r)
        def correction(t):
            q2 = exp(t)
            z = 1 / (1 + np.sqrt(1 + 4*m*m/q2))
            w = z + z*z
            pol = a * (sum(lepton(q2, mass) for mass in m) + hadrons(q2))
            return pol / (1-pol) * (w[0] - w[1:])
        shift = (1.5*a + 3*a*a/16) * np.log(m[1:]/m[0])
        shift += a * quad_vec(correction, -18.42, 41.45, epsabs=2e-10,
                              points=[log(7e6), *np.log(m*m), *np.log(m*m/100)])[0]
        return m[0] / (m[0] + m[1:] @ np.exp(shift)) - EPS**2/6

    return spectrum(brentq(mismatch, .95*EPS, 1.05*EPS, xtol=2e-15)) * .001


def interpolate(p, poles):
    """Alam and Martin, arXiv:2211.08576, Eqs. (1.3)–(3.23), with cp.at_200.
    p uses the reference Fermi unit. The effective shift in alpha is a
    coordinate of the inverse map, not a prediction of hadronic polarization.
    """
    mt, mh, strong, mz, effective, mb, mc = p
    t, h, s = mt - 172.5, (mh - 125.25)*10, (strong - .1179)*1000
    z, a = (mz - 91.1876)*1000, (effective - .027660)*1e4
    b, c = mb/4.18 - 1, mc/1.27 - 1
    w = 80.352476 * (1 + 7.61e-5*t + 1.56e-5*z - 2.29e-5*a - 8.8e-6*s
                     - 5.9e-7*h + 1.3e-7*t*t)
    fit = cp.at_200(mt, mh, strong, effective, mz, mb, poles[2])
    fit[2] += 1.1525136966 * (2.7e-9*z - 2e-9*a)
    fit[4] -= .0153349059085 * 1.5e-7*s**3
    yc = .00336181598480 * (1 + 1.415*c + .078*c*c - .003*c*s - .01746*s
                             - 2.34e-4*s*s - 6.5e-6*s**3 - .027*b - .0016*b*s - 1.5e-5*t)
    small = 1.73*h - .178*z - .693*t*t + .126*t*s
    dy = 1e-6*np.array([
        small - 13.12*t + 2.87*s - 4.72*a - 81*c - 14*b,
        small - 13.105*t + 2.17*s - 2.84*a - 33*c - 4.1*b,
        -12.52*t + 2.63*s - 1.83*a + 1.74*h - .18*z - .69*t*t + .13*t*s])
    yl = YREF * (poles / POLES + dy)
    return np.r_[fit[:5], fit[6], yc], yl, w


def invert(at, mw, poles, fixed_unit=False):
    """Invert on g1, g2, g3, yt, yb, lambda, yc. No measured masses as targets.
    The running point is 200*scale, with all energies in the interpolation
    divided by scale. Fix scale by the chapter 11 W or keep the reference unit.
    """
    center = np.array([172.5, 125.25, .1179, 91.1876, .027660, 4.18, 1.27])
    steps = np.array([1., 1., .001, .01, .0005, .05, .02])
    def values(x):
        p = center + x*steps
        _, _, w = interpolate(p, poles)
        scale = 1. if fixed_unit else mw / w
        fit, yl, _ = interpolate(p, poles / scale)
        goal = at(log(200*scale))
        return (fit / goal - 1) * np.array([1e4, 1e4, 1e2, 1e2, 1e2, 1e2, 1e2]), p, scale, yl
    ans = root(lambda x: values(x)[0], np.zeros(7), tol=2e-10)
    r, p, scale, yl = values(ans.x)
    if not np.all(np.isfinite(r)) or max(abs(r)) > 2e-8:
        raise ArithmeticError(('weak matching', ans.message, r))
    return p, scale, yl, float(max(abs(r)))


def neutrinos(sm, mn, unit, mt, v_fermi):
    """Chapter 13, with the joint trajectory and the light threshold."""
    f = sm
    PI = pi
    def slope(t):                                                # d ln(kappa)/d ln(mu), V = lambda |H|^4; Ibarra, Leister, Zhang, eqs. (20) and (21)
        x = f(t); A, B, G, h, d, e, L = .6 * x[0] ** 2, x[1] ** 2, x[2] ** 2, x[3] ** 2, x[4] ** 2, x[5] ** 2, x[6]; T = 3 * h + 3 * d + e
        return K * (4 * L - 3 * B + 2 * T), -K * K * (129 / 8 * A * A + 83 / 4 * A * B + 169 / 24 * B * B + 4 * L * (A + 7 * L + 2 * T) - 15 / 4 * B * T - 40 * G * (h + d) - 5 / 12 * A * (17 * h + 5 * d + 15 * e) + 1.5 * h * h), 40 * K * K * G * h
    def low(q0):                                                 # kappa at q0 times (246.22 GeV)^2/2 over the mass at rest: one-loop constants in the Landau gauge
        x = f(math.log(q0)); A, B, h, L = .6 * x[0] ** 2, x[1] ** 2, x[3] ** 2, x[6]; v = v_fermi; F = lambda m: m * (math.log(m / q0 ** 2) - 1)
        for _ in range(20):
            Z, W, X, Tq = (A + B) * v * v / 4, B * v * v / 4, 2 * L * v * v, h * v * v / 2; r = F(Tq) / Tq
            v = v_fermi * math.sqrt(1 + K * (.75 * (B - A) * (F(Z) - F(W)) / (Z - W) + .75 * ((4 * B - 24 * L) * F(W) - B * F(X)) / (X - W) + 3 * h * r - (3 * B + A) / 8 + 1.5 * h - L) + x[2] ** 2 * h * (8 * PI ** 2 / 6 - 17 - 16 * r - 12 * r * r) * K * K)
        return (v / v_fermi) ** 2 * (1 + K * (X * (math.log(X / q0 ** 2) - 1) / v ** 2 - (A + B) / 4 * (3 * math.log(q0 ** 2 / Z) + 1) + 1.5 * ((A + B) / 4 + B / 2)))
    factor = exp(quad(lambda t: sum(slope(t)[:2]), log(mt), log(mn))[0]) / low(mt)
    x = sm(log(mn))
    light = K*((.6*x[0]**2+x[1]**2)/4 + 2*x[6])
    m = unit**2/mn * 1e12 * (1+light)/factor
    return m*(1-1/sqrt(2)), m*(1+1/sqrt(2)), factor, light
