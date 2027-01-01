"""Every number and identity of black_holes.tex: python3 black_holes.py (about ten seconds on six cores). Exact unless a line says numerical.
hbar = c = k_B = 1. The rates are in units of the mass M with G = 1."""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp

Q, OK = sp.Rational, []


def check(name, a, b, tol=0):
    good = sp.simplify(a - b) == 0 if tol == 0 else abs(float(a) - float(b)) <= tol
    OK.append(bool(good)); print(('  ok  ' if good else '  BAD ') + name + ('' if tol == 0 else f': {float(a):.6g} (numerical, expected {float(b):.6g})'))


# ---------------------------------------------------------------- emission through the potential barrier, r_s = 1
def potential(rm, s, l):                                                  # rm = r - 1
    r = 1 + rm; f = rm / r
    if s == .5:
        return (l + .5)**2 * f / r**2 + (l + .5) * math.sqrt(f) * (.5 / r**3 - f / r**2)
    return f * (l * (l + 1) / r**2 + (1 - s * s) / r**3)


def transmission(w, s, l):
    x0 = -60. if s == .5 else -32.; R = max(60., 12 * (l + 1) / w, 30 / w)

    def rhs(_, y):
        rm = math.exp(y[4]); q = potential(rm, s, l) - w * w
        return [y[2], y[3], q * y[0], q * y[1], 1 / (1 + rm)]             # d ln(r-1)/dr_c = 1/r
    y = solve_ivp(rhs, (1 + math.exp(x0) + x0, R + math.log(R - 1)), [1., 0., 0., -w, x0], method='DOP853', rtol=1e-9, atol=1e-12).y[:, -1]
    k = math.sqrt(w * w - potential(math.exp(y[4]), s, l))
    return w / (k * abs(.5 * (y[0] + 1j * y[1] + 1j * (y[2] + 1j * y[3]) / k))**2)


GRID = np.polynomial.legendre.leggauss(72); B_ = 3.2                       # w = B u^2, which puts enough points at low frequency
W, DW = B_ * (.5 * GRID[0] + .5)**2, B_ * (.5 * GRID[0] + .5) * GRID[1]


def one(job):
    s, l = job
    return [transmission(w, s, l) if w > max(.002, .088 * (l - .5) - .04) else 0. for w in W]


def rates(jobs=6):
    """for helicity 1/2, 1 and 2 with two states each: M dN/dt, M^2 dE/dt, M dS/dt"""
    todo = [(s, s + i) for s in (.5, 1, 2) for i in range(7)]
    with ProcessPoolExecutor(jobs) as ex:
        G = dict(zip(todo, ex.map(one, todo)))
    out = {}
    for s in (.5, 1, 2):
        sg = -1 if s == .5 else 1; n = 1 / (np.exp(4 * np.pi * W) - sg); tot = np.zeros(3)
        for (s_, l), g in G.items():
            if s_ == s:
                m = np.maximum(np.array(g) * n, 1e-300); h = (1 + sg * m) * np.log(1 + sg * m) * sg - m * np.log(m)
                tot += 2 * (2 * l + 1) / (2 * np.pi) * np.array([np.sum(DW * m), np.sum(DW * W * m), np.sum(DW * h)])
        out[s] = tot * np.array([.5, .25, .5])                            # r_s = 2 M
    return out


def beta(R, content):
    e, s = (sum(c * R[h][i] for h, c in content.items()) for i in (1, 2)); return s / (8 * np.pi * e), e     # dS_rad/(-dS_H), alpha = M^2 dE/dt


CONTENT = {'photons, gravitons': {1: 1, 2: 1}, 'and one massless neutrino': {1: 1, 2: 1, .5: 1}, 'and three massless neutrinos': {1: 1, 2: 1, .5: 3}}


# ---------------------------------------------------------------- the causal patch near r = 0
def ray(q):                                                               # end points of null rays, for tau = 1, q the ratio of the momenta
    x = quad(lambda t: t**(2 / 3) / math.sqrt(t**(2 / 3) + q * q * t**(-4 / 3)), 0, 1, epsabs=1e-12)[0]
    return x, quad(lambda v: 3 * q / (v * v * math.sqrt(v**2 + q * q * v**(-4))), 0, 1, epsabs=1e-12)[0]


def patch():
    P = np.array([ray(q) for q in np.concatenate([[1e-9], np.logspace(-5, 5, 3001)])]); return np.append(P[:, 0], 0), np.append(P[:, 1], 3)


def main():
    r, rs, mu, G, M, ell, rho, sb, tau, R = sp.symbols('r r_s mu G M ell varrho s tau R', positive=True); pi = sp.pi
    print('A. The horizon')
    A = 4 * pi * (2 * G * M)**2; T = 1 / (8 * pi * G * M)
    check('S = n^2/4 with n^2 = A/G is 4 pi G M^2', A / G / 4, 4 * pi * G * M**2); check('dM = T dS', T * sp.diff(A / G / 4, M), 1)
    s0 = sp.solve(sp.Eq(3 * rho * sb / 4, 1 / G), sb)[0]; check('one entry per Planck area: s = 4/(3 G rho)', s0, 4 / (3 * G * rho))
    check('spins within r_s over S_H = (4/3) mu r_s', rho * 4 * pi * rs**3 / 3 / (pi * rs**2 / G), Q(4, 3) * G * rho * rs)

    print('B. Hawking pairs')
    nb = sp.symbols('nbar', positive=True); c2, s2 = nb + 1, nb
    check('quanta in the infalling mode: 2n(n+1) - 2 sqrt(n(n+1)) <bb>, zero for the pure state', c2 * nb + s2 * (nb + 1) - 2 * sp.sqrt(c2 * s2) * sp.sqrt(nb * (nb + 1)), 0)
    rng = np.random.default_rng(2); worst = 1e9                           # strong subadditivity on random states of R b C, 2 x 2 x 4
    H = lambda x: -sum(v * math.log(v) for v in np.linalg.eigvalsh(x) if v > 1e-14)
    for _ in range(300):
        psi = rng.normal(size=(4, 2, 4, 6)) + 1j * rng.normal(size=(4, 2, 4, 6)); psi /= np.linalg.norm(psi)
        rR, rb = np.einsum('abcd,ebcd->ae', psi, psi.conj()), np.einsum('abcd,aecd->be', psi, psi.conj())
        rRb = np.einsum('abcd,efcd->abef', psi, psi.conj()).reshape(8, 8); rbC = np.einsum('abcd,aefd->bcef', psi, psi.conj()).reshape(8, 8)
        worst = min(worst, H(rRb) - H(rR) - H(rb) + 2 * H(rbC))
    print(f'     S(Rb) - S(R) - S(b) + 2 S(bC) over 300 random states: smallest value {worst:.3f} (it is never below zero)'); OK.append(worst > 0)

    print('C. The entropy of the radiation'); Rt = rates()
    for h, nam, page in ((.5, 'neutrino', 8.18e-5), (1, 'photon', 3.37e-5), (2, 'graviton', 3.84e-6)):
        a = Rt[h]; print(f'     {nam:9s} M dN/dt {a[0]:.4e}, M^2 dE/dt {a[1]:.4e} (Page {page:.3g}), dS/dS_H {a[2] / (8 * np.pi * a[1]):.4f}, mean energy {8 * np.pi * a[1] / a[0]:.2f} T')
        OK.append(abs(a[1] / page - 1) < 4e-3)
    for nam, c in CONTENT.items():
        be, al = beta(Rt, c); y = be / (1 + be)
        print(f'     {nam:30s} beta {be:.4f}, alpha {al:.3e}, crossing at M/M0 {math.sqrt(y):.3f}, S/S0 {y:.3f}, t/t_L {1 - y**1.5:.3f}, S_rad at the end {be:.2f} S0')
    be = beta(Rt, CONTENT['photons, gravitons'])[0]; check('Page 2013: 1.4847', be, 1.4847, 3e-4); check('   and 0.5381 of the lifetime', 1 - (be / (1 + be))**1.5, .5381, 2e-4)
    check('   mean departure needed for a decrease with S_H, (1 + 1/beta)/2 with one neutrino', .5 * (1 + 1 / beta(Rt, CONTENT['and one massless neutrino'])[0]), .814, 1e-3)
    tP, MP = 5.391247e-44, 2.176434e-8; sun = 1.98841e30 / MP; al = beta(Rt, CONTENT['photons, gravitons'])[1]
    print(f'     one solar mass: S_H {4 * math.pi * sun**2:.3e}, lifetime {sun**3 / (3 * al) * tP / 3.15576e7:.2e} years, T {1.416784e32 / (8 * math.pi * sun):.2e} K')

    print('D. The causal patch near r = 0')
    X, Y = patch(); dX, dY = np.diff(X), np.diff(Y); V = 2 * abs(np.trapezoid(np.pi * Y**2, X)); Ar = 4 * np.pi * np.sum(.5 * (Y[1:] + Y[:-1]) * np.hypot(dX, dY))
    check('reach along the axis, 3 tau/4', X[0], .75, 1e-6); check('reach across, 3 tau', Y[-1], 3, 1e-6); check('volume over tau^3', V, 34.007, 2e-2); check('area over 2 V/tau', Ar / (2 * V), 1, 1e-4)
    for nam, p, res in (('vacuum, volume ~ tau', 1, Q(2, 3)), ('radiation, tau^(3/2)', Q(3, 2), Q(1, 2))):
        Vt = tau**3; At = tau**p * sp.diff(Vt / tau**p, tau); check(f'{nam}: mean chord 4V/A equal to 4/(3 mu) at mu tau = {res}', sp.solve(sp.Eq(4 * Vt / At, 4 / (3 * mu)), tau)[0] * mu, res)
    check('de Sitter patch of radius l: 4V/A = 4 l/3 equals 4/(3 mu) at l = 1/mu', sp.solve(sp.Eq(4 * (4 * pi * ell**3 / 3) / (4 * pi * ell**2), 4 / (3 * mu)), ell)[0], 1 / mu)

    check('radiation at 1/(2 mu) has H = 1/(2 tau) = mu, the density of the de Sitter space', (1 / (2 * tau)).subs(tau, 1 / (2 * mu)), mu)
    check('entropy of the cut spins q ln 2 over S_H, q = n^2/3', sp.log(2) / 3 * 4, Q(4, 3) * sp.log(2))
    print('E. After the Schwarzschild solution')
    h1, h2 = sp.symbols('h_1 h_2', real=True); H_, s2_ = (h1 + 2 * h2) / 3, None; s2_ = ((h1 - H_)**2 + 2 * (h2 - H_)**2) / 6            # rates along x and along the spheres
    check('Einstein: h2^2 + 2 h1 h2 + 1/r^2 = 0 is H^2 = s^2 - 1/(3 r^2)', H_**2 - s2_ - (h2**2 + 2 * h1 * h2) / 3, 0)
    before = sp.solve(sp.Eq(h2**2 + 2 * h1 * h2 + 1 / r**2, 0), h1)[0]; Hb = H_.subs(h1, before); check('an isotropic turn, H to -H: the rates of the radius before and after it have the product 1/3', r**2 * h2 * (h2 - 2 * Hb), Q(1, 3))
    check('the volume contracts where (dr/dt)^2 > 1/3', sp.simplify(Hb.subs(h2, -1 / (sp.sqrt(3) * r))), 0)
    check('exponents -1/3, 2/3, 2/3 become 1, 0, 0', sum(abs((Q(2, 3) - a_) - b_) for a_, b_ in ((-Q(1, 3), 1), (Q(2, 3), 0))), 0)
    Th = lambda y: math.atan(math.sqrt(y)) + math.sqrt(y) / (1 + y)
    check('from rest to (dr/dt)^2 = 1/3: pi/6 + sqrt(3)/4', Th(1 / 3), math.pi / 6 + math.sqrt(3) / 4, 1e-12)
    def part(y): a_, b_ = 4 / 3 / (1 + y), None; b_ = a_ * (1 + 1 / (9 * y)); return (4 / 3 * (Th(y) - Th(1 / 3)) + b_ * (Th(1 / 3) - Th(1 / (9 * y)))) / (1 - .75 * b_)       # to a turn at y and to the next passage of 1/3
    v_ = [part(y) for y in np.geomspace(.34, 1e9, 4000)]; print(f'     time of a turn over the decrease of the radius: between {min(v_):.3f} and {max(v_):.5f}, sqrt(3) = {math.sqrt(3):.5f}'); OK.append(max(v_) < math.sqrt(3) + 1e-6)
    from scipy.optimize import brentq
    L, rsun = 1e-29, 2953.25; rt_ = lambda x, a_: (2.25 * x * x * a_)**(1 / 3); eq_ = lambda x, a_: x**(4 / 3) * (math.log(2 * rt_(x, a_) / x) - 1.25) - 1 / (4 * 9**(1 / 3)); te = brentq(eq_, 1e-5, .1, args=(rsun / L,)); rc = rt_(te, rsun / L)
    check('one solar mass: the end at 0.018/mu', te, .018, 5e-4); check('   radius of the spheres 5.9e9/mu', rc / 1e9, 5.9, .05); C_ = te**(4 / 3) * (math.log(2 * rc / te) - 1.25)
    w_ = lambda x: .75 * x + C_ / x**(1 / 3); grid = np.geomspace(te, 10, 20000); check('   the smallest half thickness of the patch is 1/(3 mu)', min(w_(grid)), 1 / 3, 1e-6); check('   at the end it is 0.47/mu', w_(te), .474, 1e-3)
    et = np.linspace(2e-4, math.pi - 1e-9, 2000001); t0 = 1e-4; num = 2 * math.tan(et[0] / 2) * np.trapezoid(np.cos(et / 2)**2 / (2 * np.tan(et / 2)), et); st = .5 * (et[0] + math.sin(et[0])); check('light along x until the end: t [ln(2 r/t) - 1/2]', num / (st * (math.log(2 / st) - .5)), 1, 1e-3)
    check('volume at r for the time dt: 4 pi r^2 sqrt(r_s/r) = 6 pi tau r_s', (4 * pi * R**2 * sp.sqrt(rs / R)), 6 * pi * Q(2, 3) * R**Q(3, 2) / sp.sqrt(rs) * rs)
    print(f'     largest J with a core of two 1/mu: {2 * (L / 1.616255e-35)**2:.1e} hbar')
    be, al = beta(Rt, CONTENT['and one massless neutrino'])
    check('spins at the end for the whole lifetime, 9 pi mu tau_c M_0 t_L, over S_0^2', 9 * math.pi * te / (3 * al) / (16 * math.pi**2), 8.9, .1)
    print(f'     ln 2 for each spin there over the entropy radiated: {1.5 * te * math.log(2) / (4 * math.pi * be * al):.1f} S_H; quanta radiated for each spin: {sum(c * Rt[h][0] for h, c in CONTENT["and one massless neutrino"].items()) / (2 * math.pi) / (1.5 * te):.2e} G/r_s^2')
    d = 2 * (4 * L / 3) / rsun; e = 2 * ((1 + d) * math.log1p(d) - d * math.log(d))              # 1/mu and r_s of the Sun in meters
    print(f'     1/mu = 1e-29 m, one solar mass: r_c {rc * L:.2e} m, r_c over s {.75 * rc:.1e}, 2 s/r_s {d:.1e}, entropy of a pair below {e:.1e}')
    print(f'     mu = 5e13 GeV: 1/mu {1.973269804e-16 / 5e13:.1e} m')
    print(f'\n{sum(OK)} of {len(OK)} checks hold'); assert all(OK)


if __name__ == '__main__':
    main()
