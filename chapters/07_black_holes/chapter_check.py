"""Checks of chapter 7, chapter.tex: python3 chapter_check.py (half a minute). Both species of spins, 1/mu = 6.658e-30 m from chapter 8. The emission rates and the shape of the causal patch are calculated by black_holes/black_holes.py."""
import math
import os
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.optimize import brentq

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'black_holes'))
from black_holes import patch, rates  # noqa: E402

n_ok = [0, 0]; rng = np.random.default_rng(6)


def check(name, a, b=True, tol=1e-9):
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex); good = bool(np.all(abs(a - b) <= tol * np.maximum(1, abs(b)))); n_ok[good] += 1
    print(('ok   ' if good else 'FAIL ') + name + ('' if good else f': {a} instead of {b}'))


def main():
    print('A. The matrix and the interior'); mu, G, r, V, tau, l = sp.symbols('mu G r V tau ell', positive=True); nu = mu / G; pi = sp.pi
    n_ = sp.Symbol('n', positive=True); check('radius of a frame 1/(G nu) = 1/mu', sp.simplify(1 / (G * nu) - 1 / mu), 0)
    SH = pi * r**2 / G; N = 4 * pi / 3 * r**3 * nu; check('pairs in the flat slice, over mu r_s S_H', sp.simplify(N / (mu * r * SH)), sp.Rational(4, 3))
    print(f'     ln dim = 2 N ln 2 = {8 / 3 * math.log(2):.3f} mu r_s S_H, larger than S_H for mu r_s > {3 / (8 * math.log(2)):.2f}; spins with a partner outside: 2 q ln 2 = {8 / 3 * math.log(2):.3f} S_H')
    x = sp.Symbol('x', positive=True); f = 4 * pi * x**2 * sp.sqrt(2 / x - 1); check('volume of a tube per unit of length is largest at r = 3/4 r_s, 3 sqrt3 pi G^2 M^2', [sp.solve(sp.diff(f, x), x)[0], f.subs(x, sp.Rational(3, 2))], [1.5, 3 * math.sqrt(3) * math.pi])
    gm, au = 1476.625, 1.495978707e11; v = 3 * math.sqrt(3) * math.pi * gm**2 * 1e10 * 9.4607304725808e15; check('one solar mass, 1e10 years: 3.4e33 m^3, a cube of the side 1.00 au', [v / 1e33, v**(1 / 3) / au], [3.37, 1.002], 2e-3)
    print('B. Entropy of the radiation'); Rt = rates(); sets = {'photons, gravitons': {1: 1, 2: 1}, 'and one neutrino': {.5: 1, 1: 1, 2: 1}, 'and three neutrinos': {.5: 3, 1: 1, 2: 1}}; res = {}
    for nm, c in sets.items():
        num, en, en_s = (sum(k * Rt[h][i] for h, k in c.items()) for i in range(3)); be = en_s / (8 * math.pi * en); y = be / (1 + be); res[nm] = (be, en, num)
        print(f'     {nm:20s} beta {be:.3f}, M1/M0 {math.sqrt(y):.3f}, t1/tL {1 - y**1.5:.3f}, tL {1 / (3 * en):.0f} G^2 M^3, needed eps {.5 * (1 + 1 / be):.2f} S(b)')
    be, al, num = res['and one neutrino']; check('beta, crossing', [be, 1 - (be / (1 + be))**1.5], [1.591, .519], 1e-3)
    print(f'     states of the spins that cross over the entropy radiated: {4 * math.log(2) / (8 * math.pi * be * al):.0f} mu r_s S_H; on a flat slice with 4 pi r_s dt/G pairs 2 ln 2 for each pair over the entropy radiated, times 3 tau_e/2 at r_e: {2 * math.log(2) / (4 * math.pi * be * al):.0f} S_H')
    print(f'     pairs on r = r_c for the whole lifetime: {6 * math.pi / (3 * al) / (16 * math.pi**2):.0f} S_0^2; numbers for tau_e = 1/mu 0.381; quanta for each pair there: {num / (2 * math.pi):.2e} G/r_s^2; contraction to 1/mu excluded for mu r_s > {math.sqrt(4 * math.pi * math.log(2) / be):.2f}')
    for w in (1., 2.82, 4.):
        k = 1 / (math.exp(w) - 1); print(f'     mode with omega = {w} T: N = {k:.4f}, entropy {(1 + k) * math.log(1 + k) - k * math.log(k):.4f}, quanta seen without the correlation 2N(N+1) = {2 * k * (k + 1):.4f}')
    d = [2, 3, 6]; worst = 9.                                              # S(Rb) >= S(R) + S(b) - 2 S(bC) on random states
    ent = lambda p: float(-sum(q * math.log(q) for q in p if q > 1e-14))
    for _ in range(200):
        psi = rng.normal(size=(4, 2, 2, 3)) + 1j * rng.normal(size=(4, 2, 2, 3)); psi /= np.linalg.norm(psi)   # R, b, C, rest
        S = lambda keep: ent(np.linalg.svd(np.moveaxis(psi, keep, range(len(keep))).reshape(int(np.prod([psi.shape[i] for i in keep])), -1), compute_uv=False)**2); worst = min(worst, S((0, 1)) - S((0,)) - S((1,)) + 2 * S((1, 2)))
    check('step inequality on 200 random states', worst > 0)
    print('C. The end of the interior'); X, Y = patch(); vol = 2 * math.pi * abs(np.trapezoid(Y**2, X)); check('volume of the causal patch 34.01 tau^3', vol, 34.01, 1e-3)
    check('a solution that goes on to the singularity breaks the bound from tau = 2/3 mu on', [sp.solve(3 * mu * 2 * tau / 4 - 1, tau)[0] * mu, sp.Rational(3, 2) * sp.Rational(2, 3)], [sp.Rational(2, 3), 1])
    rs = sp.Symbol('r_s', positive=True); TE = .38142; rc = (sp.Rational(9, 4) * TE**2 * rs / mu**2)**sp.Rational(1, 3); check('with free pairs at the first turn: radius 0.689, Kretschmann scalar 112 mu^4', [float(sp.simplify(rc / (rs / mu**2)**sp.Rational(1, 3))), float(sp.simplify(12 * rs**2 / rc**6 / mu**4))], [.689, 112], 1e-3)
    f_ = lambda x: .5 * ((1 + x * x)**-4 + 4 * (1 + x * x)**-5 - 8 * (1 + x * x)**-6)          # correlation of the A spin in the vacuum (chapter 5), smallest length R/sqrt(pi) = 1
    for R in (4, 2, 1):
        r = R * math.sqrt(math.pi); out = lambda x: 4 * math.pi / 3 * r**3 - (math.pi / 12 * (4 * r + x) * (2 * r - x)**2 if x < 2 * r else 0)
        v = sum(quad(lambda x: 4 * math.pi * x * x * f_(x) * out(x), a, b, limit=200)[0] for a, b in ((0, 1), (1, 2 * r), (2 * r, np.inf))); print(f'     ball of the radius {R}/mu: the vacuum gives {v / (4 * math.pi * r * r) * 40 / math.pi:.3f} of A/G')
    print('D. Numbers, 1/mu = 6.658e-30 m'); Lm, lp, mp, tP, TP = 6.658e-30, 1.616255e-35, 2.176434e-8, 5.391247e-44, 1.416784e32; yr = 3.15576e7
    for nm, M, content in (('one solar mass', 1.98841e30, 'and one neutrino'), ('10^15 kg', 1e15, 'and three neutrinos')):
        m = M / mp; rs_ = 2 * m * lp; S0 = 4 * math.pi * m * m; be, al, num = res[content]; dl = 2 * (Lm / math.sqrt(math.pi)) / rs_; ep = 2 * ((1 + dl) * math.log1p(dl) - dl * math.log(dl)); T = TP / (8 * math.pi * m)
        print(f'     {nm}: r_s {rs_:.4g} m, n {2 * math.sqrt(S0):.3g}, S_H {S0:.3g}, T {T:.3g} K = {T * 8.617333e-5:.3g} eV, mu r_s {rs_ / Lm:.3g}, pairs inside {4 / 3 * rs_ / Lm * S0:.3g}, lifetime {m**3 / (3 * al) * tP / yr:.3g} y,'
              f' quanta emitted {num * m * m / (2 * al):.3g}, delta {dl:.2g}, eps {ep:.2g}, S_rad {be * S0:.3g}, fall from r_s to 0 {2 / 3 * rs_ / 2.998e8:.2g} s')
        print(f'        mass when r_s = 1/mu: {Lm / (2 * lp) * mp:.3g} kg, entropy left {(Lm / rs_)**2:.2g} of S_0')
    print(f'     Hubble rate mu = {1.973269804e-16 / Lm:.3g} GeV')
    print('D2. The turn and the new space, mu = 1'); T = sp.Symbol('T', positive=True); q1, q2, q3 = sp.symbols('q1:4', real=True); ex = lambda z: sp.simplify(sp.simplify(z.rewrite(sp.exp)))
    q3 = 1 - q1 - q2; new = [sp.Rational(2, 3) - q for q in (q1, q2, q3)]; check('2/3 - p_i: sum 1, and the same sum of squares as p_i', [sp.simplify(sum(new) - 1), sp.simplify(sum(q**2 for q in new) - q1**2 - q2**2 - q3**2)], [0, 0])
    old_, new_ = [sp.Rational(1, 3), -sp.Rational(2, 3), -sp.Rational(2, 3)], [sp.Integer(1), 0, 0]; m_ = lambda h: sum(h) / 3; s2_ = lambda h: sum((x - m_(h))**2 for x in h) / 6
    check('hole at rest: only the mean rate changes its sign, u = 0 before and after', [m_(new_) + m_(old_), *[(a - m_(new_)) - (b - m_(old_)) for a, b in zip(new_, old_)], m_(new_)**2 - s2_(new_), m_(old_)**2 - s2_(old_)], [0] * 6)
    x4 = sp.symbols('t0 x y z', positive=True); g4 = sp.diag(-1, x4[0]**2, 1, 1); gi4 = g4.inv(); R4 = range(4)
    Ga = [[[sum(gi4[a, d] * (sp.diff(g4[d, b], x4[c]) + sp.diff(g4[d, c], x4[b]) - sp.diff(g4[b, c], x4[d])) for d in R4) / 2 for c in R4] for b in R4] for a in R4]
    check('exponents 1, 0, 0: the curvature is zero', max(abs(sp.simplify(sp.diff(Ga[a][b][d], x4[c]) - sp.diff(Ga[a][b][c], x4[d]) + sum(Ga[a][c][e] * Ga[e][b][d] - Ga[a][d][e] * Ga[e][b][c] for e in R4))) for a in R4 for b in R4 for c in R4 for d in R4), 0)
    te_ = sp.Symbol('t_e', positive=True); w_ = sp.Function('v')(T); s_ = 1 / (3 * te_); Hv = lambda w: sp.sqrt(1 - 1 / w + s_**2 / w**2)                # v = V/V0
    z2 = s_**2 - sp.Rational(1, 4); y_ = sp.Symbol('y', positive=True); hx, hy = Hv(y_) + 2 * s_ / y_, Hv(y_) - s_ / y_; dt_ = lambda h: sp.diff(h, y_) * 3 * Hv(y_) * y_
    check('volume 1/2 + zeta sinh(3t + phi): (dV/dt)^2 = 9 (V^2 - V + s^2)', sp.simplify(9 * z2 * (1 + (y_ - sp.Rational(1, 2))**2 / z2) - 9 * (y_**2 - y_ + s_**2)), 0)
    check('rates 1/tau_e and 0 at the turn', [sp.simplify(hx.subs(y_, 1) - 1 / te_), sp.simplify(hy.subs(y_, 1))], [0, 0])
    check("Einstein's equation: density 3(1 - 1/v), pressure -3 along x and across", [sp.simplify(hy**2 + 2 * hx * hy - 3 * (1 - 1 / y_)), sp.simplify(-2 * dt_(hy) - 3 * hy**2 + 3), sp.simplify(-dt_(hx) - dt_(hy) - hx**2 - hy**2 - hx * hy + 3)], [0, 0, 0])
    We = sp.lambdify(y_, ((-(dt_(hx) + hx**2) + dt_(hy) + hx * hy) / 3).subs(te_, TE)); v_ = np.linspace(1, 60, 200001); check('tides after the turn at most a ninth of those at the end', max(abs(We(v_))) * 9 / 4 * TE**2, .115, 5e-3)
    S0 = 1 / (3 * TE); Z_ = math.sqrt(S0**2 - .25); PH = math.asinh(.5 / Z_); print(f'     s {S0:.4f}, zeta {Z_:.4f}, phi {PH:.4f}, mean rate after two e-folds {1 - math.sqrt(1 - math.exp(-6) + S0**2 * math.exp(-12)):.4f} below mu')
    def sc(u, te=TE):                                                                        # lengths along x and across, u < 0 in the interior
        s0 = 1 / (3 * te); z = math.sqrt(s0**2 - .25) if s0 > .5 else 1e-9
        if u >= 0: v = .5 + z * math.sinh(3 * u + math.asinh(.5 / z)); r3 = v * math.exp(math.asinh((s0**2 / v - .5) / z) - math.asinh((s0**2 - .5) / z)); return v / r3**(2 / 3), r3**(1 / 3)
        return (1 - u / te)**(-1 / 3), (1 - u / te)**(2 / 3)
    gl, gw = np.polynomial.legendre.leggauss(40)
    def last(u0, m=1201, te=TE):
        ed = np.r_[np.linspace(u0, 0, 9)[:-1], np.linspace(0, 40, 161)] if u0 < 0 else u0 + np.linspace(0, 40, 161); us = np.concatenate([(b - a) / 2 * gl + (a + b) / 2 for a, b in zip(ed, ed[1:])]); ws = np.concatenate([(b - a) / 2 * gw for a, b in zip(ed, ed[1:])])
        A_ = np.array([sc(u, te) for u in us]); th = np.linspace(0, math.pi / 2, m)[:, None]; kx, ky = np.cos(th), np.sin(th); K_ = np.sqrt((kx / A_[:, 0])**2 + (ky / A_[:, 1])**2); a0, b0 = sc(u0, te)
        xx, yy = a0 * (ws * kx / A_[:, 0]**2 / K_).sum(1), b0 * (ws * ky / A_[:, 1]**2 / K_).sum(1); V_ = 2 * math.pi * abs(np.trapezoid(yy**2, xx)); S_ = 2 * math.pi * ((yy[1:] + yy[:-1]) * np.hypot(np.diff(xx), np.diff(yy))).sum(); return xx[0], yy[-1], V_, 3 * V_ / S_
    check('patch at a turn at 2/3, 0.5, 0.4 and 0.3814: 3V/A', [last(0, te=q)[3] for q in (.66666, .5, .4, TE)], [1.136, 1.071, 1.013, 1.], 1e-3)
    check('patch at the turn: 0.67 and 1.40, volume 5.64; 1.27 regions', [*last(0)[:3], 6 * math.pi * TE / last(0)[2]], [.674, 1.402, 5.642, 1.274], 1e-3)
    check('3V/A after the turn and before it', [last(u)[3] for u in (2, .2, .05, -.2, -.5, -1)], [1., 1.036, 1.015, 1.269, 1.68, 2.395], 1e-3); check('never smaller than 1', min(last(u, 401)[3] for u in np.linspace(-4, 6, 41)) > 1 - 2e-4)
    rad = lambda s: quad(lambda a: 1 / (a * a * math.sqrt(s * s * a**-4 + 1 - a**-3)), 1, np.inf)[0]; check('radiation: the bound is met at the rate 1.125 mu', rad(1.1246), 1., 1e-3)
    print('D3. The first turn with coupled pairs behind it, the next falls, the last turn'); Lm = 6.658e-30; c3 = 1 / (4 * 9**(1 / 3)); e_ = sp.Symbol('e', positive=True)
    rad1 = lambda rs, t: (9 / 4 * t * t * rs)**(1 / 3); first = lambda rs: brentq(lambda t: t**(4 / 3) * (math.log(2 * rad1(rs, t) / t) - 1.25) - c3, 1e-4, .111)
    check('light along the axis from t to the end: t(ln(2r/t) - 1/2)', [quad(lambda e: math.cos(e / 2)**3 / math.sin(e / 2) / 2, 2e-3, math.pi)[0]], [math.log(1 / 1e-3) - .5], 1e-5)
    C_ = sp.Symbol('C', positive=True); w_t = 3 * T / 4 + C_ / T**sp.Rational(1, 3); ts = (4 * C_ / 9)**sp.Rational(3, 4); check('the layer is thinnest where w = 3 tau, at tau = 1/9 for w = 1/3', [sp.simplify(sp.diff(w_t, T).subs(T, ts)), sp.simplify(w_t.subs(T, ts) - 3 * ts), float((4 * c3 / 9)**.75 * 9)], [0, 0, 1])
    for nm, rs_ in (('one solar mass', 2953.25 / Lm), ('10^15 kg', 1.4852e-12 / Lm)):
        t1 = first(rs_); r1 = rad1(rs_, t1); r2 = rad1(r1, first(r1)); print(f'     {nm}: tau_e {t1:.4f}/mu = {t1 * Lm:.2g} m, r_e {r1:.4g}/mu = {r1 * Lm:.2g} m, Kretschmann {64 / 27 / t1**4:.2g} mu^4 = {64 / 27 / t1**4 * (1.616255e-35 / Lm)**4:.2g}, next turn at {r2:.4g}/mu = {r2 * Lm:.2g} m, first falls {math.pi / 2 * r1 * Lm / 2.998e8:.2g} and {math.pi / 2 * r2 * Lm / 2.998e8:.2g} s')
        print(f'        dimension over entropy radiated {330 * t1 / TE:.3g} S_H, whole lifetime {190 * t1 / TE:.2g} S_0^2, quanta for each pair {res['and one neutrino' if nm[0] == 'o' else 'and three neutrinos'][2] / (3 * math.pi * t1):.2g} G/r_s^2, regions of one second for g = 20 and 50: {20 * rs_ / Lm * 2.998e8:.2g}, {50 * rs_ / Lm * 2.998e8:.2g}')
    check('0.018/mu and 6.8e9/mu for the Sun, 0.028/mu and 7.3e4/mu for 10^15 kg', [first(2953.25 / Lm), rad1(2953.25 / Lm, first(2953.25 / Lm)) / 6.78e9, first(1.4852e-12 / Lm), rad1(1.4852e-12 / Lm, first(1.4852e-12 / Lm)) / 7.31e4], [.0177, 1, .0279, 1], 1e-2)
    Hh = lambda v: (2 * v - (v * v + 1) / (2 * v)) / 3; check('isotropic turn without energy: product of the two rates of r is 1/3, H changes its sign', [Hh(-7.) + Hh(-1 / 21), (-7. - Hh(-7.)) - (-1 / 21 - Hh(-1 / 21))], [0, 0])
    Th = lambda y: np.arctan(np.sqrt(y)) + np.sqrt(y) / (1 + y); y1 = 1 / 3 * (1 + np.geomspace(1e-6, 1e12, 200001)); q2 = 4 / 3 / (1 + y1) * (1 + 1 / (9 * y1)); check('time from one passage of 1/3 to the next at most sqrt 3 times the decrease of r', max((4 / 3 * (Th(y1) - Th(1 / 3)) + q2 * (Th(1 / 3) - Th(1 / (9 * y1)))) / (1 - .75 * q2)) <= math.sqrt(3) * (1 + 1e-7))
    check('time left from rest sqrt 3 + pi/6', Th(1 / 3) + .75 * math.sqrt(3), math.sqrt(3) + math.pi / 6); check('area of a patch with free pairs, and the radius for which whole spheres have more', [3 * last(0)[2], math.sqrt(3 * last(0)[2] / 8 / math.pi)], [16.93, .82], 2e-3)
    d_ = 60; k_ = np.arange(d_); up = np.diag(np.arange(1, d_), -1).astype(complex); n0 = np.diag(k_ + .5); rate = 1j * ((up + up.T) / 2 @ n0 - n0 @ (up + up.T) / 2); psi = (1j * math.tanh(.6))**k_; psi = psi / np.linalg.norm(psi)
    val, vec = np.linalg.eigh((up + up.T) / 2); ev = lambda t: vec @ (np.exp(-1j * val * t) * (vec.conj().T @ psi)); mean = lambda O, f: (f.conj() @ O @ f).real; n1, r1 = mean(n0, psi), mean(rate, psi)
    check('number of pairs: alpha e^t + beta e^-t', [mean(n0, ev(t)) for t in (.3, .6, .9)], [n1 * math.cosh(t) + r1 * math.sinh(t) for t in (.3, .6, .9)], 1e-6); tt = math.atanh(-r1 / n1); f = ev(tt)
    check('at the turn the mean rate is zero and its square is not', [mean(rate, f), mean(rate @ rate, f) > .2], [0, 1], 1e-6)
    Kf = 6.7e11; nl = 3 * math.log(Kf) - math.log(6); print(f'     nameless pairs of a frame: ln dim = {nl:.0f}; interior over radiation: {600 * nl / (2 * Kf * math.log(2)):.2g} S_H = {600 * nl / (2 * Kf * math.log(2)) * 5.04e11:.2g} (mu r_s)^2')
    a, xk = .8, np.array([1.3, -.7, 2.1]); w_ = xk @ xk - a * a; r_k = math.sqrt((w_ + math.sqrt(w_**2 + 4 * a * a * xk[2]**2)) / 2); rA = r_k + 1j * a * xk[2] / r_k; nA = (xk + np.array([0, 0, 1j * a])) / rA; nB = nA.conj()
    sg = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]; pr = lambda n: (np.eye(2) + sum(c * q for c, q in zip(n, sg))) / 2; M2 = pr(nA) @ pr(nB); kk = np.array([np.trace(M2 @ q) for q in sg]) / np.trace(M2)
    kerr = np.array([(r_k * xk[0] + a * xk[1]) / (r_k**2 + a * a), (r_k * xk[1] - a * xk[0]) / (r_k**2 + a * a), xk[2] / r_k]); alt = kerr * [1, 1, 1]; alt[:2] = [(r_k * xk[0] - a * xk[1]) / (r_k**2 + a * a), (r_k * xk[1] + a * xk[0]) / (r_k**2 + a * a)]
    check("Kerr: distance from the shifted center, sum 1/r_A + 1/r_B, direction of the product of two projections", [(xk + [0, 0, 1j * a]) @ (xk + [0, 0, 1j * a]) - rA**2, 1 / rA + 1 / rA.conjugate() - 2 * r_k**3 / (r_k**4 + a * a * xk[2]**2), min(abs(kk - kerr).max(), abs(kk - alt).max())], [0, 0, 0])
    print('E. The smallest black hole, 1/mu = 6.658e-30 m'); r_ = sp.Symbol('r', positive=True)
    check('entries of the horizon over what the pairs inside supply: 1/(mu r_s)', sp.simplify(4 * sp.pi * r_**2 / G / (3 * nu * sp.Rational(4, 3) * sp.pi * r_**3) - 1 / (mu * r_)), 0)
    E_ = sp.Symbol('E', positive=True); check('entropy of the frame over that of a black hole: 1/(mu r_s), equal at r_s = 1/mu', sp.simplify(2 * sp.pi * E_ / mu / (4 * sp.pi * G * E_**2) - 1 / (mu * 2 * G * E_)), 0)
    M_ = Lm / (2 * lp) * mp * 1e3; T_ = 1.973269804e-16 / Lm / (2 * math.pi); check('4.5 g, entropy 5.3e11, 4.7e12 GeV, 2.5e24 GeV', [M_ / 4.48, math.pi * (Lm / lp)**2 / 5.33e11, T_ / 4.717e12, M_ / 1.78266192e-24 / 2.515e24], [1, 1, 1, 1], .005)
    k_ = sp.Symbol('k', positive=True); check('clock at the center of a frame with the share k of free pairs and a distant one: g_tt meets at 1/mu, mass = energy', [sp.simplify((k_ * mu**2 * r_**2 - 2 * G * (k_ / (2 * G * mu)) / r_).subs(r_, 1 / mu)), sp.simplify(sp.Rational(4, 3) * sp.pi / mu**3 * k_ * 3 * mu**2 / (8 * sp.pi * G) - k_ / (2 * G * mu))], [0, 0])
    def eps_(x): d_ = 2 / (math.sqrt(math.pi) * x); return 2 * ((1 + d_) * math.log1p(d_) - d_ * math.log(d_))
    lo_, hi_ = 1., 1e4
    for _ in range(100): mid_ = math.sqrt(lo_ * hi_); lo_, hi_ = (mid_, hi_) if eps_(mid_) > .12 else (lo_, mid_)
    def frames_(S_, fermi):                                          # size at which eps is half of the entropy S_ of the transmitted mode
        e_ = lambda d: 2 * (-d * math.log(d) - (1 - d) * math.log1p(-d)) if fermi else 2 * ((1 + d) * math.log1p(d) - d * math.log(d))
        x0, x1 = 1e-12, .3
        for _ in range(200): m_ = math.sqrt(x0 * x1); x0, x1 = (x0, m_) if e_(m_) > S_ / 2 else (m_, x1)
        return 2 / (math.sqrt(math.pi) * x0)
    check('with transmission (largest entropy of a mode 0.0307, 0.0076, 0.0005): neutrinos, photons, gravitons', [frames_(.0307, 1) / 1.17e3, frames_(.0076, 0) / 5.65e3, frames_(.0005, 0) / 1.13e5], [1, 1, 1], .01)
    check('eps is half of S(b) = 0.24 at about 104 frames, 470 g', [lo_ / 104, lo_ * M_ / 466], [1, 1], .02)
    t_ = M_ / 1.78266192e-24 / ((28 + 90 * 7 / 8) * math.pi**2 / 120 * T_**4 * 4 * math.pi * (Lm / 1.973269804e-16)**2) * 6.582e-25; print(f'     quanta {M_ / 1.78266192e-24 / 3 / T_:.2g} of {3 * T_:.2g} GeV, time for a black surface {t_:.1g} s')
    pa = [np.array(m) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]; op = lambda i, m: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(7 - i)))          # eight spins: a couple (0, 1), two of the frame, four elsewhere
    rg = np.random.default_rng(1); T6 = [sum(np.kron(np.kron(np.eye(2**i), m), np.eye(2**(5 - i))) for i in range(6)) for m in pa]; w, V = np.linalg.eigh(sum(t @ t for t in T6)); z0 = V[:, w < 1e-9]; x = z0 @ (rg.normal(size=z0.shape[1]) + 1j * rg.normal(size=z0.shape[1]))
    y = np.kron(np.array([0, 1, -1, 0]), x); y = y / np.linalg.norm(y); co = np.array([[0 if i == j else -sum((y.conj() @ op(i, m) @ op(j, m) @ y).real for m in pa) / 3 for j in range(8)] for i in range(8)])
    check('a couple is a separate factor, and the correlations of a free spin with the other free ones add up to 1, in any state with total spin zero', bool(abs(co[:2, 2:]).max() < 1e-12 and abs(co[2:, 2:].sum(1) - 1).max() < 1e-12 and abs(co[0, 1] - 1) < 1e-12))
    print(f'{n_ok[1]} of {sum(n_ok)} checks hold'); assert not n_ok[0]


if __name__ == '__main__':
    main()
