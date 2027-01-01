"""The unified coupling, the unification scale and the left-right scale from the three measured gauge couplings, and the masses of the top quark and the
Higgs boson that follow. Units: GeV, all couplings in the MS-bar scheme. python3 couplings.py prints the central result."""
import json, math, os
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'chapters')); from memo import kept
from scipy.optimize import fsolve, brentq

HERE = os.path.dirname(os.path.abspath(__file__))
PI = math.pi; K = 1 / (16 * PI**2); VEV = 246.21965
RGE = json.load(open(os.path.join(HERE, 'rge.json')))

# measured values (PDG 2026); Delta alpha_had is that of five flavours at the Z
MEASURED = dict(alpha_s=.1180, dhad=.02783, mz=91.1879, mb=4.183, mtau=1.77693)
ERROR = dict(alpha_s=.0009, dhad=.00006, mz=.0020, mb=.007, mtau=.00009)


def at_200(mt, mh, alpha_s=.1180, dhad=.02783, mz=91.1879, mb=4.183, mtau=1.77693):
    """MS-bar couplings of the Standard Model at 200 GeV from the measured quantities: Alam and Martin, arXiv:2211.08576, eqs. (1.11)-(1.24), (3.1)-(3.14), (3.19)"""
    z, t, h, s, a = (mz - 91.1876) / .001, mt - 172.5, (mh - 125.25) / .1, 1e3 * (alpha_s - .1179), 1e4 * (dhad - .027660)
    b, tau = mb / 4.18 - 1, mtau / 1.77686 - 1
    lam = .12353343830 * (1 + 1.6823e-3 * h - 1.488e-4 * t - 3.5e-7 * z - 2.2e-7 * s + 3.4e-7 * a + 1.528e-5 * t * t - 4.02e-6 * t * s + 7.0e-7 * h * h
                          - 6.1e-7 * h * t + 3.0e-7 * s * s + 6.4e-8 * h * s + 1.9e-7 * t**3 - 7.6e-8 * t * t * s + 4.5e-5 * b)
    g3 = 1.1525136966 * (1 + 3.7875e-3 * s - 3.98e-5 * t - 1.07e-5 * s * s + 2.5e-8 * h)
    g = .64683244428 * (1 + 5.735e-5 * t - 2.295e-5 * a + 1.558e-5 * z - 5.97e-6 * s - 8.5e-7 * h + 1.9e-7 * t * t - 7.8e-8 * t * s)
    gp = .35885152738 * (1 - 2.609e-5 * t + 7.714e-5 * a - 4.70e-6 * z + 3.29e-6 * s + 2.6e-7 * h)
    yt = .92377763013 * (1 + 6.352e-3 * t - 7.76e-4 * s - 2.36e-6 * h + 8.9e-7 * t * t - 1.23e-6 * s * s - 1.6e-7 * z + 2.2e-8 * a)
    yb = .0153349059085 * (1 + 1.185 * b + .075 * b * b - 3.3e-3 * b * s - 6.125e-3 * s - 2.4e-5 * t - 2.1e-5 * s * s)
    ytau = .0100065524355 * (1 + tau)
    return np.array([math.sqrt(5 / 3) * gp, g, g3, yt, yb, ytau, lam])


def third(a, b, c, t, l):
    """three loops, d/d ln mu^2 of g1^2, g2^2, g3^2, yt^2 and lambda with the top alone, and four loops of QCD for g3: Buttazzo et al., arXiv:1307.3536, appendix A"""
    k = K**3
    d1 = a * a * k * (t * (189 * t / 16 - 29 * c / 5 - 471 * b / 32 - 2827 * a / 800) + l * (-9 * l / 5 + 9 * b / 10 + 27 * a / 50)
                      + 297 * c * c / 5 + 789 * b * b / 64 - 388613 * a * a / 24000 - 3 * c * b / 5 - 137 * c * a / 75 + 123 * b * a / 160)
    d2 = b * b * k * (t * (147 * t / 16 - 7 * c - 729 * b / 32 - 593 * a / 160) + l * (-3 * l + 3 * b / 2 + 3 * a / 10)
                      + 81 * c * c + 324953 * b * b / 1728 - 5597 * a * a / 1600 + 39 * c * b - c * a / 5 + 873 * b * a / 160)
    d3 = c * c * (k * (t * (15 * t - 40 * c - 93 * b / 8 - 101 * a / 40) + 65 * c * c / 2 + 109 * b * b / 8 - 523 * a * a / 120
                       + 21 * c * b + 77 * c * a / 15 - 3 * b * a / 40) - K**4 * 2472.28 * c**3)
    dl = k * (l**3 * (6011.35 * l + 873 * t - 387.452 * b - 77.490 * a) + l * l * t * (1768.26 * t + 160.77 * c - 359.539 * b - 63.869 * a)
              + l * l * (-790.28 * b * b - 185.532 * a * a - 316.64 * b * a) + l * t * t * (-223.382 * t - 662.866 * c - 5.470 * b - 21.015 * a)
              + l * t * (356.968 * c * c - 319.664 * b * b - 74.8599 * a * a + 15.1443 * c * b + 17.454 * c * a + 5.615 * b * a)
              + l * b * b * (-57.144 * c + 865.483 * b + 79.638 * a) + l * a * a * (-8.381 * c + 61.753 * b + 28.168 * a)
              + t**3 * (-243.149 * t + 250.494 * c + 74.138 * b + 33.930 * a)
              + t * t * (-50.201 * c * c + 15.884 * b * b + 15.948 * a * a + 13.349 * c * b + 17.570 * c * a - 70.356 * b * a)
              + t * c * (16.464 * b * b + 1.016 * a * a + 11.386 * b * a) + t * b * b * (62.500 * b + 13.041 * a) + t * a * a * (10.627 * b + 11.117 * a)
              + c * (7.536 * b**3 + .663 * a**3 + 1.507 * b * b * a + 1.105 * b * a * a) - 114.091 * b**4 - 1.508 * a**4 - 37.889 * b**3 * a
              + 6.500 * b * b * a * a - 1.543 * b * a**3)
    dt = t * k * (t * t * (58.6028 * t + 198 * l - 157 * c - 1593 * b / 16 - 2437 * a / 80) + l * t * (15 * l / 4 + 16 * c - 135 * b / 2 - 127 * a / 10)
                  + t * (363.764 * c * c + 16.990 * b * b - 24.422 * a * a + 48.370 * c * b + 18.074 * c * a + 34.829 * b * a)
                  + l * l * (-36 * l + 45 * b + 9 * a) + l * (-171 * b * b / 16 - 1089 * a * a / 400 + 117 * b * a / 40)
                  - 619.35 * c**3 + 169.829 * b**3 + 16.099 * a**3 + 73.654 * c * c * b - 15.096 * c * c * a - 21.072 * c * b * b
                  - 22.319 * c * a * a - 321 * c * b * a / 20 - 4.743 * b * b * a - 4.442 * b * a * a)
    return d1, d2, d3, dt, dl


def state():
    """what the running depends on beside its arguments: the constants of this file and the coefficients"""
    return sorted((k, v) for k, v in globals().items() if isinstance(v, (int, float))), RGE, LR, SM


def compile_betas(kind, names):
    """the polynomials of rge.json as arrays: a table of coefficients over the monomials in the squares of the couplings and lambda"""
    out = []
    for n in names:
        rows = []
        for order, poly in enumerate(RGE[kind][n]):
            for mono, c in poly.items():
                f = [names.index(q) for q in mono.split('*')] if mono else []
                rows.append((order, c, f + [len(names)] * (3 - len(f))))
        out.append((np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])))
    return out


SM_NAMES, LR_NAMES = ['g1', 'g2', 'g3', 't', 'b', 'tau', 'lam'], ['gB', 'gL', 'gR', 'g3', 'q', 'l', 'lam']
for _v in RGE['sm'].values():                                # without a neutrino's coupling
    for _o in (0, 1): _v[_o] = {m: c for m, c in _v[_o].items() if 'nu' not in m.split('*')}

SM, LR = compile_betas('sm', SM_NAMES), compile_betas('lr', LR_NAMES)
N_GAUGE = dict(sm=3, lr=4)


def betas(x, table, gauge, loops, extra=None):
    """d/d ln mu of the couplings g, y, lambda"""
    sq = np.append(x[:-1]**2, [x[-1], 1.])
    d = np.empty(len(x))
    for i, (order, c, f) in enumerate(table):
        v = c * K**(order + 1) * (order < loops) * sq[f].prod(axis=1)
        s = v.sum()
        d[i] = s * (x[i]**3 if i < gauge else x[i] if i < len(x) - 1 else 1.)
    if extra: d += extra(x)
    return d


def sm_slope(_, x, loops):
    def more(x):
        d1, d2, d3, dt, dl = third(x[0]**2, x[1]**2, x[2]**2, x[3]**2, x[6])
        colour = -619.35 * K**3 * x[2]**6
        return np.array([d1 / x[0], d2 / x[1], d3 / x[2], dt / x[3], colour * x[4], 0, 2 * dl])
    return betas(x, SM, 3, min(loops, 2), more if loops > 2 else None)


@kept(state)
def run_sm(x, a, b, loops=3):
    return solve_ivp(sm_slope, [math.log(a), math.log(b)], x, args=(loops,), rtol=1e-9, atol=1e-12, method='DOP853', dense_output=True).sol


@kept(state)
def run_lr(x, a, b, loops=2, leptons=False):
    """the left-right theory. leptons=False: the coupling y_1 runs, but there are no leptons with this coupling in the loops"""
    table = LR
    if not leptons:
        i = LR_NAMES.index('l')
        table = [(o, c * np.array([i not in r for r in f]), f) for o, c, f in LR]
    return solve_ivp(lambda _, y: betas(y, table, 4, loops), [math.log(a), math.log(b)], x, rtol=1e-9, atol=1e-12, method='DOP853', dense_output=True).sol


inverse = lambda g: 4 * PI / g**2
M_NU, RISE = .0501e-9, 1.27                                  # the heaviest light neutrino, and what the running makes of its mass at v_R


def up(p, sm_loops=3, **inputs):
    """the couplings of the Standard Model at the mass of the right-handed W, from the masses mt, mh"""
    return run_sm(at_200(p[3], p[4], **inputs), 200., math.exp(p[0]), sm_loops)


def down(p, lr_loops=2, leptons=False, leptoquark=(5 / 4, 15 / 4), shift=(0., 0.), quartic=0., ratio=1 / math.sqrt(2), gauge=(0., 0., 0., 0.), bare=False):
    """the couplings of the left-right theory from the unified coupling at the mass M of the leptoquark. shift: further thresholds of y_q and y_1 in units of g^2/16 pi^2,
    gauge: further thresholds of 1/alpha for B-L, L, R, and 3"""
    M, g2 = math.exp(p[1]), 4 * PI / p[2]
    t = 0 if bare else 1 / (12 * PI)
    g = [math.sqrt(4 * PI / v) for v in np.array([p[2] - 4 * t, p[2], p[2], p[2] - t]) + gauge]
    y = [ratio * math.sqrt(g2) * (1 + (c * (not bare) + d) * g2 * K) for c, d in zip(leptoquark, shift)]
    return run_lr(np.array(g + y + [quartic]), M, math.exp(p[0]), lr_loops, leptons)


def neutrino(MR, heavy=1 / math.sqrt(10)):
    """the Dirac coupling of the third family's neutrino from the seesaw relation, with the heavy mass in units of the right-handed W"""
    return math.sqrt(2 * RISE * M_NU * heavy * MR) / VEV


def solve(heavy=1 / math.sqrt(10), y_nu=None, gluon=3., soft=1., d_top=0., d_quartic=0., rule='sum', trace=4., square=False, start=None, full=False, sm_loops=3, bare=False, **k):
    """M_WR, M, 1/alpha_U, M_t, m_H. F = M^2/(k^2 + M^2) is the probability of the exchange and the real part of its amplitude.
    gluon: the constant of the gluon loop, 3 for F, 3 + 6 ln 2 for a real amplitude F^(1/2), 4 in the MS-bar scheme. soft: the size of the threshold of lambda. square: the probability is F^2.
    trace: the sum of the couplings of the four components of SU(4) in units of y_1"""
    inputs = {**MEASURED, **{q: k.pop(q) for q in list(k) if q in MEASURED}}

    def miss(p):
        f, h = up(p, sm_loops, **inputs), down(p, bare=bare, **k)
        a, b = f(p[0]), h(p[0])
        nu = neutrino(math.exp(p[0]), heavy) if y_nu is None else y_nu
        c = (gluon - 4) * (not bare) * 4 / 3 * b[3]**2 * K
        top = (trace * b[5] * (1 + c) - 3 * a[4] - a[5] - nu) / 3 * (1 + d_top)
        if rule == 'same': top = b[4]
        q, d = b[4]**2, top**2 - b[4]**2
        lam = b[6] + soft * (not bare) * 3 * K * (-4 * q * d - 17 / 6 * d * d + 7 / 6 * q * q if square else -2 * d * (q + d)) + d_quartic
        one = .6 * inverse(b[2]) + .4 * inverse(b[0]) - (0 if bare else 1.2 / (12 * PI))
        return [inverse(a[0]) - one, inverse(a[1]) - inverse(b[1]), inverse(a[2]) - inverse(b[3]), (a[3] / top - 1) * 100, (a[6] - lam) * 1e3], (f, h, a, b, nu, top, lam)
    p, _, ok, msg = fsolve(lambda q: miss(q)[0], start or [math.log(7e10), math.log(2.75e16), 46.16, 172.7, 125.], xtol=1e-11, full_output=True)
    m, (f, h, a, b, nu, top, lam) = miss(p)
    assert max(map(abs, m)) < 1e-6, (msg, m)
    out = dict(MR=math.exp(p[0]), M=math.exp(p[1]), inv=p[2], mt=p[3], mh=p[4], yt=a[3], yb=a[4], ytau=a[5], lam=a[6], yq=b[4], y1=b[5], gR=b[2], g3=b[3], gB=b[0], lam_up=b[6], ynu=nu)
    if full: out.update(sm=f, lr=h, p=p)
    return out


if __name__ == '__main__':
    o = solve()
    print({k: float(f'{v:.5g}') for k, v in o.items()})
