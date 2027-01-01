"""Checks of chapter 18, chapter.tex: python3 chapter_check.py (a few seconds). Every number of the text is recalculated here from the chapters named and from the published data."""
import itertools
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

n_ok = [0, 0]
MPL, HBARC, HBAR = 1.220890e19, 1.973269804e-16, 6.582119569e-25          # GeV, GeV m, GeV s
KMSMPC = 1e3 / 3.0856775814914e22 * HBAR                                  # 1 km/s/Mpc in GeV
MU, R0 = 2.96e13, 4 * math.sqrt(math.pi) / 3                              # chapters 6 and 8: rate during inflation, the number varrho
D31, S31, D21, S21 = 2.514e-3, .015e-3, 7.451e-5, .070e-5                 # NuFit 7.0, eV^2, normal ordering (chapter 13)


def check(name, good, note=''):
    n_ok[bool(good)] += 1; print(('ok   ' if good else 'FAIL ') + name + (f': {note}' if note else ''))


def rnd(x, s):                                                            # x rounds to the number written in the text
    d = len(s.split('.')[1]) if '.' in s else 0; return abs(round(x, d) - float(s)) < 10**-d / 1e3


rate = lambda c, m: c * (m * 1e-12)**2 / MPL / KMSMPC                     # H = c m^2/M_Pl in km/s/Mpc, m in meV
share = lambda a, vol=4 * math.pi / 3: math.sqrt(8 * math.pi / 3 * a / (2 * math.pi * vol))      # c for the energy aT, T = m/2 pi, in the volume vol/m^3

print('A. The measured dark energy')
Om, sO, H0, sH = .3027, .0036, 68.17, .28; HL = H0 * math.sqrt(1 - Om); wm = Om * H0**2                              # DESI DR2 + CMB, arXiv:2503.14738, Eq. (21)
eH = H0 * sH / HL; e2 = math.hypot(math.sqrt(1 - Om) * sH, H0 * sO / 2 / math.sqrt(1 - Om)); print(f'     H_L = {HL:.2f}, error {eH:.2f} at a fixed amount of matter, {e2:.2f} for independent errors')
HG = HL * KMSMPC; rho = 3 * HG**2 * MPL**2 / (8 * math.pi); print(f'     {HG:.3e} GeV, radius {HBARC / HG:.3e} m, energy density ({rho**.25 * 1e12:.3f} meV)^4 = {rho / HBARC**3 / 1:.3g} GeV/m^3')
check('rate 56.9 +- 0.3, energy density (2.26 meV)^4, 3.4 GeV/m^3', rnd(HL, '56.9') and rnd(rho**.25 * 1e12, '2.26') and rnd(rho / HBARC**3, '3.4') and rnd(eH, '0.3'))
planck = 67.36 * math.sqrt(.6847); check('Planck 2018 alone 55.7', rnd(planck, '55.7'), f'{planck:.2f} +- {math.hypot(math.sqrt(.6847) * .54, 67.36 * .0073 / 2 / math.sqrt(.6847)):.2f}')

print('B. What chapters 1 to 15 give')
f = HG / MU; nu = MU * MPL**2; eps = rho / nu; print(f'     free fraction H/mu = {f:.2e}, price of a pair 3H^2/8 pi mu = {3 * HG**2 / (8 * math.pi * MU):.2e} GeV = {eps:.2e}; free pairs per m^3 {HG * MPL**2 / HBARC**3:.2e}, all pairs {nu / HBARC**3:.2e}, in the patch {4 * math.pi / 3 * MPL**2 / HG**2:.2e}')
check('free fraction 4e-56, rate 1.2e-42 GeV', rnd(f * 1e56, '4') and rnd(HG * 1e42, '1.2'))
m4_ = MPL * R0**-15 * math.sqrt(383 / 405); div_, all_ = 4 * math.pi * MPL**2 / 3 / HG**2, 4 * math.pi / 3 * m4_ * MPL**2 / HG**3; check('the largest horizon divides 4.2e122 couples and contains 1.0e178 pairs; the fraction is 1/(mu l), and mu times it the rate', rnd(div_ / 1e122, '4.2') and rnd(all_ / 1e178, '1.0') and rnd(div_ / all_ * 1e56, '4') and abs(m4_ * div_ / all_ / HG - 1) < 1e-12)
lev = [MPL * R0**(1 - 2**k) for k in range(9)]; print('     1/R_k in GeV:', ' '.join(f'{x:.3g}' for x in lev), f'; sought {HG:.3g}'); check('the rate lies between levels 7 and 8', lev[8] < HG < lev[7])
y = solve_ivp(lambda t, u: [u[1], -3 * .001 * u[1] - u[0]], (0, 40), [1e-3, 0], rtol=1e-9, atol=1e-14, dense_output=True); T = np.linspace(20, 20 + 2 * math.pi, 4000); q, v = y.sol(T)
print(f'     a small free fraction f\'\' + 3Hf\' = -mu^2 f, H = 0.001 mu: mean of f {q.mean() / abs(q).max():+.3f} of its largest value, pressure/energy {(v**2 - q**2).mean() / (v**2 + q**2).mean():+.3f}'); check('it oscillates without pressure in the mean', abs((v**2 - q**2).mean() / (v**2 + q**2).mean()) < .02)

print('C. The amount'); m3 = math.sqrt(D31) * 1e3; m2, s2 = m3 * (3 - 2 * math.sqrt(2)), m3 * (3 - 2 * math.sqrt(2)) * S31 / D31 / 2; mm, sm = math.sqrt(D21) * 1e3, math.sqrt(D21) * 1e3 * S21 / D21 / 2
check('m_2 = 8.60(3) meV, measured 8.63(4), m_3 = 50.1', rnd(m2, '8.60') and rnd(s2, '0.03') and rnd(mm, '8.63') and rnd(sm, '0.04') and rnd(m3, '50.1'))
c1 = 1 / math.sqrt(8 * math.pi); check('T/8 in the ball of radius 1/m is 3 m^4/64 pi^2', abs(share(1 / 8) - c1) < 1e-12 and abs(1 / 8 / (2 * math.pi) / (4 * math.pi / 3) - 3 / (64 * math.pi**2)) < 1e-15); check('the step of chapter 8, H = sqrt(a/pi)/(M_Pl R^2)', all(abs(share(a) - math.sqrt(a / math.pi)) < 1e-12 for a in (1 / 8, 9 / 16, 31 / 60)))
one, onem = rate(c1, m2), rate(c1, mm); e1, em = one * 2 * s2 / m2, onem * 2 * sm / mm; check('56.7(3), -0.5 sigma; 57.1(5) with the measured mass', rnd(one, '56.7') and rnd(e1, '0.3') and rnd((one - HL) / math.hypot(eH, e1), '-0.5') and rnd(onem, '57.1') and rnd(em, '0.5'), f'{one:.2f} {e1:.2f}, {onem:.2f} {em:.2f}')
check('m_2^2/M_Pl = 284 km/s/Mpc; 120 and 117 for the energies of the levels', rnd(rate(1, m2), '284') and rnd(rate(math.sqrt(9 / 16 / math.pi), m2), '120') and rnd(rate(math.sqrt(383 / 720 / math.pi), m2), '117')); check('third neutrino: 1154 times the energy', rnd((m3 / m2)**4, '1154'))
vr_ = 4 * math.sqrt(math.pi) / 3; KM_ = HG / HL; lim = (m2 * 1e-12)**2 / (vr_ * MPL) / KM_; elim = 2 * s2 / m2 * lim; frac = (HL / lim)**2; mmin = math.sqrt(vr_ * MPL * HG) * 1e12   # largest rate for the lightest mass, sec:largest
check('largest rate 120.2(7), fraction 0.224(4), least mass 5.92(2) meV, 60.1(4) for two exchanges', rnd(lim, '120.2') and rnd(elim, '0.7') and rnd(frac, '0.224') and rnd(2 * frac * math.hypot(eH / HL, elim / lim), '0.004') and rnd(mmin, '5.92') and rnd(mmin * eH / HL / 2, '0.02') and rnd(lim / 2, '60.1') and rnd(elim / 2, '0.4'))
check('27 m^4/128 pi^2 = (3.29 meV)^4, n at least (2/3) n_nu^2 = 1.69e61, third neutrino 1150 times', rnd(m2 * (27 / 128 / math.pi**2)**.25, '3.29') and rnd(2 * math.sqrt(math.pi) * MPL / (lim * KM_) / 1e61, '1.69') and abs((2 * math.sqrt(math.pi) * MPL / (lim * KM_)) / (2 / 3 * (2 * math.sqrt(math.pi) * MPL / (m2 * 1e-12))**2) - 1) < 1e-9 and abs((m3 / m2)**4 - 1150) < 10)
yr_ = 6.582119569e-25 / 3.15576e16; check('horizons of 8.1 and 17.2 billion light years, electron 73 s, 270 GeV without the Higgs value, 1.6 km/s/Mpc for 1 meV', rnd(yr_ / (lim * KM_), '8.1') and rnd(yr_ / HG, '17.2') and rnd(6.582119569e-25 * vr_ * MPL / .51099895e-3**2, '73') and abs(math.sqrt(vr_ * MPL * 2.6e-15) - 270) < 5 and rnd(lim / m2**2, '1.6'))
d21_, d31_ = 7.49e-5, 2.514e-3; sm_ = lambda x: 1e3 * (x + math.sqrt(x * x + d21_) + math.sqrt(x * x + d31_)); check('sum of the neutrino masses 58.7 or at least 66.9 meV; axion of 5.9 meV: f_a = 1e9 GeV', abs(sm_(0) - 58.7) < .15 and rnd(sm_(mmin / 1e3), '66.9') and abs(5.70e-6 * 1e12 / (mmin * 1e-3) / 1e9 - 1) < .05)
check('new neutrinos with the energy of their exchange: H = R alone', all(1 - (1 - y_ / 200)**3 > (y_ / 200)**2 for y_ in range(1, 200)))
check('count of the levels for the first family alone, 3 x T/4 x 1/2 = 3 T/8: 98 km/s/Mpc', rnd(rate(math.sqrt(3 / 8 / math.pi), m2), '98'), f'{rate(math.sqrt(3 / 8 / math.pi), m2):.2f}')          # the parity of a massive family and the exchange times
loop = lambda n, m, mu: n * m**4 / (64 * math.pi**2) * (math.log(m * m / mu**2) - 1.5); check('one loop of a Majorana fermion at its own mass', abs(loop(-2, 1, 1) * 64 * math.pi**2 / 3 - 1) < 1e-12); io = rate(c1, math.sqrt(D31) * 1e3); check('inverted order: a factor of 30', 30 < io / HL < 36, f'{io / HL:.1f}')
check('rate at 1/R_6 excluded by 37 orders; later levels 3.6e-5, 4.5e-29, 7e-77', rnd(math.log10(lev[6] / HG), '37') and rnd(lev[6] * 1e5, '3.6') and rnd(lev[7] * 1e29, '4.5') and rnd(lev[8] * 1e77, '7')); check('n = 3.6e61 states of a horizon', rnd(2 * math.sqrt(math.pi) * MPL / HG / 1e61, '3.6'))
r = HBARC * 1e12 / m2; Tm = m2 / 2 / math.pi; vol = 4 * math.pi / 3 * r**3; check('example: 23 micrometers, 1.37 meV or 15.9 K, T/8 = 0.17 meV, 5.1e-14 m^3, 3.4 GeV/m^3', rnd(r * 1e6, '23') and rnd(Tm, '1.37') and rnd(Tm * 1e-3 / 8.617333e-5, '15.9') and rnd(Tm / 8, '0.17') and rnd(vol * 1e14, '5.1') and rnd(Tm / 8 * 1e-12 / vol, '3.4'))

nu_ = 2 * math.sqrt(math.pi) * MPL / (m2 * 1e-12); big = math.sqrt(2) * nu_**2; meas = 2 * math.sqrt(math.pi) * MPL / (56.9 * 6.582119569e-25 / 3.0856775814913673e19); lv = [1.5 * (4 * math.sqrt(math.pi) / 3)**(2**k) for k in range(5)]
check('as numbers of states: 5.0e30, sqrt2 n^2 = 3.58(2)e61, measured 3.57(2)e61; levels 3.5, 8.4, 47, 1459, 1.4e6', rnd(nu_ / 1e30, '5.0') and rnd(big / 1e61, '3.58') and rnd(big * S31 / D31 / 1e61, '0.02') and rnd(meas / 1e61, '3.57') and rnd(meas * .3 / 56.9 / 1e61, '0.02') and all(rnd(x, y) for x, y in zip(lv[:4], ('3.5', '8.4', '47', '1459'))) and rnd(lv[4] / 1e6, '1.4'), f'{nu_:.3g} {big:.3g} {meas:.3g}')
r2 = math.sqrt(2) * HBARC * 1e12 / m2; n2 = math.sqrt(2) * nu_; D_ = HL / rate(c1, m2) * math.sqrt(2)
check('region sqrt2/m_2 = 32 micrometers with 7.1e30 states, H = m_2/n_2, third neutrino 1926, D = 1.420(12), 0.504(8), 2/9', rnd(r2 * 1e6, '32') and rnd(n2 / 1e30, '7.1') and abs(m2 * 1e-12 / n2 / KM_ / one - 1) < 1e-3 and abs(rate(c1, m3) - 1926) < 1 and rnd(D_, '1.420') and rnd(D_ * math.hypot(eH / HL, e1 / one), '0.012') and rnd(D_**2 / 4, '0.504') and rnd(D_**2 / 2 * math.hypot(eH / HL, e1 / one), '0.008') and abs((one / lim)**2 - 2 / 9) < 1e-3, f'{r2 * 1e6:.2f} {n2:.3g} {rate(c1, m3):.0f} {D_:.4f} {D_ * math.hypot(eH / HL, e1 / one):.4f} {D_**2 / 4:.4f}')
mW = lambda D: MPL / (2 * math.sqrt(math.pi) / D)**46; Dw = 1.5 * (80.3625 / mW(1.5))**(1 / 46); need2 = m2 * math.sqrt(HL / one)
check('the W requires D = 1.500000(3); the number of states would give 40.1; m_2 = 8.62(2) from the measured rate; 2/9 = 4/9 x 1/2', rnd(mW(1.5), '80.361') and rnd(Dw, '1.500000') and rnd(1.5e6 * .0077 / 80.3625 / 46, '3') and rnd(one / math.sqrt(2), '40.1') and rnd(need2, '8.62') and rnd(need2 * .3 / 56.9 / 2, '0.02') and abs((2 / 3)**2 / 2 - 2 / 9) < 1e-15, f'{mW(1.5):.3f} {Dw:.7f} {1.5e6 * .0077 / 80.3625 / 46:.1f} {one / math.sqrt(2):.2f} {need2:.3f}({need2 * .3 / 56.9 / 2:.3f})')
print('E. Changes of the vacuum')
dV = 125.2**2 * 246.22**2 / 8; Hv = math.sqrt(8 * math.pi * dV / 3) / MPL
check('Higgs field: (104 GeV)^4, rate 2.6e-15 GeV, 1 - lambda = 2 (H/mu)^2 = 1.5e-56, plasma at 100 GeV 30 times as dense', rnd(dV**.25, '104') and rnd(Hv * 1e15, '2.6') and rnd(2 * (Hv / MU)**2 * 1e56, '1.5') and rnd(math.pi**2 / 30 * 106.75 * 100**4 / dV / 10, '3'), f'{dV**.25:.1f} {Hv:.2e} {2 * (Hv / MU)**2:.2e}')
_mb = 1.220890e19 / math.sqrt(8 * math.pi); _m3 = 2.97e16; deep = 3 * MU**2 * _mb**2; at3 = .0022 / 4 * _m3**4
lam_ = brentq(lambda l: (1 - l)**2 + (1 - l) / (2 * l**3) * l**4 - l * l, .3, .9); x_ = (1 - lam_) / (2 * lam_**3)      # frame 1/(mu lambda) as large as the horizon, at the point of rest
check('lower state of rest: a frame fits into the horizon up to x = 1.24, lambda = 0.562, depth (1.18e16 GeV)^4', rnd(x_, '1.24') and rnd(lam_, '0.562') and rnd((x_ * deep)**.25 / 1e16, '1.18'), f'{x_:.4f} {lam_:.4f} {(x_ * deep)**.25:.4g}')
check('depth at M_3 (4.5e15 GeV)^4 with H at least 5e12 GeV', abs(at3**.25 / 1e15 - 4.5) < .06 and rnd(math.sqrt(at3 / 3) / _mb / 1e12, '5'), f'{at3**.25:.3g} {math.sqrt(at3 / 3) / _mb:.2g}')
g_ = math.sqrt(4 * math.pi / 46.79); hh = np.linspace(.9, 6, 2551); G_ = lambda k, m: (k * np.sqrt(k * k + m * m) * (2 * k * k + m * m) - m**4 * np.arcsinh(k / m)) / 32 / math.pi**2      # loops of chapter 12 for h in units of M_3, bare coupling zero, without the term m^2
ways = dict(logarithm=lambda m, O: m**4 * np.log(m * m / O**2) / 64 / math.pi**2, momentum=lambda m, O: G_(O / 2, m) - (O / 2)**4 / 16 / math.pi**2 - m * m * O * O / 64 / math.pi**2,
            four=lambda m, O: (O**4 * np.log1p(m * m / O**2) - O**2 * m * m - m**4 * np.log1p(O**2 / m**2)) / 64 / math.pi**2,
            pair=lambda m, O: G_(np.sqrt(np.maximum(O * O / 4 - m * m, 0)), m) - (O / 2)**4 / 16 / math.pi**2 + m * m * O * O / 64 / math.pi**2)
reach = []
for F_, a_, b_ in itertools.product(ways.values(), (2.7, 2.9, 3.1, 3.3), (.8, 1., 1.2)):
    V_ = 9 * F_(g_ * hh / math.sqrt(2), a_) - 24 * F_(g_ * hh / 2, b_); up = np.nonzero(np.diff(V_) >= 0)[0]; low = np.nonzero(V_ <= -x_ * deep / _m3**4)[0]; reach.append((hh[low[0]] if len(low) else 9., hh[up[0]] if len(up) else 9.))
check('loops: the depth is reached before any state of rest, for four ways and all ends, at 2.4 to 3.2 M_3', all(a < b for a, b in reach) and min(a for a, _ in reach) > 2.35 and max(a for a, _ in reach) < 3.25, f'{min(reach)[0]:.2f} {max(reach)[0]:.2f}')
check('masses at h = M_3: 0.37 and 0.26 M_3', rnd(g_ / math.sqrt(2), '0.37') and rnd(g_ / 2, '0.26'))
check('no number of entries gives a negative Lambda = 12 pi/G n^2', all(12 * math.pi / n**2 > 0 for n in (1, 10, 1e61)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'couplings')); import missing_states as MS      # chapter 12
K_ = 1 / (16 * math.pi**2); g_x = np.linspace(math.log(MS.MR11) + 1e-6, math.log(MS.M3), 700)
def undercut(x):                                                          # one-loop energy between M_WR and M_3 with the scale at h, for lambda_H(M_3) = x: lowest 4V/h^4 and its h, depth and place of the lowest V
    run_ = MS.from_above(quart=x)['lr']; e_ = []
    for s_ in g_x: b_ = run_(s_); A_, B_ = (b_[1]**2 + b_[2]**2) / 4, b_[4]**2 / 2; e_.append(b_[6] + K_ * (9 * A_**2 * (math.log(A_) - 5 / 6) - 24 * B_**2 * (math.log(B_) - 1.5)))
    e_ = np.array(e_); W_ = e_ / 4 * np.exp(4 * g_x); return e_.min(), math.exp(g_x[e_.argmin()]), -W_.min(), math.exp(g_x[W_.argmin()])
edge_ = brentq(lambda x: undercut(x)[0], .0015, .0035, xtol=1e-6); same_ = undercut(edge_)[1]; low_ = {x: undercut(x)[2:] for x in (0.,)}; wide_ = lambda d: math.sqrt(8 * math.pi * d / 3) / MPL
combi = lambda x, **k: (lambda o: o['mh'] - 1.8 * o['mt'])(MS.full(quartic=x, **k)); inv_ = lambda v, **k: brentq(lambda x: combi(x, **k) - v, -.01, .016, xtol=1e-6)
x_m = inv_(-185.55); e_m, e_a = (inv_(-185.05) - inv_(-186.05)) / 2, (inv_(-185.55, alpha_s=.1189) - inv_(-185.55, alpha_s=.1171)) / 2; e_t = math.hypot(.2, .1) * 2 * e_m
check('nothing below ours from lambda_H(M_3) = +0.0021 on, a second state of rest as deep as ours at 5e13 GeV; the one near M_3 collapses after 2e-36 s, 1e108 times the dark energy deeper', abs(edge_ - .0021) < 5e-5 and rnd(same_ / 1e13, '5') and rnd(math.pi / wide_(low_[0.][0]) * HBAR * 1e36, '1') | rnd(math.pi / wide_(low_[0.][0]) * HBAR * 1e36, '2') and rnd(math.log10(low_[0.][0] / rho), '108'), f'{edge_:.5f} {same_:.2e} {low_} {math.pi / wide_(low_[0.][0]) * HBAR:.1e}')
check('measured masses: +0.0014(24), 0.0015, 0.0018 and 0.0007; lambda_H right to 1e-101', rnd(x_m, '0.0014') and rnd(math.sqrt(e_m**2 + e_a**2 + e_t**2), '0.0024') and rnd(e_m, '0.0015') and rnd(e_a, '0.0018') and rnd(e_t, '0.0007') and rnd(math.log10(4 * rho / same_**4), '-101'), f'{x_m:.5f} {e_m:.5f} {e_a:.5f} {e_t:.5f}')
up_ = (m2 * 1e-12)**2 * (MPL / math.sqrt(3) / R0**22)**2 / (8 * math.pi**2); check('vacuum without the mass of the second neutrino: (203 MeV)^4 above ours', rnd(up_**.25 * 1e3, '203'), f'{up_**.25 * 1e3:.1f}')

print('E2. A region with a lower energy, of any shape')
def meet_again(seed, steps=4000):
    """Neighboring free paths from one point, A'' = -K(t) A with a random symmetric K(t) whose trace is 3 or more (unit l): the first time at which det A = 0."""
    r = np.random.default_rng(seed); modes = [((lambda m: m + m.T)(r.normal(size=(3, 3))), r.uniform(0, 6), r.uniform(0, 6)) for _ in range(3)]; size_ = r.choice([0, .3, 1, 3]); extra = r.choice([0, .5, 3])
    def K(t_): m = size_ * sum(q * math.cos(w_ * t_ + p_) for q, w_, p_ in modes); return m - np.eye(3) * np.trace(m) / 3 + np.eye(3) * (1 + extra * math.sin(t_ + seed)**2 / 3)
    f = lambda t_, y: (-y.reshape(3, 3) @ y.reshape(3, 3) - K(t_)).ravel(); e0 = 1e-3           # y = A' A^-1, whose trace goes to minus infinity where det A = 0
    ev = lambda t_, y: y[0] + y[4] + y[8] + 1e5; ev.terminal = True
    return solve_ivp(f, (e0, 4), (np.eye(3) / e0).ravel(), events=ev, rtol=1e-9, atol=1e-9, method='LSODA').t[-1]
again = [meet_again(q) for q in range(60)]; check('paths from one point meet again after pi l at the latest, for 60 random curvatures with the trace 3/l^2 or more', max(again) < math.pi + 1e-5 and min(again) < 2, f'{min(again):.2f} to {max(again):.4f}')
def kasner(sh, kin):
    """Flat sections that expand differently in three directions, energy density -1 (unit l), shear and field: time from the first to the last moment."""
    def f(t_, y): v_, dv = y; return [dv, -9 * v_]                          # v = volume: v'' = -9 v for any shear and any free field
    return solve_ivp(f, (0, 3), [1e-9, sh + kin], events=[lambda t_, y: y[0]], rtol=1e-10).t_events[0][0]
check('  a region that expands differently in three directions ends after pi l/3', abs(kasner(1, .5) - math.pi / 3) < 1e-4, f'{kasner(1, .5):.4f}')
def shell(M_): o_ = solve_ivp(lambda t_, y: [y[1], -M_ / y[0]**2 - y[0]], (0, 4), [1e-2, math.sqrt(max(2 * M_ / 1e-2, 0) + 1)], events=(lambda t_, y: y[0] - 1e-2), rtol=1e-9, atol=1e-12); return o_.t_events[0][-1]
check('  shells of dust with different masses, a region that is not homogeneous: each ends before pi l, the lighter the later', all(shell(a_) < math.pi for a_ in (.01, .1, 1)) and shell(.01) > shell(.1) > shell(1), ', '.join(f'{shell(a_):.2f}' for a_ in (.01, .1, 1)))
late = [x0_ - math.sqrt(x0_**2 - 1) for x0_ in (1.0001, 2, 10, 1e3)]; check('  an observer whom the edge x^2 = b^2 + t^2 has passed cannot reach it after b = sigma/Delta rho', max(late) <= 1 and late[-1] < 1e-3)
print('F. Matter')
src = open(__file__.replace('18_dark_energy', '19_balance') if '18_dark_energy' in __file__ else '../19_balance/chapter_check.py').read(); exec(src[src.index('from scipy.optimize import minimize'):src.index('fits = [min')])      # chi2: DESI DR2 and the acoustic scale
grid = np.concatenate([np.linspace(0, 3, 601), np.geomspace(3, 1100, 2001)[1:]]); best = lambda al: min(minimize(chi2, p0, args=((grid, (1 + grid)**(3 * al)),), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-4)).fun for p0 in ((.143, .68), (.14, .62)))
al_ = (-.08, -.04, 0, .04, .08); c_ = [best(a) for a in al_]; q_ = np.polyfit(al_, c_, 2); a0, sa = -q_[1] / 2 / q_[0], q_[0]**-.5
check('density^alpha: alpha = -0.040 +- 0.035, alpha = 1/3 worse by 160', abs(a0 + .04) < .006 and abs(sa - .035) < .003 and abs(best(1 / 3) - c_[2] - 160) < 8, f'{a0:.3f} +- {sa:.3f}')
def clumps(k, al):
    def f(N, u): a = math.exp(N); m_ = Om * a**-3; E2 = m_ + 1 - Om; return [u[1], -(2 - 1.5 * m_ / E2) * u[1] + (1.5 * m_ / E2 - al * (al - 1) * (1 - Om) / m_ * (k * 2997.92)**2 / (a * a * E2)) * u[0]]
    return solve_ivp(f, (math.log(1e-3), 0), (1e-3, 1e-3), rtol=1e-8, atol=1e-12, method='LSODA').y[0, -1]
ten = [abs(clumps(1 / l, -al) / clumps(1 / l, 0) - 1) for l, al in ((5, 1.75e-6), (20, 2.8e-5), (100, 7e-4))]; check('clumps of 5, 20, 100 Mpc/h: 10% for alpha = 2e-6, 3e-5, 7e-4', all(abs(x - .1) < .005 for x in ten), ' '.join(f'{x:.3f}' for x in ten))
grow = solve_ivp(lambda N, u: [1 - math.exp(u[0]) * math.sqrt(Om / (Om + (1 - Om) * math.exp(3 * N)))], (-7, 0), (0,), rtol=1e-9, method='LSODA').y[0, -1]; need_ = 2 * (1 - math.exp(grow) * math.sqrt(Om)) * H0 * 1.02271e-12; check('masses that grow: G m^2 by 5e-11 per year, 100 times the error', rnd(need_ * 1e11, '5') and need_ > 100 * 3.8e-13, f'{need_:.2g}')
def pay(z):
    def f(p): om = p[0] / p[1]**2; o_ = 4.18e-5 / p[1]**2; L_ = (1 - om - o_) / (1 - (1 + z)**-3); t_ = np.where(grid < z, L_ - L_ / (1 + z)**3 * (1 + grid)**3, 0) / (1 - om - o_); return chi2(p, (grid, t_)), 100 * L_ / om / (1 + z)**3
    o = minimize(lambda p: f(p)[0], (.143, .69), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-4)); return o.fun - c_[2], f(o.x)[1]
p3, p2, p14 = pay(3), pay(2), pay(14.2); check('payment: 3.8% at 3, 0.07% at 14, allowed before 3 and not at 2', rnd(p3[1], '3.8') and rnd(p14[1], '0.07') and p3[0] < 1 and abs(p14[0]) < 2 and p2[0] > 9, f'{p3} {p2} {p14}')
nnu = 112 * 13.8**3 * (HBARC * 100)**3; meet = nnu * 1.1663788e-5**2 * ((m2 * 1e-12)**2 + (3.15 * .16765e-12 * 13.8)**2) / (2 * math.pi) / (HG / math.sqrt(1 - Om) * math.sqrt(Om * 13.8**3 + 1 - Om)); check('two relic neutrinos meet with 1e-28', 3e-29 < meet < 3e-28, f'{meet:.1e}')
print("G. Einstein's equation at the size of the horizon, and the force of a vacuum energy")
pull = lambda C: 16 * math.pi * C / (3 * MU * MPL**2)                     # rate of empty space if a vacuum energy C acted on lambda
check('force of the Higgs field 21 km/s/Mpc; 1e41 GeV^4 gives 1e32 times the measured rate', rnd(pull(dV) / KMSMPC, '21') and abs(math.log10(pull(1e41) / HG) - 32) < .6, f'{pull(dV) / KMSMPC:.1f}, {pull(1e41) / HG:.1e}')
last = lambda S: 4 * math.pi * S / (3 * lev[4] * MPL**2) / KMSMPC; n2 = 1.5 * R0**4; free_ = 1 / (math.pi * n2**2); dW = 80.3625 * (math.exp(-1.5 * 8 * free_) - 1)          # mu = 1/R_4 after inflation; the energy 107.8 GeV and its power 11.49 of lambda
check('last spins, if frames of the couples alone set the last level: 67 km/s/Mpc; the W 0.14 GeV lighter, 18 errors, by 0.015% unpaired at level 2', rnd(last(11.49 * 107.83**4), '67') and rnd(-dW, '0.14') and rnd(-dW / .0077, '18') and rnd(100 * free_, '0.015'), f'{last(11.49 * 107.83**4):.1f} {dW:.4f} {free_:.2e}')
n5_ = lev[5]**3 / (2 * math.pi**2); own_ = lambda x, a=9 / 16: math.sqrt(a / math.pi) * x * x / MPL; sect_ = {a: math.sqrt(HG / own_(1, a)) for a in (9 / 16, 3 / 16)}; tEW = math.sqrt(90 / (32 * math.pi**3 * 106.75)) * MPL / 160**2          # one open spin in a section 1/x, its own clock (ch. 8)
meet_ = [lev[5]**-1 * .075 * K / 29.5**2 * (2 * math.sqrt(math.pi) * MPL / lev[5]) * own_(lev[5]) / 3 * tEW for K in (4.5, 8)]          # sections R_1 = v t of the meetings (ch. 11, Eqs. meet and section) at 160 GeV
check('meetings of the last spins until 160 GeV: sections of 1 mum at most, more than 700 times the measured rate', rnd(1.97327e-10 * meet_[1], '1') and meet_[0] < meet_[1] and 700 < own_(1 / meet_[1], 3 / 16) / HG < 740, f'{[1.97327e-10 * x for x in meet_]} {[own_(1 / x, 3 / 16) / HG for x in meet_]}')
check('open last spins: one for 3e30 pairs, alone in its section 3.6e-5 GeV; the measured rate at 33 and 25 mum, 1e-56 of them, 1 to 3 million in a cm^3; one spin left 4e-62', rnd(lev[4] * MPL**2 / n5_ / 1e30, '3') and rnd(own_(lev[5]) * 1e5, '3.6') and rnd(1.97327e-10 / sect_[9 / 16], '33') and rnd(1.97327e-10 / sect_[3 / 16], '25') and rnd((sect_[3 / 16] / lev[5])**3 * 1e56, '1') and [round((x / 1.97327e-14)**3 / (2 * math.pi**2) / 1e6) for x in sect_.values()] == [1, 3] and rnd(own_(HG) / HG * 1e62, '4'), f'{own_(lev[5]):.3e} {[1.97327e-10 / x for x in sect_.values()]} {[(x / lev[5])**3 for x in sect_.values()]} {own_(HG) / HG:.1e}')
fr_ = lev[5]**3 / (2 * math.pi**2) / MPL**2; gst_ = lambda T: float(np.interp(math.log(T), np.log([1, 3, 10, 40, 80, 160]), [72, 79, 86, 90, 100, 106.75])); T_ = brentq(lambda T: math.sqrt(8 * math.pi**3 * gst_(T) / 90) * T * T / MPL - fr_, 1, 20)          # Prop. rest: frames of the last B spins
check('a rest of the last spins: frames of 17 m, inside the horizon from 3 GeV on, 3e-8 s; 1e25 times denser than one in (3.5 fm)^3', rnd(1.97327e-16 / fr_, '17') and rnd(T_, '3') and rnd(HBAR / (2 * fr_) * 1e8, '3') and rnd(math.log10(fr_ / HG), '25') and rnd((HG * MPL**2)**(-1 / 3) * .197327, '3.5'), f'{1.97327e-16 / fr_:.1f} m {T_:.2f} GeV {HBAR / (2 * fr_):.1e} s {fr_ / HG:.1e} {(HG * MPL**2)**(-1 / 3) * .197327:.2f} fm')
check('  if it stayed, the largest energy after 16 Myr at most', rnd(2 / 3 * HBAR / (own_(1 / meet_[1], 3 / 16)) / 3.156e13, '16'), f'{2 / 3 * HBAR / own_(1 / meet_[1], 3 / 16) / 3.156e13:.1f}')
check('  rate of the next level over the frequency of the spins that are left: 3 pi n/4 at every level', all(abs(1.5 / (n_ * r_) * 2 * math.pi**2 * r_**3 * MPL**2 / (.75 * math.pi * n_) - 1) < 1e-9 for r_, n_ in ((1 / lev[k], 2 * math.sqrt(math.pi) * MPL / lev[k]) for k in range(1, 6))))
check('  p = 2 d/(d + 1) and d/2 agree for d = 3 alone', [d for d in range(1, 99) if 4 * d == d * (d + 1)] == [3])
check('  volume since the dark energy is larger than matter: 2.3; masses in the voids to 1e-5 for 1000 km/s', rnd((1 - Om) / Om, '2.3') and .5 * (1000 / 299792.458)**2 < 1e-5, f'{(1 - Om) / Om:.3f}')
x_ = 1e-4; V_ = lambda l, c: 3 * (1 - l)**2 + c * l**4; ls = np.linspace(.999, 1.001, 200001); check('point of rest 16 pi G C/3 mu^2 = 2C/3 mu^2 Mbar^2, and mu/2H between the two effects', abs(1 - ls[np.argmin(V_(ls, 1.5 * x_))] - x_) < 5e-8 and abs(2 * (Hv / MU)**2 * MU / Hv / (2 * Hv / MU) - 1) < 1e-12 and abs(pull(dV) / MU / (2 * (Hv / MU)**2) - 1) < 1e-9)
r_ = math.pi**2 / 30 * 106.75 * 4.7e9**4; wave = 4 * HG / MPL / math.sqrt(math.pi); check('corrections 5e-112, loss 1.5e-87, period 1.4e-37 s', rnd((HG / MU)**2 / math.pi * 1e112, '5') | rnd((HG / MU)**2 / math.pi * 1e112, '6') and rnd(rho / r_ * 1e87, '1.5') and rnd(2 * math.pi / MU * HBAR * 1e37, '1.4'), f'{(HG / MU)**2 / math.pi:.2e} {rho / r_:.2e}')
mass_ref = 8.60e-12
phase_time = HBAR / mass_ref
index_dim = math.sqrt(8 * math.pi) * MPL / mass_ref
exchange_time = HBAR * R0 * MPL / mass_ref**2
horizon_time = index_dim * phase_time
check('phase time, exchange time and vacuum horizon time',
      rnd(phase_time * 1e14, '7.65') and rnd(exchange_time / 3.15576e16, '8')
      and rnd(horizon_time / 3.15576e16, '17') and abs(horizon_time/exchange_time - 3/math.sqrt(2)) < 1e-12,
      f'{phase_time:.5g} s, {exchange_time/3.15576e16:.4g} Gyr, {horizon_time/3.15576e16:.4g} Gyr')
check('waves 2e-61, fluctuation 4e-62', rnd(wave * 1e61, '2') and rnd(4 * math.pi * HG**4 / MPL**2 / (4 * math.pi / 3 * wave) / (3 * HG**2) * 1e62, '4'), f'{wave:.2e}')
t = ' '.join(open(__file__.replace('chapter_check.py', 'chapter.tex')).read().split()); need = ('1.500000(3)', '1.01(2)', '\\nu=0.72', 'm_2d\\,K_1(m_2d)', '8\\pi/m_2^2', '1.420(12)', '8.62(2)$~meV', '0.504(8)', '4.2\\times10^{122}', '1.0\\times10^{178}', '56.7(3)', '57.1(5)', '56.9(3)', '120 and 117 km/s/Mpc', '1154 times', '3.57(2)\\times10^{61}', '4\\times10^{-56}', '3.6\\times10^{-5}', '4.5\\times10^{-29}', '7\\times10^{-77}', '1.2\\times10^{-42}', '37 orders of magnitude', '15.9 K', '5.1\\times10^{-14}', '55.7'); miss = [x for x in need if x not in t]; check('the numbers are in the text', not miss, str(miss) if miss else '')
print(f'{n_ok[1]} of {sum(n_ok)} checks hold'); assert not n_ok[0]
