"""Checks of chapter 16: python3 chapter_check.py. Recalculates the numbers of the text with matter.py and looks for each of them in chapter.tex. About three minutes."""
import math, os, re, sys
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import kn
import matter as m
import first_quanta as fq

HERE = os.path.dirname(os.path.abspath(__file__)); TEX = re.sub(r'\s+', ' ', open(os.path.join(HERE, 'chapter.tex')).read()); good, bad = 0, []


def check(name, ok, note=''):
    global good
    good += bool(ok); print(('ok   ' if ok else 'FAIL ') + name + (f'   {note}' if str(note) else ''))
    if not ok: bad.append(name)


def text(name, value, printed, where=None, digits=None):
    """value rounded as printed, and the phrase is in the text"""
    d = len(printed.split('.')[1]) if '.' in printed else 0; r = float(f'{value:.{d}f}')
    check(name, r == float(printed) and (where or printed) in TEX, f'{value:.5g} -> {printed}')


M, x0 = m.MU0, None
# ---- results used and reheating
text('decay rate', m.GAMMA, '31.2', '=31.2\\ {\\rm GeV}'); text('inflaton mass', m.MU / 1e13, '2.96'); text('M_N', M / 1e10, '4.27'); text('M_WR', math.sqrt(math.e) * M / 1e10, '7.05'); text('M_3', m.M3 / 1e16, '2.97')
text('T at H = Gamma for radiation', (90 / (m.PI**2 * m.GSTAR))**.25 * math.sqrt(m.GAMMA * m.MBAR) / 1e9, '4.7', '4.7\\times10^9$~GeV, the value given in chapter \\ch{inflation}')
N, t, a, T = m.history(); i = int(np.argmax(T)); s = (a * T)**3 / (a[-1] * T[-1])**3; frac = lambda q: np.interp(-math.log(q), -np.log(T[i:]), s[i:])
text('entropy at 4.15e9 GeV', 100 * frac(4.154e9), '19', 'At $T=4.2\\times10^9$~GeV, 19\\% of the final entropy is present'); early = (T[i:] > 2e10) & (T[i:] < 8e10); slope = np.polyfit(np.log(m.HISTORY['H'][i:][early]), np.log(T[i:][early]), 1)[0]; check('T goes as H^(1/4)', abs(slope - .25) < .002, f'{slope:.4f}')
split = lambda q: .034**2 * q * math.sqrt(q / (m.MU / 2)); text('rate of the splitting', split(4.5e9) / 1e4, '9', '$9\\times10^4$~GeV at'); check('a thousand times the expansion rate', 900 < split(4.5e9) / m.expansion(4.5e9) < 1500, f'{split(4.5e9) / m.expansion(4.5e9):.0f}')
text('highest temperature in equilibrium', brentq(lambda q: math.log(split(q) / m.expansion(q)), 2e10, 1.5e11) / 1e10, '8', '$8\\times10^{10}$~GeV, which'); text('energy of the products', m.MU / 2e13, '1.5', '$\\frac12\\mu=1.5\\times10^{13}$')
depth = .5 * math.e**2 * m.CP; text('energy of the condensate', depth**.25 * M / 1e10, '2.05'); check('it is the minimum of the potential of chapter 11', abs(m.potential(math.exp(.5)) + depth) < 1e-9); text('per mu_0^4', depth, '0.0526')
gas = lambda g, mass, T, sg: g * T**4 / (2 * m.PI**2) * quad(lambda x: -sg * x * x * math.log(1 - sg * math.exp(-math.sqrt(x * x + (mass / T)**2))), 0, 40)[0]; heavy = lambda T: gas(6, 1., T, -1) + gas(9, math.sqrt(math.e), T, 1); light = lambda T: 11.25 * m.PI**2 / 90 * T**4
tc = brentq(lambda T: light(T) - heavy(T) - depth, .4, .9); text('temperature of the condensation', tc * M / 1e10, '2.3', '$2.3\\times10^{10}$~GeV'); text('over mu_0', tc, '0.53'); text('massive particles in the condensed state', 100 * heavy(tc) / light(tc), '45', '45\\%'); text('pressure', 11.25 * m.PI**2 / 90, '1.23'); text('expansion rate then', m.expansion(tc * M) / 1e4, '4', 'at the rate of about $4\\times10^4$~GeV')
# ---- heavy neutrinos
d = m.amount(full=True); x, tot = d['x'], d['families'].sum(1); k = int(np.argmax(tot)); lo, half, hi = np.interp(np.array([.1, .5, .9]) * tot[-1], tot[:k], x[:k]); f = lambda q, z: np.interp(z, x, q)
text('width 2', d['widths'][1] * M / 1e4, '2.6'); text('width 3', d['widths'][2] * M / 1e5, '1.5', '$1.5\\times10^5$~GeV'); check('third width zero', abs(d['widths'][0]) < 1e-15); text('mean rate of the W', f(d['W'], half) * M / 1e5, '5.8'); text('expansion rate', m.expansion(M / half), '53', 'rate is 53~GeV')
check('relative excess 1e-3', .7e-3 < half * m.expansion(M / half) / (f(d['W'], half) * M) < 1.5e-3, f"{half * m.expansion(M / half) / (f(d['W'], half) * M):.2e}")
text('J, light field', m.loops('h')[0], '1.18'); text('J, lepton', m.loops('l')[0], '0.61'); text('Lambda', m.LOG, '13.5', '$\\Lambda=13.5$'); y = np.array([m.YE, m.YMU, m.YTAU]); S = m.U_L @ np.diag(y) @ m.U_L.conj().T; one = np.ones((3, 3)) / 3
check('Re S^2', abs((S @ S).real - .5 * (m.YTAU**2 + m.YMU**2) * (np.eye(3) - one)).max() < 1e-10); e = np.linalg.eigvalsh(d['D']) * 1e6
for v, p in zip(e, ('-3.4', '-2.3', '5.7')): text('eigenvalue of D', v, p, p.replace('-', '$-') if p[0] == '-' else p)
text('smallest difference', (e[1] - e[0]) * 1e-6 * M / 1e5, '0.5', 'lie between $0.5\\times10^5$ and'); text('largest difference', (e[2] - e[0]) * 1e-6 * M / 1e5, '3.9'); r = m.TABLES[(m.GR2, m.RATIO2)]; text('rate at rest', r.at(np.array([half]), np.array([.05])).sum() * M / 1e5, '3', '\\Gamma_W\\approx3\\times10^5')
four = open(os.path.join(HERE, '..', '14_quarks', 'chapter.tex')).read(); check('number of the proposition of chapter 14', re.findall(r'\\begin\{proposition\}\s*\\label\{([^}]*)\}', four).index('prop:sign') + 1 == 11 and 'm_b/m_s=55.0' in four and '$m_b/m_s$ & 54.10 & 54.07(12)' in four)
# ---- theorem and signs
B = d['families'][-1].sum(); ye, ym, yt = y
check('(a) equal couplings: nothing', abs(m.amount(y=(ye, yt, yt))) < 1e-8); check('(b) interchanged: opposite', abs(m.amount(y=(ye, yt, ym)) + B) < 1e-8); check('(c) one element zero: nothing', abs(m.amount(A=m.dirac(0.))) < 1e-8 and abs(m.amount(A=m.dirac(m.PI / 2))) < 1e-8); check('(d) only the own matrix: nothing', abs(m.amount(shared=0.)) < 1e-8)
U = m.U_L.conj().T @ np.array(m.neutrinos()).T; text('product of the elements', np.abs(U[0]).prod(), '0.068'); Jl = (U[0, 1] * U[1, 2] * np.conj(U[0, 2] * U[1, 1])).imag; check('sqrt6/36, twice the Jarlskog invariant, delta = 270', abs(np.abs(U[0]).prod() - math.sqrt(6) / 36) < 1e-12 and abs(-2 * Jl - math.sqrt(6) / 36) < 1e-12)
xy = np.array([1, -1, 0]) / math.sqrt(2), np.array([1, 1, -2]) / math.sqrt(6); check('the states of chapter 14 are the muon and the tau here', abs(abs(m.U_L[:, 1].conj() @ (xy[0] + 1j * xy[1])) / math.sqrt(2) - 1) < 1e-12)
Yd = np.array([[.00146, .00303, .00303], [.00303, .01858, .03715j], [.00303, -.03715j, .861]]); Yu = np.array([[.00073, -.00822, -.00822], [-.00822, .20199, -.101j], [-.00822, .101j, 60.3]]); V = np.linalg.eigh(Yu)[1].conj().T @ np.linalg.eigh(Yd)[1]
swapped = lambda: (np.array([[.00146, .00302, .00302], [.00302, math.e**0 / 6 * 4 / 9, -2j / 54], [.00302, 2j / 54, .787 + 1 / 54]]), np.array([[.00073, -.0082, -.0082], [-.0082, math.e / 54, 2j * math.e / 54], [-.0082, -2j * math.e / 54, 60.5]]))
gam = lambda D_, U_: (lambda V: math.degrees(np.angle(-V[0, 0] * np.conj(V[0, 2]) / (V[1, 0] * np.conj(V[1, 2])))))(np.linalg.eigh(U_)[1].conj().T @ np.linalg.eigh(D_)[1])
text('gamma of the quarks', math.degrees(np.angle(-V[0, 0] * np.conj(V[0, 2]) / (V[1, 0] * np.conj(V[1, 2])))), '63', 'is $+63^\\circ$ in this vacuum'); check('matter for delta = 270 and gamma > 0', B > 0)
# ---- amount
L = m.amount(line='l'); text('amount', B, '0.72', '0.72\\ \\text{of'); text('amount, lepton', L, '0.84', '0.84\\ \\text{of'); text('n_B/s', B * m.YB * 1e11, '6.3'); text('n_B/s, lepton', L * m.YB * 1e11, '7.4')
for v, p in zip(d['families'][-1], ('-0.09', '10.60', '-9.78')): text('families', v, p)
text('part that remains', 100 * B / d['families'][-1][1], '7', '7\\% of the contribution of the muon'); text('T, 10%', M / lo / 1e9, '5.1', 'falls from 5.1 to'); text('T, 90%', M / hi / 1e9, '3.5', '$3.5\\times10^9$'); text('T, half', M / half / 1e9, '4.2', 'half of it by $4.2\\times10^9$'); check('0.38 of the lifetime', abs(f(d['t'], half) - .38) < .006 and 'first 0.38 of the lifetime' in TEX, f"{f(d['t'], half):.3f}"); text('dilution', 1 / f(d['thinned'], half), '5.2')
text('10 GeV', m.amount(10.), '0.05', 'would be 0.05 and 3 to 4'); check('100 GeV', 3 < m.amount(100.) < m.amount(100., line='l') < 4)
need = [brentq(lambda q: m.amount(line=l, ratio2=m.RATIO2 * q * q) - 1, .97, 1.08, xtol=1e-4) for l in 'lh']; M0 = m.MU0
for fac, p in ((1.1, '-33'), (.9, '45')):
    m.MU0 = M0 * fac; m.HISTORY.clear(); text('both masses by 10%', pc_ := 100 * (m.amount(log=m.LOG - math.log(fac)) / B - 1), p, '$-33\\%$, $+45\\%$')
s15 = math.sqrt(1.5); m.MU0 = M0 * s15; m.HISTORY.clear(); hv = [m.amount(line=l, log=m.LOG - math.log(s15)) for l in 'hl']; check('both masses by sqrt(3/2)', [round(x, 2) for x in hv] == [.29, .34])
m.MU0 = M0; m.HISTORY.clear(); eq = [m.amount(log=1., line=l) for l in 'hl']; check('masses equal at M_N', [round(x, 2) for x in eq] == [-.01, .04])
turn = brentq(lambda q: m.amount(ratio2=q * q), 1.9, 2.5, xtol=1e-3); text('ratio at which the sign changes', turn, '2.2', 'larger than $2.2\\,\\MN$')
pc = lambda **q: 100 * (m.amount(**q) / B - 1)
for n, v, p in (('W + 1%', pc(ratio2=m.RATIO2 * 1.01**2), '12'), ('W - 1%', pc(ratio2=m.RATIO2 * .99**2), '-11'), ('lepton momentum', 100 * (L / B - 1), '17'), ('Lambda + 1', pc(log=m.LOG + 1), '3'), ('Lambda - 1', pc(log=m.LOG - 1), '-4'), ('no plasma', pc(bath=False), '-4'), ('lepton rates + 20%', pc(lepton=1.2), '-3'), ('lepton rates - 20%', pc(lepton=.8), '3'), ('W rates + 3%', pc(w=1.03), '-3'), ('mu + 1%', pc(rate=m.GAMMA * 1.01**3), '6'), ('light masses + 2%', pc(A=m.dirac(scale=1.02)), '1')):
    text(n, v, p, '$' + ('+' if p[0] != '-' else '') + p + '\\%$')
G2, B2 = m.GR2, 1.5 * .481**2; s2 = B2 / (G2 + B2); sumf = sum(n * (G2 + B2) * (q - s2 * h)**2 for q, h, n in ((-.5, -1, 3), (.5, 2 / 3, 9), (-.5, -1 / 3, 9), (0, -.5, 6), (0, 1 / 6, 18))); z = [r.two(1.7 / math.sqrt(q), 1 / q, 'z', ((G2 + B2) / 4 * sumf, m.RATIO2))[0] / r.at(np.array([float(q)]), np.array([1.7])).sum() for q in (8, 10, 12)]
check('exchange of momentum by the neutral boson below 1% of the W, and its effect below 1%', max(z) < .01 and abs(pc(mix=.01)) < 1 and abs(pc(mix=0.)) < 1, [f'{q:.4f}' for q in z])
# ---- walls
sig = m.tension(); text('tension', sig, '2.8', '2.8\\,\\mu_0^3'); text('tension in GeV^3', sig * M**3 / 1e32, '2.2'); check('normalization of a triplet', round(sig / math.sqrt(2), 1) == 2.0); S3 = sig * M**3
rad = lambda q: m.PI**2 / 30 * m.GSTAR * q**4; text('walls dominate', brentq(lambda q: S3 * math.sqrt(rad(q) / 3) / m.MBAR - rad(q), 1e4, 1e9) / 1e6, '3', 'below $T=3\\times10^6$~GeV'); text('with a tenth of the tension', brentq(lambda q: .1 * S3 * math.sqrt(rad(q) / 3) / m.MBAR - rad(q), 1e4, 1e9) / 1e5, '9', 'below $9\\times10^5$~GeV')
# Two radial fields with equal gradient coefficients and zero bias.
zeta = 1.40
coefficient = 8*zeta**2/3
def combined(t):
    return math.e**2/2 + coefficient*t**4*(math.log(zeta*t*t) - 1.5)
def big(t):
    return math.e**2/2 + t**4*(math.log(t*t) - 1.5)
def small(t):
    return t**4*(math.log(t*t) - 1.5 - coefficient*(math.log(zeta*t*t) - 1.5))
crossing = brentq(combined, .1, math.sqrt(math.e/zeta))
def wall(d):
    return 4*math.sqrt(18/(64*math.pi**2*m.GR2))*(
        quad(lambda x: math.sqrt(big(x)), d, math.sqrt(math.e))[0] +
        quad(lambda y: math.sqrt(small(y)), 0, d)[0])
stationary = wall(crossing)
check('axis path and stationary crossing', abs(wall(0) - sig) < 1.e-6 and
      min(wall(crossing + h) for h in (-.001, .001)) > stationary)
text('first crossing', crossing, '.821', 'd=0.821')
text('overlapping wall', stationary, '1.66', r'1.66\,\mu_0^3')
text('overlapping wall in GeV cubed', stationary*M**3 / 1e32, '1.30', r'1.30\times10^{32}')
text('onset of wall domination', brentq(lambda t: stationary*M**3*math.sqrt(rad(t)/3) /
      m.MBAR - rad(t), 1e4, 1e9) / 1e6, '2.28', r'2.28\times10^6')
# Vary the tension in the area evolution as well as in the force.
# The same formation scale and separation enter both wall profiles.
with patch.object(m, 'tension', return_value=stationary):
    pressures = [m.walls(form, 4.2e9, size) / 1e36
                 for form in (8.8e9, 1.2e10) for size in (1e-4, 1e-3, 1e-2)]
check('finite initial wall separation', r's_i=(L_i/\pi)^2' in TEX and
      r's=s_i+\int_{t_i}^t' in TEX and r'\int_{s_i}^s' in TEX)
check('overlapping wall pressure in units of 10^36 GeV^4',
      round(min(pressures), 2) == .89 and round(max(pressures), 1) == 10.3 and
      r'(0.89\text{ to }10.3)\times10^{36}' in TEX, str((min(pressures), max(pressures))))
dv = S3 * m.expansion(M / half); text('difference of energy', dv / 1e34, '1.2', '1.2\\times10^{34}'); text('over the condensate', dv / (depth * M**4) * 1e8, '7', '$7\\times10^{-8}$')
push = [m.walls(f_, 4.2e9, z) for f_ in (8.8e9, 1.2e10) for z in (1e-4, 1e-3, 1e-2)]; text('push on the walls, least', min(push) / 1e36, '1', '(1\\text{ to }11)\\times10^{36}'); check('push on the walls, most, and over the condensate', 10 < max(push) / 1e36 < 11.5 and round(min(push) / depth / M**4 * 1e5, 1) == .6 and round(max(push) / depth / M**4 * 1e5) in (6,) and 'or 0.6 to $6\\times10^{-5}$' in TEX, f'{max(push):.2e} {min(push) / depth / M**4:.1e} {max(push) / depth / M**4:.1e}')
import itertools as it_
def free_pairs(K, r=np.random.default_rng(3)):          # K pairs with one rotation, axes A1..AK B1..BK
    q = r.normal(size=4); q /= np.linalg.norm(q); g = np.array([[q[2] - 1j * q[3], q[0] + 1j * q[1]], [-q[0] + 1j * q[1], q[2] + 1j * q[3]]]); v = np.array(1. + 0j)
    for _ in range(K): v = np.multiply.outer(v, g)
    return v.transpose([2 * i for i in range(K)] + [2 * i + 1 for i in range(K)])
v_ = free_pairs(4); check('on pairs with one rotation a permutation of the A spins is the inverse one of the B spins', all(np.allclose(v_.transpose([*p, 4, 5, 6, 7]), v_.transpose([0, 1, 2, 3, *(4 + np.argsort(p))])) for p in it_.permutations(range(4))) and '$\\Pi_A=\\Pi_B^{-1}$' in TEX)
sys.path.insert(0, os.path.join(HERE, '..', '14_quarks')); import running as qr
def theta(kind, e):
    """strong CP phase of the matrices of chapter 14 if the vacuum tells the two chiralities the parts 1 + e and 1 - e"""
    ye, ym, yt = np.array([2.81018e-6, 5.92004e-4, 1.005627e-2]) * 1.19098 * qr.SITE; k = -1 / 3; total = 0; pr = lambda a_, b_: np.outer(a_, b_.conj())
    for (sign, heavy, tie, light), plain in zip(((-1, 5 / 9 * yt, 1, math.e**2 / 2 * ye), (1, .51406, math.e, math.e**2 / 4 * ye)), qr.texture(ye, ym, yt, .51406)):
        def end(z): v = math.pi / 4 + z * e * (kind == 'end'); r_ = math.cos(v) * qr.c + sign * math.sin(v) * qr.o; f_ = math.pi / 4 + z * e * (kind == 'half'); return math.cos(f_) * r_ - 1j * k * math.sin(f_) * (qr.P @ r_)
        def way(z): v = qr.c - 1j * (1 + z * e * (kind == 'order')) * qr.o; return v / np.linalg.norm(v)
        r0 = (qr.c + sign * qr.o) / math.sqrt(2); p0 = (r0 - 1j * k * (qr.P @ r0)) / math.sqrt(2); unit = 2 / 3 * (ye + ym + yt) * qr.BARE
        total += np.angle(np.linalg.det(plain + heavy * (pr(way(1), way(-1)) - pr(qr.minus, qr.minus)) + tie * unit * (1 + k) / 4 * (pr(end(1), end(-1)) - pr(p0, p0))))
    return abs(total) / e
slope = [theta(z, 1e-4) for z in ('half', 'order', 'end')]; [text('strong CP phase, ' + n_, v, p, w_) for n_, v, p, w_ in zip(('half exchange', 'cyclic order', 'end'), slope, ('0.08', '2.3', '4.6'), ('$0.08\\,e$', '$2.3\\,e$', '$4.6\\,e$'))]
check('limits on e from the neutron', [f'{1.8e-26 / 2.4e-16 / v:.0e}' for v in slope] == ['9e-10', '3e-11', '2e-11'] and 'e<9\\times10^{-10}$, $3\\times10^{-11}$ or $2\\times10^{-11}' in TEX); check('leptons: the fourth power of the couplings', 2e-3 * max((m.Y0 * m.EIGEN[1])**4, (m.Y0 * m.EIGEN[1] * m.YTAU)**2) < 1e-10)
_r = 27 / (128 * m.PI**2); _t = 3 * math.sqrt(3) / (4 * m.PI * math.sqrt(1 + math.e)); check('pairing begins where the plasma loses what the exchanges release: 9.2e9 GeV, 1.1e3 GeV', abs((1 + math.e) / 8 * _t**2 - _r) < 1e-15 and round(_t * M / 1e9, 1) == 9.2 and round(m.expansion(_t * M) / 1e3, 1) == 1.1 and '9.2\\times10^9$~GeV' in TEX)
Tc = tc * M; ratio = Tc / (2.7255 * 8.617333e-14) * (m.GSTAR / 3.909 / frac(Tc))**(1 / 3); vols = (4.40e26 / 1.97327e-16 / ratio * m.expansion(Tc))**3; check('about 1e66 horizons', 65.5 < math.log10(vols) < 66.5 and '10^{66}' in TEX, f'{vols:.1e}')
# ---- the derivation of the splitting, a separate program, the light field
check('matter for all rates from 8 to 500 GeV', all(m.amount(float(g), line=l) > 0 for g in (8, 15, 80, 200, 500) for l in 'hl')); I = [m.amount(interfere=True, line=l) for l in 'hl']; check('interference', [round(x, 2) for x in I] == [.45, .53])
SEPARATE = dict(whole=.4241612931502168, heat=.3754637476421667, walls=np.array([.33906707, .29150622, .273597, .28873977, .33402213, .31540419]))          # a separate program, for the rate 27.86 GeV
# ---- the first quanta
X = fq.Extra(); T1, TL = m.amount(extra=X), m.amount(line='l', extra=X); text('with the first quanta', T1, '0.79', '0.79\\ \\text{of'); text('the same, lepton', TL, '0.93', '0.93\\ \\text{of'); text('n_B/s', T1 * m.YB * 1e11, '6.9', '6.9\\times10^{-11},&0.79'); text('n_B/s, lepton', TL * m.YB * 1e11, '8.1', '8.1\\times10^{-11},&0.93')
check('increase by 9.7%', all(abs(100 * (a / b - 1) - 9.7) < .2 for a, b in ((T1, B), (TL, L))) and 'increase the amount by 9.7\\%' in TEX, f'{100 * (T1 / B - 1):.1f} {100 * (TL / L - 1):.1f}'); text('neutrinos per inflaton', fq.made(4e9).sum(), '0.10', 'one inflaton makes 0.10 heavy'); text('energy over the temperature', m.MU / 2 / 4.2e9 / 100, '35', '3500 times'); text('share of the W decays', 100 * 3 * fq.SHARE / fq.WAYS, '13', 'in 13\\% of all cases')
def varied(**k):
    old = {n: getattr(fq, n) for n in k}; [setattr(fq, n, v) for n, v in k.items()]; Y = fq.Extra(); [setattr(fq, n, v) for n, v in old.items()]; Y.__dict__.update({n: v for n, v in X.__dict__.items() if n != 'tab'}); return 100 * (m.amount(extra=Y) / B - 1)
va = [varied(LL=1.25), varied(LL=.75), varied(PUSH=1.4), varied(PUSH=.6)]; check('8.9 or 11.0, 8 or 13 percent', abs(va[0] - 8.9) < .1 and abs(va[1] - 11.0) < .1 and round(va[2]) == 8 and round(va[3]) == 13 and 'the increase is 8.9 or 11.0\\%' in TEX and 'it is 8 or 13\\%' in TEX, np.round(va, 1))
_k = (m.GR2, m.RATIO2); _b = m.amount(extra=X); _t = m.TABLES[_k]; _R = 1.0079 * m.GAMMA; _L = m.LOG - .934**2 * .9967 + 1 - .934**2 * .9967; _g = m.GSTAR; _q = [m.amount(rate=_R, extra=X)]
m.TABLES[_k] = m.Rates(*_k, scalars=.5 + 9 * .034 / math.pi); _q += [m.amount(rate=_R, extra=X), m.amount(rate=_R, extra=X, log=_L)]
_x, _n = .033 / math.pi, 6; _qcd = 8 * math.pi**2 / 45 * (-3.75 * _x * (1 + 5 * _n / 12) + 30 * (_x * (1 + _n / 6))**1.5 + 67.5 * _x**2 * math.log(_x * (1 + _n / 6)) * (1 + _n / 6) + _x**2 * (237.2 + 15.97 * _n - .413 * _n**2) - _x**2.5 * (1 + _n / 6)**.5 * (799.2 + 21.96 * _n - 1.926 * _n**2))
_ew = lambda d_, g2_, c_, debye: -d_ * g2_ / 144 * c_ + d_ * (g2_ * debye)**1.5 / (12 * math.pi); _p = (_qcd + _ew(3, .566**2, 10.75, 11 / 6) + _ew(1, .4**2, 13.75, 11 / 6) - 3 * .52**2 * 5 / 288) / (106.75 * math.pi**2 / 90)
m.GSTAR = _g * (1 + _p); m.HISTORY.clear(); _Y = fq.Extra(); _q += [m.amount(rate=_R, extra=_Y, log=_L)]; m.GSTAR = _g; m.HISTORY.clear(); m.TABLES[_k] = _t; _d = [100 * (v / u - 1) for u, v in zip([_b] + _q, _q)]
check('pressure 1.8 percent smaller, 3/4 from the strong interaction', abs(100 * _p + 1.8) < .15 and .65 < _qcd / (106.75 * math.pi**2 / 90) / _p < .8, f'{100 * _p:.2f}')
check('small corrections: +1.5, -0.7, -3, +3 percent, together 0.80 before the last two; Lambda 12.8', [round(_d[0], 1), round(_d[1], 1), round(_d[2]), round(_d[3])] == [1.5, -.7, -3, 3] and round(_q[3], 2) == .80 and round(_L, 1) == 12.8, f'{np.round(_d, 2)} {_q[3]:.4f}')
# next order of the width of a heavy neutrino at the scale of its mass, Laine and Schroeder, arXiv:1112.1205, with the couplings of chapter 12 at M_N
_gy, _g2, _yt, _lh = .4054, .5640, .5135, -.0037; _nlo = lambda x: -3 * _yt**2 * (3.5 / (16 * math.pi**2) + 7 * math.pi**2 / 60 / x**4) + (_gy**2 + 3 * _g2**2) * (29 / 8 / (16 * math.pi**2) - math.pi**2 / 80 / x**4) - _lh / x**2
_w = m.amount(A=m.dirac(scale=1 + _nlo(10.))) / m.amount() - 1; check('next order of the widths: 0.8%, of which 0.01% from the plasma; the amount 0.5% larger', round(100 * _nlo(10.), 1) == .8 and abs(100 * (_nlo(10.) - _nlo(1e9)) + .01) < .005 and round(100 * _w, 1) == .5, f'{100 * _nlo(10.):.3f} {100 * _w:.3f}')
_r = np.random.default_rng(1); _h = lambda: (lambda q: q + q.conj().T)(_r.normal(size=(3, 3)) + 1j * _r.normal(size=(3, 3))); _Yn, _S = _h().real, _h(); _a = np.sin(.55)**2 + .5j * np.sin(1.1); _sq = lambda S_: (_a * _Yn + (1 - _a) * S_) @ (_a * _Yn + (1 - _a) * S_).conj().T; _F = abs(_a)**2; _w = _F * _Yn @ _Yn + (1 - _F) * _S @ _S
check('squares add: |a|^2 = Re a, the commutator is what is left, and it cancels between particles and antiparticles', abs(_F - _a.real) < 1e-14 and abs(_sq(_S) - _w - 1j * _a.imag * (_Yn @ _S - _S @ _Yn)).max() < 1e-12 and abs(_sq(_S) + _sq(_S.conj()).T - 2 * _w).max() < 1e-12 and abs(_sq(_S) - _w).max() > .1)
_mu = m.MU; m.GSTAR = 106.75 * (1 + _p); m.HISTORY.clear(); m.TABLES[_k] = m.Rates(*_k, scalars=.5 + 9 * .034 / math.pi); _Y = fq.Extra(); _a = [m.amount(rate=_R + d, extra=_Y, log=_L) for d in (-.2, 0, .2)]
m.MU, m.GSTAR = _mu, 106.75; m.HISTORY.clear(); m.TABLES[_k] = _t
check('with the calculated rate of the exchange between quarks 0.79, with all corrections 0.77', round(_a[1] * .995 * .998, 2) == .79 and '0.77 of the measured one' in TEX and round(_a[1] * .995 * .998 * .955 * .99 * 1.003 * 1.028, 2) == .77, f'{_a[1] * .995 * .998:.4f}')
check('all corrections: 31.4 GeV; error of the rate', round(_R, 1) == 31.4 and round((_a[2] - _a[0]) / 2, 2) == .01 and '31.4(2)~GeV' in TEX, np.round(_a, 3))
class One:                                                               # one neutrino of a single energy for each decay
    rates = X.rates
    def __init__(s, g): s.g = g
    def __call__(s, x, t): w = np.zeros((len(x), len(fq.GRID))); w[:, s.g] = (x > 8.5) & (x < 12); return fq.GRID, w
    def again(s, w, life, x, t): return w
o = [m.amount(extra=One(g)) - B for g in (0, 2, 4)]; check('a third at 1.12 M, 4 percent at 1.5 M', abs(o[1] / o[0] - .34) < .015 and round(100 * o[2] / o[0]) == 4 and 'leaves a third of what' in TEX and 'leaves 4\\%' in TEX, np.round(np.array(o) / o[0], 3))
for l, p in (('h', '1.14'), ('l', '1.26')): check('opposite signs of the two amplitudes', f'{m.amount(interfere=True, line=l, sign=-1):.2f}' == p)
old = {20: .1905, 30: .4312, 40: .6985, 55.7: 1.0897}; q = {g: m.amount(float(g), A=m.dirac(m=(8.59e-12 * 1.265, 50.09e-12 * 1.265)), y=(2.8e-6, 1.0070e-2 * .0588, 1.0070e-2), interfere=True, log=15.4, g2=.5627**2, mix=.0033) / v - 1 for g, v in old.items()}; check('a separate program within 8 percent', max(map(abs, q.values())) < .085, {g: f'{100 * v:+.1f}%' for g, v in q.items()})
_un = m.Y0 / (2 / 3 * (m.YE + m.YMU + m.YTAU)); check('the unit of the neutrinos is 1.9% above that of the running couplings of the charged leptons', round(100 * (_un - 1), 1) == 1.9, f'{_un:.4f}')
text('unit of the couplings', m.Y0, '0.00723', '=0.00723$'); sys_ = os.path.join(HERE, '..', '..', 'shared', 'couplings'); import sys; sys.path.insert(0, sys_); import missing_states as MS; from scipy.integrate import quad, solve_ivp
b_ = MS.from_above(); lr, sm = b_['lr'], b_['sm']; lM, lW, l3 = math.log(M), math.log(MS.MR11), math.log(MS.M3); terms = __import__('couplings').RGE['lr']['l'][0]
def slope(t_): x_ = dict(zip(('gB', 'gL', 'gR', 'g3', 'q'), lr(t_))); return sum(c * math.prod(x_[k] for k in n_.split('*')) for n_, c in terms.items() if 'l' not in n_.split('*')) / (16 * m.PI**2) if True else 0
terms = {(('*'.join([k, k])) if '*' not in k else k): c for k, c in terms.items()}
run = solve_ivp(lambda t_, y_: [slope(t_)], (lW, l3), [0.], dense_output=True, rtol=1e-9).sol; tau = lambda t_: sm(t_)[5] if t_ < lW else sm(lW)[5] * math.exp(run(t_)[0]); check('y_tau at M_N, the logarithm with the running, g_R', abs(tau(lM) / m.YTAU - 1) < 2.5e-3, f'{tau(lM):.5f}'); area = quad(lambda t_: (tau(t_) / tau(lM))**2, lM, l3, limit=200)[0]; check('Lambda and alpha_R = 1/39.7', abs(area + (tau(l3) / tau(lM))**2 * .9967 - m.LOG) < .02 and abs(4 * m.PI / lr(lW)[2]**2 - 39.7) < .05 and '1/39.7' in TEX, f'{area:.3f} {4 * m.PI / lr(lW)[2]**2:.2f}')
import light_field_after as F
text('thermal mass', math.sqrt(F.thermal(1., 1e10)) / 1e10, '0.37', '$0.37\\,T$'); text('sqrt|lambda| h', math.sqrt(-F.LAM(3.5e11)) * 3.5e11 / 1e10, '1.8', '=1.8\\times10^{10}$~GeV')
t_, h_, T_, gone = F.run(3.5e11, folds=8.6); amp = lambda x: abs(h_[abs(t_ - x) < .5]).max(); text('largest temperature', T_.max() / 1e12, '2.6', '$2.6\\times10^{12}$~GeV'); text('after four e-folds', amp(4) / 1e10, '6', '$6\\times10^{10}$~GeV within four'); text('after eight e-folds', amp(8) / 1e8, '3', '$3\\times10^8$~GeV within eight')
hot = t_ > t_[T_.argmax()]; check('the thermal mass is larger than sqrt|lambda| h', t_[T_.argmax()] < 1 and not gone and all(F.thermal(abs(x) + 1., y) > -F.LAM(abs(x) + 1.) * x * x for x, y in zip(h_[hot][::40], T_[hot][::40])))
check('ten times larger returns, 5e12 GeV runs away, without a plasma after five e-folds', not F.run(3.5e12, folds=6.)[3] and F.run(5e12, folds=6.)[3] and (lambda v: v[3] and 4.5 < v[0][-1] < 5.5)(F.run(3.5e11, plasma=False, folds=7.)))
# ---- examples and appendices
n = half**2 * kn(2, half) / m.PI**2; text('density', n * 1e4, '1.7', '1.7\\times10^{-4}\\,T^3'); ent = 2 * m.PI**2 / 45 * m.GSTAR; text('entropy', ent, '46.8'); text('per entropy', 3 * n / ent * 1e5, '1.1'); Y = 3 * n / ent * f(d['thinned'], half); text('per final entropy', Y * 1e6, '2.1'); bl = B * m.YB / m.SPHALERON; text('B-L', bl * 1e10, '1.9'); text('neutrinos for one unit', Y / bl / 1e4, '1.1')
text('dilution with the rounded entropy fraction', 1.1e-5 * .19 * 1e6, '2.1', r'2.1\times10^{-6}$ per unit of final entropy')
text('rounded yield illustration', 2.1e-6 / 1.1e4 / 3 * 1e11, '6.4', r'\frac{2.1\times10^{-6}}{1.1\times10^4}\simeq6.4\times10^{-11}')
w = m.WEIGHTS; p = m.NODES / math.sqrt(10); E = np.sqrt(1 + p * p); w = w * p * p * np.exp(-(E - 1) * 10); w /= w.sum(); rr = (r.at(np.full(12, 10.), m.NODES) * w).sum(1) * M / 1e5
for v, q in zip(rr, ('0.5', '5.2', '0.2', '0.8')): text('rates at M/T = 10', v, q)
check('steps and start', abs(pc(steps=3000)) < .1 and abs(pc(window=(5., 60.))) < .15, (round(pc(steps=3000), 3), round(pc(window=(5., 60.)), 3))); check('inputs of the program: y_tau', .01 < m.YTAU < .0101)
print(f'{good} of {good + len(bad)} checks'); [print('FAILED:', b) for b in bad]
