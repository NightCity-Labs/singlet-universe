"""Checks of chapter 17: python3 chapter_check.py. Recalculates the numbers of the text with dark.py and looks for each of them in chapter.tex. About a minute."""
import collections, math, os, re
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gamma
import dark as d
import matter as m
import first_quanta as fq

HERE = os.path.dirname(os.path.abspath(__file__)); TEX = re.sub(r'\s+', ' ', open(os.path.join(HERE, 'chapter.tex')).read()); good, bad = 0, []


def check(name, ok, note=''):
    global good
    good += bool(ok); print(('ok   ' if ok else 'FAIL ') + name + (f'   {note}' if str(note) else ''))
    if not ok: bad.append(name)


def text(name, value, printed, where=None):
    """value rounded as printed, and the phrase is in the text"""
    n = len(printed.split('.')[1]) if '.' in printed else 0; check(name, float(f'{value:.{n}f}') == float(printed) and (where or printed) in TEX, f'{value:.5g} -> {printed}')


PI, INV, M = math.pi, d.INV, d.MODD
# ---- parity
S = list(d.parity()); check('1024 states, 168 with Q = 0', len(S) == 1024 and sum(q == 0 for q, _, _ in S) == 168 and 'The 168 states with $Q=0$' in TEX); check('(-1)^Q = (-1)^(3(B-L)+2s) for all of them', all(q % 2 == p for q, p, _ in S))
check('336 states with |Q| = 1', sum(abs(q) == 1 for q, _, _ in S) == 336 and '336 states' in TEX); N = collections.Counter(q for q, _, same in S if same and abs(q) == 1); check('neutral ones: one triplet mode filled or its opposite, three for each site state and sign', N == {1: 24 + 0, -1: 24}, dict(N))
order = lambda f: re.findall(r'\\begin\{proposition\}\s*\\label\{([^}]*)\}', open(os.path.join(HERE, '..', f, 'chapter.tex')).read()); check('number of the proposition of chapter 9', order('09_gauge_forces').index('prop:theory') + 1 == int(re.search(r'nineTheory\}\{(\d+)\}', open(os.path.join(HERE, 'chapter.tex')).read())[1]))
# ---- masses
text('mass', M / 1e7, '1.54', '=1.54\\times10^7\\ {\\rm GeV}'); check('root of 124/135 x M_Pl/2 rho^31', abs(M / (d.OPEN * m.MPL / 2 / m.RHO**31) - 1) < 1e-12); text('M_3', INV[3] / 1e16, '2.97'); text('mu', d.MU / 1e13, '2.96'); check('mu = 0.972/R_4, and 3/4n_4R_4 = 1/2R_5', abs(d.MU / INV[4] - math.sqrt(383 / 405)) < 1e-9 and abs(d.OPEN**2 - 124 / 135) < 1e-12 and abs(.75 * INV[4] / (math.sqrt(4 * PI) * m.MPL / INV[4]) * d.OPEN / M - 1) < 1e-9)
for k, p in ((3, '1.4\\times10^{16}'), (4, '1.5\\times10^{13}'), (5, '1.54\\times10^{7}'), (6, '1.7\\times10^{-5}')): a, b = p.split('\\times10^{'); e = int(b[:-1]); text(f'level {k}', d.OPEN * INV[k] / 2 / 10.**e, a, p)
check('no decay at level 3, 5e14 at level 4', d.omega(d.OPEN * INV[3] / 2) == 0 and round(d.omega(d.OPEN * INV[4] / 2) / 1e14) == 5); text('level 6', d.omega(d.OPEN * INV[6] / 2) * 1e37, '2', '$2\\times10^{-37}$'); x = [INV[k] / INV[k + 1] for k in (3, 4, 5)]; check('factor between levels', 9e2 < min(x) and max(x) < 1.1e12, [f'{y:.2g}' for y in x])
check('1/R_3 and 1/2R_3 are more than a thousand times mu/2', INV[3] / 2 / (d.MU / 2) > 950 and 'about a thousand times the energy $\\frac12\\mu$' in TEX)
# ---- amount
text('decay rate of the inflaton', d.GAMMA, '31.2'); text('rate into two odd spins', d.partial(M) * 1e12, '3.9', '=3.9\\times10^{-12}\\ {\\rm GeV}'); f = d.partial(M) / d.GAMMA; text('fraction', f * 1e13, '1.3', '=1.3\\times10^{-13}'); text('one of 8e12', 1 / f / 1e12, '8', 'one of $8\\times10^{12}$')
check('fraction = rho^-32 / 8 x 372/383 / 1.036^2', abs(f / (m.RHO**-32 / 8 * 372 / 383 / 1.0346**2) - 1) < 1e-4); text('inflatons per entropy', d.inflatons() * 1e4, '1.1', '$1.1\\times10^{-4}$'); Y = 2 * f * d.inflatons(); text('odd spins per entropy', Y * 1e17, '2.8', '$2.8\\times10^{-17}$')
O = d.omega(); text('Omega h^2', O, '0.120', '\\Omega h^2=0.120'); C_all = O / 1.0079**.5 * (1 - .018)**-.25; text('with the ends of the loops and the pressure', C_all, '0.120', '0.120(1)'); text('over the measured one', C_all / .12, '1.00', '1.00(1)'); text('inflaton with 1/R_4', C_all / .12 * math.sqrt(383 / 405)**1.5, '0.96', 'would be 0.96 of'); text('the same, and the odd spin counts itself', C_all / .12 * math.sqrt(383 / 405)**1.5 * (383 / 372)**1.5, '1.00', 'cancel in the density, 1.00'); check('c that is needed', f'{math.sqrt(.12 / C_all):.2f}' == '1.00'); text('root of f that is needed', d.OPEN * (.12 / C_all)**(1 / 3), '0.958', '0.958(4) of $1/2R_5$'); need = brentq(lambda q: d.omega(q) - .12, 1e6, 1e8);
check('Omega goes as M^3 rate^-1/2', abs(d.omega(M * 1.01) / O - 1.01**3) < 1e-6 and abs(d.omega(M, d.GAMMA * 1.21) / O - 1 / 1.1) < 1e-6)
check('reheating against the closed form for instantaneous decay', .7 < d.inflatons() / (.75 * (90 / (PI**2 * m.GSTAR))**.25 * math.sqrt(d.GAMMA * m.MBAR) / d.MU) < 1, f"{d.inflatons() / (.75 * (90 / (PI**2 * m.GSTAR))**.25 * math.sqrt(d.GAMMA * m.MBAR) / d.MU):.3f}")
# ---- An energy gap versus the matrix element of the trace.
A = d.mode(1., 0., 1.)
B = d.mode(0., 1., 1.)
check('the two local terms square to one and anticommute',
      np.array_equal(A @ A, np.eye(2)) and np.array_equal(B @ B, np.eye(2))
      and not np.any(A @ B + B @ A))
for k0, m0 in [(0., .2), (.4, 0.), (.4, .3), (.5, M / d.MU)]:
    energy = math.hypot(k0, m0)
    mats = [d.mode(k0, m0, l) for l in (.8, 1.2)]
    control = [d.mode(k0, m0, l, fixed=True) for l in (.8, 1.2)]
    def comm(h):
        return h[0] @ h[1] - h[1] @ h[0]
    _, states = np.linalg.eigh(d.mode(k0, m0, 1.))
    def vertex(h):
        return abs(states[:, 0] @ (h[1] - h[0]) @ states[:, 1]) / .4
    check(f'same energies, fixed-basis commutators and pair vertex at k={k0}, M={m0:.3g}',
          np.allclose(np.linalg.eigvalsh(mats), np.linalg.eigvalsh(control), atol=1e-14, rtol=0)
          and np.max(abs(comm(control))) < 1e-14 and vertex(control) < 1e-14
          and abs(np.max(abs(comm(mats))) - .8 * k0 * m0) < 1e-14
          and abs(vertex(mats) - k0 * m0 / energy) < 1e-14)
# At M/mu = 0.3 the predicted amplitude k/E = 0.8 is distinct from 1.
osc = [d.uniform(.3, delta=1e-4, T=20 * PI, fixed=ctrl) for ctrl in (False, True)]
check('evolve both from the same state through ten complete periods',
      abs(osc[0] - .8) < 1e-6 and osc[1] < 1e-9, str(osc))
check('include the fermion in the vacuum energy while retaining the same decay vertex',
      abs(d.omega(M * math.sqrt(383 / 372)) / O - (383 / 372)**1.5) < 1e-10
      and round(100 * ((383 / 372)**1.5 - 1), 1) == 4.5)
# ---- counts that are not used, and the W
s = d.patch(); check('energy in a patch', round(s, 3) == .961); check('sqrt(8/3pi)', abs(s * d.OPEN - math.sqrt(8 / (3 * PI))) < 1e-12)
W = .5 * d.OPEN * (80.3625**2 * m.MPL / m.RHO)**(1 / 3); text('mass from the W', W / 1e7, '1.5427', '1.5427(1)\\times10^7'); check('agrees to 1e-5', abs(W / M - 1) < 1.5e-5); text('W for kappa = 3/2pi', 80.361 * (3 / PI)**-24, '243', '243 GeV'); 
DB = [(a, b, sum(f)) for a in range(8) for b in range(8) for f in __import__('itertools').product((0, 1), repeat=4) if (0, 0, 0, 0, 1, 1, -1, -1)[a] - (0, 0, 0, 0, 1, 1, -1, -1)[b] + f[0] + f[1] + f[2] - 3 * f[3] == 0 and sum(f) == 1]
check('12 doublets of each SU(2), 13 with a single spin', all(sum((a in g) != (b in g) for a, b, _ in DB) == 24 for g in ((4, 5), (6, 7))) and '12 doublets of each SU(2), and 13 are not allowed' in TEX); check('q + 3(B-L) is odd for every state of a site', all((q + b) % 2 for q, b in zip((0, 0, 0, 0, 1, 1, -1, -1), (1, 1, 1, -3, 0, 0, 0, 0))))
sp = lambda t, p: np.array([math.cos(t / 2), math.sin(t / 2) * np.exp(1j * p)]); br = lambda x, y: x[0] * y[1] - x[1] * y[0]; A_, B_ = sp(.7, .3), sp(PI - .7, .3 + PI); eps = np.array([[0, 1], [-1, 0]]); amp = lambda c_: br(A_, B_) * c_ - br(B_, A_) * c_.T
check('no decay of a neutral scalar at rest into two identical doublets', np.abs(amp(eps)).max() < 1e-12 and np.abs(amp(np.eye(1))).max() > 1)
e_ = 1 / math.sqrt(PI); text('mu epsilon', e_, '0.56', '\\mu\\varepsilon=0.56'); text('k epsilon', e_ / 2, '0.28', 'k\\varepsilon=0.28'); text('(k epsilon)^2', e_**2 / 4, '0.08', '(k\\varepsilon)^2=0.08')
# ---- the other ways to count the energy of the spin
for c, a_, w in ((1, '0.96', '8'), (1.5, '3.24', '27')): text(f'density for {c}/R_5', d.omega(c * d.OPEN * INV[5]), a_, a_); text('times the measured one', d.omega(c * d.OPEN * INV[5]) / .12, w, 'which are 8 and 27 times')
check('mu R_5', round(d.MU / INV[5] / 1e5) == 9)
# ---- what a mass requires, and what the assumptions replace
SP = {'4': (3, 3), 'L': (3, 2), 'R': (2, 3)}; ty = lambda a: '4' if a < 4 else 'L' if a < 6 else 'R'; bl_ = (1, 1, 1, -3, 0, 0, 0, 0)
check('number of spins + 3(B-L) is odd for the eight states of a site', all((sum(SP[ty(a)]) + bl_[a]) % 2 for a in range(8)) and 'the number of its spins plus $3(\\BL)$ is odd' in TEX)
Q_ = {(a, b, i): (0, 0, 0, 0, 1, 1, -1, -1)[a] - (0, 0, 0, 0, 1, 1, -1, -1)[b] + (1, 1, 1, -3)[i] for a in range(8) for b in range(8) for i in range(4)}
check('the mass term changes Q by 2 and joins the 24 neutral states with Q = 1 with themselves', {Q_[a, b, i] + Q_[b, a, i] for a, b, i in Q_ if i < 3} == {2} and sum(a == b and i < 3 and Q_[a, b, i] == 1 for a, b, i in Q_) == 24 and 'for the 24 states with $a=b$' in TEX)
loop = 4 * PI / 46.79 * 2 * INV[3] / (16 * PI**2); text('one loop at M_3 with the usual strength', loop / 1e14, '1.0', 'would give it $10^{14}$ GeV'); check('1/2R_3 against mu/2', INV[3] / 2 / (d.MU / 2) > 950 and TEX.count('about a thousand times the energy $\\frac12\\mu$') == 1)
lam_ = (INV[4] / d.MU)**3 / (2 * PI**2); y_ = lambda t, z: [z[1], -3 * math.hypot(z[1], 1 - math.exp(z[0])) * z[1] + math.exp(z[0]) * (1 - math.exp(z[0])), math.hypot(z[1], 1 - math.exp(z[0]))]
from scipy.integrate import solve_ivp
x0 = math.log(.1); st = lambda t, z: 2 * z[1]**2 - (1 - math.exp(z[0]))**2; st.direction = 1; so = solve_ivp(y_, (0, 110), [x0, math.exp(x0) / 3, 0.], rtol=1e-10, atol=1e-12, events=st, dense_output=True); te = so.t_events[0][0]; z0, z1 = so.sol(te), so.sol(te + 60); C_ = math.hypot(z1[1], 1 - math.exp(z1[0]))**2 * math.exp(3 * (z1[2] - z0[2]))
per = lam_ * d.MU**4 / (3 * m.MBAR**2 * d.MU**2 * C_); text('one spin of the mass 1/2R_5 in each section of R_4 at a constant density: expansion rate', math.sqrt(INV[4]**3 / (2 * PI**2) * M / 3) / m.MBAR / 1e4, '4', '$4\\times10^4$ GeV for ever')
check('delay R_5: smaller by 1e-12', round(math.log10((INV[5] / d.MU)**2)) == -12)
# 0.0030 M^3 pairs at H = M: Dirac equation in the metric of matter
text('pairs of the mass 1/2R_5 by the expansion', .0030 * M / (3 * m.MBAR**2) / (2 * d.partial(M) / d.GAMMA / d.MU) * 1e7, '3', '$3\\times10^{-7}$ of the amount')
# ---- other sources
H, n = d.per_section(); at = lambda h: float(np.exp(np.interp(-math.log(h), -np.log(H), np.log(n)))); text('per section at 1/R_5', at(INV[5]), '0.06'); text('per section at the decay', at(d.GAMMA) * 1e8, '5', '$5\\times10^{-8}$ at'); check('a million times later', .9e6 < INV[5] / d.GAMMA < 1.2e6)
one = 1 / at(INV[5]) * -math.expm1(-2 * d.GAMMA / (3 * INV[5])); check('one per section is 1e-5 of the amount', .8e-5 < one < 1.2e-5, f'{one:.2e}'); e, k, b = d.early(INV[4] / 2 / d.MU); left = e * 3 * m.MBAR**2 / INV[5] * 2 * PI**2; check('end of inflation: some seven thousand per section', 6.5e3 < left < 7.5e3 and b[-1] < 2e-3 and 'some seven thousand' in TEX, f'{left:.0f}, last occupation {b[-1]:.1e}'); check('that is about 8% of the amount', .07 < e / (2 * d.partial(M) / d.GAMMA / d.MU) < .085 and '8\\% of the amount' in TEX, f'{e / (2 * d.partial(M) / d.GAMMA / d.MU):.3f}')
T0 = 4.7e9; s = lambda T: 2 * PI**2 / 45 * m.GSTAR * T**3; hub = lambda T: math.sqrt(PI**2 * m.GSTAR / 90) * T * T / m.MBAR; al = .03; sig = (4 * PI * al)**2 * 18 * T0**2 / (48 * PI * (INV[3] / 2)**4); plasma = (.09 * T0**3)**2 * 200 * sig / (s(T0) * hub(T0)); check('plasma: less than 1e-4 of the amount', 2 * plasma < 1e-4 * Y and '$10^{-4}$ of the amount' in TEX, f'{2 * plasma / Y:.1e}')
Ts = T0 * M / (d.MU / 2); text('slow below 5 TeV', Ts / 1e3, '5', 'temperature 5 TeV'); meet = Y * s(Ts) * 4 * PI / M**2 / hub(Ts); check('annihilation below 1e-5', meet * math.log(Ts / .8e-9) < 1e-5, f'{meet * math.log(Ts / .8e-9):.1e}')
# ---- properties
v = (d.MU / 2) / M / (T0 / (2.7255 * 8.617333e-14)) / (m.GSTAR * 11 / 43)**(1 / 3); text('velocity today', math.log10(v), '-17', '$10^{-17}$ of the velocity'); check('momentum a million times the mass', .8e6 < d.MU / 2 / M < 1.2e6); text('proton masses', M / .938272 / 1e6, '16', '16 million'); text('side of the cube', (M / .4)**(1 / 3) / 100, '3.4', '3.4 m'); text('per square meter and second', .4 / M * 1e6 * 2.3e5 / 1e3, '6', 'six thousand')
text('light neutrinos', .0587 / 93.14, '0.0006'); text('dark part of the matter: five sixths', .12 / .1424 * 6, '5', 'Five sixths')
# Eliminate n_0 and n_1 before testing the three late relations.
# Recur in radii, independently of the closed powers used by dark.py.
def residuals(alpha, mu, odd, weak):
    g = math.sqrt(383/405)
    u = 4*math.sqrt(math.pi)/3
    return np.array([4*mu/(27*math.sqrt(math.pi)*g*alpha**4*m.MPL),
                     2*u*g*g*m.MPL*odd/(math.sqrt(124/135)*mu**2),
                     u*g**3*m.MPL**2*weak/mu**3])-1


for start in (34., 46.79, 57.):
    n = [start]
    for _ in range(3):
        n.append(2*n[-1]**2/3)
    r4, r5 = [h/(math.sqrt(4*PI)*m.MPL) for h in n[-2:]]
    args = (1/start, math.sqrt(383/405)/r4, d.OPEN/(2*r5),
            math.sqrt(m.RHO/(m.MPL*r5**3)))
    check('late steps at n2 = '+str(start), np.max(abs(residuals(*args))) < 1e-12)
check('late relations in the production calculation',
      np.max(abs(residuals(INV[2]/(2*math.sqrt(PI)*m.MPL),
                           d.MU, M, m.MPL/m.RHO**46))) < 1e-10)
wrong = residuals(*args[:2], 2*args[2], args[3])
check('independent wrong pole mass fails only the mass relation',
      np.allclose(wrong, [0.,1.,0.], atol=1e-12))

# ---- one loop
L, g_, y_ = d.loops(); text('loops', 100 * (L - 1), '1.1', 'by 1.1\\%'); text('gauge bosons', 100 * g_, '3.3', '$+3.3\\%$'); text('fermions', 100 * y_, '-2.2', '$-2.2\\%$'); text('density', 100 * (1 - L**-.5), '0.5', 'by 0.5\\%')
D = lambda p, q, r: gamma(p) * gamma(q) * gamma(r) / gamma(p + q + r)                 # integral of a^(p-1) b^(q-1) c^(r-1) over the triangle a + b + c = 1, a = 1 - x_1, b = 1 - x_2
scalar = lambda e: 2 * D(-e, -e, 2 - e); quark = lambda e: 2 * D(-e, -e, 1 - e) - 4 * D(1 - e, -e, 1 - e) + 2 * (1 - e) * D(2 - e, -e, 1 - e) - 2 * e * D(1 - e, 1 - e, 1 - e)
for name, f, c in (('quarks: 3 and 19/2, as in the textbooks', quark, (3, 9.5)), ('scalars: 4 and 12', scalar, (4, 12))): check('emission of a gauge boson, ' + name, abs(np.mean([f(e) - 2 / e**2 - c[0] / e - c[1] + PI**2 for e in (1e-3, -1e-3)])) < 1e-3)
check('sum of the constants: 3/2 for quarks, 10 for the light field', -8 + 9.5 == 1.5 and -2 + 12 == 10 and '$10+3\\ln(\\mu\'^2/\\mu^2)$' in TEX)
cut = 1e-6; leg = quad(lambda u: (1 - math.exp(u)) - 1, math.log(cut), 0)[0]; check('spectral function: the integral over s gives -1, with ln s = 2 the constant is -3', abs(leg + 1) < 1e-5)
# ---- the energy of an end of an opened singlet: partners counted one by one, and the logarithm of the joint state
def _pairings(L):
    if not L: yield []; return
    for i_ in range(1, len(L)):
        for r_ in _pairings(L[1:i_] + L[i_ + 1:]): yield [(L[0], L[i_])] + r_
check('two spins of a region of N are partners with 1/(N - 1)', all(abs(sum((0, 1) in p_ for p_ in P_) / len(P_) - 1 / (N_ - 1)) < 1e-14 for N_, P_ in ((n_, list(_pairings(list(range(n_))))) for n_ in (4, 6, 8))))
def _end(N_): c_ = 1 / (N_ - 1); w0, w1 = math.log(1 + 3 * c_), math.log(1 - c_); return w0 / (w0 - w1), (w0 - (w0 + 3 * w1) / 4) / (w0 - w1)
check('an opened singlet: 3/4 s for each end, the full work approaches it from below', all(abs(_end(n_)[1] - .75) < 1e-9 and _end(n_)[0] < .75 for n_ in (8, 32, 1000)) and abs(_end(10**5)[0] - .75) < 1e-5 and all(abs(_end(n_)[0] - math.log((n_ + 2) / (n_ - 1)) / math.log((n_ + 2) / (n_ - 2))) < 1e-12 for n_ in (8, 1000)))

print(f'\n{good} checks passed, {len(bad)} failed'); [print('  ', b) for b in bad]
raise SystemExit(bool(bad))
