"""Checks of the chapter on the balance of spins: python3 chapter_check.py. The balance of all processes of the text by an exhaustive search over the suppliers, the 1024 states of a quantum, and the numbers of the text. Ten seconds."""
import collections, itertools, math, os, re, sys
from fractions import Fraction as Fr
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '16_baryogenesis'))
import matter as m
TEX = re.sub(r'\s+', ' ', open(os.path.join(HERE, 'chapter.tex')).read()); good, bad = 0, []; other = lambda f: re.sub(r'\s+', ' ', open(os.path.join(HERE, '..', f, 'chapter.tex')).read())


def check(name, ok, note=''):
    global good
    good += bool(ok); print(('ok   ' if ok else 'FAIL ') + name + (f'   {note}' if str(note) else ''))
    if not ok: bad.append(name)


def text(name, value, printed, where=None):
    """value rounded as printed, and the phrase is in the text"""
    n = len(printed.split('.')[1]) if '.' in printed else 0; check(name, float(f'{value:.{n}f}') == float(printed) and (where or printed) in TEX, f'{value:.5g} -> {printed}')


# ---- quanta: (a, b, T3L, T3R, B - L, triality), and beside them the number of lone spins, which only the odd spin has
H, T = Fr(1, 2), Fr(1, 3); add = lambda *v: tuple(sum(x) for x in zip(*v)); neg = lambda v: tuple(-x for x in v); times = lambda n, v: tuple(n * x for x in v)
Q = dict(uL=(0, 1, H, 0, T, 1), dL=(0, 1, -H, 0, T, 1), nL=(0, 1, H, 0, -1, 0), eL=(0, 1, -H, 0, -1, 0), uR=(1, 0, 0, H, T, 1), dR=(1, 0, 0, -H, T, 1), nR=(1, 0, 0, H, -1, 0), eR=(1, 0, 0, -H, -1, 0), odd=(0,) * 6); LONE = {'odd': 1}
charge = lambda v: v[2] + v[3] + v[4] / 2; F = lambda v: v[0] + v[1]; X = lambda v: v[1] - v[0]; B = lambda v: Fr(F(v) + v[4]) / 4
check('charges of the quarks and leptons', [charge(Q[k]) for k in ('uL', 'dL', 'nL', 'eL', 'uR', 'dR', 'nR', 'eR')] == [Fr(2, 3), -T, 0, -1] * 2); check('4B = F + (B - L)', all(B(Q[k]) == (T if k[0] in 'ud' else 0) for k in Q if k != 'odd'))
HIGGS = [(s, -s, t, -t, 0, 0) for s in (1, -1) for t in (H, -H)]; COND = [(2, 0, 0, 1, -2, 0), (-2, 0, 0, -1, 2, 0)]; ORDER = [(2, -2, 0, 0, 0, 0), (-2, 2, 0, 0, 0, 0)]; WIND = add(*[times(H, add(Q['uL'], Q['dL']))] * 9, *[times(H, add(Q['nL'], Q['eL']))] * 3); WINDR = neg(add(*[times(H, add(Q['uR'], Q['dR']))] * 9, *[times(H, add(Q['nR'], Q['eR']))] * 3)); WINDG = add(*[add(Q[k + 'L'], neg(Q[k + 'R'])) for k in 'ud'] * 3)
check('suppliers are neutral and have no color', all(charge(v) == 0 and v[5] == 0 for v in HIGGS + COND + ORDER)); check('winding: (0, 12), X = 12, B = 3, neutral', WIND[:5] == (0, 12, 0, 0, 0) and B(WIND) == 3 and WIND[5] % 3 == 0); check('right-handed W: (-12, 0), X = 12, B = -3, neutral; gluon field: (-6, 6), X = 12, F = B = 0, neutral', WINDR[:5] == (-12, 0, 0, 0, 0) and X(WINDR) == 12 and B(WINDR) == -3 and WINDG[:2] == (-6, 6) and X(WINDG) == 12 and F(WINDG) == B(WINDG) == charge(WINDG) == 0 and WINDG[5] == 0)
check('light field, condensate and order keep B, X changes by 2, 2, 4', all(B(v) == 0 for v in HIGGS + COND + ORDER) and [abs(X(v[0])) for v in (HIGGS, COND, ORDER)] == [2, 2, 4])


def suppliers(short, most=6, couples=0):
    """smallest numbers (light fields, condensates, orders of the blocks) that add up to `short`, or None. `couples`: up to so many couples in either direction, as if quanta could become a part of space"""
    if couples: return next((got for c in range(-couples, couples + 1) for got in [suppliers(add(short, (2 * c, 2 * c, 0, 0, 0, 0)), most)] if got), None)
    reach = {}
    for n in itertools.product(range(most + 1), repeat=4):
        if sum(n) <= most: v = add((0,) * 6, *[times(k, s) for k, s in zip(n, HIGGS)]); reach[v] = min(reach.get(v, 99), sum(n))
    best = None
    for c1, c2, o1, o2 in itertools.product(range(most + 1), range(most + 1), range(3), range(3)):
        r = add(short, neg(add(times(c1, COND[0]), times(c2, COND[1]), times(o1, ORDER[0]), times(o2, ORDER[1]))))
        if r in reach and (best is None or reach[r] + c1 + c2 + o1 + o2 < sum(best)): best = (reach[r], c1 + c2, o1 + o2)
    return best


bar = lambda k: neg(Q[k]); cases = {'beta decay': (['dL'], [Q['uL'], Q['eL'], bar('nL')], (0, 0), (0, 0, 0)), 'electron mass': (['eL'], [Q['eR']], (1, -1), (1, 0, 0)), 'heavy neutrino': (['nR'], [bar('nR')], (-2, 0), (0, 1, 0)), 'light neutrino': (['nL'], [bar('nL')], (0, -2), (2, 1, 0)),
    'double beta decay': (['dL', 'dL'], [Q['uL'], Q['uL'], Q['eL'], Q['eL']], (0, 2), (2, 1, 0)), 'Majorana electron': (['eR'], [bar('eR')], (-2, 0), None), 'proton': (['uL', 'uL', 'dL'], [bar('eL')], (0, -4), None), 'neutron, antineutron': (['uL', 'dL', 'dL'], [bar('uL'), bar('dL'), bar('dL')], (0, -6), None),
    'neutron, three neutrinos': (['uL', 'dL', 'dL'], [Q['nL']] * 3, (0, 0), None), 'proton, two right-handed quarks': (['uR', 'dR', 'uL'], [bar('eL')], (-2, -2), None), 'inflaton to neutrinos': ([], [Q['nR'], Q['nR']], (2, 0), (0, 1, 0)), 'inflaton to h h': ([], [HIGGS[0], neg(HIGGS[0])], (0, 0), (0, 0, 0)), 'inflaton to h and two neutrinos': ([], [HIGGS[2], Q['nR'], bar('nL')], (0, 0), (0, 0, 0)), 'mass of the odd spin': (['odd'], [bar('odd')], (0, 0), (0, 0, 0))}
difference = lambda before, after: (lambda d: d[:5] + ((d[5] + 1) % 3 - 1,))(add(add((0,) * 6, *after), neg(add((0,) * 6, *[Q[k] for k in before]))))
for name, (before, after, short, want) in cases.items():
    d = difference(before, after); got = suppliers(d); check(f'{name}: short of {short}', d[:2] == short and got == want, got)
check('light field: every quark and charged lepton needs one, and only one', all(suppliers(add(Q[k + 'R'], neg(Q[k + 'L']))) == (1, 0, 0) for k in 'ude')); check('neutrino, left to right: one light field', suppliers(add(Q['nR'], neg(Q['nL']))) == (1, 0, 0))
hel = list(itertools.product('LR', repeat=3)); decays = {(''.join(h), out): difference([q + c for q, c in zip(quarks, h)], [bar(out)]) for quarks, out in (('uud', 'eL'), ('uud', 'eR'), ('udd', 'nL'), ('udd', 'nR')) for h in hel}
osc = {''.join(h + g): difference([q + c for q, c in zip('udd', h)], [bar(q + c) for q, c in zip('udd', g)]) for h in hel for g in hel}
check('proton and neutron into an antilepton: F short of 4, no supplier, for all helicities', all(F(d) == -4 and suppliers(d) is None for d in decays.values()), len(decays)); check('neutron into antineutron: F short of 6, no supplier, for all helicities', all(F(d) == -6 and suppliers(d) is None for d in osc.values()), len(osc))
free = [k for k, d in decays.items() if suppliers(d, couples=1)]; check('if couples were suppliers all of them would balance', len(free) == len(decays) and decays['LRR', 'eL'][:2] == (-2, -2) and suppliers(decays['LRR', 'eL'], couples=1) == (0, 0, 0), f'{len(free)} of {len(decays)}')
leptons = [difference([q + c for q, c in zip(quarks, h)], [sign(l + c) for l, c in zip(out, g)]) for quarks, outs in (('uud', ('e', 'enn')), ('udd', ('n', 'nnn'))) for out in outs for sign in (bar, lambda k: Q[k]) for h in hel for g in itertools.product('LR', repeat=len(out))]
check('three quarks into one or three leptons or antileptons: F + (B - L) short of 4, no supplier', all(F(d) + d[4] == -4 and suppliers(d) is None for d in leptons), len(leptons)); check('suppliers change F + (B - L) by 0, the W windings by 12 and -12', {F(v) + v[4] for v in HIGGS + COND + ORDER + [WINDG]} == {0} and [F(v) + v[4] for v in (WIND, WINDR)] == [12, -12])
parity = lambda before, after: (sum(LONE.get(k, 0) for k in before) - sum(LONE.get(k, 0) for k in after)) % 2; check('lone spins: mass and pairs allowed, decay into h and a neutrino excluded', parity(['odd'], ['odd']) == parity(['odd', 'odd'], []) == 0 and parity(['odd'], ['nL']) == 1)
nl = difference(['nL'], [bar('nL')]); check('condensate and order of the blocks: the spins of the light neutrino with the wrong isospin', any(v[:2] == nl[:2] and v[2:4] != nl[2:4] for v in [add(c, o) for c in COND for o in ORDER]))
# ---- the 168 fields of chapters 9 and 10
N = [(3, 3)] * 4 + [(3, 2)] * 2 + [(2, 3)] * 2; r = (1, 1, 1, -3); q = [a - b for a, b in N]; kinds, ok = collections.Counter(), True
for a, b in itertools.product(range(8), repeat=2):
    for f in itertools.product((0, 1), repeat=4):
        s = sum(x * y for x, y in zip(r, f))
        if q[a] - q[b] + s == 0:
            d = (N[a][0] - N[b][0], N[a][1] - N[b][1]); lam = -1 + Fr(sum(f), 2); kinds[tuple(sorted(map(abs, d))), abs(lam)] += 1; ok &= d[1] - d[0] == s and (abs(lam) != H or s == -2 * lam)
fermions = [(q[a] - q[b] + s, lam, q[b] - q[a], a == b) for a, b in itertools.product(range(8), repeat=2) for f in itertools.product((0, 1), repeat=4) for s, lam in [(sum(x * y for x, y in zip(r, f)), -1 + Fr(sum(f), 2))] if lam.denominator == 2]
states = [(a, b, q[a] - q[b] + s, lam) for a, b in itertools.product(range(8), repeat=2) for f in itertools.product((0, 1), repeat=4) for s, lam in [(sum(x * y for x, y in zip(r, f)), -1 + Fr(sum(f), 2))] if lam.denominator == 2]; partners = [[x[2] for x in states if x[:2] == l[:2] and x[3] == -l[3]] for l in states if l[2] == 0]
check('each light fermion: four states of the other helicity with the same numbers, all with Q = 2 or -2', len(partners) == 96 and all(len(p) == 4 and {abs(x) for x in p} == {2} for p in partners)); check('lone spin: Q = -2 lambda', all(x[2] == -2 * x[3] for x in states if x[0] == x[1] and abs(x[2]) == 1))
light = [f for f in fermions if f[0] == 0]; single = [f for f in fermions if f[3] and abs(f[0]) == 1]; check('1024 states: 96 fermions with Q = 0 and X = -2 lambda; 48 states of a lone spin with X = 0 for both helicities', len(light) == 96 and all(x == -2 * lam for _, lam, x, _ in light) and len(single) == 48 and {(lam, x) for _, lam, x, _ in single} == {(H, 0), (-H, 0)}, (len(light), len(single)))
check('168 fields: X = b - a, and X = -2 lambda for all fermions', ok and sum(kinds.values()) == 168, dict(kinds)); check('forces (0,0), fermions one spin, scalars (1,-1)', {k for k in kinds} == {((0, 0), 1), ((0, 1), H), ((1, 1), 0)})
# ---- numbers
G = 1 / m.MPL**2; KMS = 6.582119569e-25 / 3.0856775814913673e19; HL = 56.9 * KMS; n = 3 * HL / (8 * math.pi**2 * .75 * G); fm = .1973269804
text('M_N', m.MU0 / 1e10, '4.27', '4.27\\times10^{10}'); text('mu', m.MU / 1e13, '2.96', '2.96\\times10^{13}'); text('M_3', m.M3 / 1e16, '2.97', '2.97\\times10^{16}'); text('rate into heavy neutrinos', .5 * (m.MU0 / m.MU)**2 * 1e6, '1', '\\frac12\\MN^2/\\mu^2=10^{-6}')
text('pi H for the dark energy', math.pi * HL * 1e9 * 1e33, '3.8', '3.8\\times10^{-33}$ eV'); text('one pair in a cube of', n**(-1 / 3) * fm, '9.4', '9.4 fm'); R5 = m.RHO**31 / m.MPL; check('spins of level 5 are 1e26 times denser than needed', 25.8 < math.log10(1 / (2 * math.pi**2 * R5**3) / n) < 26.5, f'{1 / (2 * math.pi**2 * R5**3) / n:.2g}')
# Proposition 4 with matter and radiation: the phase of a pair that begins at a1, in units of Delta/H of the constant part; and an energy density proportional to H
OM, OR = .3027, 9e-5; full = lambda a: math.sqrt((OM / a**3 + OR / a**4) / (1 - OM - OR) + 1)
def phase(a1, steps=20000, end=40):
    d = end / steps; return a1 * sum(math.exp(-x) / full(math.exp(x)) for x in (math.log(a1) + (i + .5) * d for i in range(steps))) * d
ph = [phase(a) for a in (1e-3, .1, .5, 1, 3, 30)]; check('phase at most Delta/H, and Delta/H for a late beginning', all(x < y for x, y in zip(ph, ph[1:])) and .999 < ph[-1] < 1.0001, [round(x, 3) for x in ph])
def until_today(steps=20000, low=1e-5):
    """largest phase that any pair has reached today, in units of Delta/H of the constant part"""
    d = -math.log(low) / steps; eta = 0; best = 0
    for i in range(steps): x = -(i + .5) * d; eta += math.exp(-x) / full(math.exp(x)) * d; best = max(best, eta * math.exp(x - .5 * d))
    return best
lim = 1 / until_today(); text('unfinished today', lim, '2.9', '\\Delta<2.9\\,\\pi H'); text('splitting', lim * math.pi * HL * 1e9 * 1e32, '1.1', '1.1\\times10^{-32}$ eV'); text('cube', (n / lim)**(-1 / 3) * fm, '13.5', '13.5 fm'); text('free pairs of an expansion at this rate', (HL / G)**(-1 / 3) * fm, '3.5', '3.5 fm'); check('rest of the pairs', f'{HL / m.MU:.0e}' == '4e-56' and '4\\times10^{-56}' in TEX)
# a density that follows H against the distances of DESI DR2 (2503.14738, z, D_M/r_d and D_H/r_d with their covariances) and the acoustic scale; free: Omega_m h^2 (with the value of Planck 0.1430(11)) and h
import numpy as np
from scipy.optimize import minimize
ZB, DM_, DH_ = (.51, .706, .934, 1.321, 1.484, 2.33), (13.58758434, 17.35069094, 21.57563956, 27.60085612, 30.51190063, 38.98897396), (21.86294686, 19.45534918, 17.64149464, 14.17602155, 12.81699964, 8.63154567)
VB = ((2.83473742e-2, 1.8392804e-1, -3.26062007e-2), (3.23752442e-2, 1.11469198e-1, -2.37445646e-2), (2.61732816e-2, 4.04183878e-2, -1.12938006e-2), (1.05336516e-1, 5.04233092e-2, -2.90308418e-2), (5.83020277e-1, 2.68336193e-1, -1.95215562e-1), (2.82685779e-1, 1.02136194e-2, -2.31395216e-2))
def chi2(p, follows):
    wm, h = p; om = wm / h**2; o_r = 4.18e-5 / h**2; L = 1 - om - o_r; x = np.concatenate([np.linspace(0, 3, 3001), np.linspace(3, 1089.9, 60000)[1:]]); mm = om * (1 + x)**3 + o_r * (1 + x)**4; e = np.sqrt(mm + L * np.interp(x, *follows)) if isinstance(follows, tuple) else .5 * L + np.sqrt(.25 * L * L + mm) if follows else np.sqrt(mm + L)
    dm = np.concatenate([[0], np.cumsum(.5 * (1 / e[1:] + 1 / e[:-1]) * np.diff(x))]) * 2997.92458 / h; rd = 147.09 * (wm / .143)**-.255; out = ((104.11 * (wm / .143)**-.25 / dm[-1] * 13872 / 100 - 1.0411) / .0005)**2 + ((wm - .143) / .0011)**2
    for z, a, b, (va, vb, c) in zip(ZB, DM_, DH_, VB): u = np.array([np.interp(z, x, dm) / rd - a, 2997.92458 / h / np.interp(z, x, e) / rd - b]); out += u @ np.linalg.solve([[va, c], [c, vb]], u)
    return out + ((.295 * np.interp(.295, x, dm)**2 * 2997.92458 / h / np.interp(.295, x, e))**(1 / 3) / rd - 7.94167639)**2 / 5.78998687e-3
fits = [min((minimize(chi2, p0, args=(k,), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-4)) for p0 in ((.143, .68), (.135, .59))), key=lambda o: o.fun) for k in (False, True)]; gap = fits[1].fun - fits[0].fun
check('an energy density that follows H: larger chi^2 than a constant', abs(fits[0].x[0] / fits[0].x[1]**2 - .3027) < .006 and round(gap, -1) == 260 and r'raises $\chi^2$ by 260 relative to a constant density' in TEX, f'{fits[0].fun:.1f} for 13 degrees of freedom, {fits[1].fun:.1f}, difference {gap:.0f}; Omega_m {fits[0].x[0] / fits[0].x[1]**2:.4f}, h {fits[0].x[1]:.4f}')
none = minimize(lambda p: chi2((p[0], math.sqrt(p[0] + 4.18e-5)), (np.array([0., 1100.]), np.array([0., 0.]))), (.12,), method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-3)); c18 = other('18_dark_energy'); check('flat space without dark energy: chi^2 of chapter 18', f'{none.fun:.1e}' == '1.1e+04' and '1.1\\times10^4' in c18 and round(fits[0].fun) == 17 and 'that of a constant is 17 for 13' in c18, f'{none.fun:.0f}')
patch = 9 / 16 * HL / (2 * math.pi) / (4 * math.pi / 3 / HL**3) / (3 * HL**2 / (8 * math.pi * G)); check('patch with the present horizon', 1e-124 < patch < 3e-123 and '$10^{-123}$ of the dark energy' in TEX, f'{patch:.1g}'); last_ = (1 / math.sqrt(G) * (4 * math.sqrt(math.pi) / 3)**-31)**3 / (2 * math.pi**2) * 4 * math.pi / 3 / HL**3; check('last B spins in the present horizon: 4e147', 3.5e147 < last_ < 4.5e147 and '4\\times10^{147}$ of the last $B$ spins' in TEX, f'{last_:.2g}')
half = (1 - OM) / 2; e1 = half + math.sqrt(half**2 + OM * 8); check('energy density proportional to H: twice as large at redshift one', abs(e1 - 2) < .1 and 'twice as large at the redshift one' in TEX, f'{e1:.2f}')
R6 = m.RHO**63 / m.MPL; text('rate of level 5', 1 / R6 * 1e5, '3.6', '1/R_6=3.6\\times10^{-5}$ GeV'); text('rate of the dark energy', HL * 1e42, '1.2', '1.2\\times10^{-42}$ GeV'); check('what may be left of level 5', round(math.log10((HL * R6)**2)) == -75 and '10^{-75}' in TEX, f'{(HL * R6)**2:.1g}')
# Integrate the three-body phase space in log(x) to resolve the lower limit.
from scipy.integrate import quad
z = (m.MU0 / m.MU)**2
factor = (1 + 2*z)*math.log(1/z) - 2.5 + 2*z + z*z/2
numeric = quad(lambda t: (1-math.exp(t))*(1-z*math.exp(-t))**2, math.log(z), 0)[0]
three = 2*m.Y0**2*factor/(16*math.pi**2)
check('three-body phase space and rate per Yukawa singular value',
      abs(factor-numeric) < 1e-9 and round(factor, 2) == 10.58 and 'I=10.58' in TEX
      and round(three*1e6, 2) == 7.01 and r'about $7\times10^{-6}$' in TEX, f'{three:.3g}')
mD = m.Y0 * m.VEV / math.sqrt(2); text('unit of the Dirac masses', mD, '1.26', '1.26$ GeV'); text('seesaw', mD**2 / m.MU0 * 1e12, '37', '37 meV'); check('8.6 and 50 meV on either side', 8.6 < 37 < 50 and '8.6 and 50 meV' in TEX)
check('prices: T/8 = 1/16 pi R, 9/16 T of chapter 8, 2/R of chapter 6', abs(1 / (2 * math.pi) / 8 - 1 / (16 * math.pi)) < 1e-15 and '\\frac9{16}' in other('08_scales') and 'broken singlet' in other('06_expansion'))
c11 = other('11_condensate'); check('meetings of chapter 11', all(x in c11 for x in ('0.004 to 0.012', '0.1 to 0.4', '130 to 400', 'more than $10^8$'))); c10 = other('10_families'); check('fermion number is a generator of U(8), instantons change it by 12', 'is a generator of U(8), so every vertex of the parent theory conserves it' in c10 and 'change $F$ by 12' in c10); check('singlets are not counted (4), the energy of a spin is not a second contribution (8), fast exchanges (11)', 'counts the $A$ spins that are left when the others have formed singlets' in other('04_spacetime') and 'not a second contribution to the energy that curves space' in other('08_scales') and 'three times $\\Gamma_f$ for the fastest exchanges' in c11 and 'slowest exchange' in c11)
check('odd spin of chapter 17: parity, two states, no charge', all(x in other('17_dark_matter') for x in ('their number is conserved modulo 2', 'The two states of helicity are the two species', 'has no gauge charge')))
check('F, X and B of chapter 10', 'F=N_A+N_B-5,\\qquad X=-(N_A-N_B)' in c10 and 'F+(\\BL)=4B' in c10); check('X modulo 4 in chapter 11', 'conserved modulo 4' in c11)
refs = set(re.findall(r'\\ref\{([^}]*)\}', TEX)); labels = set(re.findall(r'\\label\{([^}]*)\}', TEX)); cites = {c for x in re.findall(r'\\cite\{([^}]*)\}', TEX) for c in x.split(',')}; items = set(re.findall(r'\\bibitem\{([^}]*)\}', TEX)); check('references and labels', refs <= labels and cites == items, (refs - labels, cites ^ items))
print(f'{good} of {good + len(bad)} checks held', bad or ''); sys.exit(bool(bad))
