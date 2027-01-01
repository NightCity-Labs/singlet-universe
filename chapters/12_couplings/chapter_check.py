"""Numbers and derivations of chapter 12, the couplings, the top quark, and the Higgs boson.

Every line compares a statement of the chapter with a calculation. The solver of the five matching conditions is shared/couplings/couplings.py;
the sums over the missing states and the calculation from the Planck mass are in missing_states.py beside it. The equations above the
right-handed W, the formulas of the thresholds and the loop integrals are calculated here once more.
Run: python3 chapter_check.py (about 40 s). It writes numbers.json for figures.py.
"""
import itertools, json, math, os, re, sys
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, fsolve, minimize_scalar

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'couplings'))
import couplings as module
from couplings import *
from missing_states import count_on_a_line, quartic_from_the_condensate, quartic, equivalent_end, CONSTANT, STATES, LOOPS, VLOOPS
from missing_states import gauge as first_order, yukawa as with_the_old_ends
from missing_states_derived import gauge, yukawa, begins, value, with_the_energy, agreed, full, from_above, ORDER, SIX, SHIFT, FIELD, OPEN_START, OPEN_ORDER

HERE = os.path.dirname(os.path.abspath(__file__))

TEX = open(os.path.join(HERE, 'chapter.tex')).read()
done = []


def check(what, ok, note=''):
    done.append(bool(ok)); print(('ok   ' if ok else 'FAIL ') + what + (f'  [{note}]' if note else ''))


def near(a, b, digits): return abs(a - b) < .5001 * 10**-digits
def all_near(a, b, digits): return all(near(x, y, digits) for x, y in zip(a, b))
def said(*texts): return all(t in TEX for t in texts)


HN = 1 / math.sqrt(math.e)                                                   # M_N in units of the right-handed W, chapter 11
S = lambda **k: solve(**{**dict(heavy=HN), **k}) if k.get('bare') else full(**k)          # with the thresholds of all missing states
masses = lambda q: (q['mt'], q['mh'])
u, MP = 4 * math.sqrt(PI) / 3, 1.220890e19
M3, MR11, N2, vL = MP / u**7, math.sqrt(math.e / 3) * MP / u**22, 128 * PI**2 / 27, MP / (math.sqrt(2) * PI * u**43)

print('Results used')
check('M_3 = 2.97e16, 1/alpha = 46.79, M_WR = 7.05e10, M_N = 0.61 M_WR, v_L = 238.7', near(M3 / 1e16, 2.97, 2) and near(N2, 46.79, 2) and near(MR11 / 1e10, 7.05, 2) and near(HN, .61, 2) and near(vL, 238.7, 1))
for n, labels in {'11_condensate': ('prop:mass', 'prop:time', 'prop:light', 'prop:real'), '09_gauge_forces': ('prop:states', 'prop:coupling', 'prop:lepton')}.items():
    t = open(os.path.join(HERE, '..', n, 'chapter.tex')).read(); check(f'the results of {n} are still there', all('label{' + x + '}' in t for x in labels))

print('The couplings of the heaviest family')
import family_check; done += family_check.done
q4 = np.array([1 / 3, 1 / 3, 1 / 3, -1]); check('diag(1,1,1,0) = 3/4 [1 + (B-L)], and 1 + (B-L) = 4/3, 0', np.allclose(.75 * (1 + q4), [1, 1, 1, 0]) and np.allclose(1 + q4, [4 / 3] * 3 + [0]))
swap = np.eye(9).reshape(3, 3, 3, 3).transpose(0, 1, 3, 2).reshape(9, 9); ok = True
for th in np.linspace(.1, 6, 12):
    a = (1 - np.exp(1j * th)) / 2; V = np.eye(9) - a * (np.eye(9) - swap); ok &= np.allclose(V @ V.conj().T, np.eye(9)) and np.isclose(abs(a)**2, a.real)
check('1 - a (1 - P) is unitary and |a|^2 = Re a', ok)
a = .3; V = np.eye(9) - a * (np.eye(9) - swap); check('a real amplitude 0 < a < 1 is not unitary', not np.allclose(V @ V.T, np.eye(9)))
x = np.geomspace(.01, 100, 9); check('(1 - F)/k^2 = 1/(k^2 + M^2)', np.allclose((1 - 1 / (1 + x)) / x, 1 / (x + 1)))

print('The missing states')
PART, LAM, TOP, LAMR = OPEN_START, 1e-4, 4e-4, 3e-4          # how the energy of the force ends in the mixed loops, in units of g^2/16 pi^2; quartic coupling at M_3; coupling of the top quark and quartic coupling at the right-handed W
wt = lambda h: (-1)**round(2 * h) * 2 * (1 / 12 - h * h)
check('-11/3 + 8/3 + 1 = 0', np.allclose([2 * wt(1), 8 * wt(.5), 6 * wt(0)], [-11 / 3, 8 / 3, 1]))
q_, ty = [0] * 4 + [1] * 2 + [-1] * 2, 'FFFFLLRR'; modes = list(itertools.product((0, 1), repeat=4))
st = [(ty[i] == ty[j], q_[i] - q_[j] + m[0] + m[1] + m[2] - 3 * m[3] == 0, sum(m) / 2 - 1) for i in range(8) for j in range(8) for m in modes]
num = lambda f: sum(map(f, st))
check('1024 states, 168 allowed, 856 excluded; same type 384 = 48 + 336, different type 640 = 120 + 520', (len(st), num(lambda s: s[1]), num(lambda s: not s[1]), num(lambda s: s[0]), num(lambda s: s[0] and s[1]), num(lambda s: s[0] and not s[1]), num(lambda s: not s[0]), num(lambda s: not s[0] and s[1]),
      num(lambda s: not s[0] and not s[1])) == (1024, 168, 856, 384, 48, 336, 640, 120, 520) and num(lambda s: s[0] and s[1] and abs(s[2]) != 1) == 0)
M2 = MP / u**3; swap2 = np.eye(4)[[0, 2, 1, 3]] - np.eye(4) / 2; check('2 alpha/R_2 = 4/3 M_3 and 3/2 alpha/R_2 = M_3 exactly, with R_3 = 2 n_2 R_2/3', np.allclose([2 * M2 / N2 / M3, 1.5 * M2 / N2 / M3], [4 / 3, 1], rtol=1e-12))
check('P - 1/2 is -3/2 for the singlet, 1/2 for the triplet, and zero in the mean of the four states', np.allclose(np.linalg.eigvalsh(swap2), [-1.5, .5, .5, .5]) and np.isclose(np.trace(swap2), 0))
kinds = {k: sum(s[0] == k for s in STATES) for k in ('light', 'turned', 'six', 'numbers')}; alone_ = sum(a and not q and sum(m[:3]) in (0, 3) for (a, q, _), m in zip(st, modes * 64))
check('288 turned states and 48 of the fourth fermion between sites of the same type, 520 between different types; 12 states of the six vectors', kinds['turned'] == 288 and alone_ == 48 and kinds['six'] == 12 and kinds['numbers'] == 48 + 520 + 24, str(kinds) + f' {alone_}; the last number contains the 24 of the Xi')
bub = lambda a, b, w=lambda x: 1.: quad(lambda x: -w(x) * math.log(x * a * a + (1 - x) * b * b), 0, 1)[0]          # two lines of the masses a and b at zero momentum, scale 1; x belongs to a
kin = lambda a: (lambda f: (f(1e-4) - f(-1e-4)) / 2e-4)(lambda q: .5 * (a * a - q) * quad(lambda x: -math.log(x * a * a - x * (1 - x) * q), 0, 1)[0])
check('a massive and a massless line: ln m - 1/2 for a wave function, ln m - 1/4 for h with two fermions', np.isclose(bub(1, 0), 1) and np.isclose(bub(1, 0, lambda x: x) + bub(1, 0, lambda x: 1 - x), 1) and np.isclose(kin(1.), -.25, atol=1e-6) and np.isclose(kin(2.), .5 * (2 * math.log(2) - .5), atol=1e-6))
C, W, B = np.array([0, 2, 2, 3.]), np.array([0, 1, 1, 0.]), np.array([4, -19 / 6, -19 / 6, -7.])
Z = np.array([4, 2, 2, 4.]); Delta = lambda m=4 / 3: (10 / 3 + 2 * W / 9 + Z * (3 * math.log(m) - 5 / 9) - C / 6) / (2 * PI)
check('b from the families, h and the gauge fields; 32/9 = 8/3 5/6 + 4/3; a complete set cancels', np.allclose(B, 4 + W / 6 - 11 / 3 * C) and np.isclose(32 / 9, 8 / 3 * 5 / 6 + 4 / 3) and np.isclose(-11 / 3 * CONSTANT[1.] + 8 / 3 * CONSTANT[.5] + CONSTANT[0.], 0))
check('Delta from the formula and from the list of the states, for four masses', all(np.allclose(Delta(m), first_order(m)) for m in (1., 4 / 3, 1.7, 2.)))
check('Delta = 0.73, 0.61, 0.61, 0.65; the partners act like sixteen states that end at 2.87', all_near(Delta(), (.73, .61, .61, .65), 2) and near(equivalent_end(), 2.87, 2) and np.isclose(11 / 3 * math.log(equivalent_end()) - 32 / 9, 3 * math.log(4 / 3) - 5 / 9), str(Delta().round(4)))
u2 = 4 * PI / N2 * K; check('thresholds of y_q and y_1: 2.8 and 5.5 in units of g^2/16 pi^2, 0.5% and 0.9%; lambda = 0', all_near(yukawa(), (2.8, 5.5), 1) and near(100 * yukawa()[0] * u2, .5, 1) and near(100 * yukawa()[1] * u2, .9, 1) and abs(quartic()) < 1e-12, f'{np.round(yukawa(), 3)} {quartic():.1e}')
rules = [count_on_a_line(1.)[0], count_on_a_line(1.5)[0], count_on_a_line(1.5, xi=2.)[0], count_on_a_line(2.5)[0]]; step = 7 / 4 + 5 / 8 + 3 - 23 / 4 * math.log(4 / 3)
check('the count of the loops: -7.4, -1.8, 2.1, 5.2 for the rules of the text, 3.7 for a step', all_near(rules, (-7.4, -1.8, 2.1, 5.2), 1) and near(step, 3.7, 1), f'{np.round(rules, 2)} {step:.2f}')
kinds_, (q0_, h0_) = yukawa(), begins(); loop_ = lambda a_: 2 - 2 * math.log(a_)          # the constant P of a massless pair above the energy a_
field_ = -3 / 4 - 3 / 2 * loop_(h0_); line_ = 11 / 8 + (7 / 2 - 6 * math.log(SIX)) / 2 - 39 / 8 * loop_(q0_), field_; alike_ = 5 / 8 + (7 / 2 - 6 * math.log(SIX)) / 2 - 51 / 8 * loop_(1)
check('the loops begin at 5/2 on a quark and at 4 on the light field; the start is 2.8 and 5.5, of which the quark has 2.4 or 5.1 and the light field 0.4; -10.3 if every pair begins at 1/R_3; 2.4 to 3.5 with the energy of the force in these loops, 0.55 for the error', (q0_, h0_) == (2.5, 4.) and all_near(kinds_, (2.8, 5.5), 1) and np.isclose(sum(line_), kinds_[0])
      and all_near(line_, (2.4, .4), 1) and near(alike_, -10.3, 1) and all_near((with_the_energy(3.6), with_the_energy()), (2.4, 3.5), 1) and near(PART, .55, 2), f'{np.round(kinds_, 2)} {np.round(line_, 2)} {alike_:.2f}')
ways_ = full(), from_above(); check('the quartic coupling at M_WR is -0.0019 from M_3, and -0.0017 from the condensate', near(ways_[0]['lam_up'], -.0019, 4) and near(ways_[1]['lam_up'], -.0019, 4) and all(near(quartic_from_the_condensate(w_), -.0017, 4) for w_ in ways_))
check('their ratio does not depend on the rule: -5/2, and 2.7 with the mass of the six vectors, 0.9954', all(np.isclose(count_on_a_line(m)[0] - count_on_a_line(m)[1], -2.5) for m in (1., 4 / 3, 2.)) and np.isclose(yukawa(six=1.)[0] - yukawa(six=1.)[1], -2.5) and near(yukawa()[1] - yukawa()[0], 2.7, 1) and near(1 - (yukawa()[1] - yukawa()[0]) * u2, .9954, 4))
def left_over(m, end=1., x=1e-7):          # second derivative with respect to x of the zero-point energy of a turn of the vectors, times 32 pi^2, less that of the light fields with dimensional reduction
    whole = lambda M2_: math.log(M2_ + x); low = lambda: math.log(x / end**2) + 2          # a state of the squared mass M2_ + x, all pairs; a light one, the pairs below the end
    return 2 * whole(0) + 6 * whole(m * m) - 6 * whole(m * m) - 2 * (whole(0) - low()) + low() - 3 * math.log(x)
check('the turned states cancel in the quartic coupling, and 6 - 6 ln(end) is left, 4 - 6 ln(end) in the MS-bar scheme', all(np.isclose(left_over(m, e), 6 - 6 * math.log(e), atol=1e-5) for m in (1., 4 / 3, 2.) for e in (.8, 1., 1.3)) and np.isclose(quartic(1.2) / (u2 * 4 * PI / N2), -1.5 * math.log(1.2)))
check('Casimir operators 11/8 and 3/8; coefficients 51/4, 27/4', np.isclose(6 * (11 / 8 + 3 / 4), 51 / 4) and np.isclose(6 * (3 / 8 + 3 / 4), 27 / 4) and np.isclose(4 / 3 + 1 / 24, 11 / 8))


print('Unification')
A = np.array([inverse(v) for v in at_200(172.6, 125.13)[:3]]); A = A.round(2); l32 = 2 * PI * (A[1] - A[2]) / (23 / 6); check('1/alpha_2 = 30.04, 1/alpha_3 = 9.45, 1/alpha_1 = 58.54 at 200 GeV', near(A[1], 30.04, 2) and near(A[2], 9.45, 2) and near(A[0], 58.54, 2), str(A.round(3)))
inv1 = A[1] + 19 / 6 * l32 / (2 * PI); lR = (2 * PI * (A[0] - inv1) + .3 * l32) / (4.1 + .3)
check('example: ln = 33.7, 9e16, 47.0, ln = 18.7, 3e10', near(l32, 33.7, 1) and near(200 * math.exp(l32) / 1e16, 9, 0) and near(inv1, 47.0, 1) and near(lR, 18.7, 1) and near(200 * math.exp(lR) / 1e10, 3, 0), f'{l32:.2f} {200 * math.exp(l32):.2e} {inv1:.2f} {lR:.2f} {200 * math.exp(lR):.2e}')
AZ = np.array([.6 * (1 - .2312) * 127.95, .2312 * 127.95, 1 / .118]); MZ = 91.19; L3 = math.log(M3 / MZ); down1 = lambda b, l: N2 + b * l / (2 * PI)
def first(lr): return .6 * down1(-19 / 6, L3 - lr) + .4 * down1(4, L3 - lr) + 4.1 * lr / (2 * PI)
lr0 = brentq(lambda v: first(v) - AZ[0], 1, 35); check('from above at one loop: 29.95 (16.84 less) and 9.56 against 29.58 and 8.47; M_WR = 3e10; 59.5 for 7.05e10 against 59.0', near(down1(-19 / 6, L3), 29.95, 2) and near(N2 - down1(-19 / 6, L3), 16.84, 2) and near(down1(-7, L3), 9.56, 2) and near(AZ[1], 29.58, 2) and near(AZ[2], 8.47, 2) and near(MZ * math.exp(lr0) / 1e10, 3, 0) and near(first(math.log(MR11 / MZ)), 59.5, 1) and near(AZ[0], 59.0, 1))
def meet(b2R, bB, b3, b2):                                                   # ln(M_WR/M_Z), ln(M/M_Z), 1/alpha; b2, b3 above M_WR
    f = lambda v: [AZ[1] + 19 / 6 * v[0] / 2 / PI - b2 * (v[1] - v[0]) / 2 / PI - v[2], AZ[2] + 7 * v[0] / 2 / PI - b3 * (v[1] - v[0]) / 2 / PI - v[2], AZ[0] - 4.1 * v[0] / 2 / PI - (.6 * b2R + .4 * bB) * (v[1] - v[0]) / 2 / PI - v[2]]
    v = fsolve(f, [20., 35., 47.]); return MZ * math.exp(v[0]), MZ * math.exp(v[1]), v[2]
n1, n2_, n3 = meet(-19 / 6, 4, -7, -19 / 6), meet(-10 / 3, 4, -7, -10 / 3), meet(-10 / 3, -32 / 3, -32 / 3, -10 / 3); check('other fields: no scalar 2e17, 47.8; SU(4) broken with SU(2)_R 5e13, 3e15, 45.3; with h 1e17', near(n2_[1] / 1e17, 2, 0) and near(n2_[2], 47.8, 1) and near(n3[0] / 1e13, 5, 0) and near(n3[1] / 1e15, 3, 0) and near(n3[2], 45.3, 1) and near(n1[1] / 1e17, 1, 0), f'{n1} {n2_} {n3}')
check('one unit of 1/alpha_3 changes M by a factor of 5', near(math.exp(2 * PI / (23 / 6)), 5, 0))
o, hi, lo = S(full=True), full(alpha_s=.1189), full(alpha_s=.1171); f, h, R, X = o['sm'], o['lr'], o['p'][0], o['p'][1]
raw, two = S(sm_loops=1, lr_loops=1, bare=True, start=[math.log(3e10), math.log(9e16), 47., 167., 120.]), S(bare=True)
row = lambda q: (q['inv'], q['M'] / 1e16, q['MR'] / 1e10)
check('one loop 47.07, 9.3, 2.5; higher loops 46.19, 2.9, 6.2, a factor of 3 in M', near(raw['inv'], 47.07, 2) and all_near(row(raw)[1:], (9.3, 2.5), 1) and near(two['inv'], 46.19, 2) and all_near(row(two)[1:], (2.9, 6.2), 1) and round(raw['M'] / two['M']) == 3, f'{np.round(row(raw), 3)} {np.round(row(two), 3)}')
err = lambda i, scale: abs(hi[i] - lo[i]) / 2 / scale; R3 = row(o)
check('missing states: 46.79(5)(5), 2.8(3)(2), 7.1(4)(5); thresholds 0.74, 0.62, 0.62, 0.63', near(R3[0], 46.79, 2) and near(R3[1], 2.8, 1) and near(R3[2], 7.1, 1) and all(abs(a_ - b_) < .0051 for a_, b_ in zip(gauge(), (.74, .62, .62, .63))) and near(err('inv', 1), .05, 2) and near(err('M', 1e16), .3, 1) and near(err('MR', 1e10), .4, 1), f"{np.round(R3, 3)} {err('inv', 1):.3f} {err('M', 1e16):.3f} {err('MR', 1e10):.3f}")
TS = dict(turned=lambda s: dict(turned=4 / 3 * s), six=lambda s: dict(six=SIX * s), end=lambda s: dict(end=s)); SIZE = dict(turned=.01, six=.01, end=.03)          # the energies and their errors; end is the radius of a frame, common to all beginnings
SECOND = dict(both=OPEN_ORDER, B=(.015, 0, 0, 0), LR=(0, .015, .015, 0), three=(0, 0, 0, .015))          # what is left open in the second order at M_3: half of the mixed loops, and each by itself
ends = {k: (np.array(row(full(**f_(1 + SIZE[k])))) - np.array(row(full(**f_(1 - SIZE[k]))))) / 2 for k, f_ in TS.items()}; print('     masses and end', {k: v.round(3).tolist() for k, v in ends.items()})
each = {k: np.array(row(full(extra=e))) - R3 for k, e in SECOND.items()}; print('     second order', {k: v.round(3).tolist() for k, v in each.items()})
theory = np.sqrt(sum(v**2 for v in each.values()) + sum(v**2 for v in ends.values())); print('     theory', theory.round(3), 'part of the masses and the end', np.sqrt(sum(v**2 for v in ends.values())).round(3))
same = dict(low=full(end=1., turned=1., six=1.), pairs=S(extra=tuple(gauge() - (10 / 3 + 2 * W / 9 - C * (32 / 9 + 1 / 6)) / (2 * PI)))); print('     all pairs of partners from 1/R_3 on', np.round(row(same['pairs']), 3))

print('From the Planck mass')
A0 = from_above(); keys = ('alpha', 's2', 'alpha_s', 'mt', 'mh'); pick = lambda q: np.array([q[k] for k in keys]); P0 = pick(A0); both = lambda f_: (pick(from_above(**f_(1))) - pick(from_above(**f_(-1)))) / 2
parts = dict(**{k: both(lambda s, f_=f_, z_=SIZE[k]: f_(1 + s * z_)) for k, f_ in TS.items()}, top=both(lambda s: dict(d_top=TOP * s)), start=both(lambda s: dict(start_=PART * s)), second=both(lambda s: dict(start_=.1 * s)), MR=both(lambda s: dict(MR=MR11 * (1 + .01 * s))), **{k: both(lambda s, e_=e_: dict(extra=tuple(s * x_ for x_ in e_))) for k, e_ in SECOND.items()},
             lam=both(lambda s: dict(quart=LAM * s)))
DATA, DERR = np.array([127.944, .23122, .1180, 172.60, 125.13]), np.array([.014, .00004, .0009, .27, .11]); E0 = np.sqrt(sum(v**2 for v in parts.values()) + np.array([0, 0, 0, .08, .17])**2); print('     parts', {k: v.round(4).tolist() for k, v in parts.items()})        # the last: lambda at M_WR, higher orders and low energies as in the table of errors
check('127.91(6), 0.2311(1), 0.1189(6), 173.0(4), 124.8(4); deviations -0.5, -1.4, +0.8, +0.9, -1.0', near(P0[0], 127.91, 2) and near(P0[1], .2311, 4) and near(P0[2], .1189, 4) and near(P0[3], 173.0, 1) and near(P0[4], 124.8, 1) and all_near((P0 - DATA) / np.hypot(E0, DERR), (-.5, -1.4, .8, .9, -1.0), 1) and near(E0[0], .06, 2) and near(E0[1], .0001, 4) and near(E0[2], .0006, 4) and near(E0[3], .4, 1) and near(E0[4], .4, 1), f'{P0.round(4)} {E0.round(4)}')
me_ = np.array([127.94, .2312, .1180]); co_ = np.diag(np.array([.02, .00005, .0009])**2) + sum(np.outer(parts[k][:3], parts[k][:3]) for k in ('both', 'B', 'LR', 'three', 'MR'))
ch_ = lambda **k: (lambda d_: float(d_ @ np.linalg.solve(co_, d_)))(pick(from_above(**k))[:3] - me_)
def asked(f_, grid):          # the value that the three measured couplings require if the other two are given, and its error
    x_ = np.log(grid); q_ = np.polyfit(x_, [ch_(**f_(s)) for s in grid], 3); g_ = np.linspace(x_[0], x_[-1], 4001); y_ = np.polyval(q_, g_); i_ = y_.argmin(); in_ = g_[y_ < y_[i_] + 1]; return math.exp(g_[i_]), (math.exp(in_[-1]) - math.exp(in_[0])) / 2
free = {k: asked(f_, np.linspace(lo_, hi_, 9)) for (k, f_), (lo_, hi_) in zip(TS.items(), ((.88, 1.12), (.86, 1.14), (.75, 1.3)))}
check('the measured gauge couplings, with the second order at M_3 and 1% in M_WR: turned states 1.32(2), six vectors 0.95(2) in the loops, beginnings 1.05(4)', near(ch_(), 3.3, 1) and near(4 / 3 * free['turned'][0], 1.32, 2) and near(4 / 3 * free['turned'][1], .02, 2) and near(SIX * free['six'][0], .95, 2) and near(SIX * free['six'][1], .02, 2) and near(free['end'][0], 1.05, 2) and near(free['end'][1], .04, 2), f'{ch_():.2f} {free}')
cm_ = co_ + sum(np.outer(parts[k][:3], parts[k][:3]) for k in ('turned', 'six')); cs_ = lambda **k: (lambda d_: float(d_ @ np.linalg.solve(cm_, d_)))(pick(from_above(**k))[:3] - me_)
sh_ = dict(end=math.exp(2 - .5772156649) / PI); ds_ = pick(from_above(**sh_)) - P0; check('the share as the rule: +0.3, +0.0005, -0.0008, -0.1, +0.7; sum of squares 30 in place of 2.8', near(ds_[0], .3, 1) and near(ds_[1], .0005, 4) and near(ds_[2], -.0008, 4) and near(ds_[3], -.1, 1) and near(ds_[4], .7, 1) and near(cs_(**sh_), 30, 0) and near(cs_(), 2.8, 1), f'{ds_.round(4)} {cs_(**sh_):.2f} {cs_():.2f}')
Pm = pick(from_above(turned=2.)); check('turned states at 2/R_3: alpha_s = 0.131', near(Pm[2], .131, 3), f'{Pm.round(4)} {ch_(turned=2.):.0f}')

print('The equations above the right-handed W, from the printed forms')
def printed(_, v):
    b, g, g3, q, l, m = v; b2, g2, c2, q2 = b * b, g * g, g3 * g3, q * q; k = K
    return [b**3 * (k * 4 + k * k * (3.5 * b2 + 9 * g2 + 4 * c2 - q2)), g**3 * (-19 / 6 * k + k * k * (1.5 * b2 + 22 / 3 * g2 + 12 * c2 - 3 * q2)), g3**3 * (-7 * k + k * k * (.5 * b2 + 9 * g2 - 26 * c2 - 4 * q2)),
            q * (k * (6 * q2 - 4.5 * g2 - b2 / 4 - 8 * c2) + k * k * (-15 * q2**2 - 12 * m * q2 + 6 * m * m + q2 * (40 * c2 + 40.5 * g2 + 1.25 * b2) - 108 * c2**2 + 18 * c2 * g2 - c2 * b2 / 3 - 265 / 16 * g2**2 + 9 / 16 * g2 * b2 + 53 / 64 * b2**2)),
            l * (k * (6 * q2 - 4.5 * g2 - 2.25 * b2) + k * k * (-12 * q2**2 + 6 * m * m + q2 * (40 * c2 + 22.5 * g2 + 1.25 * b2) - 265 / 16 * g2**2 + 81 / 16 * g2 * b2 + 453 / 64 * b2**2)),
            k * (24 * m * m + m * (24 * q2 - 18 * g2) - 12 * q2**2 + 4.5 * g2**2) + k * k * (-312 * m**3 + m * m * (216 * g2 - 288 * q2) + m * (-48 * q2**2 + 160 * c2 * q2 + 90 * g2 * q2 + 5 * b2 * q2 + 11 * g2**2) + 48 * q2**3 - 64 * c2 * q2**2 - 2 * b2 * q2**2 + 36 * g2**2 * q2 + 2 * g2**3)]
gU2 = 4 * PI / o['inv']; d0 = gauge(); v0 = [math.sqrt(4 * PI / (o['inv'] - d)) for d in (d0[0], d0[1], d0[3])] + [math.sqrt(gU2 / 2) * (1 + y * gU2 * K) for y in yukawa()] + [quartic()]
v1 = solve_ivp(printed, [X, R], v0, rtol=1e-10, atol=1e-13).y[:, -1]; check('they give the couplings of the solver at M_WR', np.allclose(v1, [o['gB'], o['gR'], o['g3'], o['yq'], o['y1'], o['lam_up']], atol=2e-6), str(v1.round(5)))
check('alpha_L = alpha_R above M_WR', max(abs(h(x)[1] - h(x)[2]) for x in np.linspace(R, X, 9)) < 1e-9)

print('The top quark')
gw = o['gR'] / math.sqrt(2)
check('g_U/sqrt2 = 0.366; y_q 1.28 times, y_1 1.07 times', near(math.sqrt(gU2 / 2), .366, 3) and near(o['yq'] / h(X)[4], 1.28, 2) and near(o['y1'] / h(X)[5], 1.07, 2))
br = lambda x: 6 * h(x)[4]**2 - 4 / 3 * h(x)[1]**2 - 9 / 4 * h(x)[0]**2; check('the bracket is -0.16 at M and 0.39 at M_WR, and -9/2 + 19/6 = -4/3', near(br(X), -.16, 2) and near(br(R), .39, 2) and np.isclose(-9 / 2 + 19 / 6, -4 / 3))
rr = [h(x)[5] / h(x)[1] * math.sqrt(2) for x in np.linspace(R, X, 60)]; check('y_1 within 1% of g_L/sqrt2', max(abs(v - 1) for v in rr) < .01, f'{min(rr):.4f} {max(rr):.4f}')
check('y_1 = 0.3958, g_L/sqrt2 = 0.3976, y_q = 0.470', all_near((o['y1'], gw), (.3958, .3976), 4) and near(o['yq'], .470, 3), f"{o['y1']:.5f} {gw:.5f} {o['yq']:.5f}")
check('gluon loop 0.33%, y_b = 0.0073, y_tau = 0.0100 or 0.0101, y_nu = 0.0095, together 2.6%', near(400 / 3 * o['g3']**2 * K, .33, 2) and all_near((o['yb'], o['ytau'], o['ynu']), (.0073, .0100, .0095), 4) and near(100 * (3 * o['yb'] + o['ytau'] + o['ynu']) / 4 / o['y1'], 2.6, 1))
check('y_t = 0.5128, 3% below 4/3 y_1, 9% above y_q', near(o['yt'], .5128, 4) and round(100 * (1 - o['yt'] / (4 / 3 * o['y1']))) == 3 and round(100 * (o['yt'] / o['yq'] - 1)) == 9, f"{o['yt']:.5f}")
check('M_t = 172.5, m_H = 124.4', all_near(masses(o), (172.5, 124.4), 1), f"{o['mt']:.2f} {o['mh']:.2f}")


def coefficient(mt=172.60, mh=125.13, alpha_s=.1180):
    """the number in the place of 4/3 for the measured masses, and the sum of the masses of the family in units of m_W"""
    def miss(p):
        q = [p[0], p[1], p[2], mt, mh]; a, b = up(q, 3, **{**MEASURED, 'alpha_s': alpha_s})(p[0]), down(q, gauge=tuple(np.array([4, 0, 0, 1]) / (12 * PI) - gauge()), leptoquark=yukawa(), quartic=quartic())(p[0])
        return [inverse(a[0]) - .6 * inverse(b[2]) - .4 * inverse(b[0]) + 1.2 / (12 * PI), inverse(a[1]) - inverse(b[1]), inverse(a[2]) - inverse(b[3])], a, b
    p = fsolve(lambda v: miss(v)[0], [math.log(7e10), math.log(2.75e16), 46.16], xtol=1e-11); _, a, b = miss(p); s = 3 * a[3] + 3 * a[4] + a[5] + neutrino(math.exp(p[0]), HN)
    return np.array([s / (3 * b[5] * (1 - 4 / 3 * b[3]**2 * K)) - 3 * a[3] * LOOPS / (3 * b[5]), s / (a[1] / math.sqrt(2))])


k0, km, ka = coefficient(), coefficient(mt=172.87), coefficient(alpha_s=.1189)
check('the coefficient 1.335 +- 0.004 +- 0.006', near(k0[0], 1.335, 3) and near(abs(km - k0)[0], .004, 3) and near(abs(ka - k0)[0], .006, 3), f'{k0[0]:.4f} {(km - k0)[0]:+.4f} {(ka - k0)[0]:+.4f}')
check('the family adds up to 3.97 m_W, 3.98(2) for the measured masses', near((3 * o['yt'] + 3 * o['yb'] + o['ytau'] + o['ynu']) / gw, 3.97, 2) and near(k0[1], 3.98, 2) and near(math.hypot((km - k0)[1], (ka - k0)[1]), .02, 2))

print('The Higgs boson')
check('3/2 g^4 at M', np.isclose(-12 / 4 + 9 / 8 * 4, 1.5)); low = minimize_scalar(lambda x: h(x)[6], bounds=(R, X), method='bounded')
check('minimum -0.0036 near 6e12 GeV; -0.0019 above, -0.0023 below M_WR; zero at 1.8e10; 0.125 at M_t', near(low.fun, -.0036, 4) and near(math.exp(low.x) / 1e12, 6, 0) and near(o['lam_up'], -.0019, 4) and near(o['lam'], -.0023, 4)
      and near(math.exp(brentq(lambda x: f(x)[6], math.log(1e8), R)) / 1e10, 1.8, 1) and near(f(math.log(o['mt']))[6], .125, 3))
D_ = 1 + 1 / (1 + o['gR']**2 / (1.5 * o['gB']**2)); printed_ = (o['gR']**4 / 4 * (2 + D_**2) - 24 * o['yq']**4) / (64 * PI**2); bare_ = full(shift=tuple(-v for v in yukawa()))
check('the same from the condensate, as the formula is printed; without the thresholds of the Yukawa couplings the evolution gives -0.0024', near(printed_, -.0017, 4) and np.isclose(printed_, quartic_from_the_condensate(o)) and abs(printed_ - o['lam_up']) < 4e-4 and near(bare_['lam_up'], -.0024, 4), f"{printed_:.6f} {bare_['lam_up']:.6f}")
start_ = [agreed(m_)['start'] for m_ in (full, from_above)]; move_ = lambda **k: agreed(full, **k)['start'] - yukawa()[0] + yukawa(**{n_: k[n_] for n_ in TS if n_ in k})[0]; asks_ = [(move_(**f_(1 + SIZE[k_])) - move_(**f_(1 - SIZE[k_]))) / 2 for k_, f_ in TS.items()] + [move_(extra=e_) - start_[0] for e_ in SECOND.values()]
unit_ = (full(start_=1.)['lam_up'] - o['lam_up']) - (quartic_from_the_condensate(full(start_=1.)) - quartic_from_the_condensate(o)); asks_ += [LAMR / unit_, LAM / unit_]; ofs_ = (move_(alpha_s=.1189) - move_(alpha_s=.1171)) / 2; both_ = [float(np.sqrt(np.sum(np.square(asks_)) + z_**2)) for z_ in (ofs_, 0)]
check('the quartic coupling asks for the start 3.9 +- 1.8 with the measured gauge couplings and 3.6 +- 1.7 from the Planck mass; 0.0004 is the error of the difference', near(start_[0], 3.9, 1) and near(start_[1], 3.6, 1) and near(both_[0], 1.8, 1) and near(both_[1], 1.7, 1) and near(both_[0] * unit_, .0004, 4) and near(unit_, .0002, 4), f"{np.round(start_, 3)} {np.round(both_, 3)} {unit_:.2e}")
def quartic_of_loops(x):                                                     # 4 V/h^4 at mu = h with the finite parts; above M_WR both quarks and three bosons with the mass g h/sqrt 2
    if x < R: q = f(x); t, w, z = q[3]**2 / 2, q[1]**2 / 4, (q[1]**2 + .6 * q[0]**2) / 4; return q[6] + K * (-12 * t * t * (math.log(t) - 1.5) + 6 * w * w * (math.log(w) - 5 / 6) + 3 * z * z * (math.log(z) - 5 / 6))
    q = h(x); t, w = q[4]**2 / 2, q[1]**2 / 2; return q[6] + K * (-24 * t * t * (math.log(t) - 1.5) + 9 * w * w * (math.log(w) - 5 / 6))
def bath(x, T):                                                              # energy of the plasma with the masses from h, without high-temperature expansion
    q = f(min(x, R - 1e-9)); hh = math.exp(2 * x) / T**2; J = lambda y, s: quad(lambda k: k * k * math.log(1 - s * math.exp(-math.sqrt(k * k + y))), 1e-9, 40, limit=200)[0]
    return T**4 / (2 * PI**2) * (6 * J(q[1]**2 / 4 * hh, 1) + 3 * J((q[1]**2 + .6 * q[0]**2) / 4 * hh, 1) - 12 * J(q[3]**2 / 2 * hh, -1))
low_ = np.linspace(math.log(1e4), R - 1e-6, 4000); v_ = np.array([quartic_of_loops(x) / 4 * math.exp(4 * x) for x in low_]); top_ = low_[v_.argmax()]
high_ = np.linspace(R + 1e-6, X, 2000); w_ = np.array([quartic_of_loops(x) / 4 * math.exp(4 * x) for x in high_])
i_ = w_.argmin(); over = high_[np.nonzero(np.diff(np.sign(w_)))[0]]
hill = math.exp(high_[w_.argmax()]); check('homogeneous B spins: maximum at 0.7 to 1.5e11 GeV by the equations below and above M_WR, zero at 1.9e11, then falling to the lowest value at 0.9 M, (1.9e15 GeV)^4 or 2e-5 M^4', near(math.exp(top_) / 1e11, .7, 1) and near(hill / 1e11, 1.5, 1) and len(over) == 1 and near(math.exp(over[0]) / 1e11, 1.9, 1) and (np.diff(v_[:v_.argmax()]) > 0).all() and (np.diff(v_[v_.argmax():]) < 0).all() and (np.diff(w_[w_.argmax():i_]) < 0).all()
      and near(math.exp(high_[i_] - X), .9, 1) and near((-w_[i_])**.25 / 1e15, 1.9, 1) and near(-w_[i_] / math.exp(4 * X) * 1e5, 2, 0), f'{math.exp(top_):.3g} {np.exp(over)} {math.exp(high_[i_] - X):.2f} {(-w_[i_])**.25:.3g} {w_[i_] / math.exp(4 * X):.2g}')
check('it is smaller than the change with an error of 0.0003 of lambda_H, and the mass term of the loops is 1e-3 h^2 M^2', .0003 / 4 * math.exp(4 * (high_[i_] - X)) > -w_[i_] / math.exp(4 * X) and near(1000 * abs(K * 4 * PI / N2 * (4.5 - 6)) / 2, 1, 0))
hot_ = np.linspace(math.log(2e10), math.log(3e11), 120); hv_ = [bath(x, 2.3e10) + quartic_of_loops(x) / 4 * math.exp(4 * x) for x in hot_]
check('in the plasma of 2.3e10 GeV the maximum is at 1.9e11 GeV', near(math.exp(hot_[int(np.argmax(hv_))]) / 1e11, 1.9, 1), f'{math.exp(hot_[int(np.argmax(hv_))]):.3g}')
check('2 y_q^2/g^2 is 1.00 at M_3 and 1.40 at M_WR (zeta of chapter 11)', near(2 * h(X)[4]**2 / h(X)[1]**2, 1., 2) and near(2 * h(R)[4]**2 / h(R)[1]**2, 1.40, 2), f'{2 * h(X)[4]**2 / h(X)[1]**2:.3f}, {2 * h(R)[4]**2 / h(R)[1]**2:.3f}')
jump = -6 * K * (o['yt']**2 - o['yq']**2) * o['yt']**2; a, d = o['yq']**2, o['yt']**2 - o['yq']**2; F = lambda x: 1 / (1 + x)
I = lambda g, below, above: quad(lambda s: g(math.exp(s)) - (below if s < 1 else above), -40, 40, points=[0, 1], limit=400)[0]
check('the quark loops at M_WR: -0.0004, from the integral as well, and zero from the bottom quark', near(jump, -.0004, 4) and np.isclose(3 * K * (I(lambda x: (a + d * F(x))**2, (a + d)**2, a * a) + I(lambda x: (a * (1 - F(x)))**2, 0, a * a)), jump, rtol=1e-6) and abs(I(lambda x: (a * (1 - F(x)))**2, 0, a * a)) < 1e-9)
g = lambda pp, w: 3 * quad(lambda s: math.exp(s) * w(math.exp(s)) / max(math.exp(s), pp), math.log(pp) - 40, 80, points=[math.log(pp), 0], limit=600)[0]
check('the gluon loop: 3 ln(M^2/p^2) + 3 with F, 6 ln 2 more with its square root', all(abs(g(pp, w) + 3 * math.log(pp) - c) < 1e-3 for pp in (1e-6, 1e-8) for w, c in ((F, 3), (lambda x: math.sqrt(F(x)), 3 + 6 * math.log(2)))))
check('bounce 7.2e3', near(8 * PI**2 / 3 / abs(low.fun) / 1e3, 7.2, 1), f'{8 * PI**2 / 3 / abs(low.fun):.0f}')

print('The expectation value')
def g_sm(x):
    a, b, c, t, l = x[0]**2 * 3 / 5, x[1]**2, x[2]**2, x[3]**2, x[6]
    return K * (9 / 4 * b + 3 / 4 * a - 3 * t - 3 * x[4]**2 - x[5]**2) - K**2 * (6 * l * l - 27 / 4 * t * t + 20 * c * t + 45 / 8 * b * t + 85 / 24 * a * t - 271 / 32 * b * b + 9 / 16 * a * b + 431 / 96 * a * a)
g_lr = lambda x: K * (9 / 4 * (x[1]**2 + x[2]**2) - 6 * x[4]**2)
v_run = lambda sm, lr, mt, x0, x1: [math.exp(-quad(lambda x: g_lr(lr(x)), x0, x1, limit=200)[0]), math.exp(-quad(lambda x: g_sm(sm(x)), math.log(mt), x0, limit=200)[0])]
v_end = lambda g2, **k: value(alpha=g2 / (4 * PI), **k)
uu, dn = v_run(f, h, o['mt'], R, X); vt = uu * dn * v_end(gU2) * (1 + VLOOPS)
check('the running of v: -2.3% and +6.1%, together 3.7%; a factor of two in the scale of v_L is 1%', all_near((100 * (uu - 1), 100 * (dn - 1), 100 * (uu * dn - 1)), (-2.3, 6.1, 3.7), 1) and near(100 * 8 * gU2 * K * math.log(2), 1, 0), f'{uu:.4f} {dn:.4f} {uu * dn:.4f} {100 * 8 * gU2 * K * math.log(2):.2f}')
check('a quark loop that ends at the energy M_3 has the MS-bar scale M_3/e', abs(quad(lambda x: 1 / (1 + 1e-8 * math.exp(-x)), -60, 0, limit=300, points=[math.log(1e-8)])[0] - math.log(1e8)) < 1e-3)

print('The errors')
dif = lambda q: np.array(masses(q)) - masses(o); com = lambda v: v[1] - 1.8 * v[0]; half = lambda p, q: (dif(p) - dif(q)) / 2
low_ = np.array([.0005 / .9369 / 6.352e-3, .0003 / .12604 / 1.6823e-2])
G3 = [half(full(extra=g_), full(extra=tuple(-v for v in g_))) for g_ in SECOND.values()]; quadr = lambda vs: np.array([math.sqrt(sum(v[0]**2 for v in vs)), math.sqrt(sum(v[1]**2 for v in vs)), math.sqrt(sum(com(v)**2 for v in vs))])
others = [dif(S(**{k: MEASURED[k] + ERROR[k]})) for k in ('dhad', 'mz', 'mb', 'mtau')]
rows = {r'$\alpha_s(M_Z)': [half(hi, lo)], 'Other measured': others, 'Masses and end': [half(full(**f_(1 + SIZE[k])), full(**f_(1 - SIZE[k]))) for k, f_ in TS.items()], 'Beside a turned partner': [half(full(start_=PART), full(start_=-PART)), half(full(start_=.1), full(start_=-.1))], r'$\lambda_H$ at $M$': [half(full(quartic=LAM), full(quartic=-LAM))], r'$\alpha_i^{-1}$ at': G3,
        r'$y_t$ at $\MR$': [half(full(d_top=TOP), full(d_top=-TOP))], r'$\lambda_H$ at $\MR$': [dif(S(d_quartic=LAMR))], 'Higher orders': [np.array([.005, .003]), np.array([.006, .010])], 'Matching at low': [np.array([low_[0], 0]), np.array([0, low_[1]])]}
table = TEX[TEX.index(r'\label{tab:errors}'):]; table = table[:table.index(r'\end{table}')]
for k, v in rows.items():
    line = next((l for l in table.split('\n') if l.startswith(k)), ''); want = [float(x) for x in re.findall(r'\\[pm][mp]([\d.]+)', line)]; have = quadr(v)
    check(f'error row {k}', all(near(p, q, 2) for p, q in zip(have, want)) and len(want) == 3, f'{have.round(3)} {want}')
th = np.sqrt(sum(quadr(v)**2 for k, v in list(rows.items())[2:])); check('theory 0.2, 0.4, 0.2', all_near(th, (.2, .4, .2), 1), str(th.round(3)))
check('m_H - 1.80 M_t = -186.1 +- 0.6 +- 0.2, measured -185.6 +- 0.5, difference 0.5(8)', near(com(masses(o)), -186.1, 1) and near(math.sqrt(quadr(rows[r'$\alpha_s(M_Z)'])[2]**2 + th[2]**2 + (1.8 * .27)**2 + .11**2), .8, 1) and near(quadr(rows[r'$\alpha_s(M_Z)'])[2], .6, 1) and near(125.13 - 1.8 * 172.60, -185.6, 1) and near(math.hypot(1.8 * .27, .11), .5, 1), f'{com(masses(o)):.2f}')
top = rows[r'$y_t$ at $\MR$'][0]; check('m_H moves by 1.8 for each GeV of M_t', near(top[1] / top[0], 1.8, 1), f'{top[1] / top[0]:.3f}')
pct = th[0] / (top[0] / (100 * TOP)); check('theory error of the coefficient 0.2%, 0.003, all errors 0.6%', near(pct, .2, 1) and near(.01 * pct * 4 / 3, .003, 3) and near(100 * math.sqrt(.0037**2 + .0057**2 + .0029**2) / 1.332, .6, 1), f'{pct:.3f} {.01 * pct * 4 / 3:.4f}')
check('g_U^2 kappa = 0.0017', near(gU2 * K, .0017, 4))
am, m1, sq = S(gluon=3 + 6 * math.log(2)), S(gluon=0., d_quartic=3 * K * (2 * o['yq']**4 - o['yt']**4)), S(square=True)
check('a real amplitude 173.8, 126.8, y_t 1.4% larger; M_N in F 171.5, 122.8; F^2 changes lambda by 0.0007', all_near(masses(am), (173.8, 126.8), 1) and near(100 * (am['yt'] / o['yt'] - 1), 1.4, 1) and all_near(masses(m1), (171.5, 122.8), 1) and near(sq['lam'] - o['lam'], .0007, 4))


print('Worked examples and other work')
check('one loop: g_U/sqrt2 = 0.365, y_1 = 0.394, y_q = 0.485, y_t = 0.513, lambda < 2e-4, 166.8, 118.5', all_near((math.sqrt(2 * PI / raw['inv']), raw['y1'], raw['yq'], raw['yt']), (.365, .394, .485, .513), 3) and abs(raw['lam']) < 2e-4 and all_near(masses(raw), (166.8, 118.5), 1), f"{masses(raw)} {raw['lam']:.1e}")
check('higher loops 5.5, 5.6; thresholds 0.3, 0.3', all_near(np.subtract(masses(two), masses(raw)), (5.5, 5.6), 1) and all_near(np.subtract(masses(o), masses(two)), (.3, .3), 1), f'{np.subtract(masses(two), masses(raw)).round(3)} {np.subtract(masses(o), masses(two)).round(3)}')
q = full(alpha_s=.11873); check('alpha_s = 0.11873: 172.8, 124.5', all_near(masses(q), (172.8, 124.5), 1), f"{q['mt']:.2f} {q['mh']:.2f}")
def alone(v): x = run_sm(at_200(*v), 200., o['M'])(math.log(o['M'])); return [100 * (x[3] / (x[1] / math.sqrt(2)) - 1), 1e3 * x[6]]
q = fsolve(alone, [165., 118.], xtol=1e-9); check('the Standard Model alone up to M: 163, 109', all_near(q, (163, 109), 0), str(q.round(1)))

print('The variants')
V = {'Reference, measured gauge inputs': o, 'Leptons with': S(leptons=True), r'$\lambda_H=': S(quartic=PI / o['inv'], start=[math.log(7e10), math.log(2.7e16), 46.2, 172.8, 141.]), r'$y_t=\yq$': S(rule='same'), 'No factor': S(trace=3.),
     r'Factor $\frac43$': S(ratio=4 / 3 / math.sqrt(2), rule='same', start=[math.log(8e10), math.log(2.5e16), 46.1, 185., 150.]), r'$\yq=\yo=g_U$': S(ratio=1.), r'$y_\nu=0$': S(y_nu=0.)}
def shifted(change):          # the coupling of the top quark at M_WR with another content of the sum
    p = o
    for _ in range(8): d_ = change(p); p = S(d_top=d_ / (3 * p['yt'] - d_))
    return p
V['Small couplings'] = shifted(lambda p: 3 * p['yb'] + p['ytau'] + p['ynu'])
y0 = 1.196 * o['ytau'] / 1.416; V['Three families'] = shifted(lambda p: -(3 * y0 * (.20135 + .00073 + .01852 + .00146) + (.0588 + .0003) * o['ytau'] + .541 / 1.307 * o['ynu']))          # chapters 13 and 14
check('three families in the sum: 0.6 and 1.1 lower', all_near(np.subtract(masses(o), masses(V['Three families'])), (.6, 1.1), 1))
saved, place = module.LR, LR_NAMES.index('q')
module.LR = [(o_, c_ * np.array([{2: .5, 3: .25}.get(int((r_ == place).sum()), 1.) for r_ in f_]) if n_ == 'lam' else c_, f_) for n_, (o_, c_, f_) in zip(LR_NAMES, saved)]; V['Two families'] = S(); module.LR = saved
table = TEX[TEX.index(r'\label{tab:variants}'):]
for k, v in V.items():
    line = next(l for l in table.split('\n') if l.startswith(k)); want = [float(x) for x in re.findall(r'& ([\d.]+)', line)]; check(f'variant {k}', all_near(masses(v), want, 1) and len(want) == 2, f"{v['mt']:.3f} {v['mh']:.3f} {want}")
e1 = lambda ms, k: -2 * sum(math.sqrt(k * k + x) for x in ms); check('at fixed sum of m^2 two families have the lower energy, at fixed sum of m one', all(e1((.5, .5), k) < e1((1, 0), k) and e1((.25, .25), k) > e1((1, 0), k) for k in np.geomspace(.01, 100, 25)))
check('quadratic terms -0.0026 M_3^2', near(K * 4 * PI / N2 * (4.5 - 6), -.0026, 4))

g1, g2 = np.linspace(math.log(200), R, 60), np.linspace(R, X, 60)
json.dump(dict(above=[float(P0[3]), float(P0[4])], R=R, X=X, U=o['inv'], sm=[list(map(float, [x, *f(x)])) for x in g1], lr=[list(map(float, [x, *h(x)])) for x in g2], centre=list(map(float, masses(o))), alpha=[list(map(float, masses(lo))), list(map(float, masses(hi)))], leptons=list(map(float, masses(V['Leptons with']))),
               line=[[d_, *map(float, masses(S(d_top=d_)))] for d_ in (-.03, -.02, -.01, 0, .01, .02)], cov=sum(np.outer(v, v) for vs in rows.values() for v in vs).tolist()), open(os.path.join(HERE, 'numbers.json'), 'w'))
print(f'\n{sum(done)} of {len(done)}')
