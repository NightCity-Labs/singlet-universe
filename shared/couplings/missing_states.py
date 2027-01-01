"""The states that are missing below 1/R_3: where they leave the loops, and the thresholds of all couplings that follow.

Between two sites of the same type the exchange that is the force acts in the frames of level 2 with (alpha/R_2) (P - 1/2) for each pair of spins. It raises
the triplet of two spins above their singlet by 2 alpha/R_2 = (4/3) M_3. This is the mass of the turned states, the six scalars and three of the four fermions
of a vector. The fourth fermion turns nothing and has no mass, and only the numbers of the spins exclude it. Between sites of different type there is no force,
and the numbers alone exclude the states. Pairs of states that only the numbers exclude are there above the total energy 1/R_3. The six vectors between quarks
and leptons have the mass M_3 = (3/2) alpha/R_2. python3 missing_states.py prints the results (half a minute)."""
import itertools, math, os, sys
import numpy as np
from scipy.optimize import fsolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from couplings import solve, down, run_sm, at_200, neutrino, inverse, PI, K

M3 = 1.220890e19 / (4 * math.sqrt(PI) / 3)**7
N2 = 128 * PI**2 / 27
TURNED, SIX, END = 4 / 3, 1., 1.                                             # masses of the turned states and of the six vectors, end of the pairs that only the numbers exclude, in units of M_3
SPIN_1 = (.066, .020, .020, .066)                                            # of this, the loops of a turned state beside a massless one and a vector between unlike sites
SECOND = (.069, -.002, -.002, .038)                                          # second loop at M_3 in 1/alpha_i. Passed as extra where it is used

# the 1024 states: entry (a, b) of the matrix, filled modes, charge Q, weight in the running
QG, MODES, NAMES = (0, 0, 0, 0, 1, 1, -1, -1), (1, 1, 1, -3), ('B', 'L', 'R', '3')
GEN = {'B': np.array([1, 1, 1, -3, 0, 0, 0, 0]) / math.sqrt(24), 'L': np.array([0, 0, 0, 0, .5, -.5, 0, 0]), 'R': np.array([0, 0, 0, 0, 0, 0, .5, -.5]), '3': np.array([.5, -.5, 0, 0, 0, 0, 0, 0])}
CASIMIR, HIGGS = {'B': 0, 'L': 2, 'R': 2, '3': 3}, {'B': 0, 'L': 1 / 6, 'R': 1 / 6, '3': 0}
CONSTANT = {0.: 4 / 3, .5: 5 / 6, 1.: 32 / 33}                              # pairs of massless states above the energy Omega act like a field of the mass Omega e^-constant; the last one makes a set of sixteen cancel
STATES = []                                                                  # kind, weight in the running, squared charges
for a_, b_ in itertools.product(range(8), repeat=2):
    for f_ in itertools.product((0, 1), repeat=4):
        spin, charge = abs(sum(f_) / 2 - 1), QG[a_] - QG[b_] + sum(x * y for x, y in zip(MODES, f_))
        alike, six, turned = QG[a_] == QG[b_], (a_ == 3) != (b_ == 3) and max(a_, b_) < 4, sum(f_[:3]) in (1, 2)
        kind = 'turned' if alike and turned else 'six' if six and spin == 1 else 'light' if charge == 0 and (spin == .5 or alike) else 'numbers'
        STATES.append((kind, spin, (-1)**int(2 * spin) * 2 * (1 / 12 - spin**2), {g: (v[a_] - v[b_])**2 for g, v in GEN.items()}))


def gauge(turned=TURNED, end=END, six=SIX):
    """Delta_i = 1/alpha - 1/alpha_i(M_3) for the MS-bar couplings of the light fields: a massive state counts with the logarithm of its mass, a massive vector with its third state with 21/22 of its weight"""
    log = {'turned': lambda s: math.log(turned), 'six': lambda s: 21 / 22 * math.log(six), 'numbers': lambda s: math.log(end) - CONSTANT[s]}
    return np.array([(sum(b * q[g] * log[kind](spin) for kind, spin, b, q in STATES if kind != 'light') + HIGGS[g] * (4 / 3 - math.log(end)) - CASIMIR[g] / 6) / (2 * PI) for g in NAMES])


def equivalent_end(turned=TURNED):
    """the total energy, in units of 1/R_3, at which all sixteen states of the entries between sites of the same type would have to end to change the gauge couplings as much: (11/3) ln c - 32/9 = 3 ln m - 5/9"""
    return (math.e * turned)**(9 / 11)


LINE = 5 / 2                                                                 # end of the pairs with a missing state on the line of a quark, in units of 1/R_3


def yukawa(turned=TURNED, end=END, six=SIX, line=LINE):
    """corrections of y_q and y_1 at M_3 in units of g^2/16 pi^2, from all loops with a missing state. The frame that holds a pair on the line of a quark holds the spin of
    the quark as well, 3/2, and the pair costs 1 more. All pairs with a missing state begin there, also those with a turned state, whose mass is smaller. The
    light field has no spin, and its pairs begin at end. Only the light vectors and the six between quarks and leptons tell the two apart, by 5/2"""
    pair = lambda e: 2 - 2 * math.log(e); common = 5 + 4 * math.log(turned / line) - 2 * (turned / line)**2 - 55 / 8 * pair(line) + 1 / 2 * pair(end) - 3 / 4
    return tuple(common + c + x * (7 / 2 - 6 * math.log(six)) for c, x in ((11 / 8, 1 / 2), (3 / 8, 3 / 2)))


def count_on_a_line(line, end=END, xi=None, six=SIX):
    """the same two numbers if only the massless pairs on the line of a quark begin at the total energy line, and those with a turned state where their mass ends them. xi: mass of the scalars between sites of type L and R if it counts there"""
    pair = lambda e: 2 - 2 * math.log(e); scalars = -2 * pair(line) if xi is None else 4 * math.log(xi) - 5 / 4
    common = 3 + scalars - 39 / 8 * pair(line) + 1 / 2 * pair(end) - 3 / 4
    return tuple(common + c + x * (7 / 2 - 6 * math.log(six)) for c, x in ((11 / 8, 1 / 2), (3 / 8, 3 / 2)))


def quartic(end=END, alpha=1 / N2):
    """lambda_H at M_3 in the MS-bar scheme for lambda_H = 0 without loops. h adds the same to the squared mass of all sixteen states of an entry, so that the turned scalars and fermions cancel
    whatever their mass is. For each of the three vectors 4 - 6 ln(end) is left in units of x^2/64 pi^2. This is +3 g^4/16 pi^2, against -3 g^4/16 pi^2 from the quarks"""
    return (4 * PI * alpha)**2 * K * (-3 * (1 - math.log(end)) + 3 / 4 * (4 - 6 * math.log(end)))


def value(turned=TURNED, end=END, alpha=1 / N2):
    """the expectation value at M_3 in the Landau gauge over the one before the loops act. The quark loops of h end at the energy end. The four fermions of an entry cancel the loops of
    the vectors in equal parts, three with the mass m, ln m - 1/4 for a massive and a massless line, and one in pairs above end, ln(end) - 1"""
    start = 3 / 4 * (math.log(turned) - 1 / 4) + 1 / 4 * (math.log(end) - 1)
    return 1 - 3 * 4 * PI * alpha * K * (1 - math.log(end) + 3 / 2 * start)


HN, T = 1 / math.sqrt(math.e), 1 / (12 * PI)                                 # M_N = M_WR/sqrt e, chapter 11
LOOPS, VLOOPS = .0013, -.0007                                                 # one-loop corrections at M_WR beside the gluon, of y_t and of the expectation value


def full(turned=TURNED, end=END, six=SIX, extra=(0., 0., 0., 0.), line=LINE, **k):
    """the solution of the five conditions with the thresholds of all missing states. extra: further shifts of the 1/alpha_i"""
    k.setdefault('heavy', HN); lam = k.pop('quartic', 0.); k['d_top'] = (1 + LOOPS) * (1 + k.get('d_top', 0.)) - 1
    return solve(gauge=tuple(np.array([4, 0, 0, 1]) * T - gauge(turned, end, six) + extra), leptoquark=yukawa(turned, end, six, line), quartic=quartic(end) + lam, **k)


RHO, MP = 4 * math.sqrt(PI) / 3, 1.220890e19
MR11 = math.sqrt(math.e / 3) * MP / RHO**22                                  # the right-handed W of chapter 11
ALPHA_MZ, S2_MZ = 127.944, .23122                                            # 1/alpha and sin^2 theta_W at M_Z, MS-bar, measured


def from_above(turned=TURNED, end=END, six=SIX, inv=N2, M=M3, MR=MR11, d_top=0., extra=(0., 0., 0., 0.), quart=0., shift=(0., 0.), line=LINE, contained=1.):
    """the Standard Model from the unified coupling, 1/R_3 and the mass of the right-handed W: M_t, m_H, alpha_s, sin^2 theta_W and 1/alpha at M_Z.
    Measured are only the small couplings of the bottom quark, the tau and the neutrino and the unit of energy at low energies. contained: how much of the small couplings
    is missing in the strength of the condensed spins (chapter 12, Lemma on one spin at a vertex)"""
    start = [math.log(MR), math.log(M), inv]
    h = down(start, gauge=tuple(np.array([4, 0, 0, 1]) * T - gauge(turned, end, six) + extra), leptoquark=yukawa(turned, end, six, line), quartic=quartic(end, 1 / inv) + quart, shift=shift)
    b = h(start[0]); nu, q = neutrino(MR, HN), b[4]**2; ref = at_200(172.6, 125.13)
    one = .6 * inverse(b[2]) + .4 * inverse(b[0]) - 1.2 * T

    def miss(v):
        a = run_sm(np.array([v[0], v[1], v[2], v[3], ref[4], ref[5], v[4]]), 200., MR)(start[0])
        top = (4 * b[5] * (1 - 4 / 3 * b[3]**2 * K) - contained * (3 * a[4] + a[5] + nu)) / 3 * (1 + LOOPS) * (1 + d_top); e = top**2 - q
        return [inverse(a[0]) - one, inverse(a[1]) - inverse(b[1]), inverse(a[2]) - inverse(b[3]), (a[3] / top - 1) * 100, (a[6] - b[6] + 6 * K * e * (q + e)) * 1e3]
    v = fsolve(miss, [ref[0], ref[1], ref[2], ref[3], ref[6]], xtol=1e-11); assert max(map(abs, miss(v))) < 1e-6
    low = lambda p: [(at_200(p[0], p[1], alpha_s=p[2])[i] / x - 1) * 100 for i, x in ((3, v[3]), (6, v[4]), (2, v[2]))]
    mt, mh, a_s = fsolve(low, [172.6, 125., .118], xtol=1e-11)
    one, two = .6 * (1 - S2_MZ) * ALPHA_MZ + inverse(v[0]) - inverse(ref[0]), S2_MZ * ALPHA_MZ + inverse(v[1]) - inverse(ref[1])
    sm = run_sm(np.array([v[0], v[1], v[2], v[3], ref[4], ref[5], v[4]]), 200., MR)
    return dict(mt=mt, mh=mh, alpha_s=a_s, s2=two / (one / .6 + two), alpha=one / .6 + two, sm=sm, lr=h, gB=b[0], gR=b[2], yq=b[4], lam_up=b[6])


def quartic_from_the_condensate(o):
    """lambda_H above M_WR for the couplings o there, if two spins of the condensate do not interact at mu_0 = M_WR/sqrt e (chapter 11) and each state of forces and matter leaves m^4 (ln(m^2/mu_0^2) - 3/2)/64 pi^2.
    The change of the quarks' couplings at M_WR adds the same to it as to the value from M_3"""
    gy2 = 1 / (1 / o['gR']**2 + 1 / (1.5 * o['gB']**2)); D = 1 + gy2 / o['gR']**2
    return (o['gR']**4 / 4 * (2 + D * D) - 24 * o['yq']**4) / (64 * PI**2)


def agreed(model=full, miss=0., **k):
    """a test of the count: the solution with the start of both couplings for which the quartic coupling from M_3 is the one of the condensate, plus miss. start: that of a quark in units of g^2/16 pi^2"""
    f = lambda x: (lambda o: o['lam_up'] - quartic_from_the_condensate(o) - miss)(model(shift=(x, x), **k))
    x, y = 0., f(0.); u = -y / 2e-4; v = f(u)
    for _ in range(12):
        if abs(v) < 1e-9: break
        x, y, u = u, v, u - v * (u - x) / (v - y); v = f(u)
    return dict(model(shift=(u, u), **k), start=yukawa(**{n: k[n] for n in ('turned', 'end', 'six', 'line') if n in k})[0] + u)


if __name__ == '__main__':
    print('Delta', gauge().round(4), 'yukawa', np.round(yukawa(), 3), 'lambda', round(quartic(), 5), 'value', round(value(), 5), 'equivalent end', round(equivalent_end(), 3))
    show = lambda n, o: print(f"{n:34s} 1/a {o['inv']:.2f}  M {o['M']:.3g}  MWR {o['MR']:.3g}  Mt {o['mt']:.2f}  mH {o['mh']:.2f}  {o['mh'] - 1.8 * o['mt']:.2f}")
    show('six vectors alone', solve(heavy=HN)); show('all missing states', full())
    for s in (.1171, .1189): show(f'alpha_s = {s}', full(alpha_s=s))
    for m in (1., 2.): show(f'turned states at {m:.0f} M_3', full(m))
    for v in (.9, 1.1): show(f'numbers from {v} M_3 on', full(end=v))
    for x in (.95, 1.05, 4 / 3): show(f'six vectors at {x:.2f} M_3', full(six=x))
    for k in ({}, dict(turned=1.), dict(turned=2.), dict(end=.9), dict(end=1.1), dict(six=4 / 3), dict(d_top=.014), dict(d_top=-.014)): print('from above', k, {n: round(float(x), 4) for n, x in from_above(**k).items() if n not in ('sm', 'lr')})
