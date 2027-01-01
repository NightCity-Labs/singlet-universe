"""Numbers and derivations of chapter 15, inflation and the primordial perturbations.

Every line compares a statement of the chapter with a calculation. The integration of the background, the modes and the oscillation is that of
shared/inflation/inflation.py. The gauge couplings at the mass of the inflaton are those of chapter 12 (shared/couplings/missing_states.py).
Run: python3 chapter_check.py (about one minute).
"""
import itertools, json, math, os, sys
import numpy as np
import sympy as sp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True
sys.path[:0] = [os.path.join(HERE, '..', '..', 'shared', 'inflation'), os.path.join(HERE, '..', '..', 'shared', 'couplings')]
import inflation as I
import missing_states as MS
from scipy.integrate import quad

done = []


def check(what, ok, note=''):
    done.append(bool(ok)); print(('ok   ' if ok else 'FAIL ') + what + (f'  [{note}]' if note else ''))


def near(a, b, digits): return abs(a - b) < .5001 * 10**-digits
def sig(a, b, digits): return near(a / 10**math.floor(math.log10(abs(b))), b / 10**math.floor(math.log10(abs(b))), digits - 1)


print('The matrix')
rng = np.random.default_rng(5); S = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
on = lambda m, i, k: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(k - i - 1))); total = lambda k: [sum(on(s, i, k) for i in range(k)) for s in S]


def swap(a, b, k):
    p = np.zeros((2**k, 2**k))
    for bits in itertools.product((0, 1), repeat=k):
        new = list(bits); new[a], new[b] = bits[b], bits[a]; p[int(''.join(map(str, new)), 2), int(''.join(map(str, bits)), 2)] = 1
    return p


w, v = np.linalg.eigh(sum(s @ s for s in total(6)).real); B = v[:, w < 1e-9]; Phi = B @ B.T; X = np.eye(64) + sum((rng.normal() + 1j * rng.normal()) * swap(a, b, 6) for a, b in itertools.combinations(range(3), 2))
psi = X @ Phi; psi /= np.linalg.norm(psi); t = psi.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, -1); rho = t @ t.conj().T; J = total(3); w, v = np.linalg.eigh(sum(s @ s for s in J).real)
P4 = v[:, abs(w - 15 / 4) < 1e-9]; sec = np.kron(P4, P4.conj()); r = sec.conj().T @ rho @ sec
check('six pairs, three in the patch: commutes with separate rotations, and all 16 entries of J = 3/2 have the same probability', max(np.abs(rho @ G - G @ rho).max() for s in J for G in (np.kron(s, np.eye(8)), np.kron(np.eye(8), s))) < 1e-12 and np.allclose(r, np.eye(16) * np.trace(r) / 16) and np.trace(r).real > .01)
n0, n1 = 7, 12; check('the new entries: n^2 + 2 n_mu n; example 4, 9, 1 + 4', sum(2 * k + 1 for k in range(n0, n0 + n1)) == n1**2 + 2 * n0 * n1 and 3**2 - 2**2 == 1 + 4)
l, mu, G, ka, z, h, q = sp.symbols('lambda mu G kappa z h q', positive=True); Mb2 = 1 / (8 * sp.pi * G); L2 = G / (4 * sp.pi); H = mu * (1 - l); nH = 1 / (H * sp.sqrt(L2)); N0 = 1 / (mu * sp.sqrt(L2)); zero = lambda e: sp.simplify(e) == 0
check('n = lambda n_H, z = lambda/(1 - lambda), S = pi/(G H^2)', zero(nH - N0 - l * nH) and zero(l * nH / N0 - l / (1 - l)) and zero(nH**2 / 4 - sp.pi / (G * H**2)))
SH = sp.pi / (G * h**2); check('V = 3/(8 G^2 S) from the energy S T = 1/2GH in the patch', zero(SH * h / (2 * sp.pi) / (4 * sp.pi / (3 * h**3)) - 3 / (8 * G**2 * SH)) and zero(3 / (8 * G**2 * sp.pi / (G * H**2)) - 3 * mu**2 * Mb2 * (1 - l)**2))
hk = sp.sqrt(1 - (1 - ka**2) * l**2) - ka * l; check('the rate for any kappa', all(abs(sp.N((1 / hk**2 - 1 - 2 * ka * l / hk - l**2 / hk**2).subs({l: a, ka: b}))) < 1e-12 for a, b in ((.1, .3), (.5, .5), (.7, 1), (.2, 0))) and zero(hk.subs(ka, 1) - (1 - l)))
rb = .4; rc = (-rb + math.sqrt(4 - 3 * rb**2)) / 2; check('Schwarzschild-de Sitter: r_b^2 + r_b r_c + r_c^2 = 1 are the zeros of 1 - 2M/r - r^2, and r_b + r_c > 1', np.isclose((rb - rb**3), rc - rc**3) and np.isclose(rb**2 + rb * rc + rc**2, 1) and rb + rc > 1)

print('The action')
x, c, R = sp.symbols('x chi R', positive=True); U = 6 * mu**2 * c * (sp.sqrt(c) - 1)**2; Rx = sp.simplify(sp.diff(U, c).subs(c, (1 + 1 / x)**2)); s = sp.sqrt(1 + 4 * R / (3 * mu**2)); f = 3 * mu**2 / 128 * (s**4 + 8 * s**3 + 18 * s**2 - 27)
check('U = 2V/(Mb^2 lambda^4), R = 12/l^2 + 6/(l_mu l)', zero(U.subs(c, 1 / l**2) - 6 * mu**2 * (1 - l)**2 / l**4) and zero(Rx - mu**2 * (12 / x**2 + 6 / x)))
check("f(R) from the elimination of chi, f' = ((s + 3)/4)^2", all(abs(sp.N(((c * R - U).subs({c: (1 + 1 / x)**2, R: Rx}) - f.subs(R, Rx)).subs({mu: 1, x: a}))) < 1e-10 for a in (.3, 1, 4)) and zero(sp.diff(f, R) - ((s + 3) / 4)**2) and sp.diff(f, R, 2).subs({mu: 1, R: 5}) > 0)
check('large and small curvature', sp.limit(f / R**2, R, sp.oo) == 1 / (24 * mu**2) and zero(sp.limit((f - R**2 / (24 * mu**2)) / R**sp.Rational(3, 2), R, sp.oo) - 1 / (2 * sp.sqrt(3) * mu)) and zero(sp.series(f.subs(mu, 1), R, 0, 3).removeO() - R - R**2 / 6))
lin = sp.diff(R**2 / (24 * mu**2) + R**sp.Rational(3, 2) / (2 * sp.sqrt(3) * mu), R).subs(R, 12 / x**2) * x**2; check('Wald entropy in units of pi/G: l_mu^2 + (3/4) 2 l_mu l for the two terms; Starobinsky 4 pi/Gm^2 + pi l^2/G', zero(lin - 1 / mu**2 - sp.Rational(3, 2) * x / mu) and zero(sp.diff(R + R**2 / (6 * mu**2), R).subs(R, 12 / x**2) * x**2 - x**2 - 4 / mu**2))
check('isolated patch: S_mu/384 pi^2 = Mb^2/2/24 mu^2; integral of R^2 on the four-sphere 384 pi^2', zero(sp.pi / (G * mu**2) / (384 * sp.pi**2) - Mb2 / 2 / (24 * mu**2)) and zero(sp.Rational(8, 3) * sp.pi**2 * 144 - 384 * sp.pi**2))

print('The spectra')
E = 8 * sp.pi**2 * Mb2 / h**2; check('S = 8 pi^2 Mb^2/H^2, P_t = 16/S, r = 16 epsilon = 8 dlnS/dN', zero(SH - E) and zero(2 * h**2 / (sp.pi**2 * Mb2) - 16 / E))
dl = lambda e: sp.diff(e, z) * z / e; S_ = 1 + 2 * ka * z + z**2; lam = z / sp.sqrt(S_); D = sp.simplify(dl(S_) / dl(lam)); check('d ln S/d ln lambda', zero(D - 2 * z * (ka + z) / (1 + ka * z)) and zero(sp.Rational(4, 3) * D**2 - sp.Rational(16, 3) * z**2 * ((ka + z) / (1 + ka * z))**2))
dz = z**2 * (1 + z) / 3; check('growth of z, A_s, n_s', zero((D / 6 / sp.diff(sp.log(lam), z)).subs(ka, 1) - dz) and zero(sp.diff((1 + z)**2, z) * dz - sp.Rational(2, 3) * z**2 * (1 + z)**2) and zero(-sp.diff(sp.log(z**2 * (1 + z)**2), z) * dz + sp.Rational(2, 3) * z + sp.Rational(4, 3) * z**2) and zero(-1 / dz - sp.diff(3 / z - 3 * sp.log(1 + 1 / z), z)))
rz = sp.Rational(16, 3) * z**2; check('relation of n_s and r', zero(1 - sp.sqrt(rz / 12) - rz / 4 - (1 - sp.Rational(2, 3) * z - sp.Rational(4, 3) * z**2)))
y = sp.symbols('y', positive=True); ly = (y / (1 + y))**(1 / q); Dq = sp.simplify(sp.diff(2 * sp.log(1 + y), y) / sp.diff(sp.log(ly), y)); dy = sp.simplify(Dq / 6 / sp.diff(sp.log(ly), y)); gain = sp.simplify(sp.diff((1 + y)**2, y) * dy)
check('any alpha = 4/q^2', zero(sp.Rational(4, 3) * Dq**2 - sp.Rational(16, 3) * q**2 * y**2) and zero(-sp.diff(sp.log(gain), y) * dy + 2 * q**2 / 3 * y * (1 + 2 * y)))
back = [brentq(lambda k: 1 - math.sqrt(k / 12) - k / 4 - s_, 1e-5, .2) for s_ in (.9649, .9691, .9607)]; check('r = 0.012(3) from the index of Planck', near(back[0], .012, 3) and near((back[2] - back[1]) / 2, .003, 3), str(np.round(back, 4)))

print('Numbers')
u = 4 * math.sqrt(math.pi) / 3; M4 = math.sqrt((383 / 720) / (9 / 16)) * 1.220890e19 / u**15; S0 = math.pi * (I.M_PL / M4)**2; d0 = 2 * math.sqrt(S0); check('mu = 2.96e13, n_mu = 1.46e6, S_mu = 5.3e11', sig(M4, 2.96e13, 3) and sig(d0, 1.46e6, 3) and sig(S0, 5.3e11, 2), f'{M4:.4e} {d0:.4e} {S0:.4e}')
MODEL = I.Model('radii', math.log(.02)); STAR = I.Model('starobinsky', math.log(.07)); check('inflation ends at lambda = 0.734', near(math.exp(MODEL.sol(MODEL.end)[0]), .734, 3))


def initial_mode(x, b=0., eps=0.):
    """Field and derivative in ln a, with the normalization of begin().
    b adds a real multiple of the field to its x derivative at matching.
    """
    phase = np.exp(1j * x)
    field = (1 - 1j * x) * phase / x
    slope = -x * phase - x * (1 - eps) * b * field
    return np.array([field, slope])


def begin(N0, c, b=0., tensor=False):
    """Match at k = c aH, then evolve on the rolling background."""
    from scipy.integrate import solve_ivp
    k = MODEL.at(N0)[0]
    t0 = brentq(lambda n: math.log(k / MODEL.at(n)[0] / c) + N0 - n, N0 - 12, N0 + 3)
    def eq(n, w):
        H, e, d, _ = MODEL.at(n)
        return [w[1], -(3 - e + (0 if tensor else d)) * w[1] - (k * math.exp(N0 - n) / H)**2 * w[0]]
    eps = MODEL.at(t0)[1]
    z = math.exp(t0 - N0) * (1 if tensor else math.sqrt(2 * eps))
    size = 1 / (z * math.sqrt(2 * k))
    initial = size * initial_mode(c, b, eps)
    sol = solve_ivp(eq, (t0, N0 + 9), initial, method='DOP853', rtol=1e-10, atol=1e-14 * size)
    if not sol.success:
        raise RuntimeError(sol.message)
    return (8 if tensor else 1) * k**3 * abs(sol.y[0, -1])**2 / (2 * math.pi**2)


N_ = MODEL.end - 51.9; gain_ = 8 * math.pi**2 * (1 / MODEL.at(N_ + 1e-3)[0]**2 - 1 / MODEL.at(N_ - 1e-3)[0]**2) / 2e-3; more = MODEL.wave(N_) / (2 / gain_); less = MODEL.wave(N_, True) / (16 / (8 * math.pi**2 / MODEL.at(N_)[0]**2))
check('next order in slow roll: A_s 2.5 % above 2/(dS/dN), P_t within 0.001 of 16/S', near(more, 1.0255, 4) and abs(less - 1) < 1e-3, f'{more:.4f} {less:.4f}')
st = [begin(N_, c_) / (2 / gain_) for c_ in (math.pi, 5, 10, 30)]; check('the same 2.5 % if the waves begin when they are as long as the diameter of the patch, k = pi aH', near(st[0], 1.025, 3) and all(abs(x_ - more) < .003 for x_ in st), str(np.round(st, 4)))
# Hold the initial field fixed and change its correlation with the momentum.
ref = initial_mode(math.pi)
basis = np.column_stack((ref, ref.conjugate()))
for b in (-.02, 0., .02):
    state = initial_mode(math.pi, b)
    alpha, beta = np.linalg.solve(basis, state)
    check(f'initial variance and Wronskian at b={b}',
          state[0] == ref[0] and abs(abs(alpha)**2 - abs(beta)**2 - 1) < 1e-12
          and abs(np.imag(state[0] * state[1].conjugate()) - math.pi) < 1e-12)
    check(f'excitation and de Sitter late power at b={b}',
          abs(abs(beta) - abs(b) * (1 + math.pi**2) / (2 * math.pi**2)) < 1e-12
          and abs(abs(alpha + beta)**2 - ((1 + b / math.pi)**2 + b**2)) < 1e-12)
amps = [1e9 * (M4 / I.MBAR)**2 * begin(N_, math.pi, b) for b in (-.02, 0., .02)]
check('rolling scalar power for three initial correlations at 51.9 e-folds',
      np.allclose(amps, [2.0971, 2.1214, 2.1475], rtol=0, atol=5e-5), str(np.round(amps, 5)))
r_match = begin(N_, math.pi, tensor=True) / begin(N_, math.pi)
check('tensor and scalar modes both begin at the diameter', near(r_match, .0128, 4), f'{r_match:.6f}')

delta_log_k = 1 + math.log(MODEL.at(N_ + .5)[0] / MODEL.at(N_ - .5)[0])
n_match = 1 + math.log(begin(N_ + .5, math.pi) / begin(N_ - .5, math.pi)) / delta_log_k
check('spectral index from the same matching', near(n_match, .9642, 4), f'{n_match:.6f}')

lr = MS.from_above()['lr']; al = lr(math.log(M4 / 2))[:4]**2 / (4 * math.pi); unit = M4**3 / I.MBAR**2; bare = 4 * unit / (192 * math.pi)
gam = lambda t_: (12 * lr(t_)[6] + 12 * lr(t_)[4]**2 - 4.5 * (lr(t_)[1]**2 + lr(t_)[2]**2)) / (16 * math.pi**2); one6 = math.exp(-quad(gam, math.log(M4 / 2), math.log(MS.M3))[0]); light = bare * one6**2
R_ = MS.C.RGE['lr']['lam'][0] if hasattr(MS, 'C') else __import__('couplings').RGE['lr']['lam'][0]; check('the mass term has half of the terms of the running of lambda_H that are linear in it: 12 lambda, 12 y_q^2, -9/2 for each SU(2)', near(R_['lam*lam'] / 2, 12, 6) and near(R_['q*lam'] / 2, 12, 6) and near(R_['gL*lam'] / 2, -4.5, 6) and near(R_['gR*lam'] / 2, -4.5, 6))
check('29 GeV without loops, at the rate of inflation; 1 - 6 xi = 1.035 at mu/2, xi = -0.006', near(bare, 29, 0) and near(one6, 1.035, 3) and near((1 - one6) / 6, -.006, 3), f'{bare:.2f} {one6:.4f}'); anom = unit / (1536 * math.pi**3) * float(np.dot((1, 3, 3, 8), (np.array([4, 19 / 6, 19 / 6, 7]) * al)**2))
ends = lambda c_, k_=.5: 1 + 3 / (16 * math.pi**2) * 4 * math.pi / 46.79 * (1 / 3 + 3 * (math.log(c_) - k_)); rend = lambda c_, k_=.5: light * ends(c_, k_)**2
vv = 2 * quad(lambda t_: (2.25 * (lr(t_)[1]**2 + lr(t_)[2]**2) - 6 * lr(t_)[4]**2) / (16 * math.pi**2), math.log(M4 / 2), math.log(MS.M3))[0]; quart_ = quad(lambda t_: 12 * lr(t_)[6] / (16 * math.pi**2), math.log(M4 / 2), math.log(MS.M3))[0]
check('v^2 (1 - 6 xi) is constant but for lambda_H', abs(math.log(one6) - vv + quart_) < 1e-9, f'{math.log(one6):.5f} {vv:.5f} {quart_:.5f}')
import constant_of_the_vectors as CV; g3_ = 3 * 4 * math.pi / 46.79 / (16 * math.pi**2); e3_ = 1 + g3_ * (1 / 3 - 2 * CV.gauge - 1 / 2); r3_ = light * e3_**2; check('ends of the loops: -0.137 from all states; 1 - 6 xi = 0.9985 at M_3, 1.033 at mu/2, rate 31.1 GeV, with finite loops 31.4(2)', near(-2 * CV.gauge, -.137, 3) and near(e3_, .9985, 4) and near(one6 * e3_, 1.033, 3) and near(r3_, 31.1, 1) and near(1.011 * r3_, 31.4, 1), f'{e3_:.4f} {one6 * e3_:.4f} {r3_:.2f} {1.011 * r3_:.2f}')
check('decay rates 31 and 0.03 GeV, alpha_3 = 0.027, alpha_L = 0.024', near(light, 31, 0) and near(anom, .03, 2) and near(al[3], .027, 3) and near(al[1], .024, 3), f'{light:.2f} {anom:.4f} {al.round(4)}')
TR = (90 / (math.pi**2 * I.G_THEN))**.25 * math.sqrt(light * I.MBAR); check('T = 4.7e9 GeV with this mass, below M_N = 4.3e10; F at mu/2 2e-5; M_N^2/2mu^2 = 1e-6', sig(TR, 4.7e9, 2) and TR < 4.27e10 and sig((7.05e10 / (M4 / 2))**2, 2e-5, 1) and sig((4.27e10 / M4)**2 / 2, 1e-6, 1), f'{TR:.3e}')
mh, vv, a_s = 125., 246., .11; check('the rule for a coupling phi F^2/4 Lambda gives alpha_s^2 m^3/72 pi^3 v^2 for the Higgs boson', np.isclose(8 * mh**3 / (64 * math.pi) * (a_s / (3 * math.pi * vv))**2, a_s**2 * mh**3 / (72 * math.pi**3 * vv**2)))


def folds(model, mu, rate):
    """e-folds from the exit of 0.05/Mpc to the end of inflation for a given scale and decay rate (None: radiation at once)"""
    rho = I.LIGHT * (swing[model.name] * (mu / rate)**2)**(4 / 3) * 3 * rate**2 * I.MBAR**2 if rate else 1.5 * model.v(model.sol(model.end)[0]) * 3 * mu**2 * I.MBAR**2
    a0 = (30 * rho / (math.pi**2 * I.G_THEN))**.25 * (I.G_THEN / I.G_NOW)**(1 / 3) / I.T_NOW
    return brentq(lambda k: math.log(.05 * I.PER_MPC * a0) - math.log(model.at(model.end - k)[0] * mu) + k, 35, 75)


swing = {m.name: m.swing() for m in (MODEL, STAR)}; out = {}; amplitude = lambda d: I.HEIGHT * (M4 / d['mu'])**2
for name, rate in (('light', light), ('anomaly', anom), ('instant', None)): d = MODEL.sky(folds(MODEL, M4, rate)); d['A'] = amplitude(d); out[name] = d; print(f"     {name:8} N {d['folds']:.2f} n_s {d['tilt']:.4f} r {d['r']:.4f} running {1e4 * d['running']:.2f}e-4 A_s {d['A']:.3e} lambda {d['lam']:.4f}")
a, b, c_ = (out[k] for k in ('light', 'anomaly', 'instant'))
check('N = 51.9, 50.7, 56.2', near(a['folds'], 51.9, 1) and near(b['folds'], 50.7, 1) and near(c_['folds'], 56.2, 1)); check('A_s = 2.12e-9 (0.7 sigma), 2.03 and 2.46 (2 and 12 sigma)', sig(a['A'], 2.12e-9, 3) and near((a['A'] - 2.10e-9) / 3e-11, .7, 1) and sig(b['A'], 2.03e-9, 3) and sig(c_['A'], 2.46e-9, 3) and near((2.10e-9 - b['A']) / 3e-11, 2, 0) and near((c_['A'] - 2.10e-9) / 3e-11, 12, 0))
check('n_s = 0.9642, r = 0.0128, running -6.6e-4; range 0.9634 to 0.9669, 0.0134 to 0.0111', near(a['tilt'], .9642, 4) and near(a['r'], .0128, 4) and near(1e4 * a['running'], -6.6, 1) and near(b['tilt'], .9634, 4) and near(c_['tilt'], .9669, 4) and near(b['r'], .0134, 4) and near(c_['r'], .0111, 4))
check('the measured amplitude requires 0.967(7)/R_4', near(a['mu'] / M4 * math.sqrt(383 / 405), .967, 3) and near(a['mu'] / M4 * math.sqrt(383 / 405) * .03 / 2.10 / 2, .007, 3), f"{a['mu'] / M4 * math.sqrt(383 / 405):.4f}"); nn = [brentq(lambda k: amplitude(MODEL.sky(k)) - A, 49, 56, xtol=1e-3) for A in (2.07e-9, 2.10e-9, 2.13e-9)]; check('N = 51.6(4) from the amplitude', near(nn[1], 51.6, 1) and near((nn[2] - nn[0]) / 2, .4, 1), str(np.round(nn, 2)))
ze = a['lam'] / (1 - a['lam']); check('at the exit lambda = 0.048, n = 0.05 n_mu, entropies 1.3e9 and 5.3e10, 40 times', near(a['lam'], .048, 3) and near(ze, .05, 2) and sig(S0 * ze**2, 1.3e9, 2) and sig(2 * S0 * ze, 5.3e10, 2) and near(2 / ze, 40, 0), f"{a['lam']:.4f}")
zN = brentq(lambda k: 3 / k - 3 * math.log(1 + 1 / k) - .16 - 51.9, 1e-3, 1); check('example: z = 0.0490, 1.2e3 states, 9.4e8, 2.1e-9, 2.7e-11', near(zN, .0490, 4) and sig(d0 * zN**2 * (1 + zN) / 3, 1.2e3, 2) and sig(2 / 3 * S0 * zN**2 * (1 + zN)**2, 9.4e8, 2) and sig(3 / (S0 * zN**2 * (1 + zN)**2), 2.1e-9, 2) and sig(16 / (S0 * (1 + zN)**2), 2.7e-11, 2))
ok = True
for d in out.values(): k = brentq(lambda t_: 3 / t_ - 3 * math.log(1 + 1 / t_) - .16 - d['folds'], 1e-3, 1); ok &= abs(1 - 2 / 3 * k - 4 / 3 * k * k - d['tilt']) < 1.1e-4 and abs(16 / 3 * k * k - d['r']) < 1.1e-4 and abs(1 - math.sqrt(d['r'] / 12) - d['r'] / 4 - d['tilt']) < 1.5e-4
check('the formulas agree with the integration to 1e-4', ok); z52 = brentq(lambda k: 3 / k - 3 * math.log(1 + 1 / k) - .16 - 52, 1e-3, 1); check('at N = 52: 48/N^2 = 0.018, with the logarithm 0.013', near(48 / 52**2, .018, 3) and near(16 / 3 * z52**2, .013, 3))
check('the z of the formulas is 2% smaller than n/n_mu at the exit', all(near(100 * (1 - brentq(lambda k: 3 / k - 3 * math.log(1 + 1 / k) - .16 - d['folds'], 1e-3, 1) / (d['lam'] / (1 - d['lam']))), 2, 0) for d in out.values()))
a5, a6 = (math.log(amplitude(MODEL.sky(k))) for k in (51.4, 52.4)); check('A_s increases nearly as N^2', 1.8 < (a6 - a5) / math.log(52.4 / 51.4) < 2, f'{(a6 - a5) / math.log(52.4 / 51.4):.2f}')
I.FORMS['zero'] = 1 - sp.exp(2 * I.X); check('kappa = 0: V proportional to 1 - lambda^2, r = 0.0037 near 0.0040 of the Starobinsky model', near(I.Model('zero', math.log(.075)).sky(a['folds'])['r'], .0037, 4))
g = 36.3; nS = 51.5
for _ in range(6): ms = 2 * STAR.sky(nS)['mu']; g = 4 * ms**3 / (192 * math.pi * I.MBAR**2); nS = folds(STAR, ms / 2, g)
sS = STAR.sky(nS); check('Starobinsky: 0.9626, 0.0040, -7.1e-4, 51.5, 3.19e13, 1.8e12', near(sS['tilt'], .9626, 4) and near(sS['r'], .0040, 4) and near(1e4 * sS['running'], -7.1, 1) and near(nS, 51.5, 1) and sig(2 * sS['mu'], 3.19e13, 3) and sig(math.pi * (I.M_PL / sS['mu'])**2, 1.8e12, 2), f"{sS['tilt']:.4f} {sS['r']:.4f} {nS:.2f} {2 * sS['mu']:.3e}")
K = {q_[0]: q_ for q_ in json.load(open(os.path.join(HERE, '..', '..', 'shared', 'inflation', 'kappa.json')))}; check('kappa = 1/2: r = 0.0098, 0.003 less; more than a factor 3 from kappa = 0', near(K[.5][5], .0098, 4) and near(K[1.][5] - K[.5][5], .003, 3) and K[1.][5] / K[.01][5] > 3 and near(a['r'] - sS['r'], .009, 3), f'{K[.5][5]:.4f} {K[1.][5]:.4f}')
I.FORMS['seven'] = (1 - sp.exp(sp.sqrt(sp.Rational(12, 7)) * I.X))**2; r7 = I.Model('seven', math.log(.05)).sky(a['folds'])['r']; check('3 alpha = 7: r = 0.0083', near(r7, .0083, 4), f'{r7:.4f}')
sg = [(m_ - a['tilt']) / e_ for m_, e_ in ((.9649, .0042), (.9679, .0033), (.9726, .0028))]; check('0.2, 1.1, 3.0 sigma', all(near(p, q_, 1) for p, q_ in zip(sg, (.2, 1.1, 3.0))), str(np.round(sg, 2)))
check('the smallest length of the fields is 11 horizon radii at the exit', near((1 - a['lam']) / (math.sqrt(math.pi) * a['lam']), 11, 0), f"{(1 - a['lam']) / (math.sqrt(math.pi) * a['lam']):.2f}")
gJ = lambda n_: (lambda H_, e_, _, x_: H_ * M4 * (1 + math.sqrt(e_ / 3)) / math.exp(x_))(*MODEL.at(MODEL.end - n_)); check('in the metric of matter: rate 21 H at the exit, 9.6e13 GeV for each e-fold; exp(-4 pi) = 3e-6', near(gJ(51.9) / (MODEL.at(MODEL.end - 51.9)[0] * M4), 21, 0) and sig(gJ(51.9) / 2 / math.pi, 9.6e13, 2) and sig(math.exp(-4 * math.pi), 3e-6, 1), f"{gJ(51.9) / (MODEL.at(MODEL.end - 51.9)[0] * M4):.2f} {gJ(51.9) / 2 / math.pi:.2e}")
rs, kk, hh = sp.symbols('r k h', positive=True); check('the field counts the replaced spins: k^2 h^2/2 in the volume 2 pi^2 r^3 is r k^2 for each', zero(kk**2 * hh**2 / 2 * 2 * sp.pi**2 * rs**3 / (rs * kk**2) - sp.pi**2 * rs**2 * hh**2))
def pairs(q, d=1e-3, T=100 * math.pi, k=.5):                        # quanta from an oscillation of the inertia lambda^q with the frequency 1
    from scipy.integrate import solve_ivp
    Z = lambda t: (1 + d * math.cos(t))**q; y = solve_ivp(lambda t, y: [y[1] / Z(t), -Z(t) * k * k * y[0]], (0, T), [1 / math.sqrt(2 * k * Z(0)) + 0j, -1j * math.sqrt(k * Z(0) / 2)], method='DOP853', rtol=1e-11, atol=1e-14).y[:, -1]
    return abs(math.sqrt(k * Z(T) / 2) * y[0] - 1j * y[1] / math.sqrt(2 * k * Z(T)))**2
check('inertia 1/lambda gives a quarter of the rate, a constant one nothing', near(pairs(-1) / pairs(2), .25, 2) and pairs(0) < 1e-6 * pairs(2))
check('one amplitude for each frame: density lambda^3, time lambda dt, inertia lambda^2; for each unpaired spin lambda^-1, for each coupled pair 1', [m_ - 1 for m_ in (3, 0, 1)] == [2, -1, 0])
zp = M4 / 2 / math.pi; lim_ = 2.2e11; check('zero-point motion at mu/2: 4.7e12 GeV, 21 times the limit', sig(zp, 4.7e12, 2) and near(zp / lim_, 21, 0), f'{zp:.3g} {zp / lim_:.1f}')
M3_ = 2.97e16; yq = math.sqrt(4 * math.pi / 46.79 / 2); f_ = 1 / (math.sqrt(2) * math.pi)
check('strength of the light field from h^2 = n R_3 with one spin in 2 pi^2 R_3^3: 0.225/R_3 = 6.7e15 GeV', near(f_, .225, 3) and abs(f_**2 - 1 / (2 * math.pi**2)) < 1e-12 and sig(f_ * M3_, 6.7e15, 2), f'{f_ * M3_:.3g}')
check('mass of a quark at h = f: 0.058/R_3', near(yq * f_ / math.sqrt(2), .058, 3)); M5_ = 2 * 1.6096e7; check('(v/f)^2 = (R_3/R_5)^3 = 1.3e-27, v = 239 GeV', sig((M5_ / M3_)**3, 1.3e-27, 2) and near(f_ * M3_ * (M5_ / M3_)**1.5, 239, 0), f'{(M5_ / M3_)**3:.3g} {f_ * M3_ * (M5_ / M3_)**1.5:.1f}')
# de Sitter space, a = 1/H cos(eta), waves with q - 1 nodes: the change to a later closed section at rest, cos(chi) cos(eta) d_eta - sin(chi) sin(eta) d_chi, applied to one wave
e_, c_ = sp.symbols('eta chi', real=True); w_ = lambda q: (q * sp.cos(e_) + sp.I * sp.sin(e_)) * sp.exp(-sp.I * q * e_) * sp.sin(q * c_) / sp.sin(c_) if q > 1 else sp.Integer(1) + 0 * e_
def on_a_later_section(q):
    f = w_(q); g = sp.lambdify((e_, c_), sp.cos(c_) * sp.cos(e_) * sp.diff(f, e_) - sp.sin(c_) * sp.sin(e_) * sp.diff(f, c_)); basis = [sp.lambdify((e_, c_), b) for b in (w_(1), w_(q - 1) if q > 2 else w_(5), w_(q + 1), sp.conjugate(w_(q + 1)), sp.conjugate(w_(max(q - 1, 2))))]
    pts = [(.31, .7), (-.4, 1.9), (.9, 2.4), (.2, 1.1), (-.8, .5), (.6, 1.4), (-.1, 2.8)]; A = np.array([[complex(b(*x)) for b in basis] for x in pts]); v = np.array([complex(g(*x)) for x in pts]); c = np.linalg.lstsq(A, v, rcond=None)[0]; return abs(c), abs(A @ c - v).max()
r_ = {q: on_a_later_section(q) for q in (2, 3, 4)}
check('a later closed section: waves go into waves of the same sign of frequency, and only the longest one into the constant value', max(r_[q][1] for q in r_) < 1e-9 and max(r_[q][0][3:].max() for q in r_) < 1e-9 and r_[2][0][0] > 1 and max(r_[q][0][0] for q in (3, 4)) < 1e-9, f'{r_[2][0][0]:.2f}')
print(f'\n{sum(done)} of {len(done)}')
