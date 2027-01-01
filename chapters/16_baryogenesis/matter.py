"""The excess of matter from three heavy neutrinos of equal mass that decay while the inflaton heats the universe. Used by chapter_check.py and figures.py; python3 matter.py prints the main results.

Units: the mass M of the heavy neutrinos is 1 unless GeV is written; time in 1/M.
Rates       one heavy neutrino of momentum p through the right-handed W: decay to three light particles, N l -> q q', N q -> l q', N l -> N l, with the quantum statistics of the bath
history     inflaton (nonrelativistic) and radiation, with the decay rate Gamma_phi
splitting   the difference of the three masses from the loops of the leptons and the light field between M and M_3
amount      the number matrix of the heavy neutrinos for each momentum, coupled to B/3 - L of the lepton families (a hermitian 3x3 matrix) and the number in the right-handed charged leptons (another one);
            the result is the baryon number per entropy over the measured one
walls       tension of the domain walls between the two condensates from the potential of chapter 11
"""
import os, sys
import math
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.optimize import brentq, minimize
from scipy.special import kve
from scipy.stats import qmc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from memo import kept
PI = math.pi; I3 = np.eye(3); I9 = np.eye(9); at = lambda q: np.asarray(q)[..., None, None]
MPL = 1.220890e19; MBAR = MPL / math.sqrt(8 * PI); GSTAR = 106.75
RHO = 4 * math.sqrt(PI) / 3
MU0 = MPL / math.sqrt(3) / RHO**22                                   # mass of the right-handed neutrinos (ch. 11), GeV
RATE4 = MPL / RHO**15 * math.sqrt(383 / 720 / (9 / 16))                # Hubble rate at the start of inflation (ch. 8, 15)
MU = RATE4                                                           # mass of the inflaton, the frequency of the lowest mode of a frame of the pairs of growing space (ch. 6, 8)
M3 = MPL / RHO**7                                                    # 1/R_3 (ch. 8)
GAMMA = 4 * 1.0346**2 * MU**3 / (192 * PI * MBAR**2)                 # decay rate of the inflaton, with 1 - 6 xi = 1.0346 at mu/2 (ch. 15)
GR2 = 4 * PI / 39.7                                                  # right-handed gauge coupling at M_WR (ch. 12)
RATIO2 = math.e                                                      # (M_WR/M_N)^2 (ch. 11)
VEV = 246.22
YTAU, YMU, YE = 1.0050e-2, 1.0050e-2 * .0588, 2.81e-6                # couplings of the charged leptons at M: chapter 12's program; ratio of the running masses
Y0 = MPL / 3 / RHO**45 / (16 * math.pi) / (VEV / math.sqrt(2))          # unit of the couplings of the neutrinos, Gamma/16 pi (ch. 13)
EIGEN = math.cos(PI / 8) - math.sin(PI / 8), math.cos(PI / 8) + math.sin(PI / 8)      # eigenvalues of the Dirac matrix in this unit (ch. 13)
LOG = 12.62 + .934**2 * .9967                                        # int dln(mu) (y_tau(mu)/y_tau(M))^2 from M to M_3, plus the constant 1 of the loop in the MS-bar scheme at M_3 (chapter_check.py)
SPHALERON = .3328                                                    # baryon number over B - L after the sphalerons stop, arXiv:2609.07467
LEPTON_RATE = 8.64e-3                                                # equilibration rate of right-handed leptons over y^2 T, arXiv:1902.07220
YB = 8.71e-11                                                        # measured baryon number per entropy, Planck

# ------------------------------------------------------------------ rates through the right-handed W


def lepton_share(s):
    """channel N l of a W of mass^2 s over a channel of massless particles"""
    return (1 - 1 / s)**2 * (1 + 1 / (2 * s)) if s > 1 else 0.


fermi = lambda e, T: 1 / (np.exp(np.minimum(e / T, 600)) + 1)
dot = lambda a, b: a[0] * b[0] - (a[1:] * b[1:]).sum(0)


def boost(P, k):
    m = np.sqrt(dot(P, P)); d = (k[1:] * P[1:]).sum(0)
    return np.vstack([(P[0] * k[0] + d) / m, k[1:] + P[1:] * (k[0] / m + d / (m * (P[0] + m)))])


def direction(e, u, v):
    c = 2 * u - 1; s = np.sqrt(1 - c * c)
    return e * np.vstack([np.ones_like(u), s * np.cos(2 * PI * v), s * np.sin(2 * PI * v), c])


@kept()
def table_of(g2, ratio2, scalars, points):
    s = Rates.__new__(Rates); s.set(g2, ratio2, scalars, points); return np.array([[s.all(y / math.sqrt(x), 1 / x) for y in s.Y] for x in s.X])


class Rates:
    """sum over spins |M|^2 = 4 g^4 (N.b)(l.a)/[(q^2-M_W^2)^2 + M_W^2 G^2] for N -> l a bbar and the crossed processes; 9 pairs of quarks, two charges"""
    X = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 21, 25, 32, 40.]); Y = np.array([.02, .3, .6, .9, 1.2, 1.6, 2., 2.5, 3., 3.6, 4.3, 5.2])

    def __init__(self, g2=GR2, ratio2=RATIO2, scalars=.25, points=14):
        self.set(g2, ratio2, scalars, points); t = table_of(g2, ratio2, scalars, points)
        self.spline = [RectBivariateSpline(np.log(self.X), self.Y, np.log(t[:, :, i])) for i in range(4)]

    def set(self, g2, ratio2, scalars, points):
        self.g2, self.R, self.pairs = g2, ratio2, 9 + scalars                                      # the light field counts 1/4 of a pair of fermions
        self.MW = math.sqrt(ratio2); self.G = g2 * self.MW / (48 * PI) * (self.pairs + 3 * lepton_share(ratio2)); self.U = qmc.Sobol(5, seed=1).random_base2(points).T

    def decay(self, p, T):
        U, R = self.U, self.R; E = math.sqrt(1 + p * p); o = np.ones(U.shape[1]); P = np.vstack([E * o, 0 * o, 0 * o, p * o]); q2 = U[0]
        l = boost(P, direction((1 - q2) / 2, U[1], U[2])); a = boost(P - l, direction(np.sqrt(q2) / 2, U[3], U[4])); b = P - l - a
        me = 8 * self.pairs * self.g2**2 * dot(P, b) * dot(l, a) / ((q2 - R)**2 + R * self.G**2)
        return float((me * (1 - fermi(l[0], T)) * (1 - fermi(a[0], T)) * (1 - fermi(b[0], T)) * (1 - q2)).mean() / (128 * PI**3) / (4 * E))

    def two(self, p, T, kind, neutral=None):
        """kind: s, t, back, or z (N f -> N f by the neutral boson, neutral = (g_N^2 sum g_f^2, mass^2)); for z also the mean q^2"""
        U, R = self.U, self.R; E = math.sqrt(1 + p * p); y = U[0] * (1 - 1e-12); k = -3 * T * np.log(1 - y); w = k * k / (2 * PI**2) * 3 * T / (1 - y)
        lo, hi = 1 + 2 * k * (E - p), 1 + 2 * k * (E + p); S = lo + (hi - lo) * U[1]; J = 1.
        if kind in ('s', 'back'):                                                                  # half of the points follow the resonance
            g = self.MW * self.G; A, B = np.arctan((lo - R) / g), np.arctan((hi - R) / g)
            S = np.clip(np.where(U[4] < .5, S, R + g * np.tan(A + (B - A) * U[1])), lo, hi); J = 1 / (.5 + .5 * (hi - lo) * g / ((S - R)**2 + g * g) / (B - A))
        c = np.clip((E - (S - 1) / (2 * k)) / p, -1, 1); o = np.ones_like(k); P = np.vstack([E * o, 0 * o, 0 * o, p * o]); K = k * np.vstack([o, np.sqrt(1 - c * c), 0 * o, c])
        m2 = 1. if kind in ('back', 'z') else 0.; l = boost(P + K, direction((S - m2) / (2 * np.sqrt(S)), U[2], U[3])); r = P + K - l; g4 = self.g2**2
        if kind == 's': me = 8 * self.pairs * g4 * dot(P, l) * dot(K, r) / ((S - R)**2 + R * self.G**2)
        elif kind == 'back':                                                                       # spin one of the W alone has the resonance
            x = 1 / S; a, b = (1 + x / 2)**2 / 3, x * x / 4; me = 24 * g4 * dot(P, l) * dot(K, r) / ((S - R)**2 + R * self.G**2) * (a + b * (1 - S / R)**2) / (a + b)
        elif kind == 't': me = 72 * g4 * (dot(P, K) * dot(l, r) + dot(P, r) * dot(l, K)) / (1 - 2 * dot(P, l) - R)**2
        else: t = -2 * dot(K, l); u = 2 - S - t; me = 8 * neutral[0] * ((S - 1)**2 + (u - 1)**2 - 2 * t) / (t - neutral[1])**2
        v = w / (2 * k) * J * fermi(k, T) * (1 - fermi(l[0], T)) * (1 if m2 else 1 - fermi(r[0], T)) * me * (1 - m2 / S) / (8 * PI) / (4 * E)
        return (float(v.mean()), float((v * -t).mean() / v.mean())) if kind == 'z' else float(v.mean())

    def spin_part(self, p, T):
        """[rate(+) - rate(-)]/[rate(+) + rate(-)] for the two helicities of the heavy neutrino beside a lepton of given handedness: decay, N l -> q q', N q -> l q', N l -> N l. The spin enters as N -> N - M s"""
        U, R = self.U, self.R; E = math.sqrt(1 + p * p); o = np.ones(U.shape[1]); P = np.vstack([E * o, 0 * o, 0 * o, p * o]); Z = np.vstack([p * o, 0 * o, 0 * o, E * o]); out = []; q2 = U[0]
        l = boost(P, direction((1 - q2) / 2, U[1], U[2])); a = boost(P - l, direction(np.sqrt(q2) / 2, U[3], U[4])); b = P - l - a
        v = dot(l, a) / ((q2 - R)**2 + R * self.G**2) * (1 - fermi(l[0], T)) * (1 - fermi(a[0], T)) * (1 - fermi(b[0], T)) * (1 - q2); out.append((v * dot(Z, b)).mean() / (v * dot(P, b)).mean())
        y = U[0] * (1 - 1e-12); k = -3 * T * np.log(1 - y); lo, hi = 1 + 2 * k * (E - p), 1 + 2 * k * (E + p)
        for kind in ('s', 't', 'back'):
            S = lo + (hi - lo) * U[1]; J = 1.
            if kind != 't':
                g = self.MW * self.G; A, B = np.arctan((lo - R) / g), np.arctan((hi - R) / g); S = np.clip(np.where(U[4] < .5, S, R + g * np.tan(A + (B - A) * U[1])), lo, hi); J = 1 / (.5 + .5 * (hi - lo) * g / ((S - R)**2 + g * g) / (B - A))
            c = np.clip((E - (S - 1) / (2 * k)) / p, -1, 1); K = k * np.vstack([o, np.sqrt(1 - c * c), 0 * o, c]); m2 = 1. if kind == 'back' else 0.
            l = boost(P + K, direction((S - m2) / (2 * np.sqrt(S)), U[2], U[3])); r = P + K - l; v = k * J / (1 - y) * fermi(k, T) * (1 - fermi(l[0], T)) * (1 if m2 else 1 - fermi(r[0], T)) * (1 - m2 / S)
            v = v / (1 - 2 * dot(P, l) - R)**2 if kind == 't' else v / ((S - R)**2 + R * self.G**2)
            me = lambda Q: dot(Q, K) * dot(l, r) + dot(Q, r) * dot(l, K) if kind == 't' else dot(Q, l) * dot(K, r)
            if kind == 'back':                                                                     # over the directions of the decay: spin one of the W, and spin zero, which has no resonance
                x = 1 / S; zero = 3 * x * x * (1 - S / R)**2; me = lambda Q: dot(Q, K) * (2 * (2 + x) * (2 + x if Q is P else 2 - x) + (zero if Q is P else -zero))
            out.append((v * me(Z)).mean() / (v * me(P)).mean())
        return out

    def all(self, p, T): return [self.decay(p, T), self.two(p, T, 's'), self.two(p, T, 't'), self.two(p, T, 'back')]
    def at(self, x, y): return np.array([np.exp(s(np.log(x), y, grid=False)) for s in self.spline])


@kept()
def spin_table(g2=GR2, ratio2=RATIO2, scalars=.25, points=14):
    s = Rates.__new__(Rates); s.set(g2, ratio2, scalars, points); return np.array([[s.spin_part(y / math.sqrt(x), 1 / x) for y in s.Y] for x in s.X])


# ------------------------------------------------------------------ flavour: rows are the family states |1>, |2>, |3> of chapter 13
W = np.exp(2j * PI / 3); U_L = np.array([[1, 1, 1], [1, W, W * W], [1, W * W, W]]) / math.sqrt(3)       # e, mu, tau as columns: the vacuum with delta = 270 degrees


def neutrinos(angle=PI / 12):
    c, z = np.array([1, 0, -1]) / math.sqrt(2), np.array([0, 1., 0])
    return np.array([1, 0, 1]) / math.sqrt(2), math.sin(angle) * c + math.cos(angle) * z, math.cos(angle) * c - math.sin(angle) * z


def dirac(angle=PI / 12, scale=1., m=None):
    """the neutrinos' Yukawa matrix A, real and symmetric, from chapter 13, or for given light masses at the scale M: A A^T = 2 M m_nu/v^2"""
    t = [Y0 * e for e in EIGEN] if m is None else [math.sqrt(2 * MU0 * mi) / VEV for mi in m]; n = neutrinos(angle); return math.sqrt(scale) * sum(q * np.outer(v, v) for q, v in zip(t, n[1:]))


def loops(line='h', r=RATIO2):
    """finite loops of N on its shell with one factor F = M_WR^2/(M_WR^2 - q^2) and with F^2, in units of ln Lambda; q is the momentum of the light field (h) or of the lepton (l)"""
    i = lambda f: quad(f, 0, 1, limit=200)[0]
    if line == 'h': j = i(lambda x: x * math.log((r - 1 + x) / (1 - x))); return j, j - r * i(lambda x: x / (r - 1 + x))
    j = i(lambda x: x * math.log((r - x) / x)); return j, j - r * i(lambda x: x / (r - x))


def splitting(A, y, log=LOG, interfere=False, line='h', sign=1, r=RATIO2, own=1., shared=1.):
    """delta M/M, a real symmetric matrix without trace. The loops contain F A^2 + (1 - F) S^2, or [F A + (1 - F) S]^2 if the two transitions interfere"""
    S = U_L @ np.diag(y) @ U_L.conj().T; j1, j2 = loops(line, r); A2 = A @ A.T; S2 = (S @ S).real
    X = j2 * A2 + (j1 - j2) * sign * (A @ S + S @ A).real + (log - 2 * j1 + j2) * S2 if interfere else own * j1 * A2 + shared * (log - j1) * S2
    return -(X - np.trace(X) / 3 * I3) / (8 * PI**2)


PAIRS = ((0, 1), (0, 2), (1, 2))
def vec(X): return np.array([X[i, i].real for i in range(3)] + [f for i, j in PAIRS for f in (X[i, j].real, X[i, j].imag)])
def mat(v):
    X = np.diag(v[:3]).astype(complex)
    for n, (i, j) in enumerate(PAIRS): X[i, j] = v[3 + 2 * n] + 1j * v[4 + 2 * n]; X[j, i] = np.conj(X[i, j])
    return X
def linear(f): return np.array([vec(f(mat(v))) for v in I9]).T


def potentials():
    """chemical potentials (over T, times T^3/6) from Delta = B/3 - L and the number in right-handed leptons. In equilibrium: the couplings of t, b, c, both sphalerons, the exchange of W_R between quarks"""
    names = [f'{k}{i}' for k in 'Qudle' for i in (1, 2, 3)] + ['H']; ix = {k: i for i, k in enumerate(names)}; A, B = [], []
    def eq(d, r=None): v = np.zeros(16); [v.__setitem__(ix[k], c) for k, c in d.items()]; A.append(v); B.append(np.zeros(6) if r is None else r)
    each = lambda k, c: {f'{k}{i}': c for i in (1, 2, 3)}; baryon = lambda i, c: {f'Q{i}': 2 * c, f'u{i}': c, f'd{i}': c}
    eq({'Q3': 1, 'H': 1, 'u3': -1}); eq({'Q3': 1, 'H': -1, 'd3': -1}); eq({'Q2': 1, 'H': 1, 'u2': -1})
    eq({**each('Q', 2), **each('u', -1), **each('d', -1)}); eq({**each('Q', 3), **each('l', 1)}); eq({**each('Q', 1), **each('u', 2), **each('d', -1), **each('l', -1), **each('e', -1), 'H': 2})
    eq({**baryon(1, 1), **baryon(2, -1)}); eq({**baryon(1, 1), **baryon(3, -1)}); eq({'u1': 1, 'd1': -1, 'H': -2}); eq({'u2': 1, 'd2': -1, 'H': -2})
    for i in (1, 2, 3):
        r = np.zeros(6); r[i - 1] = 1; eq({**each('Q', 2 / 3), **each('u', 1 / 3), **each('d', 1 / 3), f'l{i}': -2, f'e{i}': -1}, r)
        r = np.zeros(6); r[2 + i] = 1; eq({f'e{i}': 1}, r)
    X = np.linalg.solve(np.array(A), np.array(B)); g = lambda **d: sum(c * X[ix[k]] for k, c in d.items())
    full = lambda p: np.hstack([linear(lambda D: (p[0] - p[1]) * D + p[1] * np.trace(D) * I3), linear(lambda D: (p[3] - p[4]) * D + p[4] * np.trace(D) * I3)])
    return {k: full(p) for k, p in dict(lH=g(l1=1, H=1), lmH=g(l1=1, H=-1), e=g(e1=1), eud=g(e1=1, u1=1, d1=-1)).items()}


POT = potentials()
HISTORY = {}


def history(rate=GAMMA):
    """e-folds, Gamma t, a, T in GeV: nonrelativistic inflaton and radiation. One solution in Gamma t, T goes with the square root of the rate"""
    if not HISTORY:
        def f(N, y): a = math.exp(N); H = math.sqrt(y[1] / a**3 + y[2] / a**4); return [1 / (H * math.exp(y[0])), -y[1] / H, y[1] * a / H]
        t0 = 1e-7; r = 4 / (9 * t0**2); s = solve_ivp(f, (0, 16.5), [math.log(t0), r, .6 * r * t0], method='LSODA', rtol=1e-9, atol=1e-30, dense_output=True)
        N = np.linspace(1, 16.5, 9000); y = s.sol(N); a = np.exp(N); HISTORY.update(N=N, t=np.exp(y[0]), a=a, r=(y[2] / a**4)**.25, H=np.sqrt(y[1] / a**3 + y[2] / a**4))
    h = HISTORY; return h['N'], h['t'], h['a'], h['r'] * (30 * 3 * rate**2 * MBAR**2 / (PI**2 * GSTAR))**.25


NODES, WEIGHTS = np.polynomial.legendre.leggauss(12); NODES, WEIGHTS = (NODES + 1) * 2.6, WEIGHTS * 2.6           # momenta in units of sqrt(M T)
class Tables(dict):
    def __missing__(s, k): s[k] = Rates(*k); return s[k]


TABLES = Tables()


def numbers():
    """what amount depends on beside its arguments: the constants of this file as they are now, and tables that were put in"""
    assert history is _history
    return sorted((k, v) for k, v in globals().items() if isinstance(v, (int, float))), sorted((k, v.pairs) for k, v in TABLES.items() if v.pairs != 9.25)


_history = history
@kept(numbers)
def amount(rate=GAMMA, A=None, y=(YE, YMU, YTAU), log=LOG, interfere=False, line='h', sign=1, D=None, bath=True, mix=.002, g2=GR2, ratio2=RATIO2, w=1., lepton=1., steps=1500, window=(4., 60.),
           back=True, one_rate=False, full=False, own=1., shared=1., start=None, extra=None, spin=0., tilt=None):
    """baryon number per entropy over the measured one, positive for matter. mix: exchange of momentum between the heavy neutrinos and the bath, over the rate of the W; back: the asymmetry of the leptons acts on the neutrinos;
    extra: heavy neutrinos that do not come from equilibrium: a function of M/T that gives their energies and the number made for each decay of the inflaton (first_quanta.py);
    spin: 1 if the heavy neutrinos carry lepton number in their helicity, or a table of the spin parts of the rates;
    tilt: the plasma out of equilibrium (plasma.py): excess of the production of heavy neutrinos by the W over its rate, and the same for the decays into l h, at the points of Rates.X, Rates.Y, for an energy of 1 in units of T^5 that is delivered per time and volume;
    start: an excess at first, (Delta, number in right-handed charged leptons), in units of the measured one after dilution"""
    A = dirac() if A is None else A; y = np.asarray(y, float)
    if (g2, ratio2) not in TABLES: TABLES[(g2, ratio2)] = Rates(g2, ratio2)
    table = TABLES[(g2, ratio2)]
    D = splitting(A, y, log, interfere, line, sign, ratio2, own, shared) if D is None else D
    N, t, a, T = history(rate); i0 = int(np.argmax(T)); lx = np.linspace(*np.log(window), steps + 1); old = np.log(MU0 / T[i0:]); f = lambda q: np.interp(lx, old, q[i0:])
    te = np.exp(f(np.log(t))) / rate * MU0; ae = np.exp(f(N)); xe = np.exp(lx); x = np.sqrt(xe[1:] * xe[:-1]); dt = np.diff(te); ve = (ae / xe)**3; vol = np.sqrt(ve[1:] * ve[:-1]); n = len(x)          # ve = (aT)^3
    number = lambda z: z * z * kve(2, z) * np.exp(-z) / PI**2; Ne, Nm = number(xe) * ve, number(x) * vol
    p = NODES / np.sqrt(x)[:, None]; E = np.sqrt(1 + p * p); sh = WEIGHTS * p * p * np.exp(-(E - 1) * x[:, None]); sh /= sh.sum(1, keepdims=True)
    G = w * table.at(np.clip(x, 4, 40)[:, None] * np.ones_like(p), NODES * np.ones_like(p)); G0 = np.moveaxis(G, 0, -1); GW, ret = G.sum(0), G[3]; k = 1 / E; mean = lambda q: (q * sh).sum(1)
    gone = -np.diff(Ne); loss = sh * Nm[:, None] * (E * x[:, None] * np.diff(np.log(xe))[:, None] - p * p * x[:, None] / E * np.diff(np.log(ae))[:, None]); loss += sh * (gone - loss.sum(1))[:, None]
    if one_rate: GW, ret, k = (mean(q)[:, None] * np.ones_like(p) for q in (GW, ret, k)); loss = sh * gone[:, None]
    # heavy neutrinos: i[D, n] M^2/E + {G, n} M/2E + G_W n - (return through the W, exchange of momentum) = loss of equilibrium + feedback of the leptons
    lam = (A @ U_L).conj().T; R = U_L.conj().T; H = A @ A.T; com = lambda d: np.kron(d, I3) - np.kron(I3, d.T); one = I3.ravel(); K = len(NODES); ex = mix * mean(GW)
    thermal = com(H)[None] * at(1 / (6 * x * x)) if bath else 0                                                       # forward scattering by the light field, H T^2/6M^2
    M9 = 1j * at(k) * (com(D)[None] + thermal)[:, None] + (np.kron(H, I3) + np.kron(I3, H.T)) / (16 * PI) * at(k) + at(GW + ex[:, None]) * I9
    feed = lambda L, Q: 6 * np.array([(lambda z: (z - z.T).ravel())(L.conj().T @ mat(Q[:, j]) @ L) for j in range(18)]).T
    rhs = np.zeros((n, K, 9, 29), complex); rhs[..., 0] = (loss / dt[:, None])[..., None] * one
    if tilt is not None:
        h = HISTORY; T_ = MU0 / x; J = 3 * MBAR**2 * rate**3 * np.interp(np.log(T_), np.log(T[i0:][::-1]), (h['H']**2 - h['r']**4)[i0:][::-1]) / T_**5
        dW, dY = (np.array(RectBivariateSpline(np.log(Rates.X), Rates.Y, q, kx=1, ky=1)(np.log(np.clip(x, 4, 40)), NODES)) for q in tilt); rhs[..., 0] += ((J * Nm)[:, None] * sh)[..., None] * ((GW * dW)[..., None] * one + (k * dY)[..., None] * ((np.kron(H, I3) + np.kron(I3, H.T)) @ one) / (16 * PI))
    if back: rhs[..., 1:19] = at((Nm / vol)[:, None] * sh) * (at(k) * feed(lam, POT['lH']) / (16 * PI) + at(GW) * feed(R, POT['eud']) / 2)
    rhs[..., 19] = (sh * ret / mean(ret)[:, None])[..., None] * one / 3; rhs[..., 20:] = at(sh) * I9
    r = np.linalg.solve(M9, rhs); s = np.concatenate([np.einsum('npr,np->nr', r[:, :, [0, 4, 8]].sum(2), ret)[:, None], r.sum(1) * at(ex)], 1)
    r = r[..., :19] + np.einsum('npix,nxj->npij', r[..., 19:], np.linalg.solve(np.eye(10) - s[:, :, 19:], s[:, :, :19]))
    # leptons: v = (Delta, number in right-handed charged leptons)
    units = [np.eye(9)[j].reshape(3, 3).astype(complex) for j in range(9)]; made = lambda L: np.array([vec(L @ (c * q - (c * q).T) @ L.conj().T) for c in (1, 1j) for q in units]).T
    both = lambda q: np.concatenate([q.real, q.imag], 1); put = lambda l, e: np.vstack([-(l + e), e]); z = np.zeros((9, 18)); anti = lambda q: linear(lambda Z: (q @ Z + Z @ q) / 2); tr = np.r_[np.ones(3), np.zeros(6)]
    S = put(made(lam) / (16 * PI), z) @ both(np.einsum('npir,np->nir', r, k)) + put(z, made(R) / 2) @ both(np.einsum('npir,np->nir', r, GW))
    wash = put(-anti(lam @ lam.conj().T) @ POT['lH'] * 6 / (8 * PI), z) * at(mean(k)) + put(z, -POT['eud'] * 6) * at(mean(GW)) + put(z, np.outer(tr, tr) / 3 @ POT['eud'] * 6) * at(mean(ret))
    more = 0
    if not np.isscalar(spin) or spin:                                                                                 # d = n(+) - n(-): a lepton that is absorbed leaves it, and it gives the lepton back. Elastic scattering leaves the sum of both
        al = [np.array(RectBivariateSpline(np.log(Rates.X), Rates.Y, (spin_table() * spin if np.isscalar(spin) else spin)[:, :, c])(np.log(np.clip(x, 4, 40)), NODES)) for c in range(4)]
        el = al[3] * G0[..., 3]; pol = sum(al[c] * G0[..., c] for c in range(3)) + el; MD = 1j * at(k) * (com(D)[None] + thermal)[:, None] + (np.kron(H, I3) + np.kron(I3, H.T)) / (16 * PI) * at(k) + at(GW) * I9
        src = np.zeros((n, K, 9, 19), complex); src[..., :18] = at((Nm / vol)[:, None] * sh * pol) * 3 * np.array([(lambda z: (z + z.T).ravel())(R.conj().T @ mat(POT['eud'][:, j]) @ R) for j in range(18)]).T
        src[..., 18] = (sh * el / mean(ret)[:, None])[..., None] * one / 3; d = np.linalg.solve(MD, src); g = np.einsum('npr,np->nr', d[:, :, [0, 4, 8]].sum(2), el).real
        T0 = 6 * (Nm / vol * mean(ret))[:, None] * (tr @ POT['eud'])[None]; T1 = (T0 - g[:, :18]) / (1 - g[:, 18:]); d = d[..., :18] - np.einsum('npi,nj->npij', d[..., 18], T1)
        sym = np.array([vec(R @ (c * q + (c * q).T) @ R.conj().T) for c in (1, 1j) for q in units]).T; more = put(z, sym / 2) @ both(np.einsum('npir,np->nir', d, pol)) + np.einsum('i,nj->nij', np.r_[-tr, tr] / 3, T1 - T0)
    y1 = np.diag([0, y[1], y[2]]); turn = linear(lambda Z: y1 @ Z @ y1); yuk = lepton * LEPTON_RATE * put(turn @ POT['e'] - anti(y1 @ y1) @ POT['lmH'], turn @ POT['lmH'] - anti(y1 @ y1) @ POT['e'])
    if extra is not None:                                                                                             # each of them follows the same equation at its own energy
        Eq, made_ = extra(x, table); kq = 1 / Eq; Gq = w * extra.rates(x, table); h = HISTORY; rho = np.interp(np.log(1 / x), np.log(T[i0:][::-1] / MU0), (h['H']**2 - h['r']**4)[i0:][::-1])
        decays = rate / MU * 3 * MBAR**2 * rate**2 * rho / MU0**3 * dt / MU0 * np.sqrt(ae[1:] * ae[:-1])**3
        Aq = 1j * at(kq) * (com(D)[None] + thermal)[:, None] + (np.kron(H, I3) + np.kron(I3, H.T)) / (16 * PI) * at(kq) + at(Gq) * I9
        z9 = np.linalg.solve(Aq, np.broadcast_to(one.astype(complex)[:, None], Aq.shape[:-1] + (1,)))[..., 0] / 3; made_ = extra.again(made_, z9[..., [0, 4, 8]].sum(-1).real, x, table) * decays[:, None]
        S[:, :, 0] += (put(made(lam) / (16 * PI), z) @ both(np.einsum('npi,np->ni', z9, kq * made_)[..., None]) + put(z, made(R) / 2) @ both(np.einsum('npi,np->ni', z9, Gq * made_)[..., None]))[..., 0] / dt[:, None]
    X = at(dt) * (at(Nm / vol) * wash + at(1 / x) * yuk + S[:, :, 1:] + more); s0 = dt[:, None] * S[:, :, 0]; step = np.linalg.inv(np.eye(18) - X + X @ X / 2); s0 = s0 - np.einsum('nij,nj->ni', X, s0) / 2
    final = (a[-1] * T[-1] / MU0)**3; unit = SPHALERON / (2 * PI**2 / 45 * GSTAR) / final / YB
    v = np.zeros(18) if start is None else np.asarray(start, float) / unit; out = np.zeros((n, 3))
    for i in range(n): v = step[i] @ (v + s0[i]); out[i] = v[:3]
    return dict(families=out * unit, x=x, t=te[1:] / MU0 * rate, thinned=ve[1:] / final, W=mean(GW), D=D, widths=np.linalg.eigvalsh(H) / (8 * PI)) if full else float(out[-1].sum() * unit)


def expansion(T, rate=GAMMA):
    """H in GeV at the temperature T while the inflaton decays"""
    N, t, a, Tt = history(rate); i = int(np.argmax(Tt)); return rate * math.exp(np.interp(-math.log(T), -np.log(Tt[i:]), np.log(HISTORY['H'][i:])))


# ------------------------------------------------------------------ the two condensates of chapter 11 in units of mu_0: y = a^2, M_WR = mu_0 a
CP = 9 / (64 * PI**2)
def potential(a):
    """Energy of the condensate of one species, the other is not condensed"""
    y = max(a * a, 1e-300); return CP * y**2 * (math.log(y) - 1.5)


def tension(g2=GR2):
    """int sqrt(2 (V - V_min)) d phi from one vacuum to the other through the state without a condensate, with phi = 2 mu_0 a/g_R, in mu_0^3"""
    e = math.sqrt(math.e); a = (np.arange(20000) + .5) / 20000 * e; V0 = potential(e)
    return 2 * sum(math.sqrt(2 * max(potential(x) - V0, 0)) for x in a) * e / 20000 * 2 / math.sqrt(g2)



def walls(form, end, size, left=.1):
    """Energy difference in GeV^4 that leaves the fraction `left` of space to the vacuum with the higher energy at the temperature `end`, if the pairs form at `form` in regions of `size`/H (GeV).
    The walls are the zeros of a Gaussian field (Ohta, Jasnow, Kawasaki 1982); a slow wall feels the pressure 2 v rho of the 11.25 degrees of freedom that it reflects on each side."""
    from scipy.special import erfcinv
    N, t, a, Tt = history(); H = HISTORY['H'] * GAMMA; k = int(np.argmax(Tt)); i, j = (k + int(np.argmin(abs(Tt[k:] - q))) for q in (form, end)); q, A, h = Tt[i:j + 1], a[i:j + 1] / a[i], H[i:j + 1]
    drag = 2 * 11.25 * PI**2 / 30 * q**4; add = lambda f: np.r_[0, np.cumsum(.5 * (f[1:] / h[1:] + f[:-1] / h[:-1]) * np.diff(N[i:j + 1]))]                  # int f dt
    s = (size / h[0] / PI)**2 + add(2 / 3 * tension() * MU0**3 / drag / A**2); push = 1.5 / (tension() * MU0**3) * .5 * (A[1:] + A[:-1])          # dt/(drag a) over ds
    return math.sqrt(2) * erfcinv(2 * left) / (math.sqrt(2 / PI) * s[-1]**.75 * np.sum(-4 * push * np.diff(s**-.25)))


if __name__ == '__main__':
    print(f'M_N = {MU0:.4g} GeV, mu = {MU:.4g} GeV, M_3 = {M3:.4g} GeV, decay rate {GAMMA:.2f} GeV')
    d = amount(full=True); print('families e, mu, tau', d['families'][-1].round(3), 'sum', d['families'][-1].sum().round(4)); print('lepton momentum in the loop', round(amount(line='l'), 4), ' with interference', round(amount(interfere=True), 4))
    print('wall', round(tension(), 3))
