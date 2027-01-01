"""Plateau inflation from its potential alone: background, waves, swing and decay, with the measured height as the only input.

lam is the length in matter over the length in gravity's units, phi = -sqrt6 Mbar ln lam, and V = 3 mu^2 Mbar^2 v(lam).
    radii        v = (1 - lam)^2                     horizon radii add
    starobinsky  v = (1 - lam^2)^2                   R + R^2/6m^2, m = 2 mu
    offshell     v = (1 - lam)^3 (1 + lam/3)         radii add in the entropy f'(R) A/4G instead

    python3 inflation.py
"""
import math
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

M_PL = 1.22089e19                                   # GeV
MBAR = M_PL / math.sqrt(8 * math.pi)
T_NOW = 2.7255 * 8.617333262e-14                    # GeV
PER_MPC = 1.973269804e-16 / 3.0856775815e22         # 1/Mpc in GeV
G_THEN, G_NOW = 106.75, 43 / 11
HEIGHT = 2.10e-9

X = sp.symbols('x', real=True)                      # x = ln lam
FORMS = {'radii': (1 - sp.exp(X)) ** 2,
         'starobinsky': (1 - sp.exp(2 * X)) ** 2,
         'offshell': (1 - sp.exp(X)) ** 3 * (1 + sp.exp(X) / 3)}
MASS = {'radii': 1.0, 'starobinsky': 2.0}           # mass of the scalar at the minimum, in mu


class Model:
    """times in 1/mu; H^2 = xdot^2 + v(x); xddot + 3 H xdot + v'/2 = 0; prime = per e-fold"""

    def __init__(self, name, start):
        v = FORMS[name]
        self.name = name
        self.v, self.dv = sp.lambdify(X, v, 'math'), sp.lambdify(X, sp.diff(v, X), 'math')
        dv = self.dv(start) / self.v(start)
        end = lambda _, y: 3 * y[1] ** 2 - 1
        end.terminal, end.direction = True, 1
        s = solve_ivp(self.path, (0, 2000), [start, -dv / 6], events=end, rtol=1e-12, atol=1e-14, dense_output=True, method='DOP853')
        self.sol, self.end = s.sol, s.t_events[0][0]

    def path(self, _, y):
        x, p = y
        return [p, -(1 - p * p) * (3 * p + self.dv(x) / self.v(x) / 2)]

    def at(self, N):
        """H/mu, eps1, eps2, x"""
        x, p = self.sol(N)
        a = self.path(0, (x, p))[1]
        return math.sqrt(self.v(x) / (1 - p * p)), 3 * p * p, 2 * a / p, x

    def wave(self, N0, tensor=False):
        """power at the wave with k = aH at N0, in mu^2/Mbar^2"""
        k = self.at(N0)[0]
        begin = brentq(lambda N: math.log(k) + N0 - N - math.log(self.at(N)[0]) - math.log(300), N0 - 12, N0)

        def eq(N, y):
            H, e, d, _ = self.at(N)
            return [y[1], -(3 - e + (0 if tensor else d)) * y[1] - (k * math.exp(N0 - N) / H) ** 2 * y[0]]
        H, e, d, _ = self.at(begin)
        z = math.exp(begin - N0) * (1 if tensor else math.sqrt(2 * e))
        u = 1 / (z * math.sqrt(2 * k))
        s = solve_ivp(eq, (begin, N0 + 9), [u + 0j, u * (-1j * k * math.exp(N0 - begin) / H - 1 - (0 if tensor else d / 2))], method='DOP853', rtol=1e-10, atol=1e-13 * u)
        p = k ** 3 * abs(s.y[0, -1]) ** 2 / (2 * math.pi ** 2)
        return 8 * p if tensor else p

    def sky(self, folds):
        N = self.end - folds
        d = np.array([-.5, -.25, 0, .25, .5])
        p = np.array([self.wave(N + q) for q in d])
        k = d + np.log([self.at(N + q)[0] for q in d])
        c = np.polyfit(k - k[2], np.log(p), 3)
        mu = MBAR * math.sqrt(HEIGHT / p[2])
        return dict(folds=folds, tilt=1 + c[2], running=2 * c[1], r=self.wave(N, True) / p[2], mu=mu, lam=math.exp(self.at(N)[3]), H=self.at(N)[0] * mu)

    def swing(self, cycles=60):
        """a^3 rho over 3 mu^2 Mbar^2 once the field swings freely, a = 1 at the end of inflation"""
        x0, p0 = self.sol(self.end)
        H0, m = self.at(self.end)[0], MASS[self.name]

        def go(t, y):
            H = math.sqrt(y[1] ** 2 + self.v(y[0]))
            return [y[1], -3 * H * y[1] - self.dv(y[0]) / 2, H]
        T = 2 * math.pi * cycles / m
        s = solve_ivp(go, (0, T), [x0, p0 * H0, 0], rtol=1e-11, atol=1e-13, dense_output=True, method='DOP853')
        x, w, n = s.sol(np.linspace(T * 2 / 3, T, 20001))
        return float(np.mean((w ** 2 + np.array([self.v(q) for q in x])) * np.exp(3 * n)))


def light():
    """a^4 rho of the light after a matter with a^3 rho = 1 has decayed; units 8 pi G/3 = Gamma = 1"""
    t0 = 1e-8
    a0 = (1.5 * t0) ** (2 / 3)

    def go(t, y):
        a = math.exp(y[0])
        s = math.exp(-t) / a ** 3
        return [math.sqrt(s + y[1] / a ** 4), s * a ** 4]
    return solve_ivp(go, (t0, 60), [math.log(a0), .6 * t0 * a0], rtol=1e-11, atol=1e-16, method='LSODA').y[1][-1]


LIGHT = light()


def folds_after(model, scalars=4, instant=False, k=.05):
    """e-folds between the exit of k per Mpc and the end, with the height as measured; the scalar decays into plain scalars, m^3/24 M_Pl^2 each"""
    swing, folds = model.swing() if not instant else None, 55.
    for _ in range(12):
        mu = model.sky(folds)['mu']
        m = MASS.get(model.name, 1) * mu
        G = scalars * m ** 3 / (24 * M_PL ** 2)
        if instant:
            rho = 1.5 * model.v(model.sol(model.end)[0]) * 3 * mu ** 2 * MBAR ** 2          # at the end of inflation V = 2/3 rho
        else:
            rho = LIGHT * (swing * (mu / G) ** 2) ** (4 / 3) * 3 * G ** 2 * MBAR ** 2
        a0 = (30 * rho / (math.pi ** 2 * G_THEN)) ** .25 * (G_THEN / G_NOW) ** (1 / 3) / T_NOW
        new = brentq(lambda n: math.log(k * PER_MPC * a0) - math.log(model.at(model.end - n)[0] * mu) + n, 35, 75)
        if abs(new - folds) < 1e-5:
            break
        folds = new
    return new, G


def checks():
    """the closed form of f(R), the entropies and the family of rules"""
    l, R, mu, m, p, N = sp.symbols('lambda R mu m p N', positive=True)
    s = sp.sqrt(1 + 4 * R / (3 * mu ** 2))
    f = 3 * mu ** 2 / 128 * (s ** 4 + 8 * s ** 3 + 18 * s ** 2 - 27)
    fp = sp.diff(f, R)
    print('f = R at small R      ', sp.series(f, R, 0, 2))
    print('f/R^2 at large R      ', sp.limit(f / R ** 2, R, sp.oo))
    pot = (R * fp - f) / (2 * fp ** 2)                                                        # over Mbar^2
    want = 3 * mu ** 2 * (1 - 1 / sp.sqrt(fp)) ** 2
    print('V from f(R)           ', [sp.N((pot / want).subs({mu: 1, R: q}), 12) for q in (sp.Rational(1, 10), 3, 500)])
    G = sp.symbols('G', positive=True)
    fs = R + R ** 2 / (6 * m ** 2)
    print('entropy, Starobinsky  ', sp.expand(sp.diff(fs, R) * 12 * sp.pi / (G * R)))
    print('entropy, c R^2        ', sp.simplify(sp.diff(R ** 2 / (24 * mu ** 2), R) * 12 * sp.pi / (G * R)))
    U = sp.integrate(12 * mu ** 2 * (l - 1) ** 2 * 2 * l, (l, 1, 1 / X))                       # l here is sqrt f'
    print('radii in f\'A/4G       ', sp.factor(sp.simplify(U * X ** 4 / 2)))


if __name__ == '__main__':
    checks()
    models = {n: Model(n, s) for n, s in (('radii', math.log(.02)), ('starobinsky', math.log(.07)), ('offshell', math.log(.02)))}
    line = lambda n, d: print(f"{n:28s} N {d['folds']:6.2f}  n_s {d['tilt']:.4f}  running {d['running']:+.5f}  r {d['r']:.4f}  mu {d['mu']:.3e}  lam {d['lam']:.4f}  S0 {math.pi * (M_PL / d['mu']) ** 2:.3e}  H {d['H']:.2e}")
    for n in ('radii', 'starobinsky'):
        M = models[n]
        x = M.sol(M.end)[0]
        N, G = folds_after(M)
        d = M.sky(N)
        line(n + ', Higgs doublet', d)
        print(f"   decay rate {G:.1f} GeV, mass {MASS[n] * d['mu']:.3e} GeV, T where Gamma = H {(90 / (math.pi ** 2 * G_THEN)) ** .25 * math.sqrt(G * MBAR):.2e} GeV, lam at the end {math.exp(x):.4f}, field range {math.sqrt(6) * (x - math.log(d['lam'])):.2f} Mbar")
        line(n + ', eight scalars', M.sky(folds_after(M, 8)[0]))
        line(n + ', light at once', M.sky(folds_after(M, instant=True)[0]))
    for n, M in models.items():
        for N in (50, 52, 55, 60):
            line(n, M.sky(N))
