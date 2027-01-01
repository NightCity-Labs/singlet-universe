"""Amount of the odd spins (chapter 17): python3 dark.py. Everything follows from the Planck mass, the radii of chapter 8 and the decay rate of chapter 15.

parity()        the sign (-1)^Q on the 1024 states of a quantum
heat()          inflaton and radiation, Eq. (heat), in units of the decay rate
omega(M)        density today of a Majorana fermion of mass M from the decay of the inflaton
per_section()   number of these particles in the volume 2 pi^2 R_5^3, while the inflaton decays
uniform(M)      pairs that a small mass makes when lambda oscillates everywhere in step
patch()         mean energy of a spin in a patch of level 4, relative to the mass at rest
early(m)        pairs made by the expansion at the end of inflation, if the particle had the mass m (in units of mu) already then
loops()         one-loop factor of the decay rate
"""
import itertools, math, os, sys
import numpy as np
from scipy.integrate import solve_ivp
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, '..', '16_baryogenesis'), os.path.join(HERE, '..', '..', 'shared', 'couplings')]
import matter as m

PI, MBAR, MU, GAMMA = math.pi, m.MBAR, m.MU, m.GAMMA
INV = [m.MPL * m.RHO**(1 - 2**k) for k in range(8)]     # 1/R_k, GeV
OPEN = math.sqrt(31 / 60 / (9 / 16))                    # half of the rate that belongs to the energy of the three vectors alone, over 1/2R_k (ch. 8)
MODD = INV[5] / 2 * OPEN                                # half of the rate of level 5, the same at all times
S0, RHOC = 2891.2, 1.05368e-5                           # entropy today per cm^3 (T = 2.7255 K), critical density / h^2 in GeV/cm^3


def parity():
    """(charge Q, 3(B-L) + 2s mod 2, neutral) for the 1024 states: entry (a, b) of the matrix and four modes"""
    q, modes, bl = (0, 0, 0, 0, 1, 1, -1, -1), (1, 1, 1, -3), (1, 1, 1, -3, 0, 0, 0, 0)
    for a, b in itertools.product(range(8), repeat=2):
        for f in itertools.product((0, 1), repeat=4):
            yield q[a] - q[b] + sum(x * y for x, y in zip(modes, f)), (bl[a] - bl[b] + abs(sum(f) - 2)) % 2, a == b


def heat():
    """x = ln a, energies in 3 Gamma^2 Mbar^2: returns the comoving energy of the inflaton at first and the function (ln a) -> t, inflaton, radiation"""
    t0 = 1e-9; r = 4 / (9 * t0**2)
    f = lambda x, y: (lambda H: [1 / (H * math.exp(y[0])), -y[1] / H, y[1] * math.exp(x) / H])(math.sqrt(y[1] * math.exp(-3 * x) + y[2] * math.exp(-4 * x)))
    return r, solve_ivp(f, (0, 19.5), [math.log(t0), r, .6 * r * t0], method='LSODA', rtol=1e-10, atol=1e-30, dense_output=True)


R0, SOL = heat(); RAD = SOL.y[2, -1]


def partial(M, majorana=True):
    """rate of the decay into two fermions of mass M through the trace of the energy-momentum tensor"""
    return (.5 if majorana else 1) * M * M * MU / (48 * PI * MBAR**2) * max(1 - 4 * M * M / MU**2, 0)**1.5


def inflatons(rate=GAMMA):
    """inflatons per unit of final entropy"""
    u = 3 * rate**2 * MBAR**2; return R0 * u / MU / ((4 / 3) * (RAD * u)**.75 * (PI**2 * m.GSTAR / 30)**.25)


def omega(M=MODD, rate=GAMMA, majorana=True):
    return 2 * partial(M, majorana) / rate * inflatons(rate) * M * S0 / RHOC


def patch():
    """mean energy of a spin in a patch of level 4 over the mass at rest"""
    n = math.sqrt(4 * PI) * m.MPL / INV[4]; return math.sqrt(6 / PI) / n * INV[4] / 2 / MODD


def mode(k, M, lam, fixed=False):
    """One helicity in a fixed basis. The control keeps the eigenspaces at lam=1."""
    if fixed:
        # Same two energies at each time, commuting generators.
        return math.hypot(k, lam * M) / math.hypot(k, M) * mode(k, M, 1.)
    return np.array([[lam * M, k], [k, -lam * M]])


def uniform(M, delta=1e-3, T=200 * PI, fixed=False):
    """Pair amplitude at resonance in units of delta M T/2. All energies in units of mu."""
    k = math.sqrt(.25 - M * M)
    _, states = np.linalg.eigh(mode(k, M, 1.))
    def rhs(t, y):
        return -1j * (mode(k, M, 1 + delta * math.cos(t), fixed) @ y)
    sol = solve_ivp(rhs, (0, T), states[:, 1].astype(complex), method='DOP853',
                    rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    return abs(np.vdot(states[:, 0], sol.y[:, -1])) / (delta * M * T / 2)


def per_section(M=MODD, rate=GAMMA, points=300):
    """expansion rate in GeV and number in a section of level 5"""
    x = np.linspace(0, 19.5, points); lt, r, rad = SOL.sol(x); a = np.exp(x); H = np.sqrt(r / a**3 + rad / a**4) * rate
    n = 2 * partial(M) / rate * R0 * 3 * rate**2 * MBAR**2 / MU * -np.expm1(-np.exp(lt)) / a**3
    return H, n * 2 * PI**2 / INV[5]**3


def early(mass, points=16, kmin=.02, kmax=.8, tend=60.):
    """Comoving number of particles divided by the energy of the inflaton (1/GeV) that the end of inflation makes for a Majorana fermion with the constant mass `mass` (units of mu) in the metric of matter lambda^2 g."""
    v = lambda y: (1 - math.exp(y))**2; dv = lambda y: -2 * math.exp(y) * (1 - math.exp(y)); hub = lambda y: math.sqrt(y[1]**2 + v(y[0]))
    x0 = math.log(.10); y0 = [x0, -dv(x0) / (6 * math.sqrt(v(x0))), 0.]; end = lambda t, y: 3 * y[1]**2 - hub(y)**2; end.direction = 1
    s = solve_ivp(lambda t, y: [y[1], -3 * hub(y) * y[1] - dv(y[0]) / 2, hub(y)], (0, 110), y0, rtol=1e-11, atol=1e-13, method='DOP853', dense_output=True, events=end)
    te = s.t_events[0][0]; ne = s.sol(te)[2]; at = lambda t: (lambda y: (math.exp(y[0]), math.exp(y[2] - ne)))(s.sol(t))
    late = s.sol(te + tend); C = hub(late)**2 * math.exp(3 * (late[2] - ne)); ks = np.geomspace(kmin, kmax, points); out = []
    for k in ks:
        t0 = .02; grid = np.linspace(.02, te, 2000)
        for t in grid:                                  # begin when the wave is sixty times shorter than the horizon
            if k / at(t)[1] < 60: t0 = max(.02, t); break
        lam, a = at(t0); M = mass * lam * a; W = math.hypot(k, M)
        f = lambda t, y: (lambda la: (lambda M_, K_: [-1j * (M_ * y[0] + K_ * y[1]), -1j * (K_ * y[0] - M_ * y[1])])(mass * la[0], k / la[1]))(at(t))
        y = solve_ivp(f, (t0, te + tend), [complex(math.sqrt((W + M) / (2 * W))), complex(math.sqrt((W - M) / (2 * W)))], method='DOP853', rtol=1e-7, atol=1e-10).y[:, -1]
        lam, a = at(te + tend); th = .5 * math.atan2(k, mass * lam * a); out.append(abs(-math.sin(th) * y[0] + math.cos(th) * y[1])**2)
    b = np.array(out); n = 2 * np.trapezoid(ks**2 * b, ks) / (2 * PI**2); return n * MU / (3 * MBAR**2 * C), ks, b


def loops():
    """1 + (alpha C/pi)(5 + 3 ln(1/2)) - g_Y (3 + 2 ln(1/2)), scale mu/2"""
    import missing_states as MS
    lr = MS.from_above()['lr'](math.log(MU / 2)); ac = .75 * (lr[1]**2 + lr[2]**2) / (4 * PI); gy = 12 * lr[4]**2 / (16 * PI**2); ln = math.log(.5)
    return 1 + ac / PI * (5 + 3 * ln) - gy * (3 + 2 * ln), ac / PI * (5 + 3 * ln), -gy * (3 + 2 * ln)


if __name__ == '__main__':
    print(f'odd spin {MODD:.5g} GeV, part of the decays {partial(MODD) / GAMMA:.3g}, Omega h^2 = {omega():.4f}; Dirac {omega(majorana=False):.4f}')
    print('levels 3 to 6:', [f'{INV[k] / 2:.4g} GeV: {omega(INV[k] / 2):.3g}' for k in (3, 4, 5, 6)]); print('loops', loops())
    H, n = per_section(); print('per section at H = 1/R_5:', np.interp(-math.log(INV[5]), -np.log(H), n), 'at the decay rate', np.interp(-math.log(GAMMA), -np.log(H), n))
    e = early(INV[4] / 2 / MU)[0]; print('end of inflation, mass 1/2R_4: number/energy', e, 'per section at H = 1/R_5', e * 3 * MBAR**2 / INV[5] * 2 * PI**2, 'relative to the decay', e / (2 * partial(MODD) / GAMMA / MU))
