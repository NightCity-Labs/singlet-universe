"""Forward propagation from chapters 8, 11–13 to 15–19.

Call propagate with the same two running solutions used for the masses. The
fast calculation gives an equilibrium control. plasma=True also runs the
kinetic approximation for the heated plasma. The assumptions about the
odd particle, the sign of the vacuum and the closed pair remain conditional.

All energies are in GeV except where indicated. 'As' is 10^9 times the power.
"""
import importlib.util
import sys
from contextlib import contextmanager
from math import exp, isfinite, log, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
K = 1 / (16 * pi**2)
KMSMPC = 6.582119569e-25 / 3.0856775814913673e19  # GeV per km/s/Mpc
HBARC_CM = 1.973269804e-14                    # GeV cm
M_BARYON = .93827                             # GeV


@contextmanager
def _modules():
    """Load private instances of the chapters. Restore imports even on failure.

    The chapter programs capture constants at import time. In particular,
    first_quanta needs the new heavy masses *before* it computes its tables.
    """
    folder = ROOT / 'chapters' / '16_baryogenesis'
    prior = {}
    path = sys.path[:]

    def read(name, directory=folder):
        prior[name] = sys.modules.get(name)
        spec = importlib.util.spec_from_file_location(name, directory / (name + '.py'))
        obj = importlib.util.module_from_spec(spec)
        sys.modules[name] = obj
        spec.loader.exec_module(obj)
        return obj

    try:
        read('memo', ROOT / 'chapters')
        yield read
    finally:
        sys.path[:] = path
        for name, old in prior.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def _decay(lr, M3, mu, mbar, inv):
    """Chapter 15, with the finite part of chapter 17 dark.loops evaluated once."""
    t0 = log(mu / 2)

    def slope(t):
        _, gl, gr, _, yq, _, lam = lr(t)
        return K * (12 * (lam + yq**2) - 4.5 * (gl**2 + gr**2))

    run = exp(-quad(slope, t0, log(M3))[0])
    ends = 1 + 3 * (4 * pi / inv) * K * (1 / 3 - .137 - .5)
    _, gl, gr, _, yq, _, _ = lr(t0)
    finite = 1 + K * (3 * (gl**2 + gr**2) * (5 + 3 * log(.5))
                      - 12 * yq**2 * (3 + 2 * log(.5)))
    rate = 4 * run**2 * mu**3 / (192 * pi * mbar**2)
    return rate, rate * ends**2 * finite


def _power(model, pivot, tensor=False):
    """The two initial data of 15, Eq. modeinitial at k=πaH, as in its begin()."""
    k = model.at(pivot)[0]
    start = brentq(lambda n: log(k / (pi * model.at(n)[0])) + pivot - n, pivot - 12, pivot)
    z = exp(start - pivot) * (1 if tensor else sqrt(2 * model.at(start)[1]))
    norm = 1 / (z * sqrt(2 * k))
    initial = norm * np.exp(1j * pi) * np.array([(1 - 1j * pi) / pi, -pi])

    def rhs(n, u):
        H, eps, d, _ = model.at(n)
        drag = 3 - eps + (0 if tensor else d)
        return [u[1], -drag * u[1] - (k * exp(pivot - n) / H)**2 * u[0]]

    sol = solve_ivp(rhs, (start, pivot + 9), initial, method='DOP853',
                    rtol=1e-10, atol=1e-14 * norm)
    if not sol.success:
        raise RuntimeError(sol.message)
    return (8 if tensor else 1) * k**3 * abs(sol.y[0, -1])**2 / (2 * pi**2)


def _waves(I, mu, mbar, rate, gstar):
    """Chapter 15, forward normalization. Model.sky would first fit a measured A_s."""
    model = I.Model('radii', log(.02))
    rho = I.LIGHT * (model.swing() * (mu / rate)**2)**(4 / 3) * 3 * rate**2 * mbar**2
    a0 = (30 * rho / (pi**2 * gstar))**.25 * (gstar / I.G_NOW)**(1 / 3) / I.T_NOW
    folds = brentq(lambda n: log(.05 * I.PER_MPC * a0 / (model.at(model.end - n)[0] * mu)) + n, 35, 75)
    pivot = model.end - folds
    delta = np.array([-.5, -.25, 0., .25, .5])
    power = np.array([_power(model, pivot + d) for d in delta])
    ln_k = delta + np.log([model.at(pivot + d)[0] for d in delta])
    poly = np.polyfit(ln_k - ln_k[2], np.log(power), 3)
    return dict(As=1e9 * power[2] * (mu / mbar)**2, ns=1 + poly[2],
                r=_power(model, pivot, True) / power[2], efolds=folds)


def _logarithm(sm, lr, MN, MWR, M3):
    """One-loop running of the charged tau above MWR, as in 16/chapter_check.

    The LR entry [5] is the common unit, not the physical tau. The finite
    term at the upper end is added.
    """
    tn, tw, t3 = map(log, (MN, MWR, M3))

    def rhs(t, state):
        gb, gl, gr, _, yq, _, _ = lr(t)
        return [K * (6 * yq**2 - 2.25 * (gb**2 + gl**2 + gr**2)), exp(2 * state[0])]

    low = quad(lambda t: (sm(t)[5] / sm(tn)[5])**2, tn, tw)[0]
    high = solve_ivp(rhs, (tw, t3), [log(sm(tw)[5] / sm(tn)[5]), 0.],
                     rtol=2e-10, atol=1e-12)
    if not high.success:
        raise RuntimeError(high.message)
    log_ratio, area = high.y[:, -1]
    return low + area + exp(2 * log_ratio) * (log(2.5) + .2)


def _pressure(g3sq, g2sq, gysq, yt):
    """Chapter 16, five orders of six-flavor QCD and the electroweak estimate."""
    x = g3sq / (4 * pi**2)
    qcd = 8 * pi**2 / 45 * (
        -3.75 * x * 3.5 + 30 * (2 * x)**1.5 + 135 * x**2 * log(2 * x)
        + x**2 * (237.2 + 15.97 * 6 - .413 * 36) - x**2.5 * sqrt(2) * (799.2 + 21.96 * 6 - 1.926 * 36))

    def ew(n, g, c):
        return -n * g / 144 * c + n * (g * 11 / 6)**1.5 / (12 * pi)

    delta = qcd + ew(3, g2sq, 10.75) + ew(1, gysq, 13.75) - 3 * yt**2 * 5 / 288
    return 106.75 + delta * 90 / pi**2


def _top_channels(p, Q, P):
    """Additional top processes."""
    *L, w, s, t, u, q2 = p.t_events()
    y2 = Q.YT**2
    mass = Q.G3 * 4 / 3 + Q.G2 * .375 + Q.GY * .12 + y2 / 4
    tt = t * (1 + P.FSCREEN * mass / (4 * q2))

    def add(kinds, strength):
        signs = tuple(P.sgn(k) for k in kinds)
        weights = w * p.occupied(L, signs) * strength
        p.add(p.blocks(L, weights), kinds, (1, 1, -1, -1), 1.)

    for boson, g, a, b, c in [('g', Q.G3, 4 / 3, 0., 0.), ('W', Q.G2, 0., .75, 0.),
                             ('B', Q.GY, 1 / 9, -1 / 12, 1 / 3)]:
        def gauge(kinds, part):
            add(kinds, 24 * y2 * g * np.maximum(part, 0.))
        gauge('QuH' + boson, (-a * s + c * u) / tt)
        gauge('Qu' + boson + 'H', (-a * s + b * u) / tt)
        gamma = a * u**2 / (s * tt)
        gauge('QH' + boson + 'u', -(gamma + b * s / tt + c * t / s))
        gauge('uH' + boson + 'Q', -(gamma + b * t / s + c * s / tt))
    tt = t * (1 + P.FSCREEN * Q.G3 / (3 * q2))
    add('QuQu', 36 * y2**2)
    for f, n in [('Q', 12), ('u', 6)]:
        add(f + 'H' + f + 'H', n * y2**2 * np.maximum(-u / s, 0.))
        add(f + 'HH' + f, -n * y2**2 * s / tt)
        add(f + f + 'HH', n * y2**2 * u / tt)


def _plasma(read, m, inputs, couplings, sm, grid):
    """The joint response of the plasma.

    Below 40 T use the linear response. Above it follow the first quanta
    explicitly. Adding the full first-quanta result would count them twice.
    """
    Q = read('first_quanta')
    Q.G3, Q.G2, Q.GY, Q.YT = couplings
    Q.MD = 2 * Q.G3, 11 / 6 * Q.G2, 11 / 6 * Q.GY
    Q.BATH = tuple(zip(couplings[:3], (Q.C3, Q.C2, Q.Y2), Q.MD))
    Q.LL = 1.18
    P = read('plasma')
    key = m.GR2, m.RATIO2
    scalars = .5 + 9 * Q.G3 / (4 * pi**2)
    m.TABLES[key] = m.Rates(*key, scalars=scalars)
    spin = m.spin_table(*key, scalars=scalars)
    p = P.Plasma(points=17)
    _top_channels(p, Q, P)

    def response(T):
        phi = p.solve(T)
        if not p.rest < 1e-8:
            raise ArithmeticError('Plasma energy projection did not converge')
        return P.tables(p, phi, points=13)[:2]

    if grid:
        # As in plasma_amount_check.py, interpolate each row
        # of each table in log(M_N/T). Keep the common scale of the couplings.
        xs = np.array([6, 8, 10, 12, 16, 21])
        tables = np.array([response(m.MU0 / x) for x in xs])
        tilt = tuple(np.array([[np.interp(log(x), np.log(xs), column)
                                for column in tables[:, mode, i, :].T]
                               for i, x in enumerate(m.Rates.X)]) for mode in (0, 1))
    else:
        tilt = response(4e9)
    extra = Q.Extra(low=p.top)

    # The NLO width correction belongs to the rate, not to the matrix
    # splitting already computed from the uncorrected Dirac couplings.
    g1, g2, _, yt, _, _, lam = sm(log(m.MU0))
    nlo = (-3 * yt**2 * (3.5 * K + 7 * pi**2 / 60 / 10**4)
           + (.6 * g1**2 + 3 * g2**2) * (29 / 8 * K - pi**2 / 80 / 10**4) - lam / 100)
    tree = m.dirac()
    D = m.splitting(tree, np.asarray(inputs['y']), inputs['log'], r=m.RATIO2)
    # Residual factors in plasma_amount_check.py for quark
    # exchange, sub-percent effects and momentum memory. Also show the
    # yield before the estimated +2.4% hypercharge correction (ch. 16).
    leading = .987 * .989 * 1.017 * m.amount(
        **inputs, A=tree * sqrt(1 + nlo), D=D, spin=spin, extra=extra, tilt=tilt, mix=.008)
    return leading


def propagate(*, planck, M3, M4, MN, MWR, m2_meV, m3_meV, lr, sm, ylep_N, v,
              plasma=False, steps=800, inv=128 * pi**2 / 27):
    """Use one particle solution throughout. v is the low-energy Fermi vev in GeV.

    lr and sm take ln(E/GeV), with the order of shared/couplings/couplings.py.
    ylep_N is (electron, muon, tau) at MN. plasma=True takes about a minute.
    plasma='grid' uses six temperatures for the response, taking a few minutes.
    Run serially because the chapter codes import each other by bare module name.
    """
    if not (0 < MN < MWR < M4 < M3 < planck and 0 < m2_meV < m3_meV):
        raise ValueError('Check scale order and units')
    if plasma not in (False, True, 'grid'):
        raise ValueError("plasma must be False, True or 'grid'")
    if not (len(ylep_N) == 3 and 0 < ylep_N[0] < ylep_N[1] < ylep_N[2] and v > 0):
        raise ValueError('Need the charged Yukawas at MN in increasing order and v > 0')
    mbar = planck / sqrt(8 * pi)
    mu = M4 * sqrt(383 / 405)
    M5 = M4**2 / (planck * (4 * sqrt(pi) / 3))
    odd = .5 * M5 * sqrt(124 / 135)
    rate0, rate = _decay(lr, M3, mu, mbar, inv)
    # Same representative temperature for all plasma couplings. The scale
    # 3πT/2 is the thermal one.
    g1, g2, g3, yt = sm(log(1.5 * pi * 4e9))[:4]
    couplings = (g3**2, g2**2, .6 * g1**2, yt)
    gstar = _pressure(*couplings)
    L = _logarithm(sm, lr, MN, MWR, M3)
    gamma4 = M4**3 / (3 * planck**2)

    with _modules() as read:
        I = read('inflation', ROOT / 'shared' / 'inflation')
        result = _waves(I, mu, mbar, rate, gstar)
        m = read('matter')
        m.MPL, m.MBAR, m.MU, m.MU0, m.M3 = planck, mbar, mu, MN, M3
        m.RATE4, m.GAMMA, m.GSTAR, m.VEV = mu, rate, gstar, v
        m.GR2, m.RATIO2 = float(lr(log(MWR))[2]**2), (MWR / MN)**2
        m.YE, m.YMU, m.YTAU = map(float, ylep_N)
        m.Y0 = sqrt(2) * gamma4 / (16 * pi * v)
        m.YB = 1.  # amount now returns n_B/s directly, without dividing by the observation.
        inputs = dict(rate=rate, y=(m.YE, m.YMU, m.YTAU), log=L,
                      g2=m.GR2, ratio2=m.RATIO2, steps=steps)
        equilibrium = m.amount(**inputs)
        dark = read('dark', ROOT / 'chapters' / '17_dark_matter')
        dark.MBAR, dark.MU = mbar, mu
        y_dark = 2 * dark.partial(odd) / rate * dark.inflatons(rate)
        if plasma:
            leading = _plasma(read, m, inputs, couplings, sm, plasma == 'grid')

    # Today's entropy follows from T0, using the chapter's instantaneous
    # decoupling convention. No measured Omega_b, Omega_c, Delta m² or H0.
    entropy = 2 * pi**2 / 45 * I.G_NOW * (I.T_NOW / HBARC_CM)**3
    rho_crit = 3 * (100 * KMSMPC * mbar)**2 / HBARC_CM**3
    omega_odd = y_dark * odd * entropy / rho_crit
    omega_nu = (m2_meV + m3_meV) * 1e-3 / 93.14 * (1.220890e19 / planck)**2
    h_lambda = (m2_meV * 1e-12)**2 / (sqrt(8 * pi) * planck)
    H = h_lambda / KMSMPC
    n_pair = 3 * h_lambda * planck**2 / (8 * pi**2 * .75)
    result.update(mu_GeV=mu, Gamma_tree_running_GeV=rate0, Gamma_phi_GeV=rate,
                  T_reheat_GeV=(90 / (pi**2 * gstar))**.25 * sqrt(rate * mbar),
                  gstar=gstar, inv_alpha_R=4 * pi / m.GR2, Lambda_N=L, Y0=m.Y0,
                  m_odd_GeV=odd, omega_odd=omega_odd, omega_nu=omega_nu,
                  H_Lambda_km_s_Mpc=H, pair_spacing_fm=1e13 * HBARC_CM / n_pair**(1 / 3),
                  pair_splitting_eV=pi * h_lambda * 1e9)

    def density(y, suffix):
        omega_b = y * M_BARYON * entropy / rho_crit
        omega_m = omega_odd + omega_nu + omega_b
        return {'YB' + suffix: y, 'omega_b' + suffix: omega_b, 'omega_m' + suffix: omega_m,
                'H0' + suffix + '_km_s_Mpc': sqrt(H**2 + 1e4 * omega_m)}

    result.update(density(equilibrium, '_equilibrium'))
    if plasma:
        result.update(density(leading * 1.024, ''), YB_plasma_leading=leading)

    if not all(isfinite(x) for x in result.values()):
        raise ArithmeticError('Non-finite cosmology output')
    temperatures = 'Six-temperature' if plasma == 'grid' else 'One-temperature'
    return {**{k: float(x) for k, x in result.items()},
            'scope': (temperatures + ' plasma response including top channels, fixed residual rate factors '
                      'and +2.4% hypercharge estimate. ' if plasma else
                      'Equilibrium control only. No plasma lag, helicity or first quanta. ')
                     + 'Chapter 15 wave integration, corrected common decay rate and pressure. '
                       'Assumes one vacuum, the light-field loop, minimal Majorana propagation, '
                       'the vector-only odd mass and the closed-pair expansion law. '
                       'External inputs include T0=2.7255 K, transport coefficients, 0.93827 GeV per baryon '
                       'and the 93.14 eV conversion. omega denotes Omega h^2. Flat H0 neglects radiation '
                       'and uses the chapter entropy approximation. No late entropy refinement.'}
