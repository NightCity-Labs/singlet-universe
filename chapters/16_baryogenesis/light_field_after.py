"""The light scalar field after inflation: python3 light_field_after.py (a few seconds).

At the end of inflation the field is at most as large as the unpaired spins can carry, 3.5e11 GeV (chapter 15). It is followed here as a homogeneous field,
which is the most dangerous case, because a gradient only helps it to return:

    h'' + 3 H h' + dF/dh + lambda_H(h) h^3 = 0

with the quartic coupling of chapter 12 at the scale of the field and the free energy F of a plasma in equilibrium whose W, Z and top quark get their masses from h.
The inflaton is nonrelativistic matter and decays with the rate of chapter 15.
"""
import math, os, sys
import numpy as np
from scipy.integrate import quad, solve_ivp
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'couplings')]
import missing_states as c
import matter as m

HE = 9.5e12                                                          # Hubble rate at the end of inflation in GeV (chapter 15)
o = c.full(full=True); low, high = o['sm'], o['lr']
grid = np.geomspace(1e9, 2.9e16, 400); lam = np.array([(low if x < o['MR'] else high)(math.log(x))[6] for x in grid]); LAM = lambda h: np.interp(np.log(np.maximum(h, 1e9)), np.log(grid), lam)
_, _, _, YQ, *_ = low(math.log(.99 * o['MR'])); G2, GP2 = low(math.log(.99 * o['MR']))[1]**2, .6 * low(math.log(.99 * o['MR']))[0]**2
ys = np.r_[0, np.geomspace(1e-4, 900, 160)]


def slope(s):
    """derivative of the thermal integral with respect to m^2/T^2, bosons (s = 1) and fermions (s = -1)"""
    w = lambda k, y: math.sqrt(k * k + y + 1e-14)
    return np.array([.5 * quad(lambda k: k * k / w(k, y) / (math.exp(w(k, y)) - s), 0, 60, limit=300)[0] for y in ys])


BOSE, FERMI = slope(1), slope(-1)


def thermal(h, T):
    """(dF/dh)/h, the square of the thermal mass for small h"""
    x = (h / T)**2; return T * T / math.pi**2 * sum(n * q * np.interp(q * x, ys, t, right=0) for n, q, t in ((6, G2 / 4, BOSE), (3, (G2 + GP2) / 4, BOSE), (12, YQ**2 / 2, FERMI)))


def run(h0, plasma=True, folds=14.):
    """returns the e-folds after the end of inflation, the field and the temperature in GeV, and whether the field runs away"""
    r0 = 3 * HE**2 * m.MBAR**2; temp = lambda q: (30 * np.exp(q) / (math.pi**2 * m.GSTAR))**.25
    def rhs(N, y):
        rp = r0 * math.exp(-3 * N); rad = math.exp(y[2]); H = math.sqrt((rp + rad) / 3) / m.MBAR
        return [y[1] / H, -3 * y[1] - ((thermal(abs(y[0]), temp(y[2])) if plasma else 0) * y[0] + float(LAM(abs(y[0]) + 1)) * y[0]**3) / H, -4 + m.GAMMA * rp / (H * rad)]
    def lost(N, y): return abs(y[0]) - 1e15
    lost.terminal = True
    s = solve_ivp(rhs, (0, folds), [h0, 0., math.log(r0 * 1e-12)], method='LSODA', rtol=1e-7, atol=[1e3, 1e13, 1e-8], events=lost, max_step=.02)
    return s.t, s.y[0], temp(s.y[2]), bool(s.t_events[0].size)


if __name__ == '__main__':
    print(f'thermal mass {math.sqrt(thermal(1., 1e10)) / 1e10:.3f} T; lambda at 3.5e11 GeV {LAM(3.5e11):.5f}, sqrt|lambda| h = {math.sqrt(-LAM(3.5e11)) * 3.5e11:.2e} GeV')
    for h0 in (3.5e11, 3.5e12, 5e12, 6e12, 1e13):
        t, h, T, gone = run(h0); top = lambda a: abs(h[(t > a - .5) & (t < a + .5)]).max()
        print(f'{h0:.1e} GeV: largest temperature {T.max():.1e} GeV;', f'runs away after {t[-1]:.1f} e-folds' if gone else 'returns, amplitude after 2, 4, 6, 8 e-folds ' + ' '.join(f'{top(a):.1e}' for a in (2, 4, 6, 8)))
    t, h, T, gone = run(3.5e11, plasma=False, folds=16.); print(f'3.5e11 GeV without a plasma: runs away after {t[-1]:.1f} e-folds' if gone else 'returns without a plasma')
