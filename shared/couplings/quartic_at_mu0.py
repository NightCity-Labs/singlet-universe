"""The quartic coupling of the light Higgs field if two spins of the condensate do not interact at mu_0: python3 quartic_at_mu0.py (two minutes).

Every state of forces and matter then leaves m^4 (ln(m^2/mu_0^2) - 3/2)/64 pi^2. The two quarks beside the full condensate are waves of one mass each."""
import math, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import missing_states as MS

K = 1 / (16 * math.pi**2)
f = lambda x, c=1.5: np.where(x > 1e-300, x * x * (np.log(np.maximum(x, 1e-300)) - c), 0.)


def at_MR(b, yt):
    """lambda of the Standard Model at M_WR in MS-bar (V = lambda |H|^4, h^2 = 2|H|^2)"""
    g, gx, y = b[2], b[0] * math.sqrt(1.5), b[4]; gy = 1 / math.sqrt(1 / b[2]**2 + 1 / gx**2)
    d, D = yt**2 - y**2, 1 + gy**2 / b[1]**2
    return K / 4 * ((g * g / 2)**2 * (2 + D**2) - 24 * (y**4 + y * y * d + d * d))


def quarks(s, y, zq, zt, own, c):
    """the quark waves in units of 9 mu_0^4/64 pi^2, h^2 = y s(1-s); own: the squared mass of the condensate that trades"""
    q = y * s * (1 - s); a = own + zq * q; r = np.sqrt(np.maximum(a * a - 4 * zt * q * own, 0))
    return -12 / 9 * (f((a + r) / 2, c) + f((a - r) / 2, c) + f(a, c) - 2 * f(own, c))


def vectors(s, y):
    a, b, o = y * (1 - s), y * s, y * s * (1 - s); r = np.sqrt((a - b)**2 + 4 * o * o)
    return f((a + b + r) / 2) + f((a + b - r) / 2)


def lowest(zq, zt, c, free, trade):
    s = np.linspace(0, 1, 2001)[1:-1]; y = np.geomspace(.05, 1e4, 1200)[:, None] if free else np.array([[math.e]])
    U = vectors(s[None], y) + quarks(s[None], y, zq, zt, y if trade == 'all' else y * np.maximum(s, 1 - s)[None], c) + 1 / 2 * math.e**2
    i = np.unravel_index(U.argmin(), U.shape); return U[i], s[i[1]], y[i[0], 0]


if __name__ == '__main__':
    r0 = MS.from_above(); t = math.log(MS.MR11); b = r0['lr'](t); a = r0['sm'](t); yt = a[3]
    target = at_MR(b, yt); print(f'y_q {b[4]:.4f}, y_t {yt:.4f}, g_R {b[2]:.4f}: lambda(M_WR) = {target:+.5f}; chapter 12 has {a[6]:+.5f}')
    q = brentq(lambda q: MS.from_above(quart=q)['sm'](t)[6] - target, -.004, .008, xtol=1e-5); r = MS.from_above(quart=q); o = MS.full(quartic=q)
    print(f"from the Planck mass: M_t {r['mt']:.2f}, m_H {r['mh']:.2f}, m_H - 1.8 M_t {r['mh'] - 1.8 * r['mt']:.2f}; from the measured couplings: {o['mh'] - 1.8 * o['mt']:.2f}; measured -185.55(50)")
    zq, zt = 2 * b[4]**2 / b[2]**2, 2 * yt**2 / b[2]**2
    for trade in ('all', 'larger'):
        for c in (1.5, 1.4, 1.3, 1.2, 1.):
            print(f"trade with {trade:6s} number for matter {c}: energy above the vacuum, lowest at s = 1/2, y = e: {float(vectors(np.array(.5), math.e) + quarks(np.array(.5), math.e, zq, zt, math.e * (1 if trade == 'all' else .5), c) + math.e**2 / 2):+.3f}; lowest of all, y = e {lowest(zq, zt, c, False, trade)[0]:+.4f}; y free: {lowest(zq, zt, c, True, trade)[0]:+.4f} at s = {lowest(zq, zt, c, True, trade)[1]:.3f}, y = {lowest(zq, zt, c, True, trade)[2]:.2f}")
