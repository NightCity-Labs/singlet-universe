"""Heavy neutrinos from the first quanta of the light field, before these reach equilibrium, and the matter that they add. python3 first_quanta.py

cascade     two quanta of the light field with the energy mu/2 split in the plasma into all particles of the Standard Model, with the suppression by many soft
            scatterings (Landau, Pomeranchuk, Migdal) in leading logarithm; the result is the time that particles of each kind spend at each energy, for one decay
made        on their way right-handed quarks meet antiquarks of the plasma at the resonance of W_R, or exchange a W_R with it, and a heavy neutrino appears
left        each neutrino is followed with the equations of matter.py at its own momentum; those that a W_R returns are followed again
Scatterings with large recoil and the light field through W_R are not included.
"""
import math
import numpy as np
import matter as m
PI = math.pi; M = m.MU0; MW2 = m.RATIO2; G2R = m.GR2
G3, G2, GY, YT = .417, .322, .163, .521                               # squares of the measured couplings and the top coupling near 2e10 GeV
KIND = ['g', 'W', 'B', 'Q', 'u', 'd', 'l', 'e', 'H']; I = {k: i for i, k in enumerate(KIND)}
C3 = dict(g=3, Q=4 / 3, u=4 / 3, d=4 / 3); C2 = dict(W=2, Q=.75, l=.75, H=.75); Y2 = dict(Q=1 / 36, u=4 / 9, d=1 / 9, l=.25, e=1, H=.25)
MD = 2 * G3, 11 / 6 * G2, 11 / 6 * GY                                 # Debye masses squared over T^2
BATH = ((G3, C3, MD[0]), (G2, C2, MD[1]), (GY, Y2, MD[2]))


def channels():
    """(parent, daughter with x, daughter with 1 - x, coupling^2, splitting function)"""
    ff, ss = lambda x: (x * x + (1 - x)**2) / 4, lambda x: x * (1 - x) / 2; vv = lambda c: lambda x: c * (1 - x * (1 - x))**2 / (x * (1 - x)); fv = lambda c: lambda x: c * (1 + (1 - x)**2) / x; sv = lambda c: lambda x: c * 2 * (1 - x) / x
    r = [('g', 'g', 'g', G3, vv(3)), ('W', 'W', 'W', G2, vv(2)), ('W', 'H', 'H', G2, ss), ('B', 'H', 'H', GY, lambda x: 2 * ss(x) * 2 * Y2['H'])]
    n = dict(Q=(6, 3, 2), u=(3, 3, 1), d=(3, 3, 1), l=(3, 1, 2), e=(3, 1, 1))
    for f, (fl, c, w) in n.items():
        if f in C3: r += [('g', f, f, G3, lambda x, k=fl: k * ff(x))]
        if f in C2: r += [('W', f, f, G2, lambda x, k=3 * c: k * ff(x))]
        r += [('B', f, f, GY, lambda x, k=(3 * c * w * 2 * Y2[f]): k * ff(x))]
    for k in ('Q', 'u', 'd', 'l', 'e', 'H'):
        P = sv if k == 'H' else fv
        r += [(k, v, k, g, P(C[k])) for v, g, C in (('g', G3, C3), ('W', G2, C2), ('B', GY, Y2)) if k in C]
    return r + [('H', 'Q', 'u', YT**2, lambda x: 1.5 + 0 * x), ('Q', 'H', 'u', YT**2, lambda x: x / 2 / 3), ('u', 'H', 'Q', YT**2, lambda x: x / 3)]


def rate(ch, x, E):
    """dGamma/dx over T at the energy E (in T)"""
    i, j, k, g2, P = ch; q = 0
    for g, C, md in BATH:
        ci, cj, ck = (C.get(s, 0) for s in (i, j, k)); c = ((cj + ck - ci) + (ci + cj - ck) * (1 - x)**2 + (ci + ck - cj) * x * x) / 2
        a = g / (4 * PI) * md * np.maximum(c, 0); L = 1.
        for _ in range(8): L = np.log(1 + np.sqrt(np.maximum(x * (1 - x) * E * a * L, 1e-9)) / (SOFT * md))
        q = q + a * L
    return LL * g2 / (8 * PI**2) * P(x) * np.sqrt(q / (x * (1 - x) * E))


LL = 1.; SOFT = math.exp(2 * np.euler_gamma - 2) / 4                   # scale in the logarithm of the collisions over the Debye mass squared (next-to-leading logarithm)
PUSH = 1.
BATHMIX = (dict(g=.5, Q=.25, u=.125, d=.125), dict(W=4 / 11, Q=9 / 22, l=3 / 22, H=1 / 11), None)          # who is hit, by the shares in the Debye masses
def collisions(E, x):
    """recoil: kind that is hit -> rate dGamma/dx over T at which a particle with unit charge gives the energy x E to one of the plasma; and the loss by softer collisions, dE/dt over T^2. Together dE/dt = C alpha m_D^2/4 ln(3 E T/m_D^2)"""
    r = [PUSH * g / (4 * PI) * md / 4 / (E * x * x) * (1 + (1 - x)**2) / 2 * (x * E > 3) for g, _, md in BATH]; return r, [PUSH * g / (4 * PI) * md / 4 * math.log(9 / md + 1) for g, _, md in BATH]


def cascade(T, n=150, low=8., first='H'):
    """grid of energies and the time (in 1/T) that the products of one decay spend in each cell, for each kind"""
    E0 = m.MU / 2 / T; e = np.geomspace(E0, low, n); h = math.log(e[0] / e[1]); v, w = np.polynomial.legendre.leggauss(80); v = (v + 1) / 2; w = w / 2
    x = v**4 / (v**4 + (1 - v)**4); wx = w * 4 * (v * (1 - v))**3 / (v**4 + (1 - v)**4)**2; K = np.zeros((n, 9, n + 1, 9)); ch = channels()
    def put(a, i, k, f, r):                                           # one daughter of the kind k with the fraction f, shared between two cells so that number and energy are kept
        y = np.clip(-np.log(f) / h, 0, None); b = np.floor(y).astype(int); up, dn = np.exp(-b * h), np.exp(-(b + 1) * h); t = np.clip((f - dn) / (up - dn), 0, 1); b = a + b
        np.add.at(K[a, i, :, I[k]], np.minimum(b, n), r * t); np.add.at(K[a, i, :, I[k]], np.minimum(b + 1, n), r * (1 - t))
    for a in range(n):
        for c in ch:
            r = rate(c, x, e[a]) * wx; i = I[c[0]]; K[a, i, a, i] -= r.sum(); put(a, i, c[1], x, r); put(a, i, c[2], 1 - x, r)
        hit, soft = collisions(e[a], x)
        for (g, C, md), r, z, mix in zip(BATH, hit, soft, BATHMIX):
            for k, c in C.items():
                i = I[k]; w_ = c * r * wx; K[a, i, a, i] -= w_.sum() + c * z / (e[a] * (1 - math.exp(-h))); K[a, i, a + 1, i] += c * z / (e[a] * (1 - math.exp(-h))); put(a, i, k, 1 - x, w_)
                if mix: [put(a, i, q, x, w_ * v_) for q, v_ in mix.items()]
    s = np.zeros((n + 1, 9)); s[0, I[first]] = 2.; out = np.zeros((n, 9))
    for a in range(n): out[a] = np.linalg.solve(-K[a, :, a].T, s[a]); s[a + 1:] += np.einsum('i,ibj->bj', out[a], K[a, :, a + 1:])
    return e, out


# ------------------------------------------------------------------ heavy neutrinos, energies in units of M
GRID = np.array([1.0001, 1.05, 1.12, 1.25, 1.5, 1.9, 2.5, 3.5, 5, 8, 14, 25, 50, 120, 350.]); LG = np.log(GRID); u_, wu = np.polynomial.legendre.leggauss(24); u_, wu = (u_ + 1) / 2, wu / 2
SHARE = m.lepton_share(MW2); WAYS = 9.25 + 3 * SHARE
hat = lambda E: np.array([np.interp(np.log(np.clip(E, GRID[0], GRID[-1])), LG, y) for y in np.eye(len(GRID))])
def from_W(EW, along=0):
    """share in each cell of GRID for the neutrino of a W with the energy EW; along = 1 if the fast particle was a right-handed u (the neutrino prefers its direction), -1 for the antiparticle of d, 0 for the mean"""
    s = math.sqrt(MW2); g = np.maximum(EW / s, 1.); gb = np.sqrt(g * g - 1); e, k = (MW2 + 1) / (2 * s), (MW2 - 1) / (2 * s); c = 2 * u_ - 1; a = wu * ((1 + along * c) * (e + along * k * c) if along else 1.)
    return (hat(g[..., None] * e + gb[..., None] * k * c) * a / a.sum()).sum(-1)


@m.kept(lambda: sorted((k, v) for g in (globals(), vars(m)) for k, v in g.items() if isinstance(v, (int, float))))
def made(T, **k):
    """number of heavy neutrinos from one decay in each cell of GRID, at the temperature T in GeV; without those that a W_R returns"""
    e, time = cascade(T, **k); t = T / M; E = e * t; k0 = MW2 / (4 * E); y = np.linspace(.01, .99, 50); kk = k0[:, None] - t * np.log(1 - y); wy = np.exp((kk - k0[:, None]) / t) / (np.exp(kk / t) + 1); norm = np.exp(-k0 / t)
    # resonance: |M|^2 = g^2 M_W^2, one partner with the three colours fixed by that of the quark
    pole = G2R * MW2 / (16 * PI * E**2) * t * (wy.mean(1)); share = {z: np.einsum('gak,ak->ga', from_W(E[:, None] + kk, z), wy / wy.sum(1, keepdims=True)) for z in (-1, 0, 1)}; N = np.zeros(len(GRID)); R = pole * 3 * SHARE / WAYS / t
    for z, i, w in ((1, 'u', 1.), (-1, 'd', 1.), (0, 'H', .25)): N += share[z] @ (R * time[:, I[i]] * w)
    # exchange: q + e -> q' + N and e + q -> N + q', |M|^2 = g^4 s^2/(t - M_W^2)^2 or with u^2
    z, wz = np.polynomial.laguerre.laggauss(16); c, wc = np.polynomial.legendre.leggauss(12)
    for a in range(len(E)):
        s = 2 * E[a] * z[:, None] * t * (1 - c); f = z**2 * t**3 / (np.exp(z) + 1) * np.exp(z) * wz / (4 * PI**2); on = s > 1.02
        for q in u_:
            Q2 = q**3 * np.maximum(s - 1, 0); J = 3 * q * q * np.maximum(s - 1, 0); a1 = on * G2R**2 / (16 * PI) / (Q2 + MW2)**2 * J; w0 = wu[np.argmin(abs(u_ - q))] * (f[:, None] * wc * (1 - c) * a1)
            s1 = np.maximum(s, 1.02); y = np.clip((Q2 + 1) / s1, 1e-9, 1); small = y * E[a] + (1 + Q2 * (1 - y)) / (4 * y * E[a])          # light-cone fraction y of the neutrino, with its mass and transverse momentum
            v = np.clip(1 - Q2 / s1, 1e-9, 1); large = v * E[a] + (1 + np.maximum((1 - v) * (v * s1 - 1), 0)) / (4 * v * E[a])
            back = np.maximum(1 - Q2 / np.maximum(s, 1e-9), 0)**2
            # a quark meets a lepton of the plasma (3 families, one spin): the neutrino is slow; a lepton meets a quark or an antiquark (9 each): it is fast
            N += np.einsum('gij,ij->g', hat(small), w0 * 3 * (1 + back) / 2) / t * (time[a, I['u']] + time[a, I['d']]) + np.einsum('gij,ij->g', hat(large), w0 * 9 * (1 + back)) / t * time[a, I['e']]
    return N


HEATS = np.array([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10.]) * 1e9
class Extra:
    """what matter.amount needs: number made per decay at each energy, rates at these energies, and the neutrinos that a W_R returns"""
    def __init__(self, factor=1., again=True, **k):
        self.tab = factor * np.array([made(T, **k) for T in HEATS]); self.back = again; self.rtab = None
    def __getstate__(self): return self.tab, self.back                                      # for the key of a kept result
    def rates(self, x, table):
        if self.rtab is None or self.table is not table:
            self.table, self.X = table, np.array([4, 5, 6, 7, 8.5, 10, 12, 14, 17, 21, 28.]); p = np.sqrt(GRID**2 - 1); self.rtab = np.array([[table.all(q, 1 / X) for q in p] for X in self.X]); self.ret = np.array([[self.shares(E, 1 / X) for E in GRID] for X in self.X])
        self.i = lambda y: np.array([np.interp(np.log(x), np.log(self.X), v) for v in y.reshape(len(self.X), -1).T]).T.reshape((len(x),) + y.shape[1:])
        return np.exp(self.i(np.log(self.rtab.sum(2) + 1e-300)))
    def shares(self, E, t):
        """energies of the neutrinos from the W_R that one of energy E makes with a lepton of the plasma"""
        k0 = (MW2 - 1) / (2 * (E + math.sqrt(E * E - 1))); k = k0 - t * np.log(1 - np.linspace(.01, .99, 50)); w = 1 / (np.exp(k0 / t) + np.exp((k0 - k) / t)) ; w = w / w.sum(); return from_W(E + k) @ w
    def __call__(self, x, table):
        w = np.array([np.interp(np.log(M / x), np.log(HEATS), v, left=0) for v in self.tab.T]).T; return GRID, w
    def again(self, w, life, x, table):
        if not self.back: return w
        r = np.exp(self.i(np.log(self.rtab[..., 3] + 1e-300))) * life; P = r[..., None] * self.i(self.ret); return np.linalg.solve(np.eye(len(GRID)) - np.swapaxes(P, 1, 2), w[..., None])[..., 0]


if __name__ == '__main__':
    for T in (3e9, 4e9, 6e9, 8e9):
        e, tm = cascade(T); N = made(T); print(f'{T:.0e}  N per decay {N.sum():.4f}  by energy ' + ' '.join(f'{q:.3f}' for q in N))
    print('kinds at E = 3e11 GeV, share of the time:', dict(zip(KIND, (tm[np.argmin(abs(e * T - 3e11))] / tm[np.argmin(abs(e * T - 3e11))].sum()).round(3))))
    for line in 'hl':
        X = Extra() if line == 'h' else X; a, b = m.amount(line=line), m.amount(line=line, extra=X); print(f'loop momentum {line}: plasma alone {a:.4f}, with the first quanta {b:.4f}, +{100 * (b / a - 1):.1f}%')
