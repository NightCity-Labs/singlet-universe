"""The plasma while the inflaton heats it: how far fast particles are from equilibrium, and what this does to the heavy neutrinos. Used by plasma_amount_check.py

f = f0 + f0 (1 +- f0) phi for each of the nine kinds of particles, linear in phi, energies in units of T.  C phi = (what the decay delivers) - eta z f0 (1 +- f0),  eta = J/4 rho
collisions   the matrix of C is a sum over reactions of (rate in equilibrium) x (vector of the change) x (the same vector), so that every reaction is in detailed balance with its reverse and energy is conserved exactly
split        one particle <-> two, the rates of first_quanta.py       exchange   a gauge boson between two particles        change    fermion + boson -> boson + fermion, two fermions -> two bosons
annihilate   two fermions -> two fermions or two scalars through a gauge boson        (leading order: Arnold, Moore, Yaffe, hep-ph/0302165; screening of the exchange as in arXiv:1401.3751)
deliver      the cascade of first_quanta.py above TOP, and what falls below TOP"""
import math
import numpy as np
from scipy.stats import qmc
import matter as m, first_quanta as Q
PI = math.pi; KIND = Q.KIND; I = Q.I; NK = len(KIND)
NU = dict(g=16, W=6, B=2, Q=36, u=18, d=18, l=12, e=6, H=4); BOSE = 'gWBH'; FERMI = 'Qudle'
IDX = (dict(g=6, Q=6, u=3, d=3), dict(W=4, Q=9, l=3, H=1), dict(Q=1, u=8, d=2, l=3, e=6, H=1)); DA = 8, 3, 1             # index of all states of a kind, for each gauge group; number of gauge bosons
G4 = Q.G3, Q.G2, Q.GY; MD2 = Q.MD
SCREEN, FSCREEN = math.exp(5 / 3) / 8, math.exp(2) / 4                 # over m_D^2 and over the squared mass g^2 C T^2/4 of a fast fermion: the screened exchanges then have the energy loss and the emission rate of the full leading order
YSHARE = {k: v / (6 if k in BOSE else 12) / (11 / 6) for k, v in IDX[2].items()}                                         # who is hit by the hypercharge
sgn = lambda k: 1 if k in BOSE else -1
f0 = lambda z, s: 1 / (np.expm1(z) + 1 - s)
def grid(top): return np.unique(np.r_[0, .05, .1, .2, .3, .45, .6, .8, np.arange(1, 24, .25), np.arange(24, top + .01, .5)])


class Plasma:
    def __init__(self, top=40., soft=1., screen=SCREEN, points=16, parts=('split', 'exchange', 'change', 'annihilate')):
        """soft: factor on the splitting of particles below 10 T"""
        self.top, self.z, self.soft, self.screen = top, grid(top), soft, screen; self.n = len(self.z); self.U = qmc.Sobol(5, seed=3).random_base2(points)
        self.K = np.zeros((NK * self.n,) * 2); [getattr(self, p)() for p in parts]
        v, w = np.polynomial.legendre.leggauss(6); a, b = self.z[:-1], self.z[1:]; E = ((a + b)[:, None] / 2 + (b - a)[:, None] / 2 * v).ravel(); wE = ((b - a)[:, None] / 2 * w).ravel(); i, t = self.hat(E)
        def weight(f): return np.bincount(np.r_[i, i + 1], np.r_[f * wE * (1 - t), f * wE * t], self.n)
        self.W = np.concatenate([weight(NU[k] * E**2 * f0(E, sgn(k)) * (1 + sgn(k) * f0(E, sgn(k))) / (2 * PI**2)) for k in KIND]); self.Wz = np.concatenate([weight(NU[k] * E**3 * f0(E, sgn(k)) * (1 + sgn(k) * f0(E, sgn(k))) / (2 * PI**2)) for k in KIND])

    def hat(self, E): i = np.clip(np.searchsorted(self.z, E, side='right') - 1, 0, self.n - 2); return i, (E - self.z[i]) / (self.z[i + 1] - self.z[i])
    def blocks(self, legs, w):
        """sum over events of w x hat(leg a) x hat(leg b) for each pair of legs"""
        n = self.n; h = []
        for E in legs: i, t = self.hat(E); h.append(((i, 1 - t), (i + 1, t)))
        return [[sum(np.bincount(i * n + j, w * a * b, n * n) for i, a in p for j, b in q).reshape(n, n) for q in h] for p in h]
    def add(self, B, kinds, signs, c):
        for a, (k, s) in enumerate(zip(kinds, signs)):
            for b, (q, r) in enumerate(zip(kinds, signs)): self.K[I[k] * self.n:(I[k] + 1) * self.n, I[q] * self.n:(I[q] + 1) * self.n] += c * s * r * B[a][b]

    # ---- one <-> two
    def split(self):
        v, w = np.polynomial.legendre.leggauss(3); a, b = self.z[:-1], self.z[1:]; E = ((a + b)[:, None] / 2 + (b - a)[:, None] / 2 * v).ravel(); wE = ((b - a)[:, None] / 2 * w).ravel()
        v, w = np.polynomial.legendre.leggauss(48); v = (v + 1) / 2; w = w / 2; x = v**4 / (v**4 + (1 - v)**4); wx = w * 4 * (v * (1 - v))**3 / (v**4 + (1 - v)**4)**2; E_, x_ = np.meshgrid(E, x, indexing='ij'); E1, x1 = E_.ravel(), x_.ravel()
        for ch in Q.channels():
            i, j, k = ch[:3]; r = Q.rate(ch, x1, E1) * np.where(E1 < 10, self.soft, 1.) * np.outer(wE, wx).ravel() * NU[i] * E1**2 * f0(E1, sgn(i)) / (2 * PI**2) * (1 + sgn(j) * f0(x1 * E1, sgn(j))) * (1 + sgn(k) * f0((1 - x1) * E1, sgn(k)))
            r = r * (np.minimum(x1, 1 - x1) * E1 > .03) / (Q.LL if set(ch[:3]) <= {'B', 'e'} else 1.)                  # softer ones change nothing: their effect goes with the square of the energy, and the large numbers would cancel badly. The next order of the collisions, Q.LL, belongs to the nonabelian groups
            self.add(self.blocks((E1, x1 * E1, (1 - x1) * E1), r), (i, j, k), (1, -1, -1), 1.)

    # ---- two <-> two
    def pair(self):
        """energies of two particles: the first uniform, the second half uniform and half as in the plasma"""
        U, top = self.U, self.top; p = top * U[:, 0]; u = U[:, 1]; c = 2.5; norm = 1 - math.exp(-top / c); k = np.where(u < .5, 2 * u * top, -c * np.log(1 - np.clip(2 * u - 1, 0, 1) * norm)); return p, k, top / (.5 / top + .5 * np.exp(-k / c) / c / norm)
    def t_events(self):
        p, k, w = self.pair(); U = self.U; q0 = .01; q1 = p + k; ok = q1 > 2 * q0; L = np.log(np.maximum(q1, 2 * q0) / q0); q = q0 * np.exp(L * U[:, 2]); lo, hi = np.maximum(-q, q - 2 * p), np.minimum(q, 2 * k - q); o = lo + (hi - lo) * U[:, 3]; f = PI * U[:, 4]
        p1, k1 = p + o, k - o; w = w * ok * L * q * np.maximum(hi - lo, 0) * 2 * PI / (512 * PI**6) / len(p) * (p1 > 0) * (k1 > 0) * (p1 < self.top) * (k1 < self.top); t = np.minimum(o * o - q * q, -1e-12)
        s = -t / (2 * q * q) * ((p + p1) * (k + k1) + q * q - np.cos(f) * np.sqrt(np.maximum((4 * p * p1 + t) * (4 * k * k1 + t), 0))); return p, k, np.clip(p1, 1e-9, self.top), np.clip(k1, 1e-9, self.top), w, s, t, -s - t, q * q
    def occupied(self, legs, s): p, k, p1, k1 = legs; return f0(p, s[0]) * f0(k, s[1]) * (1 + s[2] * f0(p1, s[2])) * (1 + s[3] * f0(k1, s[3]))
    def exchange(self):
        *L, w, s, t, u, q2 = self.t_events()
        for g2, ix, dA, md in zip(G4, IDX, DA, MD2):
            for sa in (1, -1):
                for sb in (1, -1):
                    A, B = [k for k in ix if sgn(k) == sa], [k for k in ix if sgn(k) == sb]
                    M = self.blocks(L, w * self.occupied(L, (sa, sb, sa, sb)) * 4 * g2**2 * dA * (s * s + u * u) / 2 / (t * (1 + self.screen * md / q2))**2)
                    for a in A:
                        for b in B: self.add(M, (a, b, a, b), (1, 1, -1, -1), ix[a] * ix[b] / 4)
    def change(self):
        *L, w, s, t, u, q2 = self.t_events()
        for f in FERMI:
            h = {k: g * C[f] for k, g, C in (('g', Q.G3, Q.C3), ('W', Q.G2, Q.C2), ('B', Q.GY, Q.Y2)) if f in C}; tt = t * (1 + self.screen / SCREEN * FSCREEN * sum(h.values()) / 4 / q2); d = NU[f] / 2
            M = self.blocks(L, w * self.occupied(L, (-1, 1, 1, -1)) * 8 * d * -s / tt); N = self.blocks(L, w * self.occupied(L, (-1, -1, 1, 1)) * 4 * d * u / tt)
            for a in h:
                for b in h: self.add(M, (f, a, b, f), (1, 1, -1, -1), h[a] * h[b] / 2); self.add(N, (f, f, a, b), (1, 1, -1, -1), h[a] * h[b])
    def annihilate(self):
        p, k, w = self.pair(); U = self.U; om = p + k; q0 = abs(p - k); q = q0 + (om - q0) * U[:, 2]; p1 = (om - q) / 2 + q * U[:, 3]; k1 = om - p1; f = PI * U[:, 4]; s = np.maximum(om**2 - q**2, 1e-12)
        w = w * (om - q0) * q * 2 * PI / (512 * PI**6) / len(p) * (p1 < self.top) * (k1 < self.top); t = s / (2 * np.maximum(q, 1e-9)**2) * ((p - k) * (p1 - k1) - q * q + np.cos(f) * np.sqrt(np.maximum((4 * p * k - s) * (4 * p1 * k1 - s), 0))); u = -s - t; L = p, k, np.clip(p1, 1e-9, self.top), np.clip(k1, 1e-9, self.top)
        F, S = self.blocks(L, w * self.occupied(L, (-1,) * 4) * 4 * (t * t + u * u) / 2 / s**2), self.blocks(L, w * self.occupied(L, (-1, -1, 1, 1)) * 4 * t * u / s**2)
        for g2, ix, dA in zip(G4, IDX, DA):
            for a in ix:
                if a in FERMI:
                    for b in ix:
                        if b in FERMI: self.add(F, (a, a, b, b), (1, 1, -1, -1), g2**2 * dA * ix[a] * ix[b] / 4 / 2)
                        elif b == 'H': self.add(S, (a, a, b, b), (1, 1, -1, -1), g2**2 * dA * ix[a] * ix[b] / 4)

    # ---- what the decay delivers below TOP, for one decay
    def deliver(self, T, n=150):
        keep = Q.BATHMIX; Q.BATHMIX = keep[:2] + (YSHARE,)
        try: e, time = Q.cascade(T, n=n, low=self.top)
        finally: mix, Q.BATHMIX = Q.BATHMIX, keep
        h = math.log(e[0] / e[1]); b = np.zeros((NK, self.n)); low = self.top * math.exp(-h); v, w = np.polynomial.legendre.leggauss(1000); v = (v + 1) / 2; w = w / 2; x = v**4 / (v**4 + (1 - v)**4); wx = w * 4 * (v * (1 - v))**3 / (v**4 + (1 - v)**4)**2; on = np.minimum(x, 1 - x) * e[0] > .01; x, wx = x[on], wx[on]
        def put(k, E, r): i, t = self.hat(E); np.add.at(b[I[k]], i, r * (1 - t)); np.add.at(b[I[k]], i + 1, r * t)
        def fall(a, k, f, r):
            E = f * e[a]; near = (E < self.top) & (E >= low); t = np.clip((E - low) / (self.top - low), 0, 1); put(k, np.where(near, low, np.minimum(E, low)), r * np.where(near, 1 - t, E < low))
        gain = [np.concatenate([[0.], np.zeros(self.n - 1)]) for _ in MD2]; soft_energy = np.zeros(3)
        for a in range(n):
            for c in Q.channels(): r = Q.rate(c, x, e[a]) * wx * time[a, I[c[0]]]; fall(a, c[1], x, r); fall(a, c[2], 1 - x, r)
            hit, soft = Q.collisions(e[a], x)
            for j, ((g, C, md), r, z, mx) in enumerate(zip(Q.BATH, hit, soft, mix)):
                for k, c in C.items():
                    w_ = c * r * wx * time[a, I[k]]; fall(a, k, 1 - x, w_); [fall(a, q, x, w_ * s) for q, s in mx.items()]; soft_energy[j] += c * z * time[a, I[k]]
                    if a == n - 1: put(k, np.array([low]), np.array([c * z / (e[a] * (1 - math.exp(-h))) * time[a, I[k]]]))
        # energy given to the plasma in small portions: -d/dk of k^2 f0 (1 +- f0) for each kind
        E = np.linspace(.02, 30, 3000); dE = E[1] - E[0]
        for j, ix in enumerate(IDX):
            prof = {k: -np.gradient(v * E**2 * f0(E, sgn(k)) * (1 + sgn(k) * f0(E, sgn(k))), dE) for k, v in ix.items()}; tot = sum((E * q).sum() * dE for q in prof.values()); [put(k, E, q * dE / tot * soft_energy[j]) for k, q in prof.items()]
        return b, e, time

    def solve(self, T, fill=1., first=1.):
        """phi for each kind at the nodes, for J = 1 in units of T^5"""
        b, *_ = self.deliver(T); mu = m.MU / T; z = np.tile(self.z, NK); self.energy = float(b.ravel() @ z / mu); b = b.ravel() / (b.ravel() @ z) * first - self.Wz / (self.Wz @ z) * fill; s = np.sqrt(self.W); A = self.K / s[:, None] / s; y = b / s; o = s * z; o = o / np.linalg.norm(o); y = y - o * (o @ y)
        q = np.linalg.solve(A + np.outer(o, o) * np.trace(A) / len(A), y); q -= o * (o @ q); self.rest = float(np.abs(A @ q - y).max() / np.abs(y).max()); return (q / s).reshape(NK, -1)


def tables(P, phi, points=14):
    """[production - removal of heavy neutrinos by the reactions with W_R]/(their rate), and the mean of phi_l + phi_H over the decays into l h, for J = 1, at the points (x, y) of matter.Rates"""
    r = m.TABLES[(m.GR2, m.RATIO2)]; U = qmc.Sobol(5, seed=1).random_base2(points).T; R, G, MW = r.R, r.G, r.MW; F = m.fermi; dot = m.dot; val = lambda k, E: np.where(E < P.top, np.interp(E, P.z, phi[I[k]]), 0); lep = lambda E: val('e', E); qk = lambda E: (val('u', E) + val('d', E)) / 2
    W, Y, each = (np.zeros((len(r.X), len(r.Y)) + s) for s in ((), (), (4,)))
    for a, X in enumerate(r.X):
        T = 1 / X
        for b, yy in enumerate(r.Y):
            p = yy / math.sqrt(X); E = math.sqrt(1 + p * p); o = np.ones(U.shape[1]); N = np.vstack([E * o, 0 * o, 0 * o, p * o]); q2 = U[0]
            l = m.boost(N, m.direction((1 - q2) / 2, U[1], U[2])); c = m.boost(N - l, m.direction(np.sqrt(q2) / 2, U[3], U[4])); d = N - l - c
            v = dot(N, d) * dot(l, c) / ((q2 - R)**2 + R * G**2) * (1 - F(l[0], T)) * (1 - F(c[0], T)) * (1 - F(d[0], T)) * (1 - q2); part = [(v * (lep(l[0] * X) + qk(c[0] * X) + qk(d[0] * X))).mean() / v.mean()]
            y = U[0] * (1 - 1e-12); k = -3 * T * np.log(1 - y); lo, hi = 1 + 2 * k * (E - p), 1 + 2 * k * (E + p)
            for kind in ('s', 't', 'back'):
                S = lo + (hi - lo) * U[1]; J = 1.
                if kind != 't': g = MW * G; A, B = np.arctan((lo - R) / g), np.arctan((hi - R) / g); S = np.clip(np.where(U[4] < .5, S, R + g * np.tan(A + (B - A) * U[1])), lo, hi); J = 1 / (.5 + .5 * (hi - lo) * g / ((S - R)**2 + g * g) / (B - A))
                cs = np.clip((E - (S - 1) / (2 * k)) / p, -1, 1); K = k * np.vstack([o, np.sqrt(1 - cs * cs), 0 * o, cs]); m2 = 1. if kind == 'back' else 0.
                l = m.boost(N + K, m.direction((S - m2) / (2 * np.sqrt(S)), U[2], U[3])); q = N + K - l; v = k * J / (1 - y) * F(k, T) * (1 - F(l[0], T)) * (1 if m2 else 1 - F(q[0], T)) * (1 - m2 / S)
                v = v * (dot(N, K) * dot(l, q) + dot(N, q) * dot(l, K)) / (1 - 2 * dot(N, l) - R)**2 if kind == 't' else v * dot(N, l) * dot(K, q) / ((S - R)**2 + R * G**2)
                h = dict(s=lambda: qk(l[0] * X) + qk(q[0] * X) - lep(k * X), t=lambda: lep(l[0] * X) + qk(q[0] * X) - qk(k * X), back=lambda: lep(l[0] * X) - lep(k * X))[kind](); part.append((v * h).mean() / v.mean())
            g = r.at(np.array(float(X)), np.array(yy)); each[a, b] = np.array(part) * g / g.sum(); W[a, b] = each[a, b].sum(); c = np.linspace(-1, 1, 41); e1 = X * (E + p * c) / 2; Y[a, b] = np.trapezoid(val('l', e1) + val('H', e1[::-1]), c) / 2
    return W, Y, each
