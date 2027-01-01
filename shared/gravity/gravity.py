"""Every number and identity of gravity.tex: python3 gravity.py (a few seconds). Exact arithmetic unless a line says numerical.
Units hbar = c = k_B = 1, and R = 1 for the radius of the horizon where it does not appear."""
import math

import mpmath as mp
import numpy as np
import sympy as sp

Q = sp.Rational
OK = []


def check(name, a, b, tol=None):
    good = sp.simplify(sp.nsimplify(a) - sp.nsimplify(b)) == 0 if tol is None else abs(float(a) - float(b)) <= tol
    OK.append(good)
    print(f"  {'ok ' if good else 'BAD'} {name}: {a}" + ('' if tol is None else f'  (expected {b})'))


# ---------------------------------------------------------------- the spectra on the four-sphere (Euclidean static patch)
# number of eigenvalues c3 nu^3 + c1 nu at nu^2 - m, nu = nu0, nu0+1, ...
SPEC = {'scalar': (Q(1, 3), Q(-1, 12), Q(1, 4), Q(3, 2)),               # -box + R/6
        'Weyl': (Q(2, 3), Q(-2, 3), Q(0), Q(2)),                        # square of the Dirac operator, two components
        'transverse': (Q(1), Q(-9, 4), Q(1, 4), Q(5, 2)),               # transverse vectors, -box + Ricci
        'ghost': (Q(1, 3), Q(-1, 12), Q(9, 4), Q(5, 2))}                # -box on scalars without the constant mode


def heat(name):
    """exact coefficients of t^-2, t^-1 and t^0 in sum (c3 nu^3 + c1 nu) exp(-t (nu^2 - m))"""
    c3, c1, m, n0 = SPEC[name]
    z = lambda k: sp.zeta(-k, n0)
    return (c3 / 2, (c1 + c3 * m) / 2, sp.nsimplify(c3 * z(3) + c1 * z(1) + c1 * m / 2 + c3 * m**2 / 4))


def trace(name, t):
    c3, c1, m, n0 = map(float, SPEC[name])
    top = int(math.sqrt(60 / t)) + 10
    return sum((c3 * v**3 + c1 * v) * math.exp(-t * (v * v - m)) for v in (n0 + i for i in range(top)))


H = {k: heat(k) for k in SPEC}
FIELD = {'scalar': H['scalar'], 'Weyl': tuple(-x for x in H['Weyl']),
         'vector': tuple(a - b - c for a, b, c in zip(H['transverse'], H['ghost'], (0, 0, 2)))}   # 2 for the constant ghost mode
HEL = {'scalar': (0, 1), 'Weyl': (Q(1, 2), 2), 'vector': (1, 2)}        # |h| and number of states
MULT = {'real scalar': (1, 0, 0), 'Weyl fermion': (0, 1, 0), 'vector': (0, 0, 1), 'N=1 vector': (0, 1, 1),
        'N=2 hyper': (4, 2, 0), 'N=2 vector': (2, 2, 1), 'N=4 vector': (6, 4, 1)}
total = lambda m, f: sum(n * f(k) for n, k in zip(MULT[m], FIELD))


def full_trace(mult, t):
    s, w, v = MULT[mult]
    return s * trace('scalar', t) - w * trace('Weyl', t) + v * (trace('transverse', t) - trace('ghost', t) - 2)


# ---------------------------------------------------------------- formulas in the helicity
sign = lambda h: (-1)**int(2 * h)
A_OF = lambda h: sign(h) * (1 - 30 * h**2 + 60 * h**4) / Q(360)
QUAD = lambda h: -sign(h) * h**2 / Q(3)
BOX = lambda h: sign(h) * (1 - 10 * h**2)
STR = lambda p: sum(sign(h) * n * h**p for h, n in ((0, 6), (Q(1, 2), 8), (1, 2)))


def planck(h):
    """energy density of one helicity state on R x H^3 at T = 1/2 pi R, from modes (w^2 + h^2)/2 pi^2"""
    boson = sign(h) > 0
    w3 = Q(1, 240) if boson else Q(7, 1920)                              # int w^3/(e^(2 pi w) -+ 1)
    w1 = Q(1, 24) if boson else Q(1, 48)
    return (w3 + h**2 * w1) / (2 * sp.pi**2)


# ---------------------------------------------------------------- the curvature in terms of the spins of a pair
def turns():
    """the states |0>, |j> = i sigma_j |0> of a pair, the six rotations (A, then B) as 4 x 4 matrices, and the couple as a 4 x 4 matrix"""
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]; one = np.eye(2)
    sing = np.array([0, 1, -1, 0], complex) / math.sqrt(2); U = np.array([sing] + [1j * np.kron(x, one) @ sing for x in s]).T
    g = np.array([(U.conj().T @ np.kron(*o) @ U / 2).imag for o in [(x, one) for x in s] + [(one, x) for x in s]])
    p = sing.reshape(2, 2); c = np.einsum('ad,be->abde', p, p).reshape(16)   # order A1 B1 A2 B2, A1 with A2 and B1 with B2
    return s, g, (np.kron(U, U).conj().T @ c).reshape(4, 4)


def halves(R, g):
    """matrix of Eq. (species): rows the species that is rotated, columns the one with the direction of the area"""
    return np.einsum('aij,bkl,ijkl->ab', g, g, R) / 2


def riemann(metric, frame, at):
    """R_abcd of an exact metric at a point, in an orthonormal frame (rows e_a^mu) whose time direction is multiplied by i"""
    x = sp.symbols('x0:4', real=True); g = sp.Matrix(metric(*x)); sub = dict(zip(x, at)); r4 = range(4)
    num = lambda e: float(sp.N(e.subs(sub), 30))
    g0 = np.array([[num(g[i, j]) for j in r4] for i in r4]); inv = np.linalg.inv(g0)
    d = np.array([[[num(sp.diff(g[i, j], x[k])) for k in r4] for j in r4] for i in r4])
    dd = np.array([[[[num(sp.diff(g[i, j], x[k], x[l])) for l in r4] for k in r4] for j in r4] for i in r4])
    low = np.array([[[(d[i, j, k] + d[i, k, j] - d[j, k, i]) / 2 for k in r4] for j in r4] for i in r4])   # Gamma_{i, jk}; d[i, j, k] = d_k g_ij
    quad = np.einsum('ef,ebc,fad->abcd', inv, low, low)
    R = np.array([[[[(dd[a, e, b, c] + dd[b, c, a, e] - dd[a, c, b, e] - dd[b, e, a, c]) / 2 for e in r4] for c in r4] for b in r4] for a in r4])
    R = R + quad - quad.transpose(0, 1, 3, 2)
    f = np.array(frame(g0), complex); assert np.allclose(f @ g0 @ f.T, np.diag([-1, 1, 1, 1]), atol=1e-12)
    f[0] = 1j * f[0]
    return np.einsum('ai,bj,ck,dl,ijkl->abcd', f, f, f, f, R)


def gram(g0):
    """orthonormal frame of a metric in which d/dx0 is timelike"""
    out = []
    for v in np.eye(4):
        for e, s in out: v = v - s * (v @ g0 @ e) * e
        q = v @ g0 @ v; out.append((v / math.sqrt(abs(q)), np.sign(q)))
    return [e for e, _ in out]


def spins():
    print('A. Couples and curvature')
    rng = np.random.default_rng(1); s, g, c = turns()
    big = lambda z: float(np.abs(z).max())
    check('the couple is one half of the unit matrix, the metric', big(c - np.eye(4) / 2), 0, 1e-14)
    turn = np.kron((lambda w, v: (v * np.exp(2j * np.pi * w)) @ v.conj().T)(*np.linalg.eigh(s[2] / 2)), np.eye(2))   # all A spins by 2 pi
    check('a displacement changes its sign if the A spin is rotated by 2 pi', big(turn + np.eye(4)), 0, 1e-12)
    check('an area does not', big(np.kron(turn, turn) - np.eye(16)), 0, 1e-12)
    w = rng.normal(size=4); m = w[0] * np.eye(2) + 1j * sum(w[j + 1] * s[j] for j in range(3))
    check('amplitude of a couple in two equal displacements', (w @ c @ w).real, np.linalg.det(m).real / 2, 1e-13)
    X = rng.normal(size=(4,) * 4); X = X - X.transpose(1, 0, 2, 3); X = X - X.transpose(0, 1, 3, 2); X = X + X.transpose(2, 3, 0, 1)
    R = X - (X + X.transpose(0, 2, 3, 1) + X.transpose(0, 3, 1, 2)) / 3; ric = np.einsum('irjr->ij', R); cr = np.trace(ric)
    M = halves(R, g); back = lambda M: 2 * np.einsum('ab,aij,bkl->ijkl', M, g, g)
    check('the six rotations contain every curvature', big(back(M) - R), 0, 1e-12)
    check('trace of the A block, and of the B block', big(np.array([np.trace(M[:3, :3]), np.trace(M[3:, 3:])]) - cr / 4), 0, 1e-12)
    E = np.einsum('ab,aik,bkj->ij', M[:3, 3:], g[:3], g[3:])
    check('the part that joins A and B is the Ricci tensor without its trace', big(4 * E + ric - cr / 4 * np.eye(4)), 0, 1e-12)
    check('the curvature takes a couple into the Ricci tensor', big(np.einsum('irjs,rs->ij', R, c) - ric / 2), 0, 1e-12)
    M[:3, 3:] = 0; M[3:, :3] = 0; o = np.einsum('irjs,rs->ij', back(M), c)
    check('without the joining part a couple stays a couple', big(o - o[0, 0] * np.eye(4)), 0, 1e-12)
    v = rng.normal(size=3); half = [np.diag(z) for z in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]; W = np.diag([1., 2., -3.])
    check('a tide does not change under half turns', max(big(h @ W @ h - W) for h in half), 0, 1e-14); check('a vector and its half turns add up to zero', big(sum(h @ v for h in half)), 0, 1e-14)
    e_, b_ = rng.normal(size=(2, 3)); f = e_ + 1j * b_; T = np.outer(f, f.conj())   # light
    S = e_ @ e_ / 2 + b_ @ b_ / 2; P = np.cross(e_, b_); st = S * np.eye(3) - np.outer(e_, e_) - np.outer(b_, b_)
    check('f f* is the stress tensor of light and its energy flux', big(S * np.eye(3) - T.real - st) + big(T.imag - np.array([[0, -P[2], P[1]], [P[2], 0, -P[0]], [-P[1], P[0], 0]])), 0, 1e-13)

    def kerr(a):                                                          # Kerr-Schild form, GM = 1, points on the axis x, y, z
        def f(t, x, y, z):
            r2 = x**2 + y**2 + z**2 - a**2; r = sp.sqrt((r2 + sp.sqrt(r2**2 + 4 * a**2 * z**2)) / 2)
            H = 2 * r**3 / (r**4 + a**2 * z**2); k = sp.Matrix([1, (r * x + a * y) / (r**2 + a**2), (r * y - a * x) / (r**2 + a**2), z / r])
            return sp.diag(-1, 1, 1, 1) + H * k * k.T
        return f
    a = Q(4, 5); pt = lambda r, th: (0, sp.sqrt(r**2 + a**2) * sp.sin(th), 0, r * sp.cos(th))
    rows = {'de Sitter space': (lambda t, x, y, z: sp.diag(-1, *[sp.exp(2 * t)] * 3), (0, 0, 0, 0), 0),
            'black hole at rest': (kerr(0), (0, 3, 0, 4), 2 / 5**3),
            'rotating black hole': (kerr(a), pt(4, sp.pi / 3), 2 / abs(complex(4, .4))**3),
            'gravitational wave': (lambda t, x, y, z: sp.Matrix([[-1 + sp.cos(t - z) * (x**2 - y**2) / 2, 0, 0, -sp.cos(t - z) * (x**2 - y**2) / 2], [0, 1, 0, 0], [0, 0, 1, 0], [-sp.cos(t - z) * (x**2 - y**2) / 2, 0, 0, 1 + sp.cos(t - z) * (x**2 - y**2) / 2]]), (0, 1, Q(1, 2), 0), None),
            'dust': (lambda t, x, y, z: sp.diag(-1, *[t**Q(4, 3)] * 3), (1, 0, 0, 0), 0)}
    for k, (metric, at, tide) in rows.items():
        M = halves(riemann(metric, gram, at), g); W = M[:3, :3] - np.trace(M[:3, :3]) / 3 * np.eye(3); ev = float(np.abs(np.linalg.eigvals(W)).max())
        print(f'     {k:20s} tides {big(W):.3f} (eigenvalue {ev:.3f}), joining part {big(M[:3, 3:]):.1e}, scalar/12 {np.trace(M[:3, :3]).real / 3:.3f}')
        if k != 'dust': check(f'{k}: joining part', big(M[:3, 3:]), 0, 1e-12)
        else: check('dust: joining part over 2 pi G rho', big(M[:3, 3:]) / (2 * math.pi / (6 * math.pi)), 1, 1e-12)
        if k == 'gravitational wave': check('gravitational wave: tide over half the second derivative of the amplitude', big(W) * (1 - .375) / .5, 1, 1e-12)   # .375: boost of the frame
        if tide is not None: check(f'{k}: tide', ev, tide, 1e-12)


def surface():
    print('B. Spins across a surface')
    s = [np.array([[0, 1], [1, 0]], complex) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5]).astype(complex)]
    for K in (1, 2, 3, 4):                                                # K spins with partners outside: density matrix proportional to unity
        op = lambda x, i: np.kron(np.kron(np.eye(2**i), x), np.eye(2**(K - 1 - i))); d = 2**K
        J = [sum(op(x, i) for i in range(K)) for x in s]; J2 = sum(x @ x for x in J)
        check(f'<(2J+1)^2> for {K} couples across', np.trace(4 * J2 + np.eye(d)).real / d, 1 + 3 * K, 1e-10)
        t = [2 * op(x, i) for i in range(K) for x in s]; o = np.array([[np.trace(p.conj().T @ q) / d for q in t] for p in t])
        check('  the turns are orthogonal to each other', float(np.abs(o - np.eye(3 * K)).max()), 0, 1e-12)
        w, v = np.linalg.eigh(J[2]); chi = .37; sh = (v * np.exp(2j * chi * w)) @ v.conj().T
        check('  overlap after a shift', abs(np.trace(sh)) / d, math.cos(chi)**K, 1e-12)
    x = sp.symbols('x'); th = sp.symbols('theta', real=True)              # sum over N of the characters of diag(x e^{i th}, x e^{-i th})
    ser = sum(x**n * sum(sp.exp(sp.I * th * (n - 2 * k)) for k in range(n + 1)) for n in range(7))
    dif = sp.series(1 / ((1 - x * sp.exp(sp.I * th)) * (1 - x * sp.exp(-sp.I * th))), x, 0, 7).removeO()
    check('overlap of two points as a sum of characters, to order 6', sp.simplify(sp.expand(dif - ser)), 0)


def main():
    spins(); surface()
    print('C. The central charge a, from the spectra')
    for k, a in (('scalar', Q(1, 360)), ('Weyl', Q(11, 720)), ('vector', Q(31, 180))):
        check(f'a({k}) = -zeta(0)/4', -FIELD[k][2] / 4, a)
        h, n = HEL[k]
        check(f'  the same from the helicity', n * A_OF(h), a)
        check(f'  1/t^2 term, over the volume/(4 pi)^2 = 1/6', 6 * FIELD[k][0], sign(h) * n)
        check(f'  1/t term, over (volume/(4 pi)^2) curvature = 2', FIELD[k][1] / 2, n * QUAD(h))
    for t in (.02, .005):
        k = full_trace('N=4 vector', t); print(f'     heat trace of the N=4 multiplet at t = {t}: {k:.5f} (numerical)')
    check('slope of the heat trace of N=4 at t -> 0 (numerical)', (full_trace('N=4 vector', .004) + 1) / .004, -1 / 3, 2e-3)
    check('heat trace of N=4 at t -> 0', full_trace('N=4 vector', .002), -1, 2e-3)
    for p, v in ((0, 0), (2, 0), (4, Q(3, 2))):
        check(f'supertrace of h^{p}', STR(p), v)
    check('a = Str h^4/6', STR(4) / 6, Q(1, 4))
    check('c = 20 Str h^4/120', 20 * STR(4) / 120, Q(1, 4))
    c = {'scalar': Q(1, 120), 'Weyl': Q(1, 40), 'vector': Q(1, 10)}
    for k in c:
        h, n = HEL[k]; check(f'c({k})', n * sign(h) * (1 - 15 * h**2 + 20 * h**4) / 120, c[k])

    print('D. Which free fields leave the energy without a cutoff')
    S, W = sp.symbols('N_S N_W', positive=True)
    sol = sp.solve([S + 2 - 2 * W, W / 4 * 2 * Q(1, 3) - Q(2, 3)], [S, W], dict=True)[0]
    check('scalars for one vector', sol[S], 6); check('Weyl fermions for one vector', sol[W], 4)
    b2 = [total(m, lambda k: FIELD[k][1]) for m in MULT]; print('     1/t terms:', dict(zip(MULT, b2)))

    print('E. Energy and entropy of a matrix entry')
    R, a, G, n, eta = sp.symbols('R a G n eta', positive=True)
    rho = 3 * a / (8 * sp.pi**2 * R**4); T = 1 / (2 * sp.pi * R)
    check('rho of a scalar is 1/960 pi^2 R^4', rho.subs(a, Q(1, 360)) * 960 * sp.pi**2 * R**4, 1)
    E = rho * 4 * sp.pi * R**3 / 3
    check('E/T', E / T, a)
    check('E/T = volume of the four-sphere times rho', Q(8, 3) * sp.pi**2 * R**4 * rho, a)
    check('(1/4) R d/dR of n^2 ln R, from Z ~ R^(-n^2)', Q(1, 4) * R * sp.diff(n**2 * sp.log(R), R), n**2 / 4)
    w = sum(n_ * planck(h) for h, n_ in ((0, 6), (Q(1, 2), 8), (1, 2)))
    check('Planck sum of the sixteen states', w, rho.subs({a: Q(1, 4), R: 1}))
    for h in (0, Q(1, 2), 1):
        check(f'  Planck minus anomaly for h = {h}, in 1/960 pi^2', (planck(h) - 3 * A_OF(h) / (8 * sp.pi**2)) * 960 * sp.pi**2, BOX(h))
        s = sign(h); num = mp.quad(lambda x: x * (x * x + float(h)**2) / (mp.exp(2 * mp.pi * x) - s), [0, 1, 6, 20]) / (2 * mp.pi**2)
        check(f'  integral for h = {h} (numerical)', float(num), float(planck(h)), 1e-12)
    print('     entries for each Planck area, 1/4a:')
    for m in MULT:
        am = total(m, lambda k: -FIELD[k][2] / 4); print(f'       {m:14s} a = {str(am):8s} 1/4a = {str(1 / (4 * am)):7s} = {float(1 / (4 * am)):.4f}')

    ep, s0, s2 = sp.symbols('epsilon s0 s2', positive=True)               # the energy with a cutoff, from ln Z = 1/2 int dtau/tau K
    lnZ = R**4 / 12 * (s0 / (2 * ep**4) - 4 * s2 / (R**2 * ep**2)) - 4 * a * sp.log(R / ep)
    check('eps d ln Z/d eps + K(eps^2)', sp.simplify(ep * sp.diff(lnZ, ep) + R**4 / 6 * (s0 / ep**4 - 4 * s2 / (R**2 * ep**2)) - 4 * a), 0)
    check('R d/dR + eps d/deps of ln Z', sp.simplify(R * sp.diff(lnZ, R) + ep * sp.diff(lnZ, ep)), 0)
    check('E/T with a cutoff', sp.simplify(-R * sp.diff(lnZ, R) / 4 - (a - s0 * (R / ep)**4 / 24 + s2 * (R / ep)**2 / 6)), 0)
    x = [full_trace('N=4 vector', 10**(i / 40)) for i in range(-120, 41)]; y = [v + 2 * (i >= 0) + (i < 0) for v, i in zip(x, range(-120, 41))]
    y[120] -= .5; c0 = -sum(y) * math.log(10) / 80; print(f'     constant in -ln Z = n^2 [ln(l/eps) + c]: c = {c0:.3f} (numerical)')

    print("F. Einstein's equation")
    lam, l, Tkk, Rkk, kap = sp.symbols('lambda ell T_kk R_kk kappa', positive=True)
    heat_in = kap * sp.integrate(lam * Tkk, (lam, 0, l)); dA = sp.integrate(lam * Rkk, (lam, 0, l))
    r = sp.solve(sp.Eq(heat_in, kap / (2 * sp.pi) * a * eta * dA), Rkk)[0]
    check('R_kk/T_kk for a = 1/4', (r / Tkk).subs(a, Q(1, 4)), 8 * sp.pi / eta)
    # the area of a light cone in a universe with dust, where the area is largest: scale factor t^(2/3)
    t, t0 = sp.symbols('t t0', positive=True); sf = t**Q(2, 3)
    ts = 1; hub = sp.diff(sf, t) / sf                                     # past light cone with 1/(sf*chi) = hubble rate at ts
    chi = lambda x: 1 / float((sf * hub).subs(t, ts)) + 3 * (ts**(1 / 3) - x**(1 / 3))
    area = lambda x: (x**(2 / 3) * chi(x))**2
    eps = 1e-3; lam_of = lambda x: float(sp.integrate(sf, (t, ts, x)))    # affine parameter, d lambda = a dt, k^t = 1/a
    x = ts - eps; growth = area(ts) / area(x) - 1; Rk = 2 * Q(2, 3)       # R_kk = -2 (dH/dt)/a^2 = 4/3 at t = 1
    check('area of a light cone next to its maximum, over R_kk lambda^2/2 (numerical)', growth / (float(Rk) * lam_of(x)**2 / 2), 1, 3e-3)

    print('G. De Sitter space')
    A = 4 * sp.pi * R**2; m2 = A / G
    dens = m2 * rho.subs(a, Q(1, 4))
    check("density of n^2 = A/G entries, over that of Einstein's equation", dens / (3 / (8 * sp.pi * G * R**2)), 1)
    check('S = n^2/4 over A/4G', m2 / 4 / (A / (4 * G)), 1)
    check('Lambda G n^2/12 pi', 3 / R**2 * G * m2 / (12 * sp.pi), 1)
    check('active gravitational mass (rho + 3p) V over n^2 T/2', dens * (1 - 3) * 4 * sp.pi * R**3 / 3 / (m2 * T / 2), -1)
    rb, rc = sp.symbols('r_b r_c', positive=True)
    M_, R2 = sp.symbols('M R2', positive=True)
    s = sp.solve([1 - 2 * G * M_ / x_ - x_**2 / R2 for x_ in (rb, rc)], [M_, R2], dict=True)[0]
    check('R^2 - r_b^2 - r_b r_c - r_c^2 in Schwarzschild-de Sitter space', sp.simplify(s[R2] - rb**2 - rb * rc - rc**2), 0)
    mm = sp.symbols('m', positive=True); first = sp.series(4 * sp.pi * (R - G * mm)**2 / G, mm, 0, 2).removeO().coeff(mm, 1)
    check('entries lost to a mass m, times T/4, over m', first * T / 4, -1)

    n_b, n_c = (sp.sqrt(4 * sp.pi / G) * z for z in (rb, rc)); lds = sp.sqrt(rb**2 + rb * rc + rc**2)
    check('energy of n_b n_c entries over M l/(r_b + r_c)', sp.simplify(n_b * n_c / (8 * sp.pi * lds) / (s[M_] * lds / (rb + rc))), 1)
    D, Om = sp.symbols('D Omega', positive=True)                          # de Sitter space in D dimensions
    ED = (D - 1) * (D - 2) / (16 * sp.pi * G * R**2) * Om * R**(D - 1) / (D - 1); TS = Om * R**(D - 2) / (4 * G) / (2 * sp.pi * R)
    check('E/TS in D dimensions', sp.simplify(ED / TS), (D - 2) / 2)

    check('n^2 T^2 pi G of the de Sitter horizon', m2 * T**2 * sp.pi * G, 1); check('r_b r_c (r_b + r_c)/2 G M l^2', sp.simplify(rb * rc * (rb + rc) / (2 * G * s[M_] * s[R2])), 1)

    print('H. Black holes')
    M = sp.symbols('M', positive=True); T_H = 1 / (8 * sp.pi * G * M); n2 = 4 * sp.pi * (2 * G * M)**2 / G
    check('n^2 T/2 over M', n2 * T_H / 2 / M, 1); check('integral of dn^2 T/4 over M', sp.integrate(sp.diff(n2, M) * T_H / 4, (M, 0, M)) / M, 1); check('dM/T - d(n^2/4)', 1 / T_H - sp.diff(n2 / 4, M), 0)

    print('I. Small balls')
    r_, x_, k_ = sp.symbols('r x k', positive=True)
    check('energy on the conformal clock of a ball, over rho r^4', sp.integrate((r_**2 - x_**2) / (2 * r_) * 4 * sp.pi * x_**2, (x_, 0, r_)) / r_**4, 4 * sp.pi / 15)
    ell = r_ * (1 + k_ * r_**2 / 90); vol = 4 * sp.pi / 3 * ell**3 * (1 - k_ * ell**2 / 30); ar = 4 * sp.pi * ell**2 * (1 - k_ * ell**2 / 18)
    first = lambda e: sp.series(e, k_, 0, 2).removeO().coeff(k_, 1)
    check('volume at first order in the curvature', first(vol), 0); check('area deficit over 4 pi r^4 k/30', first(ar) / (4 * sp.pi * r_**4), -Q(1, 30))
    l_ = .02; ball = 2 * mp.pi * l_ * mp.quad(lambda th: mp.sin(l_ * mp.sin(th)), [0, mp.pi])
    check('curvature of S^2 x R (it is 2) from the area of a ball (numerical)', float((1 - ball / (4 * mp.pi * l_**2)) * 18 / l_**2), 2, 1e-3)

    print('I2. Unpaired spins and torsion')
    count = lambda k, j: 0 if j > k or (k - j) % 2 else math.comb(k, (k - j) // 2) - (math.comb(k, (k - j) // 2 - 1) if k > j else 0)
    for j in (0, 1, 2, 3):                                                # sum over all numbers k of pairs of 2^-k m(k), the same for every number j of unpaired spins
        check(f'weight of {j} unpaired spins, over all numbers of pairs (numerical)', sum(count(k, j) / 2**k for k in range(j, 1001, 2)) + (j + 1) * math.sqrt(8 / math.pi / 1000), 2, 3e-2)
    c_ = sp.symbols('c'); check('sum over pairs of c^k over 1/det(1 - g)', sp.simplify(1 / (1 - c_) * (2 - 2 * c_)), 2)
    prod = lambda p, q: range(abs(p - q), p + q + 1, 2)
    parts = [(x, y) for u, v in ((2, 0), (0, 2)) for x in prod(1, u) for y in prod(1, v)]   # displacement (1/2, 1/2) times area (1, 0) + (0, 1)
    check('components of a torsion', sum((x + 1) * (y + 1) for x, y in parts), 24); check('parts of a torsion that keep their sign under a turn of all A spins by 2 pi', sum(x % 2 == 0 for x, y in parts), 0)

    print('J. Numbers')
    lp, mp_kg = 1.616255e-35, 2.176434e-8                                 # CODATA 2022
    H0, OL = 67.36, .6847; Mpc, cc = 3.0856775814914e22, 299792458.       # Planck 2018
    Rl = cc / (H0 * 1e3 / Mpc * math.sqrt(OL)); nn = math.sqrt(4 * math.pi) * Rl / lp
    print(f'     one Planck area {lp**2:.3e} m^2; radius sqrt(G/4 pi) for n = 1: {lp / math.sqrt(4 * math.pi):.3e} m')
    print(f'     measured Lambda: R = {Rl:.3e} m, n = {nn:.3e}, S = {nn**2 / 4:.2e}')
    sun = 1.98841e30; ns = 4 * math.sqrt(math.pi) * sun / mp_kg; print(f'     black hole of one solar mass: n = {ns:.3e}, S = {ns**2 / 4:.3e}, T/4 = {1.380649e-23 * 6.170e-8 / 4 / 1.602e-19:.2e} eV')
    print(f"\n{sum(OK)} of {len(OK)} checks hold")
    assert all(OK)


if __name__ == '__main__':
    main()
