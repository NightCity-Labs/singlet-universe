"""Checks of chapter 5, chapter.tex: python3 chapter_check.py (half a minute)."""
import itertools
import math
import os
import sys

import mpmath as mp
import numpy as np
import sympy as sp

Q = sp.Rational; n_ok = [0, 0]; rng = np.random.default_rng(5)


def check(name, a, b=True, tol=1e-9):
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex); good = bool(np.all(abs(a - b) <= tol * np.maximum(1, abs(b)))); n_ok[good] += 1
    print(('ok   ' if good else 'FAIL ') + name + ('' if good else f': {a} instead of {b}'))


s1 = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex) / 2


def on(op, i, N):
    return np.kron(np.kron(np.eye(2**i), op), np.eye(2**(N - i - 1)))


def rotation_invariant(N):                                               # a random state of N spins with total spin zero
    J2 = sum(sum(on(s, i, N) for i in range(N)) @ sum(on(s, i, N) for i in range(N)) for s in s1); w, v = np.linalg.eigh(J2); z = v[:, abs(w) < 1e-9]
    p = z @ (rng.normal(size=z.shape[1]) + 1j * rng.normal(size=z.shape[1])); return p / np.linalg.norm(p)


def cuts_and_labels():
    singlet = np.array([0, 1, -1, 0], complex) / math.sqrt(2)
    d = np.kron(singlet, singlet)
    e = d.reshape((2,) * 4).swapaxes(1, 2).ravel()
    check('overlap of the two arrangements', d @ e, .5)

    def cut(*sites):
        spins = [sum(on(s, i, 4) for i in sites) for s in s1]
        return 4 * sum(j @ j for j in spins)

    A, B = cut(0, 1), cut(0, 2)
    cross = 8 * sum(on(s, 0, 4) @ on(s, 1, 4) for s in s1)
    check('adjacent parts compose', A, cut(0) + cut(1) + cross)
    P, Q = np.eye(16) - A / 8, np.eye(16) - B / 8
    check('order of the two cuts', [np.linalg.norm(Y @ X @ d)**2
                                    for X, Y in ((P, Q), (Q, P))], [.25, .0625])
    for x in (0., .5, 1., -1.):
        state = np.outer(d, [1, 0]) + np.outer(e, [x, math.sqrt(1 - x*x)])
        state /= np.linalg.norm(state)
        rho = state @ state.conj().T
        check('two cuts with record overlap %g' % x,
              [np.trace(C @ rho) for C in (A, B)], [6 / (2 + x)] * 2)

    # Two source pairs, two outgoing pairs. The register swap permutes the
    # four spins of the first set with the corresponding four of the second.
    turns = np.column_stack([on(2*s, i, 4) @ d for s in s1 for i in (0, 2)])
    source = np.kron(turns, d[:, None])
    outgoing = np.kron(d[:, None], turns)
    transfer = source.reshape(16, 16, 6).transpose(1, 0, 2).reshape(256, 6)
    check('the swap transmits all six amplitudes', outgoing.conj().T @ transfer, np.eye(6))
    # Make the stationary two-spin marginal from the actual three pairings.
    other = d.reshape((2,) * 4).swapaxes(1, 3).ravel()
    parts = [v.reshape(4, 4) for v in (d, e, other)]
    rho = sum(v @ v.conj().T for v in parts) / 3
    vals, basis = np.linalg.eigh(rho)
    check('contact spectrum from the four-spin record', vals, [1/6]*3 + [.5])
    t = math.pi/math.log(3)
    flow = (basis * np.exp(1j*t*np.log(vals))) @ basis.conj().T
    flow /= flow[0, 0]  # remove the triplet phase
    actual = source.reshape([2]*8 + [6])
    for i in range(4):
        front = np.moveaxis(actual, (i, i+4), (0, 1))
        evolved = (flow @ front.reshape(4, -1)).reshape(front.shape)
        actual = np.moveaxis(evolved, (0, 1), (i, i+4))
    check('modular contact flow transfers the full code', actual.reshape(256, 6), outgoing)
    # A symmetric evolution couples only the sum to an outside detector.
    # Average the incoming amplitudes over exchanges of the source pairs.
    exchanged = source.reshape(4, 4, 16, 6).swapaxes(0, 1).reshape(256, 6)
    even = (source + exchanged) / 2
    check('permutation invariant amplitudes agree', even[:, ::2], even[:, 1::2])
    check('one direction per axis survives', np.linalg.matrix_rank(even), 3)


cuts_and_labels()
print('A. The matrix')
for J in (Q(1, 2), 1, Q(3, 2)):
    n = int(2 * J + 1); m = [float(J) - k for k in range(n)]; Jp = np.diag([math.sqrt(float(J * (J + 1)) - x * (x + 1)) for x in m[1:]], 1); Jx, Jy, Jz = (Jp + Jp.T) / 2, (Jp - Jp.T) / 2j, np.diag(m)
    words = [np.eye(n)] + [np.linalg.multi_dot([Jx * 0 + np.eye(n), np.eye(n)] + list(w)) for k in range(1, int(2 * J) + 1) for w in itertools.product((Jx, Jy, Jz), repeat=k)]
    check(f'products of up to 2J = {n - 1} exchanges give n^2 = {n * n} operators', np.linalg.matrix_rank(np.array([w.ravel() for w in words])), n * n)
    s0 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); s0 = s0 @ s0.conj().T; E = np.eye(n)
    check('   equal transitions end in the mixed state', sum(np.outer(E[a], E[b]) @ s0 @ np.outer(E[b], E[a]) for a in range(n) for b in range(n)) / n, np.eye(n) * np.trace(s0) / n)
for N, k in ((4, 2), (6, 3), (6, 2)):
    p = rotation_invariant(N); ex = lambda O: (p.conj() @ O @ p).real; JC = [sum(on(s, i, N) for i in range(k)) for s in s1]
    check(f'<(2J+1)^2> = 1 + 3 sum c for {k} of {N} spins', ex(sum(4 * j @ j for j in JC)) + 1, 1 + 3 * sum(-4 / 3 * ex(on(s, a, N) @ on(s, b, N)) for a in range(k) for b in range(k, N) for s in s1))
check('example: two divided singlets, <n^2> = 1/4 + 9 x 3/4 = 7', Q(1, 4) + 9 * Q(3, 4), 7)
x = [(math.comb(4000, i) - math.comb(4000, i - 1) if i else 1) for i in range(2001)]; tot = 2**4000
check('mean n for q = 4000 free spins, squared, over 8q/pi', float((sp.Integer(sum(x[i] * (4001 - 2 * i)**2 for i in range(2001))) / tot).evalf(30))**2 / (8 * 4000 / math.pi), 1, 2e-3)

print('B. The energy of an entry')
e, l, z = sp.symbols('epsilon lambda z', positive=True)
geo = lambda k: (-1)**k * sp.diff(sp.exp(-l * e) / (1 - sp.exp(-e)) * sp.exp(-e), e, k)   # sum over w = lambda+1, lambda+2, ... of w^k exp(-e w)
ser = sp.series(sp.simplify((geo(3) - l**2 * geo(1)) / 2), e, 0, 1).removeO(); want = 3 / e**4 - l**2 / (2 * e**2) + Q(1, 240) - l**2 / 12 + l**4 / 8
check('modes of one helicity with the cutoff', sp.simplify(sp.expand(ser - want)), 0)
st = lambda f, c: sum(k * (-1)**int(2 * h) * f(h) for h, k in ((0, c[0]), (Q(1, 2), 2 * c[1]), (1, 2 * c[2])))
A = lambda c: Q(1, 360) * st(lambda h: 1 - 30 * h**2 + 60 * h**4, c); N4 = (6, 4, 1)
check('supertraces of 6, 4, 1: Str 1, Str h^2, Str h^4, a', [st(lambda h: 1, N4), st(lambda h: h**2, N4), st(lambda h: h**4, N4), A(N4)], [0, 0, Q(3, 2), Q(1, 4)])
check('energy on the three-sphere 3/16, and 3/32 pi^2 x 4 pi/3 = 1/8 pi', [st(lambda h: Q(1, 240) - h**2 / 12 + h**4 / 8, N4), Q(3, 16) / (2 * sp.pi**2) * 4 * sp.pi / 3 * 8 * sp.pi], [Q(3, 16), 1])
check('a of the other contents: N=1, N=2 vector, N=2 hyper', [A((0, 1, 1)), A((2, 2, 1)), A((4, 2, 0))], [Q(3, 16), Q(5, 24), Q(1, 24)])
for c, nm in ((N4, '6,4,1'), ((0, 1, 1), '0,1,1'), ((0, 0, 1), '0,0,1')):
    for ep in (.3, .1):
        en = sum((-1)**int(2 * h) * k * sum(w * (w * w - h * h) * math.exp(-ep * w) for w in np.arange(h + 1, 400 / ep)) / 2 for h, k in ((0, c[0]), (.5, 2 * c[1]), (1., 2 * c[2])))
        print(f'     energy with the cutoff {ep} of the content {nm}, in 1/l: {en:.5f}')
check('thermal energy on hyperbolic space of the 16 states over 3/32 pi^2', float(sum(k * mp.quad(lambda w: w * (w * w + h * h) / (mp.exp(2 * mp.pi * w) - (-1)**int(2 * h)), [0, 1, 5, 25]) / (2 * mp.pi**2) for h, k in ((0, 6), (.5, 8), (1, 2))) * 32 * mp.pi**2 / 3), 1, 1e-10)
check('sixteen states of four modes: helicities -1 + k/2', [[math.comb(4, k), -1 + k / 2] for k in range(5)], [[1, -1], [4, -.5], [6, 0], [4, .5], [1, 1]])
for q in (3, 6):                                                         # share of s_a that acts as J on the states of each total spin: <s_a.J>^2/[3/4 J(J+1)]
    JJ = [sum(on(s, i, q) for i in range(q)) for s in s1]; J2 = sum(j @ j for j in JJ); sJ = sum(on(s, 0, q) @ j for s, j in zip(s1, JJ)); w, v = np.linalg.eigh(J2); sh, top = 0., 0.
    for x in sorted({round(y, 6) for y in w}):
        if x > 0: P = v[:, abs(w - x) < 1e-6]; f = P.shape[1] / 2**q; top = np.trace(P.conj().T @ sJ @ P).real / P.shape[1]; top = top**2 / (.75 * x); sh += f * top
    check(f'mean share 1/q for {q} independent spins, (q+2)/3q if they are aligned', [sh, top], [1 / q, (q + 2) / (3 * q)])

print('C. Equilibrium')
t = sp.symbols('t'); check('two-point function on the line of the observer', sp.simplify((lambda E, F: sp.sin(E) * sp.sin(F) / (2 * (sp.cos(E - F) - 1)))(2 * sp.atan(sp.exp(Q(7, 10))), 2 * sp.atan(sp.exp(-Q(3, 10)))).evalf(30) + (1 / (4 * sp.sinh(Q(1, 2))**2)).evalf(30)), 0, 1e-12)

print('D. The area')
X = sp.symbols('X', positive=True); f_ = lambda x: (1 + x**2)**-4 + 4 * (1 + x**2)**-5 - 8 * (1 + x**2)**-6      # correlation of the A spin, cutoff 1, times -8/(R^2 C_T)
check('integral of the correlation of the A spin over space is zero', float(sp.integrate(sp.expand(X**2 * f_(X)), (X, 0, sp.oo))), 0); check('int s^3 f ds = 1/20', float(mp.quad(lambda x: x**3 * f_(x), [0, 1, 5, mp.inf])), .05)
# the two-point function of T from I_mn = d_mn - 2 x_m x_n/x^2
for _ in range(3):
    y = np.append(rng.normal(size=3), 1.); x2 = y @ y; I_ = np.eye(4) - 2 * np.outer(y, y) / x2; t_ = 1 / x2
    check('sum over T_4i T_4i = (1 + 4t - 8t^2)/2', sum((I_[3, 3] * I_[i, i] + I_[3, i] * I_[i, 3]) / 2 for i in range(3)), (1 + 4 * t_ - 8 * t_**2) / 2)
# the same from sums over the two-particle states of three kinds of fields, at three wave numbers
xl, wl = np.polynomial.legendre.leggauss(60); yl, vl = np.polynomial.laguerre.laggauss(50); sig = [2 * np.asarray(q_, complex) for q_ in s1]
def spinors(n):
    th, ph = math.acos(max(-1, min(1, n[2]))), math.atan2(n[1], n[0]); return np.array([math.cos(th / 2), np.exp(1j * ph) * math.sin(th / 2)]), np.array([-np.exp(-1j * ph) * math.sin(th / 2), math.cos(th / 2)])
def pol(p_):
    n_ = p_ / np.linalg.norm(p_); e_ = np.array([1., 0, 0]) if abs(n_[0]) < .9 else np.array([0, 1., 0]); e1 = np.cross(n_, e_); e1 /= np.linalg.norm(e1); return e1, np.cross(n_, e1)
def states(k, kind):
    tot = 0.
    for q_, w_ in zip(yl / 2, vl * np.exp(yl) / 2):
        for m_, wm in zip(xl, wl):
            v_ = np.array([q_ * math.sqrt(1 - m_ * m_), 0, q_ * m_]); K_ = np.array([0, 0, k]); a_, b_ = v_ - K_ / 2, v_ + K_ / 2; na, nb = np.linalg.norm(a_), np.linalg.norm(b_)
            W_ = math.exp(-(na + nb)) * w_ * q_ * q_ * wm * 2 * math.pi / (2 * math.pi)**3
            if kind == 'spinor':
                u_, d_ = spinors(b_ / nb)[0].conj(), spinors(a_ / na)[1]; tot += W_ * sum(abs(.5 * (v_[i] * (u_ @ d_) + .5 * (nb - na) * (u_ @ sig[i] @ d_)))**2 for i in range(3))
            elif kind == 'scalar':
                o_ = -nb * a_ + na * b_ - K_ * (na + nb) / 3; tot += W_ * (o_ @ o_) / (8 * na * nb)
            else:
                for e1 in pol(b_):
                    for e2 in pol(-a_):
                        o_ = nb * np.cross(e1, np.cross(-a_, e2)) + na * np.cross(e2, np.cross(b_, e1)); tot += W_ * (o_ @ o_) / (8 * na * nb)
    return tot
zz = np.linspace(1e-6, 60, 400001)
def universal(k): g_ = -.5 * f_(zz) * 4 * math.pi * zz**2 * np.sinc(k * zz / math.pi); return float(((g_[1:] + g_[:-1]) / 2 * np.diff(zz)).sum())
for kind, CT in (('scalar', 1 / 3), ('spinor', 1), ('vector', 4)):
    check(f'{kind}: sum over states against the universal function, k = 0.3, 1, 2.5', [states(k, kind) / universal(k) * math.pi**4 / CT for k in (.3, 1., 2.5)], [1, 1, 1], 2e-2)
from figures import ball
A_ = lambda z: -.5 * f_(z); S_ = lambda z: (3 - z * z) / (1 + z * z)**4
for r in (10, 30): check(f'ball of radius {r}: 1 - 1/3r^2', ball(A_, r) * 40 / math.pi, 1 - 1 / (3 * r * r), 1e-5)
print('     ball of radius 1: %.3f; spin carried by the field, growth from r = 20 to 40: r^%.2f, A spin r^%.3f' % (ball(A_, 1) * 40 / math.pi, 2 + math.log2(ball(S_, 40) / ball(S_, 20)), 2 + math.log2(ball(A_, 40) / ball(A_, 20))))
pc = lambda x: 16 / math.pi * x**2 / (1 + x**2)**3
check('spin carried by the field: share that stays in the interior 1 - 1/3', 1 - float(mp.quad(lambda x: (4 / (1 + x**2) - 1) / 3 * pc(x), [0, 1, 10, mp.inf])), 2 / 3, 1e-8)
x_ = .8; U = (np.eye(2) + 2j * x_ * s1[2]) / math.sqrt(1 + x_**2); sg = np.array([0, 1, -1, 0]) / math.sqrt(2); vv = np.kron(U, np.eye(2)) @ sg
check('   the correlation of two rotated spins', -4 / 3 * sum((vv.conj() @ np.kron(t_, t_) @ vv).real for t_ in s1), (4 / (1 + x_**2) - 1) / 3)
ct_, lp2 = (4 + 3 * 45 + 4 * 3 * 12) / (3 * math.pi**4), 2.612e-70; print('     one frame for the universe: smallest length %.1e m; frame for 1e-19 m: %.1e m' % ((math.pi * ct_ * lp2 * 1.6e26**2 / 40)**.25, math.sqrt(40 * 1e-76 / (math.pi * ct_ * lp2))))

print('D2. Frames')
def mult(K, J): return math.comb(K, round(K / 2 - J)) - (math.comb(K, round(K / 2 - J) - 1) if K / 2 - J >= 1 else 0)
def shift(K, N, chi):                                                    # overlap of Phi with N pairs after a shift of K pairs, and n^2
    Js = np.arange((K % 2) / 2, min(K, N - K) / 2 + .1); w = np.array([float(sp.Integer(mult(K, J) * mult(N - K, J))/sp.Integer(sum(mult(K, x) * mult(N - K, x) for x in Js))) for J in Js]); n = 2 * Js + 1
    return (w * np.sin(n * chi) / (n * math.sin(chi))).sum(), (w * n * n).sum()
o_, n2_ = shift(12, 40, 1e-3); check('overlap to second order 1 - (n^2 - 1) chi^2/6 in a finite system', (1 - o_) / 1e-6, (n2_ - 1) / 6, 1e-4)
check('large system: cos^K', shift(12, 3000, .3)[0], math.cos(.3)**12, 5e-3); check('   and n^2 = 1 + 3K', shift(12, 3000, .3)[1], 37, 5e-3)
check('R = nL: the same overlap for frames of 300 and 300000 pairs', math.cos(2 / math.sqrt(901))**300, math.cos(2 / math.sqrt(900001))**300000, 3e-3)
CTm = 6 / 3 + 4 + 4; n, Ls, e_ = sp.symbols('n L e', positive=True); sol = sp.solve(4 * sp.pi * Ls**2 - 40 * e_**4 / (sp.pi * CTm * n**2 / sp.pi**4 * n**2 * Ls**2), e_)
check('R^2 = 3K L^2: the same overlap to second order for 1, 2, 4 and 50 pairs', [-2 * math.log(math.cos(1e-3 / math.sqrt(3 * K))**K) * 3e6 for K in (1, 2, 4, 50)], [1] * 4, 1e-5)
check('smallest length: epsilon/(nL) = 1/sqrt(pi) for every n', float(sol[0].subs({n: 7, Ls: 1}) / 7), 1 / math.sqrt(math.pi)); check('   and n drops out', sp.simplify(sp.diff(sol[0] / (n * Ls), n)) == 0)
print('     balls of the radius R and 2R: %.3f and %.3f of the area law; step %.3f Planck lengths' % (ball(A_, math.sqrt(math.pi)) * 40 / math.pi, ball(A_, 2 * math.sqrt(math.pi)) * 40 / math.pi, 1 / math.sqrt(4 * math.pi)))
rot = np.diag([np.exp(.4j), np.exp(-.4j)]); check('couple across a contact cos chi, couple inside 1', [sg @ np.kron(rot, np.eye(2)) @ sg, sg @ np.kron(rot, rot) @ sg], [math.cos(.4), 1])

print("E. Einstein's equation")
R, G, M, m, n, rb, rc = sp.symbols('ell G M m n r_b r_c', positive=True)
check('energy density of n^2 = 4 pi l^2/G entries is 3/8 pi G l^2', sp.simplify(3 * (4 * sp.pi * R**2 / G) / (32 * sp.pi**2 * R**4) * 8 * sp.pi * G * R**2 / 3), 1)
check('a body: 1 - 2Gm/r - r^2/l^2 at r = l - Gm', sp.simplify(sp.diff((1 - 2 * G * m / (R - G * m) - (R - G * m)**2 / R**2), m).subs(m, 0)), 0)
check('   entries lost, -8 pi l m, and their energy at T/4', [sp.simplify(sp.diff(4 * sp.pi * (R - G * m)**2 / G, m).subs(m, 0) / (8 * sp.pi * R)), sp.simplify(8 * sp.pi * R * m / (8 * sp.pi * R) / m)], [-1, 1])
L2 = rb**2 + rb * rc + rc**2; MM = rb * rc * (rb + rc) / (2 * G * L2); ff = lambda r: 1 - 2 * G * MM / r - r**2 / L2
check('black hole in de Sitter space: both horizons', [sp.simplify(ff(rb)), sp.simplify(ff(rc))], [0, 0])
check('   energy inside the horizon with a body, rho V + M = r_c/2G = n_c^2 T_c/4 at T_c = 1/2 pi r_c', sp.simplify((3 / (8 * sp.pi * G * L2) * 4 * sp.pi / 3 * rc**3 + MM) / (rc / (2 * G))), 1)
check('ball: energy 4 pi/15 and its area 8 pi x that', sp.integrate((1 - z**2) / 2 * 4 * sp.pi * z**2, (z, 0, 1)), 4 * sp.pi / 15)

print('F. Numbers of the examples (CODATA 2022, Planck 2018)')
lp, mpl, tp, kB, hb, c0 = 1.616255e-35, 2.176434e-8, 5.391247e-44, 1.380649e-23, 1.054571817e-34, 299792458.; Mpc = 3.0856775814914e22; sun = 1.98841e30
Rl = c0 / (67.36e3 / Mpc * math.sqrt(.6847)); nl = math.sqrt(4 * math.pi) * Rl / lp; T = hb * c0 / (2 * math.pi * Rl * kB)
print(f'     area G = {lp**2:.3e} m^2; de Sitter space of today: l = {Rl:.3e} m, n = {nl:.2e}, T = {T:.2e} K, T/4 = {kB * T / 4:.2e} J, S = {nl**2 / 4:.2e}')
for nm, mass in (('Sun', sun), ('10^12 Suns', 1e12 * sun)):
    dn = 8 * math.pi * Rl / lp * mass / mpl; print(f'     {nm} in the patch: entries lost {dn:.2e}, share {dn / nl**2:.2e}, horizon closer by {mass / mpl * lp:.3e} m')
ns = 4 * math.sqrt(math.pi) * sun / mpl; Ts = hb * c0**3 / (8 * math.pi * 6.67430e-11 * sun * kB); print(f'     black hole of one solar mass: radius {2 * sun / mpl * lp:.4g} m, n = {ns:.3e}, T = {Ts:.3e} K, one entry {kB * Ts / 4 / 1.602176634e-19:.2e} eV')
Tu = hb * 9.80665 / (2 * math.pi * c0 * kB); print(f'     horizon of an observer with the acceleration g: T = {Tu:.2e} K; 1 J of heat adds {4 / (kB * Tu):.2e} entries, {4 / (kB * Tu) * lp**2:.2e} m^2')
n_, L_ = sp.symbols('n L', positive=True); check('the area of an entry does not contain the size n of the frames: 4 pi L^2', sp.simplify(40 * (n_ * L_ / sp.sqrt(sp.pi))**4 / (sp.pi * (10 * n_**2 / sp.pi**4) * (n_ * L_)**2) - 4 * sp.pi * L_**2) == 0)
nf = 9; qq = np.triu(rng.integers(0, 40, size=(nf, nf)), 1); qq = qq + qq.T; KK = qq.sum(1); ok_ = True      # nine frames of different size with random numbers of couples between them
for r_ in range(1, nf):
    for C_ in itertools.combinations(range(nf), r_):
        o_ = [j for j in range(nf) if j not in C_]; cut = qq[np.ix_(C_, o_)].sum(); inside = qq[np.ix_(C_, C_)].sum() // 2
        ok_ &= int(KK[list(C_)].sum()) == cut + 2 * inside                                  # every pair of the region has its partner inside or outside
check('contacts of frames of different size: each frame has the entries of its contacts, each region those of its boundary', ok_)
two = rotation_invariant(2)
def total(spins, N, psi): v = sum(np.linalg.norm(sum(on(x, i, N) for i in spins) @ psi)**2 for x in s1); return 4 * v + 1
psi6 = np.kron(np.kron(two, two), two)                                                       # singlets (0,1), (2,3), (4,5)
check('4 J^2 + 1 = 1 + 3 q for q divided singlets, whatever is inside', [total(c_, 6, psi6) for c_ in ((0,), (0, 1), (0, 2), (0, 1, 2), (0, 2, 4))], [4, 1, 7, 4, 10])
check('share of the energy within the distance l/10 of the horizon: 1.5%', round(100 * (1 - math.cos(.1)**3), 1), 1.5)
G_, m_, l_, A1, et = sp.symbols('G m l A_1 eta', positive=True); r_ = sp.symbols('r', positive=True)
shift = sp.solve(sp.diff(1 - r_**2 / l_**2, r_).subs(r_, l_) * sp.Symbol('d') - 2 * G_ * m_ / l_, sp.Symbol('d'))[0]; check('horizon of a patch with a body at l - G m', sp.simplify(shift + G_ * m_) == 0)
lost = (8 * sp.pi * l_ * G_ * m_ / A1).subs(G_, A1 / (4 * et)); T_ = 1 / (2 * sp.pi * l_); check('the entropy m/T = (1/4) entries gives eta = 1/4 and G = A_1', sp.solve(lost / 4 - m_ / T_, et) == [sp.Rational(1, 4)])
def reach(k, r):                                                             # operators on the 2J + 1 = k + 1 states of k spins that r exchanges with the exterior contain, and their ranks
    J_ = [sum(on(x, i, k) for i in range(k)) for x in s1]; w_, v_ = np.linalg.eigh(sum(j @ j for j in J_)); top = v_[:, w_ > w_.max() - 1e-9]; n_t = top.shape[1]
    one = [top.conj().T @ on(x, 0, k) @ top for x in s1]; span = [np.eye(n_t, dtype=complex)]
    for _ in range(r):
        q_, s_, _v = np.linalg.svd(np.array([x.ravel() for x in span + [a_ @ b_ for a_ in span for b_ in one]]).T, full_matrices=False); span = [q_[:, i].reshape(n_t, n_t) for i in range(len(s_)) if s_[i] > 1e-9]
    return len(span)
check('r exchanges cause the transitions with l <= r, all n^2 for r = 2J', [[reach(k, r) for r in range(1, k + 1)] for k in (1, 2, 3)] == [[4], [4, 9], [4, 9, 16]])
sets = []
for bits in itertools.product((0, 1), repeat=9):                             # all sets of multiplets l = 0..8: number of fields linear in n^2 for n = 1..9
    N_ = np.array([sum((2 * l + 1) * bits[l] for l in range(n)) for n in range(1, 10)]); sq = np.arange(1, 10)**2; k1 = (N_[-1] - N_[0]) / 80; k0 = N_[0] - k1
    if np.allclose(k1 * sq + k0, N_): sets.append((round(k1, 9), round(k0, 9)))
check('number of fields linear in the area: all transitions, all but the unit operator, only it, or none', sorted(sets) == [(0, 0), (0, 1), (1, -1), (1, 0)])
from scipy.integrate import quad as quad_
def per_entry(eps, R_, CT):                                                  # area per entry from the correlation of the fields, by numerical integration
    F_ = lambda s: -(R_ * R_ * CT / 8) * (1 + 4 * eps**2 / (s * s + eps**2) - 8 * (eps**2 / (s * s + eps**2))**2) / (s * s + eps**2)**4
    return 1 / (4 * -math.pi * quad_(lambda s: s**3 * F_(s), 0, np.inf)[0])
check('fields of a frame: 4 pi L^2 for eps = R/sqrt(pi) at every n, and eps/R falling as n^(-1/2) with four fields', [round(per_entry(n_e / math.sqrt(math.pi), n_e, 10 * n_e**2 / math.pi**4) / (4 * math.pi), 9) for n_e in (4, 50, 1000)]
      + [round(per_entry((4 / (math.pi**2 * n_e**2))**.25 * n_e, n_e, 40 / math.pi**4) / (4 * math.pi), 9) for n_e in (4, 50, 1000)], [1] * 6)
def spin_entropy():                                                         # the spins of q divided couples: entries, entropy, probability of n, first law
    nn = [sum(mult(q_, t_ / 2) * (t_ + 1)**3 for t_ in range(q_ % 2, q_ + 1, 2)) / 2**q_ for q_ in (4, 10, 40)]
    check('divided couples: <n^2> = 3q + 1, and 2q ln 2 is (2/3) ln 2 for each added entry', nn, [13, 31, 121])
    def prob(n_, K_=40000):                                                 # P(n)/n, summed over the number q of couples up to K_
        t_ = n_ - 1; tot_ = sum(math.exp(math.lgamma(q_ + 1) - math.lgamma((q_ - t_) // 2 + 1) - math.lgamma((q_ + t_) // 2 + 1) - q_ * math.log(2)) * n_ / ((q_ + t_) // 2 + 1) for q_ in range(t_, K_, 2)); return tot_
    pn = [prob(n_) for n_ in (1, 2, 5, 10)]
    check('equal amplitudes for all numbers of couples: P(n) = 2n, without a factor exponential in n^2', pn, [2] * 4, .1)
    q_ = np.arange(1, 60); p_ = np.ones(59) / 59; d_ = np.random.default_rng(1).normal(size=59); d_ = 1e-6 * (d_ - d_.mean()); N_ = 3 * q_ + 1; ent = lambda x: -(x * np.log(x)).sum()
    dS = ent(p_ + d_) - ent(p_) + (d_ * (2 * q_ * math.log(2) + N_ / 4)).sum()
    check('first law with spins and fields: without the part of the spins 1/4 for each added entry', float((dS - (d_ * 2 * q_ * math.log(2)).sum()) / (d_ * N_).sum()), .25, 1e-4)
    for eta_ in (.25, 2 * math.log(2) / 3):                               # two routes to G: heat, and the rate of a patch with one unpaired spin; A_1 = 4 pi, L = 1
        n_ = 1e3; rate2 = (2 / 3 * n_**2)**-2; G_spin = 16 * math.pi * n_**4 * rate2 / 9; G_heat = 4 * math.pi / (4 * eta_)
        check(f'G from the exchange of single spins over G from heat, eta = {eta_:.3f}', G_spin / G_heat, 4 * eta_)
    check('without 1/4 the two would differ by 1.85', round(8 * math.log(2) / 3, 2), 1.85)
    check('the smallest horizon is sqrt(G) for every eta', [(math.pi / e_) * 4 * e_ / (4 * math.pi) for e_ in (.25, .46, 1)], [1, 1, 1])
spin_entropy()
def field_theorem():
    """States of the whole after one spin of a frame has been turned: partners outside that nobody can name, free pairs of Phi, two quanta."""
    sg = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]; sing = np.array([[0, 1], [-1, 0]]) / math.sqrt(2)
    turn = lambda s, i, K: np.kron(np.kron(np.eye(2**i), s), np.eye(2**(K - i - 1)))
    def overlaps(psi, K): v = [psi] + [turn(s, i, K) @ psi for i in range(K) for s in sg]; return np.array([[np.vdot(a, b) for b in v] for a in v])
    for K in (2, 3):
        d = 2**K; ways = list(itertools.permutations(range(K))); one = sing
        for _ in range(K - 1): one = np.kron(one, sing)
        psi = np.stack([one.reshape([2] * (2 * K)).transpose(list(range(K)) + [K + x for x in w]).reshape(d, d) for w in ways], 2) / math.sqrt(len(ways))      # frame x outside x record of the arrangement
        check(f'{K} spins with partners that are not known: 1 + 3K orthonormal states', overlaps(psi.reshape(d, -1), K), np.eye(1 + 3 * K))
        seen = [np.einsum('abq,cdq->abcd', x, x.conj()).reshape(d * d, d * d) for x in ((turn(sg[2], i, K) @ psi.reshape(d, -1)).reshape(d, d, -1) for i in (0, 1))]
        P = np.kron(np.kron(np.eye(4).reshape(2, 2, 2, 2).transpose(1, 0, 2, 3).reshape(4, 4), np.eye(2**(K - 2))), np.eye(d))
        check('   without the record two turned spins differ by the names of the spins alone', P @ seen[0] @ P.T, seen[1])
    N = 4; J = [sum(turn(s, i, N) for i in range(N)) / 2 for s in sg]; w, v = np.linalg.eigh(sum(a @ a for a in J)); z = v[:, w < 1e-9]; psi = z @ z.conj().T; psi = psi / np.linalg.norm(psi)
    g = overlaps(psi.reshape(4, -1), 2) - np.eye(7); check('two free pairs of Phi with N = 4: overlap 1/(N - 1)', [abs(g).max(), np.vdot(psi.reshape(4, -1), turn(sg[2], 0, 2) @ turn(sg[2], 1, 2) @ psi.reshape(4, -1)).real], [1 / 3, -1 / 3])
    z = np.einsum('ab,cd->acbd', sing, sing).reshape(4, 4); check('one pair of a couple shows no rotation between its two spins', z @ z.conj().T, np.eye(4) / 4)
    rg = np.random.default_rng(1); m = 200000; s_ = np.linspace(0, 40, 80001)[1:]; w_ = s_**2 * np.exp(-s_); v = rg.normal(size=(m, 3)); s0 = np.interp(rg.random(m), np.cumsum(w_) / w_.sum(), s_) * 4 / 9
    x = v / np.linalg.norm(v, axis=1)[:, None] * s0[:, None]; p = lambda y: np.exp(-np.linalg.norm(y, axis=1) * 9 / 4)
    check('places R/4, R/2 and R apart told by one partner', [float((np.maximum(p(x), p(x - np.array([d, 0, 0]))) / p(x)).mean() / 2) for d in (.25, .5, 1)], [.57, .635, .745], 6e-3)
    for K in (2, 3, 4):
        w_ = list(itertools.product(range(4), repeat=K)); check(f'K = {K}: turned states that are even under the exchange of pairs, one turn and any number', [len({tuple(sorted(x)) for x in w_ if sum(a > 0 for a in x) == 1}), len({tuple(sorted(x)) for x in w_}), sum((K - 2 * i + 1)**2 for i in range(K // 2 + 1))], [3, math.comb(K + 3, 3), math.comb(K + 3, 3)])
    for q in (1, 2, 3): Jq = [sum(turn(s, i, q) for i in range(q)) / 2 for s in sg]; check(f'{q} divided couples: J(J + 1) is the mean number of open ones', np.trace(sum(a @ a for a in Jq)).real / 2**q, .75 * q)
    w = np.linspace(.001, .749, 20000); check('a couple by itself has the energy 0.60 T at the most', (w * np.log(3 * (1 - w) / w)).max(), .6035, 1e-3)
    check('entropy of an entry without names of the pairs, K = 4 and 729', [math.log(math.comb(K + 3, 3)) / (3 * K + 1) for K in (4, 729)], [.273, .0082], 5e-4)
    for K in (1, 2, 3):
        e_ = np.array([[1.]])
        for _ in range(K): e_ = np.kron(e_, np.array([[0, 1], [-1, 0]]) / math.sqrt(2))
        ps = mean_ = 0
        for p in itertools.permutations(range(K)): c_ = e_.reshape((2,) * 2 * K).transpose(list(range(K)) + [K + i for i in p]).reshape(2**K, 2**K); ps = ps + np.einsum('ac,bd->abcd', c_, c_); mean_ = mean_ + np.outer(c_.ravel(), c_.ravel()) / math.factorial(K)
        r_ = ps.reshape(4**K, 4**K); r_ = r_ @ r_.T; Jk = [sum(turn(s, i, K) for i in range(K)) for s in sg]; ns = range(K + 1, 0, -2)
        w_, u_ = np.linalg.eigh(mean_); root = (u_ * np.sqrt(np.where(w_ > 1e-12, w_, 0))) @ u_.T; rx = root.reshape(2**K, 2**K, 2**K, 2**K); rx = np.einsum('iajb,kalb->ijkl', rx, rx).reshape(4**K, 4**K)
        check(f'{K} couples, each species in the mean over the arrangements: mean of n^2 = 1 + 3K', np.trace(rx @ (np.kron(sum(a @ a for a in Jk), np.eye(2**K)) + np.eye(4**K))).real, 1 + 3 * K)
        free = [math.comb(K, (K + 1 - n) // 2) / ((K + n + 1) / 2) / 2**K for n in ns for _ in range(n * n)]                 # m_J(K)/(n 2^K), the probability of each of the n^2 states for K free pairs
        check('   the pairs of the frame are in the state of K free pairs: the same probabilities', np.sort(np.linalg.eigvalsh(rx)), np.sort(free + [0] * (4**K - len(free))), 1e-7)
        check(f'{K} couples in a superposition of all arrangements: mean of n^2', np.trace(r_ @ (np.kron(sum(a @ a for a in Jk), np.eye(2**K)) + np.eye(4**K))).real / np.trace(r_), sum(n**4 for n in ns) / sum(n**2 for n in ns))
    check('729 pairs: ln of this number and n^2/4', [round(math.log(math.comb(732, 3))), (1 + 3 * 729) / 4], [18, 547])
    for K in (1, 3, 729): check(f'two quanta at K = {K}: the missing fraction is 4/(3K + 1)', 1 - 9 * math.comb(K, 2) / math.comb(3 * K + 1, 2), 4 / (3 * K + 1))
field_theorem()


def turns_without_partners():
    """Eq. (turns) in the mean over the arrangements of the partners: two frames of K spins A, nothing says which spin is whose partner"""
    sig = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    one = lambda o, i, n: np.kron(np.kron(np.eye(2**i), o), np.eye(2**(n - i - 1)))
    for K in (2, 3):
        m, n = np.zeros((4**K, 4**K)), 2 * K
        for p in itertools.permutations(range(K)):
            v = np.zeros([2] * n)
            for b in itertools.product((0, 1), repeat=K):
                c = [0] * K
                for i in range(K): c[p[i]] = 1 - b[i]
                v[b + tuple(c)] = (-1)**sum(b) / 2**(K / 2)
            m += np.outer(v, v) / math.factorial(K)
        T = [one(s, i, n) for i in range(K) for s in sig]
        G = np.array([[np.trace(m @ a @ b) for b in T] for a in T])
        J = [sum(one(s, i, n) for i in range(K)) for s in sig]
        check(f'{K} pairs, partners not recorded: the {3 * K} turns are orthonormal', np.abs(G - np.eye(3 * K)).max(), 0)
        check('   and n^2 = 1 + 3K', 1 + np.trace(m @ sum(j @ j for j in J)).real, 1 + 3 * K)


turns_without_partners()


def closed():
    """Sec. "What is closed stays closed": the curvature in the four states of a pair, |0> the singlet and |j> = i sigma_j |0>"""
    rng = np.random.default_rng(1)
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
    sing = np.array([0, 1, -1, 0], complex) / math.sqrt(2)
    U = np.array([sing] + [1j * np.kron(x, np.eye(2)) @ sing for x in s]).T
    G = np.array([(U.conj().T @ np.kron(*o) @ U / 2).imag for o in [(x, np.eye(2)) for x in s] + [(np.eye(2), x) for x in s]])
    c = np.zeros(16, complex)
    for a, b, d, e in itertools.product((0, 1), repeat=4): c[8 * a + 4 * b + 2 * d + e] = sing[2 * a + d] * sing[2 * b + e]
    c = (np.kron(U, U).conj().T @ c).reshape(4, 4)
    check('a couple is the metric', np.abs(c - np.eye(4) / 2).max(), 0)
    w = rng.normal(size=4); m = w[0] * np.eye(2) + 1j * sum(w[j + 1] * s[j] for j in range(3))
    check('two equal displacements form a couple with the amplitude det/2', (w @ c @ w).real, np.linalg.det(m).real / 2)
    X = rng.normal(size=(4,) * 4); X = X - X.transpose(1, 0, 2, 3); X = X - X.transpose(0, 1, 3, 2); X = X + X.transpose(2, 3, 0, 1)
    R = X - (X + X.transpose(0, 2, 3, 1) + X.transpose(0, 3, 1, 2)) / 3
    M = np.einsum('aij,bkl,ijkl->ab', G, G, R)
    check('the six turns contain every curvature', np.abs(np.einsum('ab,aij,bkl->ijkl', M, G, G) - R).max(), 0)
    ric = np.einsum('irjr->ij', R); free = ric - np.trace(ric) / 4 * np.eye(4)
    E = np.einsum('ab,aik,bkj->ij', M[:3, 3:], G[:3], G[3:])
    check('the part that joins A and B is the Ricci tensor without its trace', np.abs(2 * E + free).max(), 0)
    check('the curvature takes a couple into the Ricci tensor', np.abs(np.einsum('irjs,rs->ij', R, c) - ric / 2).max(), 0)
    M[:3, 3:] = 0; M[3:, :3] = 0; out = np.einsum('ab,aij,bkl,jl->ik', M, G, G, c)
    check('without this part the couple stays a couple, with tides of any size', np.abs(out - out[0, 0] * np.eye(4)).max(), 0)


closed()
# Eqs. (graviton) and (flux): one quantum of frequency w in the volume V has <(dh/dt)^2> = 2 w^2 (16 pi G/w V) above the vacuum, and the flux times V is w
w_, V_, G_ = sp.symbols('w V G', positive=True)
check('a graviton carries the energy w', sp.simplify(2 * w_**2 * 16 * sp.pi * G_ / (w_ * V_) / (32 * sp.pi * G_) * V_ - w_) == 0)
# Eqs. (shearlaw), (flux): kappa int v Pi = T dA/4G with T = kappa/2 pi
k_, s2_ = sp.symbols('kappa s2', positive=True)
check('heat of the shear', sp.simplify(k_ / (2 * sp.pi) * s2_ / (4 * G_) / k_ - s2_ / (8 * sp.pi * G_)) == 0)
# Eq. (loop) with R = nL, G = 4 pi L^2
n_s, L_ = sp.symbols('n L', positive=True)
check('G/R^2 = 4 pi/n^2', sp.simplify(4 * sp.pi * L_**2 / (n_s * L_)**2 - 4 * sp.pi / n_s**2) == 0)
# Eqs. (couplestime), (fieldenergy): strips of the exact cone, networks in balance, the rates of the clocks, Kasner space; stops with an error if one of its checks fails
import runpy
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'checks', 'ch05_couples_and_time.py')); check('couples and time', True)
print(f'{n_ok[1]} of {sum(n_ok)} checks hold'); assert not n_ok[0]
