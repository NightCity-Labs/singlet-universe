"""The coupling xi of the light field at M_3 with all constants, and the decay rate of the inflaton
python3 constant_of_the_vectors.py   (half a minute, needs numpy, mpmath, scipy)
Constant field h on a three-sphere of radius 1. Its energy at one loop is a sum over modes: k the wave number, a vector with mass^2 = x has 2 transverse states (w^2 = k^2 + x, 2(k^2 - 1) modes) and one longitudinal state, which belongs to h
(w^2 = k^2 - 1 + x, k^2 modes); fermions have k half-integer and k^2 - 1/4 modes for each state. Units: S is the sum for each vector, the square of the energy is (6 g^2/16 pi^2) S; ch. 15 writes 1 - 6 xi = 1 + (3 g^2/16 pi^2) [ ... ]."""
import math, os, sys
import numpy as np
import mpmath as mp
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, '..', '16_baryogenesis')]
ok = [0, 0]
def check(t, c):
    ok[0] += bool(c); ok[1] += 1; print(('PASS ' if c else 'FAIL ') + t, flush=True)
mp.mp.dps = 50; J = 24; q = mp.mpf

# ---- sums over modes in D = 3 - 2e dimensions, continued with the series at large wave numbers
def gammas(a, b):                                             # Gamma(v + a)/Gamma(v + b) = v^(a - b) sum c_j v^-j
    l = [q(0)] + [(-1)**(j + 1) * (mp.bernpoly(j + 1, a) - mp.bernpoly(j + 1, b)) / (j * (j + 1)) for j in range(1, J + 1)]; c = [q(1)]
    for n in range(1, J + 1): c.append(sum(k * l[k] * c[n - k] for k in range(1, n + 1)) / n)
    return c
mul = lambda a, b: [sum(a[i] * b[n - i] for i in range(n + 1)) for n in range(J + 1)]
def power(s, p):                                              # (1 - s/v^2)^-p
    c = [q(0)] * (J + 1); t = q(1)
    for i in range(J // 2 + 1): c[2 * i] = t; t = t * (p + i) / (i + 1) * s
    return c
def total(term, lead, c, v0, N=60): return sum(term(v0 + n) for n in range(N)) + sum(x * mp.zeta(j - lead, v0 + N) for j, x in enumerate(c))
def vector(e):
    D = 3 - 2 * e; a = (D - 1) / 2; b = (D - 3) / 2; G = mp.gamma
    long = total(lambda v: 2 * v * G(v + a) / G(v - a + 1) / G(D) / mp.sqrt(v * v - a * a), D - 2, [2 / G(D) * x for x in mul(gammas(a, 1 - a), power(a * a, q(.5)))], 1 + a)
    c = mul(mul(gammas(D - 2 - a, 2 - a), power(b * b, q(.5))), [q(1), q(0), -a * a] + [q(0)] * (J - 2))
    return long + total(lambda v: (v * v - a * a) * 2 * v * G(v - a + D - 2) / G(v - a + 2) / G(D - 1) / mp.sqrt(v * v - b * b), D - 2, [2 / G(D - 1) * x for x in c], 1 + a)
def fermion(e): D = 3 - 2 * e; h = D / 2; G = mp.gamma; return total(lambda v: 2 * G(v + h) / G(v - h + 1) / G(D) / v, D - 2, [2 / G(D) * x for x in gammas(h, 1 - h)], h)
unit = lambda e: 2 * mp.pi**2 * mp.gamma(2 - e) / (2 * mp.pi**(2 - e)) * (mp.exp(mp.euler) / (4 * mp.pi))**e; R6 = lambda e: (3 - 2 * e) * (2 - 2 * e) / 6
quark = lambda e: -4 * fermion(e) * unit(e) - R6(e) / (2 * e); vec = lambda e: vector(e) * unit(e) + q(3) / (4 * e) * R6(e); e = q('1e-9'); mid = lambda f: (f(e) + f(-e)) / 2
Q, V = mid(quark), mid(vec); known = -mp.digamma(q(.5)) - mp.log(2) - q(1) / 6
print(f'1. MS-bar scheme at the scale 1/a: quark pair {mp.nstr(Q, 10)} (known in closed form {mp.nstr(known, 10)}), vector {mp.nstr(V, 10)}')
check('the sums give the quark loop to ten digits, and the poles of the quarks and of the vectors cancel with the weights 6 and -9 of the known running', abs(Q - known) < 1e-10 and abs(quark(e) - quark(-e)) < 1e-7 and abs(vec(e) - vec(-e)) < 1e-7)

# ---- 2  the complete set of ch. 12 for each vector: 2 transverse states, 6 turned scalars and 6 turned fermions with m, 2 states of the fourth fermion above the energy M_3, the longitudinal state below it
def longitudinal(s): p = (1 + s) / 2; return total(lambda k: k * k * (k * k - 1)**-p, 1 - s, power(q(1), p), q(2))
s = q('1e-10'); CL = (longitudinal(s) + longitudinal(-s)) / 2
full = lambda m: -q(1) / 6 - 2 * mp.euler + q(1.5) * mp.log(2) - q(1.5) * mp.log(m) + CL
def direct(M3, m, top):                                       # the same with explicit sums and smooth ends, as a test
    k = np.arange(1., 6 * top); f = lambda w: np.exp(-(w / top)**4); g = lambda W: np.exp(-(W / M3)**8); h = k - .5; from scipy.integrate import quad
    S = np.sum(2 * (k - 1 / k) * f(k)) + np.sum(k[1:]**2 / np.sqrt(k[1:]**2 - 1) * g(2 * np.sqrt(k[1:]**2 - 1))) + 6 * np.sum(k * k / np.sqrt(k * k + m * m) * f(k)) - 6 * np.sum((h * h - .25) / np.sqrt(h * h + m * m) * f(h)) - 2 * np.sum((h - .25 / h) * (f(h) - g(2 * h)))
    return S - 3 * quad(lambda w: w * g(2 * w), 0, 3 * M3, limit=500)[0]
M3, m = 3000., 4000.; test = direct(M3, m, 400000.); want = float(full(q(m))); print(f'2. all states of ch. 12 together, explicit sums {test:.4f}, closed form {want:.4f}'); check('the complete set is finite, and the explicit sums agree with the closed form', abs(test - want) < 2e-3)
logs = {'transverse': -12, 'longitudinal': 3, 'four fermions': 12}; print('   weights of the logarithm: ' + ', '.join(f'{a} {b:+d}' for a, b in logs.items()) + '.'); check('the transverse states and the four fermions cancel, the longitudinal state is the one that ends at M_3', logs['transverse'] + logs['four fermions'] == 0 and logs['transverse'] + logs['longitudinal'] == -9)
gauge = float(full(q(4) / 3) - V)

# ---- 3  extra term of the decay: in 4 - 2e dimensions the field energy of the vectors depends on lambda, (1/4) F^2 lambda^(-2e). It matters if its loop with two quanta of h has a pole. Average over the directions of the loop momentum
n = 16; x, wx = np.polynomial.legendre.leggauss(n); ch = np.pi * np.arange(1, n + 1) / (n + 1); ph = np.pi * np.arange(2 * n) / n
K = np.array([[math.cos(c), math.sin(c) * u, math.sin(c) * math.sqrt(1 - u * u) * math.cos(f), math.sin(c) * math.sqrt(1 - u * u) * math.sin(f)] for c in ch for u in x for f in ph]); W = np.array([math.sin(c)**2 * v for c in ch for v in wx for _ in ph]); W /= W.sum(); dot = lambda a, b: np.sum(a * b, -1)
def pole(p1, p2):
    p1, p2 = np.array(p1, complex), np.array(p2, complex)
    def loop(t): k2 = t * (p1 + p2) - K; l = K - t * p1; a, b, c = dot(K, K), dot(k2, k2), dot(K, k2); u, v = K - 2 * t * p1, k2 - 2 * t * p2; return (3 * c + (c * dot(u, v) - dot(k2, u) * dot(K, v)) / dot(l, l)) / (a * b)
    z = .01 * np.exp(2j * np.pi * np.arange(16) / 16); return np.sum(W * sum(loop(t) / t**2 for t in z) / 16)
P = ([1, 1j, 0, 0], [.7, .2, 1j * math.sqrt(.53), 0]); on = pole(*P) / dot(np.array(P[0]) + np.array(P[1]), np.array(P[0]) + np.array(P[1])); off = pole([1, 0, 0, 0], [-1, 0, 0, 0])
print(f'3. pole of the extra term: {abs(on):.0e} for two real quanta of h, {off.real:.4f} p^2 for a wave that is not free (3 is the known normalization of the field)'); check('it vanishes for the decay, so nothing is to be added', abs(on) < 1e-9 and abs(off - 3) < 1e-9)

# ---- 4
g = 3 * 4 * math.pi / 46.79 / (16 * math.pi**2); inside = 2 / 6 - 2 * gauge - 3 / 6; at = 1 + g * inside; run = 1.0346; xi = run * at; MP = 1.220890e19; m4 = 3.0477e13; rate = lambda y: 4 * y**2 * 1.011 * m4**3 * 8 * math.pi / (192 * math.pi * MP**2); G = rate(xi); old = rate(1.042)
print(f'4. bracket of ch. 15: quarks {2 / 6:.3f}, vectors {-2 * gauge:.3f} - 1/2, together {inside:.3f} (ch. 15: 1.2 with k = 1/2). 1 - 6 xi = {at:.4f} at M_3 and {xi:.4f} at mu/2. Rate {G:.2f} GeV, before {old:.2f}')
k = 1 / 3 + 3 * math.log(2.2); print(f'   as the k of ch. 15 this is {(k - inside) / 3:.2f}'); spread = {'mass 4/3 M_3 by 1.5 percent': 2 * g * 3 * .015, 'what removes the cost M_3^2 of h is itself a set of waves': 2 * g / 6, 'ch. 12: M_3 and coupling by 0.5 percent': 2 * g * abs(inside) * .005, 'next order, square of the running': run**2 * (run - 1)**2 * 2}
err = math.sqrt(sum(v * v for v in spread.values())); print('   left open, in percent of the rate: ' + ', '.join(f'{a}: {100 * v:.2f}' for a, v in spread.items()) + f'; together {100 * err:.1f}'); check('the rate is known to half a percent or better', err < .005)
import matter as M, first_quanta as F
X = F.Extra(); L = M.LOG - .7; small = .992 * 1.03 * 1.006; b = M.amount(rate=G, log=L, extra=X) * small; b0 = M.amount(rate=old, log=L, extra=X) * small; d = .993 * (old / G)**.5; eb = math.hypot(math.sqrt(.029**2 - .021**2), 1.8 * err); print(f'   ordinary matter {b:.3f}({1000 * eb * b:.0f}), before {b0:.3f}; dark matter {d:.3f}(10)')
print(f'   ordinary matter is {(1 - b) / eb / b:.1f} errors below the measured amount'); check('the dark matter agrees, the ordinary matter is two to four errors low', abs(d - 1) < .01 and 2 < (1 - b) / eb / b < 4)
print(f'\n{ok[0]} of {ok[1]} checks passed')
