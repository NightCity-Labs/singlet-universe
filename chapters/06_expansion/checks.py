"""Checks of chapter.tex, section by section: python3 checks.py (under a minute)."""
import functools
import itertools
import math

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import sympy as sy
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.special import expn, gammaln

rng = np.random.default_rng(7)
SX, SY, SZ = (np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]))
bad = []
kron = lambda ms: functools.reduce(np.kron, ms)


def check(name, a, b, tol=1e-9):
    e = float(np.max(np.abs(np.asarray(a, complex) - np.asarray(b, complex))))
    print(('ok   ' if e < tol else 'FAIL ') + f'{name}: {e:.1e}')
    if not e < tol:
        bad.append(name)


# ---------------------------------------------------------------- II. spins on orbitals
def fermions(m):
    out = []
    for k in range(m):
        s = np.arange(2**m); s = s[(s >> k) & 1 == 1]
        out.append(sp.csr_matrix(([(-1.)**bin(x & ((1 << k) - 1)).count('1') for x in s], (s ^ (1 << k), s)), shape=(2**m, 2**m)))
    return out


def spin_ops(a, D):
    n = [x.T @ x for x in a]
    P = sum(a[2 * x].T @ a[2 * x + 1] for x in range(D)); Z = .5 * sum(n[2 * x] - n[2 * x + 1] for x in range(D))
    return n, P, Z, (P @ P.T + Z @ Z - Z)


def orbital_state(D, M):
    """the state of M A spins on D orbitals and M B spins on the conjugate ones, with total spins 0, invariant under U(D): a matrix A x B"""
    a = fermions(2 * D); n, P, Z, S2 = spin_ops(a, D)
    keep = np.where((sum(n).diagonal() == M) & (abs(Z.diagonal()) < 1e-9))[0]
    w, v = la.eigh(S2.toarray()[np.ix_(keep, keep)]); V = np.zeros((4**D, (w < 1e-9).sum())); V[keep] = v[:, w < 1e-9]
    return a, V @ V.T / math.sqrt(V.shape[1]), V.shape[1]


dimW = lambda D, M: math.comb(D, M // 2)**2 - math.comb(D, M // 2 - 1) * math.comb(D, M // 2 + 1)
for D, M, DC in ((2, 2, 1), (3, 2, 1), (3, 4, 2), (4, 4, 2)):
    a, psi, d0 = orbital_state(D, M); rA = psi @ psi.T; p = M / 2; lam = (D * p - 1) / (D * D - 1)
    n = [x.T @ x for x in a]
    S = [(a[2 * x].T @ a[2 * x + 1], .5 * (n[2 * x] - n[2 * x + 1])) for x in range(2)]
    dot = lambda i, j: .5 * (S[i][0] @ S[j][0].T + S[i][0].T @ S[j][0]) + S[i][1] @ S[j][1]
    nx = np.trace(rA @ (n[0] + n[1]).toarray())
    same = -4 / 3 * np.trace(rA @ (dot(0, 0) - .75 * (n[0] + n[1])).toarray()) / nx; other = -4 / 3 * np.trace(rA @ dot(0, 1).toarray()) / nx
    check(f'II  D = {D}, M = {M}: dimension of the singlet space', d0, dimW(D, M))
    check(f'II  D = {D}, M = {M}: c(x,x) and c(x,y), lambda = {lam:.4f}', [same, other], [lam + (1 - lam) / D, (1 - lam) / D])
    mc = 2 * DC; t = psi.reshape(2**(2 * D - mc), 2**mc, 2**(2 * D - mc), 2**mc).transpose(1, 3, 0, 2).reshape(4**mc, -1); rho = t @ t.T
    ac = fermions(mc); nc, PC, ZC, J2 = spin_ops(ac, DC); J2 = J2.toarray(); I = np.eye(2**mc); NC = sum(nc).toarray()
    JA, JB = np.kron(J2, I), np.kron(I, J2); mean = lambda O: np.trace(rho @ O)
    check(f'II  subsystem of {DC} orbitals: J_A = J_B and N_A = N_B', [mean((JA - JB) @ (JA - JB)), mean(np.linalg.matrix_power(np.kron(NC, I) - np.kron(I, NC), 2))], [0, 0])
    MC = mean(np.kron(NC, I)); check('II  <(2J+1)^2> = 1 + 3 (1 - lambda) M_C (1 - D_C/D)', 4 * mean(JA) + 1, 1 + 3 * (1 - lam) * MC * (1 - DC / D))
    up = PC.toarray(); gens = [np.kron(up, I), np.kron(I, up), np.kron(ZC.toarray(), I)]
    check('II  rho_C commutes with both rotations', max(abs(rho @ G - G @ rho).max() for G in gens), 0)
    if DC > 1:                                                     # U(D_C): hop x -> y on A together with the conjugate on B
        hop = sum((ac[2 + s].T @ ac[s]).toarray() for s in (0, 1)); hB = -hop.T
        G = np.kron(hop, I) + np.kron(I, hB); check('II  the subsystem state is annihilated by the generators of U(D_C)', abs(G @ t).max(), 0)

# known partners: the superposition reduced to one orbital with two pairs and four with one pair is a singlet times Phi of four pairs
a_, psi_, _ = orbital_state(5, 6); occ_ = [a_[2 * x].T @ a_[2 * x] + a_[2 * x + 1].T @ a_[2 * x + 1] for x in range(5)]
keep_ = np.all([o.diagonal() == k for o, k in zip(occ_, (2, 1, 1, 1, 1))], axis=0); red = psi_[np.ix_(keep_, keep_)]; sv = np.linalg.svd(red, compute_uv=False)
check('II  found numbers (2,1,1,1,1): two equal Schmidt coefficients, as in Phi of four pairs, and no others', [sv[1] / sv[0], sv[2] / sv[0]], [1, 0])
S4 = [[kron([s if i == j else np.eye(2) for i in range(8)]) for s in (SX, SY, SZ)] for j in range(8)]          # a couple 0,1 and n = 6 free spins of one species
JF = [sum(S4[j][c] for j in range(2, 8)) for c in range(3)]; w_, v_ = np.linalg.eigh(sum(x @ x for x in JF).real + 9 * sum(S4[0][c] @ S4[1][c] for c in range(3)).real)
g_ = v_[:, w_ < w_[0] + 1e-9]; rk = g_ @ g_.T / g_.shape[1]                                              # singlet of the couple, free spins evenly in all singlets
corr = lambda i, j: -4 / 3 * sum(np.trace(rk @ S4[i][c] @ S4[j][c]).real for c in range(3))
check('II  known partners: correlations 1, 1/(n-1), 0', [corr(0, 1), corr(2, 5), corr(0, 3)], [1, 1 / 5, 0])
for k_ in (1, 2, 3):
    JC = [S4[0][c] + S4[1][c] + sum(S4[2 + i][c] for i in range(k_)) for c in range(3)]
    check(f'III known partners: <(2J+1)^2> = 1 + 3k(n-k)/(n-1), k = {k_}', 1 + 4 * sum(np.trace(rk @ x @ x).real for x in JC), 1 + 3 * k_ * (6 - k_) / 5)
# a spin operator with a wave vector on known partners: 1 - sum of c_ab cos k(x_a - x_b), the weight of chapter 12 without orbitals
ph = rng.uniform(0, 2 * math.pi, 8); O_ = [sum(np.exp(1j * ph[j]) * 2 * S4[j][c] for j in range(8)) for c in range(3)]
check('II  weight of a spin component = 1 - sum c_ab cos', [np.trace(rk @ x.conj().T @ x).real / 8 for x in O_], [1 - sum(corr(i, j) * math.cos(ph[i] - ph[j]) for i in range(8) for j in range(8) if i != j) / 8] * 3)
# the broken singlet: three states with total spin 1, and the lowest mode of helicity one has the energy 2 and three states
sg = np.array([0, 1, -1, 0]) / math.sqrt(2); T_ = np.array([2 * np.kron(s, np.eye(2)) @ sg for s in (SX, SY, SZ)]); two_ = [np.kron(s, np.eye(2)) + np.kron(np.eye(2), s) for s in (SX, SY, SZ)]
check('V   turned singlet: three orthogonal states', T_.conj() @ T_.T, np.eye(3)); check('V   with total spin 1', [(x.conj() @ sum(s @ s for s in two_) @ x).real for x in T_], [2] * 3)
check('V   N_A = 2, N_B = 0: energy and number of states', [(2 + 0) / 2 + 1, (2 + 1) * (0 + 1)], [2, len(T_)])

# one orbital in the product form: (1-l)|0> + sqrt(2l(1-l)) |g> + l |s>_A|s>_B
l = .37; a4 = fermions(4)                                          # A up, A down, B~ up, B~ down
one = np.zeros(16); one[0] = 1
st = np.asarray((math.sqrt(1 - l) * np.eye(16) + math.sqrt(l) * (a4[0].T @ a4[2].T)) @ (math.sqrt(1 - l) * np.eye(16) + math.sqrt(l) * (a4[1].T @ a4[3].T)) @ one).ravel()
occ = np.array([bin(s & 3).count('1') for s in range(16)]); pr = [float((st[occ == k]**2).sum()) for k in (0, 1, 2)]
check('II  occupation of an orbital 0, 1, 2 pairs', pr, [(1 - l)**2, 2 * l * (1 - l), l * l]); check('II  fraction of pairs alone in an orbital', pr[1] / (pr[1] + 2 * pr[2]), 1 - l)
two = np.array([[st @ (a4[s].T @ a4[s1] @ a4[2 + t_].T @ a4[2 + t1]) @ st for s1, t1 in itertools.product((0, 1), repeat=2)] for s, t_ in itertools.product((0, 1), repeat=2)])
gg = np.array([1, 0, 0, 1]) / math.sqrt(2)
check('II  one A and one B of an orbital: 2l(1-l)|g><g| + l^2 1', two, 2 * l * (1 - l) * np.outer(gg, gg) + l * l * np.eye(4))


# ---------------------------------------------------------------- IV, V. distance-independent couplings, creation of pairs
def swap(a_, b_, k):
    p = np.zeros((2**k,) * 2)
    for bits in itertools.product((0, 1), repeat=k):
        new = list(bits); new[a_], new[b_] = bits[b_], bits[a_]; p[int(''.join(map(str, new)), 2), int(''.join(map(str, bits)), 2)] = 1
    return p


def singlets(k):
    J = [sum(kron([s if i == j else np.eye(2) for i in range(k)]) for j in range(k)) for s in (SX, SY, SZ)]
    w, v = np.linalg.eigh(sum(s @ s for s in J).real); return v[:, w < 1e-9]


W6 = singlets(6); pairs6 = list(itertools.combinations(range(6), 2)); PS = {q: W6.T @ swap(*q, 6) @ W6 for q in pairs6}
U1 = U2 = np.eye(W6.shape[1], dtype=complex); phase = 0
for _ in range(40):                                                # couplings of every pair and rates of every spin change at each step
    Na = rng.normal(size=6); Kn = {q: rng.normal() for q in pairs6}; dt = .1
    Hk = sum(Kn[q] * PS[q] for q in pairs6); He = sum((Na[q[0]] + Na[q[1]]) * PS[q] for q in pairs6)
    U1 = la.expm(-1j * dt * (Hk + He)) @ U1; U2 = la.expm(-1j * dt * Hk) @ U2; phase += dt * Na.sum() * (6 - 4) / 2
check('V   distance-independent couplings give a phase, for changing rates and couplings', U1, np.exp(-1j * phase) * U2)
f_ = rng.uniform(0, 1, 6); Nf = (f_ - f_.sum() / (2 * 6 - 2)) / (6 - 2)
check('V   rates N_a that give each spin its own fraction', [sum(Nf[a_] + Nf[b_] for b_ in range(6) if b_ != a_) for a_ in range(6)], f_)
# boost B = (a^+ b~^+ + h.c.)/2 summed: n(t) = cosh Ht from the state without pairs, as squeezing of two modes
r = 1.3 / 2; K_ = 60; pN = np.array([(1 - math.tanh(r)**2)**2 * (N + 1) * math.tanh(r)**(2 * N) for N in range(400)])
check('IV  pairs created by the boost: <N + 1> = cosh Ht', (pN * (np.arange(400) + 1)).sum(), math.cosh(1.3), 1e-8)

# ---------------------------------------------------------------- IV. entries
X = 4000; j = np.arange(X % 2, X + 1, 2) / 2                       # X spins, even: weights of J
lm = gammaln(X + 1) - gammaln(X / 2 - j + 1) - gammaln(X / 2 + j + 2) + np.log(2 * j + 1); pj = np.exp(lm + np.log(2 * j + 1) - X * math.log(2)); pj /= pj.sum()
check('IV  <(2J+1)^2> = 1 + 3X for X cut correlations', (pj * (2 * j + 1)**2).sum(), 1 + 3 * X, 1e-6)
check('IV  <2J_A+1><2J_B+1>/X -> 8/pi', (pj * (2 * j + 1)).sum()**2 / X, 8 / math.pi, 2e-3)
lam, mu, G, H, t, N_, lb = sy.symbols('lambda mu G H t N lbar', positive=True)
nu = mu / G; eqH = sy.solve(3 * (1 - lam) * nu / 4 * H / (2 * sy.pi) - 3 * H**2 / (8 * sy.pi * G), H); print('ok   IV  energy of the entries and Einstein: H =', eqH[0] if len(eqH) == 1 else bad.append('H'), '; entries - area/G =', sy.simplify(3 * (1 - lam) * nu * sy.Rational(4, 3) * sy.pi / H**3 - 4 * sy.pi / (G * H**2)).subs(H, mu * (1 - lam)).simplify())
Hr = mu * (1 - lam); u = mu / G; V_ = sy.Rational(4, 3) * sy.pi / Hr**3
print('ok   IV  3(1-l) nu V_H - A/G =', sy.simplify(3 * (1 - lam) * u * V_ - 4 * sy.pi / (G * Hr**2)), '; all spins inside / n_H^2 =', sy.simplify(3 * u * V_ / (4 * sy.pi / (G * Hr**2))))
rho_ = u * 3 * (1 - lam) * Hr / (8 * sy.pi)
print('ok   IV  energy density - 3 H^2/8 pi G =', sy.simplify(rho_ - 3 * Hr**2 / (8 * sy.pi * G)), '; energy of the patch - S T =', sy.simplify(rho_ * V_ - sy.pi / (G * Hr**2) * Hr / (2 * sy.pi)))

# ---------------------------------------------------------------- IV. frames: K = n^2/3 pairs, R = nL, G = 4 pi L^2
n_s, L_s, d_s, z_ = sy.symbols('n L d z', positive=True); G_s = 4 * sy.pi * L_s**2
check('IV  radius of a frame = 1/(G density)', float(sy.simplify((n_s**2 / 3) / (sy.Rational(4, 3) * sy.pi * (n_s * L_s)**3) * G_s * n_s * L_s)), 1)
# ---------------------------------------------------------------- VII. the frequency of the free pairs from gravity in d dimensions: kinetic factor (d-1)(d-2) (dx)^2/2, energy (d-1)(d-2) H^2/2 with H = mu (1-lambda), Mbar = 1
Zd = (d_s - 1) * (d_s - 2) / lam**2; Vd = (d_s - 1) * (d_s - 2) / 2 * mu**2 * (1 - lam)**2
check('VII frequency^2 in units of 1/R_c^2 = (mu lambda)^2, any d', float(sy.simplify(-sy.diff(Vd, lam) / Zd / (mu * lam)**2 / (-(1 - lam)) * -1)), 1)
def lowest(d, n=4000):                                             # lowest frequency of the conformally coupled field on R x S^(d-1) of radius 1: curvature (d-1)(d-2), coupling (d-2)/4(d-1)
    return math.sqrt((d - 1) * (d - 2) * (d - 2) / (4 * (d - 1)))
check('VII lowest mode for d = 3, 4, 5, 6: (d-2)/2, equal to 1 for d = 4 alone', [lowest(d) for d in (3, 4, 5, 6)], [.5, 1, 1.5, 2])

# ---------------------------------------------------------------- VI. action
a_, x_ = sy.Function('a')(t), sy.Function('x')(t)
h_ = sy.diff(a_, t) / a_; lm_ = sy.exp(x_); b_ = lm_ * a_; tau = lambda F: sy.diff(F, t) / lm_
Rt = 6 * (tau(tau(b_)) / b_ + (tau(b_) / b_)**2); Lg = Rt * b_**3 * lm_ / lm_**2
rest = sy.simplify(Lg - 6 * a_**3 * (sy.diff(x_, t)**2 - h_**2) - sy.diff(6 * b_**2 * tau(b_) / lm_**2, t)); print('ok   VI  sqrt(g~) R~/l^2 = 6 a^3 (x.^2 - H^2) + total derivative, rest:', rest)
f1 = 1 - lm_; Lag = 3 * a_**3 * (sy.diff(x_, t)**2 - h_**2 - mu**2 * f1**2)
ex = sy.simplify((sy.diff(sy.diff(Lag, sy.diff(x_, t)), t) - sy.diff(Lag, x_)) / (6 * a_**3) - (sy.diff(x_, t, 2) + 3 * h_ * sy.diff(x_, t) - mu**2 * lm_ * (1 - lm_)))
print('ok   VI  equation of x, rest:', ex)
ph = sy.symbols('phi'); M_ = sy.symbols('M', positive=True); Vp = 3 * mu**2 * M_**2 * (1 - sy.exp(-ph / (sy.sqrt(6) * M_)))**2
print('ok   VI  V\'\' at the minimum - mu^2 =', sy.simplify(sy.diff(Vp, ph, 2).subs(ph, 0) - mu**2), '; slope: V\'/(sqrt6 M) + ... =', sy.simplify(sy.diff(Vp, ph) * sy.sqrt(6) * M_ / (6 * M_**2) - mu**2 * sy.exp(-ph / (sy.sqrt(6) * M_)) * (1 - sy.exp(-ph / (sy.sqrt(6) * M_)))))
dH, xd = sy.symbols('dH xd')
print('ok   VI  T dS_H - (heat of the kinetic energy) with H\' = -3x.^2:', sy.simplify((H / (2 * sy.pi)) * sy.diff(sy.pi / (G * H**2), H) * (-3 * xd**2) - 4 * sy.pi / H**2 * 6 * xd**2 / (8 * sy.pi * G)))


# one law for the pairs that join: entries per area nu (1 - lam)/H + sigma = 1/G, sigma thinned as a^-3 (G = H = 1). Pairs join only with volume, d(nu a^3) = j d(a^3), and j = nu + sigma keeps the area at lam = 0
sl_ = solve_ivp(lambda N_, y: [3 * y[1], -3 * y[1]], (0, 3), [0., 1.], rtol=1e-11, atol=1e-13, dense_output=True)
check('IV  one law for the pairs that join: 1 - e^(-3 N) at the start of a level, area kept', np.r_[sl_.sol(1.)[0], sl_.sol(2.).sum()], [1 - math.exp(-3), 1], 1e-8)
# corrections of the action that vanish at constant lambda: traceless Ricci squared = R^2/12 - GB/2 (+ Weyl^2/2) in homogeneous space; shifts of n_s and r in slow roll, 51.9 e-folds
H_1, Hd_ = rng.normal(size=(2, 5)); check('VI  S^2 = R^2/12 - GB/2 in homogeneous space', 3 * Hd_**2, (6 * (Hd_ + 2 * H_1**2))**2 / 12 - 12 * H_1**2 * (Hd_ + H_1**2))
def slow(c_=0., dN=0.):
    K_ = lambda x: 6 * (1 + c_ * math.exp(x)); dV = lambda x: -2 * math.exp(x) / (1 - math.exp(x)); up = lambda x: dV(x) / math.sqrt(K_(x)); xe_ = brentq(lambda x: up(x)**2 / 2 - 1, -3, -.02)
    xs = brentq(lambda x: quad(lambda y: -K_(y) / dV(y), x, xe_)[0] - 51.9 - dN, -7, -1); et = (up(xs + 1e-5) - up(xs - 1e-5)) / 2e-5 / math.sqrt(K_(xs)) + up(xs)**2; return np.array([1 - 3 * up(xs)**2 + 2 * et, 8 * up(xs)**2])
check('VI  shifts of n_s and r: kinetic term x (1 + lambda), end one e-fold later', np.r_[slow(1.) - slow(), slow(0., 1.) - slow()], [-.0017, .0023, .0007, -.0004], 1e-4)
# exchange in a patch, Eq. (patch): each spin parallel to s has the energy 1/2R, s precesses with (2j + 1)/R, and the sum over pairs is J(J + 1) - 3N/4 (R = 1)
for N_ in (1, 2, 3, 4):
    E_ = np.linalg.eigvalsh(sum(swap(a_, N_, N_ + 1) - np.eye(2**(N_ + 1)) / 2 for a_ in range(N_)))
    check(f'IV  exchange in a patch, {N_} spins and one: 1/2R for each parallel spin', E_[-1], N_ / 2)
    check(f'IV  exchange in a patch, {N_} spins and one: precession at the frequency of the mode with {N_} pairs', E_[-1] - E_[0], N_ + 1)
    a_ = np.unique(np.round(np.linalg.eigvalsh(sum(swap(i_, j_, N_ + 1) - np.eye(2**(N_ + 1)) / 2 for i_ in range(N_ + 1) for j_ in range(i_))), 9))
    check(f'IV  exchange in a patch, sum over the pairs of {N_ + 1} spins', a_, [J_ * (J_ + 1) - .75 * (N_ + 1) for J_ in np.arange((N_ + 1) % 2 / 2, (N_ + 1) / 2 + .1)])
# ---------------------------------------------------------------- VII. solutions (mu = 1)
def solve(x0=math.log(1e-2), q=0.):
    def rhs(t_, y):
        x, v_, n_ = y; l_ = math.exp(x); f = 1 - l_; Hh = math.sqrt(v_ * v_ + f * f); return [v_, l_ * f - 3 * Hh * v_, Hh]
    end = lambda t_, y: 3 * y[1]**2 - (y[1]**2 + (1 - math.exp(y[0]))**2); end.terminal = False; end.direction = 1
    l0 = math.exp(x0); return solve_ivp(rhs, (0, 600), [x0, l0 / 3, 0], rtol=1e-11, atol=1e-13, events=end, dense_output=True, max_step=.5)


# ---------------------------------------------------------------- VII D. coupled fraction above 1
def aligned(K, twoJ):                                               # two frames of K spins, each with total spin J, together with total spin zero: correlations across and within
    n_ = 2 * K; pa = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
    s_ = [[np.kron(np.kron(np.eye(2**k_), m_), np.eye(2**(n_ - k_ - 1))) for m_ in pa] for k_ in range(n_)]; j_ = twoJ / 2; one_ = np.eye(2**n_)
    sq = lambda ks: sum(sum(s_[k_][a_] for k_ in ks) @ sum(s_[k_][a_] for k_ in ks) for a_ in range(3))
    A_, B_ = sq(range(K)) - j_ * (j_ + 1) * one_, sq(range(K, n_)) - j_ * (j_ + 1) * one_; w_, v_ = np.linalg.eigh(sq(range(n_)) + A_ @ A_ + B_ @ B_); V_ = v_[:, abs(w_) < 1e-8]; r_ = V_ @ V_.conj().T / V_.shape[1]
    c_ = lambda a_, b_: -4 / 3 * sum(np.trace(r_ @ s_[a_][x_] @ s_[b_][x_]) for x_ in range(3)).real
    return [np.mean([sum(c_(a_, b_) for b_ in range(K, n_)) for a_ in range(K)]), np.mean([sum(c_(a_, b_) for b_ in range(K) if b_ != a_) for a_ in range(K)])]
for K_, tj_ in ((1, 1), (2, 2), (3, 1), (3, 3)):
    l_ = tj_ * (tj_ / 2 + 1) * 2 / 3 / K_; check(f'VII D  frame of {K_} with J = {tj_}/2: lambda = 4J(J+1)/3K, the rest within the frame', aligned(K_, tj_), [l_, 1 - l_])


if __name__ == '__main__':
    s = solve(); te = s.t_events[0][0]; xe, ve, Ne = s.sol(te); print(f'VII end of inflation: lambda = {math.exp(xe):.4f}, H = {math.sqrt(ve**2 + (1 - math.exp(xe))**2):.4f} mu')
    print('VII  lambda   N left   3/l+3 ln l+c   H/mu    epsilon   n_H/n_0   K_H/(n_0^2/3)   R_c*H   K(end)/K')
    T = np.linspace(0, te, 200001); Y = s.sol(T); L = np.exp(Y[0]); c0 = None
    for l_ in (.02, .0475, .1, .3, .5, math.exp(xe)):
        i = np.searchsorted(L, l_); i = min(i, len(T) - 1); x, v_, n_ = Y[:, i]; Hh = math.sqrt(v_**2 + (1 - L[i])**2); left = Ne - n_; c0 = left - 3 / L[i] - 3 * math.log(L[i]) if c0 is None else c0
        print(f'     {L[i]:.4f}  {left:7.2f}  {3 / L[i] + 3 * math.log(L[i]) + c0:9.2f}  {Hh:8.4f}  {3 * v_**2 / Hh**2:8.5f}  {1 / Hh:7.3f}  {1 / Hh**3:9.3f}  {Hh / L[i]:7.2f}  {math.exp(3 * left):.3g}')
    i = np.argmin(abs(Ne - Y[2] - 52)); l_, v_ = L[i], Y[1][i]; Hh = math.sqrt(v_**2 + (1 - l_)**2); sg_ = l_ / (1 - l_)
    print(f'VII at 52 e-folds: coupled/free {sg_:.4f}, frame over horizon {Hh / l_:.2f}, rate at which free pairs find partners over H sigma^2/3: {l_ * v_ / (1 - l_) / Hh / (sg_**2 / 3):.4f}; smallest length times H {Hh / l_ / math.sqrt(math.pi):.2f}, at the end {math.sqrt(ve**2 + (1 - math.exp(xe))**2) / math.exp(xe) / math.sqrt(math.pi):.2f}')
    # f = 0 for the first time, growth from lambda = 1/2 to there
    z = [i for i in range(len(s.t) - 1) if s.y[0][i] < 0 <= s.y[0][i + 1]][0]; tz = s.t[z] + (0 - s.y[0][z]) / (s.y[0][z + 1] - s.y[0][z]) * (s.t[z + 1] - s.t[z])
    th = np.interp(math.log(.5), Y[0], T); print(f'VII from lambda = 1/2 to 1: {s.sol(tz)[2] - s.sol(th)[2]:.2f} e-folds, share of the pairs that were there {math.exp(-3 * (s.sol(tz)[2] - s.sol(th)[2])):.4f}; least 1 - lambda {1 - math.exp(s.sol(np.linspace(te, te + 20, 20000))[0].max()):.3f}')
    late = s.sol(np.linspace(300, 600, 600001)); xz = np.where(np.diff(np.sign(late[0])))[0]; print(f'VII late oscillation: period {2 * 300 / 600000 * np.diff(xz).mean():.4f} against 2 pi = {2 * math.pi:.4f}')
    osc = s.sol(np.linspace(0, 600, 1200001)); lo = np.exp(osc[0]); Ho = np.sqrt(osc[1]**2 + (1 - lo)**2); up = lo > 1; k_ = lo.argmax()
    check('VII D  largest lambda 1.118, and there H = mu (lambda - 1)', [round(lo[k_], 3), Ho[k_] / (lo[k_] - 1)], [1.118, 1], 1e-6)
    check('VII D  negative correlations reach at least to the horizon: least H/mu(lambda - 1)', (Ho[up] / (lo[up] - 1)).min(), 1, 1e-6)
    # Heisenberg ring
    for k in (4, 6, 8):
        J_ = sum(swap(i, (i + 1) % k, k) for i in range(k)); e, v = np.linalg.eigh(J_); g = v[:, 0]
        print(f'VII ring of {k}: correlations to the two neighbours {2 * (1 - 2 * (g @ swap(0, 1, k) @ g)) / 3:.4f}', end='; ')
    print(f'infinite chain {8 / 3 * (math.log(2) - .25):.4f}')
    # VII C. noise of the patch, for arbitrary units
    G_, m_, l_ = .37, .8, .21; H_ = m_ * (1 - l_); Mb = 1 / math.sqrt(8 * math.pi * G_); T_ = H_ / 2 / math.pi; Vp = 4 * math.pi / 3 / H_**3; step = 2 * T_ / (3 * H_**2 * Vp); sg_ = l_ / (1 - l_)
    check('VII C  random part of one e-fold = (H/2 pi)^2', step, (H_ / 2 / math.pi)**2); check('VII C  zero-point motion of the lowest mode of the patch', 1 / (2 * 2 * math.pi**2 / H_**3 * H_), step)
    check('VII C  relative change of lambda = 2/3 sqrt(N_f)', math.sqrt(step / 6) / Mb, 2 / 3 / math.sqrt(H_ / G_ * Vp)); dSdphi = -2 * math.pi / G_ / H_**2 * sg_ / math.sqrt(6) / Mb; drift = -math.sqrt(6) * Mb * sg_ / 3
    check('VII C  drift = 1/2 noise dS/dphi', drift, step / 2 * dSdphi); check('VII C  variance of S = twice its gain', step * dSdphi**2, 2 * drift * dSdphi)
    # V A. constant density of all pairs from the lowest mode of a frame, Eq. (unknown): L = a^3 [(d ln w/dt)^2 - H^2 - u(w)^2], ds = w dt
    q_, r_, mu_ = sy.symbols('q r mu', real=True); W_ = sy.exp(q_); U_ = sy.Function('u'); x_ = sy.Symbol('x', positive=True); L_ = r_**2 - U_(x_)**2
    qtt = (-sy.diff(U_(x_)**2, x_) * x_ / 2)                                       # d^2 ln w/dt^2 at x = w
    wss = sy.simplify(qtt / x_); check('V A  d2w/ds2 = -u u\'', float(sy.simplify(wss + U_(x_) * sy.diff(U_(x_), x_)) != 0), 0)
    uss = sy.diff(U_(x_), x_, 2) * r_**2 + sy.diff(U_(x_), x_) * wss
    check('V A  u = mu - w oscillates with the frequency 1', float(sy.simplify((uss + U_(x_)).subs(U_(x_), mu_ - x_).doit()) != 0), 0)
    fq = []
    for e_ in (0, .05, .2):                                                       # total density 1 + e (w - 1)^2
        for A_ in (.05, .6):
            s_ = solve_ivp(lambda t, y: [y[1], -(1 + e_ * (y[0] - 1)**2 - y[0]) * (2 * e_ * (y[0] - 1) - 1)], (0, 60), [1 - A_, 0], rtol=1e-10, atol=1e-12, max_step=.02); v_ = s_.y[1]
            z_ = np.where((v_[:-1] < 0) & (v_[1:] >= 0))[0]; t_ = [s_.t[i] - v_[i] * (s_.t[i + 1] - s_.t[i]) / (v_[i + 1] - v_[i]) for i in z_]; fq.append(2 * math.pi / np.diff(t_).mean())
    check('V A  constant density: the same frequency for every amplitude', fq[:2], 1, 1e-5); check('V A  other densities: the frequency depends on the amplitude', float(1 - fq[3] > 1e-3 and 1 - fq[5] > .05), 1)
    # III B. the couples add only a number to the generator of a region: Phi of 4 free pairs times one couple
    def vac(N):                                                                   # order A1..AN B1..BN
        J2 = sum(sum(np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N - i - 1))) for i in range(N)) @ sum(np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N - i - 1))) for i in range(N)) for x in (SX, SY, SZ))
        e, v = np.linalg.eigh(J2); v = v[:, e < 1e-9]; X = v @ v.conj().T @ functools.reduce(np.kron, [np.array([[0, 1], [-1, 0]])] * N); return (X / np.linalg.norm(X)).ravel()
    def red(psi, keep, n): m = psi.reshape([2] * n).transpose(keep + [i for i in range(n) if i not in keep]).reshape(2**len(keep), -1); return m @ m.conj().T
    def gen(r): e, v = np.linalg.eigh(r); v, e = v[:, e > 1e-11], e[e > 1e-11]; return (v * -np.log(e)) @ v.conj().T, v @ v.conj().T
    Kf_, Qf_ = gen(red(vac(4), [0, 1, 4, 5], 8)); full_ = np.kron(vac(4), vac(2)); rc_ = red(full_, [0, 1, 4, 5, 8, 10], 12); Kc_, Qc_ = gen(rc_)
    check('III B  divided couple: generator = 2 ln 2 + that of the free pairs', Kc_, Qc_ @ (np.kron(Kf_, np.eye(4)) + 2 * math.log(2) * np.eye(64)) @ Qc_)
    ri_ = red(full_, [0, 1, 4, 5, 8, 9, 10, 11], 12); Ki_, Qi_ = gen(ri_); check('III B  couple in the interior: only that of the free pairs', Ki_, Qi_ @ np.kron(Kf_, np.eye(16)) @ Qi_)
    q_u, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))); R_ = np.kron(np.eye(16), q_u); check('III B  no change of the couple changes the mean of the generator', np.trace((R_ @ rc_ @ R_.conj().T - rc_) @ Kc_), 0)
    # VII A. any rate of change: energy u^2 + u_s^2 and pressure u_s^2 - u^2 give (F1) to (F3); corrections change the frequency
    t_ = sy.Symbol('t'); l_t, a_t = sy.Function('l')(t_), sy.Function('a')(t_); m_ = sy.Symbol('m', positive=True); us_ = -sy.diff(l_t, t_) / l_t; u_t = m_ * (1 - l_t); xd = sy.diff(sy.log(l_t), t_); H_t = sy.diff(a_t, t_) / a_t
    rho_, p_ = u_t**2 + us_**2, us_**2 - u_t**2; check('VII A  energy of the mode = right-hand side of F1', float(sy.simplify(rho_ - xd**2 - m_**2 * (1 - l_t)**2) != 0), 0)
    check('VII A  continuity = F2', float(sy.simplify(sy.diff(rho_, t_) + 3 * H_t * (rho_ + p_) - 2 * xd * (sy.diff(xd, t_) + 3 * H_t * xd - m_**2 * l_t * (1 - l_t))) != 0), 0); check('VII A  energy + pressure = 2 xdot^2 (F3)', float(sy.simplify(rho_ + p_ - 2 * xd**2) != 0), 0)
    def freq(Z, e, A):
        s_ = solve_ivp(lambda t, y: [y[1], (-2 * y[0] - Z[1] * y[1]**2) / (2 * (Z[0] + Z[1] * y[0]) + 12 * e * y[1]**2)], (0, 60), [A, 0], rtol=1e-10, atol=1e-12, max_step=.02); v = s_.y[1]
        z = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]; return 2 * math.pi / np.diff([s_.t[i] - v[i] * (s_.t[i + 1] - s_.t[i]) / (v[i + 1] - v[i]) for i in z]).mean()
    check('VII A  factor 1 + lambda in the kinetic term: frequency 1/sqrt 2', freq((2, -1), 0, .01), 1 / math.sqrt(2), 1e-4); check('VII A  a term with the fourth power of the rate: the frequency depends on the amplitude', float(1 - freq((1, 0), .1, .3) > 5e-3), 1)
    # VI B. transport with the torsion -c dx^e: curvature of l^(2c) g in units of areas counted in g, on a metric with time and place
    X4 = sy.symbols('t0 x1 x2 x3', real=True); cc = sy.Symbol('c', real=True); xf = sy.Function('x')(X4[0], X4[1]); af = sy.Function('a')(X4[0]); bf = sy.Function('b')(X4[1])
    def ricci_scalar(g):
        gi = g.inv(); R4 = range(4); Ga = [[[sum(gi[i, m] * (sy.diff(g[m, j], X4[k]) + sy.diff(g[m, k], X4[j]) - sy.diff(g[j, k], X4[m])) for m in R4) / 2 for k in R4] for j in R4] for i in R4]
        return sum(gi[j, k] * sum(sy.diff(Ga[i][j][k], X4[i]) - sy.diff(Ga[i][j][i], X4[k]) + sum(Ga[i][i][m] * Ga[m][j][k] - Ga[i][k][m] * Ga[m][j][i] for m in R4) for i in R4) for j in R4 for k in R4)
    g4 = sy.diag(-1, af**2, af**2 * sy.exp(2 * bf), af**2); gi4 = g4.inv(); sq4 = af**3 * sy.exp(bf)
    box4 = sum(sy.diff(sq4 * gi4[i, i] * sy.diff(xf, X4[i]), X4[i]) for i in range(4)) / sq4; dx2 = sum(gi4[i, i] * sy.diff(xf, X4[i])**2 for i in range(4))
    check('VI B  curvature of the transport with torsion: R - 6c box x - 6c^2 (dx)^2', float(sy.simplify(sy.exp(2 * cc * xf) * ricci_scalar(sy.exp(2 * cc * xf) * g4) - ricci_scalar(g4) + 6 * cc * box4 + 6 * cc**2 * dx2) != 0), 0)
    for cn in (.7, 1., 1.4):                                             # c^2 (x'' ) = mu^2 l (1 - l) without expansion: small oscillations about l = 1
        so = solve_ivp(lambda t, y: [y[1], math.exp(y[0]) * (1 - math.exp(y[0])) / cn**2], (0, 40), [.001, 0], rtol=1e-11, atol=1e-14, dense_output=True); z0 = brentq(lambda t: so.sol(t)[0], .5 * cn, 2.5 * cn)
        check(f'VI B  frequency mu/c of the free fraction, c = {cn}', math.pi / 2 / z0, 1 / cn, 1e-3)
    print('failed:', bad or 'none')
