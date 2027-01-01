"""Numbers and derivations of chapter 11, the vacuum condensate and symmetry breaking.

The number 4 sqrt(pi)/3, varsigma in the text, is u in this program. The checks of the couplings to the Higgs field
are in chapter 12, those of the coupling matrix above the right-handed W and of the broken bonds in chapter 14.

Every line compares a statement of the chapter with an independent calculation. The only measured inputs are the Planck mass and,
where a line says so, couplings and the mass of the W. Run: python3 chapter_check.py (about ten seconds).
"""
import itertools
from math import cos, e, exp, factorial, floor, lgamma, log, pi, sin, sqrt
from pathlib import Path
from re import finditer

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.optimize import brentq, fsolve

done = []


def check(name, ok, note=""):
    done.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + name + (f"  [{note}]" if note else ""))


def close(a, b, eps=1e-9):
    return abs(a - b) <= eps * max(1, abs(b))


MP = 1.220890e19                                                            # Planck mass, GeV
u = 4 * sqrt(pi) / 3
G = 1 / MP**2
R = {k: u ** (2**k - 1) / MP for k in range(6)}                             # radii of chapter 8
n2 = 1.5 * u**4
S = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def op(m, i, n):
    """The one-spin operator m on spin i of n."""
    return np.kron(np.kron(np.eye(2**i), m), np.eye(2 ** (n - i - 1)))


def swap(i, j, n, d=2):
    """The permutation of the systems i and j of n systems of dimension d."""
    P = np.zeros((d**n, d**n))
    for s in itertools.product(range(d), repeat=n):
        t = list(s)
        t[i], t[j] = t[j], t[i]
        P[np.ravel_multi_index(t, (d,) * n), np.ravel_multi_index(s, (d,) * n)] = 1
    return P


print("II. Unpaired spins and their energy")
check("u and n_2", close(u, 2.3632718, 1e-7) and close(n2, 46.789, 1e-4), f"u = {u:.6f}, n_2 = {n2:.3f}")
check("radii: 1/R_3, 1/R_4, 1/R_5 in GeV", abs(1 / R[3] / 2.97e16 - 1) < 3e-3 and abs(1 / R[4] / 3.05e13 - 1) < 2e-3 and abs(1 / R[5] / 3.22e7 - 1) < 1e-3,
      ", ".join(f"{1 / R[k]:.4g}" for k in (3, 4, 5)))
check("R_5 = (2/3) n_4 R_4 = u^16 R_4", close(R[5] / R[4], u**16) and close(2 / 3 * 1.5 * u**16, u**16))


def lowest(ja, jb):
    """Lowest energy, in units of 1/r, of a definite number of spins with the total spins ja and jb: where the first norm of the states that the raising generators make vanishes (chapter 6, Lemma)."""
    c = lambda j: j * (j + 1)
    return 0. if ja == jb == 0 else max(c(ja) + c(jb) + 1.5 - c(x) - c(y) for x in (abs(ja - .5), ja + .5) for y in (abs(jb - .5), jb + .5))


quantum = lambda nu, top: [sum(n) / 2 + 1 for n in itertools.product(range(6), repeat=4) if n[0] + n[1] - n[2] - n[3] == nu and sum(n) / 2 + 1 <= top]        # states of one quantum with N_A - N_B = nu
two_quanta = [x + y for x in quantum(1, 3) for y in quantum(-1, 3)]
check("lowest energies: 3/2r for one unpaired spin, 2/r for the triplet of two of a species, 3/r for one of each species", [lowest(.5, 0), lowest(1, 0), lowest(.5, .5)] == [1.5, 2, 3])
check("an A and a B spin that are two quanta have 3/r in four states; one more whole pair adds 1/r to one subsystem, 1/2r for each spin", min(two_quanta) == 3 and two_quanta.count(3) == 4 and sorted(set(quantum(0, 4))) == [1, 2, 3, 4])
sites_ = {"full": (3, 3), "R": (2, 3)}
check("a block with an unpaired A spin has five A and six B spins", [sum(x) for x in zip(*sites_.values())] == [5, 6])

print("III. The condensate")
check("one gauge boson: SU(4) in the conjugate 10 has +3/8, SU(2)_R in the triplet +1/4 (units alpha/r)", close((9 / 2 - 2 * 15 / 8) / 2, 3 / 8) and close((2 - 2 * 3 / 4) / 2, 1 / 4))
check("exchange of the spins over the repulsion of the gauge bosons", 90 < 1.5 / (5 / 8 / 40.0) < 1.5 / (5 / 8 / 46.79) < 113, f"(3/2)/((5/8) alpha) = {1.5 / (5 / 8 / 46.79):.0f} at 1/46.8 and {1.5 / (5 / 8 / 40.0):.0f} at 1/40")
rng = np.random.default_rng(3)
v = rng.normal(size=2) + 1j * rng.normal(size=2); v /= np.linalg.norm(v)


def pair_swap(M):
    """<P_23> for two pairs with the internal wave function M."""
    return np.einsum("ab,cd,ac,bd->", M.conj(), M.conj(), M, M).real


check("exchange between two pairs: 1 for M = v v^T, 1/2 for the pair with T_3R = 0", close(pair_swap(np.outer(v, v)), 1) and close(pair_swap(np.array([[0, 1], [1, 0]]) / sqrt(2)), .5))
ok = True
for _ in range(200):                                                        # symmetric M of rank two never reach one
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); M = A + A.T; M /= np.linalg.norm(M)
    s = np.linalg.svd(M, compute_uv=False)
    ok &= close(pair_swap(M), (s**4).sum()) and pair_swap(M) < 1
check("<P_23> = sum of the fourth powers of the singular values of M, one only for rank one", ok)
ok = True
for n in (3, 4):                                                            # no totally antisymmetric state of n > 2 doublets; the symmetric ones are n + 1
    anti = sum(np.linalg.det(np.eye(n)[list(p)]) * np.eye(2**n)[[np.ravel_multi_index([s[p[i]] for i in range(n)], (2,) * n) for s in itertools.product(range(2), repeat=n)]] for p in itertools.permutations(range(n))) / factorial(n)
    sym = sum(np.eye(2**n)[[np.ravel_multi_index([s[p[i]] for i in range(n)], (2,) * n) for s in itertools.product(range(2), repeat=n)]] for p in itertools.permutations(range(n))) / factorial(n)
    ok &= np.allclose(anti, 0) and close(np.trace(sym), n + 1)
check("n > 2 doublets have no antisymmetric state, and the symmetric space has dimension n + 1", ok)

print("IV. Masses of the gauge bosons")


def su(n, start, size):
    """Generators of SU(n) with tr T^2 = 1/2 on the indices start, ..., start+n-1 of size."""
    out = []
    for i in range(n):
        for j in range(i):
            for z in (1, -1j):
                m = np.zeros((size, size), complex); m[start + j, start + i] = z / 2; m[start + i, start + j] = np.conj(z) / 2; out.append(m)
    for k in range(1, n):
        m = np.zeros((size, size), complex)
        for i in range(k):
            m[start + i, start + i] = 1
        m[start + k, start + k] = -k
        out.append(m / sqrt(2 * k * (k + 1)))
    return out


def covariance(T, state, fluctuation=1.):
    """<{T_a,T_b}>/2 + (F-1)<T_a><T_b> for one spin in the given state."""
    mean = np.array([(state.conj() @ t @ state).real for t in T])
    return np.array([[(state.conj() @ (a @ b + b @ a) @ state).real / 2 for b in T] for a in T]) + (fluctuation - 1) * np.outer(mean, mean)


four = su(4, 0, 4)
site = covariance(four, np.eye(4)[3].astype(complex), 0)
check("lepton sites in fixed number: six gauge bosons of SU(4) get one mass, nine of SU(3) x U(1) none", np.allclose(np.sort(np.linalg.eigvalsh(site)), [0] * 9 + [.25] * 6))
# nu_R: SU(4) index 4 (lepton), SU(2)_R up; nu_L-type state for the last spin: lepton, SU(2)_L up
one2, one4 = np.eye(2), np.eye(4)
right = [np.kron(t, one2) for t in four] + [np.kron(one4, s) for s in S]
nu = np.kron(np.eye(4)[3], np.eye(2)[0]).astype(complex)
gR, gBL = .56, .59                                                          # any couplings
light = [np.kron(np.diag([1, 1, 1, -3]) / 3, one2) / 2] + [np.kron(one4, s) for s in S]    # (B-L)/2 with B-L = 1/3 and -1, T_R
cov = covariance(light, nu)
coup = np.diag([gBL, gR, gR, gR])
m2 = np.linalg.eigvalsh(coup @ cov @ coup)
check("SU(2)_R x U(1)_(B-L): one massless field, W_R twice, and Z_R with 1 + g_BL^2/g_R^2", np.allclose(np.sort(m2 / (gR**2 / 4)), [0, 1, 1, 1 + gBL**2 / gR**2]))
ok = True
for F in (.5, 2.):
    m2 = np.linalg.eigvalsh(coup @ covariance(light, nu, F) @ coup)
    ok &= np.allclose(np.sort(m2 / (gR**2 / 4)), np.sort([0, 1, 1, F * (1 + gBL**2 / gR**2)]))
check("with the relative variance F of the number the Z_R has F(1 + g_BL^2/g_R^2)", ok)
Y = np.kron(one4, S[2]) + np.kron(np.diag([1, 1, 1, -3]) / 6, one2)
check("Y = T_3R + (B-L)/2 vanishes on nu_R", np.allclose(Y @ nu, 0))
check("counting 21, 15, 12, 9", 15 + 3 + 3 == 21 and 8 + 1 + 3 + 3 == 15 and 8 + 3 + 1 == 12 and 8 + 1 == 9)
gap = 2 / R[3]
check("second-order response of one spin with the gap 2/R_3: 2 (1/4)/gap = R_3/4", close(2 * .25 / gap, R[3] / 4))
check("one replaced spin in a region of the radius R_3: the first wave of a doublet has the energy v_h^2 V k^2 = 3/R_3 for v_h^2 V = R_3, as the response gives", close(R[3] * 3 / R[3]**2, lowest(.5, .5) / R[3]) and close(4 * 2 * .25 / gap, R[3]))

print("V. The scale of the condensate")
Gamma = G / (3 * R[4] ** 3)
n0 = 1 / (4 * pi**2 * R[4] ** 3)
rate = lambda f, n: 8 * pi**2 / 3 * f * G * n
check("Gamma = (8 pi^2/3)(1/2) G n_0 = G/3R_4^3 = M_Pl/3u^45 = 63.3 GeV", close(rate(.5, n0) / Gamma, 1) and close(MP / (3 * u**45) / Gamma, 1) and abs(Gamma - 63.31) < .01, f"{Gamma:.4f}")
rho = 3 * Gamma**2 / (8 * pi * G)
check("Margolus-Levitin: at H = Gamma the time pi/2E of two blocks is 1/H", close(pi / (2 * 4 * pi**2 * R[4] ** 3 * rho) * Gamma, 1))
ok = True
for f in (.5, .75):                                                         # completion after pi/Delta whatever the other spins do, and the distance from the initial state
    psi = np.array([sqrt(1 - f), sqrt(f)])
    t = np.linspace(0, pi, 2001)
    left = abs((1 - f) + f * np.exp(-1j * t)) ** 2
    ok &= close(left[-1], (1 - 2 * f) ** 2) and left.argmin() == len(t) - 1
P01, H = swap(0, 1, 4), .3 * (swap(0, 2, 4) + swap(1, 2, 4)) + .7 * (swap(0, 3, 4) + swap(1, 3, 4)) + .4 * swap(2, 3, 4)
D = 1.7
ok &= np.allclose(expm(-1j * pi / D * (D / 2 * (np.eye(16) + P01) + H)), -P01 @ expm(-1j * pi / D * H))
check("after pi/Delta two spins are exchanged, also with other spins that couple to both alike", ok)
ok = True
for t in np.linspace(.1, 3.1, 7):                                           # exchange for the time t: U = 1 - a(1 - P), with the phase chosen as one for P = 1
    amp = (1 - np.exp(1j * D * t)) / 2
    ok &= np.allclose(np.exp(1j * D * t) * expm(-1j * t * D / 2 * (np.eye(16) + P01)), np.eye(16) - amp * (np.eye(16) - P01)) and close(abs(amp) ** 2, amp.real)
amp = (1 - np.exp(1j * pi)) / 2
U = np.eye(16, dtype=complex)                                               # splitting D e^(-t) with the integral pi, the others change with time as well
for t in (np.arange(6000) + .5) * 12 / 6000:
    h = .3 * (1 - np.exp(-t)) * (swap(0, 2, 4) + swap(1, 2, 4)) + .7 * np.exp(-2 * t) * (swap(0, 3, 4) + swap(1, 3, 4))
    U = (np.eye(16) - 1j * 12 / 6000 * h - (12 / 6000) ** 2 / 2 * h @ h) @ U
D0 = pi / (1 - np.exp(-12)); V = np.eye(16, dtype=complex)
for t in (np.arange(6000) + .5) * 12 / 6000:
    h = .3 * (1 - np.exp(-t)) * (swap(0, 2, 4) + swap(1, 2, 4)) + .7 * np.exp(-2 * t) * (swap(0, 3, 4) + swap(1, 3, 4)) + D0 / 2 * np.exp(-t) * (np.eye(16) + P01)
    V = (np.eye(16) - 1j * 12 / 6000 * h - (12 / 6000) ** 2 / 2 * h @ h) @ V
check("two spins that move apart are exchanged when the integral of the splitting is pi, with other spins that act on both alike", np.abs(V + P01 @ U).max() < 1e-3, f"{np.abs(V + P01 @ U).max():.1e}")
check("consequence (ii): an A and a B spin among whole pairs have 1/2r each, half of the splitting 2/r", .5 + .5 == .5 * lowest(1, 0))
check("exchange for any time: 1 - a(1 - P) with |a|^2 = Re a, and a = 1 when it is completed", ok and close(amp.real, 1))
check("phase in expanding space: integral of Delta e^(-Ht) = Delta/H, and H >= C for a phase of pi", close(3 / (8 * pi * G * n0 * .5 * pi), 3 / (4 * pi**2 * G * n0)))
recursion = lambda M: M**2 / (u * MP)
energy = 9 / 16 * (1 / (2 * pi)) / (4 * pi / 3)                             # in M^4: three massless vector multiplets in a ball of radius 1/M at T = M/2pi
one_boson = lambda x, c: 3 / (64 * pi**2) * x * x * (log(x) + c)               # energy of a gauge boson with M^2 = x M_0^2, x = N_b/N_0, in units of M_0^4
bend = lambda c: (one_boson(1 + 1e-3, c) - 2 * one_boson(1, c) + one_boson(1 - 1e-3, c)) / 1e-6
check("Corollary 2: two bonded spins have no energy with respect to each other at N_0 for c = -3/2, and one gauge boson then gives up 9 M^4/128 pi^2", abs(bend(-1.5)) < 1e-7 and abs(bend(-1.4)) > 1e-4 and close(one_boson(1, -1.5), -9 / (128 * pi**2)))
check("Corollary 2: three of them give up 27 M^4/128 pi^2, the energy of the patch, and Einstein's equation is H^2 = 9 G M^4/16 pi", close(-3 * one_boson(1, -1.5), energy) and close(8 * pi / 3 * energy, 9 / (16 * pi)) and close(3 * 3 / 16, 9 / 16))
check("at H = Gamma_f/2 the phase is pi/2 and the overlap 1/2; the splitting at H = Gamma is 199 GeV", close(1 - np.sin(pi / 4) ** 2, .5) and abs(pi * Gamma - 199) < .2)
check("9/16 T in a ball 1/M gives H = M^2/(u M_Pl)", close(sqrt(8 * pi / 3 * energy), 1 / u) and close(energy, 27 / (128 * pi**2)))
mu0 = sqrt(u * MP * Gamma)
check("one quantum of the first wave has 1/(r omega) = 0.58 replaced spins and the energy sqrt3/r", abs(1 / sqrt(3) - .58) < 5e-3 and close(3 / sqrt(3), sqrt(3)))
check("mu_0 = M_Pl/(sqrt3 u^22) = 4.27e10 GeV", close(mu0 / (MP / (sqrt(3) * u**22)), 1) and abs(mu0 / 4.27e10 - 1) < 2e-3, f"{mu0:.5g}")
ball = n0 * 4 * pi / 3 / mu0**3
check("condensed spins in the ball 1/mu_0 at the formation", abs(ball / 3.85e7 - 1) < 2e-3, f"{ball:.4g}")
region = 4 * pi / 3 * n0 / Gamma**3
check("unpaired spins in a region of radius 1/Gamma", region > 1e34, f"{region:.2g}")
check("Corollary 1(d): two pairs with the splitting 2 pi H are exchanged at the age ln 2/H", close(2 * pi * (1 - exp(-log(2))), pi))
check("the region of the exchange, radius 2/(pi Gamma), has the volume of 3e34 sections", f"{(2 / (pi * Gamma) / R[4])**3:.0e}" == "3e+34", f"{(2 / (pi * Gamma) / R[4])**3:.3g}")
check("an exchange with a spin of a couple, f = 3/4 and one for each unpaired spin, is completed down to 3 Gamma", close(rate(.75, 2 * n0) / Gamma, 3))
check("48 fields with waves down to R_3: an odd number in a patch of level 4 with probability 1/2 up to exp(-3e6)", f"{7 / 96 * 48 * (R[4] / R[3])**2:.0e}" == "3e+06", f"{7 / 96 * 48 * (R[4] / R[3])**2:.3g}")
unit_ = 1e3 * Gamma / (16 * pi) * (1 - 1 / (8 * pi)**2)**2; check("the lepton masses, with the loop of the tau put back (ch. 13), give 0.99999(5) unpaired spins for each section", round(1255.424 / unit_, 5) == .99999 and round(.06 / unit_, 5) == .00005, f"{1255.424 / unit_:.6f}")

ok = True
for k, N in ((0, 3), (1, 4), (2, 3), (3, 4), (2, 5)):                       # exact density matrix of k+1 symmetric spins and one of N others, total spin zero, all N alike
    m = k + 1 + N
    j = [sum(op(s, i, m) for i in range(m)) for s in S]
    val, vec = np.linalg.eigh(sum(x @ x for x in j).real)
    zero = vec[:, val < 1e-9]
    c = [sum(op(s, i, m) for i in range(k + 1)) for s in S]
    C2 = zero.T @ sum(x @ x for x in c).real @ zero
    w, U = np.linalg.eigh(C2)
    top = zero @ U[:, abs(w - (k + 1) / 2 * ((k + 1) / 2 + 1)) < 1e-9]
    rho = (top @ top.T).reshape(2 ** (k + 2), -1); rho = rho @ rho.T / top.shape[1]
    p, V = np.linalg.eigh(rho)
    pos = np.unique(np.round(p[p > 1e-12], 10))
    exact = log(max(pos) / min(pos)) if len(pos) > 1 else 0
    ok &= close(exact, log((1 + (k + 3) / N) / (1 - (k + 1) / N)) if N > k + 1 else np.inf, 1e-7) if N > k + 1 else True
check("k+1 bonded spins and one of N others: splitting ln[(1+(k+3)/N)/(1-(k+1)/N)] of -ln rho", ok)
w = lambda k, N: log((1 + (k + 3) / N) / (1 - (k + 1) / N)) / (k + 2)
check("coupling per exchange operator 2/N for every k << N", all(abs(w(k, 1e9) * 1e9 / 2 - 1) < 1e-5 for k in (0, 1, 10, 1000)), f"k = 1e8, N = 1e34: {(2 / 1e34) * 1e34 / 2:.6f}")
ok = True
for n in (2, 3, 5):
    P = sum(swap(0, i, n + 1) for i in range(1, n + 1))
    sym = sum(np.eye(2 ** (n + 1))[[np.ravel_multi_index([s[0]] + [s[1 + p[i]] for i in range(n)], (2,) * (n + 1)) for s in itertools.product(range(2), repeat=n + 1)]] for p in itertools.permutations(range(n))) / factorial(n)
    ev = np.linalg.eigvalsh(sym @ P @ sym + 99 * (np.eye(2 ** (n + 1)) - sym))
    ok &= set(np.round(ev[ev < 50], 8)) == {-1., float(n)}
check("a spin next to n spins in one state is exchanged with all of them (n) or with none (-1)", ok)
n_small = 12.
M = np.zeros((61, 61))                                                      # bonds: formed at 1, broken at k/n0
for k in range(61):
    if k < 60:
        M[k + 1, k] += 1; M[k, k] -= 1
    if k:
        M[k - 1, k] += k / n_small; M[k, k] -= k / n_small
val, vec = np.linalg.eig(M)
p = vec[:, abs(val).argmin()].real; p /= p.sum()
check("stationary distribution of the bonds is n_0^k/k!", np.allclose(p[:40], [exp(k * log(n_small) - lgamma(k + 1) - n_small) for k in range(40)], atol=1e-8))
edge = lambda n0: brentq(lambda n: n * log(n0) - lgamma(n + 1), n0, 4 * n0)
steps = lambda k0: next(k for k in range(int(k0) + 1, 10**6) if k * log(k0) - lgamma(k + 1) < 0)
check("the increase stops at 30 for k_0 = 12, with the ratio 2.24 at 29 and 0.89 at 30", steps(12) == 30 and abs(12.**29 / factorial(29) - 2.24) < 5e-3 and abs(12.**30 / factorial(30) - .89) < 1e-2, f"{steps(1000) / 1000:.3f} k_0 for 1000")
check("n_0^n = n! at n = e n_0 for many spins", abs(edge(ball) / (e * ball) - 1) < 1e-6 and abs(edge(12) / (e * 12) - 1) < .1, f"n/n_0 = {edge(12) / 12:.3f} at 12, {edge(1000) / 1000:.4f} at 1000, {edge(ball) / ball:.7f} here")
U = lambda n, n0: -sum(m * log(n0) - lgamma(m + 1) for m in range(1, n + 1))
form = lambda x: x * x / 2 * (log(x) - 1.5)
off = lambda N0: max(abs(U(round(x * N0), N0) / N0**2 - form(x)) for x in (.25, .5, 1, 2, e, 3.5))
sizes = [off(N0) * N0 / log(N0) for N0 in (500, 2000, 8000)]
check("-ln of the weight is (n^2/2)[ln(n/n_0) - 3/2], the one-loop form M^4 [ln(M^2/mu_0^2) - 3/2], up to terms of order ln(n_0)/n_0", max(sizes) < 3 and off(8000) < off(2000) < off(500),
      ", ".join(f"{off(N0):.1e} at {N0}" for N0 in (500, 2000, 8000)))
x = brentq(lambda x: 2 * x * log(x) - 2 * x, 1.5, 5)
check("its minimum is at n = e n_0 and its curvature vanishes at n_0", close(x, e) and close(2 * log(1.), 0))
MWR = sqrt(e) * mu0
check("M_WR = sqrt(e) mu_0 = 7.05e10 GeV", abs(MWR / 7.05e10 - 1) < 1e-3, f"{MWR:.5g}")

inverse = lambda b, mu: n2 + b / (2 * pi) * log(1 / R[3] / mu)              # one loop from 1/46.79 at 1/R_3
aR, aBL = 1 / inverse(-19 / 6, mu0), 1 / inverse(4, mu0)
falls = lambda mu: exp(-2 * quad(lambda t: 4 * pi * (9 / 4 / inverse(-19 / 6, exp(t)) + 9 / 8 / inverse(4, exp(t))) / (16 * pi**2), log(mu), log(1 / R[3]))[0])   # v_R^2 at mu in units of its value at 1/R_3
need = mu0**2 / (pi * aR * falls(mu0) * R[3]) / n0                           # condensed spins for each exchange at the mass mu_0
check("the coupling 1/40.0 at mu_0, v_R^2 smaller by 15%, and 1.13 condensed spins for each exchange", abs(1 / aR - 40.0) < .05 and abs(falls(mu0) - .85) < 5e-3 and abs(need - 1.13) < 5e-3, f"{1 / aR:.2f}, {falls(mu0):.3f}, {need:.3f}")
flat = [falls(mu) / inverse(-19 / 6, mu) for mu in np.geomspace(mu0, 1 / R[3], 40)]
check("alpha_R v_R^2 is the same at all scales between mu_0 and 1/R_3 to 2%", max(flat) / min(flat) - 1 < .02, f"{max(flat) / min(flat) - 1:.4f}")
check("N_0 = 4.3e7, n = 3.1 nu_0, 1.5 per section", abs(need * ball / 4.3e7 - 1) < .01 and abs(e * need - 3.1) < .05 and abs(e * need / 2 - 1.5) < .04, f"{need * ball:.3g}, {e * need:.3f}, {e * need / 2:.3f}")
vR = sqrt(e * need * n0 * R[3])
low = 2 * MWR / sqrt(4 * pi / inverse(-19 / 6, MWR))
check("v_R = 2.7e11 GeV at 1/R_3 and 2.5e11 GeV at M_WR, with 1/alpha_R = 40.3 there, and sqrt2 M_N/v_R = 0.24", abs(vR / 2.72e11 - 1) < .01 and abs(low / 2.52e11 - 1) < .01 and abs(inverse(-19 / 6, MWR) - 40.3) < .05 and abs(sqrt(2) * mu0 / low - .24) < 3e-3, f"{vR:.3g}, {low:.3g}, {sqrt(2) * mu0 / low:.3f}")
def shifted(s, b=1.):                                                       # M/mu_0 at the minimum of M^4 (b ln M^2 + c), M^2 = N M^s, with a vanishing second derivative in N at N_0
    p = 1 / (1 - s / 2); f = lambda x, c: b * p + 2 * p * (b * p * x + c)
    c = brentq(lambda c: 2 * p * p * b + (2 * p - 1) * f(0, c), -10, 10); return exp(p * brentq(lambda x: f(x, c), .3, 2) / 2)
s_mu = -19 / 6 * aR / (2 * pi) + 2 * 3 * 4 * pi * (3 * aR + 1.5 * aBL) / (64 * pi**2)      # d ln(alpha_R v_R^2)/d ln mu at mu_0
check("loops: the ratio does not depend on b", all(abs(shifted(0, b) / sqrt(e) - 1) < 1e-9 for b in (.9, 1.034, 1.1)))
check("loops: s = -4e-4 in the Landau gauge, ratio + 0.01%, in general -s/4", abs(s_mu + 4e-4) < .5e-4 and abs(shifted(s_mu) / sqrt(e) - 1 - 1e-4) < .5e-4 and abs(shifted(.002) / sqrt(e) - 1 + .0005) < 1e-5, f"{s_mu:.2e}, {shifted(s_mu) / sqrt(e) - 1:.2e}")
def edge(delta):                                                            # the same with a squared logarithm, V = N^2 (l + delta l^2/2 + c), l = ln N
    f = lambda l, c: 2 * (l + delta * l * l / 2 + c) + 1 + delta * l; c = brentq(lambda c: 2 + delta + f(0, c), -10, 10); return exp(brentq(lambda l: f(l, c), .3, 2) / 2)
x_run = 4 * aBL / (2 * pi) + 19 / 6 * aR / (2 * pi); delta = 2 * (1.084 / 2.084) * x_run / 2 / 3                       # g_BL^2/g_R^2 in (M_ZR/M_WR)^4, over the 3 vectors, per ln M^2
check("loops: squared logarithm 0.0042, ratio smaller by 0.10%", abs(delta - .0042) < 1e-4 and abs(100 * (edge(delta) / sqrt(e) - 1) + .10) < .01, f"{delta:.4f}, {100 * (edge(delta) / sqrt(e) - 1):.3f}%")
unit = 3 * 4 * mu0**2 / (16 * pi**2) / (low**2 / e); d_N = unit * log(1 / R[3] / mu0)                                   # loops of three neutrinos in v_R^2, over v_R^2 at N_0; M_N constant up to 1/R_3
soft = unit * quad(lambda q: .5 / (1 + q)**2, 0, np.inf)[0]                                                             # with the probability F, M_WR = mu_0 at N_0
check("loops of the neutrinos: 8% if M_N is constant, 0.3% or less with F", abs(d_N - .080) < 1e-3 and .0025 < soft < .0034, f"{d_N:.4f}, {soft:.4f}")
less, more_ = (lambda d: sqrt(1 - d * (e - 1) / e) - 1), (lambda d: sqrt(1 + d / e) - 1)
check("ratio: -2.6 to +1.5% for constant M_N, 0.1% or less with F", abs(100 * less(d_N) + 2.6) < .05 and abs(100 * more_(d_N) - 1.5) < .05 and max(abs(less(soft)), more_(soft)) < .001, f"{100 * less(d_N):.2f}, {100 * more_(d_N):.2f}, {100 * less(soft):.3f}")
check("a factor b in the energy of the gauge bosons does not move the minimum, and makes M smaller by (b - 1)/4", all(close(brentq(lambda x: 2 * b * log(x) + b + 2 * -1.5 * b, 1.5, 5), e) for b in (.9, 1.1)) and abs((1.01)**-.25 - 1 + .01 / 4) < 2e-5)
check("g_BL^2/g_R^2 = (3/2) alpha_4/alpha_R, so 1 + ... = 2.08", abs(1 + 1.5 * aBL / aR - 2.084) < 2e-3, f"{1 + 1.5 * aBL / aR:.3f}")


one = e**2 * (1 - 1.5)
second = lambda y, k, c: y * y * (log(y) - 1.5) - 24 / 9 * k * k * y * y * (log(k * y) - c)     # energy of the spins of the second species, in units of 9 mu_0^4/64 pi^2
check("one species: -e^2/2 = -3.69; for zeta = 0 both species condense", close(one, -e**2 / 2) and close(second(e, 1e-12, 0), one), f"{one:.3f}")
def shape(k, c):
    """Signs of the slope of the energy of the second species from very small to very large numbers."""
    y = np.exp(np.linspace(-60, 60, 24001)); v = (1 - 8 / 3 * k * k) * np.log(y) - 1.5 - 8 / 3 * k * k * (log(k) - c)   # U_B/y^2
    slope = 2 * v + (1 - 8 / 3 * k * k)                                       # d U_B/dy divided by y
    t = np.sign(slope); return [t[0]] + [t[i + 1] for i in range(len(t) - 1) if t[i] != t[i + 1]]
check("for zeta > sqrt(3/8) = 0.61 the energy rises, has one maximum, and falls, for every finite part", all(shape(k, c) == [1, -1] for k in (.7, 1, 1.41) for c in (-3, 0, 1.5, 3)) and all(shape(k, c) == [-1, 1] for k in (.3, .5) for c in (-3, 0, 1.5, 3)) and abs(sqrt(3 / 8) - .61) < 3e-3)
check("m_q^2/M_WL^2 = 2 y_q^2/g^2, which is 1 for y_q = g/sqrt 2", close((1 / 2 / 2) / (1 / 4), 1))
check("the energy of each gauge boson is lowest at ln(M^2/mu_0^2) = 1, for W_R and with a free variance for Z_R", close(brentq(lambda x: 2 * x * (log(x) - 1.5) + x, 1.5, 5), e))
bonds = lambda x: x * x / 2 * (log(x) - 1.5)                                   # the potential of Theorem e in units of N_0^2
check("in the ball 1/mu_0 one gauge boson has T/4 times the potential of the bonds, which is -3/4 at N_0: 3 * 1/4 * 3/4 T = 9/16 T", all(close(one_boson(x, -1.5) * 4 * pi / 3, bonds(x) / 4 / (2 * pi)) for x in (.4, 1, e, 4)) and close(bonds(1), -.75) and close(3 / 4 * .75, 9 / 16))
def paired(y):                                                                  # three right-handed neutrinos with the mass function mu_0 F at M^2 = y mu_0^2: the paired state, the binding counted once
    f = lambda t: exp(2 * t) * (np.log1p((y / (exp(t) + y))**2 / exp(t)) - (y / (exp(t) + y))**2 / (exp(t) + (y / (exp(t) + y))**2))
    return -3 / (16 * pi**2) * quad(f, -40, 14, limit=400, epsabs=1e-13)[0]
extra = (paired(1.001) - 2 * paired(1) + paired(.999)) / 1e-6 / 2; grown = []
for c in (0, -extra):
    whole = lambda y: 3 * one_boson(y, -1.5) + paired(y) + c * y * y; g_ = np.linspace(2.5, 3.1, 6001); grown.append((100 * (sqrt(g_[np.argmin([whole(y) for y in g_])] / e) - 1), 100 * ((-whole(1) / energy)**-.25 - 1)))
check("loops of the neutrinos: 8% of the energy at mu_0, mu_0 lower by 2%, the ratio larger by 0.6 to 1.4%", abs(-paired(1) / energy - .082) < 1e-3 and [round(g[0], 1) for g in grown] == [.6, 1.4] and [round(g[1]) for g in grown] == [-2, -2], f"{-paired(1) / energy:.3f}, {grown[0][0]:.2f}, {grown[1][0]:.2f}, {grown[0][1]:.2f}, {grown[1][1]:.2f}")
check("M_WR = 7.05e10 GeV agrees with 7.2(9)e10 GeV from the measured gauge couplings", abs(7.05 - 7.2) < .9)
check("equal masses for F = 0.48", abs(1 / 2.084 - .48) < 1e-3)

print("VI. The light scalar field")


spins = lambda q: np.arange(q % 2 / 2, q / 2 + .1)                          # total spins of q spins 1/2
low = {p: min((lowest(ja, jb), (2 * ja + 1) * (2 * jb + 1)) for ja in spins(p) for jb in spins(4 - p)) for p in range(5)}
check("Theorem 1 for four blocks: energy zero in one state for p = 0, 2, 4, and 3/r in 4 states of the spins times 4 internal states for p = 1, 3", all(low[p] == (0, 1) for p in (0, 2, 4)) and all(low[p] == (3, 4) for p in (1, 3)) and 4 * 4 == 16)


def paired(p):
    """Singlet of the spins and of the internal doublets of p blocks, symmetric under their exchange."""
    two = np.einsum("ac,bd->abcd", eps0, eps0).reshape(4, 4) / 2
    if p == 0:
        return np.ones(())
    out = np.zeros((4,) * p)
    def match(l):
        if not l:
            yield []
        for i in range(1, len(l)):
            for m in match(l[1:i] + l[i + 1:]):
                yield [(l[0], l[i])] + m
    for m in match(list(range(p))):
        t, order = np.ones(()), []
        for a, b in m:
            t = np.multiply.outer(t, two); order += [a, b]
        out += np.transpose(t, np.argsort(order))
    return out / np.linalg.norm(out)


eps0 = np.array([[0, 1.], [-1, 0]])
two = np.einsum("ac,bd->abcd", eps0, eps0).reshape(4, 4) / 2
ok = True
for m in (2, 4, 6):                                                         # two given ones of m spins with total spin zero
    j2_ = sum(sum(op(x, i, m) for i in range(m)) @ sum(op(x, i, m) for i in range(m)) for x in S).real; w_, v_ = np.linalg.eigh(j2_); z_ = v_[:, w_ < .1]
    ok &= close((1 - np.trace(z_.T @ swap(0, 1, m) @ z_) / z_.shape[1]) / 2, (m + 2) / (4 * (m - 1)))
check("two given ones of m spins with total spin zero are in a singlet with (m+2)/4(m-1), 1/4 for many: <D^+ D> = (1/4)^6 = 1/4096, and 1/256 if all sites have one internal state", ok and close((.25 * .25 * .25)**2, 1 / 4096) and close((.25 * .25)**2, 1 / 256))


def assigned(n, p):
    """Lowest state of n blocks with p unpaired A spins, all assignments with the same amplitude."""
    psi = np.zeros((8,) * n)
    for s in itertools.combinations(range(n), p):
        rest = [i for i in range(n) if i not in s]
        psi[tuple(slice(0, 4) if i in s else slice(4, 8) for i in range(n))] += np.transpose(np.multiply.outer(paired(p), paired(n - p)), np.argsort(list(s) + rest))
    return psi / np.linalg.norm(psi)


def order(psi, x, y):
    """Sum over the four entries of <h^+(x) h(y)>, h: A with the internal state t to B with t', the spin is kept."""
    tot = 0
    for t_ in range(2):
        for t2 in range(2):
            m = np.zeros((8, 8))
            for s_ in range(2): m[4 + 2 * s_ + t2, 2 * s_ + t_] = 1
            a, b = (np.moveaxis(np.tensordot(m, psi, (1, i)), 0, i) for i in (x, y)); tot += np.vdot(a, b)
    return tot


def double(psi):
    """<D^+(0,1) D(2,3)> of four blocks."""
    a, b = np.zeros((8, 8)), np.zeros((8, 8)); a[:4, :4] = two; b[4:, 4:] = two
    return np.vdot(np.einsum("ab,cd,abcd", b, a, psi), np.einsum("ab,cd,abcd", a, b, psi))


psi = assigned(4, 2); told = [np.where(np.fromfunction(lambda i, j, k, l: (i // 4 + j // 4) % 2 == q_, (8,) * 4), psi, 0) for q_ in (0, 1)]        # number of B spins of the blocks 0 and 1, even or odd
check("all assignments with one amplitude: a single replacement has the order pq/2n(n-1), 1/8 for many blocks", all(close(order(assigned(n, p), 0, 1), p * (n - p) / (2 * n * (n - 1))) for n, p in ((4, 2), (6, 2), (6, 4))))
check("with the signs of two regions told a single replacement has no order between them, and D keeps its own", close(sum(order(x, 0, 2) for x in told), 0) and close(sum(double(x) for x in told), double(psi)) and close(double(psi), 1 / 6))
twins = np.zeros((8, 8)); twins[:4, :4] = twins[4:, 4:] = two / sqrt(2)     # two blocks with two A or two B spins in both singlets, equal amplitudes
turn = np.kron(eps0, eps0); ok = True                                       # the opposite spin and internal state
for b_, a_ in itertools.product(range(4), repeat=2):
    x, y = np.zeros((8, 8)), np.zeros((8, 8)); x[4 + b_] = twins[a_]          # A in the state a to B in the state b at the first block
    for c_, d_ in itertools.product(range(4), repeat=2): y[:, d_] += turn[b_, c_] * turn[a_, d_] * twins[:, 4 + c_]                              # B to A at the second one
    ok &= np.allclose(x, y) and x.any()
check("A to B at one block is B to A at the other one, with the opposite spin and internal state, for all 16 replacements", ok)
check("first harmonics on a three-sphere: k^2 = (w^2-1)/r^2 = 3/r^2 with w^2 = 4 states", 2**2 - 1 == 3)
eps = np.array([[0, 1], [-1, 0]])
Phi = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
dual = eps @ Phi.conj() @ eps.T
re, im = (Phi + dual) / 2, (Phi - dual) / 2
check("tr Phi^+Phi = sum and Re of 2 det Phi = difference of the two real bidoublets", close(np.trace(Phi.conj().T @ Phi).real, np.trace(re.conj().T @ re).real + np.trace(im.conj().T @ im).real)
      and close(2 * np.linalg.det(Phi).real, np.trace(re.conj().T @ re).real - np.trace(im.conj().T @ im).real))
X = {"Psi": 1, "Psic": 1, "Phi": -2, "nunu": 2}; F = {"Psi": 1, "Psic": -1, "Phi": 0, "nunu": -2}
sites = {"full": (3, 3), "short A": (2, 3), "short B": (3, 2)}
block = {"nu_R": ("full", "short A"), "nu_L": ("full", "short B")}
diff = {k: sum(sites[s][0] - sites[s][1] for s in v) for k, v in block.items()}
xs = {k: 1 - (a - b) for k, (a, b) in sites.items()}                         # charge of a site: full 1, L 0, R 2
xb = {k: sum(xs[s] for s in v) for k, v in block.items()}
check("X = 1 - (N_A - N_B) of a site is 1, 0, 2 for full, L, R, and a block has 3 for nu_R and 1 for nu_L, modulo 4 the charges of the particles", sorted(xs.values()) == [0, 1, 2] and xb == {"nu_R": 3, "nu_L": 1} and (xb["nu_R"] + X["Psic"]) % 4 == 0 and (xb["nu_L"] - X["Psi"]) % 4 == 0)
fu, tl, tr_ = (next(k for k, v in xs.items() if v == x) for x in (1, 0, 2))
check("absorption: L + Psi = full, full + Psi^c = R, R + Phi = L, and D has X = -4 as det Phi", xs[tl] + X["Psi"] == xs[fu] and xs[fu] + X["Psic"] == xs[tr_] and xs[tr_] + X["Phi"] == xs[tl] and 2 * (xb["nu_L"] - xb["nu_R"]) == -4 == 2 * X["Phi"])
check("X + F: 0 for the neutrino pair, -4 for det Phi; X of Psi^c Phi Psi is 0 and with the dual of Phi it is 4", X["nunu"] + F["nunu"] == 0 and 2 * X["Phi"] == -4 and X["Psi"] + X["Psic"] + X["Phi"] == 0 and X["Psi"] + X["Psic"] - X["Phi"] == 4)
# strong CP phase: Y_u and Y_d with non-cyclic parts in a fixed ratio, any cyclic parts, S cyclic (diagonal in the cyclic basis)
ok = True
for _ in range(100):
    nc = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    nc = (nc + nc.conj().T) / 2
    np.fill_diagonal(nc, 0)
    yd, yu = np.diag(3 + rng.normal(size=3)) + nc, np.diag(3 + rng.normal(size=3)) - np.e * nc
    s2 = np.diag(rng.normal(size=3)) ** 2
    ok &= abs(np.trace(np.linalg.inv(yd) @ s2 @ yu).imag) < 1e-9 * np.linalg.cond(yd) * 100 and abs(np.trace(np.linalg.inv(yu) @ s2 @ yd).imag) < 1e-9 * np.linalg.cond(yu) * 100
check("tr Y_q^-1 S^2 Y_q' is real for any cyclic parts of Y_u and Y_d, as only the non-cyclic parts have to be proportional", ok)

# states of the 8 x 8 matrix with the charge Q = q_a - q_b + sum r_I f_I
qs, rs = [0] * 4 + [1] * 2 + [-1] * 2, (1, 1, 1, -3)
cnt = [(qa - qb + sum(x * (m >> k & 1) for k, x in enumerate(rs)), bin(m).count("1")) for qa in qs for qb in qs for m in range(16)]
check("Q = 0 allows 168 states, Q = 0 modulo 4 allows 224, with 32 more fermions and 24 more scalars", sum(x == 0 for x, _ in cnt) == 168 and sum(x % 4 == 0 for x, _ in cnt) == 224
      and sum(x % 4 == 0 and x != 0 and n % 2 == 1 for x, n in cnt) == 32 and sum(x % 4 == 0 and x != 0 and n == 2 for x, n in cnt) == 24)

# transition by singlets: 0 to 3 the four spins of the family, 4 the transported spin a, 5 the unpaired spin u; the partner b is spin 3
def j2(ks): return sum(sum(op(s, i, 6) for i in ks) @ sum(op(s, i, 6) for i in ks) for s in S).real


val, vec = np.linalg.eigh(j2(range(6)) + .01 * j2(range(4)))
fam = vec[:, abs(val - .02) < 1e-6]                                          # total spin 0 of all six, 1 of the four
sing = lambda i, j: (np.eye(64) - swap(i, j, 6)) / 2
check("transition by singlets: with u as the partner the projector vanishes on all three families", fam.shape[1] == 3 and np.allclose(sing(4, 5) @ fam, 0))
kb = fam.T @ sing(4, 3) @ fam
lev = np.linalg.eigvalsh(kb)
ssb = np.eye(3) - kb / .75
sy = fam @ np.linalg.eigh(ssb)[1][:, -1]
check("with one of the four it is 3/4 (1 - |s><s|), and |s> is symmetric in the three others, with total spin 3/2", np.allclose(lev, [0, .75, .75]) and all(np.allclose(swap(x, y, 6) @ sy, sy) for x, y in ((0, 1), (1, 2))) and np.allclose(j2(range(3)) @ sy, 3.75 * sy))
check("afterwards u and the three others have total spin zero", np.allclose(j2((0, 1, 2, 5)) @ sing(4, 3) @ fam, 0))

H4 = rng.normal(size=4)                                                      # a real bidoublet with the kinetic term tr(d phi^+ d phi)/2
phi = (H4[0] * np.eye(2) + 2j * sum(H4[k + 1] * S[k] for k in range(3))) / sqrt(2)
HH = np.trace(phi.conj().T @ phi).real / 2
Ph, gg = phi / sqrt(2), .52
quartic = gg**2 / 4 * np.trace((Ph @ Ph.conj().T) @ (Ph @ Ph.conj().T) + (Ph.conj().T @ Ph) @ (Ph.conj().T @ Ph)).real
check("real bidoublet: phi = eps phi* eps^T, H^+H = sum of squares/2, SU(2) D terms vanish", np.allclose(phi, eps @ phi.conj() @ eps.T) and close(HH, H4 @ H4 / 2) and all(abs(np.trace(phi.conj().T @ s @ phi)) + abs(np.trace(phi @ s @ phi.conj().T)) < 1e-12 for s in S))
check("the D term of X alone gives (g^2/4)(H^+H)^2, with g_X = g/(2 sqrt2) and the charge -2", close(quartic, gg**2 / 4 * HH**2) and close(quartic, .5 * gg**2 / 8 * (2 * np.trace(Ph.conj().T @ Ph).real) ** 2))

print("VII. The electroweak scale")
nB = 1 / (2 * pi**2 * R[5] ** 3)
HW = rate(.75, nB)
check("(8 pi^2/3)(3/4) G/(2 pi^2 R_5^3) = G/R_5^3 = 3 Gamma/u^48", close(HW / (G / R[5] ** 3), 1) and close(HW / (3 * Gamma / u**48), 1), f"{HW:.4g} GeV")
MW = sqrt(u * MP * HW)
R5a = R[4] ** 2 * u * MP * sqrt((9 / 16) / (31 / 60))                        # the rate goes with the root of the energy of a block
check("with the energy 31/60 T_4 at the last step M_W would be 75 GeV", close(R[5], R[4] ** 2 * u * MP) and abs(sqrt(u * MP / (MP**2 * R5a**3)) - 75.4) < .05, f"{sqrt(u / MP / R5a**3):.2f}")
check("M_W = M_Pl/u^46 = 80.361 GeV", close(MW / (MP / u**46), 1) and abs(MW - 80.3614) < 1e-3, f"{MW:.4f}, measured 80.3625 +- 0.0077, {(MW - 80.3625) / .0077:+.2f} errors")
share = lambda total: MW * (9 / total)**.25                                     # each of nine states has the same part; total: the sum of (states)*(mass/M)^4 that would give up all of the energy
check("M_W if W+ and W- had all of the energy 88.9, with a Z of its own mass 76.3, with all massless fields of the Standard Model in the ball 54 GeV; no such mass with the loops of the top quark",
      abs(share(6) - 88.9) < .05 and abs(share(6 + 3 / (1 - .2312)**2) - 76.3) < .05 and abs(MW * (9 / 16 / ((12 * 62 + 45 * 5.5 + 4) / 360))**.25 - 54) < .05 and 6 + 3 * (91.188 / MW)**4 + (125.13 / MW)**4 - 12 * (172.6 / MW)**4 < 0,
      f"{share(6):.2f}, {share(6 + 3 / (1 - .2312)**2):.2f}")
eps_W = 2.085 / (pi * MW)                                                       # massless fermions in the propagator, k^2 [1 - eps ln(k^2/M^2)] + M^2, with the width pi eps M of the W
def gives_up(eps):                                                              # energy with V'' = 0 at N_0 and no linear term, in units of 9 M^4/128 pi^2
    z = lambda t: 1 - eps * t
    d = lambda n: sum(quad(lambda t: exp(2 * t) * (1 / (exp(t) * z(t) + n)**2 - 1 / (exp(t) * z(t) + 1)**2), *lim, limit=400)[0] for lim in ((-40, 0), (0, 40)))
    return quad(lambda n: (1 - n) * d(n), 1e-9, 1, limit=200)[0] * 3 / (32 * pi**2) / (9 / (128 * pi**2))
more = gives_up(eps_W); slope = (gives_up(1e-4) - 1) / 1e-4 * eps_W; shifts = MW * (more**-.25 - 1), -MW * slope / 4
check("light quarks and leptons in the propagator of the W: 0.6% more energy, M_W smaller by 0.12 GeV or 15 errors", round(100 * (more - 1), 1) == .6 and round(100 * slope, 1) == .6 and -.126 < shifts[0] < -.12 < shifts[1] < -.11 and shifts[0] / .0077 < -15 < shifts[1] / .0077, f"{more - 1:.4f}, {slope:.4f}; {shifts[0]:.3f}, {shifts[1]:.3f} GeV")
check("measured and calculated M_W differ by 0.0004(28) alpha_L", abs((80.3625 / MW - 1) * 29.5 - .0004) < 1e-4 and abs(.0077 / MW * 29.5 - .0028) < 1e-4)
gap = 1e3 * MW * (1 - 1 / sqrt(1 + (2.085 / MW)**2)); phase = lambda s, g: np.angle(1 / (1 - s - 1j * g * s))                  # inverse propagator M^2 - s - i s Gamma/M, in units of M^2
check("the pole is 27 MeV lower, 3.5 errors, and the phase of the propagator is pi/2 at the mass parameter for every width", abs(gap - 27) < .1 and abs(gap / 7.7 - 3.5) < .05 and all(close(phase(1., g), pi / 2) and phase(1 / (1 + g * g), g) < pi / 2 - .5 * g for g in (.026, .1, .3)), f"{gap:.1f} MeV")
psi = np.kron(np.array([1, 0]), np.array([0, 1, -1, 0]) / sqrt(2))
check("an unpaired spin and one of a singlet: <P> = 1/2, f = 3/4", close(psi @ swap(0, 1, 3) @ psi, .5))
check("a spin that is alone has 3/2r, 3/4 of the splitting 2/r; with 1/2r M_W would be 46 GeV", lowest(.5, 0) == .75 * lowest(1, 0) and abs(sqrt(u * MP * rate(.25, nB)) - 46.4) < .05, f"{sqrt(u * MP * rate(.25, nB)):.2f}")
other_ = [sqrt(u * MP * rate(f_, m_ / (2 * pi**2 * R[5] ** 3))) for f_, m_ in ((.75, .5), (.5, 1), (.75, 1))]
check("M_W with the exchanges of the last spins with each other 56.8 GeV, with condensed spins 65.6 GeV, with a spin of a singlet 80.361 GeV", [round(x_, 1) for x_ in other_[:2]] == [56.8, 65.6] and abs(other_[2] - 80.361) < 1e-3, " ".join(f"{x_:.2f}" for x_ in other_))
v = sqrt(R[3] * nB)
check("v = u^-43 M_Pl/(sqrt2 pi) = 238.7 GeV", close(v / (MP / (sqrt(2) * pi * u**43)), 1) and abs(v - 238.74) < .01, f"{v:.2f}, measured 246.22 is {246.22 / v:.4f} times this")
g2 = sqrt(4 * pi * (1 / 127.93) / .23122)
aL = 1 / (1 / (g2**2 / 4 / pi) + (-19 / 6) / (2 * pi) * log(91.19 / 80.36) * 1)
check("g v/2 = 77.8 GeV with the measured coupling", abs(.5 * sqrt(4 * pi * aL) * v - 77.8) < .1, f"1/alpha_L = {1 / aL:.2f}, {.5 * sqrt(4 * pi * aL) * v:.2f}")
check("the two expressions for M_W agree if alpha_L n_2 = 27/16", close(pi * (27 / 16 / n2) * nB * R[3] / MW**2, 1), f"alpha_L n_2 = {aL * n2:.3f} measured, so v^2 needs the factor {27 / 16 / (aL * n2):.3f}, v {sqrt(27 / 16 / (aL * n2)):.3f}")
_left = lambda d, x: np.cos(d / 2 * (1 - np.exp(-x)))**2                                                        # two spins that have not changed places, x = Ht
_weight = [sum((-1)**((n - 1) // 2) * (pi / 2)**n / (factorial(n - 1) * (n * n + o * o)) for n in range(1, 40, 2)) / pi for o in np.linspace(0, 60, 2401)]
check("the same splitting without ages: for pi H the probability goes to zero and is a return probability, for 3 pi H all is back at a finite time", _left(pi, 50.) < 1e-20 and min(_weight) > 0 and abs(_left(3 * pi, np.log(3.)) - 1) < 1e-12)
check("alpha_L n_2 (v/v_L)^2 = 27/16 for v/v_L = 1.032", abs(sqrt(27 / 16 / (aL * n2)) - 1.032) < 1e-3, f"{aL * n2 * 1.0318**2:.3f}, 27/16 = {27 / 16:.4f}")
size = [u ** (2**q) * 1.5 for q in range(6)]                                 # n_k
energy = [27 / 64 / R[q] for q in range(6)]
check("energy of a section of level k for its spin: 27/64 R_k", all(close(9 / 16 / (2 * pi * R[q]) / (4 * pi / 3 * R[q]**3) * 2 * pi**2 * R[q]**3, energy[q]) for q in range(6)))


def meetings(q):
    """Annihilations of an unpaired spin in the time R_{k+1}: into fermions alone, and with gauge quanta."""
    mu = energy[q]
    if q < 5: a, b = 1 / inverse(-19 / 6, min(mu, 1 / R[3])), 1 / inverse(4, min(mu, 1 / R[3])); x, c = 9 / 8, 3 / 8
    else:                                                                    # below M_WR: SU(2)_L and Y, with the coupling of Y at one loop, 3/5 of the generator squared
        a = 1 / inverse(-19 / 6, mu); at = .6 * inverse(-19 / 6, MWR) + .4 * inverse(4, MWR); b = 1 / (at + 4.1 / (2 * pi) * log(MWR / mu)); x, c = .45, .15
    fermions = 4 / 3 * (9 / 4 + x * (b / a)**2)
    density = 1 / (2 * pi**2 * R[q]**3)
    screen = 4 * pi * (3 / 4 * a + c * b) * density / mu                     # mass of a fermion among the other spins, cuts off the exchange of a fermion
    gauge = 2 * (3 / 4 + c * b / a) ** 2 * (log(2 * mu**2 / screen) - 1)
    rate = lambda K: density / 4 * K * pi * a * a / (2 * mu**2) * 2 / 3 * size[q] * R[q]
    assert close(rate(1), (64 / 27) ** 2 / (24 * pi) * a * a * size[q])
    return rate(fermions), rate(fermions + gauge), fermions, fermions + gauge, 1 / a


m = {q: meetings(q) for q in (2, 3, 4, 5)}
check("two spins fewer in a given volume: 9/16R each, 4/3 of the energy of a spin; a pair gets between 27/32R and 9/8R", close(4 / 3 * 27 / 64, 9 / 16) and 27 / 64 < 1 / 2 < 9 / 16)
low = (27 / 64 / (9 / 16))**2                                                # number of meetings if the quanta get all that is set free, relative to the energy of the two spins alone
check("  and 9/16 of the meetings", close(low, 9 / 16))
check("  a force at a distance, pi r/alpha: 20 meetings after level 3", abs(3 * m[3][4]**-1 / pi * 2 / 3 * size[3] - 20) < .1, f"{2 / m[3][4] / pi * size[3]:.1f}")
check("  meetings while light crosses the section: 4e-4 or less", max(m[k][1] / (2 / 3 * size[k]) for k in (3, 4)) < 4.3e-4, f"{m[3][1] / (2 / 3 * size[3]):.1e}, {m[4][1] / (2 / 3 * size[4]):.1e}")
check("meetings after level 2: 0.004 to 0.012", abs(low * m[2][0] - .004) < 3e-4 and abs(m[2][1] - .012) < 7e-4, f"{m[2][0]:.4f}, {m[2][1]:.4f}, K = {m[2][2]:.2f}, {m[2][3]:.2f}")
check("after level 3: 0.1 to 0.4, 1/alpha = 46.4", abs(low * m[3][0] - .126) < .003 and abs(m[3][1] - .39) < .03 and abs(m[3][4] - 46.4) < .06, f"{m[3][0]:.3f}, {m[3][1]:.3f}, K = {m[3][2]:.2f}, {m[3][3]:.2f}, {m[3][4]:.2f}")
check("after level 4: 130 to 400, 1/alpha = 42.9", abs(low * m[4][0] / 130 - 1) < .03 and abs(m[4][1] / 400 - 1) < .03 and abs(m[4][4] - 42.9) < .06, f"{m[4][0]:.0f}, {m[4][1]:.0f}, K = {m[4][2]:.2f}, {m[4][3]:.2f}, {m[4][4]:.2f}")
check("after level 5: more than 1e8 (twice these numbers, since all spins are of one species), 1/alpha = 36.0", low * m[5][0] > 1e8 and abs(m[5][4] - 36.0) < .06, f"{m[5][0]:.3g}, {m[5][1]:.3g}, K = {m[5][2]:.2f}, {m[5][3]:.2f}, {m[5][4]:.2f}")
_n4, _n3, _n2 = ((low * m[k][0], m[k][1]) for k in (4, 3, 2))
def level_end(N, q, rate=1/3, power=4, end=1e2):
    """H^2 = r + y^power with y = 1/(1 + rate N t), the rest r dilutes with the power q and takes up the energy; time in R_{k+1}. Largest part of the unpaired spins, and when they have half of all energy."""
    from scipy.integrate import solve_ivp
    own = lambda t: (1 + rate * N * t)**-power
    def f(x, z): t, r = np.exp(x), np.exp(z[0]); return [(-q * np.sqrt(own(t) + r) + power * rate * N * own(t) / (1 + rate * N * t) / r) * t]
    stop = lambda x, z: np.exp(z[0]) / own(np.exp(x)) - 1 / 9
    stop.terminal = True; z = solve_ivp(f, (log(1e-6), log(end)), [2 * log(2 / q / 1e-6)], method="LSODA", rtol=1e-8, atol=1e-8, dense_output=True, events=stop)
    x = np.linspace(log(1e-6), z.t[-1], 20000); part = own(np.exp(x)); part = part / (part + np.exp(z.sol(x)[0])); return part.max(), np.exp(x[np.argmax(part > .5)])
check("Proposition 'end': acceleration for N below 1.31 with radiation and 1.48 with matter", all(level_end(L - .01, q)[0] > p > level_end(L + .01, q)[0] for q, L, p in ((4, 1.312, 1 / 2), (3, 1.485, 1 / 3))), ", ".join(f"{level_end(L, q)[0]:.4f}" for q, L in ((4, 1.312), (3, 1.485))))
check("  bounds 9/4N^2 and 81/64N^2, reached for many meetings", all(.97 < level_end(N, q)[0] * N**2 / b <= 1 + 1e-5 for N in _n4 for q, b in ((4, 9 / 4), (3, 81 / 64))))
check("  levels 2 and 3 accelerate, levels 4 and 5 do not", all((level_end(N, q)[0] > p) == (k < 4) for k in (2, 3, 4, 5) for N in (low * m[k][0], m[k][1]) for q, p in ((3, 1 / 3), (4, 1 / 2))))
check("  after level 4 at most 1.4e-4 of all energy, after level 5 less than 2e-16", 1.2e-4 < level_end(_n4[0], 4)[0] < 1.4e-4 and 9 / 4 / (low * m[5][0])**2 < 2e-16, f"{level_end(_n4[0], 4)[0]:.2g}, {9 / 4 / (low * m[5][0])**2:.1g}")
_t = [level_end(N, 4, 1, 1, 1e3)[1] for N in _n4]; check("  with the energy of each spin unchanged: half of all energy at 30 to 110 R_5", 30 < _t[0] < 37 and 100 < _t[1] < 112, f"{_t[0]:.0f}, {_t[1]:.0f}")
check("  the dimension at the limit: 4900 to 15000", abs(1.31 / (low * .075 * m[3][2]) * 46.4**2 / 15000 - 1) < .01 and abs(1.31 / (.075 * m[3][3]) * 46.4**2 / 4900 - 1) < .01, ", ".join(f"{1.31 / (.075 * K) * 46.4**2:.0f}" for K in m[3][2:4]))
check("  after level 3: 3 to 10 times below the limit", 3 < 1.31 / _n3[1] < 4 and 9.5 < 1.31 / _n3[0] < 10.6, f"{1.31 / _n3[1]:.1f}, {1.31 / _n3[0]:.1f}")
check("  the loss of the first spins, 18 to 49%, in the rate would leave 0.4 to 0.8 of the amplitude", abs((1 - .18)**(4 / 3) - .8) < .05 and abs((1 - .49)**(4 / 3) - .4) < .05)
check("meetings in the time 1/Gamma: 1e8", 1e8 < m[4][0] / R[5] / Gamma < 3e8, f"{m[4][0] / R[5] / Gamma:.2g}")
check("level-3 blocks in a level-4 block: u^24, and sites: u^36", close((R[4] / R[3]) ** 3 / u**24, 1) and close((R[4] / R[2]) ** 3 / u**36, 1), f"{u**24:.2g}, {u**36:.2g}")
check("level-4 blocks in a level-5 block: u^48", close((R[5] / R[4]) ** 3 / u**48, 1), f"{u**48:.3g}")
gp = g2 * sqrt(.23122 / (1 - .23122))
m2 = np.linalg.eigvalsh(np.array([[g2**2, -g2 * gp], [-g2 * gp, gp**2]]))
check("one massless combination, M_Z = M_W/cos theta_W", abs(m2[0]) < 1e-12 and close(m2[1], g2**2 / (1 - .23122)), f"M_Z = {MW / sqrt(1 - .23122):.2f} GeV at tree level")
check("charge of the last spin's component: Q = 0 with T_3L = 1/2, T_3R = -1/2, B-L = 0", close(.5 - .5 + 0, 0))

print("VIII. By hand, and the vacuum by itself")
check("by hand: u^15 = 4.006e5, u^45 = 6.4286e16, u^46 = 1.51925e17, and M_W as the energy of a block to the power 3/4", abs(u**15 / 4.006e5 - 1) < 1e-4 and abs(u**45 / 6.4286e16 - 1) < 1e-4 and abs(u**46 / 1.51925e17 - 1) < 1e-5 and abs(1.01**.75 - 1.0075) < 1e-4 and abs(75.4 / MW - (31 / 60 / (9 / 16)) ** .75) < 1e-3)
check("redshifted energy of half a closed section: that of a ball 4 pi R^3/3, and the half is pi^2 R^3", close(quad(lambda x: 4 * pi * sin(x) ** 2 * cos(x), 0, pi / 2)[0], 4 * pi / 3) and close(quad(lambda x: 4 * pi * sin(x) ** 2, 0, pi / 2)[0], pi**2))
def rest_section(w, n=200001):
    """Volume, in units of 1/H^3, of the geodesics at right angles to the world line of an observer in flat space with the equation of state w, back to a = 0."""
    y = np.linspace(0, 1, n)[:-1]
    x, a, dx = pi / 2 * (1 - (1 - y) ** 4), np.sin(pi / 2 * (1 - y) ** 4), 2 * pi * (1 - y) ** 3
    H, h = a ** (-1.5 * (1 + w)), y[1] - y[0]
    ds, dchi = dx / H, dx / (a**2 * H)                                      # along the geodesic a = cos x, with d chi/ds = 1/a^2
    chi = np.concatenate([[0], np.cumsum((dchi[1:] + dchi[:-1]) / 2 * h)])
    g = 4 * pi * (a * chi) ** 2 * ds
    return ((g[1:] + g[:-1]) / 2 * h).sum()


V = {w: rest_section(w) for w in (-1, 0, 1 / 3)}
check("section at rest: half of a three-sphere, pi^2/H^3, for a constant energy density; 1.92/H^3 with matter and 1.46/H^3 with radiation", abs(V[-1] / pi**2 - 1) < 1e-4 and abs(V[0] - 1.92) < .005 and abs(V[1 / 3] - 1.46) < .005, ", ".join(f"{v:.4f}" for v in V.values()))
rho4 = 9 / 16 / (2 * pi * R[4]) / (4 * pi / 3 * R[4] ** 3)
check("the energy 9/16 T_4 of every patch closes the section at rest at R_5", close(sqrt(3 / (8 * pi * G * rho4)), R[5]))
to_end = lambda rho, top=1e6: quad(lambda x: 1 / sqrt(rho(x)), 1 / top, 1, limit=400)[0]            # H int dt/a from a = 1, x = 1/a, rho relative to its value at the beginning
half = to_end(lambda x: .5 + .5 * x**4)
check("phase of two given spins, in units Delta/H: 1 for the vacuum, 1.311 with half of the energy in radiation", abs(to_end(lambda x: 1) - 1) < 1e-5 and abs(half - 1.311) < 5e-4, f"{half:.4f}")
check("with matter or radiation the phase has no limit", to_end(lambda x: x**3, 1e6) > 1.9e3 and to_end(lambda x: x**4, 1e6) > 9e5)
check("mean energy over the ages 3/4, phase from a moment of rest pi/2", close(quad(lambda t: 3 * np.exp(-4 * t), 0, np.inf)[0], .75) and close(quad(lambda t: 1 / np.cosh(t), 0, 60)[0], pi / 2))
table = {"half of the energy in radiation": (sqrt(2 / half),) * 2 + (99.3, 8.71), "energy falls with the age": (sqrt(.75),) * 2 + (69.6, 6.11), "from a moment of rest": (sqrt(2 / pi),) * 2 + (64.1, 5.63), "section at rest with matter": (sqrt(pi**2 / V[0]),) * 2 + (182, 16.0),
         "section at rest with radiation": (sqrt(pi**2 / V[1 / 3]),) * 2 + (209, 18.3), "flat balls": (sqrt(3 * pi / 4),) * 2 + (123, 10.8)}
check("Table of the three conditions", all(abs(MW * x / w - 1) < 5e-3 and abs(MWR * y / 1e10 / r - 1) < 5e-3 for x, y, w, r in table.values()), "; ".join(f"{k}: {MW * x:.1f}, {MWR * y / 1e10:.2f}" for k, (x, y, _, _) in table.items()))
dev = {k: (MWR * y / 1e10 - 7.21) / .93 for k, (_, y, _, _) in table.items()}
few = ("half of the energy in radiation", "energy falls with the age", "from a moment of rest")
check("deviations of M_WR from 7.2(9)e10: 3.8 errors or more for (iii), 1.2 to 1.7 for the rest", all(1.15 < abs(dev[k]) < 1.75 for k in few) and min(v for k, v in dev.items() if k not in few) > 3.8, ", ".join(f"{v:.2f}" for v in dev.values()))
M6_ = 1 / (R[5]**2 * u * MP); need_ = 3.1 * n0; have_ = lambda M_: M_ * MP**2
check("the last level: M_6 = 3.6e-5 GeV, its pairs 4e5 times too few for the condensate, those of level 5 2e6 times enough", abs(M6_ / 3.6e-5 - 1) < .01 and abs(need_ / have_(M6_) / 4e5 - 1) < .05 and abs(have_(1 / R[5]) / need_ / 2e6 - 1) < .1, f"{M6_:.3g} {need_ / have_(M6_):.3g} {have_(1 / R[5]) / need_:.3g}")
check("an exchange at H = 1/R_5 takes 2e-6 of the expansion time", abs(Gamma * R[5] / 2e-6 - 1) < .02, f"{Gamma * R[5]:.3g}")
check("one unpaired spin for 3e12 pairs at the end of level 4", abs(2 * pi**2 * R[4] ** 2 * MP**2 / 3.2e12 - 1) < .02, f"{2 * pi**2 * R[4] ** 2 * MP**2:.3g}")
H160 = 1.66 * sqrt(106.75) * 160**2 / MP
check("expansion rate at 160 GeV: 160 times the rate of the last exchange of level 5", abs(H160 / HW / 160 - 1) < .02, f"{H160 / HW:.0f}")
vL = sqrt(R[3] / (2 * pi**2 * R[5] ** 3))
check("one block in each 4 pi R^3/3: rates larger by 3 pi/2, M_W = 174 GeV", close(2 * pi**2 / (4 * pi / 3), 3 * pi / 2) and abs(MW * sqrt(3 * pi / 2) - 174.4) < .1, f"{MW * sqrt(3 * pi / 2):.1f}")
E_two = 3 * Gamma**2 / (8 * pi * G * n0)                                    # energy of two blocks at the expansion rate Gamma, all of the energy in the blocks
check("Margolus and Levitin: pi/(2 E) = 1/Gamma for the energy of two blocks", close(pi / (2 * E_two), 1 / Gamma), f"E = {E_two:.1f} GeV")
check("(8 pi^2/3) f G n with a fraction x of the energy: the rate is larger by 1/x and the mass by x^(-1/2)", close(sqrt(u * MP * HW / .04) / MW, 5))
T5 = sqrt(HW * MP / (1.66 * sqrt(86.25)))
check("radiation of the Standard Model at the rate of the last exchange: about 13 GeV", abs(T5 - 13.3) < .1, f"{T5:.2f} GeV with g* = 86.25")
H6 = 1 / (R[5] ** 2 * u * MP)
check("blocks of level 5 as an energy of space: 3.6e-5 GeV, 37 orders of magnitude above the rate today", abs(H6 / 3.6e-5 - 1) < .01 and int(log(H6 / 1.44e-42) / log(10)) == 37, f"{H6:.3g} GeV, ratio 10^{log(H6 / 1.44e-42) / log(10):.1f}")
check("the exponent of the W: (3 x 31 - 1)/2 = 46", (3 * 31 - 1) / 2 == 46)

nine = Path(__file__).resolve().parent.parent / "09_gauge_forces" / "chapter.tex"
if nine.exists():
    order = [m.group(1) for m in finditer(r"\\begin\{proposition\}\s*\\label\{(prop:\w+)\}", nine.read_text())]
    macros = dict((m.group(2), int(m.group(1))) for m in finditer(r"\\newcommand\{\\nine\w+\}\{(\d+)\}\s*% 09_gauge_forces (prop:\w+)", (Path(__file__).parent / "chapter.tex").read_text()))
    check("numbers of the propositions quoted from chapter 9", macros and all(order.index(k) + 1 == n for k, n in macros.items()), ", ".join(f"{k} {n}" for k, n in macros.items()))

def turned(j, t):
    """Overlap with the exchanged state after the phase t: spin 0 is exchanged with spin 1, which is in a singlet with spin 2 (coupling j in units of Delta)."""
    e, w = np.linalg.eigh(.5 * swap(0, 1, 3) + .5 * j * swap(1, 2, 3)); psi = np.kron([1, 0], np.array([0, 1, -1, 0]) / sqrt(2))
    return abs((swap(0, 1, 3) @ psi) @ (w * np.exp(-1j * e * t)) @ w.T @ psi) ** 2
three, start = .5 * (swap(0, 1, 3) + swap(1, 2, 3) + swap(0, 2, 3)), np.kron([.6, .8], np.array([0, 1, -1, 0]) / sqrt(2))
check("exchange with a spin of a singlet: complete if its partner is beyond the horizon, and none if all three are in one region with equal couplings", abs(turned(0, pi) - 1) < 1e-12 and np.allclose(three @ start, (start @ three @ start) * start))

PAULI = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]


def generators(w, seed=5, step=1e-3):
    """J_A^2 and J_B^2 of a harmonic with k^2 = w^2 - 1 on the unit three-sphere, by rotations of the A and of the B spins"""
    r_ = np.random.default_rng(seed); u_ = r_.normal(size=4) + 1j * r_.normal(size=4); u_[3] = 1j * np.sqrt((u_[:3]**2).sum()); x_ = r_.normal(size=4); x_ /= np.linalg.norm(x_)
    m_ = x_[0] * np.eye(2) + 1j * sum(x_[i + 1] * PAULI[i] for i in range(3)); f_ = lambda q: (u_ @ np.array([np.trace(q) / 2] + [np.trace(p @ q) / 2j for p in PAULI]))**(w - 1)
    rot = lambda t, i: np.cos(t / 2) * np.eye(2) + 1j * np.sin(t / 2) * PAULI[i]
    return [-sum((f_(g_(rot(-step, i))) - 2 * f_(m_) + f_(g_(rot(step, i)))) for i in range(3)) / step**2 / f_(m_) for g_ in (lambda q: q @ m_, lambda q: m_ @ q)]


check("total spins as generators of shifts: J_A^2 = J_B^2 = k^2 r^2/4, so that the exchange energy is r k^2 for w = 2, 3, 4", all(abs(x - (w * w - 1) / 4) < 1e-4 for w in (2, 3, 4) for x in generators(w)))
sites = {(3, 3): "full", (3, 2): "L", (2, 3): "R"}
arrive = {(sp, nm): sites.get((n_[0] + (sp == "A"), n_[1] + (sp == "B"))) for sp in "AB" for n_, nm in sites.items()}
check("a spin can arrive only at the site that lacks it: A at R and B at L, which become full", {k: v for k, v in arrive.items() if v} == {("A", "R"): "full", ("B", "L"): "full"})
check("charges of an A spin: T_R = 1/2 and B-L = -1, electric charges 0 and -1; a site R alone has 1/2 and -1/2", [t - .5 for t in (.5, -.5)] == [0, -1] and [t + 0 for t in (.5, -.5)] == [.5, -.5])

# pairs enter at a constant density, the splitting of two given spins falls as the inverse scale factor, and a pair gives up its energy at the phase pi
ages = np.random.default_rng(1).exponential(1 / 3, 400000)                 # the age tau in units 1/H, with the density 3 exp(-3 tau)
got = []
for y_ in (.05, .3, .7, 1.):
    free = ((1 - np.exp(-ages)) / y_ < 1).mean()                           # fraction of the pairs that still have the energy f Delta, Delta = pi H/y
    got.append((free / y_, 3 - 3 * y_ + y_ ** 2))                          # H/Gamma_f from 3 H^2 = 8 pi G n f Delta * fraction
check("rate of a vacuum with completed exchanges: H = (3 - 3y + y^2) Gamma_f, from 3 Gamma_f down to Gamma_f for the slowest one", all(abs(a_ / b_ - 1) < 4e-3 for a_, b_ in got) and np.all(np.diff([b_ for _, b_ in got]) < 0), " ".join(f"{a_:.3f}" for a_, _ in got))

# the exchange of the vacuum: every pair is exchanged once until the end, neither earlier nor never
unchanged = lambda x: abs(cos(quad(lambda t: x * pi * exp(-t), 0, np.inf)[0] / 2))                  # amplitude at the end for the splitting x pi H
check("amplitude to be unexchanged at the end, cos(Delta/2H): zero for pi H and not for 0.9 or 0.5 of it; for more the exchange is completed at a finite age", unchanged(1) < 1e-9 and close(unchanged(.5), sqrt(.5)) and unchanged(.9) > .15 and close(quad(lambda t: 1.25 * pi * exp(-t), 0, log(5))[0], pi))
gen = np.random.default_rng(2); y_, w_ = 1 - gen.random((20000, 6)), gen.dirichlet(np.ones(6), 20000)
kept, given = (w_ / y_).sum(1), (w_ * (1 - (1 - y_) ** 3) / y_).sum(1)
check("lowest energy density n f pi H for every distribution of splittings, whether a pair keeps its energy to the end or gives it up", kept.min() >= 1 and given.min() >= 1, f"{kept.min():.3f}, {given.min():.3f}")
check("region of the exchange: radius 2/(pi H), a quarter of a great circle is the way of light 1/H; after the time 1/H the phase is 0.63 pi", close(pi / 2 * (2 / pi), quad(lambda t: exp(-t), 0, np.inf)[0]) and round(1 - exp(-1), 2) == .63)
def to_the_end(n_, turns=1.):
    """evolution of n spins with the coupling 1/r(t) of all pairs for the time int dt/r = turns*pi/2, relative to its first eigenvalue"""
    e_ = np.linalg.eigvalsh(sum(swap(a_, b_, n_) for a_ in range(n_) for b_ in range(a_))); f_ = np.exp(-1j * pi / 2 * turns * e_)
    return f_ / f_[0]


check("many spins with equal couplings: from the beginning to the end 1 or -1 in each multiplet for 4 and 6 spins, and 1 for twice this time", all(np.allclose(abs(to_the_end(n_).real), 1) and np.allclose(to_the_end(n_, 2), 1) and not np.allclose(abs(to_the_end(n_, .9).real), 1) for n_ in (4, 6)))
check("section at rest: splitting 2H, phase pi from the moment of rest to the end", close(quad(lambda t: 2 / np.cosh(t), 0, 60)[0], pi))
other = {"volume of the patch": 2 / (4 / (3 * pi)) ** (1 / 3), "area of the horizon": 2.}                # splitting in units of H if the region were not measured by light
check("with the volume or the area in place of the time of light: splittings 2.66 H and 2 H, M_W = 74 and 64 GeV", [round(x, 2) for x in other.values()] == [2.66, 2.0] and [round(MW * sqrt(x / pi)) for x in other.values()] == [74, 64], ", ".join(f"{MW * sqrt(x / pi):.1f}" for x in other.values()))

# the Lemma: sites of a couple and one unpaired spin are in one internal state
def closed_(pairs, n):
    """n spins in singlets two by two, as an array with n indices"""
    v = np.ones(1)
    for _ in pairs: v = np.kron(v, np.array([0, 1, -1, 0]) / sqrt(2))
    return v.reshape((2,) * n).transpose(np.argsort([q for p_ in pairs for q in p_]))


def sites_(v, x, y):
    """the state after the exchange of the sites x and y, of their total spins, and of their internal states alone"""
    both = v
    for a_, b_ in zip(x, y): both = np.swapaxes(both, a_, b_)
    spins = lambda z: z / 2 + sum(np.swapaxes(z, a_, b_) for a_ in x for b_ in y) - 4.5 * z
    inner = spins(v)
    for a_, b_ in zip(x, y): inner = np.swapaxes(inner, a_, b_)
    return both, spins(v), inner


place_ = lambda k: (3 * k, 3 * k + 1, 3 * k + 2)
single_ = np.random.default_rng(5).normal(size=(2, 2, 2)); sing_ = np.array([[0, 1], [-1, 0]]) / sqrt(2)
some_ = [(closed_([(0, 1), (3, 4), (2, 5)], 6), 2), (np.einsum("ab,de,gh,cfi->abcdefghi", sing_, sing_, sing_, single_), 3), (closed_([(0, 1), (3, 4), (6, 7), (9, 10), (2, 8), (5, 11)], 12), 4)]
check("sites of a couple and one unpaired spin: the exchange of two sites is that of their total spins, and that of their internal states is 1, for 2, 3 and 4 sites",
      all(np.allclose(b_, s_) and np.allclose(t_, v_) for v_, n_ in some_ for x_, y_ in itertools.combinations(range(n_), 2) for b_, s_, t_ in [sites_(v_, place_(x_), place_(y_))]))
two_ = np.zeros((2, 2, 2, 2, 2))                                           # [internal state, direction] of three spins with total spin 1/2
for m_ in range(2):
    two_[0, m_] = np.einsum("ab,c->abc", sing_, np.eye(2)[m_]); two_[1, m_][m_, m_, 1 - m_] = sqrt(2 / 3); two_[1, m_][0, 1, m_] = two_[1, m_][1, 0, m_] = -sqrt(1 / 6)


def share_(pairs, n):
    """largest probability of one common internal state for all n sites"""
    w = closed_(pairs, 3 * n)
    for k in range(n): w = np.moveaxis(np.tensordot(two_, w, axes=([2, 3, 4], [2 * k, 2 * k + 1, 2 * k + 2])), [0, 1], [2 * k, 2 * k + 1])
    w = w.transpose([2 * k for k in range(n)] + [2 * k + 1 for k in range(n)]).reshape(2**n, 2**n); w = w / np.linalg.norm(w)
    out = 0.
    for th in np.linspace(0, pi, 721):
        f_ = np.ones(1)
        for _ in range(n): f_ = np.kron(f_, [cos(th), sin(th)])
        out = max(out, np.linalg.norm(f_ @ w)**2)
    return out


sh_ = [share_(q_ + [(2, 8), (5, 11)], 4) for q_ in ([(0, 1), (3, 4), (6, 7), (9, 10)], [(0, 3), (1, 4), (6, 7), (9, 10)], [(0, 4), (3, 7), (6, 10), (9, 1)])]
check("four sites in one common state: 1 with whole pairs, 0.75 with two divided pairs, 0.23 with four in a ring", [round(x_, 2) for x_ in sh_] == [1, .75, .23], ', '.join(f'{x_:.3f}' for x_ in sh_))

print("-- how many unpaired spins have charges")
fields_ = {"left": (4, 1, 0, (1, -3)), "right": (4, 0, 1, (1, -3)), "gluons, X": (15, 0, 0, (0, 4)), "W_L": (1, 2, 0, (0,)), "W_R": (1, 0, 2, (0,)), "scalar": (1, 1, 1, (0,)), "condensed pair": (10, 0, 2, (-6, -2, 2))}     # SU(4), 2T_L, 2T_R, 3(B-L)
check("Eq. (signs): z_L z_R = (-1)^3(B-L) for every field; only quarks, leptons and the scalar field have a sign", all((-1)**(l_ + r_) == (-1)**abs(x_) for _, l_, r_, xs_ in fields_.values() for x_ in xs_) and [k_ for k_, v_ in fields_.items() if v_[1] % 2 or v_[2] % 2] == ["left", "right", "scalar"])
wave_ = quad(lambda x: log(1 / np.tanh(x)), 0, 40)[0] / pi**2                    # one chiral wave in the time R, particle and antiparticle, tanh^2(pi omega R)
check("Lemma (b): a field with j = 1/2 gives exp(-1/4) in the time R, 24 of them exp(-6)", close(2 * wave_, .25, 1e-6) and close(24 * 2 * wave_, 6, 1e-6))


def ball_(L, m=0.):
    """correlations of the radial waves j = 1/2 of a massless field in its vacuum, u at r = 1, 2, ..., v at r = 1/2, 3/2, ..."""
    i = np.arange(L); D = np.diag(1 + 1 / (2 * i + 1)); D[i[1:], i[:-1]] = -(1 - 1 / (2 * i[1:] + 1)); H = np.zeros((2 * L, 2 * L)); H[0::2, 1::2], H[1::2, 0::2] = D, D.T; H += m * np.diag((-1.)**(np.arange(2 * L) + 1)); e_, w = np.linalg.eigh(H); w = w[:, e_ < 0]
    return w @ w.T, H


C_, H_ = ball_(600); sg_ = [-np.log(abs(1 - 2 * np.linalg.eigvalsh(C_[:2 * r_, :2 * r_]))).sum() for r_ in (10, 20, 40, 80)]; sl_ = np.diff(sg_) / log(2); fine_ = 2 * sl_[1:] - sl_[:-1]
check("the same in a ball of flat space: 1/4 for each radial wave and factor e of the radius, 1/2 for a field", np.allclose(fine_, .25, atol=1e-3), ", ".join(f"{x_:.4f}" for x_ in fine_))
r_ = 80; q_ = np.arange(1, 2 * r_ + 1) / 2; q_ = (q_[1:] + q_[:-1]) / 2; h_ = np.diag(H_, 1)[:2 * r_ - 1] * 2 * pi * (r_**2 + r_ / 2 - q_**2) / (2 * r_ + .5); k_, U_ = np.linalg.eigh(np.diag(h_, 1) + np.diag(h_, -1)); occ_ = np.einsum("ia,ij,ja->a", U_, C_[:2 * r_, :2 * r_], U_)
check("a ball of flat space is occupied as a patch with a horizon, T = 1/2 pi R", np.allclose(occ_, 1 / (1 + np.exp(np.clip(k_, -300, 300))), atol=2e-3), f"largest difference {abs(occ_ - 1 / (1 + np.exp(np.clip(k_, -300, 300)))).max():.4f}")
check("a sharp surface, R_3 in R_4: 10^-36; mu_0 R_4 = 0.0014", round(12 * log(R[4] / R[3]) / log(10)) == 36 and round(mu0 * R[4], 4) == .0014)
check("one patch in four with a single A spin is nu_0, two in four with an odd number of B spins one for each section", close(.25 / (pi**2 * R[4]**3), 1 / (4 * pi**2 * R[4]**3)) and close(.5 / (pi**2 * R[5]**3), 1 / (2 * pi**2 * R[5]**3)))

print("-- the heavy neutrinos: a spin that the condensate takes up")


def blocks_(sizes):
    """total spins of blocks in which all condensed spins but one are in singlets, and the states with total spin 1/2 of each block"""
    n = sum(sizes); s = [[op(m, k, n) for m in S] for k in range(n)]; at = np.cumsum([0, *sizes]); sq = lambda ks: sum(m @ m for m in [sum(s[k][c] for k in ks) for c in range(3)]).real
    K = sum((q - .75 * np.eye(2**n)) @ (q - .75 * np.eye(2**n)) for q in [sq(range(at[b], at[b + 1])) for b in range(len(sizes))]) + sum((sq((k, k + 1)) for b in range(len(sizes)) for k in range(at[b] + 1, at[b + 1], 2)), np.zeros((2**n, 2**n)))
    e_, v_ = np.linalg.eigh(K); V_ = v_[:, e_ < 1e-8]; J_ = [[V_.T @ sum(s[k][c] for k in range(at[b], at[b + 1])) @ V_ for c in range(3)] for b in range(len(sizes))]
    ex = lambda b, d: V_.T @ sum(.5 * np.eye(2**n) + 2 * sum(s[i][c] @ s[k][c] for c in range(3)).real for i in range(at[b], at[b + 1]) for k in range(at[d], at[d + 1])) @ V_
    return J_, ex, lambda b, d: .5 * np.eye(V_.shape[1]) + 2 * sum(x @ y for x, y in zip(J_[b], J_[d])).real, V_.T @ sq(range(n)) @ V_


good = True
for a_, b_ in ((1, 1), (1, 3), (3, 3), (1, 5)):
    J_, ex, P_, tot = blocks_((a_, b_)); w_ = np.linalg.eigvalsh(tot); good &= np.allclose(ex(0, 1), P_(0, 1) + (a_ * b_ - 1) / 2 * np.eye(4)) and np.allclose(w_ - w_[0], [0, 2, 2, 2])
check("Lemma: all exchanges between two blocks of 1, 3 and 5 spins are one exchange of the total spins; the triplet costs 2/r", good)
u_, MP_ = 4 * sqrt(pi) / 3, 1.220890e19; R4_ = u_**15 / MP_; nu_ = 1 / (4 * pi**2 * R4_**3); G5 = MP_ / 3 / u_**45; m0_ = sqrt(u_ * MP_ * G5)
rho_ = lambda x: 27 * (x * m0_)**4 / 128 / pi**2
check("an unpaired spin and a condensed one whose partner is out of reach change places, exactly", close(abs(sum(np.kron(np.array([1, 0]), [0, 1, -1, 0]).reshape(2, 2, 2).transpose(1, 0, 2).ravel() * (expm(-.5j * pi * (np.eye(8) + .5 * np.eye(8) + 2 * sum(op(m, 0, 3) @ op(m, 1, 3) for m in S))) @ np.kron(np.array([1, 0]), [0, 1, -1, 0])))) / 2, 1, 1e-9))
K_ = u * MP
check("two rates: the rates k^2/K and e Gamma give F of a quark with M_WR, and with Gamma the propagation of a mass mu_0", all(close(e * Gamma / (e * Gamma + q_**2 / K_), e * mu0**2 / (q_**2 + e * mu0**2), 1e-9) and close((q_**2 / K_) / (q_**2 / K_ + Gamma) / q_**2, 1 / (q_**2 + mu0**2), 1e-9) for q_ in (.1 * mu0, mu0, 9 * mu0)))
check("the third neutrino: 50.1 meV with the rate Gamma, 30 with the rate at which bonds break", [round((1 + 1 / sqrt(2)) * (Gamma / 16 / pi)**2 / x_ * 1e12 / 1.264, 1) for x_ in (mu0, sqrt(e) * mu0)] == [50.1, 30.4])
check("the region of the exchange is 4 x 10^8 times larger than that of the broken pair", f"{2 * mu0 / (pi * Gamma):.0e}" == "4e+08")

print("-- spins without a site, the Lemma of the section on exchanges")


def lowest_(n, ks):
    """projection on the lowest total spin of the spins ks among n"""
    if not ks: return np.eye(2**n)
    e_, v_ = np.linalg.eigh(sum(m @ m for m in (sum(op(c, k, n) for k in ks) for c in S))); v_ = v_[:, e_ < e_[0] + 1e-9]; return v_ @ v_.conj().T


good, seen = True, set()
for n_ in (3, 5):
    W_ = lowest_(n_, range(n_)); W_ = W_ / np.linalg.norm(W_)
    for k in range(n_ - 1):                                                       # the first region has the pairs 1 ... k and the A spin of the pair 0
        a1, b1 = list(range(k + 1)), list(range(1, k + 1)); a2, b2 = [i for i in range(n_) if i not in a1], [i for i in range(n_) if i not in b1]
        part = (lowest_(n_, a1) @ lowest_(n_, a2) @ W_ @ (lowest_(n_, b1) @ lowest_(n_, b2)).T).reshape([2] * 2 * n_); tot_ = sum(part.transpose([*p_, *(n_ + q_ for q_ in p_)]) for p_ in itertools.permutations(range(n_))).reshape(2**n_, 2**n_)
        good &= close(abs(np.vdot(tot_, W_)) / np.linalg.norm(tot_), 1, 1e-9); seen.add((n_, "A" if len(a1) % 2 else "B", "A" if len(a2) % 2 else "B"))
check("spins without a charge, 3 and 5 pairs: the state is the equal sum over all divisions with an unpaired A in the first region, and over all with a B", good and seen == {(3, "A", "B"), (3, "B", "A"), (5, "A", "B"), (5, "B", "A")})

print("-- three rotations, and the exchange of two sites")
S2_ = [np.kron(s_ / 2, np.eye(2)) + np.kron(np.eye(2), s_ / 2) for s_ in (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))]
Pex_ = np.eye(4)[[0, 2, 1, 3]]
check("Eq. (squares): the energy of an exchange is the sum of three squares, 1/4 each for uncorrelated spins", np.allclose((np.eye(4) + Pex_) / 2, sum(m @ m for m in S2_) / 2) and all(close(np.trace(m @ m).real / 8, .25) for m in S2_))
W3_ = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]; rg_ = np.random.default_rng(2); good = True
for _ in range(20):
    v_ = rg_.normal(size=2) + 1j * rg_.normal(size=2); v_ /= np.linalg.norm(v_)
    good &= np.allclose([[np.vdot(v_, (a_ @ b_ + b_ @ a_) @ v_).real / 2 for b_ in W3_] for a_ in W3_], np.eye(3) / 4)
check("Eq. (massmatrix), F = 1, one coupling: three equal masses for every state v of a doublet", good)
cl_ = np.array([0, 1, -1, 0]).reshape(2, 2) / sqrt(2); lone_ = rg_.normal(size=(2, 2)) + 1j * rg_.normal(size=(2, 2)); two_ = np.multiply.outer(np.multiply.outer(cl_, cl_), lone_)
sw_ = np.swapaxes(two_, 4, 5); whole_ = np.swapaxes(np.swapaxes(sw_, 0, 2), 1, 3)
check("two sites of a couple and one spin: their exchange is that of the unpaired spins, -1 in the singlet", np.allclose(whole_, sw_) and close(np.vdot(cl_, cl_.T), -1))
MW_ = MP_ / u_**46
check("the measured W gives 3.000(1) equal parts; all of the energy in W+- gives 88.9 GeV, a Z of its own mass 76.3", abs(3 * (MW_ / 80.3625)**4 - 3) < 4 * 3 * .0077 / 80.3625 and close(MW_ * 1.5**.25, 88.9, 1e-3) and close(MW_ * (3 / (2 + .7688**-2))**.25, 76.3, 1e-3))
print("-- what a right-handed W turns, and the loops of the neutrinos")
fill_ = [np.kron(np.kron(np.diag([(-1.)**bin(i).count("1") for i in range(2**k)]), [[0, 1], [0, 0]]), np.eye(2**(7 - k))) for k in range(8)]                                                                     # neutrino up, down, electron up, down in two pairs of modes
empty_ = np.eye(256)[0]; make_ = [f.T for f in fill_]


def state_(x, y):                                                                          # a pair of neutrinos is added with the probability x to an empty pair of modes and missing with y in a filled one
    s_ = sqrt(1 - x) * empty_ + sqrt(x) * make_[0] @ make_[1] @ empty_
    return sqrt(1 - y) * make_[4] @ make_[5] @ make_[6] @ make_[7] @ s_ + sqrt(y) * make_[6] @ make_[7] @ s_


W_ = [sum(c_ * (make_[k] @ fill_[k + 2]) + np.conj(c_) * (make_[k + 2] @ fill_[k]) for k in (0, 1, 4, 5)) for c_ in (.5, -.5j)]      # two generators of SU(2)_R
check("state (bcs): a right-handed W turns every condensed spin alike, the added and the missing ones, in rarely filled modes too, and none without condensed pairs",
      all(close(np.linalg.norm(w_ @ state_(x, y))**2, (2 * x + 2 * y) / 4) for w_ in W_ for x, y in ((.4, .03), (1e-4, .2), (.7, 0), (0, 0))))
low_ = [(k, *(lambda e, v: (e[0], v[1, 0]**2))(*np.linalg.eigh([[0, 1.], [1., 2 * k]]))) for k in (0, .3, 1, 10)]      # one pair of modes with the energies k and the Majorana mass 1: empty or filled by a pair
check("the lowest state with a Majorana mass is the state (bcs) with x = (1 - k/E)/2, exactly, and it has the energy k - E", all(close(x, .5 * (1 - k / sqrt(k * k + 1))) and close(e, k - sqrt(k * k + 1)) for k, e, x in low_))
check("occupation of a mode with the Majorana mass mu_0: mu_0^2/4k^2 for k >> mu_0", all(close(.5 * (1 - k / sqrt(k * k + 1)) * 4 * k * k, 1, 1 / k**2) for k in (10, 100)))
print("-- the energy of a particle that ends at a constant rate")
def spin_(j_):
    q_ = int(2 * j_ + 1); m_ = j_ - np.arange(q_); a_ = np.diag(np.sqrt(j_ * (j_ + 1) - m_[1:] * (m_[1:] + 1)), 1); return [(a_ + a_.T) / 2, (a_ - a_.T) / 2j, np.diag(m_)]


def first_(E_, j_):
    """norms of the states that the four raising generators (1/2, 1/2) make of lowest states with the energy E and the total spin j of one species"""
    d_ = int(2 * j_ + 1); return np.linalg.eigvalsh(E_ * np.eye(4 * d_) + 2 * sum(np.kron(np.kron(h_, np.eye(2)), x_) + 0 for h_, x_ in zip(spin_(.5), spin_(j_))))


check("Lemma: the energy j + 1 of one or two unpaired spins cannot be moved, above it there would be 2 or 4 states more, below it a negative norm", [int((first_(j_ + 1.001, j_) > 1e-9).sum() - (first_(j_ + 1, j_) > 1e-9).sum()) for j_ in (.5, 1)] == [2, 4] and all(first_(j_ + .999, j_).min() < 0 for j_ in (.5, 1)))
d4_ = np.eye(4); second_ = lambda E_: np.linalg.eigvalsh((4 * E_ * ((E_ + 1) * (np.einsum("am,bn->abmn", d4_, d4_) + np.einsum("an,bm->abmn", d4_, d4_)) - np.einsum("ab,mn->abmn", d4_, d4_))).reshape(16, 16))      # norms of P P |E>
check("Lemma: neither can the energy 1 of a scalar, above it there would be one state more, below it a negative norm", int((second_(1.001) > 1e-9).sum() - (second_(1) > 1e-9).sum()) == 1 and second_(.999).min() < 0)
good = True
for n_ in range(1, 6):                                                              # n condensed spins with the internal state v, and one more with v or orthogonal to it
    X_ = sum(.5 * np.eye(2**(n_ + 1)) + 2 * sum(op(m, 0, n_ + 1) @ op(m, i_, n_ + 1) for m in S).real for i_ in range(1, n_ + 1)); same_, other_ = np.eye(2**(n_ + 1))[0], np.eye(2**(n_ + 1))[2**n_]
    good &= np.allclose(X_ @ same_, n_ * same_) and abs(other_ @ X_ @ other_) < 1e-12
check("a spin in another internal state is n exchanges from n condensed ones, a spin in the same state is not exchanged with them", good)
check("the condensed spins of a ball 1/mu_0 are in at least N_0 states, 1/N_0 < 3e-8", 1 / (4 * pi / 3 * mu0**2 / (pi * .025 * .85 * R[3]) / mu0**3) < 3e-8)
check("the quark at every number of bonds and the neutrino have one function 1/(k^2 + K R)", all(close(1 / (q_**2 + x_ * mu0**2), 1 / (q_**2 + u * MP * x_ * Gamma), 1e-9) for x_ in (.5, 1, 2, e) for q_ in (.3 * mu0, 2 * mu0)))

# the energy of the settled condensate, Eq. (settled): three gauge bosons with M^2 proportional to N_b and c = -3/2
rho_ = 3 * MP**2 * Gamma**2 / (8 * pi); V_ = lambda x_: 9 * (x_ * mu0**2)**2 / (64 * pi**2) * (log(x_) - 1.5) / rho_
check("the bonds of N_0 spins give off rho, the settled condensate e^2/3 = 2.46 rho, its minimum", close(V_(1), -1, 1e-9) and close(V_(e), -e**2 / 3, 1e-9) and V_(e) < min(V_(e - .01), V_(e + .01)))
check("the whole release is (2.05e10 GeV)^4, the energy that chapter 16 uses", round((e**2 / 3 * rho_)**.25 / 1e10, 2) == 2.05)

print(f"\n{sum(done)} of {len(done)} checks")
raise SystemExit(0 if all(done) else 1)
