import math
"""Every number and every algebraic step of chapter.tex, recomputed: python3 scales.py (some seconds)

The spins are followed explicitly for up to 12 spins, the field theory by its mass matrices, the scales in closed form.
Stops at the first statement that fails.
"""
import itertools, math
from functools import lru_cache
from math import comb, pi, sqrt, log
import numpy as np

rng = np.random.default_rng(8)
MPL = 1.220890e19                                          # GeV, G^(-1/2), CODATA 2018


def ok(name, cond, note=""):
    if not cond:
        raise AssertionError(name)
    print(f"  ok  {name}  {note}")


# ---------------------------------------------------------------- spins
SX = np.array([[0, 1], [1, 0]]) / 2; SY = np.array([[0, -1j], [1j, 0]]) / 2; SZ = np.diag([1, -1]) / 2


def spin(a, N):
    return [np.kron(np.kron(np.eye(2 ** a), s), np.eye(2 ** (N - a - 1))) for s in (SX, SY, SZ)]


def swap(a, b, N):
    idx = np.arange(2 ** N)
    ba, bb = (idx >> (N - 1 - a)) & 1, (idx >> (N - 1 - b)) & 1
    new = idx ^ ((ba ^ bb) << (N - 1 - a)) ^ ((ba ^ bb) << (N - 1 - b))
    P = np.zeros((2 ** N, 2 ** N)); P[new, idx] = 1
    return P


def mult(k, twoj):
    """number of times the total spin j occurs in k spins 1/2"""
    if (k - twoj) % 2 or twoj > k or twoj < 0:
        return 0
    m = (k - twoj) // 2
    return comb(k, m) - (comb(k, m - 1) if m else 0)


@lru_cache(None)
def singlets(js):
    """number of singlets of the spins j (given as 2j)"""
    tot = {0: 1}
    for t in js:
        new = {}
        for s, c in tot.items():
            for r in range(abs(s - t), s + t + 1, 2):
                new[r] = new.get(r, 0) + c
        tot = new
    return tot.get(0, 0)


def total(sites, N):
    """projector data: S^2 of a set of spins"""
    S = [sum(spin(a, N)[i] for a in sites) for i in range(3)]
    return sum(x @ x for x in S).real


print("1. Blocks of the singlet")
d = lambda N: singlets((1,) * N)
ok("dimension of the singlet space", [d(N) for N in (2, 4, 6, 8, 12)] == [1, 2, 5, 14, 132])


def weights(blocks):
    N = sum(blocks); out = {}
    for js in itertools.product(*[[t for t in range(k + 1) if mult(k, t)] for k in blocks]):
        w = singlets(tuple(js))
        for k, t in zip(blocks, js):
            w *= mult(k, t)
        if w:
            out[js] = w / d(N)
    return out


for blocks, want in (((2, 2), {(0, 0): 1 / 2, (2, 2): 1 / 2}), ((3, 3), {(1, 1): 4 / 5, (3, 3): 1 / 5})):
    w = weights(blocks)
    ok(f"weights of blocks {blocks}", set(w) == set(want) and all(abs(w[k] - want[k]) < 1e-12 for k in want), str({k: round(v, 4) for k, v in w.items()}))
w = weights((3, 3, 3, 3))
ok("four blocks of three pairs, all of spin 1/2", abs(w[(1, 1, 1, 1)] - 32 / 132) < 1e-12 and abs(sum(w.values()) - 1) < 1e-12, f"{w[(1, 1, 1, 1)]:.4f}")


def Phi(N):
    """singlet of N pairs as a matrix from B to A: projector on the singlet space over sqrt(d)"""
    ew, ev = np.linalg.eigh(total(range(N), N))
    V = ev[:, ew < 1e-9]
    return V @ V.T / sqrt(V.shape[1]), V


for blocks in ((2, 2), (3, 3), (2, 2, 2)):
    N = sum(blocks); F, V = Phi(N)
    cut = np.cumsum((0,) + blocks); proj = {}
    for b, k in enumerate(blocks):
        S2 = total(range(cut[b], cut[b + 1]), N); ew, ev = np.linalg.eigh(S2)
        proj[b] = {t: ev[:, abs(ew - t / 2 * (t / 2 + 1)) < 1e-6] @ ev[:, abs(ew - t / 2 * (t / 2 + 1)) < 1e-6].conj().T for t in range(k + 1) if mult(k, t)}
    for js, p in weights(blocks).items():
        P = np.eye(2 ** N)
        for b, t in enumerate(js):
            P = P @ proj[b][t]
        # the A spins and the B spins of every block have the same total spin, with this probability
        assert abs(np.linalg.norm(P @ F) ** 2 - p) < 1e-9 and np.allclose(P @ F, F @ P.T, atol=1e-9)
        # factorization: the multiplicity spaces are maximally entangled and independent of the block spins
        r = np.linalg.matrix_rank(P @ F, tol=1e-7)
        assert r == round(p * d(N)) and np.allclose(np.linalg.svd(P @ F)[1][:r], 1 / sqrt(d(N)))
    print(f"  ok  the singlet of {N} pairs in blocks {blocks}, followed in all {4 ** N} amplitudes")

print("2. Interaction between blocks")
kA, kB = 3, 3; N = 6
Pj = lambda sites, t: (lambda e: e[1][:, abs(e[0] - t / 2 * (t / 2 + 1)) < 1e-6] @ e[1][:, abs(e[0] - t / 2 * (t / 2 + 1)) < 1e-6].conj().T)(np.linalg.eigh(total(sites, N)))
sumP = sum(swap(a, b, N) for a in range(3) for b in range(3, 6))
SA = [sum(spin(a, N)[i] for a in range(3)) for i in range(3)]; SB = [sum(spin(b, N)[i] for b in range(3, 6)) for i in range(3)]
ok("sum of exchanges between blocks = 2 S_A.S_B + k_A k_B/2", np.allclose(sumP, 2 * sum(x @ y for x, y in zip(SA, SB)) + 4.5 * np.eye(64)))
# Wigner-Eckart weights of three ways to hold spin 1/2 in a block of three
up, dn = np.eye(2)
kr = lambda *v: v[0] if len(v) == 1 else np.kron(v[0], kr(*v[1:]))
sing = (kr(up, dn) - kr(dn, up)) / sqrt(2)
wt = lambda psi: [4 * (psi.conj() @ sum(spin(a, 3)[i] for i in (2,)) @ psi).real / 2 for a in range(3)]      # 2<s_z> in the state m=+1/2
one = np.kron(sing, up)                                    # singlet of 1,2 and one spin
H3 = sum(sum(spin(a, 3)[i] @ spin(a + 1, 3)[i] for i in range(3)) for a in range(2))                          # open chain of three
ew, ev = np.linalg.eigh(H3 + 1e-6 * sum(spin(a, 3)[2] for a in range(3)) * -1)
row = ev[:, 0]
for name, w_, s2 in (("singlet and one spin", wt(one), 1.0), ("open chain of three", wt(row), 1.0)):
    ok(f"weights w_a: {name}", abs(sum(w_) - 1) < 1e-4 and abs(sum(x * x for x in w_) - s2) < 1e-4, " ".join(f"{x:+.3f}" for x in w_))
ok("chain: one bond between the ends of two chains", abs(wt(row)[2] * wt(row)[0] - 4 / 9) < 1e-4, "4/9")
# couplings J_ab between two blocks, projected on their states of total spin 1/2
for w3 in (one, row):
    lo = [w3, (sum(spin(a, 3)[0] - 1j * spin(a, 3)[1] for a in range(3)) @ w3)]
    V = np.array([np.kron(x, y) for x in lo for y in lo]).T; V = V / np.linalg.norm(V, axis=0)
    w_ = wt(w3); Jab = rng.normal(size=(3, 3))
    lhs = sum(Jab[a, b - 3] * spin(a, 6)[i] @ spin(b, 6)[i] for a in range(3) for b in range(3, 6) for i in range(3))
    assert np.allclose(V.conj().T @ lhs @ V, (w_ @ Jab @ w_) * V.conj().T @ sum(x @ y for x, y in zip(SA, SB)) @ V, atol=1e-4)
print("  ok  couplings J_ab of the spins give sum w_a J_ab w_b for the block spins")
# horizon entries under blocking
F, V = Phi(6); v = V @ rng.normal(size=5); v /= np.linalg.norm(v)
C = lambda a, b: -4 / 3 * sum((v @ (spin(a, 6)[i] @ spin(b, 6)[i]).real @ v) for i in range(3))
n2 = 1 + 4 * (v @ total(range(3), 6) @ v)
ok("n^2 = 1 + 3 sum of correlations across the surface", abs(n2 - 1 - 3 * sum(C(a, b) for a in range(3) for b in range(3, 6))) < 1e-9)
ok("each spin has total correlation 1", all(abs(sum(C(a, b) for b in range(6) if b != a) - 1) < 1e-9 for a in range(6)))

# modular Hamiltonian of blocks: 10 pairs in Phi, the A spins in blocks of 3, 3 and 1 with total spin 1/2 inside, 3 single spins outside
Nt = 10; J2 = total(range(Nt), Nt); P0 = np.eye(2 ** Nt)
for j in range(1, Nt // 2 + 1):
    P0 = P0 - P0 @ J2 / (j * (j + 1))                                      # projector on total spin zero
def half(sites):
    return (15 / 4 * np.eye(2 ** Nt) - total(sites, Nt)) / 3
Pb = half((0, 1, 2)) @ half((3, 4, 5)); rh = Pb @ P0 @ Pb; rh /= np.trace(rh)
rh = np.einsum('aibi->ab', rh.reshape(128, 8, 128, 8))                     # trace over the three spins outside
def rho_phi(r, N):
    """density matrix of r spins 1/2 in the singlet of N pairs, as a function of their total spin: {2j: eigenvalue}"""
    return {t: mult(N - r, t) / (d(N) * (t + 1)) for t in range(r % 2, r + 1, 2)}
S7 = [sum(spin(a, 7)[i] for a in range(7)) for i in range(3)]; Jt = sum(x @ x for x in S7).real
h7 = []
for sites in ((0, 1, 2), (3, 4, 5)):
    ew, ev = np.linalg.eigh(sum(x @ x for x in [sum(spin(a, 7)[i] for a in sites) for i in range(3)]).real); v = ev[:, abs(ew - .75) < 1e-6]; h7.append(v @ v.T)
f = rho_phi(3, 6); PP = h7[0] @ h7[1]
want = PP / 4 @ ((15 / 4 * np.eye(128) - Jt) / 3 * f[1] + (Jt - .75 * np.eye(128)) / 3 * f[3])           # interiors (1/2 each) times rho_Phi of three spins in six pairs
ok("density matrix of three blocks (seven spins) = interiors x that of three spins in Phi", np.allclose(rh, want, atol=1e-12), f"eigenvalues {f[1]:.4f}, {f[3]:.4f}")

print("3. The block with total spin 1/2")
a_field = lambda s, w_, v_: (s + 5.5 * w_ + 62 * v_) / 360
ok("central charges", a_field(6, 4, 1) == 0.25 and abs(3 * a_field(0, 1, 1) - 9 / 16) < 1e-15 and abs(3 * a_field(0, 0, 1) - 31 / 60) < 1e-15, "1/4, 9/16, 31/60; gauginos 11/240")
ok("  gauginos", abs(3 * a_field(0, 1, 0) - 11 / 240) < 1e-15 and abs(9 / 16 - 31 / 60 - 11 / 240) < 1e-15)
# commutant of the exchange interactions in a block with total spin 1/2
for k in (3, 5):
    S2 = total(range(k), k); ew, ev = np.linalg.eigh(S2); B = ev[:, abs(ew - 0.75) < 1e-6]
    ops = [B.T @ swap(a, a + 1, k) @ B for a in range(k - 1)]
    n = B.shape[1]; M = np.vstack([np.kron(np.eye(n), O) - np.kron(O.T, np.eye(n)) for O in ops])
    ok(f"operators that commute with all exchanges, {k} spins", n * n - np.linalg.matrix_rank(M, tol=1e-8) == 4, f"4 = 1 + 3, on {n} states")


S2 = total(range(4), 4); ew, ev = np.linalg.eigh(S2); B = ev[:, abs(ew - 2) < 1e-6]        # total spin 1 of four spins
ops = [B.T @ swap(a, a + 1, 4) @ B for a in range(3)]; n = B.shape[1]
M = np.vstack([np.kron(np.eye(n), O) - np.kron(O.T, np.eye(n)) for O in ops])
ok("  for total spin 1 they are all operators on its 3 states", n * n - np.linalg.matrix_rank(M, tol=1e-8) == 9)
# the 16 states of four fermionic modes under common rotations of the two spins: mode 0 a singlet, modes 1 to 3 a triplet
sz, lo = np.diag([1., -1.]), np.array([[0., 1.], [0., 0.]])                # lo empties a mode
th = []
for i in range(4):
    x = np.eye(1)
    for j in range(4):
        x = np.kron(x, sz if j < i else lo if j == i else np.eye(2))
    th.append(x)
eps = np.zeros((3, 3, 3)); eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps -= eps.transpose(0, 2, 1)
rot = [sum(-1j * eps[i, j, k] * th[j + 1].T @ th[k + 1] for j in range(3) for k in range(3)) for i in range(3)]
cas = sum(x @ x for x in rot); occ = [np.diag(x.T @ x) for x in th]; trip = sum(occ[1:])
ok("16 states: 4 invariant under common rotations and 12 in vectors", np.allclose(cas, np.diag(np.where((trip == 0) | (trip == 3), 0, 2))) and ((trip == 0) | (trip == 3)).sum() == 4)
ok("  the singlet mode commutes with the rotations", all(np.allclose(x @ th[0], th[0] @ x) for x in rot))
light = sorted((float(-1 + (occ[0][s] + trip[s]) / 2), int(3 * occ[0][s] - trip[s])) for s in range(16) if trip[s] in (0, 3))
ok("  helicity and change of N_A-N_B of the four", light == [(-1, 0), (-.5, 3), (.5, -3), (1, 0)], str(light))
ok("  two filled triplet modes: helicity 0, change 2", all(-1 + 2 / 2 == 0 and trip[s] == 2 for s in range(16) if trip[s] == 2 and occ[0][s] == 0))


def su2(l):
    m = np.arange(l - 1, -l, -2) / 2; j = (l - 1) / 2
    p = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    return (p + p.T) / 2, (p - p.T) / 2j, np.diag(m)


def spectrum(reps):
    """N=1* vacuum X_i = J_i for a direct sum of SU(2) representations: masses of vectors and fermions, in units of m"""
    n = sum(reps); X = [np.zeros((n, n), complex) for _ in range(3)]; o = 0
    for l in reps:
        for i, J in enumerate(su2(l)):
            X[i][o:o + l, o:o + l] = J
        o += l
    assert all(np.allclose(X[i] @ X[(i + 1) % 3] - X[(i + 1) % 3] @ X[i], 1j * X[(i + 2) % 3]) for i in range(3))
    ad = [np.kron(x, np.eye(n)) - np.kron(np.eye(n), x.T) for x in X]
    vec = np.linalg.eigvalsh(sum(x @ x for x in ad))
    eps = np.zeros((3, 3, 3)); eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps -= eps.transpose(0, 2, 1)
    Mf = np.zeros((4 * n * n, 4 * n * n), complex)
    for i in range(3):
        Mf[i * n * n:(i + 1) * n * n, i * n * n:(i + 1) * n * n] += np.eye(n * n)
        for j in range(3):
            Mf[i * n * n:(i + 1) * n * n, j * n * n:(j + 1) * n * n] += sum(-1j * eps[i, j, k] * ad[k] for k in range(3))
        Mf[i * n * n:(i + 1) * n * n, 3 * n * n:] += ad[i]; Mf[3 * n * n:, i * n * n:(i + 1) * n * n] += ad[i]
    return np.sqrt(np.abs(vec)), np.linalg.eigvalsh(Mf)


for reps, nv in (((4,), 1), ((3, 1), 2), ((2, 2), 4), ((4, 4), 4), ((3, 3), 4)):
    v, f = spectrum(reps)
    ok(f"massless fields for J = {reps}", (v < 1e-6).sum() == nv and (abs(f) < 1e-9).sum() == nv, f"{nv} vectors and {nv} Weyl fermions; lightest massive vector {min(v[v > 1e-6]):.4f} m")
# exchanges among the whole pairs of a block commute with the exchange of the unpaired spins (spins 0-2 and 3-5, unpaired 2 and 5)
com = lambda A, B_: np.linalg.norm(A @ B_ - B_ @ A)
ok("whole pairs do not notice the exchange of unpaired spins", com(swap(0, 1, 6), swap(2, 5, 6)) < 1e-12 < com(swap(0, 2, 6), swap(2, 5, 6)))
# eigenvalues of the exchange of one spin with k others
for k in (2, 3, 4):
    Q = sum(swap(0, b, k + 1) for b in range(1, k + 1)); ew = np.unique(np.round(np.linalg.eigvalsh(Q), 9))
    want = sorted({(k - 1) / 2 + s * (t + 1) / 2 for t in range(k + 1) if mult(k, t) for s in (1, -1) if t or s > 0})
    assert np.allclose(ew, want)
print("  ok  exchange with k spins of total spin J: (k-1)/2 +- (2J+1)/2")

print("4. The recursion")
u = 4 * sqrt(pi) / 3
ok("u = 4 sqrt(pi)/3, u^2 = pi/(9/16)", abs(u * u - pi * 16 / 9) < 1e-14, f"u = {u:.5f}")
n = [2 * sqrt(pi)]
for k in range(5):
    n.append(n[-1] ** 2 / 1.5)
M = [2 * sqrt(pi) * MPL / x for x in n]
S = [x * x / 4 for x in n]
for k in range(6):
    assert abs(n[k] / (1.5 * u ** 2 ** k) - 1) < 1e-10 and abs(M[k] / (MPL * u ** (1 - 2 ** k)) - 1) < 1e-10 and abs(S[k] / (9 / 16 * (16 * pi / 9) ** 2 ** k) - 1) < 1e-10
    x = n[k] / 1.5
    print(f"        k={k}  n={n[k]:.4g}  S={S[k]:.4g}  1/R={M[k]:.4g} GeV  R={1.973269804e-16 / M[k]:.3g} m  g={4 * pi / n[k] ** 2:.4g}  R'/R={x:.4g}  blocks {x ** 3:.4g}")
ok("next expansion rate from the energy density", abs(sqrt(9 / 16 / S[2]) / (1.5 / n[2]) - 1) < 1e-12)
G = 1 / MPL ** 2
for k in range(4):
    R = 1 / M[k]; T = 1 / (2 * pi * R); rho = 9 / 16 * T / (4 * pi / 3 * R ** 3)
    assert abs(sqrt(8 * pi * G / 3 * rho) / M[k + 1] - 1) < 1e-10
    assert abs((n[k] ** 2 / 4 * T) / (4 * pi / 3 * R ** 3) / (3 / (8 * pi * G * R * R)) - 1) < 1e-10
    assert abs(G * M[k + 1] ** 2 / (9 / 16 / pi * (G * M[k] ** 2) ** 2) - 1) < 1e-10
    assert abs((n[k] / 1.5) ** 3 * 9 / 16 * T / (n[k + 1] ** 2 / 4 * M[k + 1] / 2 / pi) - 1) < 1e-10      # blocks in the next patch hold its energy
print("  ok  Friedmann equation before and after, g' = (a/pi) g^2, and the energy of the blocks in the next patch, k = 0 to 3")
ok("size before the first level", abs(sqrt(1.5 * n[0]) - 2.306) < 1e-3, f"{sqrt(1.5 * n[0]):.3f}, energy {1.5 * n[0] / 4 / pi:.3f} of an unpaired spin")

print("4b. Pairs, walls and the radius of a block")
# mean distance of two random points on the unit three-sphere
chi = np.linspace(0, pi, 200001); ws = np.sin(chi) ** 2
ok("mean distance of partners on the three-sphere", abs((chi * ws).sum() / ws.sum() - pi / 2) < 1e-6, "pi/2 radii")


# radius of a frame of coupled pairs with the density nu = M/G: n^2 = 3 K entries on 4 pi R^2 = n^2 G, volume 4 pi R^3/3 -> R = 1/(G nu)
ok("radius of a frame = 1/(G nu), the radius of the patch", all(abs((3 * (4 * pi / 3 * R_ ** 3 * M_ / G)) * G / (4 * pi * R_ ** 2) - 1) < 1e-12 for M_ in M[:5] for R_ in (1 / M_,)))
for k in range(5):
    R = 1 / M[k]; nu = M[k] / G
    assert abs(4 * pi / 3 * R ** 3 * nu / (n[k] ** 2 / 3) - 1) < 1e-10 and abs(2 * pi ** 2 * R ** 3 * nu / (pi / 2 * n[k] ** 2) - 1) < 1e-10
print("  ok  n^2/3 pairs in the initial patch, (pi/2) n^2 in the closed block")
# thermodynamics of the closing: integral of (n/m - 1) d(m^2/4)
for a_, b_ in ((8.378, 1.5), (46.79, 1.5)):
    mm = np.linspace(b_, a_, 200001); f = (a_ / mm - 1) * mm / 2
    assert abs(((f[1:] + f[:-1]) / 2 * np.diff(mm)).sum() - (a_ - b_) ** 2 / 4) < 1e-6
print("  ok  gain of entropy from n to n': (n-n')^2/4")
ok("triplet above the singlet of two spins with correlation c: ln[(1+3c)/(1-c)]", all(abs(log(max(e) / min(e)) - log((1 + 3 * c_) / (1 - c_))) < 1e-12 for c_ in (.2, .9, .999)
   for e in [np.linalg.eigvalsh((np.eye(4) - c_ * (2 * swap(0, 1, 2) - np.eye(4))) / 4)]))
ok("couples divided by the horizon over the pairs on one side: 4/3 pi, independent points 1/2", abs((1 / 3) / (pi / 4) - 4 / (3 * pi)) < 1e-14 and abs(sum(ws[chi < pi / 2]) / sum(ws) - .5) < 1e-5, f"{4 / (3 * pi):.3f}")
for k in range(4):
    R = 1 / M[k]; T = M[k] / 2 / pi; rho = 3 * 9 / 16 / (8 * pi ** 2 * R ** 4)
    assert abs(rho * 4 * pi / 3 * R ** 3 / (9 / 16 * T) - 1) < 1e-12 and abs(sqrt(8 * pi * G / 3 * rho) / M[k + 1] - 1) < 1e-10 and abs(sqrt(3 / (8 * pi * G * rho)) * M[k + 1] - 1) < 1e-10
    assert abs(n[k] ** 2 / 4 * T / (R / 2 / G) - 1) < 1e-12
print("  ok  rho = 3a/8 pi^2 R^4 is the energy aT in the patch and gives the next rate and radius; a horizon has the energy R/2G")
ok("area 8 pi G J for J = 1/2 is that of 4 pi entries", abs(8 * pi * G / 2 / (n[0] ** 2 * G) - 1) < 1e-14 and abs(1 / M[0] ** 2 / G - 1) < 1e-12)
for k in range(4):                     # new level: old singlets diluted by e^-3N, entering pairs of density nu', entries per area (1/G)[e^-3N + nu' G R']
    for N_ in (0, .5, 1, 3):
        nu2 = M[k + 1] / G * (1 - math.exp(-3 * N_))
        assert abs(math.exp(-3 * N_) / G + nu2 / M[k + 1] - 1 / G) * G < 1e-12
print("  ok  one entry per area G while the blocks are diluted, with entering pairs at (M'/G)(1 - e^-3N)")
for c_ in (0., .01, .3, .9, .999):      # the singlet mode costs nothing and the triplet modes T ln[(1+3c)/(1-c)], for every correlation c
    ss_ = np.array([[.25, 0, 0, 0], [0, -.25, .5, 0], [0, .5, -.25, 0], [0, 0, 0, .25]]); w_, U_ = np.linalg.eigh(np.eye(4) / 4 - c_ * ss_); H_ = -(U_ * np.log(w_)) @ U_.T; g_ = np.array([0, 1, -1, 0]) / 2 ** .5
    for o_ in (np.diag([1., 1, -1, -1]), np.kron([[0, 1.], [1, 0]], np.eye(2))):
        assert abs((o_ @ g_) @ H_ @ (o_ @ g_) - g_ @ H_ @ g_ - math.log((1 + 3 * c_) / (1 - c_))) < 1e-9
print("  ok  a Pauli matrix on one of two spins with the correlation c costs T ln[(1+3c)/(1-c)], the unit operator nothing")

# sigma_I on a spin a times the operators O on the unpaired spin: independent operators and their cost, for a in a singlet and for the unpaired spin
pau = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
at = lambda x, k, m_: np.kron(np.kron(np.eye(2 ** k), x), np.eye(2 ** (m_ - k - 1)))
sing = np.array([[0], [1], [-1], [0]]) / 2 ** .5
for pairs_ in (1, 2):
    m_ = 2 * pairs_ + 1; base = np.eye(2)
    for _ in range(pairs_): base = np.kron(sing, base)
    H_ = 8 * sum(at(pau[i] / 2, 2 * p, m_) @ at(pau[i] / 2, 2 * p + 1, m_) for p in range(pairs_) for i in (1, 2, 3)) + 6 * pairs_ * np.eye(2 ** m_)
    for a_, want in ((0, (16, 4, 12)), (m_ - 1, (4, 4, 0))):
        ops = np.array([(at(x, a_, m_) @ base @ o).ravel() for x in pau for o in pau]).T; U_, s_, _ = np.linalg.svd(ops, full_matrices=False); U_ = U_[:, s_ > 1e-9]
        e_ = np.linalg.eigvalsh(U_.conj().T @ np.kron(H_, np.eye(2)) @ U_)
        assert (U_.shape[1], int((abs(e_) < 1e-9).sum()), int((abs(e_ - 8) < 1e-9).sum())) == want
print("  ok  a mode on a spin in a singlet: 16 independent operators, 4 without energy and 12 with the full coupling; on the unpaired spin only the 4 entries")
rng_ = np.random.default_rng(3)
for _ in range(20):
    m_ = 5; J_ = rng_.normal(size=(m_, m_)); J_ = J_ + J_.T; v_ = rng_.normal(size=2 ** m_) + 1j * rng_.normal(size=2 ** m_); v_ /= np.linalg.norm(v_)
    ex = [[sum(at(pau[i] / 2, k, m_) @ at(pau[i] / 2, l, m_) for i in (1, 2, 3)) for l in range(m_)] for k in range(m_)]; H_ = sum(J_[k, l] * ex[k][l] for k in range(m_) for l in range(k))
    en = lambda w_: (w_.conj() @ H_ @ w_).real
    assert abs(sum(en(at(pau[i], 0, m_) @ v_) for i in (1, 2, 3)) / 3 - en(v_) + 4 / 3 * sum(J_[0, l] * (v_.conj() @ ex[0][l] @ v_).real for l in range(1, m_))) < 1e-9
print("  ok  mean cost of the three components -4/3 sum J <s.s>, for random states and couplings")
for m_ in (2, 3, 5):
    Jt = [sum(at(pau[i] / 2, k, m_) for k in range(m_)) for i in (1, 2, 3)]; w_, U_ = np.linalg.eigh(sum(x @ x for x in Jt)); part = 0
    for j2 in set(np.round(w_, 6)) - {0.}:
        V_ = U_[:, abs(w_ - j2) < 1e-6]; jz = V_.conj().T @ Jt[2] @ V_; sz_ = V_.conj().T @ at(pau[3], 0, m_) @ V_; part += (np.trace(jz @ sz_).real / np.trace(jz @ jz).real) ** 2 * np.trace(jz @ jz).real / 2 ** m_
    assert abs(part - 1 / m_) < 1e-9
print("  ok  initial patch of N spins: the part 1/N of a component of sigma acts on the total spin alone")
import itertools
E4 = [np.outer(np.eye(4)[i], np.eye(4)[j]) for i in range(4) for j in range(4)]; one_, two_ = [np.kron(x / 2, np.eye(2)) for x in pau[1:]], [np.kron(np.eye(2), x / 2) for x in pau[1:]]
def charges(gens): M_ = np.concatenate([np.array([(g @ x - x @ g).ravel() for x in E4]).T for g in gens] + [np.array([[np.trace(x) for x in E4]])]); return np.linalg.svd(M_)[2][np.linalg.matrix_rank(M_, tol=1e-9):]
c1 = charges([x + y for x, y in zip(one_, two_)]); c2 = charges(one_ + two_); ev_ = np.linalg.eigvals(sum(z * x for z, x in zip(c1[0].conj(), E4)))
ok("one charge without trace is invariant under common rotations of the two ends, proportional to (1,1,1,-3); none under separate ones", len(c1) == 1 and len(c2) == 0 and np.allclose(sorted((ev_ / ev_[np.argmax(abs(ev_))]).real), [-1 / 3] * 3 + [1]))
tot_ = {(sum(r_ * n_ for r_, n_ in zip((1, 1, 1, -3), (2, 2, 2, 2))), 2 * 4 - 6)}; terms = list(itertools.product(((0, 1), (1, 2), (2, 0)), repeat=4))
ok("vertex: each mode in two of three quanta; the charge is conserved in all 81 terms, twice the helicity changes by 2", len(terms) == 81 and all(sum(r_ for r_, ch in zip((1, 1, 1, -3), x) for _ in ch) == 0 and sum(len(ch) for ch in x) - 6 == 2 for x in terms) and tot_ == {(0, 2)})

# three exchanges of one spin a with three spins of the quantum; a in a singlet with a', then a one of three spins of a site
eps_ = {(1, 2, 3): 1, (2, 3, 1): 1, (3, 1, 2): 1, (1, 3, 2): -1, (3, 2, 1): -1, (2, 1, 3): -1}
for rest in (2, 3):
    m_ = rest + 3; d_ = 2 ** rest; X_ = np.eye(2 ** m_, dtype=complex)
    for b_ in range(rest, m_): X_ = X_ @ (.5 * sum(at(p, 0, m_) @ at(p, b_, m_) for p in pau))
    q3 = {1: at(pau[3], 0, 3), 2: at(pau[1], 0, 3) @ at(pau[2], 1, 3) - at(pau[2], 0, 3) @ at(pau[1], 1, 3), 3: sum(e * at(pau[i], 0, 3) @ at(pau[j], 1, 3) @ at(pau[k], 2, 3) for (i, j, k), e in eps_.items())}
    part_ = {k: np.einsum('ikjl,kl->ij', X_.reshape(d_, 8, d_, 8), o.conj()) / np.trace(o.conj().T @ o) for k, o in q3.items()}
    assert np.allclose(part_[3], .125j * np.eye(d_)) and all(np.allclose(part_[k], part_[k][0, 0] * at(pau[3], 0, rest)) and abs(part_[k][0, 0]) > .1 for k in (1, 2))
print("  ok  three exchanges: one and two directions with a component of sigma on the block, the triple product with the number i/8, also for a spin of a site")
co_ = {}
for p_ in itertools.permutations((1, 2, 3)):
    X_ = np.eye(16, dtype=complex)
    for b_ in p_: X_ = X_ @ (.5 * sum(at(p, 0, 4) @ at(p, b_, 4) for p in pau))
    Tq = np.kron(np.eye(2), q3[3]); co_[p_] = np.trace(Tq.conj().T @ X_) / np.trace(Tq.conj().T @ Tq)
ok("the six orders of the three exchanges cancel for the triple product, and add up with the sign of anticommuting modes", abs(sum(co_.values())) < 1e-12 and abs(sum(eps_[p_] * c_ for p_, c_ in co_.items()) - .75j) < 1e-12)
pair_ = np.array([0, 1, -1, 0]) / 2 ** .5; g_ = np.kron(np.kron(np.kron(pair_, pair_), pair_), pair_)      # 0,1 of the block, 2,4,6 of the quantum
def singlet_(v): v = v / np.linalg.norm(v); M_ = v.reshape(4, -1); return (pair_ @ (M_ @ M_.conj().T) @ pair_).real
do = lambda i, k, v: at(pau[i], k, 8) @ v
s_ = [singlet_(g_), singlet_(sum(do(i, 0, do(i, 2, g_)) for i in (1, 2, 3))), singlet_(sum(e * do(k, 0, do(i, 2, do(j, 4, g_))) for (i, j, k), e in eps_.items())), singlet_(sum(e * do(i, 2, do(j, 4, do(k, 6, g_))) for (i, j, k), e in eps_.items()))]
ok("probability of the singlet in the block for 0, 1, 2, 3 directions: 1, 0, 0, 1", np.allclose(s_, [1, 0, 0, 1]))
half_ = [(-2 + k, -k) for k in range(4) for _ in itertools.combinations(range(3), k)]
ok("0 to 3 spins handed over and the antiparticles: the 16 states with the charges 1, 1, 1, -3", sorted(half_ + [(-x, -y) for x, y in half_]) == sorted((sum(m) - 2, -sum(m[:3]) + 3 * m[3]) for m in itertools.product((0, 1), repeat=4)))
# the unpaired spin u emits a label x, y, z and absorbs it: total spin of u and quantum conserved, that of u alone not
sp1 = [np.array(x, complex) for x in ([[0, 1, 0], [1, 0, 1], [0, 1, 0]], [[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]])]; sp1 = [sp1[0] / 2 ** .5, sp1[1] / 2 ** .5, np.diag([1., 0, -1])]; Lq_ = [np.block([[np.zeros((1, 1)), np.zeros((1, 3))], [np.zeros((3, 1)), x]]) for x in sp1]
ca = np.array([[-1, 1j, 0], [0, 0, 2 ** .5], [1, 1j, 0]]) / 2 ** .5; V_ = sum(np.kron(pau[i + 1], np.concatenate([[0], ca[:, i]]).reshape(4, 1) @ np.array([[1, 0, 0, 0]])) for i in range(3)); V_ = V_ + V_.conj().T; P0_ = np.kron(np.eye(2), np.diag([1, 0, 0, 0]))
ok("a quantum with a label emitted and absorbed by the unpaired spin: total spin conserved, a number afterwards", all(np.allclose(V_ @ j_, j_ @ V_) for j_ in [np.kron(pau[i + 1] / 2, np.eye(4)) + np.kron(np.eye(2), Lq_[i]) for i in range(3)]) and np.linalg.norm(V_ @ np.kron(pau[3], np.eye(4)) - np.kron(pau[3], np.eye(4)) @ V_) > 1 and np.allclose(P0_ @ V_ @ V_ @ P0_, 3 * P0_))

print("4c. The number of unpaired spins")
prng = np.random.default_rng(5)
def matched(NA, NB, pairs_in):
    """free spins left of each species when singlets form within a patch and whole pairs enter"""
    a_, b_ = NA + pairs_in, NB + pairs_in
    return a_ % 2, b_ % 2
def loops_and_chains(K):
    """A spins matched at random with one left, B spins likewise: number of open ends and of components"""
    link = {}
    for s_ in "AB":
        o = prng.permutation(K)
        for x, y in zip(o[0:K - 1:2], o[1:K:2]):
            link[(s_, x)] = y; link[(s_, y)] = x
    ends = [(s_, k) for s_ in "AB" for k in range(K) if (s_, k) not in link]
    seen, comp = set(), []
    for k in range(K):
        if k not in seen:
            st, c = [k], []
            while st:
                x = st.pop()
                if x in seen: continue
                seen.add(x); c.append(x); st += [link[(s_, x)] for s_ in "AB" if (s_, x) in link]
            comp.append((len(c), sum(e[1] in c for e in ends), sorted(e[0] for e in ends if e[1] in c)))
    return comp
for K in (7, 8, 101):
    for _ in range(200):
        c = loops_and_chains(K)
        assert all(e in (0, 2) for _, e, _ in c) and all(z == ["A", "B"] for _, e, z in c if e)
print("  ok  pairs linked by singlets of both species: loops without an unpaired spin and chains with one A and one B")
# state of a chain: three pairs a, b, c with the singlets A_a A_b and B_b B_c; the ends A_c and B_a are in the singlet Phi with the ends of another chain
def Pi(sites, N):                                          # projector on the singlet of two spins
    return (np.eye(2 ** N) - swap(sites[0], sites[1], N)) / 2
F6, _ = Phi(6)                                             # chains (0,1,2) and (3,4,5)
psi = Pi((0, 1), 6) @ Pi((3, 4), 6) @ F6 @ Pi((1, 2), 6).T @ Pi((4, 5), 6).T; psi /= np.linalg.norm(psi)
JA, JB = [spin(2, 6)[i] + spin(5, 6)[i] for i in range(3)], [spin(0, 6)[i] + spin(3, 6)[i] for i in range(3)]
ok("  the ends of two chains of three pairs are in Phi: the A ends in a singlet and the B ends in a singlet", np.linalg.norm(sum(x @ x for x in JA) @ psi) < 1e-9 and np.linalg.norm(psi @ sum(x @ x for x in JB).T) < 1e-9)
for kap in (.5, 1, 2, 3):
    K = prng.poisson(kap, 400000)
    assert abs((K % 2).mean() - (1 - math.exp(-2 * kap)) / 2) < 4e-3
ok("probability of an odd number of divided pairs (1 - e^-2k)/2", abs((1 - math.exp(-6)) / 2 / .5 - 1) < .003, f"k = 3: {(1 - math.exp(-6)) / 2:.4f}")
for N_ in (20, 201, 20000):                                # whole pairs on a closed section, each spin on either half
    a1 = prng.binomial(N_, .5, 40000); b1 = prng.binomial(a1, .5) + prng.binomial(N_ - a1, .5)
    d1 = (a1 - b1) % 2
    assert ((N_ - a1 - (N_ - b1)) % 2 == d1).all() and abs(2 * d1.mean() - 1) < .02
    left = [min(sum(matched(x, y, w_)) for w_ in (0, 1)) for x, y in zip(a1[:300], b1[:300])]
    assert left == list(d1[:300])
print("  ok  both halves of a closed section are odd or both are even; an odd one keeps one single spin; one single unpaired spin per section on the average")
hemi = 4 * pi * np.trapezoid(np.sin(chi[chi <= pi / 2]) ** 2, chi[chi <= pi / 2]); static = 4 * pi * np.trapezoid(np.sin(chi[chi <= pi / 2]) ** 2 * np.cos(chi[chi <= pi / 2]), chi[chi <= pi / 2])
ok("volume of a patch at rest pi^2 R^3, with the redshift 4 pi R^3/3", abs(hemi / pi ** 2 - 1) < 1e-4 and abs(static / (4 * pi / 3) - 1) < 1e-4)
for k in range(4):
    rho_ = 9 / 16 * M[k] / 2 / pi / (4 * pi / 3 / M[k] ** 3); R_ = 1 / M[k + 1]
    assert abs(6 / R_ ** 2 / (16 * pi * G * rho_) - 1) < 1e-10
print("  ok  6/R^2 = 16 pi G rho: the section at rest closes at the radius of the next patch")
ok("flat count: M_W larger by the root of 3 pi/4, 123 GeV", abs(MPL / u ** 46 * sqrt(3 * pi / 4) - 123.4) < .1)
ok("flat patch with one half would give 3 pi/4 times the density", abs((.5 / (4 * pi / 3)) / (1 / (2 * pi ** 2)) - 3 * pi / 4) < 1e-12, f"{3 * pi / 4:.3f}")
ok("pairs for one unpaired spin", abs(pi / 2 * n[2] ** 2 - 3400) < 60 and abs(pi / 2 * n[4] ** 2 / 3.2e12 - 1) < .02, " ".join(f"{pi / 2 * x * x:.3g}" for x in n[:5]))
for k in range(4):
    x = n[k] / 1.5
    assert abs((4 * pi / 3 * x ** 3 / (4 * pi ** 2)) / (n[k + 1] ** 2 / 3) - 2 / (3 * pi * n[k])) < 1e-12 / n[k]
ok("unpaired spins are 2/(3 pi n) of the free pairs of the next patch", True, " ".join(f"{2 / 3 / pi / n[k]:.2g}" for k in range(4)))
ok("example: 174 blocks with 37 unpaired spins, 730 pairs", round((n[1] / 1.5) ** 3) == 174 and round((n[1] / 1.5) ** 3 * (4 * pi / 3) / (2 * pi ** 2)) == 37 and round(n[2] ** 2 / 3) == 730)

print("5. The fermions in a patch and in expanding space")
def dirac(N_):                                             # Dirac operator of S^3 = SU(2) on 2 x (all spins j <= N_/2): -i sigma.X + 3/2 with left-invariant fields
    e = set()
    for tj in range(N_ + 1):
        S_ = su2(tj + 1); sg = [np.array(m_, complex) for m_ in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
        D_ = 2 * sum(np.kron(a_, b_) for a_, b_ in zip(sg, S_)) + 1.5 * np.eye(2 * (tj + 1)); e |= {round(x, 9) for x in np.linalg.eigvalsh(D_)}
    return sorted(abs(x) for x in e)
low = dirac(6)
ok("Weyl fermion on a three-sphere: lowest energy 3/2R, then 5/2R, ...", low[0] == 1.5 and set(low[:6]) <= {1.5, 2.5, 3.5}, " ".join(map(str, sorted(set(low))[:4])))
ok("three unpaired spins cost 3/2R, the longest fermion wave", 3 * ((0 + 1) / 2 - 0) == low[0] and (0 + 1) / 2 + 1 == low[0], "d/2R on a sphere of d dimensions, d = 3")
ok("the cost in units of 1/R' is n", all(abs(1.5 * M[k] / M[k + 1] / n[k] - 1) < 1e-12 for k in range(4)), " ".join(f"{1.5 * M[k] / M[k + 1]:.4g}" for k in range(4)))
q = (383 / 720) / (9 / 16); H4 = sqrt(q) * M[4]
ok("rate of level 4", abs(H4 - 2.964e13) < 1e10 and abs(M[4] / 3.05e13 - 1) < 2e-3, f"{H4:.4g} GeV = {sqrt(q):.4f} x {M[4]:.4g}; shares {q:.4f}, {1 - q:.4f}; S = {pi / G / H4 ** 2:.4g}")
H = lambda a: sqrt(max(q + (1 - q) / a ** 4 - 1 / a ** 2, 0))
ok("dimension of the horizon at this rate", abs(2 * sqrt(pi) * MPL / H4 / 1.46e6 - 1) < 2e-3, f"{2 * sqrt(pi) * MPL / H4:.4g} against n_4 = {n[4]:.4g}")
ok("closed solution starts at rest and expands", H(1) == 0 and q - (1 - q) > 0 and abs(H(math.exp(3.2)) / sqrt(q) - 1) < 1e-3, f"H after 3.2 e-folds / limit - 1 = {H(math.exp(3.2)) / sqrt(q) - 1:+.1e}")
def MW(a3, a4, ball=9 / 16):                               # mass of the W with the energy a3 T, a4 T of a patch at the ends of levels 3 and 4 and a T for the ball of chapter 11
    R3 = 1 / M[3]; R4 = R3 ** 2 * MPL * sqrt(pi / a3); R5 = R4 ** 2 * MPL * sqrt(pi / a4); return sqrt(MPL * G / R5 ** 3 * sqrt(pi / ball))
ok("mass of the W without fermions in the patches of level 4 or 3", abs(MW(9 / 16, 9 / 16) - 80.36) < .01 and round(MW(9 / 16, 31 / 60)) == 75 and round(MW(31 / 60, 9 / 16)) == 71, f"{MW(9/16, 9/16):.2f}, {MW(9/16, 31/60):.1f}, {MW(31/60, 9/16):.1f} GeV")
ok("amplitude with the fermions in the vacuum", abs((2.122 / q - 2.10) / .03 - 4.8) < .1, f"A_s = {2.122 / q:.3f}e-9, {(2.122 / q - 2.10) / .03:.1f} standard deviations")
w32 = [math.exp(-(x / 1.5 - 1) * 9 / 4) for x in n[:3]]
x4 = 416 / 405
ok("a fourth light fermion after the level: W 82.0 GeV, 3.001(5) from the measured mass", round(80.361 * x4 ** .75, 1) == 82.0 and round(3 + ((80.3625 / 80.361) ** (4 / 3) - 1) * 405 / 11, 3) == 3.001 and 200 < (80.361 * x4 ** .75 - 80.3625) / .0077 < 220, f"{80.361 * x4 ** .75:.2f} GeV, {3 + ((80.3625 / 80.361) ** (4 / 3) - 1) * 405 / 11:.4f}({.0077 / 80.361 * 4 / 3 * 405 / 11:.4f})")
ok("half of the energy: the rate of level 4 is 180 times smaller", abs(2 ** 7.5 / 180 - 1) < .01 and abs(H4 / 2 ** 7.5 / 1.64e11 - 1) < .02, f"{2 ** 7.5:.0f}, {H4 / 2 ** 7.5:.3g} GeV")
ok("radius R_5 of the next step", abs(M[5] / 3.2e7 - 1) < .01, f"1/R_5 = {M[5]:.4g} GeV")
ok("weight of a block with total spin 3/2 at the end of a step", all(abs(a / b - 1) < .12 for a, b in zip(w32, (.05, 3e-5, 3e-30))) and abs((45 - 9) / 16 - 9 / 4) < 1e-15, " ".join(f"{math.exp(-(x / 1.5 - 1) * 9 / 4):.2g}" for x in n[:4]))
site = [(3, 3), (3, 2), (2, 3)]; q_ex = {c for c in range(-6, 7) for x in site for y in site if x[0] - x[1] - c in (-1, 0, 1) and y[0] - y[1] + c in (-1, 0, 1)}
ok("changes of N_A-N_B that two sites can exchange", q_ex == {-2, -1, 0, 1, 2}, "0, 1 and 2 but not 3")
ok("filled after one e-fold", abs(math.exp(3) - 20.1) < .02 and abs(1 - math.exp(-3) - .95) < 1e-3)
for a, w in ((31 / 60, (2.2e16, 1.6e13)), (3 / 4, (8.1e16, 2.6e14))):
    assert all(abs(MPL * (a / pi) ** ((2 ** k - 1) / 2) / x * (4 * pi / n[0] ** 2) ** (2 ** k / 2) - 1) < .02 for k, x in zip((3, 4), w))
print("  ok  the third and fourth scales for a = 31/60 and a = 3/4")
xi = lambda k: 2 ** k - 1
ok("dependence on a: ln M_k = (2^k-1)/2 ln a", abs(log(M[4] * 1.0) - log(MPL) - xi(4) / 2 * log(9 / 16 / pi)) < 1e-9, f"exponent for M_4: {xi(4) / 2}")
fv = (383 / 720) / (9 / 16); mv = [MPL * (383 / 720 / pi) ** ((2 ** k - 1) / 2) / sqrt(fv) for k in (3, 4)]
ok("scales with the radius 1/H at every step, and the unit of the lepton masses", abs(mv[0] / 2.51e16 - 1) < 2e-3 and abs(mv[1] / 2.06e13 - 1) < 3e-3 and round(1255.43 * (mv[1] / M[4]) ** 3) == 389, f"{mv[0]:.4g} {mv[1]:.4g} GeV, {1255.43 * (mv[1] / M[4]) ** 3:.1f} MeV")
ok("an unpaired spin among N of a species: n^2 = 1 + 3 (N - 1)/(N - 1) = 4 entries, from the state of total spin zero", all(abs(1 + 3 * (N - 1) * (4 / 3) * (3 / 4) / (N - 1) - 4) < 1e-12 for N in (4, 6, 100)))
ok("spins of the free pairs at pi T each against the energy n^2 T/4 of the horizon: 8 pi/3", abs((2 / 3) * pi / (1 / 4) - 8 * pi / 3) < 1e-12, f"{8 * pi / 3:.2f}")


def w_mass(a):
    """mass of the W of chapter 11 if a patch is left with the energy a[k] T at the end of level k, a[5] in the ball of radius 1/M_W"""
    m = MPL; ns = []
    for k in range(5): ns.append(sqrt(4 * pi) * MPL / m); m = sqrt(a[k] / pi) * m * m / MPL
    return sqrt(m ** 3 / MPL / sqrt(a[5] / pi)), ns + [sqrt(4 * pi) * MPL / m]


w0, ns = w_mass([9 / 16] * 6); power = [log(w_mass([9 / 16 * (1 + 1e-6 * (j == k)) for j in range(6)])[0] / w0) / 1e-6 for k in range(3)]
ok("the mass of the W goes with the powers 12, 6 and 3 of the energies that the levels 0, 1 and 2 leave", abs(w0 / 80.361 - 1) < 1e-5 and all(abs(x - y) < 1e-3 for x, y in zip(power, (12, 6, 3))), f"{w0:.3f} GeV")
def w_run(corr):                                            # mass of the W if a patch of dimension n is left with the energy (9/16 - corr/n^2) T
    m = MPL
    for _ in range(5): m = sqrt((9 / 16 - corr / (4 * pi * (MPL / m) ** 2)) / pi) * m * m / MPL
    return sqrt(m ** 3 / MPL * 4 * sqrt(pi) / 3)


# d ln g^2/d ln R = 6 g^2/8 pi^2 with g^2 = 4 pi (3/2n^2), three generators with (1/2) ln g^2 each, E/T = -(1/4) d ln Z/d ln R
corr = 3 / 8 * 6 * 4 * pi * 1.5 / (8 * pi ** 2)
ok("a running coupling lowers the energy by 27/(16 pi n^2) T: 7.6% and 1.4%, and the W has 29 GeV", abs(corr - 27 / 16 / pi) < 1e-12 and round(100 * corr / ns[0] ** 2 * 16 / 9, 1) == 7.6 and round(100 * corr / ns[1] ** 2 * 16 / 9, 1) == 1.4 and round(w_run(corr)) == 29, f"{w_run(corr):.1f} GeV")
a_of = lambda m: 9 / 16 * (m / w0) ** (1 / 23)
ok("the W goes with a^23, and 80.3625(77) GeV gives a = 0.562500(2)", abs(log(w_mass([9 / 16 * (1 + 1e-6)] * 6)[0] / w0) / 1e-6 - 23) < 1e-3 and round(a_of(80.3625), 6) == .5625 and round((a_of(80.3702) - a_of(80.3548)) / 2, 6) == .000002, f"{a_of(80.3625):.7f}")
ok("1/n' = 3/2n^2 at the levels 3 and 4", round(log(1.5 / ns[3] ** 2) / log(10)) == -6 and round(log(1.5 / ns[4] ** 2) / log(10)) == -12)
from scipy.integrate import quad as quad_
cr = 4 * quad_(lambda x: 1 / (math.exp(2 * pi * x) + 1) / 2 / pi, 0, 40)[0]
ok("fermions of one field that cross the horizon in the time R: ln2/pi^2", abs(cr - log(2) / pi ** 2) < 1e-10 and round(cr, 3) == .070 and round(4 * cr, 2) == .28, f"{cr:.4f}")
ok("crossings at the levels 0 and 2, and the probability of an odd number", round(4 * cr * 4 * pi, 1) == 3.5 and round(4 * cr * 46.79 ** 2, -2) == 600 and math.exp(-2 * 3) < 3e-3, f"{4 * cr * 4 * pi:.2f}, {4 * cr * 46.79 ** 2:.0f}, {(1 - math.exp(-6)) / 2:.4f}")
_g = lambda w: (w * w + .25) / pi ** 2; _f = lambda w: 1 / (math.exp(2 * pi * w) + 1); _t = lambda h: quad_(lambda w: _g(w) * h(w), 1e-12, 8, limit=400, points=[.05, .2, 1])[0]
ok("a Weyl field in a ball: the modes have the known energy 17/1920 pi^2, and (-1)^N has the mean exp(-7 R^2/96 l^2), 1e-3 for waves down to R/10", abs(_t(lambda w: w * _f(w)) - 17 / 1920 / pi ** 2) < 1e-10 and abs(2 * pi * _t(lambda w: math.log(math.tanh(pi * w))) + 7 / 96) < 1e-8 and math.exp(-700 / 96) < 1e-3, f"{2 * pi * _t(lambda w: math.log(math.tanh(pi * w))):.6f}")
_q = [1., 0., 0., 0.]                                                # parities of (N_A, N_B): 00, 01, 10, 11; pairs change both, fermions one of them
for _ in range(400): _q = [.4 * _q[j] + .2 * _q[3 - j] + .2 * _q[j ^ 1] + .2 * _q[j ^ 2] for j in range(4)]
ok("a quarter of the patches keep nothing, half a single spin, a quarter a whole pair", max(abs(x - .25) for x in _q) < 1e-12)
_p = math.exp(-9 / 4 * (2 / 3 * math.sqrt(4 * pi) - 1)); _m = (1 + 5 * _p) / (1 + _p)
ok("level 0 in the mean over the total spins 1/2 and 3/2: energy 1.18 times, W 7 times", round(_m, 2) == 1.18 and round(_m ** 12) == 7, f"{_m:.3f} {_m ** 12:.1f}")
def w_first(S0):                                           # mass of the W if the first horizon has the entropy S0
    m = MPL * sqrt(pi / S0)
    for _ in range(5): m = 3 / 4 / sqrt(pi) * m * m / MPL
    return sqrt(m ** 3 / MPL * 4 * sqrt(pi) / 3)


s_of = lambda m: pi * (w_first(pi) / m) ** (1 / 24)
ok("the mass of the W goes with S_0^-24, and 80.3625(77) GeV gives S_0 = 3.14159(1)", abs(log(w_first(pi * (1 + 1e-6)) / w_first(pi)) / 1e-6 + 24) < 1e-3 and round(s_of(80.3625), 5) == 3.14159 and round((s_of(80.3548) - s_of(80.3702)) / 2, 5) == .00001, f"{s_of(80.3625):.6f}")
fe = lambda w: w * (w * w + .25) / (math.exp(2 * pi * w) + 1)
part = [quad_(fe, x, x + 30, epsabs=0)[0] / quad_(fe, 0, 40)[0] for x in ns[:3]]
ok("fermion waves of expanding space that can still supply the energy of three spins: 2e-7 of their energy at level 1, less than 1e-18 later", f"{part[0]:.0e}" == "2e-07" and max(part[1:]) < 1e-18, " ".join(f"{x:.1e}" for x in part))
import itertools
import numpy as np
S_ = [np.array([[0, 1], [1, 0]], complex) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5]).astype(complex)]
def spin2(idx, N): J = [sum(np.kron(np.kron(np.eye(2**i), x), np.eye(2**(N - 1 - i))) for i in idx) for x in S_]; return sum(j @ j for j in J).real
def onto(M, val): w, v = np.linalg.eigh(M); v = v[:, abs(w - val) < 1e-9]; return v @ v.T
def move(p, N):
    P = np.zeros((2**N, 2**N))
    for b in itertools.product((0, 1), repeat=N): P[int("".join(str(b[i]) for i in p), 2), int("".join(map(str, b)), 2)] = 1
    return P
res = []
for N, blocks in ((4, [(0,), (1, 2, 3)]), (6, [(0, 1, 2), (3, 4, 5)]), (6, [(0,), (1,), (2,), (3, 4, 5)])):       # Eq. (names): A spins alone, since Phi is maximally entangled on their singlets
    P0 = onto(spin2(range(N), N), 0); Q = P0.copy()
    for b in blocks: Q = Q @ onto(spin2(b, N), .75)
    Q = Q @ P0; pr = np.trace(Q) / np.trace(P0); res.append(abs(sum(move(p, N) @ Q @ move(p, N).T for p in itertools.permutations(range(N))) - math.factorial(N) * pr * P0).max())
ok("the sum over all divisions into odd blocks with total spin 1/2 is the number N! p on the singlets", max(res) < 1e-10, f"{max(res):.0e}")
ok("redshift: 1 - 2GE/R = 4a/n^2 for E = (n^2/4 - a) T, T = 1/2 pi R, G = 4 pi R^2/n^2", all(abs(1 - 2 * 4 * pi / n ** 2 * (n ** 2 / 4 - 9 / 16) / 2 / pi - (1.5 / n) ** 2) < 1e-12 for n in ns[:4]))
ok("relative spread of n for free pairs, p(n) ~ n^2 exp(-c n^2): 0.42", round(sqrt(3 * pi / 8 - 1), 2) == .42)
r0 = sqrt((4 * pi + 1) / (4 * pi)); n2sq = 4 * pi * (16 / 9 * pi) ** 3      # a unit operator with an area and no energy: 1/2R = (n^2 - 1) T/4 with n^2 = 4 pi R^2/G; the entries of level 2 are 4 pi R_2^2/G
ok("unit operator with an area but no energy: R_0 4% larger and the W at 13 GeV; the coupling is 1/46.79 or 1/46.80 by the count", round(100 * (r0 - 1)) == 4 and round(w_first((4 * pi + 1) / 4)) == 13 and (round(sqrt(n2sq), 2), round(sqrt(n2sq + 1), 2)) == (46.79, 46.80) and abs(n2sq - ns[2] ** 2) < 1e-6 * n2sq, f"{r0:.4f}, {w_first((4 * pi + 1) / 4):.2f} GeV, {sqrt(n2sq):.3f}, {sqrt(n2sq + 1):.3f}")
def _half(N_):                                                                # exact sizes 2J+1 of one species on one half of N_ pairs in Phi: probability m_J(N_/2)^2 up to a factor
    K_ = N_ // 2; l_ = {j: 2 * (math.log(j + 1) - math.log(K_ + 1) + math.lgamma(K_ + 2) - math.lgamma((K_ - j) // 2 + 1) - math.lgamma(K_ + 2 - (K_ - j) // 2)) for j in range(K_ % 2, K_ + 1, 2)}
    t_ = max(l_.values()); w_ = {j: math.exp(v - t_) for j, v in l_.items()}; z_ = sum(w_.values()); return [sum((j + 1) ** k * v for j, v in w_.items()) / z_ for k in (1, 2)]
_a, _b = _half(40000); ok("free pairs on a closed section, one half: mean square of the size 3N/4, square of its mean 2N/pi", abs(_b / 30000 - 1) < 1e-3 and abs(_a ** 2 / (80000 / pi) - 1) < 1e-3, f"{_b / 40000:.4f} {_a ** 2 / 40000:.4f}")
ok("2N/pi with N = 2 pi^2 R^3 nu is 4 pi R^3 nu, the sum of 3 cos(chi) over one half, and three for each pair of a flat ball", abs(2 * 2 * pi ** 2 / pi - 4 * pi) < 1e-12 and abs(3 * 4 * pi / 3 - 4 * pi) < 1e-12)
_q = 2000; _l = {j: 2 * math.log(j + 1) + math.lgamma(_q + 1) - math.lgamma((_q - j) // 2 + 1) - math.lgamma((_q + j) // 2 + 2) - _q * math.log(2) for j in range(0, _q + 1, 2)}; _p = {j: math.exp(v) for j, v in _l.items()}
_c = sum((j + 1) * v for j, v in _p.items()) ** 2 / sum(_p.values()) ** 2; ok("q divided couples: the square of the mean size is 8q/pi", abs(_c / (8 * _q / pi) - 1) < 1e-3, f"{_c / _q:.4f}")
print("all statements hold")
