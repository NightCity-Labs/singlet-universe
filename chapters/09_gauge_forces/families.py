"""The three families on explicit spins: python3 families.py (a second)

a: the passing spin f; b, 1, 2, 3: the spins of the same species in the whole pairs of the two sites X = (b, 1) and Y = (2, 3) at its ends.
(I)  a and b in a triplet.   (II)  b, 1, 2, 3 with total spin 1.   Both with total spin 1/2 of all five.
Sections 1 to 4 compare (I) and (II), section 5 derives (II) from one exchange (Theorem 1 of the chapter).
"""
import itertools
from functools import reduce
from math import comb, sqrt
import numpy as np


def ok(name, cond, note=""):
    if not cond: raise AssertionError(name)
    print(f"  ok  {name}  {note}")


def su2(d):
    m = np.arange(d - 1, -d, -2) / 2; j = (d - 1) / 2; p = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    return [(p + p.T) / 2, (p - p.T) / 2j, np.diag(m).astype(complex)]


def ops(dims): return [[reduce(np.kron, [su2(d)[i] if q == k else np.eye(e) for q, e in enumerate(dims)]) for i in range(3)] for k, d in enumerate(dims)]
dot = lambda a, b: sum(x @ y for x, y in zip(a, b))
tot = lambda S, ks: [sum(S[k][i] for k in ks) for i in range(3)]


def ways(dims, J):
    """states of total spin J with the largest z component, one for each way"""
    S = ops(dims); T = tot(S, range(len(dims))); w, U = np.linalg.eigh(dot(T, T) + 1e-3 * T[2]); return S, U[:, abs(w - J * (J + 1) - 1e-3 * J) < 1e-6]


print("1. How many ways")
mult = lambda k, t: 0 if (k - t) % 2 or t > k or t < 0 else comb(k, (k - t) // 2) - (comb(k, (k - t) // 2 - 1) if (k - t) // 2 else 0)
for N, want in ((1, 1), (3, 3), (5, 9)):
    n = mult(N, 1) + (mult(N, 3)); 
    if N < 5: assert ways([3] + [2] * N, .5)[1].shape[1] == n
    ok(f"spin 1 and {N} spins 1/2, total spin 1/2", n == want, f"{n} ways; the {N} spins alone have {mult(N, 1)}")
S, V = ways([2] * 5, .5); X = lambda o: V.conj().T @ o @ V
P = lambda x, y: X(.5 * np.eye(32) + 2 * dot(S[x], S[y]))
sing = (np.eye(5) - P(0, 1)) / 2; trip = np.eye(5) - sing
ok("five spins with total spin 1/2: five ways, two with a and b in a singlet and three in a triplet", V.shape[1] == 5 and round(np.trace(sing).real) == 2)
T4 = tot(S, (1, 2, 3, 4)); w, U = np.linalg.eigh(X(dot(T4, T4))); II = U[:, abs(w - 2) < 1e-8]; ok("b, 1, 2, 3 with total spin 1: three ways, with total spin 0: two", II.shape[1] == 3 and (abs(w) < 1e-8).sum() == 2)

print("2. Energy")
E = sum(P(x, y) - .5 * np.eye(5) for x, y in itertools.combinations(range(5), 2)); e = np.linalg.eigvalsh(E)
ok("equal couplings: the five ways have one energy", np.ptp(e) < 1e-9, f"{e[0]:.3f}/R, that of the closed pair ab (-1.5) and three spins with total spin 1/2 (-1.5)")
S1, V1 = ways([3, 2, 2, 2], .5); L = tot(S1, (1, 2, 3)); c = np.linalg.eigvalsh(V1.conj().T @ (2 * (np.eye(24) + dot(S1[0], L)) + 2 * sum(dot(S1[x], S1[y]) for x, y in ((1, 2), (1, 3), (2, 3)))) @ V1)
ok("mass 2/R of the triplet mode, 2(1 + S.L)/R, with the exchange energy of the three spins: no cost in all three ways", np.allclose(c, -1.5))

print("3. The two spaces")
def positions(B0):
    """the two orthonormal bases |j> of a three-dimensional space on which the exchanges of the sites act as on three positions"""
    p = lambda x, y: B0.conj().T @ P(x, y) @ B0; q, W = np.linalg.eigh(p(2, 3) + p(3, 4) + p(2, 4)); s, D = W[:, 2], W[:, :2]; v = []
    for k, l in ((3, 4), (2, 4), (2, 3)): v.append(D @ np.linalg.eigh(D.conj().T @ p(k, l) @ D)[1][:, 1])
    v = [v[0]] + [-x * np.conj(np.vdot(v[0], x)) / abs(np.vdot(v[0], x)) for x in v[1:]]
    return [B0 @ np.array([s / sqrt(3) + g * sqrt(2 / 3) * x for x in v]).T for g in (1, -1)]
q, W = np.linalg.eigh(trip); I = W[:, q > .5]; sv = np.linalg.svd(II.conj().T @ I, compute_uv=False)
ok("overlap of the two spaces: 1 for the state that is alike on the positions, 1/2 for the other two", np.allclose(sv, [1, .5, .5]))
ex = np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]]); B2, = [B for B in positions(II) if np.allclose(B.conj().T @ P(1, 2) @ B, ex)]
ok("basis |j> of (II): the exchange of b with the position 1 keeps |1> and takes |2> to -|3>, as in leptons", np.allclose(B2.conj().T @ B2, np.eye(3)))
B1, = [B for B in positions(I) if abs(np.diag(B2.conj().T @ B)).max() < 1e-9]; O = B2.conj().T @ B1; O = O / (O[0, 1] / abs(O[0, 1]))
ok("overlap <k|j) with a basis |j) of (I): 1/2 for k different from j and 0 for k = j", np.allclose(O, (np.ones((3, 3)) - np.eye(3)) / 2))
ok("  so its rows add up to one, and it has an inverse", np.allclose(O.sum(1), 1) and abs(np.linalg.det(O) - .25) < 1e-9)
ok("(II) is kept by all exchanges of b with the positions, (I) is not", all(np.allclose((np.eye(5) - II @ II.conj().T) @ P(1, k) @ II, 0) for k in (2, 3, 4)) and np.linalg.norm(sing @ P(1, 2) @ I) > .1)
print("4. Why")
def linked(x, y, k, l, r):
    """projector on: x,y in a triplet, k,l in a triplet, the four with total spin 1, and with the spin r total spin 1/2"""
    A, B, C = X(dot(tot(S, (x, y)), tot(S, (x, y)))), X(dot(tot(S, (k, l)), tot(S, (k, l)))), X(dot(tot(S, (x, y, k, l)), tot(S, (x, y, k, l))))
    w, U = np.linalg.eigh(100 * A + 10 * B + C); s = abs(w - 222) < 1e-7; assert s.sum() == 1; return U[:, s] @ U[:, s].conj().T
a, b = 0, 1; pos = (2, 3, 4); rest = lambda j: [k for k in pos if k != j]
ok("|j) of (I): a,b in a triplet, the two other positions in a triplet, together spin 1, and j left over", all(np.allclose(linked(a, b, *rest(j), j), np.outer(B1[:, n], B1[:, n].conj())) for n, j in enumerate(pos)))
ok("|j> of (II): b and j in a triplet, the two other positions in a triplet, together spin 1, and a left over", all(np.allclose(linked(b, j, *rest(j), a), np.outer(B2[:, n], B2[:, n].conj())) for n, j in enumerate(pos)))
ph = [np.vdot(B2[:, n], P(a, j) @ B1[:, n]) for n, j in enumerate(pos)]
ok("the exchange of a with the spin at the position j takes |j) to |j>, with one phase for all j", np.allclose(np.abs(ph), 1) and np.allclose(ph, ph[0]))
S3, V3 = ways([2] * 5, 1.5); e3 = np.linalg.eigvalsh(V3.conj().T @ sum(2 * dot(S3[x], S3[y]) for x, y in itertools.combinations(range(5), 2)) @ V3)
ok("total spin 3/2 lies 3/R higher", np.allclose(e3 - e[0], 3))
print("5. One exchange")
four = (1, 2, 3, 4); zero = U[:, abs(w) < 1e-8]; sg = np.array([0, 1, -1, 0]) / sqrt(2); pauli = [np.eye(2)] + [2 * x for x in su2(2)]
ok("P = 1/2 sum of sigma_I x sigma_I, I = 4 (unit operator) and 1, 2, 3", np.allclose(sum(np.kron(x, x) for x in pauli) / 2, np.eye(4)[[0, 2, 1, 3]]))
bell = np.array([np.kron(x, np.eye(2)) @ sg for x in pauli]); ok("  sigma_I on one spin of a singlet pair: the singlet for the unit operator, three triplet states for the others", np.allclose(bell.conj() @ bell.T, np.eye(4)))
st = [2 * X(dot(S[0], S[k])) @ zero for k in four]; Pz = zero @ zero.conj().T
ok("on four spins with total spin 0 the triplet part leads to total spin 1 only, with probability 3/4", all(np.allclose(Pz @ x, 0) and np.allclose(x.conj().T @ x, .75 * np.eye(2)) for x in st))
ok("  the unit part keeps them closed, with probability 1/4", all(np.allclose(Pz @ P(0, k) @ zero, zero / 2) for k in four))
A = np.concatenate([II.conj().T @ x for x in st], 1); ok("  summed over the four spins and the two closed ways the three states are reached alike", np.allclose(A @ A.conj().T, 2 * np.eye(3)))
ok("ways of total spin 1 for the spins of 2, 4, 6 whole pairs", [mult(n, 2) for n in (2, 4, 6)] == [1, 3, 9])
print("6. A quantum between two sites X and Y")
sz = lambda ks: X(dot(tot(S, ks), tot(S, ks)))
def common(ops, vals):
    M = sum((o - v * np.eye(len(o))) @ (o - v * np.eye(len(o))) for o, v in zip(ops, vals)); w_, U_ = np.linalg.eigh(M); return U_[:, abs(w_) < 1e-8]
def span(vs, ops):
    B_ = vs
    while True:
        u, s_, _ = np.linalg.svd(np.concatenate([B_] + [o @ B_ for o in ops], 1), full_matrices=False); N_ = u[:, s_ > 1e-8]
        if N_.shape[1] == B_.shape[1]: return N_
        B_ = N_
ss = lambda k, l: 2 * X(dot(S[k], S[l])); vac = common([sz((1, 2)), sz((3, 4))], [0, 0]); aX, aY = ss(0, 1) @ vac, ss(0, 3) @ vac; nX, nY = aX / np.linalg.norm(aX), aY / np.linalg.norm(aY); XY = common([sz((1, 2)), sz((3, 4)), sz(four)], [2, 2, 2])
ok("both sites in singlets: one state; equal coupling to both spins of a singlet vanishes", vac.shape[1] == 1 and np.allclose((ss(0, 1) + ss(0, 2)) @ vac, 0))
ok("the triplet part at X or at Y: total spin 1, orthogonal, with probability 3/4", np.allclose(II @ II.conj().T @ aX, aX) and np.allclose(II @ II.conj().T @ aY, aY) and abs(np.vdot(aX, aY)) < 1e-12 and abs(np.vdot(aX, aX) - .75) < 1e-12)
ok("P_xy |X> = 1/2 |X> +- 1/2 |Y> +- 1/sqrt2 |XY>, Eq. (sites3)", all(np.allclose([abs(np.vdot(z, P(x, y) @ nX)) for z in (nX, nY, XY)], [.5, .5, 1 / sqrt(2)]) for x in (1, 2) for y in (3, 4)))
W = span(aX, [P(x, y) for x in (1, 2) for y in (3, 4)]); ok("exchanges between the two sites take |X> into three states, which are the space (II)", W.shape[1] == 3 and np.allclose(W @ W.conj().T, II @ II.conj().T))
ok("five states of total spin 1/2, fewer than 2 x 3", len(vac) == 5)
def pairing(x, y, k, l, s):
    A_, B_, C_ = (X(dot(tot(S, t), tot(S, t))) for t in ((x, y), (k, l), (x, y, k, l))); w_, U_ = np.linalg.eigh(100 * A_ + 10 * B_ + C_); return U_[:, abs(w_ - 222 * s) < 1e-7][:, 0]
fr = np.array([pairing(0, 1, *[k for k in (2, 3, 4) if k != j], s) for j in (2, 3, 4) for s in (1, 0)]).T; to = np.array([P(0, j) @ fr[:, 2 * n + i] for n, j in enumerate((2, 3, 4)) for i in (0, 1)]).T
ok("(I) and (II) are related by one unitary map on all five ways, singlet of a,b to total spin 0 of the four", np.allclose(fr.conj().T @ fr, to.conj().T @ to) and np.allclose(II.conj().T @ to[:, 1::2], 0))
print("6b. The two other states")
fx = sum(X(dot(S[0], S[k])) for k in four); zz = zero
ok("sum over the four spins of s_f.s_x: -1 on the three states, 0 on the two", np.allclose(II.conj().T @ fx @ II, -np.eye(3)) and np.allclose(zz.conj().T @ fx @ zz, 0))
W0 = span(vac, [P(a_, b_) for a_, b_ in ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))]); ok("exchanges among the four spins alone lead from the singlets of the sites to the two states and no further", W0.shape[1] == 2 and np.allclose(W0 @ W0.conj().T, zz @ zz.conj().T))
ok("no fourth family: between the two states every exchange of f with a spin of the sites is the number 1/2, so P_fx - P_fy = 0", all(np.allclose(zz.conj().T @ P(0, k) @ zz, .5 * np.eye(2)) for k in four))
dXY = P(0, 1) + P(0, 2) - P(0, 3) - P(0, 4); ok("  on the three states the difference between the sites has the values 2, 0, -2", np.allclose(np.linalg.eigvalsh(II.conj().T @ dXY @ II), [-2, 0, 2]))
ok("  charge 3 of the singlet mode with one spin in all: (N_A, N_B) = (2, -1) = (0, 1) + (2, 0) - (0, 2)", [(a_, b_) for a_ in range(-4, 5) for b_ in range(-4, 5) if a_ + b_ == 1 and a_ - b_ == 3] == [(2, -1)])
print("6c. Motion: a common rotation of the five spins")
Tz = tot(S, range(5)); wT, UT = np.linalg.eigh(dot(Tz, Tz) + 10 * dot(tot(S, four), tot(S, four)) + 1e-3 * Tz[2]); up_ = UT[:, abs(wT - 20.75 - 5e-4) < 1e-6]; dn_ = (Tz[0] - 1j * Tz[1]) @ up_; Bf = np.hstack([up_, dn_]); rg = np.random.default_rng(4); worst = 0
for _ in range(5):
    n_ = rg.normal(size=3); rot = lambda H_: (lambda e_, v_: (v_ * np.exp(-1j * e_)) @ v_.conj().T)(*np.linalg.eigh(H_)); worst = max(worst, np.abs(Bf.conj().T @ rot(sum(x * y for x, y in zip(n_, Tz))) @ Bf - np.kron(rot(sum(x * y for x, y in zip(n_, su2(2)))), np.eye(3))).max())
ok("it is the rotation of one spin 1/2 and leaves the family unchanged", up_.shape[1] == 3 and worst < 1e-9)
print("7. Energies of the modes, in units of 1/R, with the exchange interaction 2 s.s'")
Uni = to @ np.linalg.pinv(fr); Eab = 2 * X(dot(S[0], S[1])) + 1.5 * np.eye(5); J4 = sz(four)
ok("the map of section 6 takes the energy of two ends, 0 for the singlet and 2 for the triplet, into J(J+1) of the four spins", np.allclose(Uni @ Eab @ Uni.conj().T, J4) and np.allclose(np.linalg.eigvalsh(Eab), [0, 0, 2, 2, 2]))
ok("equal coupling of f takes it back: J(J+1) + 2 s_f.J = 0 on all five states", np.allclose(J4 + sum(ss(0, k) for k in four), 0))
def cost(n, pairs_):
    T_ = [[np.kron(np.kron(np.eye(2 ** k), x), np.eye(2 ** (n - k - 1))) for x in su2(2)] for k in range(n)]; H_ = sum(j_ * sum(x @ y for x, y in zip(T_[k], T_[l])) for k, l, j_ in pairs_); w_, U_ = np.linalg.eigh(H_); G_ = U_[:, abs(w_ - w_[0]) < 1e-9]
    return [np.trace(G_.conj().T @ (2 * x) @ H_ @ (2 * x) @ G_).real / G_.shape[1] - w_[0] for x in T_[0]]
ok("a Pauli matrix on one spin costs 2 for 2, 4, 6 spins with equal couplings and total spin 0", all(np.allclose(cost(n, [(k, l, 2) for k in range(n) for l in range(k)]), 2) for n in (2, 4, 6)))
ok("  and the full coupling 7 for a spin in a singlet, beside another singlet and an unpaired spin", np.allclose(cost(5, [(0, 1, 7), (2, 3, 7)]), 7))
# f and the four spins (total spin 1, together 1/2) as one block: Phi of 8 pairs, species B, conditioned on a superposition of families; a subsystem of the five and two others
from scipy.linalg import expm
rg = np.random.default_rng(4); s1 = [np.array(m) for m in su2(2)]
at = lambda x, k, n: np.kron(np.kron(np.eye(2 ** k), x), np.eye(2 ** (n - k - 1))); total = lambda n, S_: [sum(at(x, k, n) for k in S_) for x in s1]; sq = lambda v: sum(x @ x for x in v)
sw = lambda a, b, n: .5 * np.eye(2 ** n) + 2 * sum(at(x, a, n) @ at(x, b, n) for x in s1); mean = lambda A, x: (x.conj() @ A @ x).real
J5 = total(5, range(5)); e_, v_ = np.linalg.eigh(100 * sq(J5) + 10 * sq(total(5, range(1, 5))) + 1.3 * sw(1, 2, 5) + .7 * sw(2, 3, 5) + .31 * sw(3, 4, 5) + 1e-3 * J5[2])
up = [v_[:, k] for k in range(32) if abs(mean(sq(J5), v_[:, k]) - .75) < 1e-6 and abs(mean(sq(total(5, range(1, 5))), v_[:, k]) - 2) < 1e-6 and mean(J5[2], v_[:, k]) > 0]
c_ = rg.normal(size=3) + 1j * rg.normal(size=3); u_ = sum(a * x for a, x in zip(c_ / np.linalg.norm(c_), up)); F_ = np.array([u_, (J5[0] - 1j * J5[1]) @ u_]).T; Pf = np.kron(F_ @ F_.conj().T, np.eye(4))
e_, v_ = np.linalg.eigh(sq(total(8, range(8)))); W_ = v_[:, e_ < 1e-9]; R_ = np.kron(F_ @ F_.conj().T, np.eye(8)) @ W_; r_ = R_ @ R_.conj().T; r_ = np.einsum('aibi->ab', (r_ / np.trace(r_)).reshape(128, 2, 128, 2))
w_, x_ = np.linalg.eigh(r_); g_ = w_ > 1e-11; K_ = (x_[:, g_] * -np.log(w_[g_])) @ x_[:, g_].conj().T; out = [np.kron(np.eye(32), t) for t in total(2, range(2))]; J7 = [np.kron(x, np.eye(4)) for x in J5]
B_ = np.array([(Pf @ z).ravel() for z in (np.eye(128), sum(a @ b for a, b in zip(J7, out)), sq(out))]).T; dev = abs(B_ @ np.linalg.lstsq(B_, K_.ravel(), rcond=None)[0] - K_.ravel()).max()
ok("the generator of a subsystem contains the five spins of a fermion only through their total spin", len(up) == 3 and dev < 1e-9, f"{dev:.0e}")
fS = sum(at(x, 0, 7) @ sum(at(x, k, 7) for k in range(1, 5)) for x in s1); psi = np.kron(F_[:, 0], rg.normal(size=4) + 1j * rg.normal(size=4)); psi /= np.linalg.norm(psi); evo = [expm(-1j * K_ * t) @ psi for t in (.7, 2, 5)]
ok("  the family and the correlation -1 of f with the four stay, while the direction of the spin changes", all(abs(mean(fS, q) + 1) < 1e-9 and abs(mean(Pf, q) - 1) < 1e-9 for q in evo) and abs(mean(J7[2], evo[1]) - .5) > .1)
alone = expm(-2j * sum(at(x, 0, 7) @ at(x, 5, 7) for x in s1)) @ psi
ok("  an exchange of f alone with a spin outside would destroy both", mean(fS, alone) > -.5 and mean(Pf, alone) < .7, f"{mean(fS, alone):.2f}, {mean(Pf, alone):.2f}")
print("all statements hold")
