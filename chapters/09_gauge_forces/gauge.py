"""Every number and every algebraic step of chapter.tex, recomputed: python3 gauge.py (some seconds)

Spins are followed explicitly for up to 8 pairs, the field theory by its charges, traces and mass matrices.
Stops at the first statement that fails.
"""
import itertools, math
from math import comb, pi, sqrt
import numpy as np
from gauge_field import su2, S2

rng = np.random.default_rng(9)
MPL = 1.220890e19                                          # GeV


def ok(name, cond, note=""):
    if not cond:
        raise AssertionError(name)
    print(f"  ok  {name}  {note}")


def spin(a, N):
    return [np.kron(np.kron(np.eye(2 ** a), s), np.eye(2 ** (N - a - 1))) for s in S2]


def swap(a, b, N):
    idx = np.arange(2 ** N); ba, bb = (idx >> (N - 1 - a)) & 1, (idx >> (N - 1 - b)) & 1
    P = np.zeros((2 ** N, 2 ** N)); P[idx ^ ((ba ^ bb) << (N - 1 - a)) ^ ((ba ^ bb) << (N - 1 - b)), idx] = 1
    return P


def mult(k, twoj):
    if (k - twoj) % 2 or twoj > k or twoj < 0:
        return 0
    m = (k - twoj) // 2
    return comb(k, m) - (comb(k, m - 1) if m else 0)


w = lambda N: mult(N, N % 2)                               # states of N spins with the lowest total spin
En = lambda N: .5 * ((N % 2) * .75 - .75 * N)              # sum of s_a.s_b over the pairs of N spins at the lowest total spin

print("1. The sites")
ok("multiplicities of the lowest spin, N = 1 to 7", [w(N) for N in range(1, 8)] == [1, 1, 2, 2, 5, 5, 14])
ok("exchange energies, N = 0 to 5", [En(N) for N in range(6)] == [0, 0, -.75, -.75, -1.5, -1.5])
for N in (2, 3, 4, 5):
    H = sum(spin(a, N)[i] @ spin(b, N)[i] for a in range(N) for b in range(a + 1, N) for i in range(3))
    e = np.linalg.eigvalsh(H); assert abs(e[0] - En(N)) < 1e-9 and (abs(e - e[0]) < 1e-9).sum() == w(N) * (N % 2 + 1)
print("  ok  the same from the spins, with the degeneracy (2J+1) w_N")
n2 = 1.5 * (16 * pi / 9) ** 2; r2 = 3 * n2 / 8 / pi
ok("n_2 = 128 pi^2/27, energy of a patch of level 2 in unpaired spins of level 3", abs(n2 - 128 * pi ** 2 / 27) < 1e-12, f"{n2:.4f}, {r2:.4f}")
nk = [2 * sqrt(pi)]
for _ in range(3): nk.append(nk[-1] ** 2 / 1.5)
rk = [3 * x / 8 / pi for x in nk]
ok("r_k = 0.42, 1, 5.585, 174", abs(rk[0] - .4231) < 1e-4 and abs(rk[1] - 1) < 1e-12 and abs(rk[2] - 5.585) < 1e-3 and abs(rk[3] - 174.2) < .1, " ".join(f"{x:.4g}" for x in rk))
ok("couples for which the energy is sufficient, with an unpaired spin and without: 0, 0, 1, 43", [max(0, math.floor((x - 1) / 4 + 1e-12)) for x in rk] == [0, 0, 1, 43] and [math.floor(x / 4) for x in rk] == [0, 0, 1, 43])
ok("the three types of sites have the same exchange energy", En(3) + En(3) == En(3) + En(2) == -1.5)
cat = lambda k: comb(2 * k, k) // (k + 1)
ok("w_2k = C_k, w_2k+1 = C_k+1", all(w(2 * k) == cat(k) and w(2 * k + 1) == cat(k + 1) for k in range(8)))
def fermions(sites):
    """for each site type (N_A,N_B) of equal exchange energy: internal states, fundamental minus antifundamental, sum, over all left-handed fermions"""
    D = {s: w(s[0]) * w(s[1]) for s in sites}; q_ = {s: s[0] - s[1] for s in sites}; out = {}
    for s in sites:
        up = sum(D[x] for c in (1, 1, 1, -3) for x in sites if q_[s] - q_[x] + c == 0); dn = sum(D[x] for c in (1, 1, 1, -3) for x in sites if q_[x] - q_[s] + c == 0)
        out[s] = (D[s], up - dn, up + dn)
    return out
for z in range(7):                                              # z couples with unpaired spins, all quanta that conserve the numbers
    out = fermions([(2 * z + 1, 2 * z + 1), (2 * z + 1, 2 * z), (2 * z, 2 * z + 1)]); F, L, R_ = (out[x] for x in ((2 * z + 1, 2 * z + 1), (2 * z + 1, 2 * z), (2 * z, 2 * z + 1)))
    assert F[:2] == (cat(z + 1) ** 2, 0) and L[:2] == (cat(z + 1) * cat(z), -3 * F[0]) and R_[:2] == (L[0], 3 * F[0]) and (z < 2 or L[0] >= 10)
    if z == 2: assert (F[0], L[0], L[1]) == (25, 10, -75)
print("  ok  cubic anomaly of the types L and R, -3 n_F and 3 n_F, with 10 internal states or more for two couples or more")
tab = fermions([(3, 3), (3, 2), (2, 3)])
ok("the sites (3,3), (3,2), (2,3): no anomaly", tab[(3, 3)][:2] == (4, 0) and tab[(3, 2)] == (2, -12, 12) and tab[(2, 3)] == (2, 12, 12))
ok("with the site (2,2) each SU(2) would have 15 doublets", fermions([(3, 3), (3, 2), (2, 3), (2, 2)])[(3, 2)][2] == 15)

print("2. The internal states")
# state of three A and three B spins in Phi of 8 pairs, projected on total spin 1/2 each
Npair = 6
J2 = sum(sum(spin(a, Npair)[i] for a in range(Npair)) @ sum(spin(a, Npair)[i] for a in range(Npair)) for i in range(3)).real
ew, ev = np.linalg.eigh(J2); V = ev[:, abs(ew) < 1e-6]                       # singlets of the A spins; Phi = sum_mu |mu>|mu>/sqrt d
def basis_m3():
    """two orthonormal multiplicity states of three spins with J = 1/2, each for m = +1/2 and -1/2: array [way, m, 8]"""
    u, d = np.eye(2); k3 = lambda a, b, c: np.kron(np.kron(a, b), c)
    b1 = [(k3(u, d, x) - k3(d, u, x)) / sqrt(2) for x in (u, d)]
    b2 = [(2 * k3(u, u, d) - k3(u, d, u) - k3(d, u, u)) / sqrt(6), -(2 * k3(d, d, u) - k3(d, u, d) - k3(u, d, d)) / sqrt(6)]
    return np.array([b1, b2])
W = basis_m3()
Sz3 = [sum(spin(a, 3)[i] for a in range(3)) for i in range(3)]
for a in range(2):
    assert abs(W[a, 0] @ Sz3[2] @ W[a, 0] - .5) < 1e-12 and np.allclose((Sz3[0] - 1j * Sz3[1]) @ W[a, 0], W[a, 1])
T = V.reshape(8, 8, -1)                                                      # A spins of pairs 0-2, of pairs 3-5
# same pairs: A and B spins 0-2.  amplitude tensor of Phi: sum_mu T[x,y,mu] T[x',y',mu]
Phi = np.einsum('xym,abm->xyab', T, T) / sqrt(V.shape[1])
A1 = np.einsum('wmx,vnx2,xyzb->wmvnyb'.replace('x2', 'z'), W, W, Phi, optimize=True)      # ways w of A(0-2), v of B(0-2)
rho = np.einsum('wmvnyb,xmtnyb->wvxt', A1, A1, optimize=True).reshape(4, 4); rho /= np.trace(rho)
Om = np.array([1, 0, 0, 1]) / sqrt(2)
ok("spins of the same three pairs: pure state (|11> + |22>)/sqrt 2", np.allclose(rho, np.outer(Om, Om), atol=1e-10))
A2 = np.einsum('wmx,vnb,xyab->wmvnya', W, W, Phi, optimize=True)                          # A(0-2) and B(3-5)
rho = np.einsum('wmvnya,xmtnya->wvxt', A2, A2, optimize=True).reshape(4, 4); rho /= np.trace(rho)
ok("spins of six different pairs: 1/4 times the identity", np.allclose(rho, np.eye(4) / 4, atol=1e-10))
# permutations on the two states of three spins; operators generated
R = [np.array([[sum(W[a, m] @ swap(x, y, 3) @ W[b, m] for m in range(2)) / 2 for b in range(2)] for a in range(2)]) for x, y in ((0, 1), (1, 2), (0, 2))]
ok("a permutation of two spins is a reflection on the two states", all(np.allclose(r @ r, np.eye(2)) and abs(np.trace(r)) < 1e-12 for r in R))
def closure(gen):
    L = [g - np.trace(g) / len(g) * np.eye(len(g)) for g in gen]; B = []
    def add(x):
        M = np.array([b.ravel() for b in B + [x]]); 
        if np.linalg.matrix_rank(M, tol=1e-9) > len(B): B.append(x / np.linalg.norm(x)); return True
        return False
    for g in L: add(1j * g)
    grown = True
    while grown:
        grown = False
        for x, y in itertools.combinations(list(B), 2):
            c = x @ y - y @ x
            if np.linalg.norm(c) > 1e-9 and add(c): grown = True
    return len(B)
I2 = np.eye(2)
ok("exchange of A spins and of B spins generate 6 of the 15 generators of SU(4)", closure([np.kron(r, I2) for r in R] + [np.kron(I2, r) for r in R]) == 6)
ok("  with the exchange of whole pairs all 15", closure([np.kron(r, I2) for r in R] + [np.kron(I2, r) for r in R] + [np.kron(r, r) for r in R]) == 15)
ok("the pure state is invariant under permutations of whole pairs", all(np.allclose(np.kron(r, r) @ Om, Om) for r in R))
gm = []                                                                      # generators of U(4)
for i in range(4):
    for j in range(4):
        E = np.zeros((4, 4), complex); E[i, j] = 1; gm += [E + E.T, 1j * (E - E.T)] if i < j else [E] if i == j else []
P = np.outer(Om, Om); C = np.array([(g @ P - P @ g).ravel() for g in gm]).T
ok("generators that commute with its projector", 16 - np.linalg.matrix_rank(np.vstack([C.real, C.imag]), tol=1e-9) == 10, "10 = 9 of U(3) + 1, so SU(3) x U(1) in SU(4)")

def site_state(N, b):
    """the four internal states of a site with the A spins of pairs 0-2 and the B spins of the pairs b, in Phi of N pairs"""
    s_ = [sum(spin(a, N)[i] for a in range(N)) for i in range(3)]; e_, v_ = np.linalg.eigh(sum(x @ x for x in s_)); v_ = v_[:, abs(e_) < 1e-6]
    ph = (v_ @ v_.conj().T).reshape((2,) * (2 * N)) / sqrt(v_.shape[1]); keep = [0, 1, 2] + [N + x for x in b]
    ph = ph.transpose(keep + [k for k in range(2 * N) if k not in keep]).reshape(8, 8, -1); x = np.einsum('wmi,vnj,ijr->wvmnr', W, W, ph, optimize=True)
    r = np.einsum('wvmnr,xtmnr->wvxt', x, x.conj(), optimize=True).reshape(4, 4); return np.linalg.eigvalsh(r / np.trace(r))
one_, two_ = [site_state(N, (0, 3, 4)) for N in (6, 8)], [site_state(N, (0, 1, 3)) for N in (6, 8)]
ok("one whole pair at a site: three states alike, the fourth with 1/4 - 3/(3N - 4)", all(np.allclose(e_, [.25 - 3 / (3 * N - 4)] + [(.75 + 3 / (3 * N - 4)) / 3] * 3) for e_, N in zip(one_, (6, 8))))
ok("two whole pairs: two of the four states do not occur", all(np.allclose(e_[:2], 0, atol=1e-10) for e_ in two_), " ".join(f"{e_[3]:.3f}" for e_ in two_))
f3 = np.einsum('wmx,vnx->wmvn', W, W); assert np.allclose(f3.reshape(4, 4), np.eye(4))
lim = np.zeros((4, 4))                                                       # many pairs: the B spins of two pairs in the state of their A spins, the third spins uncorrelated
for i_ in range(2):
    for j_ in range(2):
        t_ = np.einsum('wmabi,vnabj->wmvnij', W.reshape(2, 2, 2, 2, 2), W.reshape(2, 2, 2, 2, 2))[..., i_, j_].transpose(0, 2, 1, 3).reshape(4, 4); lim += t_ @ t_.T
ok("  the other two have 1/4 and 3/4 for many pairs", np.allclose(np.linalg.eigvalsh(lim / np.trace(lim)), [0, 0, .25, .75]))
D3 = [np.eye(2)] + R + [R[0] @ R[1], R[1] @ R[0]]; D36 = [np.kron(x, y) for x in D3 for y in D3]; chi = np.eye(4).reshape(16) / 2
def invariances(K_):                                                         # generators G of SU(4) for which G x 1 - 1 x G^T commutes with K_
    return 15 - np.linalg.matrix_rank(np.array([(lambda g_: g_ @ K_ - K_ @ g_)(np.kron(g, np.eye(4)) - np.kron(np.eye(4), g.T)).ravel() for g in [x - np.trace(x) / 4 * np.eye(4) for x in gm]]), tol=1e-9)
ok("sum of the 36 permutations of a site with its partners: 36 times the projector on their singlet", np.allclose(sum(np.kron(x, x) for x in D36), 36 * np.outer(chi, chi)))
ok("  it is invariant under all of SU(4), the nine double exchanges alone under three generators", (invariances(sum(np.kron(x, x) for x in D36)), invariances(sum(np.kron(np.kron(x, y), np.kron(x, y)) for x in R for y in R))) == (15, 3))
B5 = np.kron(np.array([W[a, m] for a in range(2) for m in range(2)]).T, np.eye(4)); g5 = [swap(x, y, 5) for x, y in ((0, 1), (1, 2), (0, 2))]; g5 = [np.eye(32)] + g5 + [g5[0] @ g5[1], g5[1] @ g5[0]]; dev = []
for _ in range(5):
    h_ = sum(rng.normal() * swap(x, y, 5) @ swap(z, u, 5) for x, y, z, u in itertools.product(range(5), repeat=4) if x < y and z < u); h_ = sum(g @ (h_ + h_.T) @ g.T for g in g5) / 6
    e_, v_ = np.linalg.eigh(h_); U_ = B5.T @ (v_ * np.exp(-1j * e_ / 9)) @ v_.T @ B5; dev += [np.abs(U_ @ np.kron(x, np.eye(8)) - np.kron(x, np.eye(8)) @ U_).max() for x in R]
ok("an interaction that treats three spins alike does not change their internal state, to all orders", max(dev) < 1e-10, f"{max(dev):.0e}")

e2 = np.array([[0, 1], [-1, 0]]) / sqrt(2); W3 = W.transpose(2, 0, 1); good = []                 # three singlets between a site and the spins of a quantum
for p_ in itertools.permutations(range(3)):
    t_ = np.einsum('ad,be,cf->abcdef', e2, e2, e2).transpose([0, 1, 2] + [3 + k for k in np.argsort(p_)]).reshape(8, 8); t_ = np.einsum('ij,ibm,jcn->bmcn', t_, W3, W3)
    m_ = np.einsum('bmcn,mn->bc', t_, e2); good.append(np.allclose(t_, np.einsum('bc,mn->bmcn', m_, e2)) and np.allclose(m_ @ m_.T, np.eye(2) / 4))
ok("three singlets between two sets of three spins: a singlet of the total spins and a unitary matrix on the internal states", all(good) and len(good) == 6)
s0 = (np.kron(*np.eye(2)) - np.kron(*np.eye(2)[::-1])) / sqrt(2); t1, tz = np.kron([1, 0], [1, 0]), (np.kron(*np.eye(2)) + np.kron(*np.eye(2)[::-1])) / sqrt(2)
Xf = sqrt(2 / 3) * np.kron(np.kron(t1, s0), [0, 1]) - sqrt(1 / 3) * np.kron(np.kron(tz, s0), [1, 0])                      # family state X of spins x1 x2 y1 y2 f
fu = [np.einsum('abs,cd->abcds', W[k, 0].reshape(2, 2, 2), s0.reshape(2, 2)).ravel() for k in range(2)]
ok("five spins: the second state of the full site is the family state X, 6 labels and 5 states; seven spins have 14", abs(abs(fu[1] @ Xf) - 1) < 1e-12 and abs(fu[0] @ Xf) < 1e-12 and (mult(5, 1), mult(7, 1)) == (5, 14))

J5 = sum(x @ x for x in [sum(spin(k, 5)[i] for k in range(5)) for i in range(3)]) + 1e-3 * sum(spin(k, 5)[2] for k in range(5)); e_, v_ = np.linalg.eigh(J5.real); F5 = v_[:, abs(e_ - .75 - 5e-4) < 1e-7]
g5_ = [np.eye(32), swap(0, 1, 5), swap(0, 1, 5) @ swap(1, 2, 5)]; ch = [np.trace(F5.T @ g @ F5) for g in g5_]                 # characters of the identity, an exchange, a cyclic permutation of the three spins of the site
ok("five spins under the permutations of the three pairs of a site: (2 internal states) x (3 places) without the odd state", np.allclose(ch, [2 * 3 - 1, 0 * 1 + 1, -1 * 0 - 1]), "characters 5, 1, -1")

om_ = np.eye(2).reshape(4) / sqrt(2); q_ = np.linalg.svd(np.eye(4) - np.outer(om_, om_))[0][:, :3]; r3_ = [q_.T @ np.kron(x, x) @ q_ for x in R]     # the exchange of two whole pairs on the three colors
ok("exchange of two whole pairs of a site: 1 on the lepton, no mixing, eigenvalues 1, -1, -1 and determinant 1 on the colors, an element of SU(3)",
   all(np.isclose(om_ @ np.kron(x, x) @ om_, 1) and np.allclose(q_.T @ np.kron(x, x) @ om_, 0) and np.allclose(np.linalg.eigvalsh(r), [-1, -1, 1]) and np.isclose(np.linalg.det(r), 1) for x, r in zip(R, r3_)))
h_ = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]; t_ = [np.array(m, complex) for m in (np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / sqrt(2), np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / sqrt(2), np.diag([1, 0, -1]))]
left = lambda gen: gen[0].shape[0]**2 - np.linalg.matrix_rank(np.concatenate([np.kron(g, np.eye(len(g))) - np.kron(np.eye(len(g)), g.T) for g in gen]), tol=1e-8)            # number of operators that commute with all of them
both_ = [np.kron(h, np.eye(3)) + np.kron(np.eye(2), t) for h, t in zip(h_, t_)]
one3 = [np.kron(t, np.eye(3)) + np.kron(np.eye(3), t) for t in t_]
ok("  common rotations of both species: colors and couple with spin 1 each, spins 0, 1, 2 once, 3 mass terms", np.allclose(np.linalg.eigvalsh(sum(x @ x for x in one3)), [0] + [2] * 3 + [6] * 5) and left(one3) == 3)
ok("  families as a triplet of it: spin 1/2 once, spin 3/2 once, 2 mass terms; families without charge: 9", np.allclose(np.linalg.eigvalsh(sum(x @ x for x in both_)), [.75] * 2 + [3.75] * 4) and (left(both_), left([np.kron(h, np.eye(3)) for h in h_])) == (2, 9))
two = lambda n, D, J: (lambda d: d(J) - d(J + 1))(lambda x: comb(D, int(n / 2 + x)) * comb(D, int(n / 2 - x)) if n / 2 + x <= D and n / 2 - x >= 0 else 0)
ok("  two orbitals: three spins have 2 states with spin 1/2, two spins 3 with spin 0 and 1 with spin 1", (two(3, 2, .5), two(2, 2, 0), two(2, 2, 1)) == (2, 3, 1))

c = lambda v, x, y: -4 / 3 * sum((v @ (spin(x, 3)[i] @ spin(y, 3)[i]).real @ v) for i in range(3))
ok("state |1> of three spins: 1 and 2 in a singlet, 3 uncorrelated with them", abs(c(W[0, 0], 0, 1) - 1) < 1e-12 and abs(c(W[0, 0], 0, 2)) < 1e-12 and abs(c(W[0, 0], 1, 2)) < 1e-12)
ok("  P_12 is -1 in it and +1 in the orthogonal state", np.allclose(R[0], np.diag([-1, 1])), "difference 2/R_3")
ok("  the sum over all three pairs is the same in both", np.allclose(sum(R), 0 * np.eye(2)))

B6 = np.array([np.kron(W[a, m], W[b, n]) for a in range(2) for b in range(2) for m in range(2) for n in range(2)]).T        # two sites with three spins each: internal states, directions
ex = (B6.T @ sum(swap(k, l, 6) for k in range(3) for l in range(3, 6)) @ B6).reshape(4, 4, 4, 4); al = B6.T @ swap(0, 3, 6) @ swap(1, 4, 6) @ swap(2, 5, 6) @ B6
ok("equal exchange between two sites does not change internal states", all(np.allclose(ex[i, :, j], ex[0, :, 0] if i == j else 0) for i in range(4) for j in range(4)))
SW = np.kron(np.eye(4)[[0, 2, 1, 3]], np.eye(4)[[0, 2, 1, 3]]); ok("  one exchange for each spin interchanges the complete states", np.allclose(al, SW))

A3 = np.einsum('wpx,zqy,vra,tsb,xyab->wtvzprqs', W, W, W, W, np.einsum('xym,abm->xyab', T, T), optimize=True).reshape(4, 4, -1)      # site: A(0-2), B(3-5); partners: B(0-2), A(3-5)
Q4, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
ok("(V x V*) leaves Phi unchanged for V in U(4) at a full site", np.allclose(np.einsum('ab,cd,bdx->acx', Q4, Q4.conj(), A3), A3) and np.linalg.matrix_rank(A3.reshape(16, -1), tol=1e-9) == 1)
B4 = np.array([np.kron(W[a, m], x) for a in range(2) for m in range(2) for x in np.eye(2)]).T; JS = sum(np.kron(s, s) for s in S2); Wk = [(np.eye(2) - 2 * R[i]) / 3 for i in (1, 2, 0)]
ok("P_kl = 1/2 + 2 W_k J.s_l on total spin 1/2 of three spins, sum of W_k = 1", all(np.allclose(B4.T @ swap(k, 3, 4) @ B4, .5 * np.eye(8) + 2 * np.kron(Wk[k], JS)) for k in range(3)) and np.allclose(sum(Wk), np.eye(2)))
ok("one state is left unchanged by all permutations of the three pairs", (abs(np.linalg.eigvalsh(sum(np.kron(r, r) for r in R)) - 3) < 1e-9).sum() == 1)

alg = [np.eye(4)] + [np.kron(w, np.eye(2)) for w in Wk] + [np.kron(np.eye(2), w) for w in Wk]
for _ in range(3): alg = alg + [x @ y for x in alg[:7] for y in alg]; r_ = np.linalg.qr(np.array([m.ravel() for m in alg]).T)[0]
ok("exchanges with spins outside generate all 16 operators on the four states of a full site", np.linalg.matrix_rank(np.array([m.ravel() for m in alg]), tol=1e-9) == 16)
tr_ = np.einsum('abx->xab', A3); G_ = np.einsum('xcb,xdb->cd', tr_.conj(), tr_); E16 = [(a, b) for a in range(4) for b in range(4)]
ov = np.array([[np.vdot(np.einsum('xkb->xb', tr_[:, [b], :]) if a == c else np.zeros_like(tr_[:, 0, :]), tr_[:, d, :]) for c, d in E16] for a, b in E16])
ok("the states after different transitions of a site are orthogonal and have equal weight", np.allclose(ov, np.eye(16) * ov[0, 0]) and abs(ov[0, 0]) > 0)

print("3. The quanta")
q = np.array([0] * 4 + [1] * 2 + [-1] * 2); rR = np.array([1, 1, 1, -3])
states = [(a, b, f) for a in range(8) for b in range(8) for f in itertools.product((0, 1), repeat=4)]
inv = [(a, b, f) for a, b, f in states if q[a] - q[b] + rR @ np.array(f) == 0]
hel = lambda f: sum(f) / 2 - 1
cnt = {}
for a, b, f in inv: cnt[(int(q[a]), int(q[b]), hel(f))] = cnt.get((int(q[a]), int(q[b]), hel(f)), 0) + 1
ok("states that conserve N_A and N_B", len(states) == 1024 and len(inv) == 168, f"{sum(abs(hel(f)) == 1 for *_, f in inv)} vector, {sum(abs(hel(f)) == .5 for *_, f in inv)} fermion, {sum(hel(f) == 0 for *_, f in inv)} scalar")
ok("  left-handed fermions raise N_A-N_B, one unit", all(q[b] - q[a] == 1 for a, b, f in inv if hel(f) == -.5) and all(q[b] - q[a] == -1 for a, b, f in inv if hel(f) == .5))
print("       ", cnt)
# 16 states as pairs of two ends, each an A or a B spin with two directions
ok("16 = (2+2) x (2+2): helicities", sorted([hel(f) for f in itertools.product((0, 1), repeat=4)]) == sorted([-1] + [0] * 3 + [1] + [0] * 3 + [-.5] * 4 + [.5] * 4))
# anomalies: left-handed fields (rep of SU(4), dims of the SU(2)s)
ok("SU(4) cubic anomaly 3(2) - 3(2) = 0, doublets of each SU(2) 3*4", 3 * 2 - 3 * 2 == 0 and 3 * 4 % 2 == 0)
def dabc(M):
    g = [];
    for i in range(M):
        for j in range(i + 1, M):
            E = np.zeros((M, M), complex); E[i, j] = E[j, i] = .5; g.append(E); E = np.zeros((M, M), complex); E[i, j] = -.5j; E[j, i] = .5j; g.append(E)
    for k in range(1, M): g.append(np.diag([1.] * k + [-k] + [0] * (M - k - 1)) / sqrt(2 * k * (k + 1)))
    return max(abs(np.trace(x @ (x @ y + y @ x))) for x in g for y in g)
ok("d symbol of SU(M) vanishes for M = 2 only", dabc(2) < 1e-12 and min(dabc(3), dabc(4), dabc(5)) > .1, f"{dabc(3):.3f} {dabc(4):.3f} {dabc(5):.3f}")

cQ = {}
for a, b, f in states:
    Q_ = abs(int(q[a] - q[b] + rR @ np.array(f))); cQ[Q_] = cQ.get(Q_, 0) + 1
ok("states with Q = 1 to 5 and their mean threshold", [cQ[k] for k in range(1, 6)] == [336, 288, 168, 56, 8] and abs(sum(k * v for k, v in cQ.items()) / 2 / 856 - .981) < 1e-3, "0.98 M_3")
pr = [(np.eye(2) - x) / 2 for x in R]
ok("mean of the projectors on the three singlets of three spins", np.allclose(sum(pr) / 3, np.eye(2) / 2))

print("4. Interactions and masses")
ok("terms of the three-point amplitude", 3 ** 4 == 81)
ok("one-loop coefficient of 16 states: 11/3 - 4*2/3 - 6*1/6", abs(11 / 3 - 4 * 2 / 3 - 6 / 6) < 1e-15)
def spectrum(reps):
    n = sum(reps); X = [np.zeros((n, n), complex) for _ in range(3)]; o = 0
    for l in reps:
        for i, J in enumerate(su2(l)): X[i][o:o + l, o:o + l] = J
        o += l
    ad = [np.kron(x, np.eye(n)) - np.kron(np.eye(n), x.T) for x in X]; e = np.zeros((3, 3, 3)); e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = 1; e -= e.transpose(0, 2, 1)
    Mf = np.zeros((4 * n * n,) * 2, complex); s = lambda i: slice(i * n * n, (i + 1) * n * n)
    for i in range(3):
        Mf[s(i), s(i)] += np.eye(n * n)
        for j in range(3): Mf[s(i), s(j)] += sum(-1j * e[i, j, k] * ad[k] for k in range(3))
        Mf[s(i), s(3)] += ad[i]; Mf[s(3), s(i)] += ad[i]
    return np.sqrt(np.abs(np.linalg.eigvalsh(sum(x @ x for x in ad)))), np.linalg.eigvalsh(Mf)
for reps, d in (((4,) + (1,) * 4, 4), ((5,) + (1,) * 3, 3)):                  # n = irrep + d singlets of rotations: U(d) x U(1) unbroken
    v, f = spectrum(reps)
    ok(f"massless vectors for n = {reps}", (v < 1e-6).sum() == d * d + 1 == (abs(f) < 1e-9).sum(), f"{d * d} of U({d}) and 1 of the rest, each with one Weyl fermion")
lam = [(a, b) for a in range(8) for b in range(8) if q[a] - q[b] + 1 == 0]; phi = [(a, b) for a in range(8) for b in range(8) if q[a] - q[b] - 2 == 0]
ok("the mass term tr lambda^i lambda^i has no invariant entries", not any((b, a) in lam for a, b in lam) and len(lam) == 16)
ok("  the scalar mass term has 4 complex ones for each i", len(phi) == 4)
P12 = swap(0, 1, 2); ok("exchange energies of two spins, singlet -1 and triplet +1", np.allclose(np.linalg.eigvalsh(P12), [-1, 1, 1, 1]))
al = 1 / n2; g2 = 4 * pi * al

c10 = 7 * g2 / 32 / pi ** 2; ok("  loops up to M_3 change it by 0.15%, and it is positive up to 25 M_3 (chapter 10)", round(100 * c10 / 4, 2) == .15 and 25 < sqrt(4 / c10) < 26, f"{100 * c10 / 4:.3f}%, {sqrt(4 / c10):.1f} M_3")

print("5. Three equivalent spins, and the fields after level 3")
ok("three equivalent spins: each two are in a singlet with probability 1/2, the projectors add up to 3/2", np.allclose(sum(np.eye(2) - r for r in R) / 2, 1.5 * np.eye(2)))
kD = sqrt(pi) * 2.964e13
ok("largest wave number after level 4: sqrt(pi) M_4 = 5e13 GeV", abs(kD / 5.25e13 - 1) < .01, f"{kD:.3g} GeV")
RR = [(4 * sqrt(pi) / 3) ** (2 ** k - 1) / MPL for k in range(6)]; vv = lambda R_: sqrt(R_ / (2 * pi ** 2 * RR[5] ** 3))
ok("expectation value of the Higgs field for the energy 2/R_3 and for 2/R_4: 239 and 7450 GeV", abs(vv(RR[3]) - 238.7) < .1 and abs(vv(RR[4]) / 7450 - 1) < 2e-3, f"{vv(RR[3]):.1f}, {vv(RR[4]):.0f}")

print("6. The coupling")
Cf = lambda T: sum(t @ t for t in T)
def un(n):
    g = []
    for i in range(n):
        for j in range(i + 1, n):
            E = np.zeros((n, n), complex); E[i, j] = E[j, i] = .5; g.append(E); E = np.zeros((n, n), complex); E[i, j] = -.5j; E[j, i] = .5j; g.append(E)
        E = np.zeros((n, n), complex); E[i, i] = 1 / sqrt(2); g.append(E)
    return g
ok("sum of T^a T^a for the fundamental of U(n) is n/2", all(np.allclose(Cf(un(n)), n / 2 * np.eye(n)) and abs(np.trace(un(n)[0] @ un(n)[0]) - .5) < 1e-12 for n in (2, 3, 5)))
ok("field energy outside R, vector and scalar: 2 (alpha n/2)/2R = 1/2R", abs(2 * al * n2 / 2 / 2 - .5) < 1e-14, f"1/alpha = {n2:.3f}, g^2 n = 4 pi = {g2 * n2:.4f}")
t = np.linspace(0, 2 * pi, 7)[1:-1]
ok("vector and scalar exchange between two points of the circle", np.allclose((1 - np.cos(t)) / (2 - 2 * np.cos(t)), .5))
x = np.linspace(.2, 14, 400001); y = 1 / np.sinh(x) ** 2; I0 = ((y[1:] + y[:-1]) / 2 * np.diff(x)).sum()
ok("field energy in the static patch, integral of 1/sinh^2 = coth u_0 - 1", abs(I0 - (1 / math.tanh(.2) - 1)) < 1e-6)
ok("finite part of the loop in the static patch", all(abs(1 / math.tanh(x) - 1 - 1 / math.sinh(x) + 1) < x for x in (1e-2, 1e-4)), "-1 for u_0 -> 0")
for n in (2, 3, 6):                                          # Gaussian matrix model: weight exp(-(2/g^2) tr M^2)
    gg = .7; x = np.array([sum(rng.normal() * sqrt(gg) / sqrt(2) * T for T in un(n)) for _ in range(6000)])      # M = sum m_a T^a, <m_a^2> = g^2/2
    m2 = np.einsum('kij,kji->k', x, x).real.mean() / n; assert abs(m2 / (n * gg / 4) - 1) < .05
print("  ok  Gaussian matrix model: mean of (M^2)_ii = g^2 n/4 = pi n alpha")
ok("sin^2 theta_W = tr T_L^2 / tr Q^2 over a family", abs(2 / (16 / 3) - 3 / 8) < 1e-15 and abs(2 * (4 * .5 * 1) / 2 - 2) < 1e-15)
fam = [(tl, tr, bl) for bl, mlt in ((1 / 3, 3), (-1, 1)) for _ in range(mlt) for tl, tr in ((.5, 0), (-.5, 0), (0, .5), (0, -.5))]
ok("  from the charges of the 16 fields", abs(sum(x[0] ** 2 for x in fam) / sum((x[0] + x[1] + x[2] / 2) ** 2 for x in fam) - 3 / 8) < 1e-12)
M = [MPL * (4 * sqrt(pi) / 3) ** (1 - 2 ** k) for k in range(4)]
print(f"        M_2 = {M[2]:.3g} GeV, M_3 = {M[3]:.3g} GeV, scalars 2 M_3 = {2 * M[3]:.3g} GeV")
print("The number 3 of the singlet mode, and the order parameter of chapter 11")
import itertools as it
qs = [0] * 4 + [1] * 2 + [-1] * 2; rI = (1, 1, 1, -3); st_ = [(qs[a_] - qs[b_], -sum(x * y for x, y in zip(rI, f_)), f_) for a_ in range(8) for b_ in range(8) for f_ in it.product((0, 1), repeat=4)]
ok("change of the site equal to what the quantum supplies: 168 of 1024", len(st_) == 1024 and sum(n_ == c_ for n_, c_, _ in st_) == 168)
ok("the operator with two A replaced by two B spins changes Q_G and the numbers by 4 each: Q = 0, still 168", sum(any(k_ == 0 and n_ == c_ + 4 * k_ for k_ in range(-2, 3)) for n_, c_, _ in st_) == 168)
ok("  numbers that count modulo 4 by themselves would give 224, with a fourth family", sum((n_ - c_) % 4 == 0 for n_, c_, _ in st_) == 224 and len({x % 4 for x in rI}) == 1)
sums = {}
for ch in it.product(range(3), repeat=4):          # vertex of two fermions and a scalar: each mode filled in one of the three quanta
    fs = [[int(x == k) for x in ch] for k in range(3)]
    if sorted(map(sum, fs)) != [1, 1, 2]: continue
    sc = next(f_ for f_ in fs if sum(f_) == 2); kind = any(f_[3] for f_ in fs if sum(f_) == 1)
    sums.setdefault(kind, set()).add((-sum(x * y for f_ in fs for x, y in zip(rI, f_)), -2 + (2 if sc[3] else -2)))
ok("two fermions and a scalar: conserved with 1, 1, 1, -3; with one spin for every fermion the vertices of the singlet mode change N_A - N_B by 4", sums == {False: {(0, 0)}, True: {(0, -4)}})
from scipy.optimize import brentq
from scipy.special import iv
lw = lambda L: math.log(2 / sqrt(L) * iv(1, sqrt(L))); dl = lambda L: .5 * sqrt(L) * iv(2, sqrt(L)) / iv(1, sqrt(L)); n2 = 128 * pi ** 2 / 27
al = [n2 * 4 * pi / brentq(lambda L: 2 * f(L) - pi, 1, 60) for f in (lw, dl)]
ok("Wilson loop at g^2 n = 4 pi, and 1/alpha from its logarithm and from its derivative", round(lw(4 * pi), 2) == 1.29 and round(al[0], 1) == 37.2 and round(al[1], 1) == 28.6, f"{lw(4 * pi):.3f} {al[0]:.2f} {al[1]:.2f}")

# --- one strength, and the mean of the size over the halves of a closed section
from scipy.special import gammaln


def sizes(K):
    """2J + 1 of K spins that are one half of a closed set, with the squares of the multiplicities"""
    J2 = np.arange(K % 2, min(K, 1200) + 1, 2); a = (K - J2) // 2; l = 2 * (gammaln(K + 1) - gammaln(a + 1) - gammaln(K - a + 1) + np.log((J2 + 1) / (K - a + 1))); p = np.exp(l - l.max()); return J2 + 1, p / p.sum()


sp6 = [spin(a, 6) for a in range(6)]; tot = [sum(s[c] for s in sp6) for c in range(3)]; w6, v6 = np.linalg.eigh(sum(q @ q for q in tot)); C6 = v6[:, w6 < 1e-8]; mean6 = 0
for H in itertools.combinations(range(6), 3):
    e6, u6 = np.linalg.eigh(C6.conj().T @ sum(q @ q for q in (sum(sp6[a][c] for a in H) for c in range(3))) @ C6); mean6 = mean6 + (u6 * np.sqrt(1 + 4 * np.abs(e6))) @ u6.conj().T / 20
ok("mean of 2J+1 over all halves is one number for the 5 closed states of 6 spins", C6.shape[1] == 5 and np.allclose(mean6, 2.4 * np.eye(5)))
rows = []
for K in (1719, 1720):
    n_, p_ = sizes(K); m_ = (n_ * p_).sum(); v_ = (n_ ** 2 * p_).sum()
    rows.append([m_, 1 / (p_ / n_).sum(), v_ / m_, sqrt(v_), *(brentq(lambda e: (p_ * (n_ - e) / (n_ + d * e)).sum(), 10, 90) for d in (2, 3)), m_ * (1 - (v_ / m_ ** 2 - 1) / 9)])
rows = np.mean(rows, 0)
ok("pairs of a section of level 2 and mean size of its halves", round(pi / 2 * n2 ** 2) == 3439 and round(rows[0], 2) == 46.81, f"{rows[0]:.3f}")
ok("mean of the strength, best strength for one half, root of the mean square", [round(x, 1) for x in rows[1:4]] == [36.8, 55.1, 50.8], np.round(rows[1:4], 2))
ok("effective medium in three and four dimensions, and a strength set anew by whole frames", [round(x, 1) for x in rows[4:]] == [44.0, 44.7, 45.9], np.round(rows[4:], 2))
y = np.random.default_rng(1).normal(size=(300000, 4, 3)); y -= y.mean(1, keepdims=True); h = np.stack([np.linalg.norm(y[:, 0] + y[:, k], axis=1) for k in (1, 2, 3)], 1)
ok("halves of four frames: a third of the variance remains in the mean over the three divisions", abs(h.mean(1).var() / h[:, 0].var() - 1 / 3) < .01)

# --- the mass of the six vectors: the strength of the exchange at two places of the closed section, c ~ 1 + 2 cos^2 = 3/2 (1 + u)
from scipy.integrate import quad
share = lambda f: quad(lambda x: f(x) * (2 + 4 * math.cos(x) ** 2) / 3 * 2 / pi * math.sin(x) ** 2, 0, pi)[0]; u_ = lambda x: (4 * math.cos(x) ** 2 - 1) / 3; d2 = share(lambda x: x * x)
ok("partners on the section: shares add up to one, mean of u 1/9, mean square distance pi^2/3 - 3/8", abs(share(lambda x: 1) - 1) < 1e-12 and abs(share(u_) - 1 / 9) < 1e-12 and abs(d2 - pi ** 2 / 3 + 3 / 8) < 1e-12, f"{d2:.4f}")
k_ = 100 / 81 * share(lambda x: x * x * u_(x)) * 9 / d2; six_ = lambda k: sqrt(d2 / 3 * (4 - k) / 3)
ok("strength of the four contacts k = 1.846; the force gives 0.84 with it and 0.986 for one contact", abs(k_ - 100 / 81 * (pi ** 2 / 3 + 77 / 72) / (pi ** 2 / 3 - 3 / 8)) < 1e-9 and round(k_, 3) == 1.846 and round(six_(k_), 2) == .84 and round(six_(1), 3) == .986, f"{k_:.4f} {six_(k_):.4f} {six_(1):.4f}")
ok("mass of the six vectors from the rate of level 4, 0.986", round(sqrt(sqrt(383 / 720 / (9 / 16))), 3) == .986)
print("all statements hold")
