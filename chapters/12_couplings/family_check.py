"""The couplings of the heaviest family, chapter 12, Sec. III: the exchange with a spin of the vacuum, the color factor, the sum rule and the example.

The number 4 sqrt(pi)/3, varsigma in the text, is u in this program. Run: python3 family_check.py (a few seconds). chapter_check.py runs it as well.
"""
import functools
import itertools
from math import comb, cos, e, exp, factorial, floor, lgamma, log, pi, sin, sqrt
from pathlib import Path
from re import finditer

import numpy as np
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


rng = np.random.default_rng(3)
inverse = lambda b, mu: n2 + b / (2 * pi) * log(1 / R[3] / mu)              # one loop from 1/46.79 at 1/R_3
MWR = sqrt(e / 3) * MP / u**22
eps = np.array([[0, 1], [-1, 0]])
H4 = rng.normal(size=4)                                                      # a real bidoublet with the kinetic term tr(d phi^+ d phi)/2
phi = (H4[0] * np.eye(2) + 2j * sum(H4[k + 1] * S[k] for k in range(3))) / sqrt(2)
HH, Ph, gg = np.trace(phi.conj().T @ phi).real / 2, phi / sqrt(2), .52
P2 = swap(0, 1, 2); dt = .7
check("exp(-i D t (1 + P)/2) up to the phase that leaves P = 1 unchanged is 1 - a (1 - P) with a = (1 - e^(i D t))/2, and |a|^2 = Re a = sin^2(D t/2)",
      np.allclose(np.exp(1j * dt) * expm(-.5j * dt * (np.eye(4) + P2)), np.eye(4) - (1 - np.exp(1j * dt)) / 2 * (np.eye(4) - P2)) and close(abs((1 - np.exp(1j * dt)) / 2) ** 2, sin(dt / 2) ** 2) and close(((1 - np.exp(1j * dt)) / 2).real, sin(dt / 2) ** 2))
# the step from a site of type L in the state v to a full site: interaction P12 of each species, in units of 1/R3
ok = True
for th in rng.uniform(0, 2 * np.pi, 20):
    ro = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pv = ro @ np.diag([-1., 1]) @ ro.T                                       # -1 on v
    Hf = np.kron(pv, np.eye(2)) + np.kron(np.eye(2), pv)
    Om4 = np.array([1, 0, 0, 1]) / sqrt(2)
    col = np.linalg.svd(np.eye(4) - np.outer(Om4, Om4))[0][:, :3]
    ok &= np.allclose(col.T @ Hf @ col, 0)
check("the color states lie 2/R_3 above v without a splitting, as v' does", ok)
T8 = np.zeros((8, 8)); T8[0, 4] = T8[4, 0] = .5
check("generator of the entry (color, v): tr T^2 = 1/2 and <v|T^2|v> = 1/4, so M_f = M_W and y = g/sqrt2", close(np.trace(T8 @ T8), .5) and close((T8 @ T8)[4, 4], .25) and close(sqrt(2) * sqrt(.25), 1 / sqrt(2)))

check("y = g/sqrt2 gives a fermion the tree-level mass of the W", np.allclose(np.linalg.svd(gg * Ph)[1], gg * sqrt(2 * HH) / 2))
Pi = [np.array([[cos(a), sin(a)], [sin(a), -cos(a)]]) for a in (pi, pi / 3, -pi / 3)]     # permutations of two of three spins on the two states with J = 1/2
three = [swap(0, 1, 3), swap(1, 2, 3), swap(0, 2, 3)]
j3 = [sum(op(m, i, 3) for i in range(3)) for m in S]
val, vec = np.linalg.eigh((sum(x @ x for x in j3) + .01 * j3[2]).real)
two = vec[:, abs(val - .755) < 1e-6]
real = [two.T @ x @ two for x in three]
check("exchanges of two of three spins are reflections: square one, trace zero, sum zero", two.shape[1] == 2 and all(np.allclose(x @ x, np.eye(2)) and abs(np.trace(x)) < 1e-9 for x in real + Pi) and np.allclose(sum(real), 0) and np.allclose(sum(Pi), 0))
Om = np.array([1, 0, 0, 1]) / sqrt(2)
lepton = np.outer(Om, Om); quark = np.eye(4) - lepton; BL = quark / 3 - lepton
mean = lambda M: (Om @ M @ Om) * lepton + np.trace(quark @ M) / 3 * quark                    # average over SU(3) on the three states orthogonal to Omega
check("average of the exchange of two pairs: -(B-L), and Omega is invariant", all(np.allclose(np.kron(x, x) @ Om, Om) and np.allclose(mean(np.kron(x, x)), -BL) for x in real + Pi))
w4, V4 = np.linalg.eigh(lepton); three_colors = V4[:, :3]
acc = np.zeros((4, 4), complex)
for _ in range(20000):
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); qq, rr = np.linalg.qr(z)
    W = three_colors @ (qq * (np.diag(rr) / abs(np.diag(rr)))) @ three_colors.T + lepton
    acc += W @ np.kron(Pi[1], Pi[1]) @ W.conj().T
check("the same from 20000 random SU(3) transformations", abs(acc / 20000 + BL).max() < .01, f"largest deviation {abs(acc / 20000 + BL).max():.3f}")
up, down = np.diag([1., 0]), np.diag([0, 1.])
Y0 = np.kron(np.eye(4) + BL, up)
check("Y_0 = (4/3, 4/3, 4/3, 0; 0, 0, 0, 0) y_1, trace 4 y_1, non-negative", np.allclose(np.sort(np.linalg.eigvalsh(Y0)), [0] * 5 + [4 / 3] * 3) and close(np.trace(Y0), 4))
check("the projector on the colors is (3/4)[1 + (B-L)] and a quarter of the sum of 1 - P over the three positions", np.allclose(quark, .75 * (np.eye(4) + BL)) and np.allclose(quark, sum(np.eye(4) - mean(np.kron(x, x)) for x in Pi) / 4))
Hx = sum(rng.normal() * swap(i, j, 4) for i in range(4) for j in range(i))
Ux, Yx = expm(-1j * Hx), rng.normal(size=(16, 16)); Yx = Yx @ Yx.T
check("exchanges of whole pairs act as U Y U^+ and keep the trace, opposite couplings act as U Y U^T and do not", close(np.trace(Ux @ Yx @ Ux.conj().T).real, np.trace(Yx)) and abs(abs(np.trace(Ux @ Yx @ Ux.T)) - np.trace(Yx)) > 1)
J1 = [np.array(m, complex) for m in ([[0, 1, 0], [1, 0, 1], [0, 1, 0]], [[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], [[1, 0, 0], [0, 0, 0], [0, 0, -1]])]
J1 = [J1[0] / sqrt(2), J1[1] / sqrt(2), J1[2]]
Gx = sum(np.kron(S[a], J1[a]) for a in range(3))
trace_v = lambda m: np.einsum("iaja->ij", m.reshape(2, 3, 2, 3))
ok = True
for rho_v in (np.diag([.7, .2, .1]), np.diag([.4, .2, .4])):                # a vacuum with and one without a charge density
    for h in (.02, .01):
        u2 = expm(-1j * h * Gx)
        change = trace_v(u2.conj().T @ np.kron(np.eye(2), rho_v) @ u2) - np.eye(2)
        second = -h**2 / 2 * sum((S[a] @ S[b] - S[b] @ S[a]) * np.trace((J1[a] @ J1[b] - J1[b] @ J1[a]) @ rho_v) for a in range(3) for b in range(3))
        ok &= abs(change - second).max() < h**3
u2 = expm(-.8j * Gx)
after = trace_v(u2 @ np.kron(up, np.diag([.4, .2, .4])) @ u2.conj().T)
check("change of an averaged fermion in second order: the charge density of the vacuum", ok)
check("with a neutral vacuum the sum stays while the lower member gets a part", close(np.trace(after).real, 1) and after[1, 1].real > .1 and np.linalg.eigvalsh(after).min() > -1e-12, f"{after[0, 0].real:.2f} + {after[1, 1].real:.2f}")
gL = sqrt(4 * pi / inverse(-19 / 6, MWR))


def up_to(mu, mt=172.6, yt=.935):
    """One-loop top coupling of the Standard Model at mu from the running coupling at the top mass."""
    from scipy.integrate import solve_ivp
    a = [4 * pi / 127.93 / (1 - .23122) * 5 / 3, 4 * pi / 127.93 / .23122, 4 * pi * .118]
    a = [1 / (1 / x - b / (8 * pi**2) * log(mt / 91.1876)) for x, b in zip(a, (41 / 10, -19 / 6, -7))]
    k = 1 / (16 * pi**2)
    f = lambda t, z: [k * 2 * 41 / 10 * z[0] ** 2, -k * 2 * 19 / 6 * z[1] ** 2, -k * 14 * z[2] ** 2, z[3] * k * (4.5 * z[3] ** 2 - 8 * z[2] - 2.25 * z[1] - .85 * z[0])]
    return solve_ivp(f, [log(mt), log(mu)], [*a, yt], rtol=1e-9).y[3, -1]


check("g_L/sqrt2 = 0.395 at M_WR, 4/3 of it 0.53, and y_t = 0.54 from the top mass at one loop", abs(gL / sqrt(2) - .395) < 1e-3 and abs(4 / 3 * gL / sqrt(2) - .527) < 1e-3 and abs(up_to(MWR) - .535) < 2e-3, f"{gL / sqrt(2):.4f}, {4 / 3 * gL / sqrt(2):.4f}, {up_to(MWR):.4f}")
cc, om2 = np.eye(4)[1] - np.eye(4)[2], np.array([1, 0, 0, 1]) / sqrt(2)      # a color state and the lepton state of a full site
cc = cc / sqrt(2)
P4 = swap(0, 1, 2, 4)
qO, OO = np.kron(cc, om2), np.kron(om2, om2)
half_way = lambda v: v - (1 - 1j) / 2 * (v - P4 @ v)
check("example: at half the exchange a quark is interchanged with probability 1/2, Re a = |a|^2 = 1/2, <1 - P> = 1, and a lepton does not change", close(abs(np.kron(om2, cc) @ half_way(qO)) ** 2, .5) and close(abs(qO @ half_way(qO)) ** 2, .5) and close(qO @ qO - qO @ P4 @ qO, 1) and np.allclose(half_way(OO), OO))
check("g/sqrt2 = 0.366 at 1/R_3", abs(sqrt(4 * pi / n2 / 2) - .366) < 5e-4)

here = Path(__file__).resolve().parent
for m in finditer(r"\\newcommand\{\\\w+\}\{(\d+)\}\s*% (\w+) ((th|prop):\w+)", (here / "chapter.tex").read_text()):
    kind = {"th": "theorem", "prop": "proposition"}[m.group(4)]
    order = [x.group(1) for x in finditer(r"\\begin\{" + kind + r"\}\s*\\label\{([\w:]+)\}", (here.parent / m.group(2) / "chapter.tex").read_text())]
    check(f"{m.group(3)} is number {m.group(1)} in {m.group(2)}", m.group(3) in order and order.index(m.group(3)) + 1 == int(m.group(1)))

r_ = np.random.default_rng(11); I2_ = np.eye(2); om_ = np.array([1, 0, 0, 1]) / sqrt(2)
def reflection():
    t = r_.uniform(0, pi); return np.array([[np.cos(t), np.sin(t)], [np.sin(t), -np.cos(t)]])
means = [(om_ @ H_ @ om_, (np.trace(H_) - om_ @ H_ @ om_) / 3) for H_ in (np.kron(p_, I2_) + np.kron(I2_, p_) for p_ in (reflection() for _ in range(200)))]
check("interaction of the pair 1, 2 of a full site: mean value zero in Omega and over the three colors, for every v", np.abs(means).max() < 1e-12)
worst = 0
for _ in range(500):                                                         # any number of ways to receive the A spin, with any exchange and any internal state
    w_ = r_.dirichlet(np.ones(r_.integers(1, 6))); Y_ = np.zeros((8, 8), complex)
    for x_ in w_:
        ex = [np.kron(reflection(), I2_), np.kron(I2_, reflection()), np.kron(reflection(), reflection())][r_.integers(3)]; q_ = r_.normal(size=(2, 2)) + 1j * r_.normal(size=(2, 2)); q_ = q_ @ q_.conj().T
        Y_ += x_ * np.kron(np.eye(4) - ex, q_ / np.trace(q_).real)
    worst = max(worst, abs(np.trace(Y_) - 4))
check("sum of the eight couplings: 4 y_1 for every mixture of exchanges and received states", worst < 1e-12, f"{worst:.1e}")
check("condensed spins in a ball of the radius 1/M_WR: 2.6e7", abs(4.3e7 * np.e / np.e ** 1.5 / 2.6e7 - 1) < .02)

# all other pairs have no information on the family: Phi of 8 pairs, a block of 5 pairs (f and the four) and 3 pairs outside
tot = lambda n, sites: [sum(op(x, i, n) for i in sites) for x in S]
e8, v8 = np.linalg.eigh(sum(x @ x for x in tot(8, range(8)))); v8 = v8[:, e8 < 1e-9]
T8 = v8 @ v8.conj().T @ functools.reduce(np.kron, [eps] * 8); T8 = (T8 / np.linalg.norm(T8)).reshape(32, 8, 32, 8)
J5 = tot(5, range(5)); h5 = 100 * sum(x @ x for x in J5) + 10 * sum(x @ x for x in tot(5, range(1, 5))) + 1.3 * swap(1, 2, 5) + .7 * swap(2, 3, 5) + .31 * swap(3, 4, 5) + 1e-3 * J5[2]
e5, v5 = np.linalg.eigh(h5); mean = lambda A, x: (x.conj() @ A @ x).real
up = [v5[:, k] for k in range(32) if abs(mean(sum(x @ x for x in J5), v5[:, k]) - .75) < 1e-6 and abs(mean(sum(x @ x for x in tot(5, range(1, 5))), v5[:, k]) - 2) < 1e-6 and mean(J5[2], v5[:, k]) > 0]
fam = [(u_, (J5[0] - 1j * J5[1]) @ u_) for u_ in up]; Ejk = lambda j, k: sum(np.outer(fam[j][m], fam[k][m].conj()) for m in (0, 1))
ev = lambda X, O: np.vdot(T8, np.einsum('rsuv,aucv->arcs', O.reshape(8, 8, 8, 8), np.einsum('ab,brcs->arcs', X, T8))); dev = 0
for _ in range(10):
    O = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64)); O = O + O.conj().T; M3 = np.array([[ev(Ejk(j, k), O) for k in range(3)] for j in range(3)])
    dev = max(dev, abs(M3 - np.eye(3) * M3[0, 0]).max() / abs(M3[0, 0]))
check("no operator on the pairs outside, of either species, distinguishes the three families or their superpositions", len(fam) == 3 and dev < 1e-9, f"{dev:.1e}")

if __name__ == "__main__":
    print(f"\n{sum(done)} of {len(done)} checks")
    raise SystemExit(0 if all(done) else 1)
