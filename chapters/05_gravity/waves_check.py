"""Checks of the section on moving frames and gravitational waves of chapter 5: python3 waves_check.py (five seconds).

1  The momentum constraint on every surface leaves a multiple of the metric.
2  The phase of the contacts for a wave, on random networks.
3  The spectrum from equal amplitudes for all sizes.
4  The fluctuations of an area.
5  The overlap after a shift for a state of helicity h.
"""
import itertools
from math import gamma, log, pi, sqrt

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.spatial import Voronoi

held = []


def check(what, ok):
    held.append(bool(ok))
    print(f"  check {len(held)} " + ("holds: " if ok else "FAILS: ") + what, flush=True)


SHIFTS = [np.array(s) for s in itertools.product((-1, 0, 1), repeat=3) if any(s)]
PLUS = np.diag([1, -1, 0]) / sqrt(2)


def periodic(X, edge):
    """the points of the box and their copies within the distance edge around it"""
    copies = np.concatenate([X + s for s in SHIFTS])
    return np.concatenate([X, copies[np.all((copies > -edge) & (copies < 1 + edge), 1)]])


def shaken(m, seed):
    """a cubic arrangement of m^3 frames, each moved by up to 0.3 of the spacing"""
    rng, g = np.random.default_rng(seed), (np.arange(m) + 0.5) / m
    return np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T + rng.uniform(-0.3, 0.3, (m**3, 3)) / m


def contacts(X, edge, wave=None):
    """middle, displacement, area vector and weight of the contacts of the cells of a periodic network; with wave(place) = h
    also the change of the area vector when the corners of the contact are moved by h/2, by differences"""
    P, out = periodic(X, edge), []
    net, n = Voronoi(P), len(X)
    for (i, j), corners in zip(net.ridge_points, net.ridge_vertices):
        if min(i, j) >= n or -1 in corners:
            continue
        c = net.vertices[corners] - net.vertices[corners[0]]
        area = lambda c: 0.5 * np.cross(c[1:-1], c[2:]).sum(0)
        a, d = area(c), P[j] - P[i]
        side = 1 if a @ d > 0 else -1
        row = (P[i] + d / 2, d, side * a, 1.0 if max(i, j) < n else 0.5)
        if wave is not None:
            e = 0.5 * wave(P[i] + d / 2)
            row += (side * (area(c + 1e-5 * c @ e) - area(c - 1e-5 * c @ e)) / 2e-5,)
        out.append(row)
    return [np.array(x) for x in zip(*out)]


print("1. The constraint on every surface")
rng, eta = np.random.default_rng(0), np.diag([-1.0, 1, 1, 1])
index, rows = [(a, b) for a in range(4) for b in range(a, 4)], []
for _ in range(60):
    v, w = 1.2 * rng.normal(size=3), rng.normal(size=4)
    u = np.r_[sqrt(1 + v @ v), v]
    e = w + (w @ eta @ u) * u
    rows.append([(u[a] * e[b] + u[b] * e[a]) * (0.5 if a == b else 1) for a, b in index])
rank, left, X = np.linalg.matrix_rank(np.array(rows), tol=1e-9), np.linalg.svd(np.array(rows))[2][-1], np.zeros((4, 4))
for x, (a, b) in zip(left, index):
    X[a, b] = X[b, a] = x
off = np.abs(X / X[1, 1] - eta).max()
print(f"   X(u,e) = 0 for 60 pairs of a time-like u and an e at a right angle: {rank} conditions on ten numbers; what is left is the metric to {off:.0e}")
check("the momentum constraint on every surface leaves of X = G - 8 pi G T a multiple of the metric and nothing else", rank == 9 and off < 1e-9)

print("2. The phase of the contacts for a wave")
last = None
for m in (4, 6, 8, 12):
    ratio = []
    for seed in range(4):
        mid, d, S, weight, change = contacts(shaken(m, seed), 2.6 / m, lambda x: np.cos(2 * pi * x[2]) * PLUS)
        turn = -0.5 * np.cos(2 * pi * mid[:, 2])[:, None] * (d @ PLUS)  # eta_j = K_ij d_i, K = -(dh/dt)/2
        ratio.append((weight * (turn * change).sum(1)).sum() / (8 * pi) / (0.5 / (32 * pi)))
    last = np.mean(ratio), np.std(ratio)
    print(f"   {m:2d} frames in a wavelength: sum eta.dS/(8 pi G) over (1/32 pi G) int (dh/dt) dh = {last[0]:.4f} +- {last[1]:.4f}")
check("the phase of the contacts gives a wave the conjugate momentum (dh/dt)/(32 pi G)", abs(last[0] - 1) < 3e-3)

print("3. Equal amplitudes for all sizes")


def four_in_excess(N):
    """xi^4 on the part with N spins of each kind of the state in which all sizes have one amplitude: its square, for each
    state of the level with N and N + 4 unpaired spins. A size N is the sum over k of |k, N-k> |k, N-k> of the two kinds."""
    up = np.zeros((N + 1, N + 5))                                       # rows: S's with k of N up; columns: T's with l of N + 4 up
    for k in range(N + 1):
        up[k, k + 4] = sqrt((k + 1) * (k + 2) * (k + 3) * (k + 4))       # (a + b^+)^4/16 is b^+^4 on this state, as a acts as b^+
    return (up**2).sum() / ((N + 1) * (N + 5))


power = [four_in_excess(N) for N in range(400)]
exact = max(abs(p / ((w * w - 1) * w / 5) - 1) for p, w in ((power[N], N + 3) for N in range(400)))
slopes = [np.polyfit(np.log(np.arange(203, 403)), np.log(np.array(power[200:]) * np.arange(200.0, 400) ** (2 * s)), 1)[0] for s in (0, 1)]
print(f"   the field of four spins on the three-sphere has the power w(w^2 - 1)/5 at the level w (to {exact:.0e})")
print("   " + "; ".join(f"amplitude of a size N going as N^{s}: the field k^{v:.3f}, the metric k^{v - 4:.3f}" for s, v in enumerate(slopes)))
check("equal amplitudes for all sizes give the metric the power 1/k, and amplitudes that go as the power s of the number N of unpaired spins give k^(2s-1)", exact < 1e-12 and abs(slopes[0] - 3) < 0.02 and abs(slopes[1] - 5) < 0.03)

print("4. The area of a flat wall of freely falling points")
wall = lambda q, s=1: 0.5 * quad(lambda z: 8 * pi * q**4 * (q * q + z * z) ** (-s / 2 - 2), 0, np.inf)[0] / (2 * pi)
flat = [wall(q) for q in (0.01, 1, 100)]
print("   power of dA/A in the wall over G, for the wave numbers 0.01, 1 and 100 in it: " + ", ".join(f"{x:.6f}" for x in flat))
check("<(dA)^2> = (4/3) G A for a flat wall at every wave number, so its parts are independent", max(abs(x - 4 / 3) for x in flat) < 1e-6)
print("   a spectrum k^-s gives q^(1-s) in the wall: " + ", ".join(f"s = {s}: q^{log(wall(2, s) / wall(1, s)) / log(2):.4f}, factor {sqrt(pi) * gamma((s + 3) / 2) / gamma((s + 4) / 2):.3f}" for s in (0, 1, 2, 3)))
check("only s = 1 makes the parts of a wall independent", all(abs(log(wall(2, s) / wall(1, s)) / log(2) - (1 - s)) < 1e-6 for s in (0, 1, 2, 3)))
x, y, z, rho = sp.symbols("x y z rho", positive=True)
f = (x**2 + y**2 + z**2) * sp.log(x**2 + y**2 + z**2) / (24 * sp.pi**2)               # Fourier transform of k^-5
for _ in range(2):
    f = sp.diff(f, x, 2) + sp.diff(f, y, 2)                                           # (k^2 - k_z^2)^2
both = sp.simplify(2 * sp.pi * f)
total = sp.simplify(sp.integrate(2 * sp.pi * rho * sp.simplify(both.subs({x: rho * sp.Rational(3, 5), y: rho * sp.Rational(4, 5)})), (rho, 0, sp.oo)))
print(f"   two small pieces of parallel walls: <dA dA'>/(G A A') = {sp.factor(both)}; over the whole of a parallel wall {total}")
check("<dA dA'> = (8G/3 pi) cos^4(theta)/r^2 A A', nought within one wall and (4/3) G A over any parallel one",
      sp.simplify(both - 8 * z**4 / (3 * sp.pi * (x**2 + y**2 + z**2) ** 3)) == 0 and total == sp.Rational(4, 3))

print("5. Which helicity changes the metric")
SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
singlet, up, m = np.array([0, 1, -1, 0]) / sqrt(2), np.array([1, 0, 0, 0]), np.array([1, 1j, 0]) / sqrt(2)
gen, K = np.random.default_rng(7), 5


def shifted(h, chi, e):
    """overlap of K singlets, one spin of each in the frame, with the shifted state in which h of them are aligned pairs"""
    U = np.cos(chi) * np.eye(2) + 1j * np.sin(chi) * np.tensordot(e, SIG, 1)
    one = lambda v: singlet.conj() @ np.kron(U, np.eye(2)) @ v
    return one(singlet)**(K - h) * one(up)**h


off, power = 0, []
for h in range(5):
    for _ in range(20):
        e = gen.normal(size=3); e /= np.linalg.norm(e); chi = gen.uniform(.05, 1.2)
        off = max(off, abs(shifted(h, chi, e) - np.cos(chi)**K * (-1j * np.tan(chi) * (m @ e))**h))
    e = np.array([.6, .48, .64]); power.append(log(abs(shifted(h, 2e-4, e) / shifted(h, 1e-4, e))) / log(2))
print("   order in the shift for h = 0 ... 4:", ", ".join(f"{x:.4f}" for x in power), f"; trace of m m: {abs(m @ m):.0e}")
check("a state of helicity h changes the overlap at the order h of the shift, h = 2 by a traceless quadratic form",
      off < 1e-12 and np.allclose(power, range(5), atol=1e-4) and abs(m @ m) < 1e-15)

print("6. The turn of a contact is part of its phase")
rng, g = np.random.default_rng(1), (1 + sqrt(5)) / 2                                                                      # contacts toward the corners of an icosahedron: exact means up to the fifth degree
n = np.array([p for a in (-1, 1) for b in (-g, g) for p in ((0, a, b), (a, b, 0), (b, 0, a))]) / sqrt(1 + g * g)
K, h = (lambda x: x + x.T)(rng.normal(size=(3, 3))), (lambda x: x + x.T)(rng.normal(size=(3, 3)))
w, dS = n @ K, .5 * (n * np.trace(h) - n @ h)                                                                                # rapidity, and area vector after the deformation h/2
adm = .5 * (np.trace(K) * np.trace(h) - (K * h).sum()); whole = 3 * (w * dS).sum(1).mean(); number = 3 * ((w * n).sum(1) * (n * dS).sum(1)).mean()
print(f"   with the turn of the normal {whole:.3f}, general relativity {adm:.3f}; the change of the number of couples alone {number:.3f}")
check("w.dS, which is d(w.S) minus the boost phase S.dw, gives the canonical form of general relativity; the number of couples alone does not", abs(whole - adm) < 1e-12 and abs(number - adm) > .1)

print("7. The largest angle of two particles that pass each other")
b = np.linspace(.2, 3, 280001); angle = 2 / b * (1 - 1 / np.sqrt(1 + pi * b * b)); print(f"   {angle.max():.4f} E/E_2 at b = {b[angle.argmax()]:.3f} R")
check("largest angle 1.065 E/E_2 at 0.72 R", 1.06 < angle.max() < 1.065 and abs(b[angle.argmax()] - .72) < .005)

print(f"\n{sum(held)} of {len(held)} checks held")
raise SystemExit(sum(held) != len(held))
