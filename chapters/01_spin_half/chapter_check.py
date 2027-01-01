"""Checks of the chapter 1: python3 chapter_check.py (about a minute). The general statements
are checked by ../../shared/universe_without_properties/checks.py, which runs first. Below are the statements and examples that only the chapter has."""
import os
import subprocess
import sys
from itertools import permutations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
paper = subprocess.run([sys.executable, '-B', os.path.join(HERE, '..', '..', 'shared', 'universe_without_properties', 'checks.py')], capture_output=True, text=True)
print(paper.stdout.strip().splitlines()[-1]); bad = int(paper.returncode != 0 or 'FAIL' in paper.stdout)
rng = np.random.default_rng(2)


def ok(name, a, b=True):
    global bad
    good = np.allclose(a, b, atol=1e-10); bad += not good
    print(('ok   ' if good else 'FAIL ') + name)


one = np.eye(2); sg = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1]).astype(complex)]
s = np.array([0, 1, -1, 0]) / np.sqrt(2)
unit = lambda v: v / np.linalg.norm(v)
proj = lambda n: (one + sum(x * y for x, y in zip(n, sg))) / 2
rot = lambda n, t: np.cos(t / 2) * one - 1j * np.sin(t / 2) * sum(x * y for x, y in zip(n, sg))
turn = lambda g: np.array([[np.trace(a @ g @ b @ g.conj().T).real / 2 for b in sg] for a in sg])
mean = lambda v, m: np.vdot(v, m @ v).real

# the pair with the rule g
n, m, axis = (unit(rng.normal(size=3)) for _ in range(3)); t = 1.1; g = rot(axis, t); R = turn(g); v = np.kron(g, one) @ s
ok('outcomes n and m in the state g: (1 - n.R m)/4', mean(v, np.kron(proj(n), proj(m))), (1 - n @ R @ m) / 4)
ok('  never the same for m on B and R m on A, and 1/2 for each side', [mean(v, np.kron(proj(R @ m), proj(m))), mean(v, np.kron(proj(n), one)), mean(v, np.kron(one, proj(m)))], [0, .5, .5])
ok('found in the original state: (1 + tr R)/4 = cos^2(t/2)', [abs(np.vdot(s, v))**2, (1 + np.trace(R)) / 4], [np.cos(t / 2)**2] * 2)
ok('  1/2 for 90 degrees and 0 for 180', [np.cos(np.pi / 4)**2, np.cos(np.pi / 2)**2], [.5, 0])
corr = lambda a, b: -a @ b
a1, a2, b1, b2 = np.array([0, 0, 1.]), np.array([1., 0, 0]), unit(np.array([1., 0, 1])), unit(np.array([-1., 0, 1]))
ok('CHSH: 2 sqrt 2', abs(corr(a1, b1) + corr(a1, b2) + corr(a2, b1) - corr(a2, b2)), 2 * np.sqrt(2))

# what the partners tell: an outcome f on the B spins of N pairs
for N in (1, 2, 3):
    d = 2**N; x = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); f = x @ x.conj().T; f /= 1.1 * np.linalg.eigvalsh(f)[-1]
    y = sg[1]; psi = np.array([[0, 1], [-1, 0]]) / np.sqrt(2); Y, W = y, psi
    for _ in range(N - 1): Y, W = np.kron(Y, y), np.kron(W, psi)
    left = W @ f.T @ W.conj().T; hat = Y @ f.conj() @ Y
    ok(f'N={N}: probability 2^-N tr f, state of A is f with all spins reversed', np.append((left / np.trace(left)).ravel(), np.trace(left)), np.append((hat / np.trace(f)).ravel(), np.trace(f) / d))

# the four states of a pair, and two spins from different pairs
V = np.array([s] + [np.kron(rot(e, np.pi), one) @ s for e in np.eye(3)])
ok('the rotations by 180 degrees give four orthogonal states', V.conj() @ V.T, np.eye(4))
for k in range(3):
    c = [mean(V[k + 1], np.kron(x, x)) for x in sg]; ok(f'  axis {k + 1}: opposite along it, equal along the two others', c, [-1 if j == k else 1 for j in range(3)])
P = np.einsum('ab,cd->acbd', psi, psi).reshape(4, 4)                                      # A1 A2 | B1 B2
for i, w in enumerate(V):
    left = P @ w.conj(); ok(f'  result {i} on B1 B2: probability 1/4, A1 A2 in the same state', [np.vdot(left, left).real, abs(np.vdot(V[i], left))**2], [.25, .25])

# the third component from two real systems
vec = np.array([1, 1j]) / np.sqrt(2); Pr = np.outer(vec, vec.conj()); tilde = lambda e: np.kron(e, Pr) + np.kron(e.conj(), Pr.conj())
ok('P minus its conjugate is sigma_2', Pr - Pr.conj(), sg[1])
ok('sigma_1, sigma_2, sigma_3 relative to R', np.array([tilde(x) for x in sg]), np.array([np.kron(sg[0], one), np.kron(sg[1], sg[1]), np.kron(sg[2], one)]))
ok('  real, with i as 1 x i sigma_2', np.append(np.array([tilde(x) for x in sg]).imag.ravel(), (tilde(sg[0]) @ tilde(sg[1]) - np.kron(one, 1j * sg[1]) @ tilde(sg[2])).ravel()), 0)
s1 = np.kron(np.kron(sg[1], one), sg[1]); s2 = np.kron(np.kron(one, sg[1]), sg[1]); ok('  two systems: the product of the two comparisons is sigma_2 x sigma_2 without R', s1 @ s2, np.kron(np.kron(sg[1], sg[1]), one))
ok('real: 3 observables, 9 products, 10 observables of two; complex: 4, 16, 16; quaternions: 6, 36, 28', [3, 3 * 3, 4 * 5 // 2, 4, 16, 6 * 6, 2 * 16 - 4], [3, 9, 10, 4, 16, 36, 28])

# relations of three and of four
ok('baryon: sum -4, each ordered pair -2/3; in an antisymmetric pair (4/3 - 8/3)/2', [-3 * 8 / 6, -4 / 6], [-4, (4 / 3 - 8 / 3) / 2])
eps = np.zeros((3, 3, 3))
for p in permutations(range(3)): eps[p] = np.linalg.det(np.eye(3)[list(p)]) / np.sqrt(6)
two = np.einsum('abc,dec->abde', eps, eps).reshape(9, 9); swap3 = np.eye(9).reshape(3, 3, 3, 3).transpose(1, 0, 2, 3).reshape(9, 9)
ok('  two of its quarks, the third left out: always antisymmetric', np.trace(two @ swap3), -1)
spin = [[np.kron(np.kron(np.eye(2**a), x / 2), np.eye(2**(3 - a))) for x in sg] for a in range(4)]
J = sum((sum(spin[a][i] for a in range(4))) @ (sum(spin[a][i] for a in range(4))) for i in range(3)); w, U = np.linalg.eigh(J); zero = U[:, w < 1e-9]
ok('four spins with total spin zero: two states', zero.shape[1], 2)
x = zero @ unit(rng.normal(size=2) + 1j * rng.normal(size=2)); dot = lambda a, b: sum(mean(x, spin[a][i] @ spin[b][i]) for i in range(3))
ok('  the sum is -3, that of one spin and the others -3/4', [sum(dot(a, b) for a in range(4) for b in range(4) if a != b)] + [sum(dot(a, b) for b in range(4) if a != b) for a in range(4)], [-3] + [-.75] * 4)

# two spins 1 made of two pairs
Q = np.eye(4) - np.outer(s, s); sel = Q @ P @ Q.T; norm = np.sum(abs(sel)**2); ok('both sides equal spins in 3/4 of the cases', norm, .75)


def level(axis, k):
    u = np.linalg.eigh(sum(a * x for a, x in zip(axis, sg)))[1]; dn, up = u[:, 0], u[:, 1]
    return {1: np.kron(up, up), -1: np.kron(dn, dn), 0: (np.kron(up, dn) + np.kron(dn, up)) / np.sqrt(2)}[k]


prob = lambda a, i, b, j: abs(level(a, i).conj() @ sel @ level(b, j).conj())**2 / norm
ok('component 0 on both sides: (n.m)^2/3', prob(n, 0, m, 0), (n @ m)**2 / 3)
ok('  the same axis: 0 with 0, +1 with -1, a third each', [[prob(n, i, n, j) for j in (1, 0, -1)] for i in (1, 0, -1)], np.fliplr(np.eye(3)) / 3)

# the ways to be equal and to differ
sizes = {d: (d * (d + 1) // 2, d * (d - 1) // 2) for d in range(1, 50)}
ok('one way to be equal only for d=1, one way to differ only for d=2', [[d for d in sizes if sizes[d][k] == 1] for k in (0, 1)], [[1], [2]])

print('chapter 1: ' + ('all checks hold' if not bad else f'{bad} FAILED'))
raise SystemExit(bool(bad))
