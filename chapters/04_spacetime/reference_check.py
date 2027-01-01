"""Section III of chapter.tex and a spin that joins a subsystem, on explicit spins: python3 reference_check.py (a few seconds)."""
import itertools as it, math, os, sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'singlet'))
from spins import rng, swap  # noqa: E402


def ok(name, a, b, tol=1e-9):
    assert np.allclose(a, b, atol=tol, rtol=tol), (name, a, b); print('  ok ', name)


print('Sec. III: a subsystem and the others')
x = np.linspace(0, math.pi, 200001); dx = x[1] - x[0]; mean = lambda f, M: (f * np.sin(x)**2 * np.cos(x)**(2 * M)).sum() / (np.sin(x)**2 * np.cos(x)**(2 * M)).sum()
for M in (5, 50):
    ok(f'M={M}: mean sin^2 chi = 3/(2M+4)', mean(np.sin(x)**2, M), 3 / (2 * M + 4))
g = np.array([[1, 0, 0, 0], [.5, math.sqrt(3) / 2, 0, 0], [.5, 1 / math.sqrt(12), math.sqrt(2 / 3), 0]]); ok('three points at mutual angles of 60 degrees', g @ g.T, np.full((3, 3), .5) + .5 * np.eye(3))
gen = []
for a, b in it.combinations(range(4), 2): L = np.zeros((4, 4)); L[a, b], L[b, a] = 1, -1; gen.append(L)
Q = np.array([[sum((A @ v) @ (B @ v) for v in g) for B in gen] for A in gen]); lam = np.linalg.eigvalsh(Q); print(f'      three blocks: quadratic form on so(4), eigenvalues {np.round(lam, 3)}'); assert lam[0] > .1
Q2 = np.array([[sum((A @ v) @ (B @ v) for v in g[:2]) for B in gen] for A in gen]); assert np.linalg.eigvalsh(Q2)[0] < 1e-12; print('  ok  two blocks leave one rotation undetermined')
k_, (ev, vec) = 50, np.linalg.eigh(g.T @ g); ok('sum of g g^T: eigenvalues 0, 1/2, 1/2, 2', ev, [0, .5, .5, 2])                # the frame of three times 50 pairs
fall = []
for a, b in it.combinations(range(4), 2):                                                                             # rotation in the plane (a, b), angle at which the squared overlap is 1/e
    turn = lambda th: np.eye(4) + (math.cos(th) - 1) * (np.outer(vec[:, a], vec[:, a]) + np.outer(vec[:, b], vec[:, b])) + math.sin(th) * (np.outer(vec[:, b], vec[:, a]) - np.outer(vec[:, a], vec[:, b])); lo, hi = 0, 1.
    for _ in range(50): mid = (lo + hi) / 2; lo, hi = (mid, hi) if np.prod(np.einsum('ij,jk,ik->i', g, turn(mid).T, g)**(2 * k_)) > math.exp(-1) else (lo, mid)
    fall.append(math.degrees(lo))
ok('frame of 150 pairs: overlap 1/e at 11.5, 11.5, 8.1, 5.7, 5.1, 5.1 degrees', np.round(sorted(fall, reverse=True), 1), [11.5, 11.5, 8.1, 5.7, 5.1, 5.1]); print(f'      pairs in each subsystem for one degree: {2 * math.degrees(1)**2:.0f}')


def quat(v): c = np.linalg.norm(v, axis=-1, keepdims=True); return np.concatenate([np.cos(c), v * np.sinc(c / math.pi)], -1), np.sinc(c[..., 0] / math.pi)**2
def qmul(x_, y_): a, b, c, d = x_[..., :1], x_[..., 1:], y_[..., :1], y_[..., 1:]; return np.concatenate([a * c - (b * d).sum(-1, keepdims=True), a * d + c * b + np.cross(b, d)], -1)
def moved(x_, v): p_ = quat(x_[..., :3])[0]; return qmul(qmul(p_, np.broadcast_to(v, p_.shape)), quat(x_[..., 3:])[0])


D_ = [np.array([(moved(1e-4 * e, v) - moved(-1e-4 * e, v)) / 2e-4 for e in np.eye(6)]) for v in g]; z_ = rng.normal(size=(400000, 6)); y_ = z_ @ np.linalg.cholesky(1.3 * np.linalg.inv(2 * k_ * sum(d @ d.T for d in D_))).T
wt = np.exp(sum(2 * k_ * np.log(abs((moved(y_, v) * v).sum(1))) for v in g) + .5 * (z_**2).sum(1)) * quat(y_[:, :3])[1] * quat(y_[:, 3:])[1]      # squared overlap of the frame times the Haar measure of both rotations
for name, v, want in (('at the center of the three', vec[:, 3], .987), ('orthogonal to all three', vec[:, 0], .957)): f_ = (moved(y_, v) * v).sum(1)**2; ok(f'   a further pair {name} is found in its state with the probability {want}', (wt * f_).sum() / wt.sum(), want, 6e-4)
M = 6; w = np.ones(M + 1) / math.sqrt(M + 1); ok('transfer of a pair, equal amplitudes: <S> = M/(M+1)', (w[:-1] * w[1:]).sum(), M / (M + 1))
for k in (3, 4, 5):                                                                                                   # S_C.s for a block of k spins and one outside
    n = k + 1; H = sum(swap(n, a, k) - .5 * np.eye(2**n) for a in range(k)) / 2; w = np.unique(np.round(np.linalg.eigvalsh(H), 9)); want = sorted({round(x, 9) for tj in range(k % 2, k + 1, 2) for x in ([tj / 4] + ([-(tj + 2) / 4] if tj else []))}); ok(f'S_C.s for {k} spins: energies J/2 and -(J+1)/2', w, want)

def removal_test():
    for r in (.25, .75, .98):
        k = np.arange(2001)
        v = math.sqrt(1 - r) * r**(k / 2)
        alt = v * (-1)**(k * (k - 1) // 2)
        ok('same frequencies at r=%g' % r, abs(alt)**2, v**2)
        for z, agreement in [(v, 1.), (alt, ((1-r)/(1+r))**2)]:
            y = np.r_[z[1:], 0.]
            ok('probability of removal', np.vdot(y, y), r)
            ok('agreement after removal', abs(np.vdot(z, y))**2 / r, agreement)
            phased = z * np.exp(.37j * k)
            ok('a common phase convention', abs(np.vdot(phased[:-1], phased[1:]))**2 / r, agreement)
    v = np.sqrt(.75)**np.arange(7)
    v /= np.linalg.norm(v)
    y = np.r_[v[1:], 0.]
    ok('finite cutoff loses the last component', 1 - abs(v @ y)**2 / (y @ y), v[-1]**2)


removal_test()

print('Sec. VIII C: exchange of two subsystems in Phi for six pairs')
N = 6; J2 = sum(swap(N, a, b) - .5 * np.eye(2**N) for a, b in it.combinations(range(N), 2)) + .75 * N * np.eye(2**N); e, v = np.linalg.eigh(J2); P0 = v[:, e < 1e-9] @ v[:, e < 1e-9].T
S = np.eye(1)
for _ in range(N): S = np.kron(S, np.array([[0, 1], [-1, 0]]) / math.sqrt(2))
Phi = P0 @ S; Phi /= np.linalg.norm(Phi); both = swap(N, 0, 2) @ swap(N, 1, 3)
ok('whole pairs 1,2 and 3,4: even', (Phi * (both @ Phi @ both.T)).sum(), 1)
Q = sum((np.eye(2**N) - swap(N, a, b)) @ (np.eye(2**N) - swap(N, c, d)) / 4 for a, b, c, d in it.permutations(range(N), 4)); psi = Q @ Phi; psi /= np.linalg.norm(psi)
ok('   and after an outcome that names no pair', (psi * (both @ psi @ both.T)).sum(), 1)
x = (Phi * (swap(N, 0, 1) @ Phi)).sum(); ok('two A spins alone: even and odd with the probabilities of the triplet and the singlet', [(1 + x) / 2, (1 - x) / 2], [3 * (N - 2) / (4 * (N - 1)), (N + 2) / (4 * (N - 1))])
print('subsystem and frame: all statements hold')
