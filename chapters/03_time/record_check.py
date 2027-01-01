"""Where the interaction that writes a record comes from (Sec. VII C of chapter.tex): python3 record_check.py (some seconds).
Two spins S and L spins around them have the density matrix rho = exp(-w sum_b S.s_b)/Z of a weakly correlated state. An outcome finds S in a superposition
of the total spins 0 and 1, and everything evolves with -ln rho."""
from functools import reduce
import numpy as np

SPIN = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
SING, TRIP = np.array([0, 1, -1, 0]) / 2**.5, np.array([0, 1, 1, 0]) / 2**.5
BASIS = np.array([SING, TRIP, [1, 0, 0, 0], [0, 0, 0, 1]])


def op(m, i, n): return reduce(np.kron, [m if k == i else np.eye(2) for k in range(n)])


def entropy(r): e = np.linalg.eigvalsh(r); e = e[e > 1e-15]; return float(-(e * np.log(e)).sum())


def part(r, keep, n):
    ix = list(range(2 * n))
    for k in set(range(n)) - set(keep): ix[n + k] = k
    return np.einsum(r.reshape([2] * 2 * n), ix, list(keep) + [n + k for k in keep]).reshape(2**len(keep), -1)


def model(L, w):
    """rho before the outcome, the state after it, and the evolution with -ln rho"""
    n = L + 2; H = w * sum(op(s, a, n) @ op(s, b, n) for s in SPIN for a in (0, 1) for b in range(2, n)); e, U = np.linalg.eigh(H); p = np.exp(-e); rho = (U * p / p.sum()) @ U.conj().T
    psi = (SING + TRIP) / 2**.5; P = np.kron(np.outer(psi, psi), np.eye(2**L)); r0 = P @ rho @ P; r0 /= np.trace(r0).real
    return rho, r0, lambda t: (U * np.exp(-1j * e * t)) @ U.conj().T @ r0 @ U @ (np.exp(1j * e * t)[:, None] * U.conj().T)


def numbers(r, n):
    """probability of total spin 0, coherence between 0 and 1, sum of the entropies of S and of the spins around"""
    m = BASIS.conj() @ part(r, [0, 1], n) @ BASIS.T; return m[0, 0].real, 2 * np.linalg.norm(m[0, 1:]), entropy(part(r, [0, 1], n)) + sum(entropy(part(r, [b], n)) for b in range(2, n))


if __name__ == '__main__':
    for c in (.05, .01, .002):
        info = (1 + 3 * c) / 4 * np.log(1 + 3 * c) + 3 * (1 - c) / 4 * np.log(1 - c); J = np.log((1 + 3 * c) / (1 - c)); assert abs(J / 4 / c - 1) < 1.1 * c and abs(info / 1.5 / c**2 - 1) < c
    print('  ok  two spins: J = 4c, information 3c^2/2, to first order in c')
    th = np.linspace(0, 2 * np.pi / 3, 200); g = abs(2 * np.exp(1j * th / 2) + np.exp(-1j * th)) / 3; assert g[0] == 1 and abs(g[-1] - 1 / 3) < 1e-12 and np.all(np.diff(g) < 0)
    rho, r0, U = model(1, .02); assert max(abs(numbers(U(t / .02), 3)[1] - x) for t, x in zip(th[::20], g[::20])) < 1e-4; print('  ok  one spin around: the coherence is |2 exp(iwt/2) + exp(-iwt)|/3 and falls to 1/3 at wt = 2 pi/3')
    L, w = 6, .02; n = L + 2; rho, r0, U = model(L, w); H = -4 / 3 * sum(np.trace(rho @ op(s, 0, n) @ op(s, 2, n)).real for s in SPIN); I = lambda r: entropy(part(r, [0, 1], n)) + entropy(part(r, [2], n)) - entropy(part(r, [0, 1, 2], n))
    T = sum(entropy(part(r0, [b], n)) for b in range(2, n)) - entropy(part(r0, list(range(2, n)), n)); s0 = numbers(r0, n); print(f'      correlation {H:.4f}, information before the outcome {I(rho):.1e}, after it {abs(I(r0)):.0e}, among the six {T:.1e}')
    assert abs(H - .005) < 1e-4 and 7e-5 < I(rho) < 8e-5 and abs(I(r0)) < 1e-10 and 3e-8 < T < 5e-8
    t = np.pi / 3 / w; a, b = numbers(U(t), n), numbers(U(-t), n); print(f'      at wt = pi/3: P(0) {a[0]:.3f}, coherence {a[1]:.3f} and {b[1]:.3f} on the other side, sum of the entropies +{a[2] - s0[2]:.2f} and +{b[2] - s0[2]:.2f}')
    assert abs(a[0] - .5) < 1e-9 and abs(a[1] - .12) < .005 and abs(a[1] - b[1]) < 1e-3 and abs(a[2] - s0[2] - 1.23) < .01 and all(numbers(U(x / w), n)[2] > s0[2] - T for x in np.linspace(-6, 6, 41))
    print('record: all statements hold')
