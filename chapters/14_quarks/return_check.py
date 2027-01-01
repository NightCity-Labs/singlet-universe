"""The return of the lost amplitude (Appendix "The return of the lost amplitude"), built from the permutations of four spins: python3 return_check.py"""
import itertools, math, sys
import numpy as np
bad = []


def check(name, ok, note=''):
    print('ok  ' if ok else 'FAIL', name, note)
    if not ok: bad.append(name)


q = 1 / (32 * math.pi); t = q / 3; a = 1 - 2 * t; b = 2 * math.sqrt(t * (1 - t))
AXES = np.array([[1, -1, 0, 0], [1, 1, -2, 0], [-1, -1, -1, 3]]) / np.sqrt([[2], [6], [12]])           # x, y, s


def perm(p): m = np.zeros((4, 4)); m[list(p), range(4)] = 1; return AXES @ m @ AXES.T


def root(m): w, v = np.linalg.eigh((m + m.T) / 2); return (v * np.sqrt(w.clip(0))) @ v.T


one = np.eye(9); e = np.eye(3); unit = e.reshape(9) / math.sqrt(3); pair = lambda i, j: (np.kron(e[i], e[j]) + np.kron(e[j], e[i])) / math.sqrt(2)
B = sum(np.kron(perm(p), perm(p)) for p in ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))) / 4 - np.outer(unit, unit)
r, v, r2, v2 = pair(0, 1), pair(0, 2), (np.kron(e[0], e[0]) - np.kron(e[1], e[1])) / math.sqrt(2), pair(1, 2)
R = np.outer(r, r) + np.outer(r2, r2); V = np.outer(v, v) + np.outer(v2, v2); C = R + V; N = C - B
check('the projector on s is the mean of the exchanges of the spins 1, 2, 3', np.allclose((perm((1, 0, 2, 3)) + perm((2, 1, 0, 3)) + perm((0, 2, 1, 3))) / 3, np.diag([0, 0, 1])))
A = 2 * (B @ V - V @ B); F1, G = one - 2 * B, one - 2 * V
check('half the difference of the two orders, A^T A = 8/9 C', np.allclose(A, (F1 @ G - G @ F1) / 2) and np.allclose(A.T @ A, 8 / 9 * C) and np.allclose(N @ N, N))


def evolved(J, h):
    """the evolution at the phase pi, between states with the surroundings h. J: the question about the partner on what is recorded"""
    d = len(h); up = lambda m: np.kron(m, np.eye(d)); F = np.eye(9 * d) - 2 * np.kron(B, J); E = np.eye(9 * d) / 2 + (up(G) @ F + F @ up(G)) / 4
    mark = up(A).T @ root(E) @ up(N) @ root(E) @ up(A); w, u = np.linalg.eigh(np.eye(9 * d) - mark); level = -np.log(w); gap = level.max() - level.min()
    inside = np.kron(one, h.reshape(d, 1)); return E, mark, gap, inside.T @ ((u * np.exp(-1j * math.pi * (level - level.min()) / gap)) @ u.T) @ inside


E, mark, gap, U = evolved(np.array([[q]]), np.array([1.])); k = [math.sqrt(t) * x + math.sqrt(1 - t) * y for x, y in ((r, v), (r2, v2))]
signs = [s for s in itertools.product((1, -1), repeat=2) if np.allclose(mark, 16 / 27 * sum(np.outer(x, x) for x in (math.sqrt(t) * r + s[0] * math.sqrt(1 - t) * v, math.sqrt(t) * r2 + s[1] * math.sqrt(1 - t) * v2)))]
check('E = 1 - C + (1 - t) R + 2 t V', np.allclose(E, one - C + (1 - t) * R + 2 * t * V)); check('the three steps single out one state at each axis, with 16/27', len(signs) == 1 and signs[0][0] == 1, str(signs))
S = np.array([[x @ U @ y for y in (r, v)] for x in (r, v)]); check('ln(27/11), and the reflection with a = 1 - p/2 and b = (p - p^2/4)^(1/2)', abs(gap - math.log(27 / 11)) < 1e-9 and np.allclose(S, [[a, -b], [-b, -a]]), f'{a:.6f} {b:.6f}')
check('all other states of the two labels stay', np.allclose(U @ (one - C), one - C))
alpha = np.array([math.sqrt(q), math.sqrt(1 - q)]); _, mark2, _, U2 = evolved(np.outer(alpha, alpha), np.array([1., 0])); J = np.outer(alpha, alpha)
check('with the partner in the record 0.0094 returns', abs(abs(v @ U2 @ r) - math.sqrt(8) * q / 3) < 1e-6 and round(abs(v @ U2 @ r), 4) == .0094 and np.allclose(mark2, 16 / 27 * (np.kron(V, np.eye(2) - J) + np.kron(B, J)), atol=1e-6))
for n in (3, 4, 5, 6):                                                                                   # two states for each block, the block of the quark (bit 0) in the state 1 and the others in 0
    d = 2**n; move = lambda p: np.array([[float(all((y >> p[i]) & 1 == (x >> i) & 1 for i in range(n))) for x in range(d)] for y in range(d)]); full = sum(move(p) for p in itertools.permutations(range(n))) / math.factorial(n)
    outer = sum(move((0, *p)) for p in itertools.permutations(range(1, n))) / math.factorial(n - 1); put = np.kron(np.eye(d // 2), np.array([[0.], [1.]])); M = put.T @ outer @ full @ outer @ put / 4
    w = np.linalg.eigvalsh(M); state = np.eye(d // 2)[0]; check(f'{n} blocks: the smallest value 1/4n, and the state has it', abs(w[w > 1e-9].min() - 1 / (4 * n)) < 1e-9 and np.allclose(M @ state, state / (4 * n)))
text = ' '.join(open(__file__.replace('return_check.py', 'chapter.tex')).read().split()); check('the numbers are in the text', all(x in text for x in (r'\tfrac{16}{27}\,P_k', r'\ln\frac{27}{11}')))
sys.exit(f'FAILED: {bad}' if bad else 0)
