"""One time: the modular flows of nested regions: python3 regions_check.py (about a minute).
(A) Theorem 5: the flows of C = C0 C1 and C' = C0 C1 C2 agree on C0 at all times if and only if I(C0:C2|C1) = 0. (B) Theorem 6 on lattices of clusters:
the disagreement is a minimum over functions that are given outside C. (C) its decrease with the distance to the boundary. (D) ten spins, no Gaussian law."""
import numpy as np

rng = np.random.default_rng(3)


def ok(name, a, b=True, tol=1e-8):
    assert np.allclose(a, b, atol=tol), (name, a, b); print('  ok ', name)


dag = lambda a: a.conj().T
entropy = lambda r: (lambda e: -(e[e > 1e-15] * np.log(e[e > 1e-15])).sum())(np.linalg.eigvalsh(r))
flow = lambda r: (lambda e, v: -(v * np.log(e)) @ dag(v))(*np.linalg.eigh(r))


def reduced(r, dims, keep):
    r = r.reshape(dims + dims)
    for i in sorted((i for i in range(len(dims)) if i not in keep), reverse=True): r = np.trace(r, axis1=i, axis2=i + r.ndim // 2)
    d = int(np.prod([dims[i] for i in keep])); return r.reshape(d, d)


def information(r, dims):
    """I(C0:C2|C1) of Eq. (cmi)"""
    return entropy(reduced(r, dims, [0, 1])) + entropy(reduced(r, dims, [1, 2])) - entropy(reduced(r, dims, [1])) - entropy(r)


# ---- Gaussian law on a cube of clusters with correlations lambda/2d between nearest neighbors
def cube(d, L, lam):
    """4 <(D^C)^2> for the difference of two neighbors with L layers of clusters around them"""
    n = [2 * L + 2] + [2 * L + 1] * (d - 1); k = [np.arange(1, m + 1) * np.pi / (m + 1) for m in n]
    a = [np.sqrt(2 / (m + 1)) * np.sin(q * (L + 1)) for m, q in zip(n, k)]; b = np.sqrt(2 / (n[0] + 1)) * np.sin(k[0] * (L + 2)); w = (a[0] - b)**2; e = np.cos(k[0])
    if d == 1: return (w / (1 - lam * e)).sum()
    if d == 2: return (w[:, None] * a[1][None]**2 / (1 - lam * (e[:, None] + np.cos(k[1])[None]) / 2)).sum()
    return sum((w[:, None] * a[1][None]**2 * a[2][i]**2 / (1 - lam * (e[:, None] + np.cos(k[1])[None] + np.cos(q)) / 3)).sum() for i, q in enumerate(k[2]))


def limit(d, lam):
    """the same for the infinite lattice, Eq. (limitfield)"""
    if lam == 1: return 2.
    g = lambda A: 1 / np.sqrt(A**2 - (lam / d)**2); q = lambda n: np.cos((np.arange(n) + .5) * np.pi / n)
    g0 = 1 / np.sqrt(1 - lam**2) if d == 1 else g(1 - lam * q(400) / 2).mean() if d == 2 else g(1 - lam * (q(160)[:, None] + q(160)[None]) / 3).mean()
    return 2 * (g0 - (g0 - 1) / lam)


kappa = lambda d, lam: np.arccosh(1 + d * (1 / lam - 1))                       # lambda w(kappa) = 1, w = 1 + (cosh kappa - 1)/d

if __name__ == '__main__':
    print('(A) when two regions agree')

    def disagreement(r, dims):
        rc = np.kron(reduced(r, dims, [0, 1]), np.eye(dims[2])); out = []; (e1, v1), (e2, v2) = np.linalg.eigh(r), np.linalg.eigh(rc)
        for t in (.3, 1., 2.7):
            U1, U2 = (v1 * np.exp(-1j * t * np.log(e1))) @ dag(v1), (v2 * np.exp(-1j * t * np.log(e2))) @ dag(v2)
            for _ in range(3): o = rng.normal(size=(dims[0],) * 2); O = np.kron(o + o.T, np.eye(dims[1] * dims[2])); out.append(np.linalg.norm(U1 @ O @ dag(U1) - U2 @ O @ dag(U2)) / np.linalg.norm(O))
        return max(out)

    def state(n): a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); a = a @ dag(a); return a / np.trace(a).real

    dims = [2, 7, 2]; r = np.zeros((28, 28), complex); off = 0
    for (l, m), w in zip([(2, 2), (1, 3)], (.6, .4)):                          # the space of C1 is a sum of products, C0 is correlated with the first factor and C2 with the second
        P = np.zeros((28, 4 * l * m))
        for x in range(2):
            for i in range(l * m):
                for y in range(2): P[(x * 7 + off + i) * 2 + y, (x * l * m + i) * 2 + y] = 1
        r += w * P @ np.kron(state(2 * l), state(2 * m)) @ P.T; off += l * m
    U = np.kron(np.kron(np.eye(2), np.linalg.qr(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)))[0]), np.eye(2)); r = U @ r @ dag(U)
    ok('C0 and C2 independent given C1: I = 0 and the two flows agree on C0', [information(r, dims), disagreement(r, dims)], [0, 0]); assert entropy(reduced(r, dims, [0])) + entropy(reduced(r, dims, [2])) - entropy(reduced(r, dims, [0, 2])) > 1e-3
    g = state(28); a, b = information(g, dims), disagreement(g, dims); assert a > .1 and b > .1; print(f'  ok  a general state: I = {a:.3f}, disagreement {b:.2f}')
    rc = np.kron(state(8), np.eye(2) / 2); T = rng.normal(size=(8, 8)); K = flow(rc) + np.kron(np.eye(2), .4 * (T + T.T)); e, v = np.linalg.eigh(K); r = (v * np.exp(-e)) @ dag(v); r /= np.trace(r).real
    a, b = information(r, [2, 4, 2]), disagreement(r, [2, 4, 2]); assert a > .01 and b > .1; print(f'  ok  K = K_C + (operator on C1 C2), where the generators but not the flows agree with those of K_C on C0: I = {a:.3f}, disagreement {b:.2f}')

    print('(B) the disagreement as a minimum')
    side = 15; idx = np.arange(side**2).reshape(side, side); M = np.eye(side**2)
    for ax in range(2): p, q = np.take(idx, range(side - 1), ax).ravel(), np.take(idx, range(1, side), ax).ravel(); M[p, q] -= .97 / 4; M[q, p] -= .97 / 4
    v = np.zeros(side**2); v[idx[7, 7]], v[idx[7, 8]] = 1, -1; h = np.linalg.solve(M, v); C = idx[4:12, 3:11].ravel(); R = np.setdiff1d(idx.ravel(), C)
    small = np.zeros_like(h); small[C] = np.linalg.solve(M[np.ix_(C, C)], v[C]); u = h.copy(); u[C] = -np.linalg.solve(M[np.ix_(C, C)], M[np.ix_(C, R)] @ h[R])
    ok('4 <(D\' - D)^2> = 4 <D\'^2> - 4 <D^2>', (h - small) @ M @ (h - small), v @ h - v @ small); ok('   = min u (1-c) u with u = h outside C', v @ h - v @ small, u @ M @ u)
    for _ in range(100): du = np.zeros_like(u); du[C] = rng.normal(size=len(C)) * .1; assert (u + du) @ M @ (u + du) >= u @ M @ u

    print('(C) decrease with the distance L to the boundary, relative to the limit')
    for d, Ls in ((1, (4, 8, 16, 32)), (2, (4, 8, 16, 32)), (3, (4, 8, 16, 32))):
        D = np.array([1 - cube(d, L, 1.) / 2 for L in Ls]); s = np.log(D[:-1] / D[1:]) / np.log(2); print(f'      lambda=1,   d={d}: exponents {np.round(s, 2)}'); assert np.all(np.diff(s) > 0) and s[-1] < d and d - s[-1] < .2
        D = np.array([1 - cube(d, L, .9) / limit(d, .9) for L in (3, 4, 5, 6)]); s = -np.diff(np.log(D)); print(f'      lambda=0.9, d={d}: rates per layer {np.round(s, 3)}, 2 kappa = {2 * kappa(d, .9):.3f}'); assert np.all(s > 2 * kappa(d, .9) - .02)
    ok('length 1/(2 kappa) = l/sqrt(8d(1-lambda)) for lambda near 1', [2 * kappa(d, 1 - 1e-6) / np.sqrt(8 * d * 1e-6) for d in (1, 2, 3)], [1, 1, 1], 1e-3)

    print('(D) ten spins in a chain: flow of the central m spins against the whole, and I(center : outer spins | layer)')
    S = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]; N = 10

    def op(ms):
        T = np.eye(1)
        for i in range(N): T = np.kron(T, ms.get(i, np.eye(2)))
        return T

    dot = lambda i, j: sum(op({i: m, j: m}) for m in S).real
    H = sum(dot(i, i + 1) for i in range(N - 1)); E, V = np.linalg.eigh(H); com = lambda a, b: a @ b - b @ a; O = dot(4, 5)
    for beta in (.5, 1, 2, 4):
        w = np.exp(-beta * (E - E[0])); rho = (V * (w / w.sum())) @ V.T; norm = lambda a: np.sqrt(np.trace(a @ rho @ a.T)); res = []; whole = entropy(rho); outer = entropy(reduced(rho, [2] * N, [0, 1, 2, 3, 6, 7, 8, 9]))
        for m in (2, 4, 6, 8):
            k = (N - m) // 2; r = np.einsum('iajibj->ab', rho.reshape(2**k, 2**m, 2**k, 2**k, 2**m, 2**k)); K = np.kron(np.kron(np.eye(2**k), flow(r)), np.eye(2**k))
            layer = entropy(reduced(rho, [2] * N, [i for i in range(k, N - k) if i not in (4, 5)])) if m > 2 else 0
            res.append((norm(com(K - beta * H, O)) / norm(com(beta * H, O)), entropy(r) + outer - layer - whole))
        res = np.array(res); assert np.all(np.diff(res, axis=0) < 0) and abs(res[0, 0] - 1) < 1e-9; print(f'      beta={beta}: disagreement {' '.join(f'{x:.2g}' for x in res[:, 0])}, information {' '.join(f'{x:.2g}' for x in res[:, 1])}')
    print('regions: all statements hold')
