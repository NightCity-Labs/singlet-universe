"""Connections as one covariant measurement on a singlet, using only small spin matrices."""
from itertools import combinations
from math import comb, prod

import numpy as np


def pairings(sites):
    if not sites:
        yield ()
        return
    a, *rest = sites
    for b in rest:
        for tail in pairings([x for x in rest if x != b]):
            yield ((a, b),) + tail


def state(pairs):
    singlet = np.array([0., 1., -1., 0.]) / np.sqrt(2)
    v = np.ones(1)
    for _ in pairs:
        v = np.kron(v, singlet)
    order = np.argsort([i for ab in pairs for i in ab])
    return v.reshape([2] * len(order)).transpose(order).ravel()


def swap(n, a, b):
    return np.eye(2**n).reshape([2]*n + [-1]).swapaxes(a, b).reshape(2**n, -1)


def total(n, sites):
    # J^2 = 3n/4 + sum(P_ab - 1/2), n here the size of the subset.
    k = len(sites)
    return (k*(4-k)/4 * np.eye(2**n)
            + sum(swap(n, a, b) for a, b in combinations(sites, 2)))


def check_measure(n):
    w, u = np.linalg.eigh(total(n, range(n)))
    z = u[:, abs(w) < 1.e-9]
    d = z.shape[1]
    eye = np.eye(2**n)
    for a in range(n):
        terms = [(eye - swap(n, a, b))/2 for b in range(n) if b != a]
        np.testing.assert_allclose(sum(terms) @ z * 4/(n+2), z, atol=1e-12)
    ways = list(pairings(range(n)))
    columns = np.stack([state(m) for m in ways], axis=1)
    weight = prod(4/(r+2) for r in range(n, 0, -2))
    assert np.isclose(weight * len(ways), d)
    np.testing.assert_allclose(weight * columns @ columns.T, z @ z.T, atol=1e-12)
    # The signed exchange kernel of chapter 5 acts in a redundant basis.
    V = np.sqrt(weight) * columns.T
    gram = V @ V.T
    np.testing.assert_allclose(gram @ gram, gram, atol=2e-12)
    step = eye.astype(complex)
    path = gram.astype(complex)
    for a, b, angle in ((0, 1, .41), (0, n-1, -.29), (1, n-1, .68)):
        if a == b:
            continue
        perm = list(range(n))
        perm[a], perm[b] = b, a
        signed = np.zeros_like(gram)
        for k, m in enumerate(ways):
            pairs = [(perm[i],perm[j]) for i,j in m]
            new = tuple(sorted((min(i,j),max(i,j)) for i,j in pairs))
            signed[ways.index(new), k] = (-1)**sum(i>j for i,j in pairs)
        U = np.cos(angle)*eye - 1j*np.sin(angle)*swap(n, a, b)
        K = np.cos(angle)*gram - 1j*np.sin(angle)*(signed @ gram)
        np.testing.assert_allclose(K, V @ U @ V.T, atol=2e-12)
        path, step = K @ path, U @ step
    np.testing.assert_allclose(path.conj().T @ path, gram, atol=2e-12)
    np.testing.assert_allclose(path, V @ step @ V.T, atol=2e-12)
    for c in range(1, n):
        q = np.array([sum(i<c<=j for i,j in m) for m in ways])
        first = (V.T*q) @ V
        pred = (c*(n-c)*eye + 4*total(n, range(c)))/(n+2)
        np.testing.assert_allclose(first @ z, pred @ z, atol=2e-12)
    if n == 4:
        start = columns[:,0]
        zero = (eye-swap(4,0,2))/2
        w0, w1 = [start @ x @ start for x in (zero,eye-zero)]
        np.testing.assert_allclose([w0,w1], [.25,.75])
        for overlap in (1, 0, -1, .4j):
            rec = np.array([overlap, np.sqrt(1-abs(overlap)**2)])
            ret = w0*np.array([1.,0.])+w1*rec
            assert np.isclose(np.vdot(ret,ret), (5+3*overlap.real)/8)
        q12 = np.array([sum(i<2<=j for i,j in m) for m in ways])
        assert np.isclose(q12 @ abs(V @ start)**2, 2/3)
        assert np.isclose(start @ total(4,range(2)) @ start, 0.)
    # Stop at q reports. Enumerate partial lists by deleting edges. The
    # projector on their residual singlet space is found without counting
    # matchings on the leftover spins.
    for q in range(n//2+1):
        lists = {links for m in ways for links in combinations(m, q)}
        nr = n-2*q
        rank = comb(nr, nr//2)//(nr//2+1)
        effects = np.zeros((d, d))
        for links in lists:
            basis = z
            for a, b in links:
                flipped = basis.reshape([2]*n+[d]).swapaxes(a,b).reshape(-1,d)
                basis = (basis-flipped)/2
            proj = z.T @ basis
            assert np.isclose(np.trace(proj), rank)
            np.testing.assert_allclose(proj @ proj, proj, atol=1e-12)
            effects += d/(len(lists)*rank) * proj
        np.testing.assert_allclose(effects, np.eye(d), atol=1e-12)
    # A connection count for two frames. Sum the positive effects before
    # taking a square root and check both marginals of the pure result.
    counts = [sum(a < n//2 <= b for a, b in m) for m in ways]
    operators = []
    for count in set(counts):
        v = columns[:, np.array(counts) == count]
        e = weight * v @ v.T
        eig, vec = np.linalg.eigh(z.T @ e @ z)
        op = (z @ vec * np.sqrt(np.maximum(0., eig))) @ (z @ vec).T
        operators.append(op)
        psi = op @ z @ z.T / np.sqrt(d)
        prob = np.vdot(psi, psi)
        assert np.isclose(prob, v.shape[1]/len(ways))
        mean = v @ v.T / v.shape[1]
        for rho in (psi.T @ psi, psi @ psi.T):
            np.testing.assert_allclose(rho/prob, mean, atol=2.e-12)
    np.testing.assert_allclose(sum(a.T @ a for a in operators), z @ z.T, atol=2.e-12)
    if n == 4:
        # A recorded count and a resolved partner list are different operations.
        assert not np.isclose(columns[:, 0] @ columns[:, 1], 0)
        assert any(not np.allclose(a @ a, a) for a in operators)
    print(f'  ok  {n} spins, {len(ways)} matchings, singlet dimension {d}')


def boundary(n):
    # Work in real, orthonormal singlet bases at the two sizes. No matching
    # weights or dimensions enter the construction of the insertion matrices.
    def basis(k):
        vals, vecs = np.linalg.eigh(total(k, range(k)))
        return vecs[:, abs(vals) < 1.e-9]

    z, old = basis(n), basis(n-2)
    d, r = z.shape[1], old.shape[1]
    pair = state(((0, 1),))
    maps = []
    for a, b in combinations(range(n), 2):
        ins = np.kron(pair[:, None], old).reshape([2]*n+[r])
        ins = np.moveaxis(ins, (0, 1), (a, b)).reshape(-1, r)
        op = z.T @ ins
        np.testing.assert_allclose(z @ op, ins, atol=2e-12)
        np.testing.assert_allclose(op.T @ op, np.eye(r), atol=2e-12)
        q = z.T @ ((np.eye(2**n)-swap(n, a, b))/2) @ z
        np.testing.assert_allclose(op @ op.T, q, atol=2e-12)
        maps.append(op)
    L, s = len(maps), n*(n+2)/8
    np.testing.assert_allclose(sum(a @ a.T for a in maps), s*np.eye(d), atol=2e-12)
    step = sum(np.kron(a, a) for a in maps)/np.sqrt(L*s)
    small, large = np.eye(r).ravel()/np.sqrt(r), np.eye(d).ravel()/np.sqrt(d)
    np.testing.assert_allclose(step @ small, large, atol=2e-12)
    np.testing.assert_allclose(step.T @ large, small, atol=2e-12)
    assert np.isclose(np.linalg.norm(step, 2), 1)
    assert np.isclose((large @ np.kron(maps[0], maps[0]) @ small)**2, s/L)

    def resolution(k, subspace):
        ways = list(pairings(range(k)))
        rows = np.stack([state(m) @ subspace for m in ways])
        return np.sqrt(subspace.shape[1]/len(ways))*rows

    v, u = resolution(n, z), resolution(n-2, old)
    T = v @ maps[0] @ u.T
    np.testing.assert_allclose(T.T @ T, u @ u.T, atol=2e-12)
    np.testing.assert_allclose(T @ T.T, v @ maps[0] @ maps[0].T @ v.T, atol=2e-12)
    print(f'  ok  insert and remove two units at {n} spins per species')


def triangle():
    # Order the six spins as XX YY ZZ. Compare the uniform matching effect
    # with a mixture of the jjj singlets for j = 0, 1.
    n = 6
    frames = [range(i, i+2) for i in range(0, n, 2)]
    ways = [m for m in pairings(range(n)) if all(a//2 != b//2 for a, b in m)]
    assert len(ways) == 8
    v = np.stack([state(m) for m in ways], axis=1)
    matching = v @ v.T / len(ways)
    j2 = [total(n, h) for h in frames]
    parent = total(n, range(n))
    w, u = np.linalg.eigh(parent + sum(2*np.eye(64)-a for a in j2))
    assert np.sum(abs(w) < 1.e-10) == 1
    zero = state(((0, 1), (2, 3), (4, 5)))
    other = .25*np.outer(zero, zero) + .75*np.outer(u[:, 0], u[:, 0])
    diff = (j2[0]-j2[1])/2
    for rho, expected in ((matching, 3/8), (other, 0.)):
        np.testing.assert_allclose(parent @ rho, 0, atol=1e-12)
        for i, j in frames:
            p = swap(n, i, j)
            np.testing.assert_allclose(p @ rho @ p, rho, atol=1e-12)
            order = [i, j] + [k for k in range(6) if k not in (i, j)]
            view = rho.reshape([2]*12).transpose(order+[k+6 for k in order])
            reduced = np.einsum('aibi->ab', view.reshape(4, 16, 4, 16))
            np.testing.assert_allclose(reduced, np.eye(4)/4, atol=1e-12)
        for i, j in combinations(range(n), 2):
            c = (1-2*np.trace(rho @ swap(n, i, j)))/3
            assert np.isclose(c, 0 if i//2 == j//2 else 1/4)
        assert np.isclose(np.trace(rho @ diff @ diff), expected)
    print('  ok  same frame states and pair correlations, squared difference 3/8 and 0')


def all_sizes():
    # Direct spin expansion on a matching, without a matrix of dimension 2^(3K).
    # In a product of singlets each scalar pair term 2s_i.s_j has norm squared
    # 3/4. Its only overlap on another frame is with the two actual partners.
    for k in (2, 4, 6, 32, 128):
        q = k//2
        xy = [(i, k+i) for i in range(q)]
        xz = [(q+i, 2*k+i) for i in range(q)]
        yz = [(k+q+i, 2*k+q+i) for i in range(q)]
        links = xy+xz+yz
        index = {x:i for i, e in enumerate(links) for x in e}
        def excited(p):
            return {tuple(sorted((index[a], index[b]))) for a, b in combinations(p, 2)}
        x, y = excited(range(k)), excited(range(k, 2*k))
        delta = 3*len(x ^ y)/(4*k*k)
        assert np.isclose(delta, 3*(k*(k-1)-q*(q-1))/(4*k*k))
        if k == 4:
            assert np.isclose(delta, 15/32)
        assert sum((2*j+1)*(comb(k, q-j)-(comb(k, q-j-1) if j < q else 0))
                   for j in range(q+1)) == 2**k
    print('  ok  triangle contraction through 128 spins per frame')


def check_connections():
    for n in (2, 4, 6, 8):
        check_measure(n)
        boundary(n)
    triangle()
    all_sizes()


if __name__ == '__main__':
    check_connections()
