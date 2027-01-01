"""Chapter 18. Four contacts from spin amplitudes in units Gamma_2=1."""
from itertools import combinations
from functools import reduce

import numpy as np


def check(actual, expected, tol=1e-12):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def area_plane():
    """Form the ordered area from swaps on the two six-spin singlet spaces."""
    eye = np.eye(64)
    two, b, three, one, f, u = range(6)

    def swap(i, j):
        return eye.reshape([2]*6+[64]).swapaxes(i, j).reshape(64, 64)

    casimir = sum(swap(i, j) for i, j in combinations(range(6), 2)) - 3*eye
    eig, vec = np.linalg.eigh(casimir)
    singlets = vec[:, abs(eig) < 1e-10]
    assert singlets.shape[1] == 5
    x, y, pair = [(eye+swap(i, j))/2 for i, j in
                  [(two, b), (three, one), (f, u)]]
    mixed = eye - (swap(two, u)+swap(b, u)+swap(two, b))/3
    block = pair @ swap(f, two) @ mixed @ swap(f, b) @ (eye-pair)/2
    w = singlets.T @ block @ singlets
    w = w.reshape(-1)/np.linalg.norm(w)
    k = np.kron(singlets.T @ x @ y @ pair @ singlets, np.eye(5))
    p = w @ k @ w
    check(p, 1/3)
    q = np.linalg.norm(k @ w - p*w)
    n = (k @ w - p*w)/q
    basis = np.column_stack([w, n])
    check(basis.T @ basis, np.eye(2))
    check(k @ basis, basis @ (basis.T @ k @ basis))
    return basis.T @ k @ basis, q


eye = np.eye(2)
T = -0.5j*np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
singlet = np.array([0., 1., -1., 0.])/np.sqrt(2)


def comm(a, b):
    return a @ b - b @ a


def rotation(i, angle):
    return np.cos(angle/2)*eye + 2*np.sin(angle/2)*T[i]


def check_turns(k, q):
    r = np.diag([1., -1.])
    c0 = (k-r @ k @ r)/2
    check(c0, [[0, q], [q, 0]])
    # Left-invariant derivatives in the lower-branch axes.
    for c in (0., k[1, 1]-k[0, 0], -.73):
        eig, vec = np.linalg.eigh(c0 + np.diag([0, c]))
        gap = eig[1] - eig[0]
        upper = vec[0, 1]**2
        check(upper, (1-c/gap)/2)
        b0 = np.vstack([v*eye for v in vec[0]])
        derivs = [np.vstack([np.zeros((2, 2)), vec[0, 1]*t]) for t in T]
        a = [b0.T @ deriv for deriv in derivs]
        e = T/gap
        torsion = comm(a[0], e[1]) - comm(a[1], e[0]) - e[2]
        check(torsion, (2*upper-1)*e[2])
        assert (np.linalg.norm(torsion) < 1e-10) == (c == 0.)
        # All choices have the same normal derivative and point curvature.
        normal = [(np.eye(4)-b0 @ b0.T) @ dg * gap for dg in derivs]
        prod = normal[0].conj().T @ normal[1]
        check(prod-prod.conj().T, -q*q*T[2])
    return c0


def corners(factors):
    """Build the eight spins before making the four corner projections."""
    edges = [np.kron(eye, gate) @ singlet for gate in factors]
    state = reduce(np.kron, edges).reshape((2,)*8)
    # Pairs at a corner are the end of one edge and start of the next.
    state = state.transpose(7, 0, 1, 2, 3, 4, 5, 6).reshape((4,)*4)
    for count in range(1, 5):
        state = np.tensordot(singlet, state, axes=1)
        probability = np.linalg.norm(state)**2
        if count < 4:
            check(probability, 4.**(-count))
    return 64*probability


def square(c, side):
    eig, vec = np.linalg.eigh(c)
    h = eig[1]
    x, y = [rotation(i, 2*h*side) for i in [0, 1]]
    labels = [eye, x, x @ y, y]
    frames = [np.vstack([vec[0, 0]*eye, vec[0, 1]*g]) for g in labels]
    links = []
    raw = []
    prob = 1.
    for a in range(4):
        b = (a+1) % 4
        m = frames[b].conj().T @ frames[a]
        left, singular, right = np.linalg.svd(m)
        check(singular, np.full(2, np.cos(h*side/2)))
        prob *= singular[0]**2
        link = left @ right
        relative = labels[b].conj().T @ labels[a]
        check(link @ link, relative)
        links.append(link)
        raw.append(relative)
    check(prob, np.cos(h*side/2)**8)
    answer = corners(links)
    check(answer, (1-2*np.sin(h*side/2)**4)**2)
    # One common unobserved label gives the identity in both alternatives.
    check(corners(raw), 1.)
    check(corners([eye]*4), 1.)
    return 4*(1-answer)/side**4


if __name__ == "__main__":
    area, q = area_plane()
    selected = check_turns(area, q)
    samples = [square(selected, side) for side in [2., .8, .2, .08, .04]]
    assert np.all(np.diff(samples) > 0)
    # Remove the leading finite-area error using the last two squares.
    check((4*samples[-1]-samples[-2])/3, q**4, 1e-8)
    print("Four-contact estimates", samples)
    print("Continuum value", q**4)
