"""One local unit for interacting clocks. Use the same joint state at both ends."""
import numpy as np


def comm(x, y):
    return x @ y - y @ x


def singlet(i, j):
    perm = np.arange(16).reshape((2,) * 4).swapaxes(i - 1, j - 1).ravel()
    return (np.eye(16) - np.eye(16)[perm]) / 2


def generator(state):
    p, e = np.linalg.eigh(state)
    assert p.min() > 0 and np.isclose(p.sum(), 1)
    return (e * (-np.log(p))) @ e.T


def contact(q, m):
    return q / m + (1 - 1 / m) * np.eye(16) / 4


def check():
    x, y = singlet(1, 2), singlet(3, 4)
    joint = contact(x, 3) @ contact(y, 5)
    k0 = generator(joint)
    np.testing.assert_allclose(k0 - np.trace(k0) * np.eye(16) / 16,
                               -np.log(3)*(x - np.eye(16)/4)
                               -np.log(2)*(y - np.eye(16)/4), atol=1e-14)
    assert np.linalg.norm(comm(comm(k0, x), y)) < 1e-13
    k = generator((joint + contact(singlet(2, 3), 3) / 4) / 2)
    cross = comm(comm(k, x), y)
    np.testing.assert_allclose(cross, comm(comm(k, y), x), atol=1e-14)
    strength = np.linalg.norm(cross, 2)
    print("operator norm of mixed response", strength)
    assert strength > .01
    # Compare different trial conversion factors on the same pair of probes.
    for delta in [0., .003, .02]:
        for ra, rb in [(1., 1.), (.2, 2.), (1.1, 1.)]:
            h = k + delta * singlet(1, 4)
            ea = comm(h, x) - ra * comm(k, x)
            eb = comm(h, y) - rb * comm(k, y)
            np.testing.assert_allclose((ra-rb)*cross, comm(eb, x)-comm(ea, y), atol=1e-13)
            assert abs(ra-rb)*strength <= 2*(np.linalg.norm(ea, 2) + np.linalg.norm(eb, 2)) + 1e-13
    print("Local calibration checks passed")


if __name__ == "__main__":
    check()
