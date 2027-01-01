"""The direction of time, Theorem 8: python3 direction_check.py (a few seconds).
A system with two states interacts with blocks of three pairs with j = 1/2, whose multiplicity spaces are in the maximally entangled state Omega of 2 x 2 states.
The interactions act on the A spins of the blocks and are random in every step. The whole state is a vector, and the entropies are those of its parts."""
import numpy as np

PAULI = [np.array(m, complex) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]


def entropies(blocks, sequence, strength, seed):
    """entropy of the system and sum over the blocks after each step; sequence[i] is the block that takes part in the step i"""
    rng = np.random.default_rng(seed); axis = lambda: sum(a * b for a, b in zip((lambda n: n / np.linalg.norm(n))(rng.normal(size=3)), PAULI))
    dims = [2] + [2, 2] * blocks; psi = np.array([1, 0], complex)
    for _ in range(blocks): psi = np.kron(psi, np.array([1, 0, 0, 1]) / np.sqrt(2))
    psi = psi.reshape(dims)

    def part(axes):
        s = np.linalg.svd(np.moveaxis(psi, axes, range(len(axes))).reshape(2**len(axes), -1), compute_uv=False)**2; s = s[s > 1e-14]; return -(s * np.log(s)).sum()

    out = [(0., 0.)]
    for b in sequence:
        turn = np.cos(.6) * np.eye(2) - 1j * np.sin(.6) * axis(); U = (np.cos(strength) * np.eye(4) - 1j * np.sin(strength) * np.kron(axis(), axis())) @ np.kron(turn, np.eye(2))
        psi = np.moveaxis(np.tensordot(U.reshape(2, 2, 2, 2), psi, axes=([2, 3], [0, 1 + 2 * b])), [0, 1], [0, 1 + 2 * b]); out.append((part([0]), sum(part([1 + 2 * i, 2 + 2 * i]) for i in range(blocks))))
    return np.array(out)


if __name__ == '__main__':
    for seed in range(20):
        new = entropies(8, range(8), .6, seed).sum(1); assert np.all(np.diff(new) > -1e-9)
    print('  ok  a new block in each step: the sum of the entropies does not decrease in any of 20 x 8 steps')
    low, falls = 9., 0
    for seed in range(20): old = entropies(2, [0, 1] * 20, .6, seed).sum(1); low = min(low, old[1:].min()); falls += (np.diff(old) < -1e-9).sum()
    assert low > 0 and falls > 0; print(f'  ok  two blocks used in turn: it decreases in {falls} of 800 steps, and its smallest value after the outcome is {low:.3f}, against 0 at the outcome')
    print('direction: all statements hold')
