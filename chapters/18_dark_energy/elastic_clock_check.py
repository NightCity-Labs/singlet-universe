"""Finite spin and packet checks for the elastic vacuum comparison of Chapter 18."""
import numpy as np
from numpy.testing import assert_allclose as close

I = np.eye(2)
spin = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2
singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)


def total(component, vector, count):
    """Apply one component of the total spin in a product basis."""
    v = vector.reshape((2,) * count + (-1,))
    return sum(np.moveaxis(np.tensordot(component, v, axes=(1, i)), 0, i)
               for i in range(count)).reshape(vector.shape)


def site():
    # The upper magnetic state of each three-spin doublet and its lowered state.
    _, e1, e2, _, e4, *_ = np.eye(8)
    lower = spin[0] - 1j * spin[1]
    a, b = [np.column_stack([v, total(lower, v, 3)]) for v in
            ((e2-e4)/np.sqrt(2), (2*e1-e2-e4)/np.sqrt(6))]
    start = np.kron(b, np.kron(np.kron(a, a) @ singlet, singlet)[:, None])
    exits = [start.reshape(8, 8, 8, 4, 2).swapaxes(0, i).reshape(-1, 2)
             for i in [1, 2]]
    all_exits = np.column_stack([start] + exits)
    close(all_exits.conj().T @ all_exits, np.eye(6), atol=1e-14)
    v = sum(exits) / np.sqrt(2)
    closed = np.kron(v, I) @ singlet
    for component in spin:
        close(total(component, v, 11), v @ component, atol=1e-14)
        close(total(component, closed, 12), 0, atol=1e-14)


def angular():
    # Form Y on the encoded doublet R, spin i and the packet, in that order.
    for count in (1, 2, 3, 4):
        packet = np.eye(2**count)
        prep = np.kron(singlet[:, None], packet)
        j = [total(a, packet, count) for a in spin]
        d2 = packet + 4 * sum(a @ a for a in j)
        y = 3 * np.eye(4*len(packet)) + 4 * sum(
            np.kron(np.kron(a, a), packet) + np.kron(np.kron(I, a), b)
            for a, b in zip(spin, j))
        bmat = np.eye(len(y)) - y
        close(prep.conj().T @ y @ prep, 0, atol=1e-13)
        close(bmat @ bmat @ prep, prep @ d2, atol=1e-13)
        vals, vecs = np.linalg.eigh(y)
        # Reconstruct the centered oriented logarithm without reading d.
        m = 10**7
        ref = -0.5 * (np.log1p(3/m) + np.log1p(-1/m))
        g = (m+1)*np.sign(1-vals)*(-np.log1p(vals/m) - ref)
        dv, du = np.linalg.eigh(d2)
        dmat = (du*np.sqrt(dv)) @ du.conj().T
        close((vecs*g) @ vecs.conj().T @ prep, prep @ dmat, atol=2e-6)


def packet_test(probs, cuts):
    u = np.sqrt(np.array(probs, dtype=float))
    u /= np.linalg.norm(u)
    d = np.arange(1, len(u)+1)
    v = u * np.sqrt(d / np.dot(d, u*u))
    # Form the elastic insertion with an explicit projector for each record.
    subsets = [u * mask for mask in cuts]
    rays = [w/np.linalg.norm(w) for w in subsets]
    proj = sum(np.outer(w, w) for w in rays)
    close(proj @ u, u, atol=1e-14)
    step = 1e-6
    fwd = np.diag(np.exp(-1j*step*d))
    cmat = -(fwd @ proj @ fwd).imag/step
    close(cmat, d[:, None]*proj + proj*d, atol=1e-9)
    # Complete the comparison. The unused subspace receives positive sign.
    lam, mat = np.linalg.eigh(cmat)
    smat = (mat*np.where(lam < -1e-9, -1., 1.)) @ mat.T
    tmat = smat/np.sqrt(np.outer(d, d))
    rates, weights = [], []
    for w, ray in zip(subsets, rays):
        b = np.linalg.norm(d*ray)
        target = d*ray/b
        close(smat @ ray, target, atol=1e-9)
        # Singlet and triplet on the completed join. Keep both amplitudes.
        c = 1/d
        g = np.sqrt(1-c*c)
        sigma = np.block([[np.diag(c), -np.diag(g)], [-np.diag(g), -np.diag(c)]])
        outgoing = sigma @ np.r_[target, np.zeros_like(target)]
        close(outgoing, np.r_[ray, -np.sqrt(d**2-1)*ray]/b, atol=1e-14)
        close(outgoing @ outgoing, 1.)
        resid = c*ray - (ray @ (c*ray))*ray
        close(resid@resid, np.sum((c*ray)**2)-(ray@(c*ray))**2, atol=1e-14)
        vin = w*np.sqrt(d / np.dot(d, u*u))
        close(tmat @ vin, vin/b, atol=1e-9)
        rates.append(1/b)
        weights.append(vin @ vin)
    # Check the slope and the curvature of the observer test separately.
    close(sum(weights), 1)
    x = np.square(rates)
    variance = np.dot(weights, (x-np.dot(weights, x))**2)
    if np.ptp(rates) < 1e-12:
        close(rates, 1/np.linalg.norm(d*u))
        close(variance, 0, atol=1e-14)
    else:
        assert variance > 1e-6
    print("H/m2", np.round(rates, 6), "weights", np.round(weights, 6))


def period():
    # Resolve the original ray by integrating the finite-chain transfer
    # amplitude over one relative period. The last row is a cutoff.
    z = 0.41
    d = np.arange(1, 160, dtype=float)
    u = (1-z*z)*np.sqrt(d)*z**(d-1)
    diag = d*(1+z*z)/(1-z*z)
    off = -z*np.sqrt(d[1:]*d[:-1])/(1-z*z)
    h = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    levels, vecs = np.linalg.eigh(h)
    close(levels[:10], d[:10], atol=1e-12)
    # Integrate each exponential exactly then compare the packet block.
    phase = np.exp(-1j*np.pi*(levels-1))*np.sinc(levels-1)
    avg = (vecs*phase) @ vecs.T
    close(avg[:10, :10], np.outer(u[:10], u[:10]), atol=1e-12)


if __name__ == "__main__":
    site()
    angular()
    d = np.arange(1, 9)
    packet = d * 0.6**(d-1)
    packet_test(packet, [d > 0])
    packet_test(packet, [d <= 3, d > 3])
    packet_test(packet, np.eye(len(d)))
    # An explicit size record with the same second moment in both classes.
    packet_test([5, 8, 3], [[1, 0, 1], [0, 1, 0]])
    print("Elastic comparison checks passed")
    period()
    print("Stationary radial amplitude check passed")
