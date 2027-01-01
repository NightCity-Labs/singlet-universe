"""Chapter 8. First response of a free frame and the first recorded fermion.

The moving cut and the detector are a specified comparison. No measured
mass, inflation scale or fitted transfer rate enters this calculation.
Run with Python 3 and NumPy.
"""
from math import asin, cos, exp, log, pi, sin, sqrt
import numpy as np


def swap(n, i, j):
    """Exchange slots i and j, numbered from 0."""
    order = np.arange(2**n).reshape((2,) * n).swapaxes(i, j).ravel()
    return np.eye(2**n)[order]


def contact():
    # The generator is obtained from the stationary marginal. Only the
    # state prepared at the initial clock reading is a product of singlets.
    identity = np.eye(4)
    singlet = np.array([0, 1, -1, 0]) / sqrt(2)
    rho23 = np.outer(singlet, singlet) / 3 + identity / 6
    rho = np.kron(np.kron(np.eye(2) / 2, rho23), np.eye(2) / 2)
    weights, basis = np.linalg.eigh(rho)
    assert np.min(weights) > 0 and abs(np.sum(weights) - 1) < 1e-14
    d = np.kron(singlet, singlet)
    p23 = swap(4, 1, 2)
    # J12^2 has eigenvalues 0,2. The triplet projector is (1+P12)/2.
    area = 4 * (np.eye(16) + swap(4, 0, 1))
    np.testing.assert_allclose(area @ d, 0, atol=1e-14)
    np.testing.assert_allclose((p23 @ d) @ area @ (p23 @ d), 6)

    def cut(u):
        evolved = basis @ (np.exp(1j * u * np.log(weights)) * (basis.T @ d))
        mean = np.vdot(evolved, area @ evolved).real
        return 3 + mean / 3
    return cut


K_MIN = 4 * pi / 3
THETA = asin(sqrt((K_MIN - 3) / 2))
U_STAR = 2 * THETA / log(3)
BETA = log(3) / (2 * pi)
END = (pi - 2 * THETA) / BETA
RATE = 12 * log(2) / pi**2


def moving(s):
    """An explicit alternative history from the threshold to full swap."""
    return 4 - cos(2 * THETA + BETA * min(s, END))


def exposure(s):
    t = min(s, END)
    integral = 4*t - (sin(2*THETA + BETA*t) - sin(2*THETA)) / BETA
    return RATE * (integral + 5 * (s - t))


def trial(cut, steps, efficiency=1.0, freeze=False):
    """Compose independent record probabilities in bins of the contact clock.

    In one bin a blank flag evolves to sqrt(1-p)|0> + sqrt(p)|1>.
    The flags are disjoint, so one final reading suffices. For the entire
    interval in which the trial cut moves we use midpoint quadrature.
    The tail at fixed area is summed exactly, since the exposure diverges.
    """
    dt = END / steps
    s = (np.arange(steps) + 0.5) * dt
    counts = np.array([cut(U_STAR + t / (2*pi)) for t in s])
    if freeze:
        counts.fill(cut(U_STAR))
    h = efficiency * RATE * counts * dt
    first = -np.expm1(-h) * np.exp(-np.r_[0, np.cumsum(h[:-1])])
    tail = np.exp(-np.sum(h))
    np.testing.assert_allclose(first.sum() + tail, 1, atol=1e-12, rtol=0)
    q = np.r_[counts / K_MIN, 1 if freeze else 5 / K_MIN]
    moments = np.array([np.r_[first, tail] @ (q ** -p) for p in (4, 8, 24)])
    return moments, tail


def thermal_count():
    # Frequency representation of the restricted correlation. The nonzero
    # eigenvalues of A*A and AA* agree. Move the time origin to the midpoint.
    for n, cutoff in [(48, 10), (96, 12)]:
        x, weights = np.polynomial.legendre.leggauss(n)
        xi = cutoff*(x+1)/2
        w = weights*cutoff/(4*pi)/(1+np.exp(2*pi*xi))
        for t in (.25, 1., 2.):
            kernel = t*np.sqrt(np.outer(w, w))*np.sinc(np.subtract.outer(xi, xi)*t/(2*pi))
            lam = np.linalg.eigvalsh(kernel)
            assert lam.min() > -1e-14 and lam.max() <= .5
            np.testing.assert_allclose(lam.sum(), t*log(2)/(4*pi**2), rtol=2e-11)
            prob = -np.expm1(16*np.sum(np.log1p(-lam)))
            poisson = -np.expm1(-16*lam.sum())
            assert poisson < prob < 16*lam.sum()
            if t == 1:
                np.testing.assert_allclose([prob, poisson], [.24678522838, .24491274818], atol=2e-10, rtol=0)
                print("One entry, thermal and Poisson", prob, poisson)


def clock_radius():
    """Trace out the remote spins and compare two readings of one cut."""
    singlet = np.array([0., 1., -1., 0.])/sqrt(2)
    d = np.kron(singlet, singlet)
    after = swap(4, 1, 2) @ d
    # Four times total J^2 on five spins from 2 s_i.s_j = P_ij - 1/2.
    eye = np.eye(32)
    area = 15*eye + sum(4*swap(5, i, j)-2*eye
                        for i in range(5) for j in range(i))
    eig, vec = np.linalg.eigh(eye+area)
    size = (vec * np.sqrt(eig)) @ vec.T
    np.testing.assert_allclose(np.sqrt(eig), np.repeat([2,4,6], [10,16,6]))
    for theta in np.linspace(0, pi/2, 21):
        a = (cos(theta)*d-1j*sin(theta)*after).reshape(4,4)
        rho = np.kron(a @ a.conj().T, np.eye(8)/8)
        np.testing.assert_allclose(np.trace(area@rho), 9+6*sin(theta)**2)
        np.testing.assert_allclose(np.trace(size@rho), 3+.75*sin(theta)**2)

    theta = asin(sqrt((2*sqrt(pi)-3)/.75))
    end = (pi-2*theta)/BETA
    def k(t):
        return (3+.75*np.sin(theta+.5*BETA*t)**2)**2/3

    def mean(t):
        # Integrate the square of a - b cos(2 theta + BETA t).
        a, b = 27/8, 3/8
        phase = 2*theta + BETA*t
        return RATE/3*((a*a+.5*b*b)*t
                       - 2*a*b*(np.sin(phase)-sin(2*theta))/BETA
                       + b*b*(np.sin(2*phase)-sin(4*theta))/(4*BETA))

    np.testing.assert_allclose([k(0), k(end)], [K_MIN, 75/16])
    lo, hi = 0., end
    for _ in range(60):
        m = (lo+hi)/2
        if mean(m) > log(2):
            hi = m
        else:
            lo = m
    np.testing.assert_allclose(k(m)/K_MIN, 1.00640735193645, atol=1e-12, rtol=0)
    tail = exp(-mean(end))
    assert 4.02e-11 < tail < 4.03e-11
    x, w = np.polynomial.legendre.leggauss(80)
    t = end*(x+1)/2
    f = RATE*k(t)*np.exp(-mean(t))
    results = [end/2*(w@(f*(k(t)/K_MIN)**-p)) + tail*(k(end)/K_MIN)**-p
               for p in (0,4,8,24)]
    np.testing.assert_allclose(results[0], 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(results[1:], [.965,.933,.822], atol=.0005, rtol=0)
    # Independent discretization with no analytic expression for the integral.
    step = end/16384
    values = k((np.arange(16384)+.5)*step)
    h = RATE*values*step
    first = -np.expm1(-h)*np.exp(-np.r_[0,np.cumsum(h[:-1])])
    for result, p in zip(results, (0,4,8,24)):
        total = first @ (values/K_MIN)**-p + exp(-h.sum())*(k(end)/K_MIN)**-p
        np.testing.assert_allclose(total, result, atol=8e-8, rtol=0)
    print("Clock reading, u and relative scales", 2*theta/log(3), *results[1:])


def check():
    clock_radius()
    thermal_count()
    cut = contact()
    p5 = K_MIN - 4
    np.testing.assert_allclose(4*(1-p5) + 5*p5, K_MIN)
    assert 0.18879 < p5 < 0.18880
    np.testing.assert_allclose(cut(U_STAR), K_MIN)
    np.testing.assert_allclose(RATE * K_MIN, 16 * log(2) / pi)
    for s in np.linspace(0, END, 51):
        np.testing.assert_allclose(cut(U_STAR + s / (2*pi)), moving(s), atol=1e-13)
    # Direct quadrature of the Fermi flux, one Weyl field in one entry.
    x, w = np.polynomial.legendre.leggauss(64)
    flux = 4 * (w @ (1 / (1 + np.exp(2*pi * 5*(x+1))))) * 5 / (2*pi)
    np.testing.assert_allclose(12 * flux, RATE, atol=1e-12, rtol=0)
    lo, hi = 0., END
    for _ in range(60):
        t = (lo + hi) / 2
        if exposure(t) > log(2):
            hi = t
        else:
            lo = t
    median = moving(t) / K_MIN
    np.testing.assert_allclose(median, 1.007988718115, atol=1e-11, rtol=0)
    # Integrate the continuum law independently of the flag calculation.
    s = END * (x+1) / 2
    k = np.array([moving(t) for t in s])
    f = RATE * k * np.exp([-exposure(t) for t in s])
    tail = exp(-exposure(END))
    np.testing.assert_allclose((w @ f) * END / 2 + tail, 1, atol=1e-12, rtol=0)
    assert 2.40e-14 < tail < 2.42e-14
    ratios = np.array([END / 2 * (w @ (f * (k/K_MIN)**-p))
                       + tail * (5/K_MIN)**-p for p in (4, 8, 24)])
    np.testing.assert_allclose(ratios, [0.957, 0.917, 0.787], atol=5e-4, rtol=0)
    errors = [np.max(abs(trial(cut, n)[0] - ratios)) for n in (512, 1024, 2048)]
    assert errors[2] < errors[1]/3.9 < errors[0]/3.9**2 and errors[2] < 6e-6
    # A weaker detector delays the record. Only the moving-cut ratios shift.
    weak, _ = trial(cut, 1024, efficiency=0.5)
    assert np.all(weak < ratios)
    for efficiency in (0.25, 0.5, 1):
        np.testing.assert_allclose(trial(cut, 256, efficiency, True)[0], 1)
    print(f"threshold u={U_STAR:.7f}, k={cut(U_STAR):.8f}, j={RATE*K_MIN:.7f}")
    print(f"record median q={median:.8f}, tail={tail:.8g}")
    print("relative scales M3 M4 MW:", *ratios)
    print("midpoint errors:", *errors)
    print("First response and waiting-time checks passed.")


if __name__ == "__main__":
    check()
