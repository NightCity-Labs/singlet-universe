"""Check four-frame transitions and the equilibrium turn estimate in chapter 5.

Run with python3 geometry_transition_check.py. The only dependency is mpmath.
The overlap enumeration uses integer singlet components, before normalization.
"""

from itertools import permutations
from math import comb, factorial
import mpmath as mp


def overlap(left, right):
    """Contract two lists of unnormalized singlets by following their loops."""
    neighbors = {}
    for links in (left, right):
        for a, b in links:
            neighbors.setdefault(a, []).append((b, 1))
            neighbors.setdefault(b, []).append((a, -1))
    value = 1
    while neighbors:
        first = next(iter(neighbors))
        spin = {first: 0}
        stack = [first]
        value *= 2  # two alternating assignments on each loop
        while stack:
            a = stack.pop()
            for b, orientation in neighbors.pop(a):
                if b not in spin:
                    spin[b] = 1 - spin[a]
                    stack.append(b)
                assert spin[a] != spin[b]
                if orientation == 1:  # each singlet once
                    value *= spin[b] - spin[a]
    return value


def tables(size):
    """Return one multiplicity copy of the input mean and the final effect."""
    X, Y = tuple(range(size)), tuple(range(size, 2 * size))
    x, y = 2 * size, 2 * size + 1
    # Pair all but one spin within each frame to select one copy of spin 1/2.
    fixed = [(f[i], f[i+1]) for f in (X, Y) for i in range(0, size-1, 2)]
    zero = fixed + [(X[-1], Y[-1]), (x, y)]
    crossed = fixed + [(X[-1], x), (Y[-1], y)]
    norm = 2**(size+1)
    assert 2*overlap(zero, crossed) == norm

    def add(sums, links):
        a = overlap(zero, links)
        b = 2*overlap(crossed, links) - a
        sums[0] += a*a
        sums[1] += a*b
        sums[2] += b*b

    def scaled(sums):
        a, b, c = sums
        return mp.matrix([[a, b/mp.sqrt(3)], [b/mp.sqrt(3), mp.mpf(c)/3]]) / norm**2

    initial, final = [0]*3, [0]*3
    for order in permutations(Y):
        bridge = list(zip(X, order))
        add(final, bridge + [(x, y)])
        for k, (a, b) in enumerate(bridge):
            add(initial, bridge[:k] + bridge[k+1:] + [(a, x), (b, y)])
    rho = scaled(initial) / (size * factorial(size))
    effect = scaled(final) * norm / factorial(size+2)
    return rho, effect


def close(a, b):
    assert mp.norm(a-b) < mp.mpf("1e-50"), (a, b)


def check_transitions(n):
    rho, effect = tables(n)
    d = comb(n+1, (n+1)//2) // ((n+3)//2)
    f0 = comb(n-1, (n-1)//2) // ((n+1)//2)
    f1 = d - f0
    levels, basis = mp.eigsy(rho)
    close(levels[1], mp.mpf(f0) / (2**(n-1)*d**2))
    close(levels[0], mp.mpf(f1) / (3*2**(n-1)*d**2))
    gap = mp.log(mp.mpf(n+3)/(n-1))
    close(mp.log(levels[1]/levels[0]), gap)
    close(effect, mp.diag([mp.mpf(4)/((n+1)*(n+2)*d), 0]))
    K = -basis * mp.diag([mp.log(v) for v in levels]) * basis.T
    for angle in (0, mp.mpf("0.213"), mp.pi, 2*mp.pi):
        t = angle/gap
        U = mp.expm(-1j*t*K)
        close(U.H*U, mp.eye(2))
        step = mp.expm(-1j*(t/2)*K)
        close(U, step*step)
        amplitude = mp.sqrt(3)/4 * (levels[1]**(1j*t)-levels[0]**(1j*t))
        close(U[0, 1], amplitude)
        close(abs(U[0, 1])**2, 3*mp.sin(angle/2)**2/4)
        close((U.H*effect*U)[1, 1], 3*mp.sin(angle/2)**2/((n+1)*(n+2)*d))
        if n == 3 and angle == mp.pi:
            close((U.H*effect*U)[1, 1], mp.mpf(3)/40)
    recorded = sum(abs(basis[0, j]*basis[1, j])**2 for j in (0, 1))
    close(recorded, mp.mpf(3)/8)
    print(f"{2*n+2} spins, {n*factorial(n)} initial arrangements, "
          f"{factorial(n)} final arrangements, gap {mp.nstr(gap, 12)}")
    return K


def check_boost(K):
    # A conditional phase on the end spin, between two free propagations.
    t = mp.pi/mp.log(3)
    U = mp.expm(-1j*K*t)
    N = mp.diag([0,8])
    init = mp.matrix([0,1])
    mid = U*init
    close((mid.H*N*mid)[0], 2)
    close(sum(abs(U[1,k]*mid[k])**2 for k in (0,1)), mp.mpf(5)/8)
    def ratio(w):
        V = mp.expm(1j*w*N/(8*mp.pi))
        return (U*V*U)[1,1]/(U*U)[1,1]
    close(mp.im(mp.diff(ratio,0)), 1/(4*mp.pi))
    for w in [0, mp.mpf('.41'), mp.pi, mp.pi**2, 2*mp.pi**2]:
        close(ratio(w), (3+mp.exp(1j*w/mp.pi))/4)
        close(abs(ratio(w))**2, 1-3*mp.sin(w/(2*mp.pi))**2/4)
    # Evolve through successive, noncommuting cuts in the lab picture.
    # Compare against an independently composed ordered interaction picture.
    peaks = []
    for eps in [mp.mpf('.05'), mp.mpf('.005'), mp.mpf('.0005')]:
        free = mp.eye(2)
        out = init
        interaction = mp.eye(2)
        S = width = 0
        for num, den, angle in [(1,3,2),(1,5,1),(3,4,-3),(1,2,2)]:
            step = mp.expm(-1j*K*t*num/den)
            free = step*free
            out = mp.expm(1j*eps*angle*N/(8*mp.pi))*step*out
            D = free.H*N*free*(eps*angle/(8*mp.pi))
            mu = (init.H*D*init)[0].real
            S += mu
            width += mp.norm(D*init-mu*init)
            interaction = mp.expm(1j*D)*interaction
        overlap = ((free*init).H*out)[0]
        close(interaction*init, free.H*out)
        error = abs(overlap-mp.exp(1j*S))
        assert 0 < error <= width**2/2
        peaks.append(error)
    assert all(95 < a/b < 105 for a,b in zip(peaks, peaks[1:]))
    print("Boost, spin record and ordered phases", [mp.nstr(a,8) for a in peaks])


def check_turns(K):
    # A noncommuting test source on the same two lines. No gravity fit.
    D = mp.diag([mp.mpf("0.2"), mp.mpf("-0.1")])
    assert mp.norm(K*D-D*K) > 0
    def log_z(u):
        A = mp.expm(-K+u*D)
        return mp.log(A[0, 0]+A[1, 1])

    def covariance(u):
        w, v = mp.eigsy(-K+u*D)
        p = [mp.exp(a-log_z(u)) for a in w]
        B = v.T*D*v
        mu = sum(p[i]*B[i, i] for i in (0, 1))
        diag = sum(p[i]*(B[i, i]-mu)**2 for i in (0, 1))
        # The integral of p0**v p1**(1-v) is their logarithmic mean.
        C = diag+2*B[0, 1]**2*(p[1]-p[0])/(w[1]-w[0])
        assert 0 <= C <= diag+B[0, 1]**2
        return C

    for u in (0, mp.mpf("0.4"), 1):
        close(mp.diff(log_z, u, 2), covariance(u))
    remainder = mp.quad(lambda u: (1-u)*covariance(u), [0, 1])
    close(log_z(1)-log_z(0)-mp.diff(log_z, 0), remainder)
    print("Noncommuting thermal source, remainder", mp.nstr(remainder, 12))


if __name__ == "__main__":
    with mp.workdps(65):
        K = check_transitions(3)
        check_turns(K)
        check_boost(K)
        for size in (5, 7):
            check_transitions(size)
