"""The first e-folds of level 4: python3 first_efold.py (seconds). Which part of the spins that level 3 leaves has a partner, and the coupled fraction that follows.
Lengths and times in units of R_4, densities in units of mu/G."""
import math

from scipy.integrate import quad, solve_ivp

ok = []
def check(name, good, note=''):
    ok.append(bool(good)); print(('ok   ' if good else 'FAIL ') + name + (f': {note}' if note else ''))
near = lambda a, b, e=.02: abs(a / b - 1) < e

# One light fermion at each expanding level, as in Chapter 8.
vr = 4 * math.sqrt(math.pi) / 3
n = [1.5 * vr**(2**k) for k in range(5)]
f = 383 / 405
h = math.sqrt(f)
counts = [(d / h)**2 / 3 for d in n]
left = lambda k: n[k] / (math.pi * n[k - 1]**3 * h)

def limit(k):
    # Solve lambda/(1-lambda)^2 = sqrt(24/K) without subtracting nearly equal numbers.
    q = math.sqrt(24/counts[k])
    return 2*q/(1+2*q+math.sqrt(1+4*q))

limits = [limit(k) for k in range(1, 5)]
def scale(t):
    return math.sqrt(1 + (2*f - 1)/f * math.sinh(h*t)**2)

J1, J2 = (quad(lambda t: scale(t)**-q, 0, 30, epsabs=1e-12)[0] for q in (3, 6))
def taken(x): return 1 - (1 + x/3)**-3
def share(N, J): return taken(N * (1 + J))
LOW = 9/16
eps = 27/64
def N0(K, al, nn, part):
    return part * K * math.pi * al**2 / (2 * eps**2) * nn / 1.5 / (2 * math.pi**2)

def beginning(lev):
    if lev in (0, 1):
        N = [energy * N0(k, 1.5 / n[lev]**2, n[lev], .5)
             for energy, k in zip((LOW, 1), (1, 2))]
    else:
        alpha = 1 / (46.4 if lev == 3 else 46.8)
        N = [energy * .075 * k * alpha**2 * n[lev]
             for energy, k in zip((LOW, 1), (4.5, 8))]
    w = (share(N[0], J2), share(N[1], J1))
    return N, w, [x * left(lev + 1) for x in w]

rows = {k: beginning(k-1)[2] for k in range(1, 5)}
l3, l4 = rows[3], rows[4]

if __name__ == '__main__':
    print('A. Expansion from rest, Eq. (closed) of chapter 8')
    def acc(a):
        return f*a - (1-f)/a**3
    solution = solve_ivp(lambda t, y: [y[1], acc(y[0])], (0, 30), [1, 0],
                         rtol=1e-11, atol=1e-12, dense_output=True)
    check('closed solution agrees with the acceleration equation',
          all(near(solution.sol(t)[0], scale(t), 1e-9) for t in (0, .5, 2, 6, 30)))
    check('0.826 and 0.562 of R_4', round(J1, 3) == .826 and round(J2, 3) == .562,
          f'{J1:.8f} and {J2:.8f}')
    # Integrate the same two durations independently in x = 1/alpha.
    def duration(power):
        return quad(lambda x: x**(power-1) / math.sqrt((1-x*x)*(f-(1-f)*x*x)), 0, 1)[0]
    check('same times from the first integral',
          all(near(v, duration(q), 1e-8) for v, q in [(J1,3),(J2,6)]))
    check('Friedmann constraint',
          all(abs(solution.sol(t)[1]**2 - (f*scale(t)**2 + (1-f)/scale(t)**2 - 1))
              < 1e-6 * scale(t)**2 for t in (.5, 2, 6)))
    print('B. Share with a partner and initial coupled fraction')
    for lev in range(4):
        N, w, l = beginning(lev)
        print(f'     after level {lev}: N = {N[0]:.3g} to {N[1]:.3g}, share {w[0]:.3g} to {w[1]:.3g}, coupled fraction {l[0]:.6g} to {l[1]:.6g}')
    w4 = beginning(3)[1]
    check('share 0.177 to 0.485', [round(x,3) for x in w4] == [.177, .485])
    check('level 4 at 4.6 to 12.5 times the limit',
          [round(x*1e5,2) for x in l4] == [2.64, 7.25] and
          [round(x/limit(4),1) for x in l4] == [4.6, 12.5])
    print('C. How the pairs of level 4 enter: new space brings the density 1 of pairs, of which wv are coupled spins of level 3')
    for wv in l4:
        v0 = left(4)                                                                              # at rest only the spins of level 3 are there
        g = solve_ivp(lambda t, y: [3 * (1 - y[0]), 3 * (wv - y[1]) + y[1]**2 / (3 * y[0])], (0, 8), [v0, wv], rtol=1e-11, atol=1e-16, dense_output=True); lam = lambda t: g.sol(t)[1] / g.sol(t)[0]
        print('     lambda/lambda_0 after 0.1, 0.5, 1, 2, 3 e-folds:', ', '.join(f'{lam(t) / wv:.3f}' for t in (.1, .5, 1, 2, 3)))
        check('never below lambda_0, 5% above it after one e-fold', min(lam(i / 100) for i in range(801)) >= wv * (1 - 1e-6) and near(lam(1) / wv, 1.052, .003))
    e = [3 / x for x in (l4[1], l4[0])]; ex = [x / math.log(10) for x in e]; print(f'     e-folds {e[0]:.3g} to {e[1]:.3g}, factor 10^{ex[0]:.0f} to 10^{ex[1]:.0f}')
    print(f'     level 3 begins {limit(3) / l3[1]:.0f} to {limit(3) / l3[0]:.0f} times below its limit')

    print('D. Levels 1 and 2: the SU(2) of the axes of an unpaired spin, coupling 3/2n^2 = 1/n\' (chapters 8 and 9)')
    import numpy as np
    sig = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    group = lambda T: sum(np.trace(x @ y).real**1 * T * (a_ == b_) for a_, x in enumerate(sig) for b_, y in enumerate(sig)) / 4      # two doublets, mean over their 4 states, into a Weyl field with the index T
    check('the factor 9/4 of chapter 11: twelve doublets', near(12 * group(.5), 9 / 4, 1e-9)); Kf = 4 / 3 * group(2); check('one Weyl triplet gives K = 1', near(Kf, 1, 1e-9))
    check('formula of chapter 11 with one quarter of the spins: 0.075 K alpha^2 n', near(N0(1, 1, 1, .25), .075, .01))
    for k in range(1, 5):
        l = rows[k]; print(f'     level {k}: lambda_0 = {l[0]:.3g} to {l[1]:.3g}, limit {limits[k - 1]:.3g}, limit/lambda_0 {limits[k - 1] / l[1]:.3g} to {limits[k - 1] / l[0]:.3g}, e-folds {3 / l[1]:.2g} to {3 / l[0]:.2g}')
    check('table of the levels 1 and 2', near(rows[1][0], 4.055e-4, .001) and near(rows[1][1], 1.66e-3, .001) and near(rows[2][0], 1.31e-5, .005) and near(rows[2][1], 5.42e-5, .001))
    check('levels 1 to 3 below their limits, level 4 above', all(rows[k][1] < limits[k - 1] for k in (1, 2, 3)) and rows[4][0] > limits[3])
    check('the same force after level 2 and 3 is negligible', all(N0(2, 1.5 / n[k]**2, n[k], .5) < 2e-5 for k in (2, 3)), ', '.join(f'{N0(2, 1.5 / n[k]**2, n[k], .5):.1e}' for k in (2, 3)))
    check('strength of gravity: 1/n\' = 3/2n^2 = 3G/8 pi R^2', near(1 / n[2], 3 * 4 * math.pi / (8 * math.pi * n[1]**2), 1e-9) and near(1.5 / n[1]**2, 1 / n[2], 1e-9))
    print(f'{sum(ok)} of {len(ok)} checks hold')
    assert all(ok)
