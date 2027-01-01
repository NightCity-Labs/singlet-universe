"""Constant density of all pairs (chapter 6) without the lowest mode.

Let the density of all pairs be an unknown function M(lambda) (units G = mu = 1), u = (1-lambda) M that
of the free and w = lambda M that of the coupled ones. The motion follows from a^3[(d ln w/dt)^2 - H^2 - u^2]
on a closed section, H^2 + 1/a^2 = (d ln w/dt)^2 + u^2.

1. At the moment of rest H = 0 the volume does not change, and lambda does. Pairs join only when space
   grows, so that d(M V)/dt = 0 there, which needs M' = 0 at every lambda.
2. With M = const small oscillations have the frequency 1/R_c, with M' != 0 another one.
3. The energies of a set of pairs without a direction differ by whole numbers in units of 1/R. A set
   smaller than a frame therefore has no motion with the frequency 1/R_c.
"""
import math, itertools
import numpy as np
from scipy.integrate import solve_ivp
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)

fam = {'const': (lambda l: 1 + 0*l, lambda l: 0*l), '1+0.3(1-l)': (lambda l: 1 + .3*(1-l), lambda l: -.3 + 0*l),
       '1+0.2 l^2': (lambda l: 1 + .2*l*l, lambda l: .4*l)}
def run(M, dM, lam, v, T, flat=False):
    """state: x = ln w, y = dx/dt, ln a, H, lambda; v = dx/dt at the start, at rest"""
    def dudx(l): return ((1-l)*dM(l) - M(l))/(1/l + dM(l)/M(l))
    def f(t, s):
        x, y, la, H, l = s; u = (1-l)*M(l)
        lx = 1/(1/l + dM(l)/M(l)); hub = 0 if flat else H
        dH = 0 if flat else math.exp(-2*la) - 3*y*y
        return [y, -3*hub*y - u*dudx(l), hub, dH, lx*y]
    u = (1-lam)*M(lam); a = 1/math.sqrt(v*v + u*u)
    return solve_ivp(f, (0, T), [math.log(lam*M(lam)), v, math.log(a), 0., lam], rtol=1e-11, atol=1e-13, dense_output=True)
worst = {}
for name, (M, dM) in fam.items():
    r = []
    for lam, v in itertools.product((.05, .3, .6, .9), (.1, .5, 1.)):
        s = run(M, dM, lam, v, .02); h = .0005; N = lambda t: M(s.sol(t)[4])*math.exp(3*s.sol(t)[2])
        # constraint kept, and the first derivatives at rest by a symmetric difference (the motion is run back with -v)
        b = run(M, dM, lam, -v, .02); Nb = M(b.sol(h)[4])*math.exp(3*b.sol(h)[2])
        dN = (N(h) - Nb)/(2*h)/N(0); dl = (s.sol(h)[4] - b.sol(h)[4])/(2*h)/lam
        r.append((abs(dN), abs(dl)))
    worst[name] = (max(x for x, _ in r), min(y for _, y in r))
check('at rest lambda changes and no pair joins, constant density', worst['const'][0] < 1e-5 and worst['const'][1] > .05,
      f"d ln N/dt {worst['const'][0]:.0e}, d ln lambda/dt at least {worst['const'][1]:.2f}")
check('any other density makes pairs join in a space that does not grow', all(worst[k][0] > .01 for k in fam if k != 'const'),
      ', '.join(f'{k}: {v[0]:.2f}' for k, v in worst.items() if k != 'const'))
for name, (M, dM) in fam.items():
    s = run(M, dM, .999, 0., 40, flat=True); t = np.linspace(0, 40, 200001); l = s.sol(t)[4] - 1
    z = t[1:][np.sign(l[1:]) != np.sign(l[:-1])]; w = math.pi/np.mean(np.diff(z)); q = w/M(1.)
    print(f'     {name:12s} frequency times R_c = {q:.4f}')
    check('frequency 1/R_c ' + ('holds' if name == 'const' else 'fails'), (abs(q-1) < 2e-3) == (name == 'const'))
# 3. several quanta with N_A, N_B unpaired spins each; energy sum of (N_A+N_B)/2 + 1
E = {}
for q in range(1, 4):
    for ns in itertools.combinations_with_replacement([(a, b) for a in range(4) for b in range(4)], q):
        A, B = sum(a for a, _ in ns), sum(b for _, b in ns)
        for JA in range(A % 2, A + 1, 2):
            for JB in range(B % 2, B + 1, 2): E.setdefault((JA, JB), set()).add(.5*(A + B) + q)
d = {abs(x - y) for v in E.values() for x in v for y in v}
check('levels with the same spins differ by whole numbers', all(abs(x - round(x)) < 1e-12 for x in d))
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
