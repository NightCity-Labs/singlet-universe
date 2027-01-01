"""The energy of one value of a closed pair with a mass in a region (chapter 18, "The weight of a mass").

1. A singlet of two spins has no energy on a closed section of any radius, so that a uniform amplitude of closed pairs has no term with the curvature.
2. The rule of chapter 5, E/T = -1/4 dlnZ/dln l, for one value whose cost goes with the curvature or with a fixed mass.
3. The same from the density of energy of a uniform value and its mean square, without a derivative.
4. The number that belongs to the region (m r)^2 = 2.
"""
import math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
n = 6; op = lambda m, i: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1)))
J2 = sum((J := sum(op(m, i) for i in range(n)))@J for m in s).real; w = np.linalg.eigvalsh(J2); size = np.sqrt(1 + 4*w)     # 2J+1
sing = np.array([0, 1, -1, 0])/math.sqrt(2); pairs = [np.array([1.])]
for _ in range(3): pairs.append(np.kron(pairs[-1], sing))
free = np.array([1., 0]); base = np.kron(np.kron(free, free), np.kron(free, free)); one = np.kron(np.kron(free, free), np.kron(free, np.kron(free, sing)))
e = lambda v: v@J2@v                                                          # J(J+1) of four open spins with and without a closed pair
v4 = np.kron(np.ones(1), base); J24 = 2*3.
check('a closed pair changes no total spin and therefore no energy n/R, at any radius', abs(e(one) - J24) < 1e-12 and abs(e(pairs[3])) < 1e-12)
V4 = lambda l: 8*math.pi**2*l**4/3
def rule(cost):                                                               # weight of one real value with the cost x^2 cost(l) in the four-volume
    f = lambda l: -.5*math.log(cost(l)); h = 1e-5; return -.25*(f(1 + h) - f(1 - h))/2/h
light, mass, both = rule(lambda l: V4(l)/l**2), rule(lambda l: .5*1.7**2*V4(l)), rule(lambda l: V4(l)*(1/l**2 + 1.))
check('cost with the curvature 1/4, with a mass 1/2', abs(light - .25) < 1e-8 and abs(mass - .5) < 1e-8, f'{light:.6f} {mass:.6f}; with both at (m r)^2 = 2 {both:.4f}')
for m, l in ((1.7, 1.), (.3, 2.5), (40., .7)):
    x2 = 1/(m*m*V4(l)); E = .5*m*m*x2*4*math.pi*l**3/3; ok &= abs(E*2*math.pi*l - .5) < 1e-12
check('the same from the density of energy and the mean square, for every mass and radius', ok)
MP = 1.22089e28; m2 = 8.60e-3; r = math.sqrt(2)/m2; km = 3.0856775814913673e19/6.582119569e-16
rate = lambda a: math.sqrt(8*math.pi/3*a/(2*math.pi*r)/(4*math.pi/3*r**3))/MP*km
check('rate for 1/2 in the region (m r)^2 = 2', abs(rate(.5) - m2*m2/math.sqrt(8*math.pi)/MP*km) < 1e-9, ' '.join(f'{a}: {rate(a):.1f}' for a in (.25, .375, .5)) + ' km/s/Mpc')
# 5. region of the radius l with its own horizon: the pair falls as exp(-D t/l), the relation of two places as exp(-t/l)
D = lambda x: 1.5 - np.sqrt(complex(2.25 - x)).real
check('the two fall alike at (m l)^2 = 2 alone; in smaller regions the pair lasts longer', abs(D(2.) - 1) < 1e-12 and all(D(x) < 1 for x in (.3, 1., 1.9)) and all(D(x) > 1 for x in (2.1, 3., 9.)), ' '.join(f'{x}: {D(x):.3f}' for x in (.5, 1.9, 2., 2.1)))
# 6. the same value in the time of a space with H << m: it oscillates, and its energy decreases as that of matter
def left(H, m=1., turns=200):
    from scipy.integrate import solve_ivp
    T = 2*math.pi*turns; s = solve_ivp(lambda t, y: [y[1], -3*H*y[1] - m*m*y[0]], (0, T), [1., 0.], rtol=1e-10, atol=1e-13); return (s.y[0, -1]**2*m*m + s.y[1, -1]**2)*math.exp(3*H*T)
check('in the time of a wider space its energy goes as a^-3', abs(left(.002) - 1) < .02, f'{left(.002):.4f}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
