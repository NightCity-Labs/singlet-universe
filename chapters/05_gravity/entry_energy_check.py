"""Energy of an entry: the content from the exchange of two spins, and the zero of the energy.

1. The labels of a quantum between two spins a and b give 1 vector, 4 Weyl fermions, 6 scalars.
2. With this content the vacuum energy on the three-sphere has the limit 3/16 for every cutoff function
   that is common to all fields. With one field more or less it diverges.
3. A constant added to the energy of an entry, k T, is no response of an action without a scale to the metric.
"""
import itertools, math
import numpy as np
import sympy as sp
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)

# 1. operators on the labels (states of a and of b): turns of one of the spins, and what hands over one spin
s = [np.eye(2)] + [np.array(m) for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
turns = {(i, j): np.kron(s[i], s[j]) for i in range(4) for j in range(4)}
one = [k for k in turns if (k[0] > 0) + (k[1] > 0) == 1]          # one spin turned
two = [k for k in turns if k[0] > 0 and k[1] > 0]                 # both turned: products of two single turns
prod = all(np.allclose(turns[k], turns[(k[0], 0)]@turns[(0, k[1])]) for k in two)
NS, NW, NV = len(one), 2*2, 1                 # the vector has the entry as its only label (gauge symmetry)
check('labels: scalars, fermions, vectors', (NS, NW, NV) == (6, 4, 1) and prod, f'{NS}, {NW}, {NV}')
st = lambda p, NS=NS, NW=NW, NV=NV: sp.Rational(NS*(p == 0)) - 2*NW*sp.Rational(1, 2)**p + 2*NV
check('Str 1 = Str lambda^2 = 0', st(0) == 0 and st(2) == 0, f'Str lambda^4 = {st(4)}')

# 2. vacuum energy on the three-sphere with several cutoff functions
cut = {'exp(-x)': lambda x: np.exp(-x), 'exp(-x^2)': lambda x: np.exp(-x*x),
       'exp(-x-x^3)': lambda x: np.exp(-x - x**3), '(1+x) exp(-2x)': lambda x: (1 + x)*np.exp(-2*x),
       '1/(1+x^2)^6': lambda x: (1 + x*x)**-6.}
def E(f, eps, NS=6, NW=4, NV=1):
    tot = np.longdouble(0); top = int(60/eps) if f is not cut['1/(1+x^2)^6'] else int(3000/eps)
    wi = np.arange(1, top + 1, dtype=np.longdouble); wh = wi + np.longdouble(.5) - 1
    tot = NS*(wi**3*f(eps*wi)).sum() + 2*NV*(wi*(wi*wi - 1)*f(eps*wi)).sum() - 2*NW*(wh*(wh*wh - .25)*f(eps*wh)).sum()
    return float(tot/2)
for name, f in cut.items():
    v = [E(f, e) for e in (.1, .05)]; lim = (4*v[1] - v[0])/3 if name != 'exp(-x)' else v[1]
    check(f'limit for {name}', abs(v[1] - .1875) < 4e-3 and abs(v[1] - .1875) <= abs(v[0] - .1875) + 1e-9, f'{v[0]:.5f}, {v[1]:.5f}')
bad = [abs(E(cut['exp(-x)'], .05, *c)) for c in ((5, 4, 1), (7, 4, 1), (6, 3, 1), (2, 2, 1), (6, 4, 2))]
check('any other number of fields diverges', min(bad) > 100, 'at least %.0f' % min(bad))

# 3. the zero of the energy
l, k, eps = sp.symbols('l k epsilon', positive=True)
V4 = sp.Rational(8, 3)*sp.pi**2*l**4; T = 1/(2*sp.pi*l); R = 12/l**2; E4 = 24/l**4
V3 = sp.Rational(4, 3)*sp.pi*l**3
rho = lambda W: sp.simplify(-sp.diff(W, l)*l/(4*V4))               # rho V4 = -(1/4) d ln Z/d ln l
local = [R**2*V4, E4*V4]                                          # local terms without a scale, W^2 = 0
check('local terms without a scale give no energy', all(rho(w) == 0 for w in local))
W = -4*k*sp.log(l/eps)                                            # what k T would need
check('k T needs a logarithm of the radius', sp.simplify(rho(W)*V3/T - k) == 0, 'ln Z = -4 k ln l, a part of the trace anomaly')
a = sp.Rational(1, 360)*(NS*1 + NW*sp.Rational(11, 2) + NV*62)
check('trace anomaly of the content', a == sp.Rational(1, 4), f'a = {a}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
