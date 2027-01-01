"""The mass of the odd spin in a vacuum that grows at a constant rate (chapter 17), and the share of the pairs (chapter 16).

1. Two species with equal numbers of spins that are exchanged within a species: each has half of the energy, and to complete one leaves the other as it is.
2. How small the share of the A spins could be before the pairs form too late for the matter.
3. The section at rest of a space that grows at the constant rate H has the radius 1/H; the mass is half of the rate of the fields beside the spin.
"""
import itertools, math
import numpy as np
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
n = 8; op = lambda m, i: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1)))    # spins 0-3 of species A, 4-7 of species B
S = [[op(m, i) for m in s] for i in range(n)]; dot = lambda i, j: sum(S[i][x]@S[j][x] for x in range(3)).real
HA = sum(dot(i, j) for i, j in itertools.combinations(range(4), 2)); HB = sum(dot(i, j) for i, j in itertools.combinations(range(4, 8), 2))
check('the exchanges of the two species commute', np.allclose(HA@HB, HB@HA))
sing = np.array([0, 1, -1, 0])/math.sqrt(2); four = np.kron(sing, sing); mixed = np.eye(16)/16
open_ = np.kron(mixed, mixed); half = np.kron(np.outer(four, four), mixed); E = lambda r, H: np.trace(r@H).real
gA, gB = E(open_, HA) - E(half, HA), E(open_, HB) - E(np.kron(mixed, np.outer(four, four)), HB)
check('each species gives up half, and the other keeps its energy', abs(gA - gB) < 1e-12 and abs(E(half, HB) - E(open_, HB)) < 1e-12 and gA > 0, f'{gA:.3f} and {gB:.3f}')
mu0 = 1.2209e19/math.sqrt(3)/(4*math.sqrt(math.pi)/3)**22; T = lambda x: math.sqrt(8*x*27/(128*math.pi**2))*mu0
check('pairs with half of the energy', abs(T(.5)/1.248e10 - 1) < .01, f'{T(.5):.3e} GeV, with a third {T(1/3):.3e}')
print(f'     smallest share for 8e9 GeV: {.5*(8e9/T(.5))**2:.2f}')
t = np.linspace(-3, 3, 7); H = 1.7; a = np.cosh(H*t)/H; da = np.sinh(H*t)
check('space that grows at the constant rate H is at rest at the radius 1/H', np.allclose(da**2/a**2, H*H - 1/a**2) and a.min() == 1/H)
v, w, all_ = 31/60, 11/720, 9/16
f = {'beside the spin': v, 'with its own waves': v + w, 'section at rest, all partners': all_}
r = {k: math.sqrt(x/all_) for k, x in f.items()}
check('factor of the mass', abs(r['beside the spin'] - math.sqrt(124/135)) < 1e-12, ', '.join(f'{k} {x:.4f}' for k, x in r.items()))
print('     density of the dark matter relative to the first, third power of the mass: ' + ', '.join(f'{(x/r["beside the spin"])**3:.3f}' for x in r.values()))
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
