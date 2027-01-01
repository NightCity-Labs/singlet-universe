"""Why the inflaton makes no waves in which condensed spins are turned (chapter 15, Lemma on turned spins).

1. The inertia of a common turn of N spins, each with the energy 2/R3 in the orthogonal state, is N R3/4: exact spins.
2. The number of condensed spins in half a wavelength of the decay products, and the energy of their lowest turn against the surroundings.
3. Two neighboring regions of this size: the turns have no common direction and a high first level, the light field has waves.
4. A coupling that oscillates with the frequency of the inflaton excites the light field and not the turns.
"""
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
MP = 1.22089e19; rho = 4*math.sqrt(math.pi)/3; M3 = MP/rho**7; M4 = MP/rho**15; mu = .9725*M4; k = mu/2
def response(N, gap=1., A=1e-3):                                              # N spins 1/2 in the state v, symmetric states, generator S_x with the potential A
    m = N/2 - np.arange(N + 1); j = N/2; d = gap*(j - m); e = A*.5*np.sqrt(j*(j + 1) - m[:-1]*m[1:]); return -2*eigh_tridiagonal(d, e, select='i', select_range=(0, 0))[0][0]/A**2
check('inertia N R3/4', all(abs(response(N, 2.) - N/4) < 1e-5*N for N in (1, 4, 19)), ' '.join(f'{response(N, 2.):.4f}' for N in (1, 4, 19)))
n = math.e*1.13*M4**3/(4*math.pi**2); v2 = n/M3; N = n*(math.pi/k)**3; low = 1.5/N*M3
check('spins in half a wavelength', 17 < N < 23, f'{N:.1f}')
check('their lowest turn', low/mu > 60, f'{low:.2e} GeV, {low/mu:.0f} times the energy of a quantum of the inflaton; a region {(low/mu)**(1/3):.1f} times longer would be needed')
f = M3/(math.sqrt(2)*math.pi)
def two(v, m=6000):
    a = math.pi/k; j = np.arange(m)/2; D = 4*j*(j + 1)/(v*v*a**3) + v*v*a; e, u = eigh_tridiagonal(D, np.full(m - 1, -v*v*a/2), select='i', select_range=(0, 1)); u0, u1 = u.T
    w = lambda x, y: -(x[1:]@y[:-1] + x[:-1]@y[1:])/2; return abs(w(u0, u0)), (e[1] - e[0]), v*v*a*abs(w(u1, u0))
c, g, w = two(math.sqrt(v2)); cl, gl, wl = two(f)
check('turns: no common direction, first level far above the inflaton', c < 1e-3 and g > 60*mu, f'{c:.1e}, {g/mu:.0f} times')
check('light field: common direction, first level below the inflaton', cl > .99 and gl < mu, f'{cl:.4f}, {gl/mu:.2f} times')
end = (math.pi**3*v2/4)**.5
check('waves of turns end near the limit of unitarity', .3 < end/(math.sqrt(8*math.pi)*math.sqrt(v2)) < 1, f'{end:.1e} and {math.sqrt(8*math.pi*v2):.1e} GeV')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
