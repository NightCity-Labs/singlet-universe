"""Lemma on several exchanges (chapter 11).

1. Two kinds of spins without correlations between them: the generator is a sum, and the exchange of two spins
   of one kind is completed at the phase pi whatever the splittings of the other kind are. With a correlation
   between the kinds this is not so.
2. A stationary vacuum with the rate H: energy of an exchange with the rate R at the age t, R > H, R = H, R < H.
3. The masses that belong to the kinds of the vacuum, each by itself, and what the expansion of today leaves.
"""
import math
import numpy as np
from scipy.linalg import expm, logm
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def op(m, i, n):
    r = np.array([[1]], complex)
    for k in range(n): r = np.kron(r, m if k == i else np.eye(2))
    return r
def swap(i, j, n): return .5*np.eye(2**n) + 2*sum(op(x, i, n)@op(x, j, n) for x in s)
n = 5; rng = np.random.default_rng(3)                      # kind one: spins 0,1; kind two: spins 2,3,4
K1 = math.pi*swap(0, 1, n)/2*1.0                           # splitting pi in units of the rate: completed at t = 1
P = swap(0, 1, n); worst = 0
for J in rng.uniform(.1, 6, (6, 2)):
    K2 = J[0]*swap(2, 3, n) + J[1]*swap(3, 4, n)
    r1, r2 = expm(-K1), expm(-K2); rho = r1@r2; rho /= np.trace(rho).real
    K = -logm(rho); K -= np.trace(K)/2**n*np.eye(2**n)
    a = rng.normal(size=4) + 1j*rng.normal(size=4); b = rng.normal(size=8) + 1j*rng.normal(size=8)
    psi = np.kron(a, b); psi /= np.linalg.norm(psi)
    out = expm(-1j*K)@psi; want = expm(-1j*K2)@(P@psi)
    worst = max(worst, 1 - abs(np.vdot(want, out)))
check('an exchange of one kind is completed at its own time, whatever the other kind does', worst < 1e-9, f'{worst:.1e}')
Kc = K1 + K2 + 3.*swap(1, 2, n); out = expm(-1j*Kc)@psi
check('with a correlation between the kinds it is not', 1 - abs(np.vdot(want, out)) > .05)
def energy(R, H, t):                                       # phase R/H (1 - e^-Ht) in units of pi; 1 = still open
    return float(-R/H*math.expm1(-H*t) < 1)
ages = np.linspace(0, 25, 301)
tab = {y: {energy(y, 1., t) for t in ages} for y in (3., 1., .5)}
check('the energy is independent of the age for R <= H only, and complete at the end for R >= H only: R = H',
      tab[3.] == {0., 1.} and tab[1.] == {1.} and tab[.5] == {1.})
G = 1/1.22089e19**2; rho = 4*math.sqrt(math.pi)/3; MP = 1.22089e19
R4 = 1/3.0484e13; nu0 = 1/(4*math.pi**2*(rho**15/MP)**3)   # R_4 = rho^15 / M_P
G4 = 8*math.pi**2/3*.5*G*nu0; R5 = rho**31/MP; G5 = 8*math.pi**2/3*.75*G/(2*math.pi**2*R5**3)
m = lambda R: math.sqrt(rho*MP*R)
check('each kind by itself', abs(G4 - 63.31) < .05 and abs(m(G5) - 80.361) < .005, f'rates {G4:.2f} and {G5:.3g} GeV, masses {m(G4):.3g} and {m(G5):.3f} GeV')
H = 1.21e-42; R2 = (8.60e-12)**2/(rho*MP)
check('today every exchange is faster than the expansion', min(G4, G5, R2) > H, f'slowest over H: {R2/H:.2f}')
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
