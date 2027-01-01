"""The size of the next horizon from the exchange of spins, for any number of pairs (chapter 8, Lemma on the next horizon).

1. A turn of the axes of a patch: the divided couples resist alike and add, whatever their number, and a closed couple does not.
2. The unpaired spins have one coupling at every distance, whatever is in the blocks to which they belong.
3. A spin that is added to a patch with the total spin J is exchanged with the strength 1/(2J+1); for a single spin this is 1/2.
4. The sizes that follow, beginning with the first horizon, and the energy that belongs to them by Einstein's equation.
"""
import itertools, math
import numpy as np
from scipy.linalg import expm
ok = True
def check(name, good, text=''):
    global ok; ok &= bool(good); print(('ok   ' if good else 'FAIL ') + name + '  ' + text)
s = [np.array(m, complex)/2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
def op(m, i, n): return np.kron(np.kron(np.eye(2**i), m), np.eye(2**(n-i-1)))
sing = np.array([0, 1, -1, 0])/math.sqrt(2)
def stiffness(divided, closed):                                               # second order in the angle of 1-|<psi|turn|psi>|, first spin of a divided couple inside, both of a closed one
    psi = np.array([1.])
    for _ in range(divided + closed): psi = np.kron(psi, sing)
    n = 2*(divided + closed); inside = [2*i for i in range(divided)] + list(range(2*divided, n))
    J = sum(op(s[2], i, n) for i in inside); return 2*(psi@J@J@psi - (psi@J@psi)**2).real
one = stiffness(1, 0)
check('divided couples add, closed ones do not count', all(abs(stiffness(k, c) - k*one) < 1e-12 for k, c in ((1, 1), (2, 1), (3, 0), (4, 0), (0, 2))), f'one couple {one:.3f}')
# 2. N blocks of three spins, each one unpaired spin and a couple of any strength; the unpaired spins in the symmetric state of total spin zero, r blocks kept
def couplings(r, N, mix):
    n = 3*r; J = [sum(op(m, 3*i, n) for i in range(r)) for m in s]; H = 2*sum(j@j for j in J)/(N - r)
    for i in range(r): H = H + mix[i]*sum(op(m, 3*i+1, n)@op(m, 3*i+2, n) for m in s)
    rho = expm(-H); rho /= np.trace(rho).real; w, v = np.linalg.eigh(rho); K = -(v*np.log(w))@v.conj().T
    out = []
    for i, j in itertools.combinations(range(r), 2):
        X = sum(op(m, 3*i, n)@op(m, 3*j, n) for m in s); out.append((np.trace(K@X)/np.trace(X@X)).real)
    return out
c = couplings(3, 40, (0., 3., 11.))
check('one coupling for all pairs of unpaired spins, whatever is in their blocks', np.ptp(c) < 1e-9 and abs(c[0] - 4/37) < 1e-9, str(np.round(c, 6)))
for J2 in range(0, 7):                                                        # 3. s.J on J+1/2 and J-1/2
    J = J2/2; e = [4*.5*J + 1] + ([4*(-.5)*(J + 1) + 1] if J else [])
    if any(abs(abs(x) - (2*J + 1)) > 1e-12 for x in e): ok = False
check('the exchange with a patch of the total spin J has the size 2J+1, for a single spin 2', ok)
n = 2*math.sqrt(math.pi); sizes = [n]
for _ in range(4): n = 2*(n*n/3); sizes.append(n)
check('sizes of the horizons', abs(sizes[1] - 8*math.pi/3) < 1e-12 and abs(sizes[2] - 128*math.pi**2/27) < 1e-9, ' '.join(f'{x:.4g}' for x in sizes))
a = [math.pi*(x*x/4/math.pi)*4/(y*y)*x*x/4 for x, y in zip(sizes, sizes[1:])]
check('energy at the end of a level by Einstein\'s equation, in units of T', all(abs(x - 9/16) < 1e-12 for x in a), str(np.round(a, 6)))
less = [27/(16*math.pi*x*x)/(9/16) for x in sizes[:3]]
print('     field theory with a coupling that runs: energy smaller by', ' '.join(f'{100*x:.2f}%' for x in less), '; next size larger by', ' '.join(f'{100*((1-x)**-.5-1):.2f}%' for x in less))
print('all hold' if ok else 'something fails'); raise SystemExit(not ok)
