"""What is told: the two rules of chapter 19, Sec. "Size", and what they say of three assumptions, on exact small systems
python3 what_is_told.py   (a minute, needs numpy and scipy)
1  one formula for one event and for two      2  one event never gives less      3  mean values at a site
4  the overlap of two positions               5  a moment that is not told       6  the neutrino: where a transition begins and ends
7  one position is lowest if positions are told      8  it is not with the overlap that the site has by itself      9  how small the overlap has to be"""
import sys
import numpy as np
from scipy.optimize import minimize
ok = [0, 0]
def check(t, c, note=''):
    ok[0] += bool(c); ok[1] += 1; print(('PASS ' if c else 'FAIL ') + t + (f'   [{note}]' if note else ''))
rng = np.random.default_rng(1); dag = lambda x: x.conj().T; pr = lambda v: np.outer(v, v.conj())
cx = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)

# --- 1, 2. T = sum_i K_i (family) x O_i (site) x |E_i> (surroundings); Omega = singlet of the site with an exterior of the same dimension
d, f, n, e = 3, 3, 4, 5; Om = np.eye(d).reshape(-1) / np.sqrt(d); err = low = 0
for _ in range(20):
    K = cx(n, f, f); O = cx(n, d, d); Ev = cx(n, e); Ev /= np.linalg.norm(Ev, axis=1)[:, None]; g = Ev.conj() @ Ev.T
    T = sum(np.kron(np.kron(K[i], np.kron(O[i], np.eye(d))), Ev[i][:, None]) for i in range(n)); inn = np.kron(np.eye(f), Om[:, None])
    one = dag(inn) @ dag(T) @ T @ inn; P = np.kron(np.kron(np.eye(f), pr(Om)), np.eye(e)); two = dag(inn) @ dag(T) @ P @ T @ inn
    mean = lambda X: np.trace(X) / d
    f1 = sum(mean(dag(O[i]) @ O[j]) * g[i, j] * dag(K[i]) @ K[j] for i in range(n) for j in range(n)); f2 = sum(mean(O[i]).conj() * mean(O[j]) * g[i, j] * dag(K[i]) @ K[j] for i in range(n) for j in range(n))
    err = max(err, abs(one - f1).max(), abs(two - f2).max()); low = min(low, np.linalg.eigvalsh(one - two)[0])
check('the mass term is the sum of K_i+ K_j times the mean value times the overlap, for one event and for two', err < 1e-10, f'{err:.0e}'); check('one event never gives less than two', low > -1e-10)

# --- 3, 4. the four internal states of a full site: two ways for each species. Lepton: both species alike. Quark: the three others
ang = [np.pi * j / 3 for j in range(3)]; way = [np.array([np.cos(x), np.sin(x)]) for x in ang]; Pi = [np.eye(2) - 2 * pr(v) for v in way]; X = [np.kron(p, p) for p in Pi]; C = [np.kron(pr(v), pr(v)) for v in way]
lep = pr(np.array([1, 0, 0, 1]) / np.sqrt(2)); states = {'lepton': lep, 'quark': (np.eye(4) - lep) / 3}; got = {}
for name, r in states.items():
    m = lambda A: np.trace(r @ A); H = (np.eye(4) - 1j * X[0]) / np.sqrt(2)
    got[name] = [m(X[0]).real, m(dag(H) @ H).real, abs(m(H))**2, m(C[0]).real, abs(m(C[0]))**2, m(C[0] @ C[1]).real / m(C[0]).real]
    print(f'   {name}: kappa {got[name][0]:.4f}; half an exchange, one event {got[name][1]:.4f}, two {got[name][2]:.4f}; singlets in both species, one event {got[name][3]:.4f}, two {got[name][4]:.4f}; overlap of two positions {got[name][5]:.4f}')
check('mean values: lepton 1, 1, 1/2, 1/4 and quark 1, 5/9, 1/6, 1/36', np.allclose(got['lepton'][:5], [1, 1, 1, 1/2, 1/4]) and np.allclose(got['quark'][:5], [-1/3, 1, 5/9, 1/6, 1/36]))
check('two positions of the singlets have the overlap 1/4 for a lepton and -1/8 for a quark: neither 1 nor 0', np.allclose([got['lepton'][5], got['quark'][5]], [1/4, -1/8]))

# --- 5, 6. a transition V at a moment that nothing tells, with the law A before it and B after it
def flow(h, t): w, u = np.linalg.eigh(h); return (u * np.exp(-1j * w * t)) @ dag(u)
def told(A, B, V, r):                                                      # the sum over the differences of the levels, equal ones together
    a, ua = np.linalg.eigh(A); b, ub = np.linalg.eigh(B); parts = {}
    for i in range(len(a)):
        for j in range(len(b)): k = round(b[j] - a[i], 9); parts[k] = parts.get(k, 0) + pr(ub[:, j]) @ V @ pr(ua[:, i])
    return sum(v @ r @ dag(v) for v in parts.values()), sorted(parts)
def mean_over_time(A, B, V, r, T, N=40001): return sum((lambda W: W @ r @ dag(W))(flow(B, -t) @ V @ flow(A, t)) for t in np.linspace(0, T, N)) / N
def random_h(): h = cx(3, 3); return h + dag(h)
A, B, V, r = random_h(), random_h(), cx(3, 3), cx(3, 3); r = r @ dag(r); want, _ = told(A, B, V, r); off = [abs(mean_over_time(A, B, V, r, T) - want).max() / abs(want).max() for T in (20, 200, 2000)]
check('a moment that is not told leaves the sum of V_w r V_w+ over the differences of the levels', off[2] < 3e-3 and off[2] < off[0], ', '.join(f'{x:.0e}' for x in off))
ex = lambda t: np.array([[-np.cos(2*t), -np.sin(2*t)], [-np.sin(2*t), np.cos(2*t)]]); P21, P32, P31 = ex(0), ex(np.pi/3), ex(2*np.pi/3)   # exchanges on the doublet of three spins
A, B = P31 + P32, P32 - P31; _, gaps = told(A, B, np.eye(2), np.eye(2)); ua, ub = np.linalg.eigh(A)[1], np.linalg.eigh(B)[1]
check('neutrino: spin 3 exchanged with 1 and 2 alike before and with opposite signs after. All four differences are different, so a transition begins with 1 and 2 in a singlet or a triplet and ends in an eigenstate of D, 1/2 each', abs(P21 + P31 + P32).max() < 1e-12 and np.allclose(A, -P21) and np.allclose(B @ B, 3 * np.eye(2)) and len(gaps) == 4 and np.allclose(abs(dag(ub) @ ua)**2, .5), ', '.join(f'{x:.3f}' for x in gaps))
check('with one law before and after, or none, the starting state is not told', len(told(A, A, np.eye(2), np.eye(2))[1]) == 3 and len(told(0 * A, 0 * A, np.eye(2), np.eye(2))[1]) == 1)

# the same sum over untold moments in its two limits: a step inside an exchange, and a long time with a field that takes up the energy
th = np.linspace(0, np.pi / 2, 4001); half = np.trapezoid([np.cos(x) * np.eye(2) - 1j * np.sin(x) * P21 for x in th], th, axis=0); check('a step at any moment of an exchange to the angle pi/2 leaves 1 - iP', abs(half - (np.eye(2) - 1j * P21)).max() < 1e-6)
a, b, V, r = np.array([-1., 1]), np.array([-3**.5, 3**.5]) - 6, cx(2, 2), cx(2, 2); r = r @ dag(r); r /= np.trace(r); w = np.linspace(.5, 12, 4000); dif = []
for T in (3, 30, 300):
    F = np.array([[(np.exp(1j * (b[f] + w - a[i]) * T) - 1) / (1j * (b[f] + w - a[i])) for i in range(2)] for f in range(2)]); out = np.array([[sum(V[f, i] * r[i, j] * V[g, j].conj() * (F[f, i] * F[g, j].conj()).sum() for i in range(2) for j in range(2)) for g in range(2)] for f in range(2)]) * (w[1] - w[0]) / (2 * np.pi * T)
    dif.append(abs(out - np.diag(abs(V)**2 @ np.diag(r).real)).max())
check('with a field that takes up the energy the untold moments, added before the square, give the sum over the differences after it', dif[2] < 1e-2 and dif[2] < dif[1] < dif[0], ', '.join(f'{x:.0e}' for x in dif))

# --- 7 to 9. the second state of the lower quarks: one transition is a sum over the three positions with the amplitudes c_j, sum |c_j|^2 = 1, beside the first term
kap = -1 / 3; sing = [np.array([np.cos(2*np.pi*j/3), np.sin(2*np.pi*j/3)]) for j in range(3)]; em = np.array([1, 1j]) / np.sqrt(2); ep = em.conj()
end = [(np.eye(2) - 1j * kap * (np.eye(2) - 2 * pr(x))) / np.sqrt(2) @ ((x + np.array([-x[1], x[0]])) / np.sqrt(2)) for x in sing]; first = 5 / 9 * .75 * (1 + np.sqrt(3) / 2) * pr(em)
def matrix(c, g): return first + sum(c[i].conj() * c[j] * (1 if i == j else g) / 6 * (sing[i] @ sing[j]) * np.outer(end[i], end[j].conj()) for i in range(3) for j in range(3))
def size(c, g, p): return (np.clip(np.linalg.eigvalsh(matrix(c, g)), 0, None)**p).sum()
def best(g, p=2, tries=25):
    q = np.random.default_rng(3); norm = lambda x: (x[:3] + 1j * x[3:]) / np.linalg.norm(x); r = min((minimize(lambda x: -size(norm(x), g, p), q.normal(size=6), method='BFGS') for _ in range(tries)), key=lambda z: z.fun); return -r.fun, norm(r.x)
single = np.array([1., 0, 0], complex); weight = lambda z: abs(ep.conj() @ z)**2
check('one position: 1/54 beside the heavy state and 4/54 on it', abs(ep.conj() @ (matrix(single, 0) - first) @ ep - 1/54) < 1e-12 and abs(em.conj() @ (matrix(single, 0) - first) @ em - 4/54) < 1e-12)
gain = {p: best(0, p)[0] - size(single, 0, p) for p in (2, 1.05)}; check('told positions: one position is lowest, for the squares of the masses and almost for the masses themselves', all(abs(x) < 1e-6 for x in gain.values()))
rows = {p: best(-1/8, p) for p in (2, 1.05)}; c = rows[2][1]; mix = abs(em.conj() @ matrix(c, -1/8) @ ep)
print(f'   overlap -1/8: sum of squares {rows[2][0]:.4f} against {size(single, 0, 2):.4f} for one position; shares {np.round(abs(c)**2, 3)}, phases {np.round(np.sort(np.angle(c / c[0], deg=True)), 1)}; element that mixes the two families {mix:.0e} against {abs(em.conj() @ matrix(single, 0) @ ep):.4f}')
check('with -1/8 all three positions together are lower, with equal shares, and the second and third family do not mix', all(rows[p][0] > size(single, 0, p) + 1e-3 for p in rows) and np.allclose(abs(c)**2, 1/3, atol=3e-3) and mix < 1e-3)
scan = {g: np.sort(abs(best(g)[1])**2)[:2].sum() for g in (-.04, -.02, -.01, .01, .02)}; print('   share of the two other positions: ' + ', '.join(f'{v:.3f} at {g}' for g, v in scan.items()))
check('the exclusion has to hold to about a percent: 1 to 2% of the other positions at 0.01, two thirds at -0.04', all(.005 < scan[g] < .025 for g in (-.01, .01)) and abs(scan[-.04] - 2/3) < .02)
print(f'\n{ok[0]} of {ok[1]} checks passed'); sys.exit(ok[0] != ok[1])
