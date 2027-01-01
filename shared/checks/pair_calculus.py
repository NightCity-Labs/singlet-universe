"""Pair calculus: its rules, tested on small exact systems
python3 pair_calculus.py   (a second, needs numpy)
1  lines and loops of one species      2  Phi: loops of couples count 4, Ewens' law, regions     3  a number that is not told
4  what a surface counts               5  partners that are not told: A singlets without a B singlet
6  a vacuum of closed spins with a mass     7  powers of 1/n and the levels     8  the energy of a field at its own length
9  one odd spin in a region of alike pairs, held at its place and let go"""
import itertools, math
from collections import Counter
from fractions import Fraction as F
import numpy as np
ok = [0, 0]
def check(t, c):
    ok[0] += bool(c); ok[1] += 1; print(('PASS ' if c else 'FAIL ') + t)
PI = math.pi; MP = 1.22089e19; L = 1 / math.sqrt(4 * PI) / MP; rho = 4 * math.sqrt(PI) / 3
M = [MP * rho**(1 - 2**k) for k in range(7)]; R = [1 / x for x in M]; n = [r / L for r in R]

def tables(x):                                                             # all ways to give the spins x partners
    x = list(x)
    if not x: yield (); return
    for i in range(1, len(x)):
        for r in tables(x[1:i] + x[i+1:]): yield ((x[0], x[i]),) + r
def walk(T, U):                                                            # the loops of two tables, each as the list of the spins in order
    a = {}; b = {}; out = []; seen = set()
    for i, j in T: a[i] = j; a[j] = i
    for i, j in U: b[i] = j; b[j] = i
    for s in a:
        if s in seen: continue
        c = []; x = s
        while True:
            c += [x, a[x]]; seen |= {x, a[x]}; x = b[a[x]]
            if x == s: break
        out.append(c)
    return out
def state(T, N):                                                           # product of normalized singlets
    v = np.zeros((2,) * N)
    for bits in itertools.product((0, 1), repeat=len(T)):
        idx = [0] * N; a = 1.
        for (p, r), b in zip(T, bits): idx[p], idx[r] = b, 1 - b; a *= (-1)**b / math.sqrt(2)
        v[tuple(idx)] = a
    return v.ravel()
S = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
def spin(i, N): return [np.kron(np.kron(np.eye(2**i), s), np.eye(2**(N - 1 - i))) for s in S]
def dot(a, b): return sum(x @ y for x, y in zip(a, b))

# --- 1. one species, six spins, all 15 x 15 pairs of tables
N = 6; Ts = list(tables(range(N))); V = [state(T, N) for T in Ts]; s = [spin(i, N) for i in range(N)]; e1 = e2 = e3 = 0
ss = {(i, j): dot(s[i], s[j]) for i, j in itertools.combinations(range(N), 2)}
for a, T in enumerate(Ts):
    for b, U in enumerate(Ts):
        lo = walk(T, U); o = V[a] @ V[b]; e1 = max(e1, abs(abs(o) - 2.**(len(lo) - N // 2)))
        for (i, j), op in ss.items():
            r = (V[a] @ op @ V[b]).real / o; c = [l for l in lo if i in l]; same = j in c[0]
            e2 = max(e2, abs(r - (0 if not same else -.75 if (c[0].index(i) - c[0].index(j)) % 2 else .75)))
for T, v in zip(Ts, V):                                                    # C on two spins with other partners: half of the table in which they and their partners are closed
    d = dict(T) | {j: i for i, j in T}; i, j = 0, next(k for k in range(1, N) if k != d[0]); C = np.eye(2**N) / 4 - ss[(i, j)]; new = [p for p in T if i not in p and j not in p] + [(i, j), tuple(sorted((d[i], d[j])))]
    w = (C @ v).real; e3 = max(e3, abs(abs(w @ state(new, N)) - .5), abs(np.linalg.norm(w) - .5))
print(f'1. six spins: overlap = 2^(loops - N/2) to {e1:.0e}; s.s = -+3/4 on one loop and 0 on two, to {e2:.0e}; C joins two lines with the factor 1/2, to {e3:.0e}')
check('lines, loops and exchanges of one species', max(e1, e2, e3) < 1e-12)

# --- 2. Phi = the sum over all tables T, the same for both species. A loop then counts 2 x 2 = 4
good = True; rows = []
for N in (4, 6, 8):
    Ts = list(tables(range(N))); T = Ts[0]; W = [(4**len(walk(T, U)), U) for U in Ts]; Z = sum(w for w, _ in W); good &= Z == math.prod(range(4, N + 3, 2))
    pairs = list(itertools.combinations(range(N), 2)); same = odd = 0
    for w, U in W:
        for l in walk(T, U):
            for x, y in itertools.combinations(range(len(l)), 2): same += w; odd += w * ((x - y) % 2)
    same = F(same, Z * len(pairs)); odd = F(odd, Z * len(pairs)); corr = -F(3, 4) * (2 * odd - same)
    good &= same == F(N + 1, 3 * (N - 1)) and corr == -F(3, 4 * (N - 1)) and F(1, 4) - corr == F(N + 2, 4 * (N - 1)) and all(1 + 4 * (F(3, 4) * k + k * (k - 1) * corr) == 1 + F(3 * k * (N - k), N - 1) for k in range(N + 1))
    m = N // 2; law = Counter()                                            # Ewens' law with theta = 2 for the lengths of the loops, in couples
    for w, U in W: law[tuple(sorted(len(l) // 2 for l in walk(T, U)))] += F(w, Z)
    rise = math.prod(2 + j for j in range(m))
    for lam, p in law.items():
        c = Counter(lam); z = math.prod(k**v * math.factorial(v) for k, v in c.items()); good &= p == F(math.factorial(m) * 2**len(lam), z * rise)
    rows.append(f'N = {N}: norm {Z}, two pairs on one loop {same}, closed {F(1, 4) - corr}')
print('2. ' + '; '.join(rows)); check('Phi: norm 4 6 8 ... (N+2), one loop (N+1)/3(N-1), closed (N+2)/4(N-1), region 1 + 3k(N-k)/(N-1), lengths by Ewens\' law with 2', good)

# --- 3. a number of couples that is not told: exp(t a+.a+ /2)|0> with four components
def norm2(m): return F(math.prod(range(4, 2 * m + 3, 2)), 2**m * math.factorial(m))      # || (a+.a+/2)^m / m! |0> ||^2 : the loops 4 6 ... (2m+2) of point 2, each table made in 2^m m! ways
good = all(norm2(m) == m + 1 for m in range(12)); t = .37; mean = sum(2 * m * (m + 1) * t**(2 * m) for m in range(400)) * (1 - t * t)**2
print(f'3. m couples have the weight m + 1: {good}; sum 1/(1 - t^2)^2, mean number of pairs {mean:.6f} = 4t^2/(1 - t^2) = {4*t*t/(1-t*t):.6f}'); check('a number that is not told: determinant (1 - t^2)^(-2)', good and abs(mean - 4 * t * t / (1 - t * t)) < 1e-9)

# --- 4. surfaces: with told partners only the lines that are cut count, for each species by itself
N = 6; s = [spin(i, N) for i in range(N)]; good = True; Ts = list(tables(range(N)))
for T in Ts:
    v = state(T, N)
    for k in (1, 2, 3):
        for reg in itertools.combinations(range(N), k):
            J = [sum(s[i][c] for i in reg) for c in range(3)]; cut = sum((i in reg) != (j in reg) for i, j in T); good &= abs(1 + 4 * (v @ dot(J, J) @ v).real - 1 - 3 * cut) < 1e-9
print('4. all tables and regions of six spins: (2J+1)^2 = 1 + 3 x (lines that are cut), so n_A counts the A lines and n_B the B lines'); check('a surface counts the lines that it cuts', good)

# --- 5. two sets of K pairs, partners known to be in the other set, and nothing more. The state is the mean over all K! tables, and the other species contains the rest
lg = math.lgamma
def lm(K, d):                                                              # log of the number of ways of K spins to the dimension d = 2J+1
    x = (K - d + 1) / 2
    return lg(K + 1) - lg(x + 1) - lg(K - x + 1) + math.log(d / (K - x + 1))
def mismatch(K):                                                           # exact: chance that the B spins are not closed if the A spins of a pair of each set are
    pa = pb = 0.
    for d in range(1 if K % 2 else 2, K + 1, 2):                           # the K-1 other spins of each set have the dimension d, the set has d -+ 1
        a = lm(K - 1, d); u = [(D / (2 * d), a + .5 * (-K * math.log(2) + math.log(D) - lm(K, D))) for D in (d - 1, d + 1) if D > 0]
        pa += sum(w * math.exp(2 * x) for w, x in u); pb += sum(w * math.exp(x) for w, x in u)**2
    return pa, 1 - pb / pa
def brute(K):
    N = 2 * K; tab = [tuple((i, K + p[i]) for i in range(K)) for p in itertools.permutations(range(K))]; v = np.array([state(T, N) for T in tab]); G = v @ v.T; e, u = np.linalg.eigh(G); keep = e > 1e-9; X = (u[:, keep] / np.sqrt(e[keep])).T
    c = X @ v @ v.T; r = c @ c.T / len(tab); e, u = np.linalg.eigh(r); q = (u * np.sqrt(np.clip(e, 0, None))) @ u.T; C = np.eye(2**N) / 4 - dot(spin(0, N), spin(K, N)); B = X @ v; c = (B @ C @ B.T).real
    return 1 - np.trace(q @ c @ q @ c) / np.trace(r @ c)
bf = [brute(K) for K in (2, 3, 4)]; ex = [mismatch(K)[1] for K in (2, 3, 4)]; big = [(K, mismatch(K)) for K in (10, 100, 1000, 10000)]
print('5. A singlet without a B singlet: ' + ', '.join(f'K = {K}: {x:.5f}' for K, x in zip((2, 3, 4), ex)) + '; times 4K/3: ' + ', '.join(f'{m*4*K/3:.4f} at K = {K}' for K, (_, m) in big))
print(f'   with K = n^2/3 pairs in a frame the amplitude goes to sqrt(3/4K) = 3/2n, which is also the spin of a frame for each of its pairs, J/K')
check('partners that are not told: chance 3/4K for large K, amplitude 3/2n', max(abs(a - b) for a, b in zip(bf, ex)) < 1e-9 and all(abs(p - (K + 3) / (4 * K)) < 1e-9 for K, (p, _) in big) and abs(big[-1][1][1] * 4 * 10**4 / 3 - 1) < .02)

# --- 6. A singlets among A spins and B singlets among B spins, their numbers not told, no free pair: waves p and -p of a neutral odd spin
def modes(k):
    Z = np.diag([1., -1]); a = np.array([[0, 1.], [0, 0]]); return [np.kron(np.kron(*(lambda l, r: (l, r))(np.array([[1.]]) if i == 0 else __import__('functools').reduce(np.kron, [Z] * i), a)), np.eye(2**(k - 1 - i))) for i in range(k)]
a, a_, b, b_ = modes(4); p, m = 1., .6; num = lambda x: x.T @ x
H = p * sum(map(num, (a, a_, b, b_))) + m * (a.T @ a_.T + a_ @ a + b.T @ b_.T + b_ @ b); w, u = np.linalg.eigh(H); g = u[:, 0]; NA = num(a) + num(a_); NB = num(b) + num(b_)
par = np.diag([(-1.)**round(x) for x in np.diag(NA)]); odd = [i for i in range(16) if par[i, i] < 0]; one = np.linalg.eigvalsh(H[np.ix_(odd, odd)])[0] - w[0]                      # the lowest state with an odd number of A spins
corr = max(abs(g @ x.T @ y @ g) + abs(g @ x @ y @ g) for x in (a, a_) for y in (b, b_)); parted = abs(g @ NA @ NB @ g - (g @ NA @ g) * (g @ NB @ g)); spread = g @ NA @ NA @ g - (g @ NA @ g)**2
print(f'6. lowest energy of one odd spin {one:.6f} = sqrt(p^2 + M^2) = {math.hypot(p, m):.6f}; A with B correlated {corr:.0e}, {parted:.0e}; parity of the A spins changed by {abs(H @ par - par @ H).max():.0e}; spread of the number of A spins {spread:.3f}, A spins {g @ NA @ g:.4f} = 1 - p/E = {1 - p/math.hypot(p, m):.4f}')
check('closed spins hold a mass if each species is closed by itself and the number of its singlets is not told', abs(one - math.hypot(p, m)) < 1e-9 and corr < 1e-9 and parted < 1e-9 and spread > .1 and abs(H @ par - par @ H).max() < 1e-12)

# --- 7. powers of 1/n: two spins that are told apart swap at 1/R (ch. 6), a spin and each spin of its frame at 1/nR (ch. 9, "Which spins carry the force"), gravity 1/n^2 R
rate = [2 * math.sqrt(9 / 16) / (n[k] * R[k]) * R[k + 1] for k in range(5)]; hold = [(2 / R[k]) / n[k] * .75 * R[k + 1] for k in range(5)]
print(f'7. one singlet of a spin with one spin of its frame holds (2/R)(1/n)(3/4) = {", ".join(f"{x:.12f}" for x in hold)} of the rate of the next level, since the square root of 9/16 is 3/4')
print(f'   level 4: 1/R = {M[4]:.3g} GeV, 1/nR = {M[4]/n[4]:.3g}, 1/n^2 R = {M[4]/n[4]**2:.3g} GeV; 3/2 of the second is 1/R5 = {M[5]:.4g}, 4pi/3 of the third is the slowest exchange of chapter 11, {4*PI/3*M[4]/n[4]**2:.4g} GeV')
check('each rate is the energy of one singlet in the frames of the level before', all(abs(x - 1) < 1e-12 for x in rate + hold))

# --- 8. a field with g states and the mass M: 3 g M^4 / 128 pi^2 at its own scale (gauge bosons give it up, ch. 11), g T/16 in the ball 1/M, so H^2 = g (1/2nR)^2
def H2(g, m): return 8 * PI / 3 / MP**2 * 3 * g * m**4 / (128 * PI**2)
km = 3.0857e19 / 6.5821e-25; m2 = 8.60e-12; nn = 1 / m2 / L
print(f'8. g = 9 (three vectors with a mass): H R5 = {math.sqrt(H2(9, M[4])) * R[5]:.12f}; g = 2 (second neutrino, 8.60 meV): H = {math.sqrt(H2(2, m2)) * km:.1f} km/s/Mpc, measured 56.9(3)')
check('H^2 = g (1/2nR)^2 for the levels (g = 9) and for the known number of the dark energy (g = 2)', abs(H2(9, M[4]) / (9 / (2 * n[4] * R[4])**2) - 1) < 1e-9 and abs(math.sqrt(H2(9, M[4])) * R[5] - 1) < 1e-9 and abs(H2(2, m2) / (2 * (m2 / 2 / nn)**2) - 1) < 1e-9 and abs(math.sqrt(H2(2, m2)) * km - 56.7) < .1)
# --- 9. z alike pairs, swaps a = alpha/z for each pair of spins and a hold: a (J_A^2 + J_B^2) + 2 a k^2 sin^2 chi. One odd A spin: J_A -> J_A + s. K = 0, 1 is the spin of J_A + J_B
def region(k, top):
    def cosine(K):
        m = np.arange(K + 1, top + 1); x = .5 * np.sqrt((m[:-1] + K + 1) * (m[:-1] - K) / (m[:-1] * (m[:-1] + 1.))); return m, np.diag(x, 1) + np.diag(x, -1)
    n0, C0 = cosine(0); n1, C1 = cosine(1); N0, N1 = len(n0), len(n1); J = lambda m: (m**2 - 1) / 4; V0 = 2 * k * k * (np.eye(N0) - C0 @ C0); V1 = 2 * k * k * (np.eye(N1) - C1 @ C1)
    H = np.zeros((N0 + N1,) * 2); H[:N0, :N0] = np.diag(2 * J(n0) + .75) + V0; H[N0:, N0:] = np.diag(2 * J(n1) - .25) + V1; q01 = np.sqrt(J(n1)); H[np.arange(1, N0), N0 + np.arange(N1)] = q01; H[N0 + np.arange(N1), np.arange(1, N0)] = q01
    return np.linalg.eigvalsh(H)[0] - np.linalg.eigvalsh(np.diag(2 * J(n0)) + V0)[0]
cost = {k: region(k, int(80 + 30 * math.sqrt(k) + k / 2)) for k in (0, 1, 10, 100, 300)}
print('9. cost of one odd spin in units of a: ' + ', '.join(f'k = {k}: {v:.4f}' for k, v in cost.items()))
check('one odd spin costs 3/4 a if A and B are let go, and 3/8 a if the region is held at its place', abs(cost[0] - .75) < 1e-9 and abs(cost[300] - .375) < 3e-4)
print(f'\n{ok[0]} of {ok[1]} checks passed'); raise SystemExit(ok[0] != ok[1])
