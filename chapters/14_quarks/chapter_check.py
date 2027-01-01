"""Every number of chapter 14 and tests of its derivations: python3 chapter_check.py (numpy, scipy; about a minute).

Part 1: explicit spin states for the averages, the family states, and the three terms (Secs. II and III).
Part 2: lowest order (Sec. IV). Part 3: masses and mixing with the renormalization group (Sec. V and Appendix A). Part 4: the strong CP phase (Sec. VI and Appendices B and C).
"""
import itertools
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm
from scipy import stats
from scipy.optimize import least_squares

import running as R

done = [0, 0]


def check(what, ok, note=''):
    done[1] += 1
    done[0] += bool(ok)
    print(('ok    ' if ok else 'WRONG ') + what + (f'   [{note}]' if note else ''))


def close(what, a, b, tol=1e-10):
    e = float(np.max(np.abs(np.asarray(a, complex) - np.asarray(b, complex))))
    check(what, e < tol, f'{e:.0e}')


def rd(x, *want):
    """x agrees with the printed number: rd(x, '0.2250') compares at the printed digits"""
    return all(f'{x:.{len(w.split(".")[1]) if "." in w else 0}f}' == w for w in want)


DATA = dict(y_b=(1.630e-2, .009e-2), y_c=(3.56e-3, .06e-3), cs=(11.73, .03), bs=(54.07, .12), sl=(27.22, .08), ud=(.453, .013), Vus=(.22517, .00068), Vcb=(.04189, .00069),
            Vub=(.003763, .000088), gamma=(66.4, 2.8), beta=(22.6, .45), alpha=(84.1, 3.7))
chi2 = lambda o: sum(((o[k] - m) / e) ** 2 for k, (m, e) in DATA.items())
FREE = dict(k=-1 / 3, phase=-1 / 3, bottom=5 / 9, size=1 / 6, p=1 / (24 * math.pi), e=math.e, down=.5, up=.25)


def complete(**rule):
    """the matrices of the chapter, with the complete return of the probability p and one coefficient changed"""
    p_ = rule.pop('p', FREE['p']); return R.solve(**{**dict(factor=R.SITE_FINITE, link=math.sqrt(1.5 * (p_ - p_ * p_ / 4)), return_cosine=1 - p_ / 2), **rule})


def fit(name):
    r = least_squares(lambda p: [(complete(**{name: p[0]})[k] - m) / e for k, (m, e) in DATA.items()], [FREE[name]], x_scale=[abs(FREE[name]) * 1e-2], diff_step=1e-4)
    return name, r.x[0], 1 / math.sqrt((r.jac.T @ r.jac)[0, 0])


def spins():
    # ---- four spins 1/2 with total spin 1, highest weight: the three family states. Spin 4 is the one that is exchanged with the vacuum, 1, 2, 3 are the others
    s = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    on = lambda m, i: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(3 - i)))
    S = [sum(on(x, i) for i in range(4)) for x in s]; J2 = sum(x @ x for x in S)
    P = {(i, j): .5 * np.eye(16) + 2 * sum(on(x, i) @ on(x, j) for x in s) for i, j in itertools.combinations(range(4), 2)}
    w, v = np.linalg.eigh((J2 @ J2 * 0 + (J2 - 2 * np.eye(16)) @ (J2 - 2 * np.eye(16)) + (S[2] - np.eye(16)) @ (S[2] - np.eye(16))).real); F = v[:, w < 1e-9]; assert F.shape[1] == 3
    Q = {k: (F.T @ x @ F).real for k, x in P.items()}                                   # the exchanges on the three family states
    J3 = Q[0, 1] + Q[0, 2] + Q[1, 2]                                                     # 3 for total spin 3/2 of the positions, 0 for 1/2
    w, v = np.linalg.eigh(J3); sym = v[:, w > 2.9][:, 0]; pl = v[:, abs(w) < 1e-9]
    w, u = np.linalg.eigh(pl.T @ Q[0, 1] @ pl); c, o = pl @ u[:, 0], pl @ u[:, 1]
    o = o * np.sign(-(o @ (Q[0, 2] - Q[1, 2]) @ c)); sym = sym * np.sign(sym @ (Q[0, 3] - Q[1, 3]) @ c)
    close('P_12 is -1 on c and 1 on o', [c @ Q[0, 1] @ c, o @ Q[0, 1] @ o], [-1, 1])
    pr = lambda a, b: np.outer(a, b) + np.outer(b, a)
    close('(P_13 - P_23)/2 = -(sqrt3/2)(o c + c o)', (Q[0, 2] - Q[1, 2]) / 2, -math.sqrt(3) / 2 * pr(o, c))
    close('(P_14 - P_24)/2 = sqrt(2/3)(s c + c s) - (1/sqrt12)(o c + c o)', (Q[0, 3] - Q[1, 3]) / 2, math.sqrt(2 / 3) * pr(sym, c) - pr(o, c) / math.sqrt(12))
    sg = {k: .5 * (np.eye(3) - x) for k, x in Q.items()}                                  # singlet projectors
    close('singlet weight 2/3 of the spin 4 with each of the others in s, and their sum is 2 without spread', [sym @ sg[i, 3] @ sym for i in range(3)] + [np.linalg.norm(sum(sg[i, 3] for i in range(3)) @ sym - 2 * sym)], [2 / 3] * 3 + [0])
    # ---- the spin f of the quantum beside the four, total spin 1/2 of all five: it opens the pair (1, 2) towards s with half of the element of spin 4, and has the same singlets with 1, 2, 3 in s
    on5 = lambda m, i: np.kron(np.kron(np.eye(2**i), m), np.eye(2**(4 - i))); I5 = np.eye(32); P5 = lambda a, b: I5 / 2 + 2 * sum(on5(x, a) @ on5(x, b) for x in s)
    tot = lambda n: sum(sum(on5(x, i) for i in range(n)) @ sum(on5(x, i) for i in range(n)) for x in s); z5 = sum(on5(s[2], i) for i in range(5)); sq = lambda A: A @ A
    w, v = np.linalg.eigh(sq(tot(4) - 2 * I5) + sq(tot(5) - .75 * I5) + sq(z5 - .5 * I5)); F5 = v[:, w < 1e-9]; q5 = lambda A: F5.conj().T @ A @ F5
    w, v = np.linalg.eigh(q5(tot(3))); s5, p5 = v[:, w > 3][:, 0], v[:, w < 1]; c5 = p5 @ np.linalg.eigh(p5.conj().T @ q5(P5(0, 1)) @ p5)[1][:, 0]
    close('three families of f and the four; the element between s and c for the spins 3, 4 and f', [F5.shape[1]] + [abs(s5.conj() @ q5(P5(0, k) - P5(1, k)) @ c5) / 2 for k in (2, 3, 4)], [3, 0, math.sqrt(2 / 3), math.sqrt(2 / 3) / 2])
    close('singlet weights of f with 1, 2, 3 in s', [(s5.conj() @ q5(I5 - P5(j, 4)) @ s5) / 2 for j in range(3)], 2 / 3)
    # ---- the operators before and after the transition: X = P_sa, Y = P_st on three spins with total spin 1/2 (here the positions 1, 2, 3 in the plane)
    B = np.stack([c, o], 1); X, Y, Z = (B.T @ Q[k] @ B for k in ((1, 2), (0, 2), (0, 1))); L, R = X + Y, (Y - X) / math.sqrt(3)
    close('X + Y = -Z, R^2 = 1, LR + RL = 0', [np.abs(L + Z).max(), np.abs(R @ R - np.eye(2)).max(), np.abs(L @ R + R @ L).max()], 0)
    close('each eigenstate of R is half singlet and half triplet of the pair', [abs(x[0])**2 for x in np.linalg.eigh(R)[1].T], .5)
    close('(1 - iP)/sqrt2 is the evolution for half an exchange, exp(-i pi P/4)', expm(-1j * math.pi / 4 * Z), (np.eye(2) - 1j * Z) / math.sqrt(2))
    # ---- the quartet of a full site: multiplicity spaces of three A and three B spins
    p = [np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]]) for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)]   # the exchanges of two of three spins
    om = np.eye(2).ravel() / math.sqrt(2); lep = lambda O: (om @ O @ om).real; col = lambda O: ((np.trace(O) - om @ O @ om) / 3).real
    E = np.eye(4); one = np.eye(2)
    for n, O, l, q in (('exchange of two pairs', np.kron(p[0], p[0]), 1, -1 / 3), ('pair in singlets of both species', np.kron(one - p[0], one - p[0]) / 4, .5, 1 / 6), ('exchanges of two different pairs', np.kron(p[0] @ p[1], p[0] @ p[1]), 1, 0),
                       ('projector on the colors', sum(E - np.kron(x, x) for x in p) / 4, 0, 1)):
        close(n + ', lepton and mean over the colors', [lep(O), col(O)], [l, q])
    half = (E - 1j * np.kron(p[0], p[0])) / math.sqrt(2); a = (om @ half @ om, (np.trace(half) - om @ half @ om) / 3); close('half an exchange, |mean amplitude|^2', np.abs(a)**2, [1, 5 / 9])
    # ---- the charm: the site in a color state and the pair not in singlets of both species, so one species is in the singlet and the other in the triplet
    C, O_ = (one - p[0]) / 2, (one + p[0]) / 2; CC, OO, CO, OC = np.kron(C, C), np.kron(O_, O_), np.kron(C, O_), np.kron(O_, C); lp = np.outer(om, om)
    N = np.linalg.svd(np.vstack([lp, CC]))[2][2:]; close('orthogonal to the lepton state and to the closed pair: in the space of CO and OC', N @ (CO + OC) @ N.T, np.eye(2))
    Rx = p[1] - p[2]; Rx = Rx / math.sqrt(3); open_ = np.kron(Rx, one) @ CC                       # an exchange difference on one species opens the pair
    close('opened in one species: no lepton part, nothing lost', [np.abs(om @ open_).max(), np.abs(open_.T @ open_ - CC).max()], 0)
    # ---- the first family: the exchange of one species takes the lepton to a color state, that of a whole pair leaves it as it is
    close('one species takes the lepton to a color state, a whole pair leaves it', [om @ np.kron(p[0], one) @ om, np.linalg.norm(np.kron(p[0], one) @ om), om @ np.kron(p[0], p[0]) @ om], [0, 1, 1])
    # the opening operator on three spins with total spin 1/2: exchange difference of an outside spin with the two spins of the pair
    close('((P_01 - P_02)/sqrt3)^2 = 1 on total spin 1/2', ((X - Y) / math.sqrt(3)) @ ((X - Y) / math.sqrt(3)), np.eye(2))
    # ---- the first family: two exchanges of the outside pair with the positions j and k
    for name, keep, closed, want in (('electron', lambda j, k: 1., True, 1.), ('down', lambda j, k: float(j == k), True, .5), ('up', lambda j, k: float(j == k), False, .25)):
        pro = [sg[i, 3] if closed else np.eye(3) - sg[i, 3] for i in range(3)]; val = sum(keep(j, k) * sym @ pro[k] @ pro[j] @ sym for j in range(3) for k in range(3)) / 4
        close(f'first family, {name}', val, want)
    # ---- non-negative matrices with a sum of rank one are proportional to the same projector
    rng = np.random.default_rng(0); z = rng.normal(size=3) + 1j * rng.normal(size=3); z /= np.linalg.norm(z); n_ = np.linalg.svd(z.conj()[None])[2][1:]
    A = rng.normal(size=(3, 3)); A = A @ A.T; check('a non-negative matrix that is not on the state has a positive part orthogonal to it', np.trace(n_ @ A @ n_.conj().T).real > 0)


def routes(b):
    print('-- one process and two routes')
    lep = b['lep_R']; y0 = 2 / 3 * lep.sum(); k = -1 / 3; one = np.eye(3)
    fam = [one[[1, 0, 2]], one[[0, 2, 1]], one[[2, 1, 0]]]; pl = one - R.proj(R.s)
    Q = [(one - f) / 2 for f in fam]
    check('half the sum of the three singlet projectors is 3/4 on the doublet and 0 on s, the operator of chapter 13', np.allclose(sum(Q) / 2, .75 * pl))
    p = [np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]]) for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)]; om = np.eye(2).ravel() / math.sqrt(2)
    both = [np.kron(np.eye(2) - x, np.eye(2) - x) / 4 for x in p]; vec = [np.linalg.svd(m)[0][:, 0] for m in both]; vec = [v * np.sign(v @ om) for v in vec]
    col = [v - (v @ om) * om for v in vec]
    check('two singlets at one position: half the lepton and half a color state, which differs between the positions', all(np.isclose((v @ om) ** 2, .5) for v in vec) and all(abs(col[i] @ col[j]) / .5 < .99 for i, j in ((0, 1), (0, 2), (1, 2))))
    check('an exchange of the two pairs leaves this state unchanged', all(np.allclose(np.kron(x, x) @ v, v) for x, v in zip(p, vec)))
    U = [(one - 1j * k * f) / math.sqrt(2) for f in fam]
    check('U_j^dagger U_j = 5/9 for every position', all(np.allclose(u.conj().T @ u, 5 / 9 * one) for u in U))
    rng = np.random.default_rng(3); good = True
    for _ in range(200):
        a, c = rng.normal(size=2) + 1j * rng.normal(size=2); c *= abs(a) / abs(c); x = a * one + c * fam[0]; x = x / math.sqrt(2) / abs(a)
        good &= np.allclose(x.conj().T @ x, one) == (abs((a.conjugate() * c).real) < 1e-9)
    for ph in (1j, -1j): good &= np.allclose(((one + ph * fam[0]) / math.sqrt(2)).conj().T @ ((one + ph * fam[0]) / math.sqrt(2)), one)
    check('equal weights and conserved probability: only the phases of 90 and 270 degrees', good)
    N = R.texture(*lep, 0., link=0, down=0, bottom=1e-15)[0] / y0
    first = lambda a, c: 5 / 9 * (a * lep[1] * R.proj(R.plus) + c * lep[2] * R.proj(R.minus)) / y0
    e = lambda m: np.sort(np.linalg.eigvalsh(m))[::-1]
    A, B_, C_, D_ = e(first(0, 1) + N), e(first(1, 1)), e(2 * N), e(first(1, 0) + N)
    check('eigenvalues 0.863 and 0.017 for one route each, 0.787 and 0.046 for the first alone, 0.186 for the second alone, below 0.12 if interchanged', rd(A[0], '0.863') and rd(A[1], '0.017') and rd(B_[0], '0.787') and rd(B_[1], '0.046') and rd(C_[0], '0.186') and D_[0] < .12, f'{D_[0]:.3f}')
    check('sums 0.863, 0.880 against 0.787, 0.833', rd(A[0] + A[1], '0.880') and rd(B_[0] + B_[1], '0.833'))
    f = lambda m, q: -np.sqrt(q * q + np.linalg.eigvalsh(m) ** 2).sum(); g = lambda a, c, q: f(first(a, c) + (2 - a - c) * N, q)
    check('the energy of any probabilities is above that of one route each, at all momenta', all(g(a, c, q) >= g(0, 1, q) - 1e-12 for q in (1e-3, .02, .3, 5) for a in np.linspace(0, 1, 11) for c in np.linspace(0, 1, 11)))
    check('second state of the upper quarks: 0.046 and 0.25', rd(5 / 9 * lep[1] / y0, '0.046') and rd(5 / 54 * math.e, '0.25'), f'{5 / 9 * lep[1] / y0:.4f}')
    Du, Uu = R.texture(*lep, 0., e=1.); S_ = (Du + Uu) / 2 / y0
    v = [(x.conj() @ S_ @ x).real for x in (R.s, R.plus, R.minus)]
    check('without the condensate the mean of the two members is cyclic, and its largest eigenvalue is that of the tau', np.allclose(S_, sum(x * R.proj(y) for x, y in zip(v, (R.s, R.plus, R.minus)))) and v[2] == max(v) and np.isclose(v[2], np.linalg.eigvalsh(S_)[-1]))
    M = one - 2 * R.proj(R.c); D, U_ = R.texture(*lep, 1.)
    def ckm(d, u):
        V = np.linalg.eigh(u)[1].conj().T @ np.linalg.eigh(d)[1]; return abs(V), (V[0, 1] * V[1, 2] * V[0, 2].conj() * V[1, 1].conj()).imag
    (a1, j1), (a2, j2) = ckm(D, U_), ckm(M @ D.conj() @ M, M @ U_.conj() @ M)
    P1 = R.proj(R.o) - R.proj(R.c); ad, au = (R.c - R.o) / math.sqrt(2), (R.c + R.o) / math.sqrt(2); up, um = ((one - s_ * 1j * k * P1) / math.sqrt(2) for s_ in (1, -1))
    check('the mirror image is the other pair of eigenstates with the other phase: same masses and |V|, opposite CP phase', np.allclose(a1, a2) and np.isclose(j1, -j2) and np.allclose(M @ (up @ R.proj(ad) @ up.conj().T).conj() @ M, um @ R.proj(au) @ um.conj().T) and np.allclose(abs(M @ R.plus.conj() @ R.plus.conj()), 1))
    xi = .5 + math.sqrt(3) / (4 * math.sqrt(2)); eta = 1 - math.sqrt(3) / (2 * math.sqrt(2)); w, v = np.linalg.eigh(np.array([[xi, -.25, -xi], [-.25, eta, .25], [-xi, .25, xi]]))
    nu, other = v @ np.diag(np.sqrt(abs(w))) @ v.T, v @ np.diag([0, math.sqrt(w[2]), math.sqrt(w[1])]) @ v.T              # the Dirac matrix of chapter 13, and with the other final state
    C3 = np.roll(np.eye(3), 1, axis=0); turn = [np.linalg.matrix_power(C3, n) for n in range(3)]; Yu = R.texture(*lep, 0.)[1] / y0
    val = lambda T: [sorted((round(np.trace(c @ X @ c.T @ T).real, 3) for c in turn), reverse=True) for X in (Yu, M @ Yu.conj() @ M)]
    check('trace of Y_u Y_nu: 0.306, 0.174, 0.145, mirror images 0.272, 0.243, 0.111, the largest for the matrices as printed; other final state at most 0.215', val(nu) == [[.306, .174, .145], [.272, .243, .111]] and rd(np.trace(Yu @ nu).real, '0.306') and max(map(max, val(other))) == .215, str(val(nu)))
    top_ = [60.75 * (R.minus.conj() @ T @ R.minus).real for T in (nu, other)]; check('part of the top quark: 50.1 and 43.4', rd(top_[0], '50.1') and rd(top_[1], '43.4'), str(np.round(top_, 2)))
    x_, s_ = R.c, R.s; pj = lambda j: R.proj(np.eye(3)[j]); sw = lambda a_, b_: np.eye(3)[[{a_: b_, b_: a_}.get(q_, q_) for q_ in range(3)]]; P14, P24 = (2 * pj(0) - one) @ sw(1, 2), (2 * pj(1) - one) @ sw(0, 2)
    D4 = (P14 - P24) / math.sqrt(3); y_ = R.o
    check('D_4 |x> has the norm 1 and the elements 2 sqrt2/3 on |s> and 1/3 on |y>', np.isclose(np.linalg.norm(D4 @ x_), 1) and np.isclose(abs(s_ @ D4 @ x_), 2 * math.sqrt(2) / 3) and np.isclose(abs(y_ @ D4 @ x_), 1 / 3))
    pauli = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]; at = lambda m, q_: np.kron(np.kron(np.eye(2**q_), m), np.eye(2**(3 - q_)))
    sq = lambda ix: sum(t_ @ t_ for t_ in (sum(at(m, q_) for q_ in ix) for m in pauli))
    def pro(m, val): w_, v_ = np.linalg.eigh(m); v_ = v_[:, abs(w_ - val) < 1e-9]; return v_ @ v_.conj().T
    one_ = pro(sq(range(4)), 2); fam_ = dict(x=one_ @ pro(sq((0, 1)), 0), s=one_ @ pro(sq((0, 1, 2)), 3.75))
    new = {n_: np.kron(np.einsum('aibi->ab', (q_ / 3).reshape(8, 2, 8, 2)), np.eye(2) / 2) for n_, q_ in fam_.items()}
    check('a new spin 4: total spin 1 with 3/4 from |x>, and then it is |x>, and with 3/8 from |s>', np.isclose(np.trace(one_ @ new['x']).real, .75) and np.isclose(np.trace(fam_['x'] @ new['x']).real, .75) and np.isclose(np.trace(one_ @ new['s']).real, .375))
    a_ = 1 / (4 * math.sqrt(math.pi)); vus = lambda f_: R.solve(link=a_ * f_ / math.sqrt(2 / 3))['Vus']; d_ = 2 * math.sqrt(2) / 3
    pauli_ = [np.array(m_, complex) / 2 for m_ in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]
    at7 = lambda m_, q_: np.kron(np.kron(np.eye(2**q_), m_), np.eye(2**(6 - q_)))                       # f, 1, 2, 3, 4, a new spin 5, its partner 6
    sq7 = lambda ix: sum(t_ @ t_ for t_ in (sum(at7(m_, q_) for q_ in ix) for m_ in pauli_))
    def pro7(o_, v_): w_, u_ = np.linalg.eigh(o_); u_ = u_[:, abs(w_ - v_) < 1e-8]; return u_ @ u_.conj().T
    kept = []
    for whole in (False, True):
        fam7 = lambda q_: pro7(sq7((1, 2)), 0) @ pro7(sq7((3, q_)), 2) @ (pro7(sq7((0, 1, 2, 3, q_)), .75) if whole else np.eye(128))
        first = fam7(4) @ pro7(sq7((5, 6)), 0); kept += [np.trace(fam7(5) @ pro7(sq7((4, 6)), z_) @ first).real / np.trace(first).real for z_ in (0, 2)]
    check('a new spin: the family keeps its spin with 1/4 only', np.allclose(kept, [1 / 4, 1 / 2, 1 / 4, 1 / 3]), str(np.round(kept, 4)))
    check('plain exchange <s|P14|x> = sqrt(2/3); normalized operator 0.256; replaced spin 0.134', abs(abs(s_ @ P14 @ x_) - math.sqrt(2 / 3)) < 1e-12 and rd(vus(d_), '0.256') and rd(vus(d_ / 2), '0.134'), f'{vus(d_):.4f} {vus(d_ / 2):.4f}')
    check('V_us for 7/12, for the singlet opened first, and for surroundings that return: 0.201, 0.142, 0.077', rd(vus(math.sqrt(7 / 12) * d_), '0.201') and rd(vus(math.sqrt(3 / 8) * math.sqrt(2 / 3)), '0.142') and rd(vus(d_ / (8 * math.pi) / a_), '0.077'), f'{vus(math.sqrt(7 / 12) * d_):.5f} {vus(d_ / (8 * math.pi) / a_):.5f}')
    old_ = R.texture; ent = (s_ @ P14 @ x_) * (x_ @ P14 @ y_)                                # relative sign of the two elements of P14
    def with_xy(ye, ym, ytau, ht, **k_):
        D_, U_ = old_(ye, ym, ytau, ht, **k_); amp = 2 / 3 * (ye + ym + ytau) * R.BARE / (4 * math.sqrt(math.pi)) / 27
        xy = abs(x_ @ P14 @ y_) * (np.outer(x_, y_) + np.outer(y_, x_)); sg = -np.sign(ent)
        return [D_ - sg * amp * xy, U_ + sg * math.e * amp * xy]
    R.texture = with_xy; q_ = R.solve(); R.texture = old_
    check('with the element between |x> and |y> as well: m_b/m_s 54.6, m_c/m_s 11.85', rd(q_['bs'], '54.6') and rd(q_['cs'], '11.85'), f"{q_['bs']:.2f} {q_['cs']:.2f}")
    n5 = 5; at5 = lambda m, q_: np.kron(np.kron(np.eye(2**q_), m), np.eye(2**(n5 - 1 - q_))); sq5 = lambda ix: sum(t_ @ t_ for t_ in (sum(at5(m, q_) for q_ in ix) for m in pauli))
    P5 = lambda i_, j_: .5 * np.eye(32) + 2 * sum(at5(m, i_) @ at5(m, j_) for m in pauli)                      # spins 1, 2, 3, 4, f
    z_ = np.eye(2)[0]; sg_ = np.array([0, 1, -1, 0]) / math.sqrt(2); st_ = np.einsum('ab,c,de->abcde', sg_.reshape(2, 2), z_, sg_.reshape(2, 2)).ravel()
    F1_ = pro(sq5(range(4)), 2); f_s = F1_ @ pro(sq5((0, 1, 2)), 3.75)
    check('f and 4 in a singlet: five spins 1/2 always, four with total spin 1 with 3/4, element of D_4 to |s> sqrt(2/3)', np.isclose((st_ @ sq5(range(5)) @ st_).real, .75) and np.isclose((st_ @ F1_ @ st_).real, .75) and np.isclose(np.linalg.norm(f_s @ (P5(0, 3) - P5(1, 3)) @ st_) / math.sqrt(3), math.sqrt(2 / 3)))
    check('all final states: V_us 0.76', rd(vus(math.sqrt(2 / 3) / a_), '0.76'), f'{vus(math.sqrt(2 / 3) / a_):.3f}')
    def both(ye, ym, ytau, ht, **k_):
        D_, U_ = old_(ye, ym, ytau, ht, **k_); add = 2 / 3 * (ye + ym + ytau) * R.BARE / 6 * 5 / 18 * 2 / 3 * a_**2 * R.proj(R.s); return [D_ + add, U_ + math.e * add]
    R.texture = both; q_ = R.solve(); R.texture = old_
    check('an exchange for each chirality: m_u/m_d = 1.42', rd(q_['ud'], '1.42'), f"{q_['ud']:.3f} {q_['Vus']:.4f}")
    def around(d):                                                         # a spin and surroundings of the dimension d: S = (1 + 4 s.J)/d
        m_ = np.arange((d - 1) / 2, -(d + 1) / 2, -1); p_ = np.diag(np.sqrt((d * d - 1) / 4 - m_[1:] * (m_[1:] + 1)), 1); J_ = [(p_ + p_.T) / 2, (p_ - p_.T) / 2j, np.diag(m_)]
        return J_, (np.eye(2 * d) + 4 * sum(np.kron(x, y) for x, y in zip(pauli, J_))) / d
    good = []
    for d in (3, 9, 25):
        par = (np.eye(2 * d) + around(d)[1]) / 2; good += [np.isclose(par[0, 0].real, 1), np.isclose(par[d, d].real, 1 / d), np.isclose((par[0, 0] + par[d, d]).real / 2, (1 + 1 / d) / 2)]
    check('surroundings with a direction: parallel multiplet with 1 along it and 1/n against it', all(good))
    check('half of 1/n is K_e, and its square root the amplitude', np.isclose(R.EPS / 2, a_**2))
    at4 = [[at(m, q_) for m in pauli] for q_ in range(4)]; ran = np.random.default_rng(5); bad = []
    dims = range(3, 12); ops = {}
    for d in dims:
        J_ = around(d)[0]; ops[d] = [(np.eye(16 * d) + 4 * sum(np.kron(x, y) for x, y in zip(at4[q_], J_))) / d for q_ in range(4)] + [np.kron(.5 * np.eye(16) + 2 * sum(at4[x][m] @ at4[y][m] for m in range(3)), np.eye(d)) for x in range(4) for y in range(x + 1, 4)]
    for _ in range(40):
        w_ = ran.integers(10, size=5); el_ = sum(w_ < 4); val_ = []
        for d in dims:
            A_ = np.eye(16 * d)
            for g_ in w_: A_ = A_ @ ops[d][g_]
            val_.append((np.einsum('aibi->ab', A_.reshape(16, d, 16, d)) / d).ravel())
        V_ = np.array([[d ** -float(q_) for q_ in range(el_ % 2, el_ + 1, 2)] for d in dims]); val_ = np.array(val_)
        bad.append(abs(V_ @ np.linalg.lstsq(V_, val_, rcond=None)[0] - val_).max())
    check('40 random sequences: the part that returns is a polynomial in 1/n with powers of one parity', max(bad) < 1e-9, f'{max(bad):.0e}')
    for d in (4, 9):
        J_ = around(d)[0]; K2 = sum((np.kron(p_, np.eye(d)) + np.kron(np.eye(2), y_))@(np.kron(p_, np.eye(d)) + np.kron(np.eye(2), y_)) for p_, y_ in zip(pauli, J_)); gen_ = [np.kron(p_, np.eye(d)) + np.kron(np.eye(2), y_) for p_, y_ in zip(pauli, J_)]
        big = np.concatenate([np.kron(g_, np.eye(2 * d)) - np.kron(np.eye(2 * d), g_.T) for g_ in gen_]); inv_ = 4 * d * d - np.linalg.matrix_rank(big, tol=1e-9)
        check(f'spin 1/2 and surroundings with {d} states: two invariant operators', inv_ == 2)
    check('both chiralities: 8.4 times the electron for a lepton', rd(.25 * 2 / 3 * a_**2 / (R.EPS / 2)**2, '8.4'))
    check('2n = 16 pi = 50.27', rd(1 / a_**2, '50.27'))
    good = []
    for d in (3, 5, 9):
        half = around(d)[1] / 2; good += [np.isclose(np.trace(half).real, 1), np.allclose(np.einsum('aibi->ab', half.reshape(2, d, 2, d)) / d, np.eye(2) / (2 * d)), np.isclose(np.trace(half).real / math.sqrt(2 * d), 1 / math.sqrt(2 * d))]
    check('half of Sigma: 1/2n for each of the 2n joint states, sum 1, and 1/sqrt(2n) to their normalized sum', all(good))
    five = pro(sq5(range(4)), 2) @ pro(sq5(range(5)), .75); x5, y5, s5 = five @ pro(sq5((0, 1)), 0), five @ pro(sq5((0, 1)), 2) @ pro(sq5((0, 1, 2)), .75), five @ pro(sq5((0, 1, 2)), 3.75)
    q5 = (np.eye(32) - P5(3, 4)) / 2; d5 = lambda q_: (P5(0, q_) - P5(1, q_)) / math.sqrt(3); el5 = lambda u_, m_: math.sqrt((np.linalg.norm(u_ @ m_ @ x5)**2 / np.trace(x5)).real)
    check('through the singlet of f and 4: factor 3/4 for the second term and for the mixing', np.allclose([el5(y5, d5(2)), el5(y5, d5(2) @ q5), el5(s5, d5(3)), el5(s5, d5(3) @ q5)], [1, .75, d_, .75 * d_]))
    check('V_us 0.256 without the factor sqrt3/2 for the family', rd(R.solve(link=2 / math.sqrt(3) / (4 * math.sqrt(math.pi)))['Vus'], '0.256'))
    Ul = np.array([R.s, R.plus, R.minus]).conj() @ v; check('the neutrinos have delta = 270 degrees and the quarks gamma > 0', (Ul[0, 1] * Ul[1, 2] * Ul[0, 2].conj() * Ul[1, 1].conj()).imag < 0 and b['gamma'] > 0 and b['J'] > 0)
    check('1/sqrt(2n) = 1/(4 sqrt(pi)) for n = 8 pi, and its square 1/(16 pi) is the amplitude of the electron; unit 1.0032', np.isclose(1 / math.sqrt(16 * math.pi), 1 / (4 * math.sqrt(math.pi))) and np.isclose(1 / (2 * 8 * math.pi), R.EPS / 2) and rd(R.BARE, '1.0032'))


def colors():
    # the exchange of two whole pairs on the three colors
    rf = [np.array([[-math.cos(x), math.sin(x)], [math.sin(x), math.cos(x)]]) for x in (0, 2 * math.pi / 3, 4 * math.pi / 3)]
    om = np.eye(2).reshape(4) / math.sqrt(2); q = np.linalg.svd(np.eye(4) - np.outer(om, om))[0][:, :3]; r3 = [q.T @ np.kron(r, r) @ q for r in rf]
    check('exchange of two pairs on the colors: eigenvalues 1, -1, -1, determinant 1', all(np.allclose(np.linalg.eigvalsh(r), [-1, -1, 1]) and np.isclose(np.linalg.det(r), 1) for r in r3))
    cyc = r3[0] @ r3[1]; w, v = np.linalg.eig(cyc); e = np.real_if_close(v[:, np.argmin(abs(w - 1))]).real; e = e / np.linalg.norm(e); x = np.linalg.eigh(r3[0])[1][:, -1]; z = np.cross(e, x)
    b = np.stack([(e + math.sqrt(2) * np.linalg.matrix_power(cyc, k) @ z) / math.sqrt(3) for k in range(3)], 1); got = {tuple(np.round(-b.T @ r @ b, 9).ravel() + 0.) for r in r3}
    check('  in one basis of three colors: an interchange of two with the sign -1 for all', np.allclose(b.T @ b, np.eye(3)) and got == {tuple(np.eye(3)[list(p)].ravel()) for p in ((1, 0, 2), (0, 2, 1), (2, 1, 0))})


def singlet_colors():
    # a quark and its exterior in a color singlet: what an exchange at the site, of the family, and of both leaves
    rng = np.random.default_rng(3); kap = -1 / 3; om = np.eye(2).reshape(4) / math.sqrt(2); q = np.linalg.svd(np.eye(4) - np.outer(om, om))[0][:, :3]
    rr = [q.T @ np.kron(r, r) @ q for r in ([[-math.cos(x), math.sin(x)], [math.sin(x), math.cos(x)]] for x in (0, 2 * math.pi / 3, 4 * math.pi / 3))]; dev = []
    for _ in range(50):
        a = rng.normal(size=12) + 1j * rng.normal(size=12); a /= np.linalg.norm(a); u, _r = np.linalg.qr(rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))); t = (u * rng.choice([1, -1], 12)) @ u.conj().T
        psi = np.einsum('ab,m->abm', np.eye(3) / math.sqrt(3), a); p = np.einsum('abm,mn,abn->', psi.conj(), t, psi)
        dev += [abs(np.einsum('abm,ac,cbm->', psi.conj(), r, psi) - kap) for r in rr] + [abs(np.einsum('abm,ac,mn,cbn->', psi.conj(), r, t, psi) - kap * p) for r in rr]
    check('color singlet with a random exterior: kappa for the site alone, kappa p for both', max(dev) < 1e-12)
    s0 = np.eye(3) / math.sqrt(3); check('  exchange of the pairs with the opposite color: kappa', np.allclose([np.einsum('ab,bd,ad->', s0, r, s0) for r in rr], kap))
    check('  w = (1 - kappa) 3/4 from the value in Table tab:free', rd((1 + .33301) * .75, '0.9998') and rd(.0004 * .75, '0.0003'))


def open_block():
    # f, 1, 2, 3, 4 and an open block u of three spins, one species: the state between the two transitions
    n = 8; pa = [np.array(m, complex) / 2 for m in ([[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]])]; one = np.eye(2**n)
    S = [[np.kron(np.kron(np.eye(2**k), m), np.eye(2**(n - 1 - k))) for m in pa] for k in range(n)]
    j2 = lambda idx: sum(x @ x for x in [sum(S[k][i] for k in idx) for i in range(3)]).real
    ex = lambda a, b: .5 * one + 2 * sum(x @ y for x, y in zip(S[a], S[b])).real; cl = lambda a, b: (one - ex(a, b)) / 2
    w, v = np.linalg.eigh(sum((a - b * one) @ (a - b * one) for a, b in ((j2(range(8)), 0), (j2((1, 2, 3, 4)), 2), (j2((5, 6, 7)), .75)))); B = v[:, w < 1e-8]
    u, z, _ = np.linalg.svd(cl(0, 4) @ B, full_matrices=False); I = u[:, z > 1e-8]
    check('before the transition 3 x 2 states, after it 2 x 2; spins 1, 2, 3 and u have total spin 0', (B.shape[1], I.shape[1]) == (6, 4) and np.allclose(I.T @ j2((1, 2, 3, 5, 6, 7)) @ I, 0))
    P, Pi = I.T @ ex(1, 2) @ I, I.T @ ex(5, 6) @ I; Q = (np.eye(4) - P) / 2
    check('  with 1 and 2 in a singlet, 3 and a spin of u form one where the two others do', np.allclose(Q @ I.T @ cl(3, 7) @ I @ Q, Q @ (np.eye(4) - Pi) / 2))
    u, z, _ = np.linalg.svd(cl(3, 7) @ I, full_matrices=False); K = u[:, z > 1e-8]; both = ex(1, 2) @ ex(5, 6)
    check('  with 3 in a singlet with u, both exchanges together are 1 and one alone is not', K.shape[1] == 2 and np.allclose(both @ K, K) and min(np.linalg.norm(ex(1, 2) @ K - x * K) for x in (1, -1)) > .5)


def pairs():
    # the choice of the pair: three weights, random momenta
    kap = -1 / 3
    fam = [np.eye(3)[[1, 0, 2]], np.eye(3)[[0, 2, 1]], np.eye(3)[[2, 1, 0]]]
    pl_ = np.eye(3) - R.proj(R.s)
    G_ = R.proj(R.plus) - R.proj(R.minus)
    def pair(j, k, sign):
        Rj = (fam[(j + 1) % 3] - fam[(j + 2) % 3]) / math.sqrt(3) @ pl_
        U_ = (np.eye(3) - 1j * k * fam[j]) / math.sqrt(2)
        return U_ @ (pl_ + sign * Rj) @ U_.conj().T / 2, Rj
    good = True
    for k in (kap, .4, 1, -1):
        for sign in (-1, 1):
            for j in range(3):
                N_, Rj = pair(j, k, sign)
                good &= np.allclose(N_, (1 + k * k) / 4 * (pl_ + sign * (1 - k * k) / (1 + k * k) * Rj - sign * 2 * k / (1 + k * k) * G_))
    check('N_j in terms of R_j and G, for four values of kappa', good)
    check('equal for the three pairs only if |kappa| = 1', np.allclose(pair(0, 1, -1)[0], pair(1, 1, -1)[0]) and np.allclose(pair(0, 1, -1)[0], R.proj(R.plus)) and not np.allclose(pair(0, kap, -1)[0], pair(1, kap, -1)[0]))
    N0_ = pair(0, kap, -1)[0]
    check('weights 1/9 and 4/9, the squares of the charges; rotation by 36.9 degrees', np.isclose((R.plus.conj() @ N0_ @ R.plus).real, 1 / 9) and np.isclose((R.minus.conj() @ N0_ @ R.minus).real, 4 / 9) and round(math.degrees(2 * math.atan(1 / 3)), 1) == 36.9)
    y0_ = 1.
    base = .8 * R.proj(R.minus) + .0015 * R.proj(R.s)
    diff = [fam[0] @ np.diag([1, 0, 0]) * 0 + np.diag(v) for v in ((1, -1, 0), (0, 1, -1), (-1, 0, 1))]
    Kj = []
    for j in range(3):
        m = pair(j, kap, -1)[0] / 6 * R.BARE
        Kj.append(m + .00427 * R.BARE / math.sqrt(2 / 3) * (R.proj(R.s) @ diff[j] @ pl_ + pl_ @ diff[j] @ R.proj(R.s)))
    en = lambda c, p: -np.sqrt(p * p + np.linalg.eigvalsh(base + sum(x * y for x, y in zip(c, Kj))) ** 2).sum()
    rn = np.random.default_rng(4)
    good = True
    for _ in range(400):
        c_ = rn.dirichlet(np.ones(3)) * rn.uniform(0, 1)
        good &= all(en(c_, p) >= en((1, 0, 0), p) - 1e-13 for p in (.003, .03, .3, 3))
    check('one pair with the whole weight has the lowest energy at every momentum, and the three pairs are equivalent', good and np.isclose(en((1, 0, 0), .1), en((0, 1, 0), .1)) and np.isclose(en((1, 0, 0), .1), en((0, 0, 1), .1)))
    t2 = lambda c: np.trace((lambda m: m @ m)(base2 + sum(x * y for x, y in zip(c, Kj)))).real
    base2 = 5 / 9 * 1.4162 * R.proj(R.minus) + .00146 * R.proj(R.s)
    check('second order without an expectation value: tr Y_d^2 = 0.745 for one pair, 0.742 for equal weights, and largest at a corner', rd(t2((1, 0, 0)), '0.745') and rd(t2((1 / 3,) * 3), '0.742') and all(t2(rn.dirichlet(np.ones(3)) * rn.uniform(0, 1)) <= t2((1, 0, 0)) + 1e-14 for _ in range(400)))


def results():
    b = R.solve()
    lep = b['lep_R']
    y0 = 2 / 3 * lep.sum()
    k = -1 / 3
    ell = (1 + k) / 4 * (1 - k * k) / 4 * math.sqrt(2 / 3) / (4 * math.sqrt(math.pi))
    xi = math.e
    print('-- lowest order')
    check('l = 0.00427, y_tau = 1.416 y_0, y_e = 3.96e-4 y_0', rd(ell, '0.00427') and rd(lep[2] / y0, '1.416') and rd(1e4 * lep[0] / y0, '3.96'))
    check('third terms 3.69 and 1.85 y_e; 5/9 y_mu = 0.046 y_0, 5/54 = 0.093', rd(xi ** 2 / 2, '3.69') and rd(xi ** 2 / 4, '1.85') and rd(5 / 9 * lep[1] / y0, '0.046') and rd(5 / 54, '0.093'), f'{5 / 9 * lep[1] / y0:.4f}')
    yd, yu = xi ** 2 / 2 * lep[0] * R.BARE - 27 * ell ** 2 * y0 * R.BARE, xi ** 2 / 4 * lep[0] * R.BARE - 27 / 4 * xi * ell ** 2 * y0 * R.BARE
    check('V_us 0.204, m_c/m_s 10.9, m_u/m_d 0.41, double ratio 11.0', rd(5 / (8 * math.sqrt(3 * math.pi)), '0.204') and rd(4 * xi, '10.9') and rd(yu / yd, '0.41') and rd(54 * lep[1] / y0 / R.BARE * yd / lep[0], '11.0'))
    check('the two rotations 0.163 and 0.041 add up to 0.204', rd(6 * ell / math.sqrt(2) * 9, '0.163') and rd(6 * ell / math.sqrt(2) * 9 / 4, '0.041') and np.isclose(6 * ell / math.sqrt(2) * (9 + 9 / 4), 5 / (8 * math.sqrt(3 * math.pi))))
    good = True
    for kk in (-.6, k, 0, .2, .7):                                   # heavy third family, small mixing
        rr = lambda sg: (R.c + sg * R.o) / math.sqrt(2)
        half = lambda sg: (rr(sg) - 1j * kk * (R.P @ rr(sg))) / math.sqrt(2)
        lk = 1e-4
        D_, U_ = (h * R.proj(R.minus) + t * (R.proj(half(sg)) * (1 + kk) / 4 - sg * lk * (R.proj(R.c, R.s) + R.proj(R.s, R.c))) + 1e-5 * R.proj(R.s) for h, sg, t in ((300., -1, 1), (3e6, 1, 1)))
        vecs = [np.linalg.eigh(m_)[1][:, np.argsort(abs(np.linalg.eigvalsh(m_)))] for m_ in (U_, D_)]
        V = vecs[0].conj().T @ vecs[1]
        ang = lambda a, b_, p, q: abs(math.degrees(np.angle(-a * b_.conjugate() / (p * q.conjugate()))))
        m = dict(gamma=ang(V[0, 0], V[0, 2], V[1, 0], V[1, 2]), alpha=ang(V[2, 0], V[2, 2], V[0, 0], V[0, 2]))
        good &= abs(m['alpha'] - 90) < .3 and abs(m['gamma'] - math.degrees(math.atan((1 - kk) / (1 + kk)))) < .3
    check('right angle for every kappa and tan gamma = (1 - kappa)/(1 + kappa), by diagonalization', good)
    check('apex (1 + 2i)/5 on the circle, gamma = 63.4 degrees', np.isclose(abs(.2 + .4j - .5), .5) and rd(math.degrees(math.atan(2)), '63.4'))
    B = np.array([R.s, R.plus, R.minus])
    D, U = R.texture(*lep, 0.)
    hu = (np.trace(b['at_R'][0]).real / b['F'] - np.trace(U).real) / y0
    Dm, Um = B.conj() @ D @ B.T / y0, B.conj() @ U @ B.T / y0 + hu * np.diag([0, 0, 1])
    check('the matrices in units of y_0', np.allclose(Dm, [[.00147, .00303, .00303], [.00303, .01858, .03715j], [.00303, -.03715j, .861]], atol=5e-4) and np.allclose(Dm[:2, :2], [[.00147, .00303], [.00303, .01858]], atol=6e-6)
          and np.allclose(Um[:2, :2], [[.00073, -.00822], [-.00822, .20199]], atol=6e-6) and rd(hu, '60.7') and rd(Um[2, 2].real, '60.8') and rd(abs(Um[1, 2]), '0.10100') and rd(abs(Dm[1, 2]), '0.03715'), f'h_u {hu:.2f}')
    print('-- masses and mixing')
    check('factor 1.191, 1.196 without the thresholds (1.189 at first order), y_t(M_WR) 0.514, g_2 0.562, g_3 0.630, lepton couplings', rd(b['F'], '1.191') and rd(b['F'] / R.SITE, '1.196') and rd(b['yt_R'], '0.514') and rd(b['g_R'][1], '0.562') and rd(b['g_R'][2], '0.630') and rd(1e6 * lep[0], '2.810') and rd(1e4 * lep[1], '5.920') and rd(1e2 * lep[2], '1.0056'), f"{b['F']:.4f}")
    check('inverse couplings 46.0, 46.2, 46.2, 46.2 at M_3', [round(x, 1) for x in b['inv']] == [46.0, 46.2, 46.2, 46.2], str(np.round(b['inv'], 2)))
    tab = [('y_b', 1e2, '1.635', 1.630e-2, .009e-2, .6), ('y_c', 1e3, '3.551', 3.56e-3, .06e-3, -.2), ('y_s', 1e4, '3.019', 3.06e-4, .04e-4, -1.0), ('y_d', 1e5, '1.527', 1.54e-5, .02e-5, -.6), ('y_u', 1e6, '6.96', 7.04e-6, .15e-6, -.5),
           ('bs', 1, '54.16', 54.07, .12, .8), ('cs', 1, '11.76', 11.73, .03, 1.0), ('sl', 1, '27.16', 27.22, .08, -.8), ('ud', 1, '0.456', .453, .013, .2), ('Vus', 1, '0.2250', .22517, .00068, -.2), ('Vcb', 1, '0.0415', .04189, .00069, -.6), ('Vub', 1, '0.00379', .003763, .000088, .3),
           ('gamma', 1, '63.3', 66.4, 2.8, -1.1), ('alpha', 1, '93.5', 84.1, 3.7, 2.5)]
    for n, f_, w_, m, e, p in tab:
        check(f'{n} = {w_}, pull {p:+.1f}', rd(b[n] * f_, w_) and round((b[n] - m) / e, 1) == p, f'{b[n] * f_:.5g} {(b[n] - m) / e:+.2f}')
    s2 = math.sin(math.radians(2 * b['beta']))
    check('sin 2 beta = 0.726, pull 1.4; J = 3.07e-5; sqrt(m_d/m_s) = 0.2249', rd(s2, '0.726') and round((s2 - .710) / .011, 1) == 1.4 and rd(1e5 * abs(b['J']), '3.07') and rd(math.sqrt(b['y_d'] / b['y_s']), '0.2249'))
    check('chi^2 = 13.1 for twelve quantities', len(DATA) == 12 and rd(chi2(b), '13.1'))
    d = np.linalg.eigvalsh(D)
    d = np.linalg.eigvalsh(R.texture(*lep, 1.)[0])
    check('at M_3: y_tau/y_b 1.64, y_mu/y_s 4.76, y_d/y_e 2.24, combination 10.66, pull 0.7', rd(lep[2] / d[2], '1.64') and rd(lep[1] / d[1], '4.76') and rd(d[0] / lep[0], '2.24') and rd(lep[1] / d[1] * d[0] / lep[0], '10.66') and round((lep[1] / d[1] * d[0] / lep[0] - 10.58) / .11, 1) == .7)
    gm, bt = math.radians(b['gamma']), math.radians(b['beta'])
    side = math.sin(bt) / math.sin(math.pi - gm - bt)
    ap = side * math.cos(gm), side * math.sin(gm)
    check('apex (0.178, 0.354), 2.2 and -0.3 sigma from the global fit', rd(ap[0], '0.178') and rd(ap[1], '0.354') and round((ap[0] - .1576) / .0092, 1) == 2.2 and round((ap[1] - .3556) / .0069, 1) == -.3)
    check('with an error of alpha smaller by 3: 7.6 sigma', round((b['alpha'] - 84.1) / (3.7 / 3), 1) == 7.6, f"{(b['alpha'] - 84.1) / (3.7 / 3):.1f}")
    check('the second term raises y_b by 10% over the lowest order; size of the second term for kappa = 1 against the muon 0.083', round(100 * (d[2] / (5 / 9 * lep[2]) - 1)) == 10 and rd(lep[1] / y0, '0.083'), f'{d[2] / (5 / 9 * lep[2]):.3f}')
    s3 = math.sqrt(4 * math.pi / b['inv'][1] / 2)
    delta = (s3 ** 2 + .47 ** 2) / 2 * math.log(R.MG / R.MR) * R.K
    old = R.texture
    R.texture = lambda *x, **y: (lambda D_, U_: ((np.eye(3) + delta * R.proj(R.minus)) @ D_, U_))(*old(*x, **y))
    o3 = R.solve()
    R.texture = old
    check('S on internal lines alone above M_WR: y_b +1.5%, m_b/m_s = 55.0', round(100 * (o3['y_b'] / b['y_b'] - 1), 1) == 1.5 and rd(o3['bs'], '55.0'), f"{o3['bs']:.2f}")
    o = R.solve(bottom=1)
    d3 = np.linalg.eigvalsh(R.texture(*lep, 1., link=0, down=0)[0])
    bar = R.BARE; sh = (bar / 27) ** 2 / (5 / 9 * lep[2] / y0 + 2 / 27 * bar - bar / 54)
    check('bottom over strange: 42.4, 0.074, 0.861, 0.0372, 0.00164, 0.01694, 50.9, 49.3, 54.2', rd(30 * lep[2] / y0 / bar, '42.4') and rd(lep[2] / y0 / bar, '1.412') and rd(2 / 27 * bar, '0.074') and rd(5 / 9 * lep[2] / y0 + 2 / 27 * bar, '0.861') and rd(bar / 27, '0.0372') and rd(sh, '0.00164') and rd(bar / 54 - sh, '0.01694') and rd(d3[2] / d3[1], '50.9') and rd(d[2] / d[1], '49.3') and rd(b['bs'], '54.2') and rd(54 * lep[1] / y0 / bar, '4.49'), f'{d3[2] / d3[1]:.2f}')
    check('h_d = y_tau: y_b = 0.028, 1.7 times the measured one', rd(o['y_b'], '0.028') and rd(o['y_b'] / .0163, '1.7'))
    MG, MR = R.MG, R.MR
    R.MG = 2 * MG; o1 = R.solve(); R.MG = MG
    R.MR = 2 * MR; o2 = R.solve(); R.MR = MR
    check('a factor of 2 in M_3 changes the common factor by 0.7%, one in M_WR m_b/m_s and V_cb by 0.2%', round(100 * abs(o1['F'] / b['F'] - 1), 1) in (.6, .7, .8) and round(100 * abs(o2['bs'] / b['bs'] - 1), 1) <= .2 and round(100 * abs(o2['Vcb'] / b['Vcb'] - 1), 1) <= .3, f"{100 * (o1['F'] / b['F'] - 1):+.2f} {100 * (o2['bs'] / b['bs'] - 1):+.2f} {100 * (o2['Vcb'] / b['Vcb'] - 1):+.2f}")
    check('thresholds of chapter 12: (4.14 - 6.64) g^2/16 pi^2 = -0.43%', abs((4.14 - 6.64) * 4 * math.pi / 46.79 * R.K - (R.SITE - 1)) < 6e-5 and rd(100 * (1 - R.SITE), '0.43'))
    R.MR, R.MG = 6.2e10, 2.9e16; o6 = R.solve(); R.MR, R.MG = MR, MG
    check('scales of chapter 12 with higher loops: all entries within 0.1%', max(abs(o6[n] / b[n] - 1) for n in ('y_b', 'y_c', 'y_s', 'y_d', 'y_u', 'bs', 'cs', 'sl', 'ud', 'Vus', 'Vcb', 'Vub', 'gamma', 'alpha', 'beta')) < 1e-3)
    want = dict(k=(-.3330, .0003), phase=(-.3330, .0004), bottom=(.5548, .0013), size=(.1670, .0003), p=(99.9, .3), e=(2.715, .002), down=(.498, .001), up=(.248, .001))
    with ProcessPoolExecutor(4) as pool:
        for n, x, s_ in pool.map(fit, FREE):
            if n == 'p': x, s_ = 4 / (3 * x), 4 * s_ / (3 * x**2)
            m, e = want[n]
            check(f'one coefficient free, {n}: {m}({e})', round(x, len(str(e)) - 2) == m and abs(s_ - e) < .6 * e and abs(x - (32 * math.pi if n == 'p' else FREE[n])) / s_ < 1.85, f'{x:.5f} +- {s_:.5f}')
    return b


def ok(w):
    """S only as a pair on an internal line of a right-handed quark, the places (1, 2) and (3, 4)"""
    return w[-1] != 'S' and all((w[i] == 'S') == (w[i + 1] == 'S') for i in range(0, len(w) - 1, 2))


def real(w, q):
    """the trace of Y_q^-1 w is real for all Hermitian Y_u, Y_d: the reversed product is a cyclic permutation of it"""
    w = [(q, -1)] + [(x, 1) for x in w]
    while len(w) > 1:                                                                        # join neighbouring powers, around the trace as well
        i = next((i for i in range(len(w)) if w[i][0] == w[(i + 1) % len(w)][0]), None)
        if i is None: break
        j = (i + 1) % len(w); p = w[i][1] + w[j][1]; w = [(w[i][0], p) if k == i else x for k, x in enumerate(w) if k != j]; w = [x for x in w if x[1]]
    r = w[::-1]; return any(r[i:] + r[:i] == w for i in range(max(1, len(w))))


def strong(b):
    print('-- the strong CP phase')
    Y = dict(u=b['at_R'][0], d=b['at_R'][1])
    inv = {k: np.linalg.inv(v) for k, v in Y.items()}
    gR, g3, K = b['g_R'][1] ** 2, b['g_R'][2] ** 2, R.K
    check('Hermitian with positive eigenvalues', max(abs(v - v.conj().T).max() for v in Y.values()) < 1e-15 and min(np.linalg.eigvalsh(v)[0] for v in Y.values()) > 0)
    p0, pp, pm = R.proj(R.s), R.proj(R.plus), R.proj(R.minus)
    turn = lambda M: sum(p @ M @ p for p in (p0, pp, pm))
    nu, nd = Y['u'] - turn(Y['u']), Y['d'] - turn(Y['d'])
    check('the parts that are not cyclic: Y_u part = -e times Y_d part', np.allclose(nu, -math.e * nd, atol=1e-12 + 1e-9 * abs(nu).max()))
    rng = np.random.default_rng(1)
    Ss = [.47 * pm, .47 * pm + .0009 * pp + .0002 * p0] + [sum(x * p for x, p in zip(rng.normal(size=3), (p0, pp, pm))) for _ in range(4)]
    def rel(q, w, S):
        m = [dict(Y, S=S)[x] for x in w]
        t = np.trace(np.linalg.multi_dot([inv[q]] + m) if len(m) > 1 else inv[q] @ m[0])
        return abs(t.imag) / (np.linalg.norm(inv[q] @ m[0]) * math.prod(np.linalg.norm(x) for x in m[1:])), abs(t.imag)
    top = lambda ws: max(max(rel(q, w, S)[0] for S in Ss) for q, w in ws)
    one = [(q, ''.join(w)) for q in 'ud' for w in itertools.product('udS', repeat=1) if ok(w)]
    three = [(q, ''.join(w)) for q in 'ud' for w in itertools.product('udS', repeat=3) if ok(w)]
    check('one and three factors: all traces are real', top(one) < 1e-10 and top(three) < 1e-10, f'{top(three):.0e}')
    two = sorted({(q, ''.join('S' if s else x for s, x in zip(m, a + a + c + c + q))) for q, a, c in itertools.product('ud', repeat=3) for m in itertools.product((0, 1), repeat=5)} & {(q, w) for q in 'ud' for w in map(''.join, itertools.product('udS', repeat=5)) if ok(w)})
    check('two Higgs bosons without a gauge boson: all traces are real', top(two) < 1e-10, f'{len(two)} products')
    five = [(q, ''.join(w)) for q in 'ud' for w in itertools.product('udS', repeat=5) if ok(w)]
    plain = [(q, w) for q, w in five if 'S' not in w]
    check('five factors: 64 products without S, 8 of them complex, up to 7.8e-6', len(plain) == 64 and sum(not real(w, q) for q, w in plain) == 8 and rd(1e6 * max(rel(q, w, Ss[0])[1] for q, w in plain), '7.8'))
    big = max(rel(q, w, Ss[0])[1] for q, w in five)
    check('with S the largest is 1.7e-5, times g_R^2/(16 pi^2)^3 1.4e-12, neutron 3e-28 e cm', rd(1e5 * big, '1.7') and rd(1e12 * big * gR * K ** 3, '1.4') and rd(1e28 * 2.4e-16 * big * gR * K ** 3, '3'), f'{big:.2e}')
    said = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'checks', 'ch14_three_loops.txt')).read(); co = [float(x) for x in re.findall(r'float64\(([\d.]+)\)', said[said.index('coefficients'):])]
    check('three loops, all 24 diagrams: coefficients 1.3, 0.8 and 0.7, neutron 2 to 4e-28 e cm', 'WRONG' not in said and [round(x, 1) for x in co] == [1.3, .8, .7] and rd(1e28 * 2.4e-16 * big * gR * K ** 3 * max(co), '4') and rd(1e28 * 2.4e-16 * big * gR * K ** 3 * min(co), '2'), f'{co} {big * gR * K ** 3 * max(co):.2e} {big * gR * K ** 3 * min(co):.2e}')
    s1 = max(rel(q, w, Ss[0])[1] for q in 'ud' for w in map(''.join, itertools.product('udS', repeat=3)) if w.count('S') == 1)
    check('one factor S: 7e-5, about 1e-9 at two loops', rd(1e5 * s1, '7') and .5e-9 < s1 * g3 * K * K < 2e-9, f'{s1:.1e} {s1 * g3 * K * K:.1e}')
    ext = rel('d', 'uudSS', Ss[0])[1]
    check('a pair that includes the external quark: about 1e-11 at two loops', .3e-11 < ext * K * K < 3e-11, f'{ext:.1e} {ext * K * K:.1e}')
    vals = {q: sorted({float(f'{rel(q, w, Ss[0])[1]:.1e}') for w in map(''.join, itertools.product('ud', repeat=5)) if not real(w, q)}) for q in 'ud'}
    check('five factors for q = d: 1.1e-7 and 7.8e-6, for q = u: 2.1e-8 and 3.1e-10', vals == dict(d=[1.1e-7, 7.8e-6], u=[3.1e-10, 2.1e-8]), str(vals))
    trud = np.trace(inv['d'] @ Y['u']).real
    check('tr(Y_d^-1 Y_u) = 106, lepton loop up to 6e-8', rd(trud, '106') and rd(1e8 * gR / 2 * K ** 2 * b['lep_R'][2] * .009 * trud, '6'))
    lep_ = b['F'] * b['lep_R']; ends_ = R.texture(*lep_, 0., e=1.); ends_[0] = ends_[0] - 5 / 9 * lep_[2] * pm; ends_ = [m - (R.s @ m @ R.s) * p0 for m in ends_]; odd = (ends_[1] - ends_[0]) / 2; im = np.trace(inv['d'] @ odd @ odd @ Y['u']).imag
    check('the square of the part that is odd in T_3R: 4.8e-6, 6e-11 with W_R at two loops for a coefficient of one; real if the product ends with the external matrix', rd(1e6 * abs(im), '4.8') and rd(1e11 * abs(im) * gR * K * K, '6') and max(abs(np.trace(inv[q] @ odd @ odd @ Y[q]).imag) for q in 'ud') < 1e-15, f'{abs(im):.2e} {abs(im) * gR * K * K:.1e}')
    dirs = np.random.default_rng(3).normal(size=(6000, 3)); dirs = np.concatenate([dirs, -dirs]) / np.linalg.norm(np.concatenate([dirs, -dirs]), axis=1)[:, None]; pau = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]); tn = np.einsum('ni,iab->nab', dirs, pau)
    check('without an exchange, W_R on the internal quark line: the odd part twice gives -1/3 in the mean over the directions, once nothing, and -1 along the condensate', abs(np.mean(tn @ pau[0] @ tn, 0)[0, 1] + 1 / 3) < .02 and np.abs(np.mean(tn @ pau[0] + pau[0] @ tn, 0)).max() < 1e-12 and np.allclose(pau[2] @ pau[0] @ pau[2], -pau[0]))
    xs, wx = np.polynomial.legendre.leggauss(60); th = (xs + 1) * math.pi / 2; wt = wx * np.sin(th) ** 2; P = np.exp(np.linspace(-9, 9, 541)); dl = 18 / 540; F_ = lambda x: 1 / (1 + x)
    def J(k_, w_): q2 = P[:, None] ** 2 + k_ * k_ + 2 * P[:, None] * k_ * np.cos(th); return -2 * np.sum((P[:, None] * k_ * np.cos(th) / q2 * w_(P[:, None] ** 2, q2)) @ wt) * dl
    ks = np.exp(np.linspace(-7, 7, 211)); num_ = lambda w_: 3 * sum(2 * x * x * (14 / 210) * F_(x * x) ** 2 * J(x, w_) for x in ks); n0, n1, n2, n3 = num_(lambda a, c: 1 + 0 * c), num_(lambda a, c: (1 - F_(a)) * (1 + 0 * c)), num_(lambda a, c: 1 - F_(c)), num_(lambda a, c: (1 - F_(a)) * (1 - F_(c)))
    check('the integral is 3 without weights, and 1.5, 1.1, 0.8 with them', abs(n0 - 3) < .02 and rd(n1, '1.5') and rd(n2, '1.1') and rd(n3, '0.8'), f'{n0:.2f} {n1:.2f} {n2:.2f} {n3:.2f}')
    ang = lambda t_, n_: abs(t_) * gR / 2 * K * K * n_; com = np.trace(inv['d'] @ (Ss[0] @ odd - odd @ Ss[0]) @ Y['u']).imag
    check('without an exchange the neutron would have 2 to 4e-27, along the condensate 3 to 6e-26', rd(1e11 * ang(im / 3, n3), '0.8') and rd(1e11 * ang(im / 3, n1), '1.5') and rd(1e27 * 2.4e-16 * ang(im / 3, n3), '2') and rd(1e27 * 2.4e-16 * ang(im / 3, n1), '4') and rd(1e5 * abs(com), '2.5') and rd(1e26 * 2.4e-16 * ang(com, n3), '3') and rd(1e26 * 2.4e-16 * ang(com, n1), '6'), f'{ang(im / 3, n3):.1e} {ang(im / 3, n1):.1e} {2.4e-16 * ang(com, n3):.1e} {2.4e-16 * ang(com, n1):.1e}')
    P_q = (np.eye(4) + sum(np.kron(t_, t_) for t_ in pau.astype(complex))) / 2; far = 0
    for t_ in np.linspace(0, 6, 25):
        a_ = (1 - np.exp(1j * t_)) / 2; U_ = np.eye(4) - a_ * (np.eye(4) - P_q); far = max(far, abs(abs(a_) ** 2 - a_.real))
        for n_ in dirs[:5]: up_ = np.linalg.eigh(np.tensordot(n_, pau, 1))[1][:, 1]; stay = np.einsum('i,aibj,j->ab', up_.conj(), U_.reshape(2, 2, 2, 2), up_); far = max(far, np.abs([np.trace(stay @ x_) / 2 - a_ / 2 * m_ for x_, m_ in zip(pau, n_)]).max())
    check('the direction of a vacuum spin enters only with the amplitude of the exchange', far < 1e-12, f'{far:.0e}')
    both_t = [np.trace(inv['d'] @ m_ @ Y['u']).imag for m_ in (Y['u'] @ Y['d'], Ss[1] @ Ss[1])]; check('W_R on the internal quark line: Y_u Y_d Y_u and S^2 Y_u have real traces', max(map(abs, both_t)) < 1e-11, str(both_t))
    print('-- corrections at M_WR that are absent')
    d = 4 / 3 * g3 * K
    yb = np.linalg.eigvalsh(Y['d'])[-1]
    cor = lambda c: -d * (Y['d'] - .47 * pm) * (1 - 6 * math.log(c))
    rat = [np.linalg.eigvalsh(Y['d'] + cor(c))[-1] / yb - 1 for c in (1, 2, .5)]
    check('gluon loop with a single S: +21%, -67%, +109% of y_b = 0.0073', rd(1e4 * yb, '73') and [round(100 * x) for x in rat] == [21, -67, 109], str(np.round(rat, 3)))
    I = lambda f: quad(lambda l: f(math.exp(l)), math.log(1e-6), 0, limit=300)[0] + quad(lambda l: f(math.exp(l)), 0, 60, limit=300)[0]
    check('its constant is 3 in place of 4 for a constant coupling', abs(3 * I(lambda x: 1 / (1 + x)) + 3 * math.log(1e-6) + 3 - 3) < 1e-4)
    check('natural size of the correction by W_R: 1.0e-3, 14% of y_b', rd(1e3 * gR * b['yt_R'] * K, '1.0') and round(100 * gR * b['yt_R'] * K / yb) == 14, f"{gR * b['yt_R'] * K:.2e}")


def moved():
    print('-- broken bonds, and the coupling matrix above M_WR (both were in chapter 11)')
    k0, size = 12, 61
    gen = np.zeros((size, size))                                   # rates out of k: a bond forms with 1, one of k breaks with k/k0
    for k in range(size - 1):
        gen[k + 1, k] += 1; gen[k, k] -= 1; gen[k, k + 1] += (k + 1) / k0; gen[k + 1, k + 1] -= (k + 1) / k0
    p = np.array([math.exp(k * math.log(k0) - math.lgamma(k + 1)) for k in range(size)])
    check('k0^k/k! is stationary for the two rates', np.abs(gen @ p).max() < 1e-9 * p.max())
    sym = gen / np.sqrt(p)[:, None] * np.sqrt(p)[None, :]
    check('in terms of the roots of the probabilities the generator is symmetric, with the geometric mean of the two rates', np.allclose(sym, sym.T) and all(abs(sym[k, k - 1] - math.sqrt(k / k0)) < 1e-12 for k in range(1, size)))
    check('at k = e k0 this is sqrt(e), and e for the two chiralities', abs(math.sqrt(math.e * k0 / k0) ** 2 - math.e) < 1e-12)
    Pi = [np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]]) for a in (math.pi, math.pi / 3, -math.pi / 3)]
    om = np.array([1, 0, 0, 1]) / math.sqrt(2); lep = np.outer(om, om); col = np.eye(4) - lep
    mean = lambda m: (om @ m @ om) * lep + np.trace(col @ m) / 3 * col
    check('the projector on the colors is 3/4 (1 - kappa) and a quarter of the sum of 1 - <P>', np.allclose(col, .75 * (np.eye(4) - lep + col / 3)) and np.allclose(col, sum(np.eye(4) - mean(np.kron(x, x)) for x in Pi) / 4))
    f0, fx, fy = np.ones(3) / math.sqrt(3), np.array([1, -1, 0]) / math.sqrt(2), np.array([1, 1, -2]) / math.sqrt(6)
    pr = lambda v: np.outer(v, v.conj())
    fp, fm, kap = (fx + 1j * fy) / math.sqrt(2), (fx - 1j * fy) / math.sqrt(2), -1 / 3
    U1 = (np.eye(3) - pr(f0) - 1j * kap * (pr(fy) - pr(fx))) / math.sqrt(2)
    N = {q: U1 @ pr((fx + w * fy) / math.sqrt(2)) @ U1.conj().T for q, w in (('d', -1), ('u', 1))}
    mix, link = np.outer(fx, f0) + np.outer(f0, fx), .25 * (1 + kap) * .25 * (1 - kap ** 2) * math.sqrt(2 / 3) / (4 * math.sqrt(math.pi))
    Yd = 5 / 9 * 1.416 * pr(fm) + .5 * math.e ** 2 * 3.96e-4 * pr(f0) + N['d'] / 6 + link * mix
    Yu = 60.5 * pr(fm) + .25 * math.e ** 2 * 3.96e-4 * pr(f0) + math.e * (N['u'] / 6 - link * mix)
    C = np.roll(np.eye(3), 1, axis=0); cyc = lambda m: sum(np.linalg.matrix_power(C, n) @ m @ np.linalg.matrix_power(C.T, n) for n in range(3)) / 3
    check('the parts of Y_u and Y_d that are not cyclic are proportional, with the factor -e', np.allclose(Yu - cyc(Yu), -math.e * (Yd - cyc(Yd))))
    check('the mean of the second terms of both types is a multiple of the unit matrix of the doublet, so S is cyclic', np.allclose((N['d'] + N['u']) / 2, (1 + kap ** 2) / 4 * (np.eye(3) - pr(f0))))
    rng, worst = np.random.default_rng(14), 0
    for _ in range(100):
        c3 = rng.uniform(0, 1, 3); S2 = c3[0] * pr(f0) + c3[1] * pr(fp) + c3[2] * pr(fm)
        for a, b in ((Yd, Yu), (Yu, Yd)):
            t = np.trace(np.linalg.inv(a) @ S2 @ b); worst = max(worst, abs(t.imag) / abs(t))
    check('tr Y_q^-1 S^2 Y_q\' is real for 100 random cyclic S', worst < 1e-9, f'{worst:.0e}')
    print('-- the idea')
    check('y_b/y_tau: 5/9 = 0.556, at M_Z 1.645, measured 1.640', abs(5 / 9 - .556) < 5e-4 and abs(1.6348e-2 / 9.938e-3 - 1.645) < 5e-4 and abs(1.630e-2 / 9.938e-3 - 1.640) < 5e-4)
    check('half an exchange rotates by 90 degrees for kappa = 1 and by 36.9 degrees for 1/3', abs(math.degrees(2 * math.atan(1)) - 90) < 1e-9 and abs(math.degrees(2 * math.atan(1 / 3)) - 36.9) < .05)


def labels():
    print('-- numbers of theorems and propositions in other chapters')
    import os
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    for name, num, folder, label in re.findall(r'\\newcommand\{\\(\w+)\}\{(\d+)\}\s*% (\w+) ((?:th|prop):\w+)', open(os.path.join(here, 'chapter.tex')).read()):
        n, got = dict(theorem=0, proposition=0), None
        for m in re.finditer(r'\\begin\{(theorem|proposition)\}\s*(?:\\label\{([^}]*)\})?', open(os.path.join(here, '..', folder, 'chapter.tex')).read()):
            n[m.group(1)] += 1
            if m.group(2) == label:
                got = n[m.group(1)]
        check(f'{folder} {label} is number {num}', got == int(num))
    thirteen = open(os.path.join(here, '..', '13_leptons', 'chapter.tex')).read()
    tabs = re.findall(r'\\begin\{table\*?\}.*?\\label\{(tab:\w+)\}', thirteen, re.S)
    num = re.search(r'\\newcommand\{\\thirteenWhich\}\{(\w+)\}', open(os.path.join(here, 'chapter.tex')).read()).group(1)
    check(f'the table on the five masses in chapter 13 is Table {num}', ['I', 'II', 'III', 'IV', 'V', 'VI'][tabs.index('tab:which')] == num)


def bonds():
    """Secs. III F and III H: spins taken out of a condensate of N equal blocks, the exchange that opens a singlet, and the factor 1/2 of the third term"""
    print('-- bonds')
    om = np.eye(2).ravel() / math.sqrt(2); one = np.eye(2)
    pis = [np.array([[math.cos(t), math.sin(t)], [math.sin(t), -math.cos(t)]]) for t in 2 * np.pi * np.arange(3) / 3]
    check('Pi x 1 and 1 x Pi take Omega into the same state, orthogonal to it', all(np.allclose(np.kron(p, one) @ om, np.kron(one, p) @ om) and abs(om @ np.kron(p, one) @ om) < 1e-12 for p in pis))
    def swap(v, n, b, sp):                                           # internal doublet of the species sp of the site (first) and of the block b
        ax = list(range(2 * n + 2)); i, j = sp, 2 + 2 * b + sp; ax[i], ax[j] = j, i
        return v.reshape([2] * (2 * n + 2)).transpose(ax).ravel()
    def weight(v, n, k):                                             # squared norm of the part with k blocks that are not in Omega
        out = 0; P = np.outer(om, om)
        for c in itertools.product((0, 1), repeat=n):
            if sum(c) == k:
                x = v.reshape([4] * (n + 1))
                for b, q in enumerate(c): x = np.moveaxis(np.tensordot(np.eye(4) - P if q else P, x, axes=(1, b + 1)), 0, b + 1)
                out += float((x ** 2).sum())
        return out
    colors = np.linalg.svd(np.eye(4) - np.outer(om, om))[0][:, :3].T; one_, same = [], True
    for site in colors:
        for n in (1, 2, 3, 4):
            v = site
            for _ in range(n): v = np.kron(v, om)
            a, b = (weight(sum(swap(v, n, q, sp) for q in range(n)), n, 1) for sp in (0, 1)); one_.append(a / n); same &= np.isclose(a, b)
    check('the squared amplitude with which a spin is taken out of one of N equal blocks is proportional to N', np.allclose(one_, one_[0]), f'{one_[0]:.3f} N')
    check('and it is the same for the two species and for the three colors', same)
    # an outside spin o and two spins 1, 2 in a singlet
    S = [np.array([[0, 1], [1, 0]]) / 2, np.array([[0, -1j], [1j, 0]]) / 2, np.diag([.5, -.5])]
    put = lambda k, m: np.kron(np.kron(m if k == 0 else one, m if k == 1 else one), m if k == 2 else one)
    P = lambda i, j: np.eye(8) / 2 + 2 * sum(put(i, m) @ put(j, m) for m in S)
    st = np.kron(np.array([1, 0]), np.array([0, 1, -1, 0]) / math.sqrt(2)); X = (P(0, 1) - P(0, 2)) / math.sqrt(3)
    check('exchange with a singlet: the even part does nothing, the odd part gives a triplet, and (P_o1 - P_o2)/sqrt3 keeps the norm', np.allclose((P(0, 1) + P(0, 2)) @ st, st) and np.allclose(P(1, 2) @ (X @ st), X @ st) and np.isclose(np.linalg.norm(X @ st), 1))
    # the third term: C_j on |s> and the electron as the unit
    amp = np.array([1, 1, 1, -3]) / math.sqrt(12); C = []
    for j in range(3):
        p = np.eye(4); p[[j, 3]] = p[[3, j]]; C.append((np.eye(4) - p) / 2)
    tot = sum(C) @ amp; c = 1 / (amp @ tot)
    check('the sum over the three partners is 2 on |s>, and the electron as the unit gives the factor 1/2', np.allclose(tot, 2 * amp) and np.isclose(c, .5))
    wd = c * c * sum(amp @ x @ x @ amp for x in C); wu = c * c * sum(amp @ (np.eye(4) - x) @ (np.eye(4) - x) @ amp for x in C)
    check('weights 1/2 and 1/4 of the down and the up quark', np.isclose(wd, .5) and np.isclose(wu, .25))
    l, ye = .00427, 3.96e-4; y = [.5 * math.e ** k * ye - 27 * l * l for k in (1, 2)]
    check('with one broken bond for a pair the down quark would be 20 times lighter at lowest order', 15 < y[1] / y[0] < 25, f'{y[1] / y[0]:.0f}')


def vacuum_states():
    """Sec. VII: gauge transformations with a winding number, the own spin of a quark, exchanges and the number of spins in each internal state"""
    print('-- the state under gauge transformations, and exchanges with the condensate')
    rng = np.random.default_rng(2); ok1 = True
    for n in (2, 3, 4):
        om = np.eye(n).ravel() / math.sqrt(n)
        for _ in range(20):
            q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))); u = q * (np.diag(r) / abs(np.diag(r))); ok1 &= np.allclose(np.kron(u, u.conj()) @ om, om)
    check('U x U* leaves a maximally entangled state as it is, without a phase', ok1)
    s = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]; om = np.eye(2).ravel() / math.sqrt(2); amp, n, wind = 1, 8, 0
    for a, b, c in itertools.product(range(n), range(n), range(2 * n)):              # U(x) = x on a three-sphere: winding number 1
        x, t, f = math.pi * (a + .5) / n, math.pi * (b + .5) / n, math.pi * (c + .5) / n
        v = (math.cos(x), math.sin(x) * math.sin(t) * math.cos(f), math.sin(x) * math.sin(t) * math.sin(f), math.sin(x) * math.cos(t)); u = v[0] * np.eye(2) + 1j * sum(v[i + 1] * s[i] for i in range(3))
        amp *= om @ np.kron(u, u.conj()) @ om; wind += math.sin(x) ** 2 * math.sin(t) * (math.pi / n) ** 3 / (2 * math.pi ** 2)
    check('a transformation with winding number 1: the amplitude is 1 over all places', abs(amp - 1) < 1e-10 and abs(wind - 1) < .02, f'{amp.real:.6f}, winding {wind:.2f}')
    # internal states: quartet (lepton = 0, colors 1 to 3) x doublet (up = 0, down = 1); condensed (0, 0)
    e = lambda q, d: np.eye(8)[2 * q + d]
    check('the own spin of an upper and of a lower quark is orthogonal to a condensed one, that of a neutrino is not', all(abs(e(q, d) @ e(0, 0)) < 1e-15 for q in (1, 2, 3) for d in (0, 1)) and e(0, 0) @ e(0, 0) == 1)
    down = np.zeros((8, 8)); [down.__iadd__(np.outer(e(q, 1), e(q, 1))) for q in range(4)]; N = np.kron(down, np.eye(8)) + np.kron(np.eye(8), down); P = np.eye(64).reshape(8, 8, 8, 8).transpose(1, 0, 2, 3).reshape(64, 64)
    check('an exchange conserves the number of spins with T_3R = -1/2', np.allclose(P @ N, N @ P))
    k2 = np.geomspace(2, 50, 9); F = 1 / (k2 + 1)
    check('the sum over the scatterings by the condensate is [1 - F]/k^2 = 1/(k^2 + M^2)', np.allclose((1 - F) / k2, 1 / (k2 + 1)) and np.allclose(sum((-1.) ** n / k2 ** (n + 1) for n in range(80)), 1 / (k2 + 1)))
    check('the limit of the neutron would be reached for a coefficient of 50', 45 < 1.8e-26 / 2.4e-16 / 1.4e-12 < 55, f'{1.8e-26 / 2.4e-16 / 1.4e-12:.0f}')


def other_exchanges():
    print('-- other possibilities for the exchange in the second term')
    keep = R.texture; got = {}
    for name, kd, ku, eu in (('both', -1 / 3, -1 / 3, 1), ('independent', 1, 1, 1), ('site', 0, 0, 1), ('opposite', -1 / 3, 1 / 3, 1), ('opposite, one end', -1 / 3, 1 / 3, -1)):
        def texture(ye, ym, ytau, ht, k=-1 / 3, kd=kd, ku=ku, eu=eu):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; out = []
            for end, kk, heavy, tie, light in ((-1, kd, (1 + k * k) / 2 * ytau, 1, .5 * math.e**2 * R.BARE * ye), (eu, ku, ht, math.e, .25 * math.e**2 * R.BARE * ye)):
                r = (R.c + end * R.o) / math.sqrt(2); p = (r - 1j * kk * (R.P @ r)) * math.sqrt((1 + k * k) / (1 + kk * kk) / 2)      # the site gives (1 + k^2)/2 in every case
                m = (1 + k) / 4 * R.proj(p); m = m - math.sqrt(2 / 3) / (4 * math.sqrt(math.pi)) * (R.o @ m @ R.c).real * (R.proj(R.c, R.s) + R.proj(R.s, R.c))
                out.append(heavy * R.proj(R.minus) + tie * unit * m + light * R.proj(R.s))
            return out
        R.texture = texture
        try: got[name] = R.solve()
        finally: R.texture = keep
    a, i, s, o, p = got.values()
    check('one exchange for the site and the family: the result of the chapter', rd(chi2(a), '13.1') and rd(a['Vus'], '0.2250'))
    check('independent exchanges: V_cb = 0 and no mass of the charm quark from the second term', i['Vcb'] < 1e-6 and i['cs'] < .01, f"{i['Vcb']:.1e} {i['cs']:.1e}")
    check('exchange at the site alone: |V_us| = 0.169, m_b/m_s = 20.9', rd(s['Vus'], '0.169') and rd(s['bs'], '20.9'))
    check('opposite signs for the two types: |V_us| = 0.339, with one end 0.145', rd(o['Vus'], '0.339') and rd(p['Vus'], '0.145'))
    check('chi^2 of all four is above 10^4', min(np.nan_to_num(chi2(x), nan=np.inf) for x in (i, s, o, p)) > 1e4, ' '.join(f'{chi2(x):.0f}' for x in (i, s, o, p)))

    def texture(ye, ym, ytau, ht, k=-1 / 3):
        unit = 2 / 3 * (ye + ym + ytau) * R.BARE; out = []
        for end, heavy, tie, light in ((-1, (1 + k * k) / 2 * ytau, 1, .5 * math.e**2 * R.BARE * ye), (1, ht, math.e, .25 * math.e**2 * R.BARE * ye)):
            U = lambda x: (x - 1j * k * (R.P @ x)) / math.sqrt(2)
            m = (1 + k) / 4 * (R.proj(U((R.c + end * R.o) / math.sqrt(2))) + R.proj(U((R.c - end * R.o) / math.sqrt(2))) / 9); m = m - math.sqrt(2 / 3) / (4 * math.sqrt(math.pi)) * (R.o @ m @ R.c).real * (R.proj(R.c, R.s) + R.proj(R.s, R.c))
            out.append(heavy * R.proj(R.minus) + tie * unit * m + light * R.proj(R.s))
        return out
    R.texture = texture
    try: x = chi2(R.solve())
    finally: R.texture = keep
    check('without a singlet of the spins 1 and 2: chi^2 = 5e4', rd(x / 1e4, '5'), f'{x:.0f}')


def every_pattern():
    print('-- every pattern of singlets and triplets with every exchange')
    base = R.solve(); keep = R.texture; k = -1 / 3; u0, d0 = base['at_R']; ye, ym, yt = base['F'] * base['lep_R']; unit = 2 / 3 * (ye + ym + yt) * R.BARE
    rf = [np.eye(2)] + [np.array([[-math.cos(x), math.sin(x)], [math.sin(x), math.cos(x)]]) for x in (0, 2 * math.pi / 3, 4 * math.pi / 3)]; om = np.eye(2).reshape(4) / math.sqrt(2); q3 = np.eye(4) - np.outer(om, om)
    code = np.array([v for v in itertools.product((0, 1, 2), repeat=8) if any(v) and next(x for x in v if x) == 1]); val = np.array([0, 1, -1])[code]; V = (val / np.linalg.norm(val, axis=1)[:, None]).reshape(-1, 2, 4) + 0j; n = len(V)
    mean = lambda W: np.einsum('nai,ij,nbj->nab', W, q3, W.conj()) / 3
    ex = [(f, s, t, g) for f in range(4) for s in range(4) for t in range(4) if f + s + t for g in (1, -1)]; M, tag = [mean(V)], [None]
    for f, s, t, g in ex:
        c = np.kron(rf[s], rf[t]); M.append(mean((V - 1j * g * np.einsum('ab,nbj,ij->nai', rf[f], V, c)) / math.sqrt(2))); tag.append((f, s, t, 1))
        A = (np.eye(2) - 1j * g * (np.trace(c) - om @ c @ om) / 3 * rf[f]) / math.sqrt(2); M.append(A @ M[0] @ A.conj().T); tag.append((f, s, t, 2))
    M = np.concatenate(M); check('3280 patterns, 126 exchanges, 829840 combinations', (n, len(ex), len(M)) == (3280, 126, 829840))
    co = np.stack([R.c, R.o], 1); cs = R.proj(R.c, R.s) + R.proj(R.s, R.c); three = lambda m: np.einsum('ia,...ab,jb->...ij', co, m, co) - math.sqrt(2 / 3) / (4 * math.sqrt(math.pi)) * m[..., 1, 0].real[..., None, None] * cs
    low = lambda m: (1 + k * k) / 2 * yt * R.proj(R.minus) + unit * three(m) + .5 * math.e**2 * R.BARE * ye * R.proj(R.s)
    wide = np.linalg.eigvalsh(low(M)); ref = np.linalg.eigvalsh(d0); near = np.where((wide[:, 0] > 0) & (abs(wide[:, 2] / wide[:, 1] / (ref[2] / ref[1]) - 1) < .2))[0]
    base3 = 3 ** np.arange(7, -1, -1); where = np.full(3**8, -1); where[code @ base3] = np.arange(n); neg = np.array([0, 2, 1]); pairs = []
    for flip in itertools.product((0, 1), repeat=3):
        for sign in itertools.product((0, 1), repeat=3):
            a = code[near % n].reshape(-1, 2, 2, 2).copy()
            for x in range(3):
                i = [slice(None)] * 4; i[x + 1] = 1
                if sign[x]: a[tuple(i)] = neg[a[tuple(i)]]
                if flip[x]: a = np.flip(a, x + 1).copy()
            a = a.reshape(-1, 8); lead = a[np.arange(len(a)), np.argmax(a > 0, 1)]; a = np.where((lead == 2)[:, None], neg[a], a); mate = near // n * n + where[a @ base3]
            pairs.append(np.stack([near, mate], 1))
    ij = np.concatenate(pairs); flat = lambda z: np.stack([z[:, 0, 0].real, z[:, 1, 1].real, z[:, 0, 1].real, z[:, 0, 1].imag], 1)
    ij = ij[np.unique(np.round(np.concatenate([flat(M[ij[:, 0]]), flat(M[ij[:, 1]])], 1), 8) + 0., axis=0, return_index=True)[1]]; rest = math.e * unit * three(M[ij[:, 1]]) + .25 * math.e**2 * R.BARE * ye * R.proj(R.s); top = np.linalg.eigvalsh(u0)[-1]; h = np.full(len(ij), top)
    for _ in range(9): h += top - np.linalg.eigvalsh(h[:, None, None] * R.proj(R.minus) + rest)[:, -1]
    def reads(U, D):                                                       # the twelve quantities from the matrices at the start
        (a, u), (b, d) = np.linalg.eigh(U), np.linalg.eigh(D); V = np.einsum('...ji,...jk->...ik', u.conj(), d); ang = lambda p, q, r, t: np.abs(np.degrees(np.angle(-p * q.conj() / (r * t.conj())))); v = lambda x, y: V[..., x, y]
        return dict(y_b=b[..., 2], y_c=a[..., 1], cs=a[..., 1] / b[..., 1], bs=b[..., 2] / b[..., 1], sl=2 * b[..., 1] / (a[..., 0] + b[..., 0]), ud=a[..., 0] / b[..., 0], Vus=abs(v(0, 1)), Vcb=abs(v(1, 2)), Vub=abs(v(0, 2)),
                    gamma=ang(v(0, 0), v(0, 2), v(1, 0), v(1, 2)), beta=ang(v(1, 0), v(1, 2), v(2, 0), v(2, 2)), alpha=ang(v(2, 0), v(2, 2), v(0, 0), v(0, 2)))
    with np.errstate(all='ignore'): first, every = reads(u0, d0), reads(h[:, None, None] * R.proj(R.minus) + rest, low(M[ij[:, 0]]))       # what the running does to each is taken from the chapter's matrices, half a percent added for that
    rank = sum((every[a] * base[a] / first[a] - m) ** 2 / (e * e + (5e-3 * m) ** 2) for a, (m, e) in DATA.items()); rank = np.where(np.isfinite(rank), rank, np.inf)
    def full(i, j):
        def texture(ye, ym, ytau, ht, k=-1 / 3):
            z = 2 / 3 * (ye + ym + ytau) * R.BARE; return [(1 + k * k) / 2 * ytau * R.proj(R.minus) + z * three(M[i]) + .5 * math.e**2 * R.BARE * ye * R.proj(R.s), ht * R.proj(R.minus) + math.e * z * three(M[j]) + .25 * math.e**2 * R.BARE * ye * R.proj(R.s)]
        R.texture = texture
        try: return chi2(R.solve())
        except Exception: return math.inf
        finally: R.texture = keep
    def ranked(i, j):                                                      # the same reading for any pairs of matrices
        up = math.e * unit * three(j) + .25 * math.e**2 * R.BARE * ye * R.proj(R.s); g = np.full(len(up), top)
        for _ in range(9): g += top - np.linalg.eigvalsh(g[:, None, None] * R.proj(R.minus) + up)[:, -1]
        with np.errstate(all='ignore'): v = reads(g[:, None, None] * R.proj(R.minus) + up, low(i))
        v = sum((v[a] * base[a] / first[a] - m) ** 2 / (e * e + (5e-3 * m) ** 2) for a, (m, e) in DATA.items()); return np.where(np.isfinite(v), v, np.inf)
    found = []; split_u = np.linalg.eigvalsh(math.e * unit * three(M) + .25 * math.e**2 * R.BARE * ye * R.proj(R.s) + top * R.proj(R.minus))[:, 1]; want = base['cs'] / first['cs']
    for r in range(len(M) // n):
        block = slice(r * n, (r + 1) * n); idx = r * n + np.unique(np.round(flat(M[block]), 8) + 0., axis=0, return_index=True)[1]; low_i = idx[(wide[idx, 0] > 0) & (abs(wide[idx, 2] / wide[idx, 1] / (ref[2] / ref[1]) - 1) < .2)]
        for i in low_i:
            j = idx[abs(split_u[idx] / wide[i, 1] * want / DATA['cs'][0] - 1) < .2]
            if len(j): x = ranked(np.broadcast_to(M[i], (len(j), 2, 2)), M[j]); found += [(float(a), int(i), int(b)) for a, b in zip(x, j) if a < 3000]
    found.sort(); seen, first_few = set(), []
    for x, i, j in found:
        key = tuple(np.round(np.r_[flat(M[[i]])[0], flat(M[[j]])[0]], 6))
        if key not in seen: seen.add(key); first_few.append((i, j))
        if len(first_few) == 12: break
    good = ij[np.argsort(rank)[:60]]
    x = sorted(full(i, j) for i, j in good); check('one rule for both types: 13.1 twice, then 3900', rd(x[0], '13.1') and rd(x[1], '13.1') and rd(x[2] / 1e3, '3.9'), ' '.join(f'{v:.0f}' for v in x[:4]) + f' of {len(ij)} pairs')
    x = sorted(full(i, j) for i, j in first_few); check('the same exchange with any two patterns: 13.1 twice, then above 1500', rd(x[0], '13.1') and rd(x[1], '13.1') and x[2] > 1500, ' '.join(f'{v:.0f}' for v in x[:5]))
    z = (1 + k * k) / 2 * yt * R.proj(R.minus) + unit * np.einsum('ia,nab,jb->nij', co, M, co); sq = np.einsum('nij,nji->n', z, z).real; r = np.array([1, -1]) / math.sqrt(2); p = (np.eye(2) - 1j * k * rf[1]) @ r / math.sqrt(2); hit = near[np.abs(M[near] - np.outer(p, p.conj()) / 6).max((1, 2)) < 1e-9]
    check('many of them have a larger sum of the squares of the masses', (sq > sq[hit[0]] + 1e-12).mean() > .5, f'{(sq > sq[hit[0]] + 1e-12).mean():.2f} of all')
    amp = lambda W: np.einsum('na,nb->nab', np.einsum('nai,i->na', W, om), np.einsum('nai,i->na', W, om).conj()); lep = [amp(V)]
    for f, s_, t, g in ex:
        c = np.kron(rf[s_], rf[t]); lep.append(amp((V - 1j * g * np.einsum('ab,nbj,ij->nai', rf[f], V, c)) / math.sqrt(2))); A = (np.eye(2) - 1j * g * (om @ c @ om) * rf[f]) / math.sqrt(2); lep.append(A @ lep[0] @ A.conj().T)
    lep = np.concatenate(lep); co_minus = co.T @ R.proj(R.minus) @ co; plus = np.where(np.abs(lep - (np.eye(2) - co_minus) / 2).max((1, 2)) < 1e-9)[0]; joint = np.array([i for i in plus if tag[i // n] is not None and tag[i // n][3] == 2 and min(tag[i // n][:3]) > 0])
    kinds = lambda i: len(np.unique(np.round(flat(M[i]), 7) + 0., axis=0)); check('with the muon as the limit of a lepton: 10 matrices, 5 with the joint exchange as a separate step, the largest sum is that of the text', (kinds(plus), kinds(joint)) == (10, 5) and set(hit) & set(joint) != set() and sq[joint].max() < sq[hit[0]] + 1e-9, f'{len(plus)} combinations')
    own = np.einsum('nai,i->na', V, om); own = (own * own).sum(1); col = np.einsum('naa->n', mean(V)); check('a pattern with the probability L in Omega leaves (1 - L)/3 to a quark: (f - 1/2)/3 with a factor f before it', np.allclose(col, (1 - own) / 3))
    check('in all of them the exchange acts on the family and both species, as a separate step', len(hit) == 60 and {tag[i // n] for i in hit} == {(1, j, j, 2) for j in (1, 2, 3)}, f'{len(hit)} combinations')


def together():
    print('-- the exchange on the site and on the family: together or separately')
    rd_ = rd; r2 = math.sqrt(2); one = np.eye(2); r0 = np.diag([-1., 1.]); em = np.array([[1, 1j], [-1j, 1]]) / 2; k = -1 / 3; sq = lambda m: np.trace(m @ m).real; el = lambda m: np.trace(em @ m).real
    got = []
    for s in itertools.product((0, 1), repeat=4):
        for both in (-1, -1j) if s[3] else (-1,):
            c = np.array([1, -1j, -1j, both]) * s; u = [c @ [1, x, y, x * y] for x in (1, -1) for y in (1, -1)]
            if sum(s) and np.allclose(np.abs(u)**2, sum(s)) and 2 * (s[1] + s[3]) == sum(s) == 2 * (s[2] + s[3]): got.append((s, both))
    check('two operators exchange both with probability 1/2', got == [((1, 0, 0, 1), -1j), ((1, 1, 1, 1), -1)], str([g[0] for g in got]))
    way = next(w for w in (1, -1) if np.allclose(em @ (one - 1j * w * r0) @ np.array([1, 1]), 0))                                                # the direction in which a lepton obtains the muon
    U = dict(V=(one - 1j * way * r0) * (1 - 1j * way * k) / 2, W=(one - 1j * way * k * r0) / r2); end = dict(d=np.array([1, 1]) / r2, u=np.array([1, -1]) / r2); term = lambda h, q: np.outer(U[h] @ end[q], (U[h] @ end[q]).conj()) / 6
    check('above M_WR: the mean over the two members is 5/108 for both operators', all(np.allclose((term(h, 'd') + term(h, 'u')) / 2, 5 / 108 * one) for h in U))
    turn = np.array([[-.5, -math.sqrt(3) / 2], [math.sqrt(3) / 2, -.5]]); kept = lambda m: np.allclose(turn @ m @ turn.T, m)
    check('V: both matrices are invariant under the cyclic permutations, and the term of the charm quark is on the state of the top quark', kept(term('V', 'd')) and kept(term('V', 'u')) and abs(el(term('V', 'u')) - 5 / 54) < 1e-12 and not kept(term('W', 'd')) and not kept(term('W', 'u')))
    check('W: the part 4/54 of the strange quark and 1/54 of the charm quark are on the state of the top quark', abs(el(term('W', 'd')) - 4 / 54) < 1e-12 and abs(el(term('W', 'u')) - 1 / 54) < 1e-12)
    b = R.solve(); unit = 1.5 / sum(b['lep_R']); bq = 5 / 9 * unit * b['lep_R'][2]; top = np.linalg.eigvalsh(b['at_R'][0])[-1] / (sum(b['F'] * b['lep_R']) / 1.5)
    f = {h: sq(bq * em + term(h, 'd')) for h in U}; check('sums of the squares 0.628 and 0.744', rd_(f['V'], '0.628') and rd_(f['W'], '0.744'), f"{f['V']:.4f} {f['W']:.4f}")
    def whole(h, lower): low, up = bq * em + term(h, 'd'), math.e * term(h, 'u'); return sq((top - el(up) - lower * el(term(h, 'd'))) * em + up) + sq(low)
    free, paid = (whole('W', x) - whole('V', x) for x in (0, 1)); check('W is favored if the strange quark takes nothing from the top quark, V if it does, by about 75 times as much', free > 0 and paid < 0 and 70 < -paid / (f['W'] - f['V']) < 80, f"{free:.2f} {paid:.2f}, {-paid / (f['W'] - f['V']):.0f}")
    size = 5 / 108; y1 = .47 / .525 * top; first = 5 / 9 * unit * b['lep_R'][1]; S = lambda m: 2 * sq((y1 + bq) * em + m); check('above M_WR the second route of the second state has the lower energy with the top quark included', S(size * one) - S(first * (one - em)) > 5, f'{S(size * one) - S(first * (one - em)):.1f}')
    cyc = [np.linalg.matrix_power(turn, j) for j in range(3)]; at = lambda m, x: [t @ (m @ x) / np.linalg.norm(m @ x) for t in cyc]; share = lambda m, x: abs(np.vdot(*at(m, x)[:2])) ** 2; full_ = (one - 1j * way * r0) / r2; sb = 2 * abs(k) / (1 + k * k)
    check('the position is recorded only for a quark and only with W, where two states have 0.52 in common', all(abs(share(U['W'], end[q]) - .52) < 1e-9 and abs(share(U['V'], end[q]) - 1) < 1e-9 and abs(share(full_, end[q]) - 1) < 1e-9 for q in end) and abs((1 - (1 - sb * sb) / 2 + sb * sb) / 2 - .52) < 1e-9)
    Qs = [t @ np.diag([1., 0]) @ t.T for t in cyc]; check('without a record the three positions give the operator of the first route times (1 + k)/2, 1/3 for a quark and 1 for a lepton', all(np.allclose((1 + x) / 4 * sum(Qs), (1 + x) / 2 * sum(Qs) / 2) for x in (k, 1)) and np.allclose(sum(Qs) / 2, .75 * one) and abs((1 + k) / 2 - 1 / 3) < 1e-12)
    phases = np.exp(2j * np.pi * np.arange(24) / 24); eig = np.array([[1, x, y, x * y] for x in (1, -1) for y in (1, -1)]).T; every = np.array([[1, *a] for a in itertools.product(phases, repeat=3)]) / 2; every = every[np.all(abs(abs(every @ eig) - 1) < 1e-9, axis=1)]
    on = lambda a, x: np.diag([a @ [1, y, x, y * x] for y in (-1, 1)]); lept = [a for a in every if abs((em @ on(a, 1) @ end['d'])).max() < 1e-9]; other = [on(a, k) for a in lept if share(on(a, k), end['d']) < .99]
    def mixed(m):
        Nd, Nu = (np.outer(m @ end[q], (m @ end[q]).conj()) / 6 for q in 'du'); co = np.stack([R.c, R.o], 1); cs = R.proj(R.c, R.s) + R.proj(R.s, R.c); keep = R.texture; ln = (1 - k * k) / 24 * math.sqrt(2 / 3) / (4 * math.sqrt(math.pi))
        def tex(ye, ym, ytau, ht, k=-1 / 3): z = 2 / 3 * (ye + ym + ytau) * R.BARE; return [(1 + k * k) / 2 * ytau * R.proj(R.minus) + z * (co @ Nd @ co.T - ln * cs) + .5 * math.e**2 * R.BARE * ye * R.proj(R.s), ht * R.proj(R.minus) + math.e * z * (co @ Nu @ co.T + ln * cs) + .25 * math.e**2 * R.BARE * ye * R.proj(R.s)]
        R.texture = tex
        try: return R.solve()
        finally: R.texture = keep
    seen = [mixed(m) for m in other]; check('other forms that leave a record: two with either sign, m_b/m_s 54.0 and 54.3, V_cb 0.038 and no CP violation', len(other) == 2 and sorted(f"{o['bs']:.1f}" for o in seen) == ['54.0', '54.3'] and all(abs(o['Vcb'] - .038) < 1e-3 and abs(o['J']) < 1e-9 for o in seen), str([(round(o['bs'], 2), round(o['Vcb'], 4)) for o in seen]))
    rng = np.random.default_rng(5); top_ = 0
    for _ in range(4000):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); Z = (Z - np.trace(Z) / 2 * one); Z = Z * math.sqrt(2 / np.trace(Z.conj().T @ Z).real) * rng.random() ** .2; need = Z.conj().T @ Z; g = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); g = g @ g.conj().T
        w = np.linalg.eigvalsh(.75 * (.75 * one + (need + g * max(0, 2 - np.trace(need).real) / np.trace(g).real) / 4 - math.sqrt(3) / 4 * (Z + Z.conj().T))); top_ = max(top_, w[1] / w[0])
    check('two masses from the first route have at most the ratio (2 + sqrt 3)^2 = 13.9; tau and muon 17, bottom and strange about 50 at M_3', 12 < top_ < (2 + math.sqrt(3)) ** 2 + 1e-9 and rd_((2 + math.sqrt(3)) ** 2, '13.9') and round(b['lep_R'][2] / b['lep_R'][1]) == 17 and abs(np.linalg.eigvalsh(b['at_R'][1])[2] / np.linalg.eigvalsh(b['at_R'][1])[1] - 50) < 1.5, f"{top_:.2f} {b['lep_R'][2] / b['lep_R'][1]:.1f} {np.linalg.eigvalsh(b['at_R'][1])[2] / np.linalg.eigvalsh(b['at_R'][1])[1]:.1f}")
    ref = [np.array([[-math.cos(x), math.sin(x)], [math.sin(x), math.cos(x)]]) for x in (0, 2 * math.pi / 3, 4 * math.pi / 3)]; done = True
    for m in ref:
        P_, X_, s_ = np.kron(m, np.eye(4)), np.kron(one, np.kron(m, m)), (one - m) / 2; C_ = np.kron(s_, np.kron(s_, s_)); Vf, Wf = (np.eye(8) - 1j * P_) @ (np.eye(8) - 1j * X_) / 2, (np.eye(8) - 1j * P_ @ X_) / r2
        done &= all(np.allclose(u.conj().T @ C_ @ u, C_) for u in (Vf, Wf))
    check('within one event with the singlets an exchange has no effect', done)
    S3 = list(itertools.permutations(range(3))); keep_ = [(g, h) for g in S3 for h in S3 if all(g[i] == h[i] for i in range(3))]; check('6 of 36 permutations keep the assignment of the pairs, those that act on both in the same way', len(S3) ** 2 == 36 and len(keep_) == 6)
    alone = [a for a in every if abs(a[1].real) < 1e-9 and abs(a[2].real) < 1e-9]; check('independent exchanges that conserve the probability by themselves: only products', len(alone) == 4 and all(np.isclose(2 * a[3], 4 * a[1] * a[2]) for a in alone))
    law = sum(np.kron((one - m) / 2, np.kron((one - m) / 2, (one - m) / 2)) for m in ref); order = np.kron(.75 * one + .375 * math.sqrt(3) * (1j * (ref[0] @ ref[1] - ref[1] @ ref[0]) / math.sqrt(3)), np.eye(4)); both_ = dict(family=np.kron(ref[0], np.eye(4)), site=np.kron(one, np.kron(ref[0], ref[0])), both=np.kron(ref[0], np.kron(ref[0], ref[0])))
    same_ = lambda op: [n_ for n_, u in both_.items() if np.allclose(u @ op @ u.T, op)]; check('exchanges that leave the operator of the route as it is: first route the site alone, second route both together', np.allclose(np.linalg.eigvalsh(order)[[0, -1]], [.75 - .375 * math.sqrt(3), .75 + .375 * math.sqrt(3)]) and same_(order) == ['site'] and same_(law) == ['both'], f'{same_(order)} {same_(law)}')
    six = [one, ref[0] @ ref[1], ref[1] @ ref[0]] + ref; six = [np.kron(m, m) for m in six]; om_ = np.eye(2).ravel() / r2; kept_ = set(); r6 = np.random.default_rng(0)
    from scipy.optimize import minimize
    for _ in range(250):
        o6 = minimize(lambda p_: np.sum(abs((lambda u: u.conj().T @ u - np.eye(4))(sum(np.exp(1j * a_) * m for a_, m in zip(np.append(0, p_), six)) / math.sqrt(6))) ** 2), r6.uniform(0, 2 * math.pi, 5), method='BFGS')
        if o6.fun < 1e-13: u6 = sum(np.exp(1j * a_) * m for a_, m in zip(np.append(0, o6.x), six)) / math.sqrt(6); kept_.add(round(abs((np.trace(u6) - om_ @ u6 @ om_) / 3) ** 2, 2))
    X3 = [np.kron(m, m) for m in ref]; cyc_ = X3[0] @ X3[1]; ind = np.linalg.matrix_rank(np.array([m.reshape(-1) for m in (np.eye(4), *X3, cyc_, cyc_.T)]), 1e-9); fits = []
    for on_ in itertools.product((0, 1), repeat=3):
        for ph_ in itertools.product((1j, -1j), repeat=sum(on_)):
            it_ = iter(ph_); u_ = (np.eye(4) + sum((next(it_) * m for m, w_ in zip(X3, on_) if w_), np.zeros((4, 4)))) / math.sqrt(1 + sum(on_))
            if sum(on_) and np.allclose(u_.conj().T @ u_, np.eye(4)): fits.append((sum(on_), abs((np.trace(u_) - om_ @ u_ @ om_) / 3) ** 2, abs(om_ @ u_ @ om_) ** 2))
    check('at most one exchange of two of the three pairs: only a single couple conserves the probability, 5/9 for each and 1 for a lepton', ind == 6 and len(fits) == 6 and all(n_ == 1 and np.isclose(q_, 5 / 9) and np.isclose(l_, 1) for n_, q_, l_ in fits))
    check('equal amplitudes for all six permutations of the site: a quark keeps between 0.03 and 0.42, not 5/9', len(kept_) >= 2 and all(.02 < v < .425 for v in kept_), str(sorted(kept_)))
    begin = 54 * em + bq * em; apart_ = lambda h: sum(sq(begin + term(h, q)) for q in 'du'); none_ = 2 * sq(begin + 5 / 9 * unit * b['lep_R'][1] * (one - em)); check('energy of second order above M_WR: V and W are equal, and the second route has 10.2 more than the first', abs(apart_('V') - apart_('W')) < 1e-9 and rd_(apart_('W') - none_, '10.2'), f"{apart_('W') - none_:.2f}")
    pos = lambda q, w_, x_: sum(v_ * t_ @ (term('W', q) * x_) @ t_.T for v_, t_ in zip(w_, cyc)); low_s = lambda w_: sq(bq * em + pos('d', w_, 1)) + sq(pos('u', w_, math.e)); high = lambda w_: 2 * sq(54 * em + bq * em + (pos('d', w_, 1) + pos('u', w_, 1)) / 2); half_ = (.5, .5, 0)
    cost_ = low_s((1, 0, 0)) - low_s(half_); check('S does not depend on the position; below M_WR a boundary costs 0.02', abs(high((1, 0, 0)) - high(half_)) < 1e-9 and rd_(cost_, '0.02'), f'{cost_:.4f}')
    omq = np.eye(2).ravel() / r2; C3_ = np.linalg.svd(np.eye(4) - np.outer(omq, omq))[0][:, :3]; w3 = np.exp(2j * np.pi / 3); g9 = [np.linalg.matrix_power(np.roll(np.eye(3), 1, 0), a_) @ np.diag([1, w3 ** b_, w3 ** (2 * b_)]) for a_ in range(3) for b_ in range(3)]; Xc = [C3_.T @ np.kron(m, m) @ C3_ for m in ref]; Uc = [(np.eye(3) - 1j * m) / r2 for m in Xc]; far_ = 0
    for size_ in (0, .3, 3): h_ = np.random.default_rng(7).normal(size=(3, 3)); lk = expm(1j * size_ * (h_ + h_.T)); far_ = max(far_, max(abs(sum(np.trace(g_ @ u_.conj().T @ g_.conj().T @ lk @ f_ @ u_ @ f_.conj().T @ lk.conj().T) for g_ in g9 for f_ in g9) / 243 - 5 / 9) for u_ in Uc))
    names_ = np.mean([np.trace(m @ n_).real / 3 for m in Xc for n_ in Xc]); check('two events with their own bases of the colors: 5/9 for every field between them; with only the names of the pairs free 2/3', far_ < 1e-12 and np.isclose((1 + names_) / 2, 2 / 3), f'{far_:.0e}')
    def kept(g):
        def tex(ye, ym, ytau, ht, k=-1 / 3):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; out = []
            for sign, heavy, tie, light in ((-1, ((1 + k * k) / 2 + g * (1 - k * k) / 2) * ytau, 1, .5 * R.E ** 2 * R.BARE * ye), (1, ht, R.E, .25 * R.E ** 2 * R.BARE * ye)):
                r = (R.c + sign * R.o) / r2; m = (1 + k) / 4 * ((1 - g) * R.proj((r - 1j * k * (R.P @ r)) / r2) + g * R.proj((r - 1j * (R.P @ r)) / r2)); m = m - math.sqrt(2 / 3) / (4 * math.sqrt(math.pi)) * (R.o @ m @ R.c).real * (R.proj(R.c, R.s) + R.proj(R.s, R.c)); out.append(heavy * R.proj(R.minus) + tie * unit * m + light * R.proj(R.s))
            return out
        old = R.texture; R.texture = tex
        try: return R.solve()
        finally: R.texture = old
    zero_, small_, large_ = kept(0.), kept(.001), kept(.01); gs = [((DATA[q_][0] - zero_[q_]) / (small_[q_] - zero_[q_]) * .001, abs(DATA[q_][1] / (small_[q_] - zero_[q_])) * .001) for q_ in ('bs', 'cs')]
    check('a part g of the common basis on both routes: 50.3 and 10.7 for 0.01; the ratios give 0.0002(3) and 0.0003(3); 63 for the factor 2/3', abs(zero_['bs'] - b['bs']) < 1e-9 and rd(large_['bs'], '50.3') and rd(large_['cs'], '10.7') and [f'{x:.4f}' for v in gs for x in v] == ['0.0002', '0.0003', '0.0003', '0.0003'] and round(R.solve(bottom=2 / 3)['bs']) == 63, str(gs))
    own_ = R.solve(down=1 / 9, up=1 / 36); check('first family with a mean value for each chirality: a negative eigenvalue in both matrices, m_u/m_d = 1.19', all(np.linalg.eigvalsh(m)[0] < 0 for m in own_['at_R']) and rd(own_['ud'], '1.19'), f"{own_['ud']:.3f}")
    singlet_ = sum(np.kron(C3_[:, c_], np.eye(3)[c_]) for c_ in range(3)) / math.sqrt(3); s0_ = (one - ref[0]) / 2; check('two pairs of the site in singlets of both species: 1/6 in the color singlet with the exterior', np.isclose(singlet_ @ np.kron(np.kron(s0_, s0_), np.eye(3)) @ singlet_, 1 / 6))
    phi = np.eye(3).reshape(9) / math.sqrt(3); left_ = np.kron(np.diag([1, -1, -1]), np.eye(3)) @ phi; check('the exchange leaves the part k of the color singlet', abs(phi @ left_ - k) < 1e-12)
    L = np.linspace(0, 1, 11); check('a factor f before the singlets: the leptons give f (3/2) L = 3/4, a quark f (1 - L)/3 = (f - 1/2)/3', all(abs(.75 / (1.5 * x) * (1 - x) / 3 - (.75 / (1.5 * x) - .5) / 3) < 1e-12 for x in L[1:]))



def before_inflation(b):
    """the choice of the position, how the neutrinos follow, and one couple in the free basis of the colors"""
    K = 1 / (16 * math.pi ** 2); Yu, Yd = b['at_R']; lep_ = b['F'] * b['lep_R']; H = sum(m * R.proj(v) for m, v in zip(b['lep_R'], (R.s, R.plus, R.minus))); y0 = 2 / 3 * lep_.sum()
    C, T = np.roll(np.eye(3), 1, 0), np.eye(3)[[1, 0, 2]]; turn = lambda m, j: np.linalg.matrix_power(C, j) @ m @ np.linalg.matrix_power(C, j).T; mirror = lambda m: T @ m.conj() @ T
    xi, eta = .5 + math.sqrt(3) / (4 * math.sqrt(2)), 1 - math.sqrt(3) / (2 * math.sqrt(2)); w, v = np.linalg.eigh(np.array([[xi, -.25, -xi], [-.25, eta, .25], [-xi, .25, xi]])); nu = v @ np.diag(np.sqrt(abs(w))) @ v.T
    jar = lambda x, y: np.sign(np.linalg.det(x @ y - y @ x).imag); rows = []
    for i, mi, j, mj in itertools.product(range(3), (0, 1), repeat=2):
        qu, qd = (turn(mirror(m) if mi else m, i) for m in (Yu, Yd)); n = turn(mirror(nu) if mj else nu, j); rows.append((np.trace(qu @ n).real / y0, i, mi, jar(qu / y0, qd / y0), jar(n @ n, H / lep_.sum())))
    best = max(x[0] for x in rows); low = [x for x in rows if best - x[0] < 1e-9]
    check('quarks and neutrinos together: six of the 36 combinations are lowest, three of them with the opposite CP phases of both', np.allclose(turn(H, 1), H) and np.allclose(mirror(H), H) and len(low) == 6 and sorted(x[3] for x in low) == [-1] * 3 + [1] * 3 and len({x[3] * x[4] for x in low}) == 1)
    one_ = sorted((x[0] for x in rows if x[1] == 0 and x[2] == 0), reverse=True); check('for given quarks one state of the neutrinos is lowest, by 0.034', rd(one_[0] - one_[1], '0.034'), f'{one_[0] - one_[1]:.4f}')
    ends = R.texture(*lep_, 0., e=1.); Nd, Nu = (ends[0] - 5 / 9 * lep_[2] * R.proj(R.minus)), ends[1]; D = (Nu - Nd) / 2; D = D - (R.s @ D @ R.s) * R.proj(R.s); S_ = (Nu + Nd) / 2; sq = lambda m: np.trace(m @ m).real / y0 ** 2; other = {(m, j): 2 * sq(D) - 2 * sq((D + turn(mirror(D) if m else D, j)) / 2) for m in (0, 1) for j in range(3) if m or j}; gap = min(other.values())
    y3 = y0 / 1.199; patch = 8 * math.pi ** 2 / 3 * 970 ** 4 * 4.7 * K ** 2 * y3 ** 2; check('the nearest vacuum is the mirror image of another position, 0.0014 for equal parts; exponent 9e2; the route 7e6', rd(gap, '0.0014') and min(other, key=other.get)[0] == 1 and rd(3 * patch * gap / 1e2, '9') and rd(3 * patch * 10.2 / 1e6, '7'), f'{gap:.5f} {3 * patch * gap:.0f} {3 * patch * 10.2:.1e}')
    rng = np.random.default_rng(3); n_ = 600000; ball = lambda: (lambda u: u / np.linalg.norm(u, axis=1)[:, None] * (rng.random(n_) ** (1 / 3))[:, None])(rng.normal(size=(n_, 3))); a_, c_ = ball(), ball(); P_, Q_, H_ = np.linalg.norm(a_, axis=1), np.linalg.norm(c_, axis=1), np.linalg.norm(a_ + c_, axis=1); En = P_ + Q_ + H_; wt = np.where(H_ < 1, 2 * (P_ * Q_ - (a_ * c_).sum(1)) / (8 * P_ * Q_ * H_) / En, 0)
    trade = lambda split, e: .5 * split ** 2 / (split ** 2 + e ** 2); nA = 1 / (4 * math.pi ** 2); mean = lambda f: (wt * f).sum() / wt.sum(); e_, w_ = En[:150000], wt[:150000]
    def spread(far): d = (np.arange(150) + .5) / 150; out = sum(4 * math.pi * (x * far) ** 2 * nA * trade(2 / (x * far), e_) * far / 150 for x in d); return (w_ * (1 - np.exp(-out))).sum() / w_.sum()
    half = mean(trade(2., En)) / 4; lo_, hi_ = spread(1 / e_), spread(2 + 0 * e_); big_ = 3 * patch * gap; check('exchange with a free spin of level 3: 1 to 15%, 7% for the half of a section; exponents 12 to 135, 62 for 7%', round(100 * lo_) == 1 and round(100 * hi_) == 15 and round(100 * half) == 7 and abs(big_ * lo_ - 12) < 1 and abs(big_ * hi_ - 135) < 4 and abs(big_ * half - 62) < 2, f'{lo_:.4f} {half:.4f} {hi_:.4f} {big_ * lo_:.1f} {big_ * half:.1f} {big_ * hi_:.1f}')
    m2 = math.pi / 46.4 * nA; check('the gauge forces alone: an exponent below 1', big_ * mean(m2 / (m2 + En ** 2)) < 1, f'{big_ * mean(m2 / (m2 + En ** 2)):.2f}')
    pau = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex); sw = (np.eye(4) + sum(np.kron(z, z) for z in pau)) / 2; V_ = np.kron((np.eye(4) + sw) / 2, Nu) + np.kron((np.eye(4) - sw) / 2, Nd); check('the energy contains the square of the odd part for a free spin of any direction', abs(np.trace(V_ @ V_).real / 4 - np.trace(S_ @ S_ + (Nu - Nd) @ (Nu - Nd) / 4).real) < 1e-3 * np.trace((Nu - Nd) @ (Nu - Nd)).real, 'up to the term of the first family')
    tab = {m: [np.trace(Nu @ turn(mirror(nu) if m else nu, j)).real / y0 for j in range(3)] for m in (0, 1)}; check('without the factor xi: 0.113, 0.064, 0.053 and 0.041, 0.100, 0.089', all(rd(x_, y_) for x_, y_ in zip(tab[0] + tab[1], ('0.113', '0.064', '0.053', '0.041', '0.100', '0.089'))), str([round(x_, 4) for x_ in tab[0] + tab[1]]))
    sN = lambda m: np.trace(m @ m).real; costs = [sN(nu) - sN((nu + turn(mirror(nu) if m else nu, j)) / 2) for m in (0, 1) for j in range(3) if m or j]; size_ = 1.18 ** 2; check('the neutrinos take one state, with an exponent of at least 270', 268 < patch * min(costs) * size_ * lo_ < 300, f'{patch * min(costs) * size_ * lo_:.0f}')
    right = lambda x_: sum(math.exp(x_ * z) for z in tab[0]) / sum(math.exp(x_ * z) for m in tab for z in tab[m]); st = [3 * patch * j_ * 1.18 for j_ in (1.7e-3, 2.9e-3)]; pair_ = tab[0][0] - tab[1][0]; step_ = tab[0][0] - tab[1][1]
    check('the sign of delta: 0.5 to 0.98, 0.7 to 0.85 for 7%; exponent 0.2 to 4; 0.998 with the same pair of spins', rd(right(st[0] * lo_), '0.5') and abs(right(st[1] * hi_) - .98) < .01 and rd(right(st[0] * half), '0.7') and rd(right(st[1] * half), '0.85') and rd(st[0] * lo_ * step_, '0.2') and rd(st[1] * hi_ * step_, '4') and abs(1 / (1 + math.exp(-st[0] * half * pair_)) - .998) < 1e-3, f'{right(st[0] * lo_):.3f} {right(st[0] * half):.3f} {right(st[1] * half):.3f} {right(st[1] * hi_):.3f} {1 / (1 + math.exp(-st[0] * half * pair_)):.4f}')
    M = 7.05e10 / 2.97e16; check('F at M_3 is 6e-12', rd(1e12 * M * M, '6'))
    x = np.geomspace(M / 100, 1, 400); lx = np.log(x); F = M * M / (x * x + M * M); th = (np.arange(150) + .5) * math.pi / 150; k_, q_ = x[:, None], x[None, :]; ang = sum(2 / 150 * math.sin(a) ** 2 * math.cos(a) / (k_ * k_ + q_ * q_ + 1 - 2 * k_ * q_ * math.cos(a)) for a in th) / (k_ * q_); two_ = lambda f: np.trapezoid(np.trapezoid(f, lx, axis=1), lx); base = np.trapezoid(x ** 4 * F, lx)
    pre = 4 * math.pi / 46.5 / (8 * math.pi ** 2) * .034 / max(costs); once = pre * two_(k_ ** 4 * q_ ** 4 * ang * np.sqrt(F[:, None] * F[None, :])) / base; check('at the condensate: about 6e-6 of a boundary between two states of the neutrinos', 3e-6 < once < 9e-6, f'{once:.1e}')
    inv = np.linalg.inv(Yd); single = 5 / 9 * lep_[2] * R.proj(R.minus) + (ends[0] - 5 / 9 * lep_[2] * R.proj(R.minus) + ends[1]) / 2; im = abs(np.trace(inv @ single @ Yu @ Yu).imag); size = 2.4e-16 * b['g_R'][1] ** 2 / 2 * K * K * im
    low_ = np.array([[0, 0], [1., 0]]); P2 = dict(u=np.diag([1., 0]), d=np.diag([0, 1.])); where = [(a, c) for a in 'ud' for c in 'ud' if np.abs(P2[a] @ low_ @ P2[c]).sum()]
    check('W_R on the internal line: the product Y_d Y_u^2, real; with the singlets independent of the exchange 1.3e-5 and 1.6 to 3.1e-26 e cm', where == [('d', 'u')] and abs(np.trace(inv @ Yd @ Yu @ Yu).imag) < 1e-10 and rd(1e5 * im, '1.3') and rd(1e26 * .8 * size, '1.6') and rd(1e26 * 1.5 * size, '3.1'), f'{im:.2e} {.8 * size:.2e} {1.5 * size:.2e}')
    ref = lambda a: np.array([[-math.cos(a), math.sin(a)], [math.sin(a), math.cos(a)]]); rot = lambda a: np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); om = np.eye(2).ravel() / math.sqrt(2); X = [np.kron(ref(2 * math.pi * j / 3), ref(2 * math.pi * j / 3)) for j in range(3)]; rng = np.random.default_rng(1); worst = 0
    for _ in range(300):
        a, th_ = rng.uniform(.02, .99), rng.uniform(0, 2 * math.pi); mix = sum((1 + 2 * math.cos(th_ - 2 * math.pi * j / 3)) / 3 * m for j, m in enumerate(X)); g = np.kron(rot(th_ / 4), rot(th_ / 4)); U = a * np.eye(4) + 1j * math.sqrt(1 - a * a) * mix
        worst = max(worst, min(np.abs(g @ X[0] @ g.T - mix).max(), np.abs(g.T @ X[0] @ g - mix).max()), np.abs(g @ om - om).max(), abs(np.linalg.det(g) - 1), np.abs(U.conj().T @ U - np.eye(4)).max(), abs(abs((np.trace(U) - om @ U @ om) / 3) ** 2 - a * a - (1 - a * a) / 9), abs(abs(om @ U @ om) - 1))
    s1 = (R.solve(bottom=5 / 9 + .001)['bs'] - b['bs']) / .001; a2 = (5 / 9 + (DATA['bs'][0] - b['bs']) / s1 - 1 / 9) * 9 / 8; check('all ways to divide one exchange over the three couples are one couple in another basis of the colors, a quark keeps a^2 + (1 - a^2)/9, and the data give a^2 = 0.499(2)', worst < 1e-12 and rd(a2, '0.499') and rd(DATA['bs'][1] / s1 * 9 / 8, '0.002'), f'{worst:.0e} {a2:.4f} {DATA["bs"][1] / s1 * 9 / 8:.4f}')


def one_process(b):
    """one process for all fermions: the isospin at three places, the neutrino's end, the counts, and what the data ask of the mixing"""
    k = -1 / 3; keep = R.texture; two_n = 16 * math.pi; L0 = 1 / (4 * math.sqrt(math.pi)); geo = math.sqrt(2 / 3); cs = R.proj(R.c, R.s) + R.proj(R.s, R.c); names = list(DATA)
    def solve(tex):
        R.texture = tex
        try: return R.solve()
        finally: R.texture = keep
    res = lambda s: np.array([(s[q] - DATA[q][0]) / DATA[q][1] for q in names]); chi = lambda s: float((res(s) ** 2).sum())
    def places(end, first, bond):
        def tex(ye, ym, ytau, ht, k=k, **_):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; out = []
            for iso in (-1, 1):                                     # against and along the condensed spins
                r = (R.c + iso * end * R.o) / math.sqrt(2); m = (1 + k) / 4 * (R.proj((r - 1j * k * (R.P @ r)) / math.sqrt(2)) - iso * (1 - k * k) / 4 * geo * L0 * cs)
                out.append(((1 + k * k) / 2 * ytau if iso < 0 else ht) * R.proj(R.minus) + (R.E if iso * bond > 0 else 1) * unit * m + (.5 if iso * first < 0 else .25) * R.E ** 2 * R.BARE * ye * R.proj(R.s))
            return out
        return tex
    table = {a: chi(solve(places(*a))) for a in itertools.product((1, -1), repeat=3)}; rest = min(v for a, v in table.items() if a != (1, 1, 1))
    check('the isospin at three places: chi^2 = 13.1 if it is used in one way, above 1.8e5 for the seven others; twelve numbers', len(names) == 12 and rd(table[1, 1, 1], '13.1') and rest > 1.8e5, f'{table[1, 1, 1]:.1f} {rest:.0f}')
    Q12 = np.eye(3)[[1, 0, 2]]                                       # spins 1 and 2 change places, together with complex conjugation
    def mirror(ye, ym, ytau, ht, k=k, **kw): return [Q12 @ m.conj() @ Q12 for m in keep(ye, ym, ytau, ht)]
    m, own = solve(mirror), solve(keep); check('the end and the phase reversed: the mirror image, the same masses and moduli', all(np.isclose(m[q], own[q], rtol=1e-5) for q in ('y_b', 'y_c', 'cs', 'bs', 'sl', 'ud', 'Vus', 'Vcb', 'Vub')), '')
    mass = lambda z: (lambda t, c, s, d, u: dict(y_b=t, y_c=c, cs=c / s, bs=t / s, sl=2 * s / (u + d), ud=u / d))(*np.exp(z))
    def mix(z):
        s12, s23, s13, d = z; c12, c23, c13 = (math.sqrt(1 - q * q) for q in (s12, s23, s13)); E = np.exp(1j * d)
        V = np.array([[c12 * c13, s12 * c13, s13 / E], [-s12 * c23 - c12 * s23 * s13 * E, c12 * c23 - s12 * s23 * s13 * E, s23 * c13], [s12 * s23 - c12 * c23 * s13 * E, -c12 * s23 - s12 * c23 * s13 * E, c23 * c13]])
        a = lambda p, q: math.degrees(np.angle(-p / q)); ud, cd, td = (V[i, 0] * V[i, 2].conj() for i in range(3))
        return dict(Vus=abs(V[0, 1]), Vcb=abs(V[1, 2]), Vub=abs(V[0, 2]), gamma=a(ud, cd), beta=a(cd, td), alpha=a(td, ud))
    pull = lambda f: lambda z: [(v - DATA[q][0]) / DATA[q][1] for q, v in f(z).items()]
    best = 2 * least_squares(pull(mass), np.log([.0163, .00356, 3.05e-4, 1.54e-5, 7e-6]), x_scale=.01).cost + 2 * least_squares(pull(mix), [.225, .0419, .00376, 1.15], x_scale=[1e-3, 1e-3, 1e-4, .03]).cost; left = chi(b) - best
    check('nine independent numbers: the best matrices 2.4, 10.7 left for nine, probability 0.30', rd(best, '2.4') and rd(left, '10.7') and rd(stats.chi2.sf(left, 9), '0.30'), f'{best:.2f} {left:.2f} {stats.chi2.sf(left, 9):.3f}')
    s = [np.array([[0, .5], [.5, 0]], complex), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5]).astype(complex)]; good = True
    for n in (1, 2, 7, 60, 400):
        T = n / 2; q = np.arange(T, -T - 1, -1); up = np.diag(np.sqrt(T * (T + 1) - q[1:] * (q[1:] + 1)), 1); A = .5 * np.eye(2 * n + 2) + 2 / n * sum(np.kron(i, j) for i, j in zip(s, [(up + up.T) / 2, (up - up.T) / 2j, np.diag(q)])); w, v = np.linalg.eigh(A); every = v[:, w > .5]
        good &= np.allclose(w[w < .5], -1 / n) and np.allclose(w[w > .5], 1) and np.isclose((abs(every[0]) ** 2).sum(), 1) and np.isclose((abs(every[n + 1]) ** 2).sum(), 1 / (n + 1)) and np.isclose(A[0, 0].real, 1) and np.isclose(A[n + 1, n + 1].real, 0)
    check('the mean exchange with n condensed spins: 1 or -1/n; along bonded to all, against with 1/(n+1); its mean value 1 and 0', good)
    J2 = [np.outer(p, q) + np.outer(q, p) for p, q in [(x_, y_) for x_, y_ in (lambda xx, yy, C: [(np.linalg.matrix_power(C, m) @ xx, np.linalg.matrix_power(C, m) @ yy) for m in range(3)])(np.array([1, -1, 0]) / math.sqrt(2), np.array([1, 1, -2]) / math.sqrt(6), np.eye(3)[[2, 0, 1]])]]
    C3 = np.eye(3)[[2, 0, 1]]; D2 = np.eye(3) - np.ones((3, 3)) / 3; left = [(j, a_, l, c_) for j in range(3) for a_ in (1, -1) for l in range(3) for c_ in (1, -1) if np.allclose(C3 @ (a_ * J2[j] + c_ * J2[l]) @ C3.T, a_ * J2[j] + c_ * J2[l])]
    check('the ends of the two members: a mean that is cyclic only for the same position and opposite signs', all(np.allclose(r @ r, D2) for r in J2) and len(left) == 6 and all(j == l and a_ == -c_ for j, a_, l, c_ in left), f'{len(left)} of 36')
    six = [np.eye(3)[list(q)] for q in itertools.permutations(range(3))]; rng = np.random.default_rng(3); num = True
    for _ in range(50):
        w = rng.normal(size=3) + 1j * rng.normal(size=3); kind = lambda g: 0 if np.trace(g) == 3 else 1 if np.trace(g) == 1 else 2; m = D2 @ sum(w[kind(g)] * g for g in six) @ D2; num &= np.allclose(m, np.trace(m) / 2 * D2)
    check('the neutrino: exchanges that nothing distinguishes give a number on the doublet', num)
    x, y = np.array([1, -1, 0]) / math.sqrt(2), np.array([1, 1, -2]) / math.sqrt(6); sw = lambda i, j: np.eye(3)[[{i: j, j: i}.get(a, a) for a in range(3)]]; D = (sw(1, 2) - sw(2, 0)) / math.sqrt(3); up, low = (x + y) / math.sqrt(2), (x - y) / math.sqrt(2)
    nu = math.cos(math.pi / 12) * np.array([1, 0, -1]) / math.sqrt(2) + math.sin(math.pi / 12) * np.array([1, -2, 1]) / math.sqrt(6); check('the neutrino ends at the state of the upper quarks, D = R_1 = 1, its mirror image at the other end', np.allclose(D @ up, up) and np.allclose(D @ low, -low) and np.isclose(abs(nu @ up), 1) and np.isclose(abs(sw(0, 1) @ nu @ low), 1))
    now = complete()
    def count(par, val, key): h = val * 1e-3; s = (complete(**{par: val + h})[key] - now[key]) / h; return val + (DATA[key][0] - now[key]) / s, abs(DATA[key][1] / s)
    v, e = count('bottom', 5 / 9, 'bs'); a2 = (v - 1 / 9) * 9 / 8; c1 = 1 / a2, e * 9 / 8 / a2 ** 2; c2 = count('e', math.e, 'cs'); v, e = count('p', 1 / (24 * math.pi), 'Vus'); c3 = 1 / v, e / v ** 2
    check('the counts from the data: 2.002(7), 2.714(7), 74.9(5)', rd(c1[0], '2.002') and rd(c1[1], '0.007') and rd(c2[0], '2.714') and rd(c2[1], '0.007') and rd(c3[0], '74.9') and rd(c3[1], '0.5'), f'{c1} {c2} {c3}')
    def mixed(ld=1., lu=1., sd=0., su=0.):
        def tex(ye, ym, ytau, ht, k=k, **_): unit = 2 / 3 * (ye + ym + ytau) * R.BARE; o = keep(ye, ym, ytau, ht); m = (1 + k) / 4 * (1 - k * k) / 4 * geo * L0 * unit; return [o[0] + (ld - 1) * m * cs + sd * unit / two_n ** 2 * R.proj(R.s), o[1] - (lu - 1) * m * R.E * cs + su * unit / two_n ** 2 * R.proj(R.s)]
        return tex
    f = least_squares(lambda z: res(solve(mixed(*z))), [1., 1.], diff_step=1e-4); er = np.sqrt(np.diag(np.linalg.inv(f.jac.T @ f.jac))); g = least_squares(lambda z: res(solve(mixed(1, 1, *(z - 1)))), [1., 1.], diff_step=1e-4); eg = np.sqrt(np.diag(np.linalg.inv(g.jac.T @ g.jac)))
    check('the amplitude of the mixing for each type: 1.003(5) and 0.999(10)', rd(f.x[0], '1.003') and rd(er[0], '0.005') and rd(f.x[1], '0.999') and rd(er[1], '0.010'), f'{f.x} {er}')
    check('a further term on |s>: 0.00(2) and -0.01(2) of the electron', abs(g.x[0] - 1) < .005 and rd(eg[0], '0.02') and rd(g.x[1] - 1, '-0.01') and rd(eg[1], '0.02'), f'{g.x - 1} {eg}')
    g = least_squares(lambda z: res(solve(mixed(z[0], z[0]))), [1.], diff_step=1e-4); err = 1 / math.sqrt((g.jac.T @ g.jac)[0, 0]); check('a common factor of the mixing: 1.0015(17), 1/p = 75.2(3)', rd(g.x[0], '1.0015') and rd(24 * math.pi / g.x[0] ** 2, '75.2') and rd(48 * math.pi * err, '0.3') and rd(err, '0.0017'), f'{g.x[0]:.4f} {err:.4f}')

    h_ = (np.eye(3) - 1j * k * R.P) / math.sqrt(2); oc = R.proj(R.c, R.o) + R.proj(R.o, R.c); n_ = two_n / 2; e2 = (1 + k) / 4 * (1 - k * k) / 4 * geo * L0
    def changed(o=1., f_=1., xy=0.):                             # o: overlap of the vacuum between the closed singlet and the one that the spin 3 has opened; f_: the mixing; xy: an element between |x> and |y> in units of the mixing
        def tex(ye, ym, ytau, ht, k=k, **_):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; q = keep(ye, ym, ytau, ht); return [q[i] + sg * t * unit * (-(o - 1) * h_ @ oc @ h_.conj().T / 12 + (f_ - 1) * e2 * cs + xy * e2 * oc) for i, (sg, t) in enumerate(((1, 1), (-1, math.e)))]
        return tex
    f = least_squares(lambda z: res(solve(changed(z[0]))), [1.], diff_step=1e-4); err = 1 / math.sqrt((f.jac.T @ f.jac)[0, 0]); check('overlap of the vacuum between the closed and the opened singlet: 0.9991(8)', rd(f.x[0], '0.9991') and rd(err, '0.0008'), f'{f.x[0]:.5f} {err:.5f}')
    low = 5 / 9 * math.sqrt(2 / 3) / 6 / n_ / e2; check('the event with explicit spins: |V_us| = 0.163', rd(solve(changed(1., low))['Vus'], '0.163'))
    tail = [2 * least_squares(lambda z: res(solve(changed(1., z[0], t * z[0]))), [1.], diff_step=1e-3).cost for t in (-1 / math.sqrt(8), 1 / math.sqrt(8))]; base = chi(b); share = [1 / math.sqrt(8) / math.sqrt(t - base) for t in tail]
    check('with the element between |x> and |y> that an exchange with the spin 4 brings: chi^2 above 42, the data have 0.00(6)', min(tail) > 42 and all(.05 < t < .065 for t in share), f'{tail} {share}')
    def turned(eta, sign, both):                                 # the end is an eigenstate of R_1 + eta D_4: its direction counts and not its strength
        ty, ts = 1 - sign * eta / 3, 2 * math.sqrt(2) / 3 * eta; r_ = math.hypot(ty, ts); real_ = (1 - k * k) / 2; size_ = (1 + k * k) / 2 if both else real_
        def tex(ye, ym, ytau, ht, k=k, **_):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; q = keep(ye, ym, ytau, ht); return [q[i] + sg * t * unit * (-(ty / r_ - 1) * (h_ @ oc @ h_.conj().T if both else real_ * oc) / 12 + (size_ / 12 * ts / r_ - e2) * cs) for i, (sg, t) in enumerate(((1, 1), (-1, math.e)))]
        return tex
    out = {}
    for sign, both in itertools.product((1, -1), (False, True)): f = least_squares(lambda z: res(solve(turned(z[0] / n_, sign, both))), [2.4 if both else 3.], diff_step=1e-3); out[sign, both] = f.x[0], 1 / math.sqrt((f.jac.T @ f.jac)[0, 0]), 2 * f.cost
    three_ = solve(turned(3 / n_, 1, False)); check('the strength of the exchange with the spin 4: eta n = 2.973(5) or 3.227(6), chi^2 12.4; with the imaginary part at least 30; for eta n = 3 |V_us| above by more than 2 sigma', rd(out[1, False][0], '2.973') and rd(out[1, False][1], '0.005') and rd(out[-1, False][0], '3.227') and rd(out[-1, False][1], '0.006') and rd(out[1, False][2], '12.4') and round(min(out[t, True][2] for t in (1, -1))) == 30 and three_['Vus'] > .22517 + 2 * .00068, str({q: np.round(v, 3) for q, v in out.items()}))

def two_cases():
    """the Lemma: an event has at most two cases that nothing records"""
    print('-- the number of cases that nothing records')
    from scipy.optimize import least_squares
    rng = np.random.default_rng(4)
    def lawful(els, mul, tries):                                 # amplitudes of modulus 1 that conserve the probability of every state; the first element is the unit
        at = {g: i for i, g in enumerate(els)}; T = np.array([[at[mul(g, h)] for g in els] for h in els]); n = len(els)
        def off(t): c = np.exp(1j * np.r_[0, t]); z = np.array([(c.conj() * c[T[h]]).sum() for h in range(1, n)]); return np.r_[z.real, z.imag]
        runs = [least_squares(off, rng.uniform(0, 2 * math.pi, n - 1), xtol=1e-14, ftol=1e-14, gtol=1e-14) for _ in range(tries)]; return [np.exp(1j * np.r_[0, r.x]) for r in runs if r.cost < 1e-19]
    def alike(a, b):
        b = list(b)
        for z in a:
            k = int(np.argmin([abs(z - w) for w in b]))
            if abs(z - b.pop(k)) > 1e-4: return False
        return True
    untold = lambda c: all(alike(c / x, c) or alike((c / x).conj(), c) for x in c); ring = lambda n: (list(range(n)), lambda a, b: (a + b) % n)
    six = sorted(itertools.permutations(range(3))); comp = lambda a, b: tuple(a[i] for i in b); four = [(0, 0), (0, 1), (1, 0), (1, 1)]
    got = {n: lawful(*a, t) for n, a, t in (('2', ring(2), 20), ('3', ring(3), 60), ('4', ring(4), 80), ('2x2', (four, lambda a, b: ((a[0] + b[0]) % 2, (a[1] + b[1]) % 2)), 80), ('5', ring(5), 60), ('S3', (six, comp), 500))}
    check('two unrecorded cases do not tell the original one, 3 to 6 cases always do', all(len(v) > 5 and sum(map(untold, v)) == (len(v) if n == '2' else 0) for n, v in got.items()), str({n: len(v) for n, v in got.items()}))
    check('2m(m - 1)/(2m - 1) is an integer only for m = 1', [m for m in range(1, 3000) if 2 * m * (m - 1) % (2 * m - 1) == 0] == [1])
    odd = [sum(g[j] > g[i] for i in range(3) for j in range(i)) % 2 for g in six]; keeps = sorted({f'{abs(c[0] - sum(x for x, o in zip(c, odd) if o) / 3) ** 2 / 6:.2f}' for c in got['S3']}); w = np.exp(2j * math.pi / 3)
    check('a quark keeps 0.03 to 0.41 with six cases, 1/3 with three cyclic ones, 5/9 with two', keeps == ['0.03', '0.13', '0.32', '0.41'] and np.isclose(abs(w) ** 2 / 3, 1 / 3) and np.isclose(abs(1 + 1j / 3) ** 2 / 2, 5 / 9), str(keeps))
    V = np.array([1, -1j, -1j, -1]); free = [np.array(o) for t in np.linspace(0, 2 * math.pi, 181) for o in itertools.permutations((1, 1, np.exp(1j * t), -np.exp(1j * t)))]
    check('V and the other operators with four equal cases tell the original one, W does not', not untold(V) and not any(untold(c / c[0]) for c in free) and untold(np.array([1, -1j])))
    e3 = {g: np.eye(3)[:, list(g)] for g in six}; swaps = [g for g in six if odd[six.index(g)]]; term = [np.kron((np.eye(3) - e3[g]) / 2, (np.eye(3) - e3[g]) / 2) for g in swaps]; leave = lambda O: {(g, h) for g in six for h in six if np.allclose(np.kron(e3[g], e3[h]) @ O @ np.kron(e3[g], e3[h]).T, O)}
    all_, one = leave(sum(term)), leave(term[0]); check('without a record of the position 6 of 36 permutations are unrecorded, with it 2', len(all_) == 6 and len(all_ & one) == 2)


def once(b):
    """why the exchange with the surroundings enters the mixing once and leaves nothing on the diagonal, and its size"""
    k = -1 / 3; keep = R.texture; L0 = 1 / (4 * math.sqrt(math.pi)); names = list(DATA); res = lambda z: np.array([(z[q] - DATA[q][0]) / DATA[q][1] for q in names]); ell = (1 + k) / 4 * (1 - k * k) / 4 * math.sqrt(2 / 3) * L0
    s = [np.array([[0, .5], [.5, 0]]), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5])]; at = lambda m, i: np.kron(np.kron(np.eye(2 ** i), m), np.eye(2 ** (3 - i))); P = lambda i, j: .5 * np.eye(16) + 2 * sum(at(m, i) @ at(m, j) for m in s); J = [sum(at(m, i) for i in range(4)) for m in s]
    w, v = np.linalg.eigh(sum(m @ m for m in J) + 1e-3 * J[2]); fam = v[:, np.isclose(w, 2.001)]; op = lambda m: fam.conj().T @ m @ fam; S = np.linalg.eigh(op(P(0, 1) + P(1, 2) + P(0, 2)))[1][:, -1]; X = np.linalg.eigh(op(P(0, 1)))[1][:, 0]; Y = np.cross(S.conj(), X.conj()); Y = Y / np.linalg.norm(Y); el = lambda D, p, q: abs(p.conj() @ D @ q); D3, D4 = (op(P(0, a) - P(1, a)) / math.sqrt(3) for a in (2, 3))
    check('explicit spins: the exchange that opens the singlet has elements only between |x> and the two others', fam.shape[1] == 3 and max(el(D, p, q) for D in (D3, D4) for p, q in ((X, X), (Y, Y), (S, S), (Y, S))) < 1e-10 and np.isclose(el(D3, X, Y), 1) and el(D3, X, S) < 1e-10 and np.isclose(el(D4, X, S), 2 * math.sqrt(2) / 3) and np.isclose(el(D4, X, Y), 1 / 3))
    def solve(tex):
        R.texture = tex
        try: return R.solve()
        finally: R.texture = keep
    def row(xs=1., ys=0.):
        def tex(ye, ym, ytau, ht, k=k, **_):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; o = keep(ye, ym, ytau, ht, link=0.); r = xs * R.proj(R.c, R.s) + ys * R.proj(R.o, R.s); r = ell * unit * (r + r.conj().T); return [o[0] + r, o[1] - R.E * r]
        return tex
    def one(f, x0): g = least_squares(lambda z: res(solve(f(z[0]))), [x0], diff_step=1e-3, x_scale=[1.]); h = (res(solve(f(g.x[0] + 1e-3))) - res(solve(f(g.x[0] - 1e-3)))) / 2e-3; return g.x[0], 1 / math.sqrt(h @ h)
    a, ea = one(lambda z: row(z), 1.); c, ec = one(lambda z: row(1., z), .05); d, ed = one(lambda z: row(1., 1j * z), .05)
    check('the element between |x> and |s> 1.001(2); between |y> and |s> 0.029(11) real, 0.002(2) imaginary', rd(a, '1.001') and rd(ea, '0.002') and rd(c, '0.029') and rd(ec, '0.011') and rd(d, '0.002') and rd(ed, '0.002'), f'{a:.4f}({ea:.4f}) {c:.4f}({ec:.4f}) {d:.4f}({ed:.4f})')
    def rank(dl, Td, Tu):
        def tex(ye, ym, ytau, ht, k=k, **_):
            unit = 2 / 3 * (ye + ym + ytau) * R.BARE; out = []
            for iso, T, heavy, tie in ((-1, Td, (1 + k * k) / 2 * ytau, 1.), (1, Tu, ht, R.E)): v = ((1 + 1j * k) * R.c + iso * (1 - 1j * k) * (R.o + dl * R.s)) / 2; out.append(heavy * R.proj(R.minus) + tie * unit * (1 + k) / 4 * np.outer(v, v.conj()) + T * ye * R.proj(R.s))
            return out
        return tex
    fits = [least_squares(lambda z: res(solve(rank(*z))), z0, diff_step=1e-3) for z0 in ((.12, 2.4, .92), (-.12, 2.4, .92))]; f = min(fits, key=lambda z: z.cost); check('a product of two chiralities with free couplings of the first family: chi^2 above 4e3, gamma near zero', 2 * f.cost > 4e3 and abs(solve(rank(*f.x))['gamma']) < 5, f"{2 * f.cost:.0f} {solve(rank(*f.x))['gamma']:.1f}")
    U1 = np.eye(3) - 1j * k * np.diag([1, -1, 1]); U1 = U1 / math.sqrt(2); d4 = np.array([[0, 2 * math.sqrt(2) / 3, 0], [2 * math.sqrt(2) / 3, 0, -1 / 3], [0, -1 / 3, 0]]); P1 = np.diag([1, -1, 1]); full = U1 @ d4 @ U1.conj().T     # s, x, y
    check('the half exchange on D_4: a real and an imaginary part, the modulus 5/4 of the real one, and the real part alone if the exchange is recorded', np.allclose(full, (1 - k * k) / 2 * d4 - 1j * k * P1 @ d4) and np.isclose(abs(full[0, 1]) / abs(full[0, 1].real), 5 / 4) and np.allclose((d4 + k * k * P1 @ d4 @ P1) / 2, (1 - k * k) / 2 * d4))
    v = solve(row(1.25))['Vus']; w = solve(row(2 * L0 * 2 / math.sqrt(3)))['Vus']; check('|V_us| 0.274 with both parts, 0.077 with the mean value 1/n, for which the spin is not replaced', rd(v, '0.274') and rd(w, '0.077'), f'{v:.4f} {w:.4f}')
    Ke = 1 / (16 * math.pi); check('|V_us| in lowest order from the mass of the electron', np.isclose(5 / (2 * math.sqrt(3)) * (Ke * Ke) ** .25, 5 / (8 * math.sqrt(3 * math.pi))) and abs((b['lep_R'][0] / (2 / 3 * sum(b['lep_R']))) ** .25 / L0 - 1) < 1e-3)
    ref = lambda z: np.array([[-math.cos(z), math.sin(z)], [math.sin(z), math.cos(z)]]); ends = [np.linalg.eigh(-(ref(2 * math.pi * j / 3) @ np.array([[0, -1], [1, 0]])))[1][:, m] for j in range(3) for m in (0, 1)]; check('the ends of the three positions are six different states', all(abs(p @ q) < .9 for p, q in itertools.combinations(ends, 2)))



def coherent_return(q, Y, S, O4, exchange34):
    """Keep the partner as an explicit two-state record. Projecting it back
    and coherently returning the entire opening are distinct operations."""
    h = np.sqrt([1 - q, q])
    perp = np.array([-h[1], h[0]])
    singlet34 = (np.eye(len(Y)) - exchange34) / 2
    close('exchanging 3 and 4 interchanges the two openings', exchange34 @ Y, O4)
    close('one singlet direction in the even family subspace',
          np.linalg.matrix_rank(singlet34 @ np.stack([Y, S]).T, tol=1e-12), 1)
    joint = np.r_[h[0] * Y, h[1] * O4]
    same_y, same_s = np.kron(h, Y), np.kron(h, S)
    a, d = same_y @ joint, -(same_s @ joint)
    lost = -2 * math.sqrt(q * (1 - q)) * np.kron(perp, singlet34 @ Y)
    close('the record orthogonal to the input carries only the singlet of 3 and 4',
          joint - a * same_y + d * same_s, lost)
    close('direct amplitude, lost weight, total weight',
          [d, lost @ lost, joint @ joint], [2 * math.sqrt(2) * q / 3, 4 * q * (1 - q) / 3, 1])
    b = np.linalg.norm(joint - a * same_y)
    close('coherent return saturates the norm bound',
          [a, b], [R.first_family()['xy'], R.first_family()['xs']])
    check('the direct projection retains only 0.08157 of the allowed s amplitude',
          rd(d / b, '0.08157') and rd(b, '0.114974') and rd(d, '0.009378'))
    close('no change of partner at q = 0', list(R.first_family(q=0).values()), [1, 0])

    # Compare matrices at fixed coefficients, without re-solving for the top.
    # Only the real symmetric x-y and x-s entries may have moved.
    args = (*R.LEP.values(), .5)
    xy = R.proj(R.c, R.o) + R.proj(R.o, R.c)
    xs = R.proj(R.c, R.s) + R.proj(R.s, R.c)
    original = R.texture(*args)
    full = R.texture(*args, **R.first_family())
    flip = np.eye(3) - 2 * R.proj(R.s)
    for i, (old, new) in enumerate(zip(original, full)):
        coeff = (R.c @ old @ R.o).real
        # The heavy projector has a purely imaginary x-y element.
        close('only the two symmetric links change, with the original relative sign',
              new - old, coeff * ((a - 1) * xy - (b - math.sqrt(4 * q / 3)) * xs))
        ends = flip @ new @ flip
        close('opposite signs have the same eigenvalues', np.linalg.eigvalsh(ends), np.linalg.eigvalsh(new))
        weights = []
        for overlap in (0., .5, .99, 1.):
            part = R.texture(*args, **R.first_family(overlap))[i]
            close('partial return is a convex combination of the two signs',
                  part, ((1 + overlap) * new + (1 - overlap) * ends) / 2)
            weights.append(np.trace(part @ part).real)
        check('at fixed other terms, tr Y^2 grows with the returned amplitude',
              np.all(np.diff(weights) > 0) and np.linalg.eigvalsh(new)[0] > 0)
    for overlap, value in ((d / b, '0.019215'), (.9, '0.203782'), (.99, '0.222407')):
        out = R.solve(**R.first_family(overlap))
        check(f'returned amplitude fraction {overlap:.5f}: |V_us|(M_Z) = {value}', rd(out['Vus'], value))


def norm(b):
    """Partner average and the additional effective rule of full coherent return."""
    print('-- the size of the mixing: a mean value and the coherent return rule')
    k = -1 / 3; keep = R.texture; n_ = 8 * math.pi; q = 1 / (4 * n_); p = 4 * q / 3; names = list(DATA); res = lambda z: np.array([(z[c] - DATA[c][0]) / DATA[c][1] for c in names]); real_ = (1 + k) / 4 * (1 - k * k) / 4; cs = R.proj(R.c, R.s) + R.proj(R.s, R.c); oc = R.proj(R.c, R.o) + R.proj(R.o, R.c)
    v = lambda a: np.array([float(i == a) for i in range(4)]); s = [np.array([[0, .5], [.5, 0]]), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5])]; at = lambda m, i: np.kron(np.kron(np.eye(2 ** i), m), np.eye(2 ** (3 - i))); P = lambda i, j: .5 * np.eye(16) + 2 * sum(at(m, i) @ at(m, j) for m in s)
    up, dn = np.array([1., 0]), np.array([0, 1.]); sing = (np.kron(up, dn) - np.kron(dn, up)) / math.sqrt(2); X = np.kron(sing, np.kron(up, up)); Y = ((P(1, 2) - P(0, 2)) @ X / math.sqrt(3)).real; S = sum((np.kron(np.kron(np.kron(a, b_), c), d) for a, b_, c, d in ((dn, up, up, up), (up, dn, up, up), (up, up, dn, up))), -3 * np.kron(np.kron(np.kron(up, up), up), dn)) / math.sqrt(12)
    O4 = ((P(1, 3) - P(0, 3)) @ X / math.sqrt(3)).real; J2 = sum(sum(at(m, i) for i in range(4)) @ sum(at(m, i) for i in range(4)) for m in s)
    check('explicit spins: the singlet of 1 and 2 opened by the spin 3 is |y>, by the spin 4 it is |y>/3 and |s> with 2 root(2)/3', all(np.allclose(J2 @ z, 2 * z) and np.isclose(z @ z, 1) for z in (X, Y, S)) and abs(Y @ S) < 1e-12 and np.isclose(Y @ O4, 1 / 3) and np.isclose(abs(S @ O4), 2 * math.sqrt(2) / 3) and np.allclose(P(0, 1) @ Y, Y) and np.allclose(P(0, 1) @ S, S) and np.allclose(P(0, 1) @ X, -X))
    coherent_return(q, Y, S, O4, P(2, 3).real)
    a = (1 - q) + q * (Y @ O4); r = math.sqrt(1 - a * a); check('the mean value is 1 - p/2, and full return gives root(p - p^2/4) for |s>, an angle of 6.6 degrees', np.isclose(a, 1 - p / 2) and np.isclose(r, math.sqrt(p - p * p / 4)) and rd(math.degrees(math.asin(r)), '6.6') and abs(r / math.sqrt(p) / (1 - p / 8) - 1) < 1e-4, f'{a:.5f} {r:.5f}')
    def solve(xy, xs):
        def tex(ye, ym, ytau, ht, k=k, **_): unit = 2 / 3 * (ye + ym + ytau) * R.BARE * real_; o = keep(ye, ym, ytau, ht); return [o[i] + g * h * unit * (-(xy - 1) * oc + (xs - math.sqrt(p)) * cs) for i, (g, h) in enumerate(((1, 1), (-1, math.e)))]
        R.texture = tex
        try: return R.solve()
        finally: R.texture = keep
    chi = lambda o: float((res(o) ** 2).sum()); full = lambda x: solve(1 - 2 / 3 * x, math.sqrt(1 - (1 - 2 / 3 * x) ** 2)); o = full(q); base = solve(1, math.sqrt(p))
    check('the same matrices without the two changes', np.isclose(chi(base), chi(b), atol=1e-6))
    exact = R.solve(**R.first_family())
    close('full return agrees with the independent change of the two matrix elements',
          exact['Vus'], o['Vus'], 1e-8)
    check('full return at M_Z: |V_us| 0.224450 and chi^2 15.5, leading 0.225018',
          rd(exact['Vus'], '0.224450', '0.2245') and rd(chi(exact), '15.5') and rd(b['Vus'], '0.225018'),
          f"{exact['Vus']:.7f} {chi(exact):.2f}, bs {exact['bs']:.2f} cs {exact['cs']:.3f} Vcb {exact['Vcb']:.5f}")
    inp = np.array(R.top_scale()) * [1.0001, .9999, .9995, 1.001, .999]
    lep = np.array(list(R.LEP.values())) * [1.001, .997, 1.002]
    custom = R.solve(initial=inp, leptons=lep, mz=R.MZ * 1.001, **R.first_family())
    close('running with supplied top-scale couplings', custom['at_mt'], inp, 1e-7)
    close('running with supplied lepton couplings', custom['lep_Z'] / lep, np.ones(3), 1.1e-7)
    zero = R.solve(zero_seed=True, **R.first_family())
    close('independence from preliminary light quark seeds, relative shifts',
          [zero[key] / exact[key] for key in ('y_u', 'y_c', 'y_d', 'y_s', 'y_b', 'Vus')],
          np.ones(6), 3e-6)
    f = least_squares(lambda z: res(full(z[0] * q)), [1.], diff_step=1e-3); e = 1 / math.sqrt((f.jac.T @ f.jac)[0, 0]); check('q from the data: 1/q = 99.9(3), with 4n = 100.53', rd(4 * n_ / f.x[0], '99.9') and rd(4 * n_ / f.x[0] ** 2 * e, '0.3') and rd(4 * n_, '100.53'), f'{4 * n_ / f.x[0]:.2f} {4 * n_ / f.x[0] ** 2 * e:.2f}')
    five_ = [[np.kron(np.kron(np.eye(2 ** i), m), np.eye(2 ** (4 - i))) for m in s] for i in range(5)]; P5 = lambda i, j: .5 * np.eye(32) + 2 * sum(a_ @ b_ for a_, b_ in zip(five_[i], five_[j])); T4, F5 = ([sum(five_[i][c] for i in rng_) for c in range(3)] for rng_ in (range(1, 5), range(5)))
    w, vec = np.linalg.eigh(sum(m @ m for m in T4) + 10 * sum(m @ m for m in F5) + 100 * F5[2]); fam = vec[:, np.isclose(w, 59.5)]; on5 = lambda i, j: fam.conj().T @ P5(i, j) @ fam; C = lambda i, j: .5 * (np.eye(3) - on5(i, j)); el = np.linalg.eigh(on5(1, 2) + on5(2, 3) + on5(1, 3))[1][:, -1]; shut = np.linalg.eigh(on5(1, 2))[1][:, 0]
    def partner(accepted): z = {j: accepted[j] / 4 for j in (1, 2, 3)}; return {**z, 4: 1 - sum(z.values())}
    lep_ = partner({j: 1 / n_ for j in (1, 2, 3)}); K = sum(lep_[j] * C(0, j) for j in lep_); check('one of four compared, accepted with 1/n, else the spin 4 stays: K of chapter 13 as a matrix, K_e = 1/2n', fam.shape[1] == 3 and np.allclose(K, .5 * (np.eye(3) - (1 - 1 / n_) * on5(0, 4))) and np.isclose((el.conj() @ K @ el).real, 1 / 2 / n_))
    couple = {3: (1, 2), 4: (1, 2), 1: (3, 4), 2: (3, 4)}; closed = {j: (shut.conj() @ C(*c_) @ shut).real for j, c_ in couple.items()}; held = partner({j: closed[j] / n_ for j in (1, 2, 3)}); check('the vacuum holds the position: the couple without the partner is closed for 3 and 4 and never for 1 and 2, so that 3 has q and 4 has 1 - q', np.allclose([closed[j] for j in (1, 2, 3, 4)], [0, 0, 1, 1]) and np.allclose([held[j] for j in (1, 2, 3, 4)], [0, 0, q, 1 - q]))
    def weaker(z, xy, xs):
        def tex(ye, ym, ytau, ht, k=k, **_): unit = 2 / 3 * (ye + ym + ytau) * R.BARE * real_; o, none = keep(ye, ym, ytau, ht), keep(ye, ym, ytau, ht, link=0., size=0.); return [none[i] + z * (o[i] + g * h * unit * (-(xy - 1) * oc + (xs - math.sqrt(p)) * cs) - none[i]) for i, (g, h) in enumerate(((1, 1), (-1, math.e)))]
        R.texture = tex
        try: return R.solve()
        finally: R.texture = keep
    half = full(2 * q); c_ = 1 - 2 / 3 * q / (1 - 2 * q); lost = weaker(1 - 2 * q, c_, math.sqrt(1 - c_ * c_)); check('only 3 and 4 compared: |V_us| 0.30; an event with 1 or 2 lost: m_b/m_s 55.0, chi^2 135', rd(half['Vus'], '0.30') and rd(lost['bs'], '55.0') and rd(chi(lost), '135') and rd(1 - 2 * q, '0.980'), f"{half['Vus']:.4f} {lost['bs']:.2f} {chi(lost):.1f}")
    five = solve(1 - 5 / 3 * q, math.sqrt(1 - (1 - 5 / 3 * q) ** 2)); three = full(q / (1 - 2 * q)); bare = solve(1 - 2 / 3 * q, 2 * math.sqrt(2) / 3 * q)
    R1 = np.array([[0, 0, 0], [0, 0, 1.], [0, 1, 0]]); base3 = np.array([S, X, Y]); on = lambda i, j: base3 @ P(i, j).real @ base3.T; mean = (1 - 3 * q) * R1 + q * sum(on(j, 3) @ R1 @ on(j, 3) for j in range(3)); check('the exchanges of 4 with 1 and 2 as well: the element is 1 - 5q/3, and |V_us| would be 0.33', np.isclose(mean[1, 2], 1 - 5 / 3 * q) and rd(five['Vus'], '0.33'), f"{mean[1, 2]:.5f} {five['Vus']:.4f}")
    check('the shares of 1 and 2 divided between 3 and 4: chi^2 30; the mean value without the norm: 0.009 and |V_us| 0.02', rd(chi(three), '30') and rd(2 * math.sqrt(2) / 3 * q, '0.009') and rd(bare['Vus'], '0.02'), f"{chi(three):.1f} {bare['Vus']:.4f}")


def corrections(b):
    """the loops at the mass of the right-handed W (Appendix on the renormalization group)"""
    print('-- corrections at M_WR')
    from scipy.integrate import quad
    F = lambda t: 1 / (1 + math.exp(t)); lo = 1e-8; wave = quad(lambda t: F(t), math.log(lo), 60)[0] + .5 + math.log(lo); vertex = quad(lambda t: F(t) * math.exp(2 * t) / (math.exp(t) + lo) ** 2, -60, 60, limit=400)[0] + math.log(lo)
    check('constants with the weight F: 1/2 in the wave function and -1 in the vertex, where the MS-bar scheme has 2 and 0', abs(wave - .5) < 1e-6 and abs(vertex + 1) < 1e-5, f'{wave:.6f} {vertex:.6f}')
    keep = R.texture; T = R.proj(R.minus); one = np.eye(3); yt, S, loop = b['yt_R'], .468, 1 / (16 * math.pi ** 2)
    def parts(c2=1.): u = 3 / 8 - math.log(c2) / 4; v = 1 - math.log(c2); return [loop * z for z in (u * (yt ** 2 - 2 * S * S), -u * 2 * S * S, v * (S * S - yt ** 2), u * (2 * yt ** 2 - 2 * S * S), v * S * S)]
    def solve(c2=1., g=1., **z0):
        q, d, vd, up, vu = parts(c2); A = lambda a: one + a * T
        def tex(ye, ym, ytau, ht, **z): D, U = keep(ye, ym, ytau, ht, **{**z, **z0}); return [g * A(q + vd) @ D @ A(d), ht * T + g * A(q + vu) @ (U - ht * T) @ A(up)]
        R.texture = tex
        try: return R.solve()
        finally: R.texture = keep
    a, n = solve(), solve(math.exp(-1)); same = [k for k in ('y_c', 'cs', 'sl', 'Vus', 'gamma') if abs(a[k] / b[k] - 1) > 2e-4]
    check('the bottom quark is lighter by 0.17%, with M_N in F by 0.30%', rd(-100 * sum(parts()[:3]), '0.17') and rd(-100 * sum(parts(math.exp(-1))[:3]), '0.30') and rd(100 * (1 - a['y_b'] / b['y_b']), '0.17'))
    check('m_b/m_s 54.07, |V_cb| and |V_ub| larger by 0.07%, the others the same, chi^2 12.2', rd(a['bs'], '54.07') and rd(100 * (a['Vcb'] / b['Vcb'] - 1), '0.07') and rd(100 * (a['Vub'] / b['Vub'] - 1), '0.07') and not same and rd(chi2(a), '12.2'), f"{a['bs']:.3f} {chi2(a):.2f} {same}")
    cases = [chi2(solve(**z)) for z in (dict(bare=1.), dict(bottom=5 / 9 * R.BARE), dict(first=1.), dict(bare=1., first=1.))]
    check('one event or two: second route as two 19.5, first route as one 14.1, first family as two 12.6, all as two 13.6', [round(c, 1) for c in cases] == [19.5, 14.1, 12.6, 13.6], str(np.round(cases, 2)))
    g1, g2, g3 = b['g_R'][:3]; s2 = .6 * g1 ** 2 / g2 ** 2; gz = g2 ** 2 / (1 - s2); Q = dict(q=-s2 / 6, u=.5 - 2 * s2 / 3, d=-.5 + s2 / 3); ver = lambda x: abs(loop * gz * Q['q'] * Q[x] * (1 + 3 * math.log((1 - s2) / 2))); wav = lambda x: .75 * loop * gz * Q[x] ** 2
    check('the Z_R, M_Z^2 = 2 M_W^2/(1 - s^2): 0.04% or less between the quark lines and in the wave functions; the gluon 0.9967 for all quarks', max(ver('u'), ver('d')) < 4.5e-4 and max(wav('u'), wav('d')) < 4e-4 and rd(1 - g3 ** 2 / (12 * math.pi ** 2), '0.9967'), f"{100 * ver('u'):.4f} {100 * ver('d'):.4f} {100 * wav('u'):.4f} {100 * wav('d'):.4f}")
    c = solve(g=1 - g3 ** 2 / (12 * math.pi ** 2)); check('the common factor changes no ratio of the quarks', all(abs(c[k] / a[k] - 1) < 2e-4 for k in ('bs', 'cs', 'ud', 'Vus', 'Vcb', 'Vub')))


def block():
    """the block of the unpaired spin u with its eleven spins: a full site (3 A, 3 B) and a site of type L (3 A, 2 B)"""
    print('-- the block with the opposite color and the opposite weak doublet')
    s = [np.array([[0, .5], [.5, 0]], complex), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5]).astype(complex)]; at = lambda o, i: np.kron(np.kron(np.eye(2 ** i), o), np.eye(2 ** (2 - i))); P = lambda i, j: .5 * np.eye(8) + 2 * sum(at(o, i) @ at(o, j) for o in s)
    pair = np.array([0, 1, -1, 0]) / math.sqrt(2); X = {1: np.kron(pair, [1., 0]), -1: np.kron(pair, [0, 1.])}; Y = {m: ((P(1, 2) - P(0, 2)) @ X[m] / math.sqrt(3)).real for m in X}; way = [X, Y]
    A = [[(np.kron(way[a][1], way[l][-1]) - np.kron(way[a][-1], way[l][1])) / math.sqrt(2) for l in range(2)] for a in range(2)]; states = np.array([np.kron(A[a][l], np.kron(way[c][1], pair)) for a in range(2) for c in range(2) for l in range(2)])
    swap = lambda i, j: (states @ np.swapaxes(states.reshape((8,) + (2,) * 11), 1 + i, 1 + j).reshape(8, -1).T).real; r, I = np.diag([-1., 1.]), np.eye(2); k3 = lambda x, y, z: np.kron(np.kron(x, y), z)
    PA, PB, PL = swap(0, 1), swap(6, 7), swap(3, 4)
    check('eight internal states; an exchange in the full site leaves the doublet, one of two A spins of the site L reflects the doublet alone', np.linalg.matrix_rank(states) == 8 and np.allclose(PA, k3(r, I, I)) and np.allclose(PB, k3(I, r, I)) and np.allclose(PL, k3(I, I, r)))
    v = states.reshape(8, 64, 32); rho = [np.einsum('xb,xc->bc', z, z) for z in v]; check('the B spins are the same for both states of the doublet', all(np.allclose(rho[2 * i], rho[2 * i + 1]) for i in range(4)))
    om = np.eye(2).reshape(4) / math.sqrt(2); w, e = np.linalg.eigh(np.eye(4) - np.outer(om, om)); colors = e[:, w > .5].T
    def whole(c): return np.array([[np.kron(z, np.eye(2)[1 - i]) * (1 - 2 * i) for i in range(2)] for z in c]) / math.sqrt(2 * len(c))
    mean = lambda c, O: np.einsum('cia,ab,cib->', whole(c), O, whole(c)); shut = (np.eye(8) - PA) @ (np.eye(8) - PB) / 4
    check('quark and block in a singlet of color and isospin: two closed pairs 1/6, a lepton 1/2; the exchange of a pair -1/3 and 1', all(np.isclose(p, q) for p, q in ((mean(colors, shut), 1 / 6), (mean([om], shut), .5), (mean(colors, PA @ PB), -1 / 3), (mean([om], PA @ PB), 1))))
    check('with the doublet on the same three pairs the mean value of an exchange would be 0', np.isclose(np.trace(np.kron(r, r)), 0))


def event():
    """the event of the mixing with explicit spins: four spins and the surroundings, and the site with its exterior"""
    print('-- the event of the mixing')
    S = [np.array([[0, .5], [.5, 0]], complex), np.array([[0, -.5j], [.5j, 0]]), np.diag([.5, -.5]).astype(complex)]; at = lambda o, i: np.kron(np.kron(np.eye(2 ** i), o), np.eye(2 ** (3 - i))); sp = [[at(o, i) for o in S] for i in range(4)]; one = np.eye(16); T = [sum(q[c] for q in sp) for c in range(3)]
    P = lambda i, j: .5 * one + 2 * sum(sp[i][c] @ sp[j][c] for c in range(3)); w, v = np.linalg.eigh(sum(t @ t for t in T) + 1e-3 * T[2]); pairs_ = []
    for m in (1, 0, -1):
        F = v[:, np.isclose(w, 2 + 1e-3 * m)]; r = lambda q: F.conj().T @ q @ F; s_ = F @ np.linalg.eigh(r(P(0, 1) + P(1, 2) + P(0, 2)))[1][:, -1]; x_ = F @ np.linalg.eigh(r(P(0, 1)))[1][:, 0]; z = s_.conj() @ P(0, 3) @ x_; pairs_.append((s_ * z / abs(z), x_))
    el = lambda A: sum(p.conj() @ A @ q for p, q in pairs_) / 3                                      # the part that does not act on the spin of the quark
    group = [one]
    for _ in range(3): group = list({tuple(np.round((P(i, j) @ g).real, 6).ravel()): P(i, j) @ g for g in group + [one] for i, j in itertools.combinations(range(4), 2)}.values()) + group
    group = list({tuple(np.round(g.real, 6).ravel()): g for g in group}.values()); got = {round(abs(el(g)), 6) for g in group}; check('24 permutations of the four spins: the element between |x> and |s> is 0 or root(2/3)', len(group) == 24 and got == {0., round(math.sqrt(2 / 3), 6)}, f'{len(group)} {got}')
    def around(n, a):
        j = (n - 1) / 2; m = np.arange(j, -j - 1, -1); u = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1); J = [(u + u.T) / 2 + 0j, (u - u.T) / 2j, np.diag(m) + 0j]; return (np.eye(16 * n) + 4 * sum(np.kron((sp[a] if a < 4 else T)[c], J[c]) for c in range(3))) / n
    back = lambda W, n: np.trace(W.reshape(16, n, 16, n), axis1=1, axis2=3) / n; good = True; U1 = (one + 1j / 3 * P(0, 1)) / math.sqrt(2)
    for n in (3, 8, 25):
        I = np.eye(n); good &= all(np.allclose(back(np.kron(A, I) @ around(n, a) @ np.kron(B, I), n), A @ B / n) for A, B in ((P(0, 3), one), (one, P(1, 3)), (U1 @ P(0, 3), U1)) for a in range(4))
    check('one reading of the surroundings gives 1/n at every place and for every n; with both half exchanges 0.4536/n', good and rd(abs(el(U1 @ P(0, 3) @ U1)), '0.4536') and np.isclose(abs(el(U1 @ P(0, 3) @ U1)), 5 / 9 * math.sqrt(2 / 3)))
    A = np.linalg.inv(np.array([[1 / 3, 1 / 27], [1 / 5, 1 / 125]])); Sg = {n: [around(n, a) for a in range(5)] for n in (3, 5)}; Pn = {n: [np.eye(16 * n)] + [np.kron(P(i, j), np.eye(n)) for i, j in itertools.combinations(range(4), 2)] for n in (3, 5)}; lead = set()
    for a, b_, c in itertools.product(range(5), repeat=3):
        for q in range(7):
            for place in (0, 1): lead.add(round(abs(A[0] @ np.array([el(back((Sg[n][a] @ Pn[n][q] @ Sg[n][b_] @ Sg[n][c]) if place == 0 else (Sg[n][a] @ Sg[n][b_] @ Pn[n][q] @ Sg[n][c]), n)) for n in (3, 5)])), 5))
    unit = math.sqrt(2 / 3) / 3; asks = [.6425 / h for h in (1, math.sqrt(5 / 9), 5 / 9)]; check('three readings: multiples of root(2/3)/3 in 1/n, none within 5% of what the data ask', all(abs(q / unit - round(q / unit)) < 1e-3 for q in lead) and min(abs(q / z - 1) for q in lead for z in asks) > .05, f'{[round(q / unit) for q in sorted(lead)]}')
    s0, s1, s2, s3 = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]); quark = sum(np.kron(m.reshape(4), np.eye(3)[i]) for i, m in enumerate((s1, s2, s3))) / math.sqrt(6); lepton = np.kron(s0.reshape(4), [1, 0, 0]) / math.sqrt(2); good = True; I12 = np.eye(12)
    for t in np.linspace(0, 3, 7):
        r = math.cos(t) * s3 + math.sin(t) * s1; a, b_ = np.kron(np.kron(r, s0), np.eye(3)), np.kron(np.kron(s0, r), np.eye(3)); E = (I12 - a) @ (I12 - b_) / 4; other = a @ b_ @ quark + quark / 3; n_ = np.linalg.norm(other)
        good &= np.allclose(a @ b_ @ lepton, lepton) and np.isclose(np.vdot(lepton, E @ lepton), .5) and np.isclose(np.vdot(quark, E @ quark), 1 / 6) and np.isclose(n_, math.sqrt(8 / 9)) and np.isclose(abs(np.vdot(other / n_, E @ quark)), math.sqrt(8 / 9) / 4)
    check('the site: the exchange leaves a quark with kappa and changes it with root(1 - kappa^2), the projector goes over with 1/4 root(1 - kappa^2); a lepton stays', good)
    a, b_ = np.array([1., 0]), np.array([0, 1.]); good = True
    for n in (3, 4, 5, 6):
        v = np.array([1.])
        for i in range(n): v = np.kron(v, b_ if i else a)
        v = v.reshape((2,) * n); w_ = (v + sum(np.swapaxes(v, 0, k_) for k_ in range(1, n))) / n; norm = np.linalg.norm(w_); good &= np.isclose(norm**2, 1 / n) and np.isclose(w_[(1,) * n], 0) and np.isclose((w_ * v).sum() / norm, 1 / math.sqrt(n)) and all(np.allclose(np.swapaxes(w_, i, j), w_) for i, j in itertools.combinations(range(n), 2))
    check('one of n blocks replaced: accepted with 1/n, invariant, orthogonal to the original state, overlap 1/root(n) with the state before', good)



def new_space():
    """the lemma on new space, and the signs of the two CP phases in the mirror image"""
    print('-- new space finds the case of the old one')
    from scipy.optimize import linprog
    def most(cases, n, eps):                                            # the largest probability that a new set differs from an old one, over all distributions that no exchange changes
        states = list(itertools.product(range(cases), repeat=n)); kinds = sorted({tuple(sorted(x)) for x in states}); at = {k: i for i, k in enumerate(kinds)}
        size = np.bincount([at[tuple(sorted(x))] for x in states]); row = np.bincount([at[tuple(sorted(x))] for x in states if x[0] != x[1]], minlength=len(kinds)) / size
        last = np.bincount([at[tuple(sorted(x))] for x in states if x[0] != x[-1]], minlength=len(kinds)) / size
        return -linprog(-last, A_eq=[np.ones(len(kinds)), row], b_eq=[1, eps], bounds=(0, 1), method='highs').fun
    check('six cases, two to four old sets that agree: a new set that can be exchanged with them never differs; with a difference of 1% it has 1%', all(most(6, n, 0) < 1e-9 for n in (3, 4, 5)) and np.isclose(most(6, 4, .01), .01))
    check('the first patch contains 5e8 free spins', 4.4e8 < 973.4 ** 3 / 2 < 5.4e8, f'{973.4 ** 3 / 2:.1e}')
    w = np.exp(2j * np.pi / 3); F = np.array([[1, 1, 1], [1, w, w * w], [1, w * w, w]]) / math.sqrt(3); B = lambda m: F @ m @ F.conj().T; r = np.eye(3)[[1, 0, 2]]; mir = lambda m: r @ m.conj() @ r.T
    yd = B(np.array([[.00147, .00303, .00303], [.00303, .01858, .03715j], [.00303, -.03715j, .861]])); yu = B(np.array([[.00073, -.00822, -.00822], [-.00822, .20199, -.10100j], [-.00822, .10100j, 60.8]])); me = B(np.diag([.0003, .06, 1.]))
    xi, eta = .5 + math.sqrt(3) / 4 / math.sqrt(2), 1 - math.sqrt(3) / 2 / math.sqrt(2); mn = np.array([[xi, -.25, -xi], [-.25, eta, .25], [-xi, .25, xi]])
    vec = lambda m: np.linalg.eigh(m @ m.conj().T)[1]; J = lambda v: np.imag(v[0, 0] * v[1, 1] * np.conj(v[0, 1]) * np.conj(v[1, 0]))
    both = lambda a, b, c, d: (J(vec(a).conj().T @ vec(b)), J(vec(c).conj().T @ np.linalg.eigh(d)[1])); q, l = both(yu, yd, me, mn); q_, l_ = both(mir(yu), mir(yd), mir(me), mir(mn).real)
    check('J of the quarks positive with J of the leptons negative (gamma > 0 with delta = 270 degrees), and both reversed in the mirror image', q > 0 > l and np.isclose(q, -q_) and np.isclose(l, -l_), f'{q:.2e} {l:.4f}')


if __name__ == '__main__':
    spins()
    colors()
    singlet_colors()
    open_block()
    bonds()
    vacuum_states()
    labels()
    moved()
    pairs()
    b = results()
    routes(b)
    strong(b)
    other_exchanges()
    every_pattern()
    two_cases()
    together()
    before_inflation(b)
    one_process(b)
    once(b)
    norm(b)
    corrections(b)
    block()
    event()
    new_space()
    _c = 1.0032 / 6; _o = _c * .25 * (8 / 9) * math.sqrt(2 / 3) / math.sqrt(16 * math.pi); check('an element at the limit of positivity in one event needs a term on |s> as large as the coupling of the electron', abs(_o**2 / (_c * (10 / 9) / 4) / 3.96e-4 - 1) < .03)
    print(f'\n{done[0]} of {done[1]}')
