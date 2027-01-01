"""The matrices of chapter 14 and their renormalization group, used by chapter_check.py and figures.py: python3 running.py prints the results (seconds).

Input: the gauge and top couplings at the top mass (Buttazzo et al. 2013), the running charged-lepton Yukawa couplings at M_Z, the scales M_R and M_G.
Standard Model at two loops with full 3x3 matrices between M_Z and M_R, SU(3) x SU(2)_L x SU(2)_R x U(1)_B-L with one real bidoublet between M_R and M_G.
solve() uses the leading opening and the rounded SITE threshold for the historical tests.
returned() uses the completed amplitudes and the finite SITE_FINITE threshold for the
comparison in the chapter. returned(right=True) also inserts the finite correction at M_R. Matrices have the left-handed index first."""
import math, os, sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); from memo import kept

K = 1 / (16 * math.pi**2); E = math.e
MZ, MT = 91.1876, 172.60
MPL, u = 1.220890e19, 4 * math.sqrt(math.pi) / 3
MG, MR = MPL / u**7, math.sqrt(E / 3) * MPL / u**22
EPS = 1 / (8 * math.pi); BARE = (1 - EPS**2)**-2                 # the unit of the second route and of the first family, whose two chiralities are one event (chapter 13)
SITE = .9957                                                     # quark over lepton couplings at M_G from the thresholds, chapter 12: 1 - (5/2) g^2/16 pi^2
LEP = dict(e=2.77713e-6, mu=5.85042e-4, tau=.99378e-2)          # at M_Z, SM MS-bar

s = np.ones(3) / math.sqrt(3); c = np.array([1, -1, 0]) / math.sqrt(2); o = np.array([1, 1, -2]) / math.sqrt(6)
minus = (c - 1j * o) / math.sqrt(2); plus = minus.conj()
proj = lambda a, b=None: np.outer(a, (a if b is None else b).conj())
P = proj(o) - proj(c)                                            # exchange of the first two families on the doublet


def first_family(return_amplitude=1., q=EPS / 4):
    """Coefficients of the real symmetric opening at M_G, for solve(**first_family()).

    Full coherent return is an effective rule. The optional real overlap with
    the returned s state scales the amplitude, so its square is the fraction
    of the orthogonal weight returned. q is the partner probability.
    """
    if not (0 <= return_amplitude <= 1 and 0 <= q <= 1):
        raise ValueError('return_amplitude and q must lie in [0, 1]')
    p = 4 * q / 3
    return dict(xy=1 - p / 2, xs=return_amplitude * math.sqrt(p * (1 - p / 4)))


def texture(ye, ym, ytau, ht, k=-1 / 3, e=E, link=1 / (4 * math.sqrt(math.pi)), size=None, down=.5, up=.25, bottom=None, phase=None, bare=BARE, first=BARE, xy=1., xs=None, return_cosine=None, right_threshold=None):
    """Y_d and Y_u at M_G. k = -(B - L) of a quark, ht the coefficient of the heavy up-type state.
    The leading numerical example uses (xy, xs) = (1, sqrt(p)). Supplying
    xs overrides link. Only the symmetric real part of this opening changes.
    """
    unit = 2 / 3 * (ye + ym + ytau) * bare; size = (1 + k) / 4 if size is None else size; k2 = k if phase is None else phase
    if return_cosine is not None:
        if xy != 1. and xy != return_cosine:
            raise ValueError('conflicting values of xy and return_cosine')
        xy = return_cosine
    if xs is None: xs = link * math.sqrt(2 / 3)
    out = []
    for sign, heavy, tie, light in ((-1, (bottom or (1 + k * k) / 2) * ytau, 1, down * e * e * ye * first), (1, ht, e, up * e * e * ye * first)):
        r = (c + sign * o) / math.sqrt(2)                        # end point of the transition: odd +- even state
        p = (r - 1j * k2 * (P @ r)) / math.sqrt(2)               # half an exchange, of which a quark keeps k
        m = size * proj(p); join = (o @ m @ c).real
        m = m + (xy - 1) * join * (proj(c, o) + proj(o, c))
        m = m - xs * join * (proj(c, s) + proj(s, c))
        out.append(heavy * proj(minus) + tie * unit * m + light * proj(s))
    if right_threshold is not None:
        # External-leg and vertex factors, evaluated in the unperturbed run.
        yt = right_threshold
        wave,vertex = K*3/8,K
        common = wave*(yt**2-2*.468**2)
        T = proj(minus)
        def A(weight):
            return np.eye(3)+weight*T
        D,U = out
        out[0] = A(common+vertex*(.468**2-yt**2)) @ D @ A(-2*wave*.468**2)
        out[1] = ht*T + A(common+vertex*.468**2) @ (U-ht*T) @ A(2*wave*(yt**2-.468**2))
    return out


def rge(_, x):
    """d/dt of g1, g2, g3, lambda and the matrices M_u, M_d, M_e (left index first), two loops; Machacek and Vaughn, Luo and Xiao. V = lambda |H|^4"""
    g, l = x[:3].real, x[3].real; U, D, L = (x[4 + 9 * i:13 + 9 * i].reshape(3, 3) for i in range(3)); a, b, q = g * g
    Hu, Hd, He = (m @ m.conj().T for m in (U, D, L)); tr = lambda m: np.trace(m).real; one = np.eye(3)
    T = tr(3 * Hu + 3 * Hd + He)
    dg = g**3 * K * (np.array([4.1, -19 / 6, -7]) + K * (np.array([[3.98, 2.7, 8.8], [.9, 35 / 6, 12], [1.1, 4.5, -26]]) @ (g * g)
                     - np.array([1.7, 1.5, 2]) * tr(Hu) - np.array([.5, 1.5, 2]) * tr(Hd) - np.array([1.5, .5, 0]) * tr(He)))
    chi = 9 / 4 * tr(3 * Hu @ Hu + 3 * Hd @ Hd + He @ He - 2 / 3 * Hu @ Hd); m = 2 * l
    Y4 = (.85 * a + 2.25 * b + 8 * q) * tr(Hu) + (.25 * a + 2.25 * b + 8 * q) * tr(Hd) + .75 * (a + b) * tr(He); com = -chi + 1.5 * m * m + 2.5 * Y4
    Bu = K * (1.5 * (Hu - Hd) + (T - .85 * a - 2.25 * b - 8 * q) * one) + K * K * (1.5 * Hu @ Hu - Hd @ Hu - .25 * Hu @ Hd + 2.75 * Hd @ Hd + T * (1.25 * Hd - 2.25 * Hu) - 6 * m * Hu
        + (223 / 80 * a + 135 / 16 * b + 16 * q) * Hu - (43 / 80 * a - 9 / 16 * b + 16 * q) * Hd + (com + 1187 / 600 * a * a - .45 * a * b + 19 / 15 * a * q - 5.75 * b * b + 9 * b * q - 108 * q * q) * one)
    Bd = K * (1.5 * (Hd - Hu) + (T - .25 * a - 2.25 * b - 8 * q) * one) + K * K * (1.5 * Hd @ Hd - Hu @ Hd - .25 * Hd @ Hu + 2.75 * Hu @ Hu + T * (1.25 * Hu - 2.25 * Hd) - 6 * m * Hd
        + (187 / 80 * a + 135 / 16 * b + 16 * q) * Hd - (79 / 80 * a - 9 / 16 * b + 16 * q) * Hu + (com - 127 / 600 * a * a - 1.35 * a * b + 31 / 15 * a * q - 5.75 * b * b + 9 * b * q - 108 * q * q) * one)
    Be = K * (1.5 * He + (T - 2.25 * (a + b)) * one) + K * K * (1.5 * He @ He - 2.25 * T * He - 6 * m * He + (387 / 80 * a + 135 / 16 * b) * He
        + (com + 1371 / 200 * a * a + 1.35 * a * b - 5.75 * b * b) * one)
    ay = .6 * a; dl = K * (24 * l * l + 4 * l * T - 2 * tr(3 * Hu @ Hu + 3 * Hd @ Hd + He @ He) - 3 * l * (3 * b + ay) + 3 / 8 * (2 * b * b + (b + ay)**2))
    return np.r_[dg, dl, (Bu @ U).ravel(), (Bd @ D).ravel(), (Be @ L).ravel()].astype(complex)


@kept(lambda: state())
def end(x, a, b): return solve_ivp(rge, [math.log(a), math.log(b)], np.asarray(x, complex), rtol=1e-9, atol=1e-14, method='DOP853').y[:, -1]


def run(x, a, b, dense=False):
    return solve_ivp(rge, [math.log(a), math.log(b)], np.asarray(x, complex), rtol=1e-9, atol=1e-14, method='DOP853', dense_output=True).sol if dense else end(np.asarray(x, complex), a, b)


def top_scale(mt=MT, strong=.1180, mw=80.3625, mh=125.13):
    """g1, g2, g3, lambda, y_t in the MS-bar scheme at the top mass: Buttazzo et al. 2013, eqs. 58-62"""
    a, h, b_, w = mt - 173.34, mh - 125.15, (strong - .1184) / .0007, (mw - 80.384) / .014
    return [math.sqrt(5 / 3) * (.35830 + .00011 * a - .00020 * w), .64779 + .00004 * a + .00011 * w, 1.1666 + .00314 * b_ - .00046 * a, .12604 + .00206 * h - .00004 * a, .93690 + .00556 * a - .00042 * b_]


def quark_lepton_factor(gr):
    """quark over lepton Yukawa coupling at M_R divided by that at M_G: exp of K int (8 g_3^2 - 2 g_BL^2) dt, LR model at two loops (gauge part), one real bidoublet"""
    a, b, q = gr**2
    inv = 4 * math.pi * np.array([(1 / a - .6 / b) / .4, 1 / b, 1 / b, 1 / q])
    one = np.array([4, -19 / 6, -19 / 6, -7]); two = np.array([[3.5, 4.5, 4.5, 4], [1.5, 35 / 6, 1.5, 12], [1.5, 1.5, 35 / 6, 12], [.5, 4.5, 4.5, -26]])
    f = lambda t, y: np.r_[-(one + two @ (1 / y[:4]) / (4 * math.pi)) / (2 * math.pi), K * 4 * math.pi * (8 / y[3] - 2 / y[0]) + 108 * K * K * (4 * math.pi / y[3])**2]
    r = solve_ivp(f, [math.log(MR), math.log(MG)], np.r_[inv, 0], rtol=1e-10, atol=1e-12)
    return math.exp(r.y[4, -1]), r.y[:4, -1]


def ckm(U, D):
    # Forming Y Y† squares the condition number and loses digits of y_u.
    # Columns of the left singular matrices run from heavy to light.
    vu, yu, _ = np.linalg.svd(U)
    vd, yd, _ = np.linalg.svd(D)
    V = vu[:, ::-1].conj().T @ vd[:, ::-1]
    ang = lambda a, b, p, q: abs(math.degrees(np.angle(-a * b.conjugate() / (p * q.conjugate()))))
    return yu[::-1], yd[::-1], dict(Vus=abs(V[0, 1]), Vcb=abs(V[1, 2]), Vub=abs(V[0, 2]), VtdVts=abs(V[2, 0] / V[2, 1]), gamma=ang(V[0, 0], V[0, 2], V[1, 0], V[1, 2]),
        beta=ang(V[1, 0], V[1, 2], V[2, 0], V[2, 2]), alpha=ang(V[2, 0], V[2, 2], V[0, 0], V[0, 2]), J=(V[0, 1] * V[1, 2] * V[0, 2].conj() * V[1, 1].conj()).imag)


def state():
    """the constants as they are now; with another function in the place of one of this file nothing is kept"""
    assert all(globals()[k] is v for k, v in OWN.items()); return sorted((k, repr(v)) for k, v in globals().items() if isinstance(v, (int, float, dict)) and k != 'OWN' and k[0] != '_')


@kept(state)
def solve(factor=SITE, mt=MT, strong=.1180, initial=None, leptons=None, mz=MZ, zero_seed=False, **rule):
    """Shoot on the couplings at M_R. factor is the threshold factor at M_G.

    Optional initial = (sqrt(5/3) g_Y, g_2, g_3, lambda, y_t) at mt supersedes
    top_scale(mt, strong). Optional leptons = (y_e, y_mu, y_tau) at mz replaces
    the measured LEP inputs. Both sets are running MS-bar couplings. zero_seed
    sets all five light quark Yukawas to zero for the preliminary upward
    integration. The downward integrations always use the model matrices.
    """
    x0 = np.asarray(top_scale(mt, strong) if initial is None else initial, float)
    target = np.asarray(tuple(LEP.values()) if leptons is None else leptons, float)
    if x0.shape != (5,) or target.shape != (3,) or not 0 < mz < mt < MR:
        raise ValueError('need five initial couplings, three lepton couplings and 0 < mz < mt < MR')
    yt = x0[4]
    diag = lambda *v: np.diag(v).astype(complex)
    up_seed = diag(0, 0, yt) if zero_seed else diag(7e-6, 3.5e-3, yt)
    down_seed = diag(0, 0, 0) if zero_seed else diag(1.5e-5, 3e-4, 1.6e-2)
    start = np.r_[x0[:4], up_seed.ravel(), down_seed.ravel(), diag(*target).ravel()]
    up = run(start, mt, MR)
    lep = np.array([abs(up[22]), abs(up[26]), abs(up[30])]); gl = up[:4].real; ht = abs(up[12])
    for _ in range(40):
        F, inv = quark_lepton_factor(gl[:3]); F *= factor
        D, U = texture(*(F * lep), 1., **rule); rest = U - proj(minus)
        # Unequal left and right threshold factors can break Hermiticity.
        largest = (lambda a: np.linalg.eigvalsh(a)[-1]) if np.allclose(rest,rest.conj().T,rtol=0,atol=1.e-14) else (lambda a: np.linalg.svd(a,compute_uv=False)[0])
        h = brentq(lambda z: largest(z * proj(minus) + rest) - ht, .5 * ht, 1.5 * ht); U = h * proj(minus) + rest
        L = lep[0] * proj(s) + lep[1] * proj(plus) + lep[2] * proj(minus)
        sol = run(np.r_[gl, U.ravel(), D.ravel(), L.ravel()], MR, mz, dense=True)
        at_t, at_z = sol(math.log(mt)), sol(math.log(mz))
        le = np.linalg.svd(at_z[22:31].reshape(3, 3), compute_uv=False)[::-1]; t_ = np.linalg.svd(at_t[4:13].reshape(3, 3), compute_uv=False)[0]
        r = np.r_[target / le, yt / t_]
        lep, ht = lep * r[:3], ht * r[3]; low = at_t[:4].real; want = np.array(x0[:4])
        gl = np.r_[(gl[:3]**-2. + want[:3]**-2. - low[:3]**-2.)**-.5, gl[3] + .3 * (want[3] - low[3])]     # 1/g^2 shifts by the same amount at both ends
        if max(abs(r - 1).max(), abs(want - low).max()) < 1e-7: break
    else:
        raise RuntimeError('quark running failed to match the supplied boundary conditions')
    yu, yd, mix = ckm(at_z[4:13].reshape(3, 3), at_z[13:22].reshape(3, 3))
    det = np.angle(np.linalg.det(at_z[4:13].reshape(3, 3) / yu[2])) + np.angle(np.linalg.det(at_z[13:22].reshape(3, 3) / yd[2]))
    o_ = dict(zip(('y_u', 'y_c', 'y_t'), yu)); o_.update(zip(('y_d', 'y_s', 'y_b'), yd)); o_.update(mix, arg_det=det, F=F, inv=inv, yt_R=ht, lep_R=lep, at_R=(U, D), g_R=gl)
    o_.update(cs=yu[1] / yd[1], bs=yd[2] / yd[1], sl=2 * yd[1] / (yu[0] + yd[0]), ud=yu[0] / yd[0],
              at_mt=np.r_[low, t_], lep_Z=le)
    return o_


# The leading comparison retains its original thresholds for the tests of
# alternative textures. The complete comparison includes the six-vector log.
N2 = 128*math.pi**2/27
SIX = .966
SITE_FINITE = 1 - (2.5 - 6*math.log(SIX))/(4*math.pi*N2)


def returned(factor=SITE_FINITE, p=1/(24*math.pi), complete=True, right=False):
    """Evolve both matrices, including the coherent return of the record."""
    a, b = (1-p/2, math.sqrt(p-p*p/4)) if complete else (1.,math.sqrt(p))
    if complete:
        assert abs(a*a+b*b-1)<1e-14
    rule = dict(link=b*math.sqrt(3/2), return_cosine=a)
    if right:
        rule['right_threshold'] = solve(factor=factor, **rule)['yt_R']
    result = solve(factor=factor, **rule).copy()
    ell = result['lep_R']
    d = np.linalg.eigvalsh(texture(*ell, 1., link=rule['link'], return_cosine=a)[0])
    result.update(double=ell[1]*d[0]/(ell[0]*d[1]), sin2b=math.sin(math.radians(2*result['beta'])),
                  tau_b=ell[2]/d[2],mu_s=ell[1]/d[1],d_e=d[0]/ell[0])
    return result


OWN = {k: v for k, v in globals().items() if callable(v) and k[0] != '_'}


if __name__ == '__main__':
    print(f'M_G = {MG:.3e} GeV, M_R = {MR:.3e} GeV')
    data = dict(y_t=(.967, .004), y_b=(1.630e-2, .009e-2), y_c=(3.56e-3, .06e-3), y_s=(3.06e-4, .04e-4), y_d=(1.54e-5, .02e-5), y_u=(7.04e-6, .15e-6), Vus=(.22517, .00068), Vcb=(.04189, .00069),
                Vub=(.003763, .000088), VtdVts=(.207, .0032), gamma=(66.4, 2.8), beta=(22.6, .45), alpha=(84.1, 3.7))
    a = returned()
    print(f"quark-lepton factor {a['F']:.4f}, 1/alpha at M_G (B-L, L, R, 3): {np.round(a['inv'], 2)}, y_t(M_R) = {a['yt_R']:.4f}, g_2(M_R)/sqrt2 = {a['g_R'][1] / math.sqrt(2):.4f}")
    for k, (m, e) in data.items(): print(f'{k:7s} {a[k]:.4g}   measured {m:.4g} +- {e:.2g}   pull {(a[k] - m) / e:+.1f}')
    print(f"m_c/m_s {a['cs']:.3f}  m_b/m_s {a['bs']:.2f}  2m_s/(m_u+m_d) {a['sl']:.2f}  m_u/m_d {a['ud']:.4f}  J {a['J']:.3e}  arg det {a['arg_det']:.1e}")
