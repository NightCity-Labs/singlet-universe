"""Solve chapters 8 and 11–14 together, then propagate to chapters 15–19.

Run with OPENBLAS_NUM_THREADS=1 python3 rules/linked.py --scan --plasma.
No optimization against experimental targets.
"""
import argparse
from dataclasses import dataclass
import importlib.util
import json
from math import exp, log, pi, sin, sqrt, radians
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'shared/couplings'), str(ROOT/'chapters/14_quarks')]
import couplings as cp
import missing_states_derived as ms
import running as quarks
import weak_scale as weak

K = cp.K
MP = 1.220890e19
U = 4*sqrt(pi)/3
M3, M4, MW = (MP/U**k for k in (7, 15, 46))
N2 = 128*pi**2/27
MN = MP / (sqrt(3)*U**22)
MR = sqrt(np.e)*MN
UNIT = MP / (3*U**45*16*pi)
X, R = log(M3), log(MR)
NU_PROJECTION = ((10+sqrt(3)) + (sqrt(2)-1)*(10-sqrt(3)))/24
assert np.allclose([M3, MR], [quarks.MG, quarks.MR], rtol=2e-15, atol=0)


@dataclass(frozen=True)
class Prescription:
    # None imposes the condensate relation. A number fixes the moment instead.
    cq: float | None = None
    d_cond: float = 0.
    d_high: float = 0.
    d_jump: float = 0.
    d_diff: float = 0.
    d_top: float = 0.
    extra: tuple = (0., 0., 0., 0.)
    six: float = ms.SIX
    turned: float = 4/3
    edge: float = 1.
    overlap: float = 1.
    leading: bool = False
    project: bool = True
    fixed_unit: bool = False
    fixed_qed: bool = False
    loops: int = 3
    method: str = 'DOP853'
    tol: float = 2.e-10


def high(p):
    """Determine the remaining common Yukawa threshold without SM data."""
    delta = ms.gauge(p.turned, p.edge, p.six) - np.array(p.extra)
    diff = 2.5 - 6*log(p.six) + p.d_diff
    def run(c):
        return cp.down([R, X, N2], gauge=np.array([4, 0, 0, 1])*ms.T-delta,
                       leptoquark=(c, c+diff), quartic=p.d_high, leptons=False)
    def residual(c):
        b = run(c)(R)
        return b[6] - ms.quartic_from_the_condensate(
            dict(gB=b[0], gR=b[2], yq=b[4])) - p.d_cond
    c = brentq(residual, -10., 20., xtol=1.e-11) if p.cq is None else p.cq
    lr = run(c)
    def slope(t):
        gb, _, _, g3 = lr(t)[:4]
        return K*(8*g3*g3-2*gb*gb) + 108*K*K*g3**4
    factor = (1 - diff/(4*pi*N2)) * exp(quad(slope, R, X)[0])
    return lr, factor, dict(cq=c, c1=c+diff, quartic_residual=residual(c),
                            d_residual_dc=(residual(c+.01)-residual(c-.01))/.02)


def singular(y):
    return np.linalg.svd(y, compute_uv=False)[::-1]


def matrices(x):
    return x[4:].reshape(3, 3, 3)


def spectrum(x):
    up, down, lep = (singular(m) for m in matrices(x))
    return np.r_[x[:3].real, up[2], down[2], lep[2], x[3].real], up[1], lep


def initial(p, b, factor, lep, v):
    """At R, impose the trace on the common state before diagonalization."""
    gb, gl, gr, gs, q, y1, lam = b
    g1 = sqrt(4*pi/(.6*cp.inverse(gr)+.4*cp.inverse(gb)-1.2*ms.T))
    rule = {} if p.leading else quarks.first_family(p.overlap)
    down, rest = quarks.texture(*(lep*factor), 0., **rule)
    t = quarks.minus
    def tt(m):
        return np.vdot(t, m@t).real
    nu = sqrt(2)*UNIT*sqrt(1+1/sqrt(2))/v
    target = 4*y1*(1-4/3*K*gs**2)
    top_corr = (1+ms.LOOPS)*(1+p.d_top)
    if p.project:
        utt = (target - 3*tt(down) - lep[2] - NU_PROJECTION*nu)*top_corr/3
        h = utt - tt(rest)
    else:
        goal = (target - 3*singular(down)[2] - lep[2] - nu)*top_corr/3
        h = brentq(lambda z: singular(rest + z*quarks.proj(t))[2]-goal, .1, 1.)
    up = rest + h*quarks.proj(t)
    top = singular(up)[2]
    jump = -6*K*(top**2-q**2)*top**2 + p.d_jump
    ell = sum(y*quarks.proj(a) for y, a in zip(lep, (quarks.s, quarks.plus, t)))
    x = np.r_[g1, gl, gs, lam+jump, up.ravel(), down.ravel(), ell.ravel()]
    info = dict(yt=top, yb=singular(down)[2], ytau=lep[2], yq=q, y1=y1,
                utt=tt(up), dtt=tt(down), ntt=NU_PROJECTION*nu, nu3=nu,
                lambda_plus=lam, jump=jump, lambda_minus=lam+jump,
                trace_residual=3*tt(up)/top_corr+3*tt(down)+lep[2]+NU_PROJECTION*nu-target)
    return x, info


def beta(t, x, loops):
    """Full matrix evolution at two loops with ch. 12 higher orders added once.

    Ch. 14 has one-loop lambda. Add the ch. 12 terms starting at two.
    At three loops give all quarks the common pure QCD term, then apply
    the rest of the ch. 12 top correction to the largest singular mode only.
    """
    dx = quarks.rge(t, x)
    up, down, lep = matrices(x)
    left, sv, right = np.linalg.svd(up)
    z = np.r_[x[:3].real, sv[0], singular(down)[2], singular(lep)[2], x[3].real]
    dx[3] += cp.sm_slope(t, z, loops)[6] - cp.sm_slope(t, z, 1)[6]
    if loops == 3:
        a, b, c, top2 = z[:4]**2
        dg1, dg2, dg3, dt, _ = cp.third(a, b, c, top2, z[6])
        dx[:3] += np.array([dg1, dg2, dg3])/z[:3]
        colour = -619.35 * K**3 * c**3
        du, dd, _ = matrices(dx)
        du += colour*up + (dt/sv[0]-colour*sv[0])*np.outer(left[:, 0], right[0])
        dd += colour*down
    return dx


def solve(p=Prescription(), seed=1., downstream=False, plasma=False):
    """Iterate the three charged Yukawas, EM coupling and energy scale."""
    lr, factor, info = high(p)
    b = lr(R)
    lep = seed*np.array([3.e-6, .0006, .010])
    v = cp.VEV
    mz = 91.
    alpha0 = weak.REF_ALPHA
    for step in range(25):
        x, boundary = initial(p, b, factor, lep, v)
        sol = solve_ivp(beta, (R, log(75.)), x, args=(p.loops,), rtol=p.tol,
                        atol=p.tol*1e-5, method=p.method, dense_output=True)
        if not sol.success:
            raise ArithmeticError(sol.message)
        def sm(t):
            return spectrum(sol.sol(t))[0]
        def at(t):
            y, yc, _ = spectrum(sol.sol(t))
            return np.r_[y[:5], y[6], yc]
        poles = weak.charged(UNIT, MR, mz, v, alpha0)
        low, scale, want, low_error = weak.invert(at, MW, poles, p.fixed_unit)
        mt, mh, strong, z, effective, mb, mc = low
        # First-order translation of the effective change in alpha at fixed
        # reference alpha(0). Keep the hadronic contribution external.
        inv = weak.REF_ALPHA * (1 if p.fixed_qed else 1 - (effective-weak.HAD))
        ratio = want / spectrum(sol.sol(log(200*scale)))[2]
        change = np.r_[ratio, inv/alpha0, scale*cp.VEV/v, z*scale/mz]
        if max(abs(change-1)) < 3e-10:
            break
        lep *= ratio
        v, alpha0, mz = scale*cp.VEV, inv, z*scale
    else:
        raise ArithmeticError(('iteration failed', change))

    mt, mh = mt*scale, mh*scale
    m2, m3, rise, light = weak.neutrinos(sm, MN, UNIT, mt, v)
    u, d, _ = matrices(sol.sol(log(mz)))
    yu, yd, mix = quarks.ckm(u, d)
    # Chapter 12 differential conversion for EM and weak mixing. These two
    # diagnostic outputs never enter the iteration.
    ref = cp.at_200(172.6, 125.13)
    dg = cp.inverse(sm(log(200*scale))[:2]) - cp.inverse(ref[:2])
    alem = ms.ALPHA_MZ + dg[0]/.6 + dg[1]
    s2w = (ms.S2_MZ*ms.ALPHA_MZ + dg[1])/alem
    info.update(boundary, iterations=step+1, fixed_point_error=max(abs(change-1)),
                weak_residual=low_error, F=factor, alpha0_inverse=inv, effective=effective,
                v_fermi=v, MZ=mz, mb_mb=scale*mb, mc_mc=scale*mc, m2_meV=m2, m3_meV=m3,
                rise=rise, light=light, me_MeV=1000*poles[0], mmu_MeV=1000*poles[1],
                mtau_MeV=1000*poles[2], J=mix['J'], beta=mix['beta'])
    s13 = (2-sqrt(3))/12
    obs = dict(Mt=mt, mH=mh, mix=mh-1.8*mt, MW=MW, alem=alem, s2w=s2w, als=strong,
               m0=poles.sum()*2000/3, mue=poles[1]/poles[0], taumu=poles[2]/poles[1],
               dm31=m3**2/1000, dm=(m2/m3)**2, s13=s13, s12=1-2/3/(1-s13), s23=.5, delta=270.,
               yb=yd[2]*1e2, yc=yu[1]*1e3, ys=yd[1]*1e4, yd=yd[0]*1e5, yu=yu[0]*1e6,
               bs=yd[2]/yd[1], cs=yu[1]/yd[1], sl=2*yd[1]/(yu[0]+yd[0]), ud=yu[0]/yd[0],
               s2b=sin(2*radians(mix['beta'])), M3=M3/1e16, MWR=MR/1e10, inva=N2,
               **{k: mix[k] for k in ('Vus','Vcb','Vub','gamma','alpha')})
    out = dict(observables=obs, details=info)
    if downstream or plasma:
        from downstream import propagate
        cosmo = propagate(planck=MP, M3=M3, M4=M4, MN=MN, MWR=MR,
                          m2_meV=m2, m3_meV=m3, lr=lr, sm=sm,
                          ylep_N=spectrum(sol.sol(log(MN)))[2], v=v, plasma=plasma)
        obs.update(As=cosmo['As'], ns=cosmo['ns'])
        out['cosmology'] = cosmo
    return out


def comparisons(obs):
    """Read the experimental references only after solving. Chapter 20 units."""
    spec = importlib.util.spec_from_file_location('comparison', ROOT/'chapters/20_comparison/results.py')
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    rows = {}
    for r in comparison.R:
        k = r['key']
        if k not in obs:
            continue
        x = obs[k]
        error = r['up'] if x >= r['meas'] else r['down']
        rows[k] = dict(chapter=r['calc'], linked=x, measured=r['meas'],
                       change=x-r['calc'], fractional_difference=x/r['meas']-1,
                       in_experimental_errors=(x-r['meas'])/error if error else None,
                       counted=bool(r['independent']))
    return rows


def variations():
    """Each change starts again from the high boundary. No statistical weights."""
    c = ms.yukawa()[0]
    yield 'flat', Prescription(cq=c)
    yield 'flat_without_projection', Prescription(cq=c, project=False)
    yield 'moved_edges', Prescription(cq=ms.with_the_energy())
    yield 'fixed_edges_massive', Prescription(cq=c+434/225)
    yield 'eigenvalues', Prescription(project=False)
    yield 'leading', Prescription(leading=True)
    yield 'return_99_percent', Prescription(overlap=.99)
    yield 'return_zero', Prescription(overlap=0.)
    yield 'reference_Fermi_unit', Prescription(fixed_unit=True)
    yield 'reference_alpha0', Prescription(fixed_qed=True)
    yield 'two_loops_SM', Prescription(loops=2)
    yield 'alternate_vertex', Prescription(d_diff=.75)
    for sign, suffix in [(-1, '_minus'), (1, '_plus')]:
        for name, value in [('d_cond', .0003), ('d_high', .0001), ('d_jump', .0003),
                            ('d_diff', .1), ('d_top', .0004)]:
            yield name+suffix, Prescription(**{name: sign*value})
        yield 'mixed_gauge'+suffix, Prescription(extra=tuple(sign*v for v in ms.OPEN_ORDER))
        yield 'turned'+suffix, Prescription(turned=4/3*(1+sign*.01))
        yield 'six'+suffix, Prescription(six=ms.SIX*(1+sign*.01))
        yield 'edge'+suffix, Prescription(edge=1+sign*.03, d_high=ms.quartic(1+sign*.03))
        for key, vec in [('B',(1,0,0,0)), ('LR',(0,1,1,0)), ('colour',(0,0,0,1))]:
            yield key+suffix, Prescription(extra=tuple(sign*.015*x for x in vec))


def scan():
    for name, p in variations():
        r = solve(p)
        yield name, dict(r['observables'], **{k: r['details'][k] for k in
            ('cq','quartic_residual','m2_meV','m3_meV','fixed_point_error','v_fermi')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan', action='store_true', help='vary one assumption at a time')
    parser.add_argument('--plasma', action='store_true', help='include the six-temperature plasma calculation')
    args = parser.parse_args()
    result = solve(downstream=True, plasma='grid' if args.plasma else False)
    result['comparison'] = comparisons(result['observables'])
    if args.scan:
        result['scan'] = dict(scan())
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
