"""One-dimensional upper matching condition and projected family rule of Chapter 12.
Run python3 chapters/12_couplings/matching_check.py. Scales and masses in GeV.
The two-loop amplitude b is zero for the reference model, two for the full trial.
The family projections and finite terms are those used in chapter 12.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq, root, root_scalar
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'shared/couplings'))
import couplings as C
import missing_states_derived as D
from math import sqrt,pi,log

r=(.99999721,.99809218,.63153115)
K=C.K
M=D.M3
R=D.MR11
n=D.N2
x=D.SIX
Y0=sqrt(2*pi/n)
eps=1/(4*pi*n)
diff=2.5-6*log(x)
c0=D.yukawa()[0]
DG=D.gauge()  # Delta, subtracted from the common inverse coupling
DR=np.array(D.OPEN_ORDER)  # mixed two-loop direction added to the inverse couplings

def lr(c,b=0.,lamM=0.,delc=0.,one_loop=False,finite=0.):
    # b shifts high-scale inverse couplings along the chapter's mixed two-loop direction.
    # Compare one-loop finite matching with the reference higher-order matching.
    # This switch changes the boundary at M only. Both use the same running.
    if one_loop and (b != 0 or np.any(finite)):
        raise ValueError('The mixed gauge row belongs to the two-loop boundary.')
    delta = D.old.gauge(six=.986) if one_loop else DG
    if one_loop:
        delc += 6 * log(x/.986)
    gauge=np.sqrt(4*pi/(n-delta+b*DR+finite))
    yuk=Y0*(1+eps*np.array([c,c+diff+delc]))
    return C.run_lr(np.r_[gauge,yuk,lamM],M,R)(log(R))

def mismatch(uv):
    B,G,GR,S,Q,Y1,lam=uv
    Z=1+1/(1+GR**2/(1.5*B**2))
    return lam-K*(GR**4/16*(2+Z*Z)-6*Q**4)

def agree(b=0.,lamM=0.,dcond=0.,delc=0.,one_loop=False,finite=0.):
    # No low-scale masses or measured gauge couplings enter the solution for c.
    f=lambda c:mismatch(lr(c,b,lamM,delc,one_loop,finite))-dcond
    c=brentq(f,-5,12,xtol=1.e-11)
    assert abs(f(c))<1e-12
    return c

def forward(c,b=0.,proj=r,lamM=0.,delc=0.,jump=0.,one_loop=False):
    # Apply from_above()'s SM matching with separate up, down and neutrino projections.
    u=lr(c,b,lamM,delc,one_loop)
    B,G,GR,S,Q,Y1,lam=u
    ru,rd,rn=proj
    nu=C.neutrino(R,D.HN)
    ref=C.at_200(172.60,125.13)
    one=.6*C.inverse(GR)+.4*C.inverse(B)-1.2*D.T
    def miss(v):
        a=C.run_sm(np.r_[v[:4],ref[4:6],v[4]],200.,R)(log(R))
        T=(4*Y1*(1-4*K*S*S/3)-3*rd*a[4]-a[5]-rn*nu)/(3*ru)*(1+D.LOOPS)
        return np.array([C.inverse(a[0])-one,C.inverse(a[1])-C.inverse(G), C.inverse(a[2])-C.inverse(S),100*(a[3]/T-1),1e3*(a[6]-lam+6*K*(T*T-Q*Q)*T*T-jump)])
    v=root(miss,ref[[0,1,2,3,6]],tol=1e-11).x
    assert np.max(abs(miss(v)))<1e-7
    low=lambda p:100*(C.at_200(p[0],p[1],alpha_s=p[2])[[3,6,2]]/v[[3,4,2]]-1)
    mt,mh,a_s=root(low,[172.6,125.,.118],tol=1e-11).x
    assert np.max(abs(low([mt,mh,a_s])))<1e-7
    # Match the chapter's reference conversions at 200 GeV for the two electroweak couplings.
    a=.6*(1-D.S2_MZ)*D.ALPHA_MZ+C.inverse(v[0])-C.inverse(ref[0])
    t=D.S2_MZ*D.ALPHA_MZ+C.inverse(v[1])-C.inverse(ref[1])
    return np.array([mt,mh,a_s,t/(a/.6+t),a/.6+t, Q,mismatch(u)])


def match_strong(alpha=.1180, proj=r, lamM=0.,dcond=0.,delc=0.,jump=0.):
    # Determine the remaining common gauge row from one strong-coupling input.
    def ans(b):
        c=agree(b,lamM,dcond,delc)
        return np.r_[b,c,forward(c,b,proj,lamM,delc,jump)]
    fit=root_scalar(lambda b:ans(b)[4]-alpha, x0=1.5,x1=1.6,xtol=1.e-8)
    out=ans(fit.root)
    assert fit.converged and abs(out[4]-alpha)<1e-10
    return out

def split(xx):
    return (1-21*log(xx))/(4*pi)-(D.OTHERS[0]-D.OTHERS[3])

def inverse(alpha=.118,xx=x,proj=r,mode='fixed'):
    # Use the electroweak inputs and both quartics. Optionally require the B-colour split.
    def calc(p):
        mt,mh,q=p[:3]
        s=p[3] if mode=='strong' else alpha
        z=p[3] if mode=='six' else xx
        lo=C.run_sm(C.at_200(mt,mh,alpha_s=s),200.,R)(log(R))
        one,G,S,T,bottom,tau,lam=lo
        B=sqrt(4*pi/((C.inverse(one)+1/(10*pi)-.6*C.inverse(G))/.4))
        ru,rd,rn=proj
        y1=(3*ru*T/(1+D.LOOPS)+3*rd*bottom+tau+rn*C.neutrino(R,D.HN))/(4*(1-4*K*S*S/3))
        plus=lam+6*K*(T*T-q*q)*T*T
        u=np.array([B,G,G,S,q,y1,plus])
        hi=C.run_lr(u,R,M)(log(M))
        Delta=n-C.inverse(hi[:4])
        req=(hi[4]/Y0-1)/eps
        sep=Delta[0]-Delta[3]
        residual=[1e3*mismatch(u),1e3*hi[6],1e3*(hi[5]-hi[4]-Y0*eps*(2.5-6*log(z)))]
        if mode!='fixed':
            residual += [sep-split(z)]
        return np.array(residual),np.r_[mt,mh,q,s,z,req,Delta[[0,1,3]],sep]
    p0=[172.82,125.05,.47126]
    if mode=='strong':p0+=[alpha]
    if mode=='six':p0+=[xx]
    sol=root(lambda p:calc(p)[0],p0,tol=1.e-11).x
    residual,out=calc(sol)
    assert np.max(abs(residual))<1e-8
    return out

def calibrate(inv):
    # Match the three independent inverse gauge couplings in a fixed scheme.
    # Only the total shifts are observable in this fit.
    wanted=DG-inv[[6,7,7,8]]
    weak=np.array([0.,1.,1.,0.])
    lepton=np.array([.75,0.,0.,0.])
    basis=np.column_stack([DR,weak,lepton])
    coeff=np.linalg.solve(basis[[0,1,3]],wanted[[0,1,3]])
    shift=basis@coeff
    np.testing.assert_allclose(shift,wanted,atol=1e-12)

    # Now retain only the reconstructed gauge boundary. Start at M,
    # solve the upper quartic condition again, and run DOWN through R.
    # At 200 GeV impose the five matter and strong-coupling conversions.
    # Check that both electroweak couplings return to the measured values.
    c=agree(finite=shift)
    B,G,GR,S,Q,Y1,lam=lr(c,finite=shift)
    g1=sqrt(4*pi/(.6*C.inverse(GR)+.4*C.inverse(B)-1.2*D.T))
    nu=C.neutrino(R,D.HN)
    ru,rd,rn=r
    def error(params):
        bottom,tau,mt,mh,alpha=params
        T=(4*Y1*(1-4*K*S*S/3)-3*rd*bottom-tau-rn*nu)/(3*ru)*(1+D.LOOPS)
        jump=6*K*(T*T-Q*Q)*T*T
        lo=C.run_sm(np.array([g1,G,S,T,bottom,tau,lam-jump]),R,200.)(log(200.))
        return lo/C.at_200(mt,mh,alpha_s=alpha)-1
    down=root(lambda a:error(a)[2:], [.01,.01,170.,126.,.12],tol=1e-11)
    assert down.success
    residual=np.max(abs(error(down.x)))
    assert residual<1e-7
    print('Finite shifts, basis coefficients, downward solution and largest relative residual')
    print(shift,coeff,c,down.x[2:],residual)
    np.testing.assert_allclose([c,*down.x[2:]],inv[[5,0,1,3]],rtol=3e-7)
    return coeff

if __name__ == '__main__':
    np.set_printoptions(precision=8, linewidth=155, suppress=True)
    for v, edge, z, b in ((4/3, 1., x, 0.), (1.7, .92, .99, 2.), (1.2, 1.12, .91, -.5)):
        db, dl, dr, dc = D.gauge(v, edge, z)-b*DR
        assert abs(db-dc-split(z)) < 1e-12
        cq, c1 = D.yukawa(v, edge, z)
        assert abs(c1-cq-(2.5-6*log(z))) < 1e-12
    print('b, c, Mt, mH, alpha_s, sin^2, inverse alpha, Q, residual')
    first = agree(one_loop=True)
    leading = forward(first, one_loop=True)
    print('One-loop threshold only', first, leading)
    np.testing.assert_allclose([first, *leading[:3]], [3.491544, 173.5033, 125.4550, .119263], rtol=3e-6)
    eigen = forward(c0, proj=(1., 1., 1.))
    test = forward(c0)
    agreed = forward(agree())
    trial = forward(agree(2.), 2.)
    one = match_strong()
    for b,c,values in ((0.,c0,eigen), (0.,c0,test), (0.,agree(),agreed), (2.,agree(2.),trial)):
        print(np.r_[b,c,values])
    print(one)
    np.testing.assert_allclose(eigen[:2], [173.02184, 124.77033], atol=2.e-5)
    np.testing.assert_allclose(test[:2], [173.23818, 125.15875], atol=2.e-5)
    np.testing.assert_allclose(agreed[:2], [173.34149, 125.38996], atol=2.e-5)
    c = agree()
    slope = (mismatch(lr(c+.001))-mismatch(lr(c-.001)))/.002
    print('Slope and lambda above the jump', slope, lr(c)[6])
    assert abs(slope-.0002068)<1e-7 and abs(test[-1]+.00015594)<1e-8
    assert abs(one[5]-.23097449)<1e-7 and abs(one[6]-127.94609)<1e-5
    assert max(abs(z[-1]) for z in (agreed, trial, one)) < 1e-10
    np.testing.assert_allclose(one[:5], [1.83077, 3.73044, 172.85216, 125.10323, .118], atol=2.e-5)
    print('Mt, mH, Q, alpha_s, x, c, Delta_B, Delta_L, Delta_3, B minus 3')
    inv, colour, six = inverse(), inverse(mode='strong'), inverse(mode='six')
    for values in (inv, colour, six, inverse(.1171), inverse(.1189)):
        print(values)
    np.testing.assert_allclose(inv[[0, 1, 5, 9]], [172.81587, 125.05207, 3.52149, .20057488], atol=2.e-5)
    assert abs(colour[3]-.11926834) < 1e-7 and abs(six[4]-.91393282) < 1e-7
    coeff=calibrate(inv)
    np.testing.assert_allclose(coeff, [1.83093038, .03018449, -.12412095], atol=2e-8)
    print('Changes in c, Mt, mH at fixed gauge matching')
    for key, step in (('dcond', .0003), ('lamM', .0001)):
        def vary(sign):
            inputs = {key: sign*step}
            c = agree(**inputs)
            point = forward(c, lamM=inputs.get('lamM', 0.))
            return np.r_[c,point[:2]]
        print(key, step, (vary(1)-vary(-1))/2)
    manuscript=Path(__file__).with_name('chapter.tex').read_text(encoding='utf8')
    calculated=[f'{first:.5f}', f'{agree():.5f}', f'{agreed[0]:.2f}', f'{agreed[1]:.2f}',
                   f'{split(x):.6f}', f'{inv[-1]:.6f}', f'{colour[3]:.6f}', f'{one[5]:.6f}',
                   *(f'{t:.5f}' for t in coeff)]
    printed=['3.49154','3.57639','173.34','125.39','0.107484','0.200575','0.119268','0.230974',
             '1.83093','0.03018','-0.12412']
    assert calculated==printed, calculated
    for digits in printed:
        assert digits in manuscript, digits
    print('All checks hold.')
