"""How the inside of a black hole at rest goes on (chapter 7). Unit of length and time: the radius of a frame, 1/mu.

A causal patch is never smaller than a frame, 3V/A >= 1. A contraction turns, H -> -H at fixed deviations, and at a turn
  c: closed pairs join (no energy, vacuum):      dr/dt -> 1/(3 dr/dt), the spheres go on falling
  f: free pairs join (energy u_mu(1-V0/V), or its square in law 2, pressure negative): the spheres can open, rate -> mu.
Part A: laws of the turn.  Part B: with closed pairs alone the time that is left is finite, at most sqrt3 + pi/6
times the radius of the spheres.  Part C: the sequence of turns, each as late as a future exists in which the bound holds at all times.  Part D: numbers."""
import sys, numpy as np, sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
MU_FRAME=6.658e-30                                    # 1/mu in m
ok=[]
def check(name,cond,info=''): ok.append(bool(cond)); print(('ok   ' if cond else 'FAIL ')+name,info,flush=True)
# ---------------------------------------------------------------- geometry
def kick(r,vm):
    vp=1/(3*vm); d=-(vm+vp)/(2*r); H=(vp-vm)/(2*r); return vp,H+2*d,H,d
def interior(r,v,re=None,n=700):                      # vacuum from (r, dr/dt=v<=0) to the radius re; a path is (time steps, r, X)
    rs=r*(1+v*v); w0=max(-v,1e-13); w1=np.sqrt(rs/re-1) if re else 1e7*(1+w0)
    e=np.linspace(np.log(w0),np.log(w1),n); w=np.exp(e); wm=np.exp((e[1:]+e[:-1])/2); f=lambda x:2*rs*x/(1+x*x)**2
    return (e[1]-e[0])*(f(w[1:])+4*f(wm)+f(w[:-1]))/6,rs/(1+w*w),w/w[0]
def free(r,vp,hx,law,T=18,n=800):
    def f(t,y):
        R,v,X,w=y; s=min(1.,1/((R/r)**2*X)); P=1. if law==1 else 1-s*s
        a=-(1+v*v)/(2*R)+1.5*R*P; return [v,a,w,X*(3*P-a/R)-w*v/R]
    ev=lambda t,y:y[0]-1e-2; ev.terminal=True
    s=solve_ivp(f,(0,T),[r,vp,1.,hx],method='LSODA',rtol=1e-9,atol=1e-11,events=ev,dense_output=True)
    if s.t[-1]<T: return None
    t=np.concatenate([[0],np.geomspace(1e-5,1,n//3),np.linspace(1,T,n)[1:]]); y=s.sol(t); return np.diff(t),y[0],y[2]
def join(p,q): return np.append(p[0],q[0]),np.append(p[1],q[1][1:]),np.append(p[2],p[2][-1]*q[2][1:])
def patch(path):                                      # 3V/A, A, half length, angle, V of the causal patch at the start of a path
    dt,r,X=path; r0=r[0]; rm=np.sqrt(r[1:]*r[:-1]); Xm=np.sqrt(X[1:]*X[:-1])/X[0]
    def rays(lu):                                     # u: ratio of the momenta along the spheres and along the axis
        u=10.**lu; kx=np.where(u<1,1.,1/u); kt=np.where(u<1,u*r0,r0); w=1/np.sqrt(np.outer(kx**2,1/Xm**2)+np.outer(kt**2,1/rm**2))
        return w@(dt/Xm**2)*kx,w@(dt/rm**2)*kt
    lo=-5-np.log10(Xm.max())-max(0,np.log10(r0/rm.min())); l=np.linspace(lo,9,int(3*(9-lo))); x,th=rays(l)
    i=max(np.searchsorted(th,min(1e-3,1e-4*th[-1]))-1,0); j=min(np.searchsorted(th,min(np.pi,th[-1]*(1-1e-7)))+1,len(l)-1); l=np.linspace(l[i],l[j],260); x,th=rays(l)
    x=np.concatenate([[x[0]],x]); th=np.concatenate([[0],th])
    if th[-1]>np.pi: xp=np.interp(np.pi,th,x); k=th<np.pi; x=np.append(x[k],xp); th=np.append(th[k],np.pi)
    else: x=np.append(x,0); th=np.append(th,th[-1]*(1+1e-9))
    V=4*np.pi*r0**2*np.trapezoid(x*np.sin(th),th); mid=np.sin((th[1:]+th[:-1])/2); A=4*np.pi*r0*np.sum(mid*np.hypot(r0*np.diff(th),np.diff(x)))
    return 3*V/A,A,x.max(),th.max(),V
# ---------------------------------------------------------------- sequence of turns
class Sequence:
    TOL=5e-4
    def __init__(s,law,rule): s.law,s.rule=law,rule; s.g=[]; s.r=[]; s.k=[]
    def next(s,rs):                                   # radius and kind of the next turn for the horizon radius rs
        if not s.g or rs<s.g[0]: return None
        if rs>1.5*s.g[-1]: return s.latest(rs,'c',near=s.r[-1]*(rs/s.g[-1])**(1/3))
        if rs>=s.g[-1]: return s.r[-1],s.k[-1]
        i=np.searchsorted(s.g,rs,side='right')-1; j=i+1
        if s.k[i]!=s.k[j]: m=j if rs>5 else i; return s.r[m],s.k[m]
        w=np.log(rs/s.g[i])/np.log(s.g[j]/s.g[i]); return float(np.exp((1-w)*np.log(s.r[i])+w*np.log(s.r[j]))),s.k[i]
    def after(s,r,rs,kind,margin=1.):                        # everything that follows a turn at r
        vp,hx,H,d=kick(r,-np.sqrt(rs/r-1))
        if kind=='f': return free(r,vp,hx,s.law)
        rs2=r*(1+vp*vp); m=s.next(rs2)
        if m is None or m[0]>=r or rs2<margin*s.g[0]: return None
        p=s.after(m[0],rs2,m[1]); return None if p is None else join(interior(r,vp,m[0]),p)
    def ok(s,r,rs,kind,back=True):                    # a future exists, and the bound holds at the turn and before it
        p=s.after(r,rs,kind,1.04)
        if p is None or patch(p)[0]<1-s.TOL: return False
        for f in (1.12,1.3,1.6,2.,2.6,3.5,5.) if back else ():
            if f*r<.97*rs and patch(join(interior(f*r,-np.sqrt(rs/r/f-1),r,300),p))[0]<1-s.TOL: return False
        return True
    def latest(s,rs,kind,near=None):                  # smallest radius of the turn for which a future exists and the bound holds
        g=near*np.geomspace(.4,2,14) if near else np.geomspace(.5 if rs<60 else max(.5,.03*rs**(1/3)),min(.7499*rs,3*rs**(1/3)),36)
        last=None; seen=None
        for r in g:
            if s.ok(r,rs,kind):
                seen=r
                if last:
                    a,b=last,r
                    for _ in range(14):
                        c=np.sqrt(a*b); a,b=(a,c) if s.ok(c,rs,kind) else (c,b)
                    seen=b
                break
            last=r
        return (seen,kind) if near else seen
    def build(s,grid):
        for rs in grid:
            c={k:s.latest(rs,k) for k in 'cf'}; c={k:v for k,v in c.items() if v}
            if c: k=('c' if 'c' in c else 'f') if s.rule=='states' else min(c,key=c.get); s.g.append(rs); s.r.append(c[k]); s.k.append(k)
        return s
    def run(s,rs):                                    # turns of a hole: r, kind, remaining time 2/3 r^1.5/rs^.5, dr/dt before
        out=[]
        while True:
            m=s.next(rs)
            if m is None: return out
            r,k=m; v=np.sqrt(rs/r-1); out.append((r,k,v,rs)); 
            if k=='f': return out
            rs=r*(1+1/(9*v*v))
if __name__=='__main__':
    # A ------------------------------------------------------------ the turn
    v,r=sp.symbols('v r',positive=True); vp=sp.symbols('vp')
    H=lambda a:(sp.Rational(1,3))*(a/r+a/r+(-(a*a+1)/(2*a*r)))          # vacuum: 2 h_x h_th + h_th^2 + 1/r^2 = 0
    d=lambda a:a/r-H(a)
    sol=sp.solve(sp.Eq(d(vp),d(-v)),vp); check('isotropic turn in vacuum: dr/dt -> 1/(3 dr/dt)',any(sp.simplify(x+1/(3*v))==0 for x in sol),sol)
    check('the mean rate changes its sign',sp.simplify(H(-1/(3*v))+H(-v))==0)
    check('a contraction needs (dr/dt)^2 > 1/3, r < 3/4 r_s',sp.simplify(H(-v)-(1-3*v**2)/(6*v*r))==0)
    # B ------------------------------------------------------------ closed pairs alone: the time left is finite
    Th=lambda y:np.arctan(np.sqrt(y))+np.sqrt(y)/(1+y)                    # time from rest to (dr/dt)^2 = y is r_s Th(y)
    y=np.concatenate([1/3*(1+np.geomspace(1e-6,1,4000)),np.geomspace(2/3,1e14,40000)]); R=4/3; R2=R/(1+y)*(1+1/(9*y))      # from y=1/3 at r=1 to a turn at y and on to 1/3
    q=(R*(Th(y)-Th(1/3))+R2*(Th(1/3)-Th(1/(9*y))))/(1-.75*R2); check('from one passage of (dr/dt)^2 = 1/3 to the next: time <= sqrt3 times the decrease of r',q.max()<=np.sqrt(3)*(1+1e-7),'largest ratio %.7f at y = %.6f'%(q.max(),y[q.argmax()]))
    check('the same without a further turn',R*(np.pi/2-Th(1/3))<np.sqrt(3)); check('time left from rest at most sqrt3 + pi/6 = 2.2556',abs(Th(1/3)+.75*np.sqrt(3)-np.sqrt(3)-np.pi/6)<1e-12,'%.4f'%(Th(1/3)+.75*np.sqrt(3)))
    # C ------------------------------------------------------------ sequences
    grid=np.concatenate([np.geomspace(1.1,14,54),np.geomspace(15,3e4,30),np.geomspace(1.5e5,1e12,11)]); S={}
    for law in (1,2):
        for rule in ('late','states'):
            S[law,rule]=s=Sequence(law,rule).build(grid); f=[a for a,b in zip(s.r,s.k) if b=='f']
            print('law',law,'rule',rule,': a future exists from r_s = %.2f; radius of the last sphere %.2f to %.2f; closed pairs from r_s = %.1f'%(s.g[0],min(f),max(f),min(a for a,b in zip(s.g,s.k) if b=='c')))
    s=S[1,'late']; r1=Sequence.latest(s,1e5,'f'); t1=2/3*r1**1.5/np.sqrt(1e5); check('free pairs at the first turn of a wide hole: 0.381 (chapter 7)',abs(t1-.381)<.002,'%.4f'%t1)
    names=(('Sun',2953/MU_FRAME),('10^15 kg',1.485e-12/MU_FRAME),('10^6 frames',1e6),('10^3 frames',1e3)); res={}
    for key,s in S.items():
        for n,rs in names:
            o=s.run(rs); res[key,n]=o; F=np.prod([3*a[2]**2 for a in o[:-1]]) if len(o)>1 else 1
            vol=4*np.pi*o[-1][0]**2*F*o[-1][2]        # volume of the last turn for each unit of outside time
            print(key,n,' '.join('%s %.3g (v^2 %.2g)'%(a[1],a[0],a[2]**2) for a in o),'| volume/(r_s dt) %.3g = 7.19 x %.1f'%(vol/rs,vol/rs/7.19),flush=True)
    o=res[(1,'late'),'Sun']; t=[2/3*a[0]**1.5/np.sqrt(a[3]) for a in o]
    print('Sun: time that the solution would still have at each turn',['%.4f'%q for q in t],'curvature (Kretschmann) mu^4',['%.2g'%(12*a[3]**2/a[0]**6) for a in o],'duration of the falls',['%.3g'%(np.pi/2*a[0]) for a in o[:-1]])
    check('Sun: three or four turns with closed pairs, then one with free pairs, by every rule and law',all(''.join(a[1] for a in res[k,'Sun']) in ('cccf','ccccf') for k in S),[''.join(a[1] for a in res[k,'Sun']) for k in S])
    last=[o[-1][0] for o in res.values()]; check('the last sphere has the radius of about one frame for all masses, rules and laws',.65<min(last) and max(last)<1.6,'%.2f to %.2f'%(min(last),max(last)))
    for (n,rs),ra in zip(names[:3],[res[(1,'late'),k][0][0] for k,_ in names]):
        f=lambda q:q**(4/3)*(np.log(2*(9/4*q*q*rs)**(1/3)/q)-1.25)-1/(4*9**(1/3)); q=brentq(f,1e-4,.111); r1=(9/4*q*q*rs)**(1/3)
        check('first turn of a wide hole, t^(4/3) [ln(2r/t)-5/4] = 1/(4 9^(1/3)): '+n,abs(r1/ra-1)<4e-3,'t %.5f, r %.5g, integration %.5g'%(q,r1,ra))
    # D ------------------------------------------------------------ the bound along the way, and the state counting
    for rs in (1e3,30.,8.,3.):
        s=S[1,'late']; o=s.run(rs); r0=.97*rs; p=join(interior(r0,-np.sqrt(rs/r0-1),o[0][0]),s.after(o[0][0],rs,o[0][1])); t=np.append(0,np.cumsum(p[0])); n=np.searchsorted(t,t[-1]-9)
        q=[patch(tuple(a[i:] for a in p))[0] for i in range(0,n,max(n//220,1))]; check('r_s=%g: bound along the whole path'%rs,min(q)>1-2e-3,'smallest 3V/A = %.4f'%min(q))
    rate=np.gradient(np.log(p[1]),t)[-60:-20].mean(); check('at the end all lengths grow at the rate mu',abs(rate-1)<2e-3,'%.5f'%rate)
    for rs in (30.,1e2,1e3,1e4):
        rf=s.latest(rs,'f'); Af=patch(s.after(rf,rs,'f'))[1]; rc=s.latest(rs,'c'); pc=join(interior(rf,-np.sqrt(rs/rf-1),rc),s.after(rc,rs,'c')); Ac=patch(pc)[1]
        print('r_s=%g: where free pairs would have to join (r=%.3g) the patch has A/4pi = %.2f with them and %.1f with closed ones'%(rs,rf,Af/4/np.pi,Ac/4/np.pi)); ok.append(Ac>Af)
    a=1/np.sqrt(2); check('sphere on which a frame of K pairs is a layer with all partners outside: 8 pi a^2 L.. a=1/sqrt2, L=2/3',abs(4*np.pi*a*a*2/3-4*np.pi/3)<1e-12 and abs(8*np.pi*a*a-4*np.pi)<1e-12)
    print(sum(ok),'of',len(ok),'checks'); sys.exit(sum(ok)!=len(ok))
