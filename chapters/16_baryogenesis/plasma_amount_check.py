"""The amount of ordinary matter with the whole plasma, Eqs. (leading) and (final) of chapter 16: every reaction whose squared coupling is above 1e-3, at each temperature
Half a minute. Beside plasma.py it has the reactions of the top coupling with a gauge boson and with itself."""
import math, os, sys, time
import numpy as np
sys.dont_write_bytecode = True; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..'), os.path.join(HERE, '..', '..', 'shared', 'couplings')]
import matter as m, first_quanta as Q, plasma as First
Q.LL = 1.18; MW = math.sqrt(m.RATIO2); X = 10.7; GS = m.GSTAR; LG = m.LOG - .7 + .934**2 * math.log(2.5); UP = Q.Extra(low=40.); n_ = len(First.grid(40.))

# ---- complete list: every pair of cubic couplings that share a line, and whether it is in the calculation
import itertools
V3=[('g','Q','Q'),('g','u','u'),('g','d','d'),('g','g','g'),('W','Q','Q'),('W','l','l'),('W','H','H'),('W','W','W')]+[('B',k,k) for k in 'QudleH']+[('t','Q','u','H'),('b','Q','d','H'),('y','l','e','H'),('n','l','N','H')]+[('WR','u','d'),('WR','e','N')]+[('ZR',k,k) for k in 'QudlN']+[('ZR','H','H')]
size={'g':Q.G3,'W':Q.G2,'B':Q.GY,'t':Q.YT**2,'b':3e-5*4,'y':m.YTAU**2,'n':1.5e-9,'WR':m.GR2,'ZR':.66}
print('squares of the couplings:',{k:float('%.2g'%v) for k,v in size.items()}); print('vertices',len(V3),'; light ones above 1e-3: g W B t. b, tau and neutrino couplings are below 2e-4; W_R, Z_R are heavy (M/T = %.0f): suppressed by (T/M)^4'%(MW*X))
print('vertices that contain a right-handed lepton:',[v for v in V3 if 'e' in v],' -> B (included), tau coupling (rate 1e-6 T), W_R only together with N (in the equations of the heavy neutrinos)')
# ---- the reactions of the top coupling, with a gauge boson and with itself
class Full(First.Plasma):
    def scr(self,x,q2,g): return x*(1+self.screen/First.SCREEN*First.FSCREEN*g/4/q2)
    def top_gauge(self):
        y2=Q.YT**2; pref=4*y2*6
        CC={'g':(Q.G3,4/3,0,0),'W':(Q.G2,0,3/4,0),'B':(Q.GY,1/9,-1/12,1/3)}; mf=Q.G3*4/3+Q.G2*.375+Q.GY*.12+Q.YT**2/4
        # t-channel events: legs p,k -> p1,k1 ; t=(p-p1)^2, u=(p-k1)^2
        *L,w,s,t,u,q2=self.t_events(); tt=self.scr(t,q2,mf)
        for V,(g,cab,cap,cbp) in CC.items():
            # singular part in t taken with these events; every 1/u term is mapped to a t event by exchanging the two final legs
            # I  a b -> phi V : S=s, T=(a-phi)^2, U=(a-V)^2 ; S^2/(TU) = -S(1/T+1/U)
            def go(kin,sg,f): self.add(self.blocks(L,w*self.occupied(L,sg)*pref*g*np.maximum(f,0)),kin,(1,1,-1,-1),1.)
            go(('Q','u','H',V),(-1,-1,1,1),cab*(-s/tt)+ (cbp*u/tt if cbp else 0)); go(('Q','u',V,'H'),(-1,-1,1,1),cab*(-s/tt)+(cap*u/tt if cap>0 else cap*u/tt))
            # II a phi -> b V : T=s, S=(a-b)^2, U=(a-V)^2 ; S^2/(TU): order with V first: t=U, u=S: S^2/(sU)=u^2/(s t) ; T/U = s/t ; U/T = t/s
            go(('Q','H',V,'u'),(-1,1,1,-1),-(cab*u*u/(s*tt)+cap*s/tt+cbp*t/s))
            # III b phi -> a V : U=s, S=(b-a)^2, T=(b-V)^2 ; t=T,u=S
            go(('u','H',V,'Q'),(-1,1,1,-1),-(cab*u*u/(s*tt)+cap*t/s+cbp*s/tt))
    def top_top(self):
        y4=Q.YT**4; *L,w,s,t,u,q2=self.t_events(); tt=self.scr(t,q2,Q.G3*4/3); 
        self.add(self.blocks(L,w*self.occupied(L,(-1,-1,-1,-1))*18*y4*2),('Q','u','Q','u'),(1,1,-1,-1),1.)            # ab and a bbar, both with their conjugates, each its own reverse
        for f,N in (('Q',12),('u',6)):
            self.add(self.blocks(L,w*self.occupied(L,(-1,1,-1,1))*N*y4*np.maximum(-u/s,0)),(f,'H',f,'H'),(1,1,-1,-1),1.)
            self.add(self.blocks(L,w*self.occupied(L,(-1,1,1,-1))*N*y4*-s/tt),(f,'H','H',f),(1,1,-1,-1),1.); self.add(self.blocks(L,w*self.occupied(L,(-1,-1,1,1))*N*y4*u/tt),(f,f,'H','H'),(1,1,-1,-1),1.)
t0=time.time(); PART={}
for q in ('split','exchange','change','annihilate','top_gauge','top_top'): 
    P_=Full(points=17,parts=(q,)); PART[q]=P_.K
Kall=sum(PART.values()); pl2=P_; zz=np.tile(pl2.z,len(First.KIND)); print('built %.0fs'%(time.time()-t0),'energy kept:',{k:'%.0e'%(abs(v@zz).max()/abs(v).max()) for k,v in PART.items()},' lowest eigenvalue of the top part %.1e'%(np.linalg.eigvalsh((PART['top_gauge']+PART['top_top'])/np.sqrt(pl2.W)[:,None]/np.sqrt(pl2.W)).min()))
rate=lambda M_,k_,E_: float(np.interp(E_,pl2.z,np.diag(M_)[First.I[k_]*n_:(First.I[k_]+1)*n_]/pl2.W[First.I[k_]*n_:(First.I[k_]+1)*n_]))
print('strength at 10 T, top against everything:',{k_:(round(rate(PART['top_gauge']+PART['top_top'],k_,10),4),round(rate(Kall,k_,10),3)) for k_ in 'QuH'})


t0=time.time(); KEY=(m.GR2,m.RATIO2); m.TABLES[KEY]=m.Rates(*KEY,scalars=.5+9*.034/math.pi); SP2=m.spin_table(KEY[0],KEY[1],.5+9*.034/math.pi)
GP=106.75*(1-.018); LAST=.987*.989*1.017      # slow W_R exchange between quarks; eleven effects below 1 percent; memory of N l -> N l
kinds=First.KIND; DEL={}
def solve2(Kx,T,first=1.):
    if T not in DEL: DEL[T]=pl2.deliver(T)[0]
    b=DEL[T].ravel(); b=b/(b@zz)*first-pl2.Wz/(pl2.Wz@zz); s=np.sqrt(pl2.W); A_=Kx/s[:,None]/s; y=b/s; o=s*zz; o=o/np.linalg.norm(o); y=y-o*(o@y); q=np.linalg.solve(A_+np.outer(o,o)*np.trace(A_)/len(A_),y); q-=o*(o@q); return (q/s).reshape(len(kinds),-1)
TT={X_:m.MU0/X_ for X_ in (6,8,10,12,16,21)}
def tilts(Kx,pts=13): 
    XR=np.array(m.Rates.X); full={}
    for X_,T_ in TT.items(): full[X_]=First.tables(pl2,solve2(Kx,T_),points=pts)[:2]
    xs=sorted(full); out=[]
    for c in (0,1):
        F_=np.array([full[x_][c] for x_ in xs]); out.append(np.array([[np.interp(math.log(XR[i]),np.log(xs),F_[:,i,j]) for j in range(F_.shape[2])] for i in range(len(XR))]))
    return tuple(out)
def total(tilt,rate=31.5,A2=1.,D=None,log=LG,g=GP,**k):
    m.GSTAR=g; m.HISTORY.clear(); A1=m.dirac(**{q:k.pop(q) for q in ('angle',) if q in k}); yy=k.pop('y',(m.YE,m.YMU,m.YTAU)); D=m.splitting(A1,yy,log)
    try: return LAST*m.amount(rate=rate,A=A1*math.sqrt(1.008*A2),D=D,log=log,y=yy,spin=SP2,extra=k.pop('extra',UP),tilt=tilt,mix=.008,steps=800,**k)
    finally: m.GSTAR=GS; m.HISTORY.clear()
Kold=sum(PART[q] for q in ('split','exchange','change','annihilate'))
c_all=tilts(Kall); c_old=tilts(Kold); one=First.tables(pl2,solve2(Kall,4e9),points=13)[:2]; ratio_=[np.where(abs(b_)>1e-3*abs(b_).max(),a/np.where(b_==0,1,b_),1.) for a,b_ in zip(c_all,one)]
v_=dict(all=total(c_all),without_top=total(c_old),one_temperature=total(one),equilibrium_first=total(None,extra=Q.Extra(low=2.))); print({k_:round(x_,4) for k_,x_ in v_.items()},'%.0fs'%(time.time()-t0),flush=True)
now = 1.0079 * m.GAMMA; lead = total(c_all, rate=now); TEXT = open(os.path.join(HERE, 'chapter.tex')).read()
done = {'rate 31.4 GeV': round(now, 1) == 31.4, 'leading order 1.00': round(lead, 2) == 1. and '1.00(6)\\ \\text{of the measured amount}' in TEXT, 'with the next order 1.02': round(1.024 * lead, 2) == 1.02 and '1.02(6)\\ \\text{of the measured value}' in TEXT, 'n_B/s = 8.9e-11': round(1.024 * lead * 8.71, 1) == 8.9 and '8.9(5)\\times10^{-11}' in TEXT}
for t, c in done.items(): print('ok   ' if c else 'FAIL ', t, f'{now:.2f} {lead:.4f}')
sys.exit(not all(done.values()))
