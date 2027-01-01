"""Why do the couples of the edge of a frame, each over its distance, add up to the time of its clock?
Part 1: one line with a missing angle, and networks of lines in balance. Part 2: the clock. Part 3: strong gravity, a star of constant density. Part 4: empty space with tides to second order, exact Kasner space. A few seconds."""
import numpy as np, sympy as sp
ok=[]
def check(t,c): ok.append(bool(c)); print(('ok   ' if c else 'FAIL ')+t,flush=True)

print('1. Missing angles')
X,Wx=np.polynomial.legendre.leggauss(400); e=[]
def strip(b):                                                # straight line at the distance b from the clock, edge of radius 1: sin^2 i (1/r-1) dl
    z=np.sqrt(1-b*b)*X; r=np.sqrt(b*b+z*z); return (Wx*np.sqrt(1-b*b)*b*b/r**2*(1/r-1)).sum()
def cone(b,eps):                                             # exact: flat space with the wedge behind the line cut out, area that the sphere loses
    z=np.sqrt(1-b*b)*np.sin(np.pi/2*X); s=np.sqrt(1-z*z); al=eps/2-np.arcsin(b*np.sin(eps/2)/s); return (Wx*np.pi/2*np.sqrt(1-b*b)*np.cos(np.pi/2*X)*2*al).sum()
for b in (.1,.4,.8): e.append(cone(b,1e-5)/1e-5/strip(b)-1)
check('a line with a small missing angle takes the strip angle x sin^2 i (R/r - 1) x length from area/R, exact cone, three distances',max(map(abs,e))<1e-4)
rng=np.random.default_rng(1); e=[]
def seg(a,b):
    p=a+(b-a)*(X[:,None]+1)/2; L=np.linalg.norm(b-a); u=(b-a)/L; q=np.linalg.norm(p,axis=1); c=p@u/q; w=Wx*L/2; return (w*(1-c*c)*(1/q-1)).sum(),(w*np.log(1/q)).sum()
for _ in range(6):
    P=rng.normal(size=(5,3)); P*=(.25+.7*rng.random(5))[:,None]/np.linalg.norm(P,axis=1)[:,None]; ed=[(i,j) for i in range(5) for j in range(i)]; M=np.zeros((15,10))
    for m,(i,j) in enumerate(ed): u=(P[i]-P[j])/np.linalg.norm(P[i]-P[j]); M[3*i:3*i+3,m]=-u; M[3*j:3*j+3,m]=u
    s=np.linalg.svd(M)[2][-1]; g=np.array([seg(P[i],P[j]) for i,j in ed]); e.append((s@g[:,0])/(s@g[:,1])-1)
check('if the missing angles balance at every frame, the strips add up to angle x length x ln(R/r), six random networks',max(map(abs,e))<1e-9)
r,R,n=sp.symbols('r R n',positive=True)
check('the same logarithm follows from the metric, for a potential of any degree n',sp.simplify(sp.integrate(2*n*(n+1)*r**n*sp.log(R/r)/R,(r,0,R),conds='none')-2*n/(n+1)*R**n)==0)
rho,G=sp.symbols('rho G',positive=True)
check('uniform density: R - 2 G sum E ln(R/r) = R (1 - 8 pi G rho R^2/9), as in the last check',sp.simplify(2*G*sp.integrate(4*sp.pi*r**2*rho*sp.log(R/r),(r,0,R))-R*8*sp.pi*G*rho*R**2/9)==0)

print('2. The clock')
h=sp.symbols('h')                                           # rate of the clocks 1 + h (r/R)^n in flat space: radius reached by light, distance along the ray, both to first order in h
T=sp.integrate(1-h*(r/R)**n,(r,0,R),conds='none'); lam=sp.integrate(1+h*(r/R)**n,(r,0,R),conds='none')
check('the rate of the clocks along the way drops out of area/distance over time to first order',sp.simplify(sp.diff(R**2/lam/T,h).subs(h,0))==0)

print('3. Strong gravity')
def star(x,a):                                               # constant density, compactness x = 2GM/R of the star, edge at the area radius a (star radius 1), clock at the center
    u=(X+1)/2*a; w=Wx*a/2; f=np.sqrt(1-x*u*u); N=(3*np.sqrt(1-x)-f)/(3*np.sqrt(1-x)-1); t=(w/(N*f)).sum(); l=(w*N/f).sum(); return a*a/l/t
S=[(x,star(x,1.)) for x in (.01,.2,.5,.8,.88)]; print('   2GM/R and (area/distance)/(4 pi x time):',[(x,round(s,4)) for x,s in S])
check('a star: weak field 1 - 2GM/3R, and always below 1, up to the most compact star',abs((1-S[0][1])/(.01/3)-1)<.02 and all(s<1 for _,s in S))

print('4. Empty space with tides, second order')
gx,gw=np.polynomial.legendre.leggauss(14); cx,cw=np.polynomial.legendre.leggauss(10); ph=2*np.pi*np.arange(20)/20
def run(p,P,T):
    p=np.array(p); P=np.array(P,float)
    q=lambda f,a,b:((b-a)/2)[...,None]*0+0
    def I(k,a,b,m):                                    # along a geodesic with momenta k (...,3) from time a to b: x_i and parameter. m=1 massive
        a,b=np.broadcast_arrays(a,b); t=a[...,None]+(b-a)[...,None]*(gx+1)/2; W=gw*(b-a)[...,None]/2; tp=t[...,None]**(-2*p); e=np.sqrt(m+(k[...,None,:]**2*tp).sum(-1))
        return (W[...,None]*k[...,None,:]*tp/e[...,None]).sum(-2),(W/e).sum(-1)
    def end(s):
        t=np.array(1+s*T)
        for _ in range(30): t=t-(I(P,np.array(1.),t,1)[1]-s*T)*np.sqrt(1+(P**2*t**(-2*p)).sum())
        return t,I(P,np.array(1.),t,1)[0]
    def frame(t):                                      # orthonormal frame of the observer at time t, components (0,i) in the comoving orthonormal frame
        u=P*t**(-p); g=np.sqrt(1+u@u); E=np.eye(3)+np.outer(u,u)/(1+g); return g,u,E
    (t1,x1),(t2,x2)=end(-1),end(1); F1,F2=frame(t1),frame(t2)
    N=np.array([[np.sqrt(1-c*c)*np.cos(f),np.sqrt(1-c*c)*np.sin(f),c] for c in cx for f in ph]); W=np.repeat(cw/2,20)/20*4*np.pi
    mom=lambda n,F,t:(n@F[2]+F[1])*t**p                # covariant momenta k_i of the light ray with unit energy and direction n
    k1=mom(N,F1,t1); te=np.full(len(N),float((t1+t2)/2)); n2=-N.copy()
    # unknowns: te and direction from the last moment back to the edge: light arrives with direction m (moving forward): m unit vector
    m=-N.copy(); 
    for it in range(12):
        def res(te,m): mm=m/np.sqrt((m*m).sum(-1,keepdims=True)); return x1+I(k1,np.full(len(N),t1),te,0)[0]-(x2-I(mom(mm,F2,t2),te,np.full(len(N),t2),0)[0])
        # Newton with tangent basis
        a=np.where(abs(m[:,:1])<.8,np.array([[1.,0,0]]),np.array([[0,1.,0]])); e1=np.cross(m,a); e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(m,e1)
        h=1e-20; r0=res(te.astype(complex),m.astype(complex)).real; J=np.stack([res(te+1j*h,m.astype(complex)).imag/h,res(te.astype(complex),m+1j*h*e1).imag/h,res(te.astype(complex),m+1j*h*e2).imag/h],-1)
        d=np.linalg.solve(J,-r0[...,None])[...,0]; te=te+d[:,0]; m=m+d[:,1:2]*e1+d[:,2:3]*e2; m/=np.linalg.norm(m,axis=1)[:,None]
    assert abs(d).max()<1e-12
    l1=I(k1,np.full(len(N),t1),te,0)[1]; l2=I(mom(m,F2,t2),te,np.full(len(N),t2),0)[1]
    a=np.where(abs(N[:,:1])<.8,np.array([[1.,0,0]]),np.array([[0,1.,0]])); e1=np.cross(N,a); e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(N,e1); h=1e-20
    D=[I(mom(N+1j*h*e,F1,t1),np.full(len(N),t1)+0j,te+0j,0)[0].imag/h*te[:,None]**p for e in (e1,e2)]
    A=np.linalg.norm(np.cross(*D),axis=1)              # area for each solid angle at the first moment
    # solid angle at the last moment for the same piece: area over solid angle there
    a=np.where(abs(m[:,:1])<.8,np.array([[1.,0,0]]),np.array([[0,1.,0]])); f1=np.cross(m,a); f1/=np.linalg.norm(f1,axis=1)[:,None]; f2=np.cross(m,f1)
    D2=[I(mom(m+1j*h*e,F2,t2),te+0j,np.full(len(N),t2)+0j,0)[0].imag/h*te[:,None]**p for e in (f1,f2)]; A2=np.linalg.norm(np.cross(*D2),axis=1)
    return (W*A*(1/l1+1/l2)/2).sum()/(4*np.pi*T)-1,(W*A*(1/np.sqrt(A)+1/np.sqrt(A2))/2).sum()/(4*np.pi*T)-1,(W*A).sum()/(4*np.pi*T*T)-1
def tides(p,P):
    p=np.array(p); E=np.diag(p*(1-p)); u=np.array(P,float); g=np.sqrt(1+u@u); eta=np.diag([-1.,1,1,1]); Rm=np.zeros((4,)*4)
    for i in range(3):
        for (a,b,c,d),s in (((0,i+1,0,i+1),1),((i+1,0,i+1,0),1),((0,i+1,i+1,0),-1),((i+1,0,0,i+1),-1)): Rm[a,b,c,d]=s*E[i,i]
        for j in range(3):
            if i!=j: Rm[i+1,j+1,i+1,j+1]=p[i]*p[j]; Rm[i+1,j+1,j+1,i+1]=-p[i]*p[j]
    U=np.array([g,*u]); e=np.einsum('acbd,c,d->ab',Rm,U,U); e2=np.einsum('ab,cd,ac,bd',e,e,eta,eta); return e2,e2-(E**2).sum()
s=lambda a:np.array([-a,1+a,a*(1+a)])/(1+a+a*a); rows=[]
for a in (.5,1.,.2):
    for P in ((0,0,0),(.7,0,0),(0,.9,0),(.5,-.4,.8)):
        o=[np.array(run(s(a),P,T))/T**4 for T in (.04,.02)]; rows.append((*tides(s(a),P),*((4*o[1]-o[0])/3)))
M=np.array(rows); fit=[np.linalg.lstsq(M[:,:2],M[:,k],rcond=None)[0] for k in (2,3,4)]; err=[abs(M[:,:2]@c-M[:,k]).max() for k,c in zip((2,3,4),fit)]
print('   12 observers, rest and motion, three spaces. Coefficients of E^2 R^4 and B^2 R^4:'); [print('    ',nm,np.round(c,7),f'fit {x:.0e}') for nm,c,x in zip(('area/distance','sqrt(area x solid angle)','area alone'),fit,err)]
check('(area/distance)/4 pi R = 1 - (E^2 + B^2) R^4/225, the same number for both kinds of tide',max(abs(fit[0]*225+1))<1e-3 and err[0]<1e-6)
check('the mean of sqrt(area x solid angle) is the time of the clock also at second order',max(abs(fit[1]))<1e-6 and err[1]<1e-6)
check('the area alone does not have this property, it feels only E',abs(fit[2][0]*135/2-1)<1e-3 and abs(fit[2][1])<1e-5)
W=sp.symbols('W',positive=True); D=lambda S:sp.simplify((R-R*sp.diff(S,R))/(2*G))
check('energy inside = (R - R d/dR)/2G of the sum: uniform matter gives 4 pi rho R^3/3, a tide gives (E^2 + B^2) R^5/90G',sp.simplify(D(R*(1-8*sp.pi*G*rho*R**2/9))-sp.Rational(4,3)*sp.pi*rho*R**3)==0 and sp.simplify(D(R*(1-W*R**4/225))-W*R**5/(90*G))==0)
print(f'\n{sum(ok)} of {len(ok)} checks hold'); assert all(ok)
