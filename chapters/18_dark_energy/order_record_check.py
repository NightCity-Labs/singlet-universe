"""From whole-site swaps to the spectrum of the clock. Chapter 18."""
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

rng = np.random.default_rng(2027)


def close(x, y):
    assert_allclose(x, y, atol=4e-11, rtol=2e-11)


def random_unitary(n):
    return np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0]


def site_harmonic():
    # Build the change of relative level from the neighboring size operators,
    # then resolve the three Fourier components of the original site clock.
    from scipy.linalg import expm
    n = 108
    d = np.arange(1,n+1)
    D = np.diag(d)
    up = np.diag(np.sqrt(d[:-1]*d[1:]),-1)
    for z in (.1,.26,.45):
        U = expm(np.arctanh(z)*(up-up.T))
        Y = (up-2*z*D+z*z*up.T)/(1-z*z)
        close((U@up@U.T)[:7,:7],Y[:7,:7])
        close(U[:,0],(1-z*z)*np.sqrt(d)*z**(d-1))
        Dplus = z*Y/(1-z*z)
        Dzero = (1+z*z)/(1-z*z)*(U@D@U.T)
        for t in (0.,.4,1.3,2.1):
            motion = (U*np.exp(1j*t*(d-1)))@U.T
            direct = motion@D@motion.conj().T
            prediction = Dzero+np.exp(1j*t)*Dplus+np.exp(-1j*t)*Dplus.T
            close(direct[:6,:6],prediction[:6,:6])


def site():
    # Build the three-spin doublets from their magnetic basis. Retain the
    # incident spin on both paths. The two unused spins factor out.
    e = np.eye(8)
    a = (e[2]-e[4])/np.sqrt(2)
    b = (2*e[1]-e[2]-e[4])/np.sqrt(6)
    a = np.column_stack((a,-a[::-1]))
    b = np.column_stack((b,-b[::-1]))
    singlet = np.array([0.,1.,-1.,0.])/np.sqrt(2)
    T = np.kron(b, (np.kron(a,a) @ singlet)[:,None])
    def move(M,k):
        return M.reshape(8,8,8,-1).swapaxes(0,k).reshape(M.shape)
    def cycle(M):
        return move(move(M,2),1)
    V = (move(T,1)+move(T,2))/np.sqrt(2)
    close(T.T @ V, 0)
    close(V.T @ V, np.eye(2))
    close(V.T @ cycle(V), np.eye(2)/2)
    close(cycle(cycle(cycle(T))),T)
    bases = np.column_stack([T,cycle(T),cycle(cycle(T))])
    close(bases.T@bases, np.eye(6))
    P,Q = (bases.T @ move(bases,i) for i in [1,2])
    R = P.T @ Q
    for j in range(10):
        close(np.linalg.matrix_power(R,j)[:2,:2], np.eye(2)*(j%3 == 0))
    close((P@P).T@(Q@Q),np.eye(6))
    # Compare one encounter per raised level with three time intervals.
    L = np.diag(np.sqrt(np.arange(1,8)*np.arange(2,9)), -1)
    U = sum(np.kron(np.diag(np.eye(8)[j]),np.linalg.matrix_power(R,j)) for j in range(8))
    close(U @ np.kron(L,np.eye(6)) @ U.T, np.kron(L,R))
    weights = np.exp(2j*np.pi*np.arange(3)[:,None]*np.arange(8)/3).mean(axis=0)
    close(U[::6,::6],np.diag(weights))
    return P,Q


def two_orders(P,Q,p,Z,s):
    # Compare full unitary arms on the incident doublet and the purified register.
    n=len(p)
    eye=np.eye(n)
    W=random_unitary(n)
    E,F=(eye+Z)/2,(eye-Z)/2
    A=np.kron(P,W@E)+np.kron(Q,W@F)
    B=np.kron(Q,W@E)+np.kron(P,W@F)
    close(A.conj().T@A, np.eye(6*n))
    close(A+B,np.kron(P+Q,W))
    op=A.conj().T@B
    rot=np.diag(np.exp(1j*s*np.log(p)))
    D=np.kron(np.eye(6),rot)
    def take(M):
        return np.einsum('iaja,a->ij', M.reshape(6,n,6,n)[:2,:,:2,:],p)
    close(take(op),0)
    second=take(D.conj().T@op@D@op)
    diff=rot.conj().T@Z@rot-Z
    f2=np.trace(np.diag(p)@diff@diff).real/4
    close((second+second.conj().T)/2,np.eye(2)*f2)
    return f2


def record(P,Q):
    # A two-spin interchange in one species of the matched four-spin singlet.
    bits=np.arange(16).reshape((2,)*4)
    swaps=[np.eye(16)[bits.swapaxes(i,j).ravel()] for i in range(4) for j in range(i)]
    # For four spins J^2 = sum of the six transpositions.
    lam,axes=np.linalg.eigh(sum(swaps))
    L=axes[:,abs(lam)<1e-10]
    assert L.shape==(16,2)
    Phi=L@L.T/np.sqrt(2)
    close(swaps[0]@Phi,Phi@swaps[0].T)
    Z=L.T@swaps[0]@L
    close(np.linalg.eigvalsh(Z),[-1,1])
    close(two_orders(P,Q,np.ones(2)/2,Z,1.3),0)
    # Opposite orders after two steps give unity. A later recurrence alone
    # cannot certify the record.
    p=np.array([.8,.2])
    X=np.array([[0.,1.],[1.,0.]])
    close(two_orders(P,Q,p,X,np.pi/np.log(4)),1)
    close(two_orders(P,Q,p,X,2*np.pi/np.log(4)),0)
    for n in (2,3,7):
        p=rng.uniform(.015,1,n)
        p/=p.sum()
        U=random_unitary(n)
        Z=(U*np.where(np.arange(n)%2==0,-1.,1.))@U.conj().T
        psi=np.diag(np.sqrt(p)).ravel()
        mismatch=(np.kron(Z,np.eye(n))-np.kron(np.eye(n),Z.T))@psi
        error=np.vdot(mismatch,mismatch).real/4
        def second(t):
            r=np.exp(1j*t*np.log(p))
            return .25*np.sum(p[None,:]*abs(Z*(r.conj()[:,None]*r-1))**2)
        for t in (0.,.01,.31,1.,2.,3.5):
            close(second(t), two_orders(P,Q,p,Z,t))
        integral=quad(lambda t: second(t)/np.cosh(np.pi*t),-16,16,epsabs=1e-13)[0]
        close(error,integral)
        assert error>1e-4


def stability():
    for x in (.02,.2,.77,.999999):
        a=(1+x)/(1-x)
        c=np.sqrt(2*x)/(1-x)
        for n in (3,6,16,38):
            d=np.arange(1,n+1)
            upper=np.diag(c*np.sqrt(d[:-1]*d[1:]/2),1)
            D=np.diag(d*a)+upper+upper.T
            w=D[:,0]/np.linalg.norm(D[:,0])
            for f2 in (0.,1e-5,-.001,.05,.4,1.):
                for tail in (np.zeros(n-3),rng.uniform(-1,1,n-3)):
                    F=np.diag(np.r_[1.,0.,f2,tail])
                    val,V=np.linalg.eigh((D@F+F@D)/a)
                    for sign in (-1,1):
                        S=(V*np.where(abs(val)<1e-14,sign,np.sign(val)))@V.T
                        err=np.linalg.norm(S[:,0]-w)
                        assert err<=2*np.sqrt(3)*abs(f2)+1e-11
                        if f2:
                            assert err>1e-9
                        else:
                            close(S[:,0],w)


if __name__=="__main__":
    site_harmonic()
    P,Q=site()
    record(P,Q)
    stability()
    print("Three-slot cycle, spin record, modular sum rule and radial stability passed.")
