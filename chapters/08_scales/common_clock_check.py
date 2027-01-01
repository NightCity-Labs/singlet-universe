"""The phase cost of an extra spin and the exchange of two free clocks."""
from math import comb, pi
import numpy as np
from numpy.testing import assert_allclose


def check(x,y):
    assert_allclose(x,y,atol=2e-12,rtol=2e-12)


def m(r,d):
    # d is twice the spin.
    if d<0 or d>r or (d+r)%2:
        return 0
    k = (r-d)//2
    return comb(r,k)*(d+1)//(r-k+1)


def operator(n,i,j):
    return np.eye(2**n).reshape([2]*n+[2**n]).swapaxes(i,j).reshape(2**n,2**n)


def sectors(n):
    from itertools import combinations
    eye = np.eye(2**n)
    J2 = .75*n*eye+sum(operator(n,i,j)-.5*eye for i,j in combinations(range(n),2))
    eig,U = np.linalg.eigh(J2)
    d = (np.sqrt(1+4*eig)-1).round().astype(int)
    check(eig,d*(d+2)/4)
    for k in sorted(set(d)):
        v = U[:,d==k]
        assert v.shape[1]==(k+1)*m(n,k)
        yield int(k),v@v.T


def two_clocks(n,states):
    # A matched purification is a matrix on A and the conjugate B spins.
    eye = np.eye(2**n)
    T = (eye+operator(n,0,1))/2
    V = (eye+operator(n,2,3))/2
    S = operator(n,0,2)@operator(n,1,3)
    check(S@T@S,V)
    diff = (T-V)@(T-V)
    for w1,w2 in [(1/4,1/8),(1/12,1/8),(1/7,1/7)]:
        for t in (0.,.04,.5,2.,5.):
            U = (eye+np.expm1(-4j*w1*t)*T)@(eye+np.expm1(-4j*w2*t)*V)
            for psi,c in states:
                check(S@psi@S,psi)
                check(np.linalg.norm(psi),1)
                check(np.vdot(psi,diff@psi),c)
                out = U@psi
                weight = np.linalg.norm((out-S@out@S)/2)**2
                check(weight,c*np.sin(2*t*(w1-w2))**2)


def matched():
    # Entire finite Phi_6, without choosing the four probe spins first.
    d,proj = next(sectors(6))
    assert d==0
    two_clocks(6,[(proj/np.sqrt(m(6,0)),2*m(2,2)/m(6,0))])

    # Trace the other r-4 A spins by coupling their total spin to those
    # of the four probes. Make a swap-invariant purification of the result.
    # Any such purification gives the same weights, by the whole swap.
    projectors = list(sectors(4))
    states = []
    for r in (12,19,24,49,102):
        for d in range(r%2,r//2+1,2):
            psi = np.zeros((16,16))
            for s,P in projectors:
                copies = sum(m(r-4,b) for b in range(abs(s-d),s+d+1,2))
                psi += P*np.sqrt(copies/((s+1)*m(r,d)))
            a = m(r-2,d)/m(r,d)
            b = m(r-4,d)/m(r-2,d)
            c = 2*a*(1-b)
            assert c>=3/16
            states.append((psi,c))
    two_clocks(4,states)


def price():
    rng = np.random.default_rng(625)
    for B in (2,7,30,128):
        for _ in range(25):
            sizes = rng.choice([2.,4.,6.],B)
            radii = rng.uniform(.25,6.,B)
            radii *= sizes.sum()/radii.sum()
            common = .5/sizes.mean()
            w = .5/radii
            x = np.subtract.outer(w,w)**2/np.outer(w,w)
            check(w.mean()-common,common*np.triu(x,1).sum()/B**2)
            assert w.mean()>=common-1.e-13
            if sizes.mean()<2*np.sqrt(pi):
                assert sizes.mean()/(8*pi)<w.mean()


def capacity():
    from itertools import combinations
    from numpy.polynomial.legendre import leggauss
    # Three entries. At every frequency remove the common spatial mode.
    # This is admissible on the whole field since (3/2)*(1/2)<1.
    B = 3
    spatial = (B*np.eye(B)-np.ones((B,B)))/(B-1)
    check(np.linalg.eigvalsh(spatial),[0,1.5,1.5])
    # Restrict to three orthogonal constant profiles on disjoint
    # thirds of the time interval. No frequency truncation of the state.
    x,w = leggauss(128)
    xi,w = 5*(x+1),5*w
    for h in (.2,1.,4.):
        duration = h/B
        norm = np.sqrt(duration)*np.sinc(.5*duration*xi/pi)
        waves = norm*np.exp(1j*duration*np.outer(np.arange(B),xi))
        C = (waves*(w/(2*pi*(1+np.exp(2*pi*xi)))))@waves.conj().T
        p,U = np.linalg.eigh(C)
        assert np.min(p)>0
        all_entries = np.kron(spatial,C)
        W = np.array([np.kron(np.eye(B)[i],U[:,-1]) for i in range(B)]).T
        check(np.linalg.det(W.conj().T@all_entries@W),0)
        W = np.array([np.kron(np.eye(B)[i],U[:,i]) for i in range(B)]).T
        check(W.conj().T@all_entries@W,np.diag(p))
        # Sum over the occupied eigenstates of the entire nine-mode field.
        val,V = np.linalg.eigh(all_entries)
        M = W.conj().T@V
        joint = 0.
        for n in range(B,B*B+1):
            for J in combinations(range(B*B),n):
                mask = np.isin(np.arange(B*B),J)
                prob = np.prod(np.where(mask,val,1-val))
                block = M[:,mask]
                joint += prob*np.linalg.det(block@block.conj().T).real
        assert joint>0 and abs(joint/np.prod(p)-1)<1.e-6
    # All occupation swaps with the remaining energy fixed by the places.
    ids = np.arange(4**B).reshape([2]*(2*B))
    interchanges = [ids.swapaxes(i,B+i).ravel() for i in range(B)]
    digits = np.array(np.unravel_index(ids.ravel(),ids.shape))
    k = digits[B:].sum(axis=0)
    for charge in (B-1,B):
        allowed = k<=charge
        closed = True
        for perm in interchanges:
            check(perm[perm],ids.ravel())
            for q in interchanges:
                check(perm[q],q[perm])
            closed &= np.array_equal(allowed[perm],allowed)
        assert closed==(charge==B)
    print("Correlated incident streams and reversible spin count passed.")


def extension():
    # A common latent transmission parameter produces a correlated
    # exchangeable law with consistency under enlargement.
    for B in (2,4,8):
        for M in (B,2*B,10*B):
            k = np.arange(M+1)
            both = np.array([comb(i,B)/comb(M,B) for i in range(M+1)])
            with_replacement = (k/M)**B
            assert np.min(both-with_replacement)>=-B*(B-1)/(2*M)-1.e-14
            law = sum(np.array([comb(M,i)*p**i*(1-p)**(M-i)
                                for i in range(M+1)])/2 for p in (.2,.9))
            check(law@both,(.2**B+.9**B)/2)
            assert law@both>=(law@k/M)**B
            # Fixed half of the population has a changing two-site law.
            assert abs(comb(M//2,2)/comb(M,2)-.25)>1.e-4
    print("Transfer counts with a shared record and the sampling bound passed.")


def commuting_contacts():
    # A quota suppresses support for simultaneous flips.
    for B in (2,3,5):
        d = 2**B
        ids = np.arange(d)
        w = np.array([int(i).bit_count() for i in ids])
        I = np.eye(d)
        ops = [I[ids^(1<<i)]*(i+1) for i in range(B)]
        v = I[:,0]
        product = v
        for X in ops:
            product = X@product
        check(np.linalg.norm(product)**2,np.prod([np.linalg.norm(X@v)**2 for X in ops]))
        check(product[:-1],0)
        for q in range(1,B):
            allowed = (w<=q)
            a,b = [X*allowed*allowed[:,None] for X in ops[:2]]
            assert np.linalg.norm(a@b-b@a)>0
        # A hidden label can prohibit exactly one of the commuting flips.
        branch = np.eye(B)
        full = [np.kron(np.eye(B)-branch[i,:,None]*branch[i],X) for i,X in enumerate(ops)]
        v = np.kron(np.ones(B)/np.sqrt(B),v)
        product = v
        for X in full:
            assert np.linalg.norm(X@v)>0
            product = X@product
            for Y in full:
                check(X@Y,Y@X)
        check(product,0)


if __name__ == '__main__':
    matched()
    price()
    print("Matched clock exchanges, conditional spin sectors and the excess price passed.")
    capacity()
    extension()
    commuting_contacts()
    print("Transfer commutators and disabled channels passed.")
