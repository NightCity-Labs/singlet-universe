"""Straight singlets and a closed square with unobserved, shared quantum records."""
from functools import reduce
import numpy as np
from numpy.testing import assert_allclose
from four_contacts_check import area_plane, rotation, singlet

I = np.eye(2)
X = I[::-1]
psi = I[0]
tol = 3e-11


def check(a, b):
    assert_allclose(a, b, atol=tol, rtol=tol)


def turn(sigma, t):
    return np.cos(t)*np.eye(len(sigma))-1j*np.sin(t)*sigma


def controls(phases):
    q = np.exp(1j*np.array(phases))
    return q[:,None,None]*np.tril(X)+q.conj()[:,None,None]*np.triu(X)


def side(alpha, z):
    # Ordered quantum evolution of one incoming singlet with a common qubit.
    e = np.column_stack((psi, psi)).astype(complex)
    n = len(z)
    for zj in z:
        e[:,0] = turn(zj, alpha/n) @ e[:,0]
        e[:,1] = turn(zj, -alpha/n) @ e[:,1]
    pair = np.zeros((4,2),complex)
    pair[1] = np.exp(1j*alpha)*e[:,1]/np.sqrt(2)
    pair[2] = -np.exp(-1j*alpha)*e[:,0]/np.sqrt(2)
    rho = pair @ pair.conj().T
    loss = max(0., 1-np.trace(rho @ rho).real)
    gamma = np.vdot(e[:,1], e[:,0])
    check(loss, .5*(1-abs(gamma)**2))
    dev = np.linalg.norm(e-psi[:,None],axis=0).max()
    assert dev <= np.sqrt(loss/2)+1.5*alpha**2+tol
    spread = np.linalg.norm(z.mean(axis=0) @ psi)
    assert abs(dev-abs(alpha)*spread) <= .5*alpha**2+tol
    return loss, dev, spread


def unequal():
    # Keep one noncommuting record, with upper-branch mean t. Remove
    # only its predicted turn and use no projections on the record.
    for t in (.15,1/3,.5,.75,.9):
        for n in (16,64,256):
            v = np.column_stack((np.full(n,np.sqrt(t)),
                                 np.sqrt(1-t)*1j**np.arange(n)))
            P = v[:,:,None]*v[:,None,:].conj()
            Z = P-t*I
            check(Z[:,0,0],0)
            alpha = .53
            out = np.column_stack((psi,psi)).astype(complex)
            for Pi in P:
                for j,sign in enumerate([-1,1]):
                    out[:,j] = out[:,j]+np.expm1(sign*1j*alpha/n)*(Pi @ out[:,j])
            target = np.exp(1j*t*alpha*np.array([-1,1]))
            assert np.linalg.norm(out-psi[:,None]*target)<1/n
            assert np.linalg.norm(Z.mean(axis=0) @ psi)<tol


def fluctuations():
    rng = np.random.default_rng(108)
    for n in (1, 2, 3, 10, 52):
        z = controls(rng.uniform(-np.pi, np.pi, n))
        for alpha in (.003, .13, .52, .9):
            loss, dev, spread = side(alpha, z)
            if n>1 and n%2==0:
                err = sum(np.sqrt(side(alpha/2, zc)[0]/2) for zc in np.split(z,2))
                assert dev <= err+.75*alpha**2+tol
            check(side(alpha,controls(np.zeros(n)))[0], .5*np.sin(2*alpha)**2)
    for n in (16,64,256):
        k = .74
        loss, dev, spread = side(.53,controls(k*np.arange(n)))
        check(spread,abs(np.sin(n*k/2)/(n*np.sin(k/2))))
        assert dev < 3/n
        # A long wavelength can have zero mean on the whole side, but
        # finite local variance. Noncommuting turns need the segment test.
        z = controls(2*np.pi*np.arange(n)/n)
        loss, dev, spread = side(.53,z)
        check(spread,0)
        assert dev > .04 and loss > 1e-5
        assert np.linalg.norm(z[:n//2].mean(axis=0) @ psi) > .63


def six_pair_blocks():
    # Build the two-dimensional area operator from the six-pair swaps.
    k,q = area_plane()
    r = np.diag([1.,-1.])
    z = (k-r@k@r)/(2*q)
    check(z,X)
    alpha = .31
    for counts in ([8], [2,2,2,2], [1,2,1,3,1]):
        d = len(counts)
        fractions = np.array(counts)/sum(counts)
        blocks = reduce(np.kron,[psi]*d)
        mean = np.zeros((len(blocks),len(blocks)))
        plus,minus=blocks,blocks
        for j, b in enumerate(fractions):
            zj = reduce(np.kron,[I]*j+[z]+[I]*(d-j-1))
            mean += b*zj
            plus = turn(zj,b*alpha) @ plus
            minus = turn(zj,-b*alpha) @ minus
        check(np.linalg.norm(mean @ blocks)**2,fractions@fractions)
        check(np.vdot(minus,plus),np.prod(np.cos(2*alpha*fractions)))


def fresh_blocks():
    # Build J before normalizing the area. Its two right singular
    # directions must be the two singlets with j_F=0.
    from itertools import combinations, product
    from math import comb
    eye = np.eye(64)
    def swap(i,j):
        return eye.reshape([2]*6+[64]).swapaxes(i,j).reshape(64,64)
    c = sum(swap(i,j) for i,j in combinations(range(6),2))-3*eye
    eig,vec = np.linalg.eigh(c)
    V = vec[:,abs(eig)<tol]
    pi0 = V@V.T
    f0 = (eye-swap(4,5))/2
    mixed = eye-(swap(0,5)+swap(1,5)+swap(0,1))/3
    J = pi0@(eye-f0)@swap(4,0)@mixed@swap(4,1)@f0@pi0/2
    check(J.T@J,3/16*pi0@f0)
    tau = np.trace(J.T@J)
    check(tau,3/8)
    def m0(n):
        return comb(n,n//2)//(n//2+1)
    for n in (2,4,8,12):
        M = 24*n
        # A specified set of j successes leaves a singlet of M-6j pairs.
        success = np.array([tau**j*(m0(M-6*j)/m0(M)) for j in range(n+1)])
        fail = [sum((-1)**j*comb(l,j)*success[j] for j in range(l+1)) for l in range(n+1)]
        for l in range(1,n+1):
            bound = (m0(M-6*l)/m0(M))*(64-tau)**l
            assert fail[l] <= bound+tol and bound <= 2*(1-tau/64)**l
        total = spread = error = 0.
        beta = .82
        for pattern in product([0,1],repeat=n):
            h = sum(pattern)
            prob = sum((-1)**j*comb(n-h,j)*success[h+j] for j in range(n-h+1))
            assert prob>0
            b = np.bincount(np.cumsum(pattern))/n
            total += prob
            spread += prob*(b@b)
            error += 2*prob*(1-np.prod(np.cos(beta*b/2)))
        check(total,1.)
        check(spread,1/n+2*sum((n-l)*fail[l] for l in range(1,n))/n**2)
        assert error <= beta**2*spread/4+tol
    return tau


def direct_square(alpha,tau):
    # For one trial per side use the fundamental representation directly.
    from itertools import product
    from math import comb
    def m0(n):
        return comb(n,n//2)//(n//2+1)
    x,y = [rotation(i,4*alpha) for i in [0,1]]
    g = [I,x,x@y,y,I]
    ans = 0.
    for pattern in product([0,1],repeat=4):
        k = sum(pattern)
        # Only the upper sign turns. Each specified upper choice
        # contributes tau/2 and removes six spins from the supply.
        p = sum(comb(4-k,j)*(-1)**j*(tau/2)**(j+k)*m0(24-6*(j+k))
                for j in range(5-k))/m0(24)
        W = I
        for turn_on,a,b in zip(pattern,g,g[1:]):
            if turn_on:
                W = b.conj().T@a@W
        ans += p*abs(np.trace(W)/2)**2
    return ans


def supply_square(n,alpha,tau):
    # Trace the total-singlet projector by its SU(2) character integral.
    # Per trial the total character divided by 64 is cos(theta)^6, the
    # success character is tau/64. A success replaces the active sign by
    # either sign with equal weight. On failure it stays. Start at no turn.
    # In SO(3) the longitudinal component is unchanged. The transverse
    # component accumulates the phase of each successive upper turn.
    M = 24*n
    m = M//2+1
    theta = np.pi*np.arange(1,(m+1)//2+1)/(m+1)
    # Integrand is even. Gauss-Chebyshev of the second kind is exact
    # through degree 2m-1. Omitted nodes have fourth products <4e-36.
    keep = np.maximum(np.cos(theta)**6,tau/64)**(4*n)>1.e-36
    w = np.sin(theta)**2
    # At the midpoint the unweighted character vanishes but the
    # successful records can contribute. Count this unpaired node once.
    if m%2:
        w[-1] *= .5
    theta,w = theta[keep],w[keep]
    z = np.cos(theta)**6
    A = z[:,None,None]*np.eye(2)+tau/64*(np.ones((2,2))/2-np.eye(2))
    A = A.astype(complex)
    A[:,1,:] *= np.exp(4j*alpha/n)
    f = np.linalg.matrix_power(A,n)[:,:,0].sum(axis=1)
    x,y = [rotation(i,4*alpha) for i in [0,1]]
    g = [I,x,x@y,y,I]
    total = np.eye(3)
    pauli = [X,np.array([[0,-1j],[1j,0]]),np.diag([1.,-1.])]
    for a,b in zip(g,g[1:]):
        sig = 1j*(b.conj().T@a-I*np.cos(2*alpha))/np.sin(2*alpha)
        v = np.array([np.trace(sig@s).real/2 for s in pauli])
        along = v[:,None]*v
        across = np.cross(v,np.eye(3)).T
        rot = (z[:,None,None]**n*along+f.real[:,None,None]*(np.eye(3)-along)
               +f.imag[:,None,None]*across)
        total = rot@total
    # |tr U|^2 = 1 + tr Ad(U), also for the averaged four-link record.
    return (1+(w@np.trace(total,axis1=-2,axis2=-1))/(w@(z**(4*n))))/4


def square(alpha,n,k):
    # Evolve all eight spins and one shared record, with no reset or
    # measurement at any corner. Then project the four pairs at the corners.
    x,y = (rotation(i,4*alpha) for i in [0,1])
    labels = [I,x,x@y,y,I]
    state = reduce(np.kron,[singlet]*4+[psi]).reshape([2]*9).astype(complex)
    z = controls(k*np.arange(4*n))
    for j in range(4):
        G = labels[j+1].conj().T @ labels[j]
        sigma = 1j*(G-I*np.cos(2*alpha))/np.sin(2*alpha)
        check(sigma@sigma,I)
        spin = turn(sigma,2*alpha/n)
        total = np.eye(4)
        for zj in z[j*n:(j+1)*n]:
            op = np.kron(I,(I-zj)/2)+np.kron(spin,(I+zj)/2)
            total = op @ total
        t = 2*j+1
        rotated = np.moveaxis(state,[t,8],[0,1])
        out = total @ rotated.reshape(4,-1)
        state = np.moveaxis(out.reshape([2]*9),[0,1],[t,8])
    state = state.transpose(7,0,1,2,3,4,5,6,8).reshape((4,)*4+(2,))
    for _ in range(4):
        state = np.tensordot(singlet,state,axes=1)
    return 64*np.linalg.norm(state)**2


if __name__ == '__main__':
    unequal()
    fluctuations()
    six_pair_blocks()
    alpha = .41
    target = (1-2*np.sin(alpha)**4)**2
    tau = fresh_blocks()
    for n in (1,8,256,1024,4096,16384,65536,262144):
        result = supply_square(n,alpha,tau)
        assert 0<result<=1
        if n==1:
            check(result,direct_square(alpha,tau))
        if n>=4096:
            assert abs(result-target)<210/n
        print("Shared supply, contacts per side, fourth reading and error", n,result,result-target)
    for n in (4,16,64,256):
        check(square(alpha,n,0),1.)
        value = square(alpha,n,np.pi/2)
        print('contacts per side, fourth reading and error',n,value,value-target)
        assert abs(value-target)<2/n**2
    print('Straight singlets, six-pair areas and unmeasured records passed.')
