"""Mass preparations, real clock lines and locality of the transformed spin reading."""
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag, expm

rng = np.random.default_rng(12673)


def check(a, b):
    assert_allclose(a, b, atol=3e-11, rtol=3e-11)


def random_unitary(n, scale=1):
    h = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    return expm(scale*(h-h.conj().T))


def mass():
    e = np.eye(4)
    pair = (np.kron(e[0], e[1])-np.kron(e[1], e[0]))/np.sqrt(2)
    m, o = (np.kron(e[i],pair) for i in [2,0])
    I = np.eye(64)
    def swap(i,j):
        return I[np.arange(64).reshape(4,4,4).swapaxes(i,j).ravel()]
    P,Q,S = swap(0,1),swap(0,2),swap(1,2)
    R = P@Q
    alt = (I+R+R.T-P-Q-S)/6
    v = np.sqrt(3)*alt@m
    check(alt@alt,alt)
    check(v@v,1)
    for Y in (I,R,R.T,P,Q,S):
        check(m@Y@m,(v@Y@v+2*(o@Y@o))/3)
    X = P+Q
    check(X@o,o)
    check(m@X@X@m,2)
    for a in range(10):
        check(m@np.linalg.matrix_power(R,a)@m, float(a%3==0))

    # Additional register. The two intensities alone allow any second line in [0,1].
    z = np.exp(2j*np.pi/3)
    for q in (0.,.1,.5,.75,1.):
        aux = np.sqrt([q/4,3*q/4,(1-q)/2,(1-q)/2])
        L = np.kron(alt,np.eye(4))+np.kron(I-alt,np.diag([1,-1,z,z.conjugate()]))
        marked, same = np.kron(m,aux), np.kron(o,aux)
        G = 2*np.eye(len(L))+L+L.conj().T
        check(marked@G@marked,2)
        check(same@G@same,1)
        check(np.real(marked@L@L@marked),q)
        check(np.linalg.norm(G@same-same)**2,3*q)

    # Products of coherent whole permutations with noncommuting controls.
    for _ in range(12):
        L = np.eye(128)
        for U in (P,Q,S,P):
            T = random_unitary(2)
            L = (np.kron((I+U)/2,T)+np.kron((I-U)/2,random_unitary(2)))@L
        aux = random_unitary(2)[:,0]
        M,O,V = (np.kron(u,aux) for u in (m,o,v))
        G = 2*np.eye(len(L))+L+L.conj().T
        a,b = (M.conj()@G@M).real-2,(O.conj()@G@O).real-1
        d = 2*b-3*a
        check(d,4-V.conj()@G@V)
        check((M.conj()@L@M).real,a/2)
        err = (M.conj()@L@L@M).real-np.linalg.norm(G@O-O)**2/3+2*b/3
        assert -2*d/3-1e-12 <= err <= 1e-12


def links():
    z = .35
    for p in (1,2,3):
        k = 2*p+1
        n = 2*k
        d = z/(1-z*z)*np.sqrt(np.arange(1,n)*np.arange(2,n+1))
        D = np.kron(np.diag(d,-1)+np.diag(d,1)+np.diag(
            (1+z*z)/(1-z*z)*np.arange(1,n+1)),np.eye(2))
        A = random_unitary(2)
        for L in ([A]*(n-1),[A if j%2==0 else A.conj().T for j in range(n-1)],
                  [random_unitary(2) for _ in range(n-1)],
                  [random_unitary(2,1.e-6)@A for _ in range(n-1)]):
            U = [np.eye(2)]
            for step in L:
                U.append(step@U[-1])
            U = block_diag(*U)
            W = U@D@U.conj().T
            for l in range(-p,p+1):
                W = D@W-W@D-l*W
            diff = np.diff(L,k,axis=0)
            for j in range(k-1):
                a,b = 2*(j+k+1),2*j
                check(W[a:a+2,b:b+2]/np.prod(d[j:j+k+1]),-diff[j])
            if p==1:
                norm = lambda x: np.linalg.norm(x,ord=2)
                eps = max(map(norm,diff))
                M = L[0]-2*L[1]+L[2]
                assert 6*norm(M)**2 <= 16*eps+20*eps**2+1e-12
                assert norm(L[1]-L[0])**2 <= 2*norm(M)+1e-12
    # Compare the first two disk eigenvectors with the change in resolution.
    n = 150
    x = np.arange(1,n+1)
    up = np.diag(np.sqrt(x[1:]*x[:-1]),-1)
    U = expm(np.arctanh(z)*(up-up.T))
    packet = (1-z*z)*np.sqrt(x)*z**(x-1)
    check(U[:,0],packet)
    check(U[:,1]*np.sqrt(2)*z/(1-z*z),(x-(1+z*z)/(1-z*z))*packet)
    # A finite ladder has a boundary defect. Check the original low sizes.
    L = random_unitary(2)
    W = np.kron(U,np.eye(2))@block_diag(*(np.linalg.matrix_power(L,j)
                                      for j in range(n)))@np.kron(U.T,np.eye(2))
    reading = W@np.diag(np.repeat(x,2))@W.conj().T
    i = np.arange(24)//2
    check(reading[:24,:24][abs(i[:,None]-i)>1],0)


if __name__ == '__main__':
    mass()
    links()
    print("Mass preparations, controlled paths, imperfect returns and finite differences passed.")
