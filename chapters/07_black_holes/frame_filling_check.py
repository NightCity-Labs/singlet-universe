"""One-passage frame filling, including occupations and singlet partners."""
from math import comb, log, pi, sqrt
from itertools import product
import numpy as np
from numpy.testing import assert_allclose


def close(a, b):
    assert_allclose(a, b, atol=8e-13, rtol=2e-12)


def tensor(items):
    result = items[0]
    for item in items[1:]:
        result = np.kron(result, item)
    return result


def embed(k):
    # Each source and sink is initially in a singlet with another spin.
    # Compensators are retained. The second species undergoes the same swaps.
    # Construct overlaps first, to avoid the 2**(9*k) product space.
    s = np.array([0,1,-1,0])/sqrt(2)
    raw = np.kron(s,s).reshape((2,)*4)
    cols = [raw.ravel(),raw.swapaxes(0,2).ravel()]
    a = np.array(cols)
    close(a@a.T, [[1,.5],[.5,1]])
    v = np.column_stack([np.kron(np.eye(2)[i],np.kron(t,t)) for i,t in enumerate(cols)])
    close(v.T@v, np.eye(2))
    if k==1:
        return v
    return np.eye(2**k)  # Work in the isometric image of the occupation basis.


def check(k):
    V = embed(k)
    x = np.array([[0,1],[1,0]])
    rho = tensor([(np.eye(2)-x/2)/2]*k)
    p, U = np.linalg.eigh(rho)
    K = (U*(-np.log(p)))@U.T
    K -= np.eye(2**k)*np.trace(K)/(2**k)
    levels, Q = np.linalg.eigh(K)
    sizes = np.array([sum(bits) for bits in product(range(2),repeat=k)])
    B = np.column_stack([(sizes==j)/sqrt(comb(k,j)) for j in range(k+1)])
    hop = np.diag([sqrt((k-j)*(j+1)) for j in range(k)],1)
    close(K@B, B@(hop+hop.T)*log(3)/2)
    full = np.outer(V[:,-1],V[:,-1])
    rng = np.random.default_rng(k)
    q = np.linalg.qr(rng.normal(size=(2**k, 2)))[0]
    for theta in [0.,.39,1.14,pi/2,pi]:
        evolution = (Q*np.exp(-2j*theta*levels/log(3)))@Q.T
        psi = evolution[:,0]
        c = np.array([sqrt(comb(k,j))*(-1j*np.sin(theta))**j*np.cos(theta)**(k-j)
                      for j in range(k+1)])
        close(psi,B@c)
        close(np.vdot(psi,sizes*psi), k*np.sin(theta)**2)
        close(np.vdot(V@psi,full@(V@psi)), np.sin(theta)**(2*k))
        f = V@evolution@q
        close(np.trace(f.conj().T@full@f), np.linalg.norm(f.conj().T@V[:,-1])**2)
        if theta == pi/2:
            close(np.linalg.eigvalsh(f.conj().T@full@f),[0.,np.linalg.norm(q[0])**2])
    shifted = np.linspace(-.11,.22,k)
    step = tensor([np.cos(t)*np.eye(2)-1j*np.sin(t)*x for t in pi/2+shifted])
    close(abs(step[-1,0])**2,np.prod(np.cos(shifted)**2))


if __name__ == "__main__":
    for number in [1,2,3,5,7]:
        check(number)
    for k in (100,10**5,10**12):
        # log1p avoids loss of precision at a macroscopic entry count.
        p = np.exp(k*np.log1p(-np.sin(1/sqrt(k))**2))
        assert abs(p-np.exp(-1)) < .1/k
    print("Transfer, symmetric sectors, reversed projection and errors passed.")
