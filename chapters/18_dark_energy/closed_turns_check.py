"""Chapter 18. Count restored turns on a single finite singlet supply.

Compare exact counts with character integrals. Check the first correction,
closure modulo three, fixed lengths, two components and a subregion variance.
"""
from functools import lru_cache
from itertools import product
from math import comb, log, pi, sqrt
from fractions import Fraction
import numpy as np
from numpy.testing import assert_allclose as close

tau = Fraction(3, 8)
p = float(tau)/64


def m0(n):
    assert n >= 0 and n%2 == 0
    return comb(n, n//2)//(1+n//2)


def records(n, d, nu):
    # All signed assignments. Exclude unobserved nonzero signs elsewhere
    # by inclusion and exclusion over the specified blocks.
    at_least = [(tau*nu)**k*m0(n*d-6*k)/m0(n*d) for k in range(n+1)]
    weights = [sum((-1)**j*comb(n-k,j)*at_least[k+j] for j in range(n-k+1))/2**k
               for k in range(n+1)]
    prob = {q:weights[sum(map(abs,q))] for q in product((-1,0,1), repeat=n)}
    assert min(prob.values()) >= 0 and sum(prob.values()) == 1
    zero = {q:w for q,w in prob.items() if not sum(q)}
    z = sum(zero.values())
    assert z == sum(comb(n,k)*(-1)**k*comb(2*k,k)*at_least[k]/2**k for k in range(n+1))
    mod3 = sum(w for q,w in prob.items() if sum(q)%3 == 0)
    split = sum(w for q,w in zero.items() if not sum(q[:n//2]))
    half = sum(w*sum(q[:n//2])**2 for q,w in zero.items())/z
    # The elementary neighbor moves connect each set of fixed total count.
    left = set(prob)
    totals = set()
    while left:
        first = left.pop()
        assert sum(first) not in totals
        totals.add(sum(first))
        todo = [first]
        while todo:
            q = todo.pop()
            for i in range(n-1):
                a, b = q[i:i+2]
                for x in (-1,0,1):
                    r = q[:i]+(x, a+b-x)+q[i+2:]
                    if r in left:
                        left.remove(r)
                        todo.append(r)
    return list(map(float, (z, mod3, split, half)))


@lru_cache(None)
def rule(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x+1)/2, w/2


def weights(n, d, nu, order=96):
    # Use both reflection symmetries and resolve the two narrow maxima.
    assert n%2 == 0 and 0 <= nu <= 1
    x, w = rule(order)
    limit = min(pi/2, 14/sqrt(d*n))
    angle = x*limit
    mu = w*np.sin(angle)**2
    a = min(pi, 24/sqrt(n*p*nu)) if nu else pi
    theta = x*a
    wt = w*(a/pi)
    lu = np.log1p(-2*np.sin(angle/2)**2)
    denominator = mu @ np.exp(n*d*lu)

    def power(k, offset, delta):
        # k blocks and (d*n-offset) spins. Keep extra untouched spins
        # when removing one successful block, even for d > 6.
        term = (p*nu*np.exp(-6*lu))[:,None]*delta
        e = (d*n-offset)*lu[:,None]+k*np.log(abs(1-term))
        # Near the maximum use log1p to retain the finite-size correction.
        mask = term < .5
        row = np.broadcast_to((d*n-offset)*lu[:,None], e.shape)
        e[mask] = row[mask]+k*np.log1p(-term[mask])
        return np.exp(e)*np.sign(1-term)**k

    delta = 2*np.sin(theta/2)**2
    z = mu @ power(n,0,delta) @ wt / denominator
    mod3 = (1+2*float(mu @ power(n,0,1.5)[:,0])/denominator)/3
    split = mu @ ((power(n//2,0,delta) @ wt)**2*np.exp(-d*n*lu))/denominator
    second = p*nu*mu @ power(n-1,6,delta) @ (wt*np.cos(theta))/(denominator*z)
    half = second*n*n/(4*(n-1))
    return np.array([z,mod3,split,half])



def index_check():
    # Compute the discrete character average at finite N. A much shorter
    # index makes the correction from winding visible in ordinary precision.
    for n in (3000, 6000):
        N, d, nu = n*n//3, 6, 2/100
        x, w = rule(88)
        angle = 14*x/sqrt(d*N)
        mu = w*np.sin(angle)**2
        lu = np.log1p(-2*np.sin(angle/2)**2)
        den = mu @ np.exp(N*d*lu)
        base = weights(N,d,nu)[0]
        for divisor in (1, 100):
            dim = n//divisor
            j = np.arange(dim//2+1)
            dr = 2*np.sin(pi*j/dim)**2
            f = np.exp(N*(d*lu[:,None]+np.log1p(-p*nu*np.exp(-6*lu[:,None])*dr)))
            modes = (mu @ f)/den
            rel = (2*sum(modes)-modes[0]-modes[-1])/(dim*base)
            alpha = 3/(2*divisor**2*p*nu)
            predicted = 1+2*sum(np.exp(-alpha*np.arange(1,20)**2))
            if divisor == 1:
                close(rel, 1, atol=1e-11, rtol=0)
            else:
                assert rel > 1.5
                close(rel,predicted,rtol=.001)
            print("Boundary index, counter dimension, weight ratio, limit",
                  n,dim,rel,predicted)
    # Derivative of the Gaussian sum includes the variation of nu with R.
    a = 1.28
    sq = np.arange(1,30)**2
    def logz(x):
        return -2*x+log(1+2*sum(np.exp(-a*np.exp(-2*x)*sq)))
    h = 1e-5
    close(-(logz(h)-logz(-h))/(8*h),
          .5-a*sum(sq*np.exp(-a*sq))/(1+2*sum(np.exp(-a*sq))),atol=1e-10)


def check():
    index_check()
    for n,d,num in [(2,6,0),(4,6,1),(6,12,11),(6,6,49)]:
        nu = Fraction(num,50)
        close(weights(n,d,float(nu)),records(n,d,nu),atol=2e-13,rtol=0)
    for d, length in [(6,100),(12,128),(20,256)]:
        # m_2 R = sqrt(2). All three energies exceed m_3.
        nu = 2/length
        n = length*100000
        z = weights(n,d,nu)
        close(z,weights(n,d,nu,128),rtol=1e-11)
        leading = 1/sqrt(2*pi*n*p*nu)
        correction = (1-3*p*nu)/(8*p*nu)-9/(2*d)
        close((z[0]/leading-1)*n,correction,rtol=.001)
        close(z[1],1/3,atol=1e-13)
        close(z[2],2*leading**2,rtol=.001)
        close(z[3],n*p*nu/4,rtol=.001)
        h = length
        ratio = (n+h)/n
        heat = -np.log(weights(n+h,d,nu*ratio)/z)/(2*log(ratio))
        fixed = -log(weights(n+h,d,nu)[0]/z[0])/(2*log(ratio))
        close(heat[:3],[.5,0,1],atol=.001)
        close(fixed,.25,atol=.0002)
        print("Spins per trial, reference area divisor",d,length)
        print("E/T for one count, modulo three, two counts, fixed length",
              *heat[:3],fixed)
        print("Half-region variance relative to leading term",4*z[3]/(n*p*nu))


if __name__ == '__main__':
    check()
