"""Finite-volume return amplitudes and the second patch root in Chapter 7."""
from math import sqrt
import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import brentq
from last_turn_check import evolve, patch

rng = np.random.default_rng(42)


def close(x, y, tol=4e-12):
    assert_allclose(x, y, atol=tol, rtol=0)


def unitary(n):
    return np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0]


def wave(N, m, probabilities):
    """Build the whole unitary, including all the incoming and outgoing ports."""
    assert len(probabilities) == N-1
    D = 2*N*m
    W = np.zeros((D+m,D+m),complex)
    sub = lambda k: np.arange(k*m,(k+1)*m)
    inside = lambda j: sub(2*j)
    outside = lambda j: sub(2*j+1)
    def fill(rows,cols,M):
        W[np.ix_(rows,cols)] = M

    def mix():
        U = np.zeros((2*m,2*m),complex)
        U[:m,:m], U[m:,m:] = unitary(m), unitary(m)
        return U

    fill(inside(N-1), sub(2*N), unitary(m))
    fill(sub(2*N), outside(N-1), unitary(m))
    fill(outside(0), inside(0), unitary(m))
    for j,p in enumerate(probabilities,1):
        R,T = sqrt(p)*np.eye(m),sqrt(1-p)*np.eye(m)
        S = mix() @ np.block([[R,T],[T,-R]]) @ mix()
        fill(np.r_[outside(j),inside(j-1)], np.r_[inside(j),outside(j-1)], S)
    close(W.conj().T@W,np.eye(D+m))
    return W[:D,:D], W[:D,D:], W[D:,:D]


def check(N,m,probabilities,d):
    A,B,C = wave(N,m,probabilities)
    blocks = [B]
    for _ in range(2*N*m-1):
        blocks.append(A@blocks[-1])
    reached = np.linalg.matrix_rank(np.column_stack(blocks),tol=1e-10)
    assert reached == d

    # Collect probabilities independently from outgoing amplitudes.
    V = B.copy()
    p = []
    for _ in range(10000):
        amp = C@V
        p.append(np.linalg.norm(amp)**2/m)
        V = A@V
        if np.linalg.norm(V)<1e-11:
            break
    assert np.linalg.norm(V)<1e-11
    p = np.array(p)
    n = np.arange(1,len(p)+1)
    close(p.sum(), 1.)
    close(p@n, reached/m, 2e-10)
    close(p@np.maximum(2*N-n,0), (2*N*m-d)/m+p@np.maximum(n-2*N,0), 2e-10)
    if max(probabilities,default=0.) == 0:
        assert len(p)==2*N
        close(p[:-1],0.)
        close(amp.conj().T@amp,np.eye(m))
        # Fixed-frequency response referred to the upper count.
        for k in (.2,1.3,2.9):
            z=np.exp(1j*k)
            R=z*C@np.linalg.solve(z*np.eye(2*N*m)-A,B)
            close(R, amp*z**(-(2*N-1)))
    return p


def echo_test():
    for m in (1,3):
        for N in (1,2,6):
            check(N,m,[0.]*(N-1),2*N*m)
        check(5,m,[.09,.24,.05,.22],10*m)
        check(5,m,[.08,1.,.11,.03],6*m)
        for r in (.15,.65,.95):
            p = check(2,m,[r],4*m)
            close(p[1],r)
            close(p[::2],0.)
            close(p[3::2],(1-r)**2*r**np.arange(len(p[3::2])))
        close(check(2,m,[1.],2*m),[0,1])


def finite_signal():
    # A finite response can have a late pulse when an independent label leaves.
    r = .6
    R = np.diag([r,0.])
    T = np.diag([sqrt(1-r*r),1])
    U = np.array([[0.,1.],[1.,0.]])
    close(np.block([[R,T],[T,-R]]) @ np.block([[R,T],[T,-R]]), np.eye(4))
    close((R@U)@(R@U),np.zeros((2,2)))
    train = [R,T@U@T,-T@U@R@U@T]
    close([np.linalg.norm(h)**2/2 for h in train],[r*r/2,1-r*r,r*r/2])
    for offset in range(3):
        close(sum(train[i].T@train[i+offset] for i in range(3-offset)),
              np.eye(2) if offset==0 else np.zeros((2,2)))
    # Scalar pulses from a partially reflecting link. Cutting off the late
    # tail destroys orthogonality at the largest delay of the truncated train.
    for count in (2,4,8):
        train = np.r_[r,(1-r*r)*(-r)**np.arange(count-1)]
        assert abs(np.correlate(train,train,'full')[0])>1e-4

    # Integrate the variations of the marked volume directly on a sequence
    # of shrinking arcs. Include the maximum where the speed is 1/sqrt(3).
    a = 1/sqrt(3)
    for _ in range(30):
        R = R0 = 20.
        v = float(rng.uniform(.6,1.8))
        r0 = R/(1+v*v)
        U = Umax = r0*r0*v
        variation = 0.
        for _ in range(12):
            end = float(rng.uniform(max(v,a),2.3))
            if R/(1+end*end) <= a:
                break
            for b in ([a,end] if v<a else [end]):
                radius = R/(1+b*b)
                next_U = U*(1+v*v)**2*b/((1+b*b)**2*v)
                Umax = max(Umax,next_U)
                variation += abs(next_U-U)
                U,v = next_U,b
            v=1/(3*end)
            R=radius*(1+v*v)
        assert variation <= Umax*(3+9*(R0/a-1))*.5*np.log(r0/a)


def second_root(order,limit):
    R=5.55
    def trial(q):
        return evolve(q,sqrt(R/q-1))

    def error(q):
        return patch(trial(q),order,limit)[0]-1

    small = brentq(error,.72,.78)
    v = trial(small)
    close(small, .7514602, 1e-6)
    close(v.y_events[1][0][0], .7313151, 1e-6)
    assert abs(error(.74)-.008)<.0005
    def floor(q):
        return q*(1+1/(9*(R/q-1))-q*q)-.79*(1-.79**2)
    lower=brentq(floor,.79,.82)
    close(lower,.8067121,1e-7)
    close(trial(lower).y_events[1][0][0],.79,1e-10)
    assert error(lower)<-.01
    print("Smaller patch root and turn at the three-frame estimate",small,lower)
    return small


if __name__ == '__main__':
    echo_test()
    finite_signal()
    close(second_root(90,16),second_root(168,20),1e-6)
    print("Accessible volume counts, coherent packet delays and late echoes checked.")
