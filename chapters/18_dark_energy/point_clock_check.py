"""Restoration of a family ray, compensation of the count and the scalar pole."""
from math import comb, sqrt
import numpy as np
from numpy.testing import assert_allclose


def close(a, b):
    assert_allclose(a, b, atol=3e-12, rtol=2e-12)


def family():
    rng = np.random.default_rng(116)
    # The first-return words form mutually orthogonal outcome spaces.
    M = np.diag([(sqrt(2)-1)/sqrt(2), (sqrt(2)+1)/sqrt(2)])
    a = np.array([sqrt(3*comb(2*j, j)/(j+1))/6**(j+1) for j in range(25)])
    close(a @ a, M[0,0]**2)
    for visibility in [0.0, .35, 1, 1.01]:
        # Mix all record vectors by an arbitrary complex rotation.
        U = np.linalg.qr(rng.normal(size=(25,25))+1j*rng.normal(size=(25,25)))[0]
        record = visibility * U @ a
        A = np.kron(np.linalg.inv(M), record[:,None])
        v = np.array([.6, .8j])
        close(A @ M @ v, np.kron(v, record))
        loss = np.eye(2) - A.conj().T @ A
        close(M @ loss @ M, M @ M - np.linalg.norm(record)**2*np.eye(2))
        assert (np.linalg.eigvalsh(loss).min() >= -1e-12) == (visibility <= 1)


def joint(n, x):
    d = np.arange(1, n+1)
    u = np.sqrt(d*x**(d-1))
    u /= np.linalg.norm(u)
    b = np.linalg.norm(d*u)
    pi = np.outer(u,u)
    ev, vec = np.linalg.eigh(d[:,None]*pi+pi*d)
    S = (vec * np.where(ev < -1e-10, -1., 1.)) @ vec.T
    close(S.T @ S, np.eye(n))
    close(S @ u, d*u/b)
    # Unused states can acquire independent phases while both paths close.
    phases = np.where(np.abs(ev) < 1e-10, np.exp(1j*d), np.sign(ev))
    S = (vec * phases) @ vec.T.conj()
    close(S.conj().T @ S, np.eye(n))
    close(S @ u, d*u/b)
    close(S.conj().T @ u, d*u/b)
    clock = np.arange(n)
    V = np.eye(n*n)[:, (d-1)*n+n-d]
    joint_state = V @ u
    counts = (d[:,None]-1+clock[None,:]).ravel()
    close(counts*joint_state, (n-1)*joint_state)
    ref = np.exp(2j*np.pi*np.outer(clock, clock)/n)
    close(ref.conj().T @ ref/n, np.eye(n))
    for op in [S, S.conj().T]:
        # Each hop changes the reference in the opposite direction.
        lift = V @ op @ V.T
        close((counts[:,None]-counts[None,:])*lift, 0)
        close(lift.conj().T @ lift, V @ V.T)
        for eta in [0., .29, 1.25, 4.1]:
            read = np.kron(np.eye(n), np.exp(1j*eta*(clock-n)))
            packet = read @ joint_state
            close(packet, np.exp(-1j*eta*d)*u)
            close(read @ lift @ joint_state, packet*d/b)
            if eta == 1.25:
                assert np.linalg.norm(op @ packet-packet*d/b)>.05
    # Environmental leakage lowers the permitted rate even for exact balance.
    for gain in (.1,.8,1.):
        T = gain*S
        close(T @ u, (gain/b)*d*u)
        close(1-np.linalg.norm(T @ u)**2, 1-gain**2)
    for op in [S, np.eye(n), np.diag(np.exp(.31j*d))]:
        c = np.vdot(d*u, op @ u).real/b
        for h in [0., .3, 1/b]:
            close(np.linalg.norm(op @ u-h*d*u)**2, (h*b-c)**2+1-c*c)
    # A single position-independent isometry could not reweight all rotated
    # preparations. Verify the mismatch of Gram matrices at a nonzero angle.
    overlap = np.sin(.53*d)/(np.sin(.53)*d)
    assert abs(overlap @ (u**2-(d*u/b)**2)) > 1e-4


def angular():
    n = 7
    d = np.arange(1,n+1)
    # A finite set of reference labels. Physical point states in each fiber
    # carry the magnetic phases of an axial rotation.
    r = np.sqrt(d*.72**(d-1))
    r /= np.linalg.norm(r)
    mask = np.repeat(d,d)
    u = r[mask-1]/np.sqrt(mask)
    w = mask*u/np.linalg.norm(mask*u)
    # The Householder map is one completion on the unused directions.
    delta = (u-w)/np.linalg.norm(u-w)
    S = np.eye(len(u))-2*np.outer(delta,delta)
    close(S@u,w)
    az = np.concatenate([np.arange(1-k,k,2) for k in d])
    total = 0
    for theta in (0., .18, 1.2, 2.3):
        U = np.diag(np.exp(1j*theta*az))
        local = U@S@U.conj().T
        close(local.conj().T@local, np.eye(len(u)))
        close(local@(U@u),U@w)
        shift = np.diag(np.exp(.27j*az))
        G = shift@U
        close((G@S@G.conj().T)@shift,shift@local)
        total += np.linalg.norm(S@(U@u)-U@w)
    assert total>1


def spectral_test():
    from scipy.linalg import expm
    rng = np.random.default_rng(411)
    for n in (3, 5, 14, 46):
        j = np.arange(n)
        u = np.eye(n)[0]
        # Three coherent paths, compared with two paths.
        B = np.exp(-2j*np.pi*np.outer(j,np.arange(3))/3)/np.sqrt(3)
        close(B[:3]@B[:3].conj().T, np.eye(3))
        three = B @ B[0].conj()
        close(three, (j%3 == 0).astype(float))
        two = (1+(-1.)**j)/2
        close((abs(B)**2).sum(axis=1), 1)
        for x in (.12,.63,.94):
            a,c = (1+x)/(1-x), np.sqrt(2*x)/(1-x)
            link = np.sqrt(x*(j[1:]+1)*j[1:])/(1-x)
            D = np.diag((j+1)*a)+np.diag(link,1)+np.diag(link,-1)
            b = np.linalg.norm(D@u)
            target = D@u/b
            S0 = np.eye(n)
            S0[:2,:2] = np.array([[a,c],[c,-a]])/b
            close(S0@u, target)
            high = rng.uniform(-.7,1.,n)
            high[:3]=1,0,0
            for f in [three.real, u, high, two, np.ones(n),
                      high+.19*np.eye(n)[1], high-.32*np.eye(n)[2]]:
                C = D@np.diag(f)+np.diag(f)@D
                comm = S0@C-C@S0
                close(comm[0,1],6*a*c*f[1]/b)
                close(comm[0,2],np.sqrt(3)*c*c*(f[1]+f[2])/b)
                spec, basis = np.linalg.eigh(C)
                S = (basis*np.where(spec < -1e-10, -1., 1.))@basis.T
                mismatch = np.linalg.norm(S@u-target)
                if np.linalg.norm(f[1:3]) < 1e-12:
                    assert mismatch < 1e-10
                else:
                    assert mismatch > 1e-5
            if n==5:
                # Restore the reference after three distinct waiting times.
                R = np.exp(2j*np.pi*np.outer(np.arange(3),np.arange(3))/3)/np.sqrt(3)
                for k in j:
                    dyn = expm(-2j*np.pi*k*np.diag(np.arange(3))/3)
                    close((R.conj().T@dyn@R)[0,0], three[k])
    print("Stationary response and coherent three-interval test passed.")


def moving_contact():
    # Keep one and the same response at every spinor orientation.
    n, x = 7, .61
    j = np.arange(n)
    a = (1+x)/(1-x)
    link = np.sqrt(x*j[1:]*(j[1:]+1))/(1-x)
    D = np.diag((j+1)*a)+np.diag(link,1)+np.diag(link,-1)
    u = np.eye(n)[0]
    b = np.linalg.norm(D@u)
    target = D@u/b
    eye = np.eye(4)
    joint = np.kron(D, eye)
    rng = np.random.default_rng(42)
    f = rng.normal(size=(n,4,4))+1j*rng.normal(size=(n,4,4))
    high = (f+f.conj().transpose(0,2,1))/13
    high[:3]=0
    high[0] = eye
    quiet = np.diag((j%3==0).astype(float))
    both = np.kron(quiet,eye)
    # Use the eigenbasis of C. w and n are its even and odd superpositions.
    w = np.array([1.,1.])/np.sqrt(2)
    proj = np.kron(np.outer(w,w),np.eye(2))
    wrong = np.kron(quiet,proj)+np.kron(np.eye(n),eye-proj)

    def sign(F):
        eig,V = np.linalg.eigh(joint@F+F@joint)
        return (V*np.where(eig < -1e-10,-1.,1.))@V.conj().T

    def diagblocks(blocks):
        return sum(np.kron(np.diag(np.eye(n)[k]),blocks[k]) for k in j)

    def error(R,B):
        return R@np.kron(u[:,None],B)-np.kron(target[:,None],B)

    start = np.vstack([np.eye(2),np.eye(2)])/np.sqrt(2)
    A,B,C = sign(both),sign(diagblocks(high)),sign(wrong)
    close(error(C,start),0)
    for axis in (np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])):
        for angle in (.01, .31, 1.12):
            g = np.cos(angle)*np.eye(2)-1j*np.sin(angle)*axis
            Y = np.vstack([np.eye(2),g])/np.sqrt(2)
            assert np.linalg.matrix_rank(np.column_stack([start,Y]))==4
            close(error(A,Y),0)
            close(error(B,Y),0)
            diff = error(C,Y)
            close(diff.conj().T@diff, 2*(1-a/b)*np.sin(angle/2)**2*np.eye(2))
            close((A@np.kron(u[:,None],Y)).conj().T@(A@np.kron(u[:,None],start)),
                  (np.eye(2)+g.conj().T)/2)
    for k in (1,2):
        bad = high.copy()
        bad[k] = high[-1]
        assert np.linalg.norm(error(sign(diagblocks(bad)),eye))>1.e-3
    print("Moving clock, two-frame test and mixed higher lines passed.")


def scalar():
    for x in [.2, .7, .92, .994]:
        d = np.arange(1, 16001.)
        p = d*x**(d-1)*(1-x)**2
        close(p.sum(), 1)
        close(1-(p@d)**2/(p@(d*d)), 2*x/(1+4*x+x*x))
        for eta, chi in [(.2, .3), (2., .1), (.31, .31)]:
            # Trace the spin-d representation by the character recurrence.
            f = np.empty_like(d)
            f[:2] = 1, 2*np.cos(chi)
            for i in range(2, len(d)):
                f[i] = f[1]*f[i-1]-f[i-2]
            z = np.exp(-1j*eta)
            close((p/d*f) @ np.exp(-1j*d*eta),
                  (1-x)**2*z/(1-2*x*z*np.cos(chi)+x*x*z*z))
    print("Mass restoration, reference, packet residuals and scalar pole passed.")


if __name__ == "__main__":
    family()
    angular()
    spectral_test()
    moving_contact()
    for n in [3, 7, 12]:
        joint(n, .75)
    scalar()
