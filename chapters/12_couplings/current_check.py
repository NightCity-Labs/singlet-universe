"""A single dispersive form factor realizing both moments.

Existence at two-point order only. This does not give a gauge completion
of three-point functions or calculate a two-loop light-gauge threshold.
Run python3 chapters/12_couplings/current_check.py.
"""
from cmath import sqrt as croot
from math import log, isclose
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.optimize import root
import matching_check as model

v = 4/3
D = log(v*v) + 1.5

def close(got, expected):
    if not isclose(got, expected, rel_tol=2e-10, abs_tol=2e-11):
        raise AssertionError((got, expected))

def generators():
    # Q-alike entries of an 8 by 8 matrix form the image of P. A generator
    # i->j acts on the matrix units by commutation. Check all 64 kernels.
    labels = model.D.QG
    mask = np.equal.outer(labels, labels).astype(float).flatten()
    counts = {}
    for i in range(8):
        for j in range(8):
            t = np.zeros((8, 8))
            t[i,j] = 1/np.sqrt(2)
            ad = np.kron(t, np.eye(8)) - np.kron(np.eye(8), t.T)
            comm = ad * (mask[None,:] - mask[:,None])
            expected = 0 if labels[i]==labels[j] else labels.count(labels[i])+labels.count(labels[j])
            close(np.sum(comm**2), expected)
            counts[expected] = counts.get(expected, 0) + 1
    assert counts == {0:24, 6:32, 4:8}
    # With tr(T_a T_b)=delta_ab/2 the lepton projector picks
    # a different kinetic term from the trace over four sites.
    for name in ('B','3'):
        t=model.D.GEN[name][:4]
        close(2*t@t,1.)
        close(2*t[3]**2,.75 if name=='B' else 0.)
    print('Generator counts by mixed weight', counts)


def case(cq):
    flat=model.c0
    # y=v^2/s, y_ell=v^2/a_ell^2. The undressed line moment is
    # P(a_ell)-y_ell. The unknown enhancement |F|²=1+A y+B y²
    # contributes P_k=y_ell^k/k - y_ell^(k+1)/(k+1) for k=1,2.
    edges = [(6,(v/2.5)**2),(2,(v/4)**2)]
    def conditions(k):
        vector=2/(k*(k+1)*(k+2))
        lines=sum(n*(y**k/k-y**(k+1)/(k+1)) for n,y in edges)
        return [vector,lines]
    lhs=np.array([conditions(1),conditions(2)]).T
    rhs=[D,flat+434/225-cq]
    A,B=np.linalg.solve(lhs,rhs)
    assert B>0 and 1-A*A/(4*B)>0
    assert abs(A/3+B/12-D)<1e-12
    def moments(x):
        p,q=x
        return [4*(p*(1+p)-2*q)-A,16*q*(1+p+q)-B]
    solution=root(moments,[.5,1.],tol=1e-12)
    p,q=solution.x
    assert np.max(np.abs(solution.fun))<1e-10
    assert np.all(np.abs(np.roots([q,-(p+2*q),1+p+q]))>1)
    def F(t):
        h=croot(1-t/v**2)
        w=(h-1)/(h+1)
        return w*(1+p*(1-w)+q*(1-w)**2)
    close(abs(F(0)),0.)
    def weight(y):return abs(F(v**2/y))**2
    for y in np.linspace(.001,1,100):
        close(weight(y),1+A*y+B*y*y)
    # The same function on each of the two cuts, checked by quadrature.
    mixed = flat-sum(n*quad(lambda y: ((1-y)*weight(y)-1)/y,0,m)[0] for n,m in edges)
    close(mixed,cq)
    def pol(u):
        band=quad(lambda y: ((1-y)**2*weight(y)-1)/(y*(1+y*u/v**2)),0,1)[0]
        return band-log((v**2+u)/(1+u))
    close(pol(0.),0.)
    # For u>=0 the kernel s/(s+u) is between 0 and 1, so a lower bound
    # follows by dropping the positive B term and bounding each negative term.
    bound=1-18*model.eps*(D+max(0.,-A)/3)
    assert bound>0
    for u in [.01,.1,1,10,20,100]:
        assert 1+18*model.eps*pol(u)>=bound
    printed=('-3.86834','40.37771') if cq==flat else ('-4.76564','43.96692','0.574425','1.047900')
    calculated=(f'{A:.5f}',f'{B:.5f}',f'{p:.6f}',f'{q:.6f}')
    assert calculated[:len(printed)]==printed
    chapter=Path(__file__).with_name('chapter.tex').read_text(encoding='utf8')
    assert all(t in chapter for t in printed)
    print(f'c_q={cq:.8f} A={A:.8f} B={B:.8f} p={p:.9f} q={q:.9f} K/u>={bound:.6f}')
if __name__=='__main__':
    generators()
    case(model.c0)
    case(model.agree())
