"""Pairs taken out of the supply of the one state lower the number of divided couples at a cut, by 3(1 - L/N)^2 for each pair in the region, however large N is.
Relative to the area this goes as 1/N, so that a calculation that takes the supply as unlimited, or the vacuum of the fields as fixed, does not contain it."""
# reading of the divided couples 4<J_C^2> of L pairs among N in the one state, by exact diagonalization, and when k pairs of the region are taken out of the supply
import numpy as np
s=[np.array([[0,1],[1,0]])/2,np.array([[0,-1j],[1j,0]])/2,np.diag([.5,-.5])]
def B(N,L):
    if L==0: return 0.
    S=[[np.kron(np.kron(np.eye(2**i),a),np.eye(2**(N-1-i))) for a in s] for i in range(N)]
    J=lambda I: sum(sum(S[i][a] for i in I)@sum(S[i][a] for i in I) for a in range(3)).real
    w,v=np.linalg.eigh(J(range(N))); V=v[:,w<1e-8]; return 4*np.trace(V.T@J(range(L))@V)/V.shape[1]
f=lambda N,L: 3*L*(N-L)/(N-1)
for N,L in ((8,4),(8,3),(10,4)): print(N,L,'exact %.6f formula %.6f | two pairs taken out: change %.6f'%(B(N,L),f(N,L),B(N-2,L-2)-B(N,L)))
for N in (1e3,1e6,1e12):
    for share in (.5,.01):
        L=N*share; print('N=%.0e share %.2f: change per pair %.6f, -3(1-share)^2 = %.6f, relative to the area %.1e'%(N,share,(f(N-2,L-2)-f(N,L))/2,-3*(1-share)**2,abs(f(N-2,L-2)-f(N,L))/f(N,L)/2))
