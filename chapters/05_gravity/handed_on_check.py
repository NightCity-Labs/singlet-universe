"""Couples that a ball loses when an exchange starts at its centre: with one walk of the exchange about -9/(4r), with the direction handed on to a second walk about -9r/4, in units of the spacing.
On a periodic lattice with a finite number of steps, so that it falls behind at large r."""
import numpy as np
n=96; k=2*np.pi*np.fft.fftfreq(n); K=np.meshgrid(k,k,k,indexing='ij'); p=sum(np.cos(a) for a in K)/3
H=400; G=np.where(abs(1-p)<1e-12,H,(1-p**H)/np.where(abs(1-p)<1e-12,1,1-p))
x=np.fft.fftfreq(n)*n; X=np.meshgrid(x,x,x,indexing='ij')
ax=[0,1,2]
def lost(l,r):
    tot=0
    for i in ax:
        for j in ax:
            if j<=i: continue
            D=np.fft.ifftn((np.cos(K[i])-np.cos(K[j]))/6*G**l).real
            # square centred at x with sides 1 along i,j: corners; bonds along i change to bonds along j. c = (cut j bonds)-(cut i bonds)
            c=np.zeros_like(D); ins={}
            for a in (-.5,.5):
                for b in (-.5,.5):
                    Y=[X[q]+(a if q==i else b if q==j else 0) for q in ax]; ins[a,b]=(sum(y*y for y in Y)<r*r).astype(int)
            old=abs(ins[-.5,-.5]-ins[.5,-.5])+abs(ins[-.5,.5]-ins[.5,.5]); new=abs(ins[-.5,-.5]-ins[-.5,.5])+abs(ins[.5,-.5]-ins[.5,.5])
            tot+=(D*(new-old)).sum()
    return tot
for l in (1,2): print('walks',l,[(r,round(lost(l,r+.25),3)) for r in (3,5,7,9,11)],'expected -2.25/r or -2.25 r:',[round(-2.25/(r+.25) if l==1 else -2.25*(r+.25),2) for r in (3,5,7,9,11)])
