"""States of rest if the number of condensed spins is changed (chapter 18, no vacuum just below ours)."""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'shared', 'couplings'))
import missing_states as MS, quartic_at_mu0 as Q
tR = math.log(MS.MR11); r0 = MS.from_above(); b, a = r0['lr'](tR), r0['sm'](tR); zq, zt = 2*b[4]**2/b[2]**2, 2*a[3]**2/b[2]**2; dep = math.e**2/2
U = lambda s, y: float(Q.vectors(np.array(s), y) + Q.quarks(np.array(s), y, zq, zt, y*max(s, 1 - s), 1.5)) + dep
S = np.r_[.001, .005, .01, np.arange(.02, .581, .02)]; Y = np.geomspace(.02*math.e, 300, 500); T = np.array([[U(s, y) for y in Y] for s in S])      # share of the second species, beyond one half; number of condensed spins
rest = [(i, j) for i in range(1, len(S) - 1) for j in range(1, len(Y) - 1) if T[i, j] < 0 and T[i, j] == T[i-1:i+2, j-1:j+2].min()]
near = T[:, Y < 1.3*math.e].min(); print(f'lowest energy up to 1.3 times as many spins {near:+.5f}, states of rest below ours: {len(rest)}, lowest energy at all {T.min():.0f} at the edge of the numbers {Y[T.min(0).argmin()] == Y[-1]}')
good = near > 0 and not rest and Y[T.min(0).argmin()] == Y[-1]; print('all hold' if good else 'something fails'); raise SystemExit(not good)
