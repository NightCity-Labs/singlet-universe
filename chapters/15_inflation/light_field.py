"""The light Higgs field h during inflation (Sec. V D of chapter 15). First as a field that fluctuates freely: the four components in independent horizon regions,
from the time at which 0.05/Mpc leaves the horizon or earlier to the end of inflation, with the quartic coupling of chapter 12 at the scale of the field.
Then with the unpaired spins that it needs: h^2 = n R3 for n replaced spins per volume, and one unpaired spin in each volume 2 pi^2 R4^3 of the metric g.
The field is one of matter, so that all lengths and rates are those of the metric lam^2 g: with x = ln lam, dN' = (1 + dx/dN) dN and H' = H (1 + dx/dN)/lam,

    d h_a/dN' = -[lambda_H(h) h^2 + 12 xi H'^2] h_a/3H'^2 + (H'/2 pi) noise

Run: python3 light_field.py (about 40 s). Units: GeV. A region whose field reaches M, where lambda_H = 0, is kept there.
"""
import math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True
sys.path[:0] = [os.path.join(HERE, '..', '..', 'shared', 'inflation'), os.path.join(HERE, '..', '..', 'shared', 'couplings')]
import inflation as I
import missing_states as MS

MU = 2.9638e13
o = MS.full(full=True); LR, LM = o['p'][0], o['p'][1]; M = math.exp(LM)
grid = np.linspace(math.log(1e9), LM, 4000); table = np.array([(o['sm'] if t < LR else o['lr'])(t)[6] for t in grid])
model = I.Model('radii', math.log(.0095)); 

def rate(n):
    """n e-folds before the end: Hubble rate in the metric of matter in GeV, and dN'/dN"""
    H, e, _, x = model.at(model.end - n); k = 1 + math.sqrt(e / 3); return H * MU * k / math.exp(x), k


RHO, MPL = 4 * math.sqrt(math.pi) / 3, 1.220890e19
M3, M4 = MPL / RHO**7, MPL / RHO**15                                # 1/R_3 and 1/R_4 in GeV (chapter 8)
NU = M4**3 / (2 * math.pi**2)                                       # density of the unpaired spins of level 4, constant in the metric g


def spins(n):
    """n e-folds before the end: lambda, unpaired spins in the patch, largest value of h in GeV, spins that the noise of one e-fold in four components would need"""
    H, _, _, x = model.at(model.end - n); lam, H = math.exp(x), H * MU; V = 4 * math.pi / 3 / H**3
    return lam, NU * V, math.sqrt(NU / M3) * lam**-1.5, 4 * (rate(n)[0] / 2 / math.pi)**2 * M3 * V * lam**3


def run(folds, xi=0., shift=0., regions=40000, step=.02, seed=1, spread=False):
    """median of the field, and the fractions of the regions beyond 1e15 GeV and at M, at the end of inflation"""
    rng = np.random.default_rng(seed); x = np.zeros((regions, 4)); size = lambda: np.sqrt((x * x).sum(1))
    for i in range(int(round(folds / step))):
        H, k = rate(folds - (i + .5) * step); d = step * k; f = size(); lam = np.where(f < M, np.interp(np.log(np.maximum(f, 1e9)), grid, table) + shift, 0)
        x += -x * np.clip((lam * f * f + 12 * xi * H * H) / (3 * H * H) * d, -1, 1)[:, None] + H / (2 * math.pi) * math.sqrt(d) * rng.normal(size=x.shape)
        x *= np.minimum(1, M / np.maximum(size(), 1))[:, None]
    f = size(); return (np.median(f), math.sqrt((x * x).mean()), f.max()) if spread else (np.median(f), np.mean(f > 1e15), np.mean(f > .99 * M))


if __name__ == '__main__':
    print(f'H/2 pi at the exit {rate(51.9)[0] / 2 / math.pi:.2e}, lambda_H < 0 above {math.exp(np.interp(0, -table[:3000], grid[:3000])):.1e}, {table[-1]:.4f} at {M:.1e}, regions e^{3 * 51.9:.0f}')
    for name, k in (('51.9 e-folds', dict(folds=51.9)), ('lambda_H + 0.001', dict(folds=51.9, shift=.001)), ('lambda_H - 0.001', dict(folds=51.9, shift=-.001)), ('100 e-folds', dict(folds=100, regions=10000)),
                    ('300 e-folds', dict(folds=300, regions=2000, step=.04)), ('xi = 1/6', dict(folds=51.9, xi=1 / 6, regions=10000))):
        a = run(**k); print(f'{name:18} median {a[0]:.1e}, beyond 1e15 GeV {a[1]:.5f}, at M {a[2]:.4f}', flush=True)
    print(f'all unpaired spins replaced at lambda = 1: {math.sqrt(NU / M3):.2e} GeV; those of level 3 are diluted to the density of level 4 after {math.log(M3 / M4):.1f} e-folds')
    for n in (51.9, 20, 5, 1, 0): print('%5.1f e-folds before the end: lambda %.3f, %.2f spins in the patch, h at most %.2e GeV, spins needed for the noise of one e-fold %.0f' % ((n,) + spins(n)))
    H = model.at(model.end - 51.9)[0] * MU; pairs = 4 * math.pi / 3 * (MPL / H)**2; print(f'free pairs in the patch {pairs:.1e}, their fluctuation {math.sqrt(pairs):.1e}')
    a, b = spins(51.9), spins(0); assert abs(a[1] - .267) < .0005 and abs(a[2] / 2.1e13 - 1) < .02 and round(a[3]) == 22 and round(b[1]) == 7 and abs(b[2] / 3.5e11 - 1) < .01 and abs(b[3] / 2400 - 1) < .02
