"""Figure of chapter.tex: python3 figures.py"""
import math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, LIGHT = '#1f5fa8', '#c0392b', '#555555', '#a9c6e8'
fig, (a, b) = plt.subplots(1, 2, figsize=(3.3, 1.8), gridspec_kw=dict(wspace=.36, width_ratios=(1.2, 1)))
t = np.linspace(0, 2, 300); f = 1 - .75 * np.sin(math.pi * t / 2)**2; a.plot(t, f, color=BLUE, lw=1.3)
u = np.linspace(1, 2, 150); a.plot(u, .25 + .375 * np.sin(math.pi * (u - 1) / 2)**2, color=RED, lw=1.3, ls='--'); a.plot([1], [.25], 'o', color=RED, ms=3.5)
a.text(1.02, .10, 'record', color=RED, fontsize=8, ha='center'); a.set(xlim=(0, 2), ylim=(0, 1.06), xticks=(0, 1, 2), yticks=(0, .25, .625, 1), yticklabels=('0', r'$\frac{1}{4}$', r'$\frac{5}{8}$', '1')); a.set_xlabel(r'$Jt/\pi$', labelpad=1); a.set_ylabel('singlet fraction', labelpad=1); a.set_title('(a)', loc='left', fontsize=9, pad=3)
x = np.arange(3); b.bar(x, [.9, .5, .5], .4, color=LIGHT); b.plot([-.45, 2.45], [.8, .8], color=BLUE, lw=1.1); b.plot([-.45, 2.45], [.2, .2], color=RED, lw=1.1)
b.text(2.6, .8, r'$|\psi_1|^2$', color=BLUE, fontsize=8, ha='left', va='center'); b.text(2.6, .2, r'$|\psi_2|^2$', color=RED, fontsize=8, ha='left', va='center')
b.set(xlim=(-.5, 2.5), ylim=(0, 1.06), xticks=x, yticks=(0, .5, 1)); b.set_xlabel('clock reading', labelpad=1); b.set_title('(b)', loc='left', fontsize=9, pad=3); b.tick_params(axis='x', length=0)
fig.savefig(os.path.join(HERE, 'fig_measurement.pdf'), bbox_inches='tight', pad_inches=.02)

# regions of Theorem 5, and the disagreement of Theorem 6 as a function of the distance to the boundary
from matplotlib.patches import Ellipse
from regions_check import cube, kappa, limit
from direction_check import entropies
GREEN = '#2e7d4f'
fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.85), gridspec_kw=dict(wspace=.42, width_ratios=(1, 1.25)))
for w, h, c in ((2.9, 3.5, '#eeeeee'), (1.9, 2.3, '#d6e4f3'), (.85, 1.05, LIGHT)): a.add_patch(Ellipse((0, 0), w, h, facecolor=c, edgecolor=GREY, lw=.7))
a.text(0, 0, r'$C_0$', ha='center', va='center'); a.text(0, .82, r'$C_1$', ha='center', va='center'); a.text(0, 1.43, r'$C_2$', ha='center', va='center')
a.annotate(r'$C$', (.62, -.88), (.78, -2.02), ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=.6, color=GREY)); a.annotate(r"$C'$", (-.7, -1.52), (-.85, -2.02), ha='center', va='center', arrowprops=dict(arrowstyle='-', lw=.6, color=GREY))
a.set(xlim=(-1.5, 1.5), ylim=(-2.2, 1.8), aspect='equal'); a.axis('off'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
for d, c, m in ((1, BLUE, 'o'), (2, RED, 's'), (3, GREEN, '^')):
    L = np.array([2, 4, 8, 16, 32]); D = np.array([1 - cube(d, x, 1.) / 2 for x in L]); b.plot(L, D, m, color=c, ms=3.2); x = np.array([2, 40]); b.plot(x, D[-1] * (x / 32.)**-d, '-', color=c, lw=.8)
    M = np.array([2, 4, 6, 8]); E = np.array([1 - cube(d, x, .9) / limit(d, .9) for x in M]); keep = E > 1e-9; M, E = M[keep], E[keep]; b.plot(M, E, m, color=c, ms=3.2, mfc='white', mew=.8); x = np.linspace(2, 12, 50); b.plot(x, E[-1] * np.exp(-2 * kappa(d, .9) * (x - M[-1])), '--', color=c, lw=.8)
    b.text(44, D[-1], rf'$d={d}$', color=c, fontsize=8, ha='left', va='center')
b.set(xscale='log', yscale='log', xlim=(1.7, 38), ylim=(2e-8, .5), xticks=(2, 5, 10, 20), xticklabels=('2', '5', '10', '20'), yticks=(1e-6, 1e-4, 1e-2)); b.minorticks_off(); b.set_xlabel(r'$L$', labelpad=1); b.set_ylabel('relative disagreement', labelpad=1); b.set_title('(b)', loc='left', fontsize=9, pad=3)
b.text(1.95, 6e-8, r'$\lambda=0.9$', fontsize=8, ha='left'); b.text(17, .11, r'$\lambda=1$', fontsize=8, ha='center')
fig.savefig(os.path.join(HERE, 'fig_regions.pdf'), bbox_inches='tight', pad_inches=.02)

# direction of time
fig, a = plt.subplots(figsize=(3.3, 1.7)); n = 8; f, g = (entropies(n, range(n), .6, s).sum(1) for s in (5, 11)); h, k = (entropies(2, [0, 1] * (n // 2), .6, s).sum(1) for s in (5, 11)); x = np.arange(-n, n + 1)
a.plot(x, np.concatenate([g[:0:-1], f]), '-o', color=BLUE, ms=3.2, lw=1); a.plot(x, np.concatenate([k[:0:-1], h]), '-o', color=RED, ms=3.2, lw=1, mfc='white', mew=.8); a.plot([0, 0], [-.4, 6.3], color=GREY, lw=.6, ls=':')
a.text(4.4, 4.75, 'new blocks', color=BLUE, fontsize=8, ha='right'); a.text(7.9, 1.75, 'two blocks', color=RED, fontsize=8, ha='right'); a.text(0, 6.45, 'outcome', color=GREY, fontsize=8, ha='center', va='bottom')
a.set(xlim=(-8.4, 8.4), ylim=(-.4, 6.3), xticks=range(-8, 9, 4), yticks=(0, 2, 4, 6)); a.set_xlabel('steps from the outcome', labelpad=1); a.set_ylabel(r'$\Sigma$', labelpad=2)
fig.savefig(os.path.join(HERE, 'fig_direction.pdf'), bbox_inches='tight', pad_inches=.02)

# a record written by spins that are weakly correlated with the system
from record_check import model, numbers
fig, (a, b) = plt.subplots(1, 2, figsize=(3.35, 1.75), gridspec_kw=dict(wspace=.42)); w = .02; x = np.linspace(-math.pi / 2, math.pi / 2, 61)
for L, c, s in ((1, GREY, ':'), (3, RED, '--'), (6, BLUE, '-')):
    U = model(L, w)[2]; v = np.array([numbers(U(y / w), L + 2) for y in x]); a.plot(x, v[:, 1], s, color=c, lw=1.2); b.plot(x, v[:, 2] - v[30, 2], s, color=c, lw=1.2)
for z, y, t, c in ((-1.42, .62, '1', GREY), (-1.42, .27, '3', RED), (-.62, .14, '6', BLUE)): a.text(z, y, t, color=c, fontsize=8, ha='center', va='bottom')
for q in (a, b): q.set(xlim=(-math.pi / 2, math.pi / 2), xticks=(-math.pi / 3, 0, math.pi / 3), xticklabels=(r'$-\frac{\pi}{3}$', '0', r'$\frac{\pi}{3}$')); q.set_xlabel(r'$wt$', labelpad=1)
a.set(ylim=(0, 1.06), yticks=(0, .5, 1)); a.set_title('(a) coherence', loc='left', fontsize=9, pad=3); b.set(ylim=(-.05, 1.45), yticks=(0, .5, 1)); b.set_title(r'(b) $\Sigma(t)-\Sigma(0)$', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_writing.pdf'), bbox_inches='tight', pad_inches=.02)
