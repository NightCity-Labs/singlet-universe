"""Figures of chapter.tex: python3 figures.py"""
import math
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Ellipse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#555555', '#3a8f5c'
SEQ = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cfe0f3', '#7fa9d6', '#1f5fa8', '#0b2747'])

# ---- pairs, and the overlap with u' = 1 for three cutoffs
fig, ax = plt.subplots(1, 4, figsize=(7, 1.95), gridspec_kw=dict(width_ratios=(.72, 1, 1, 1), wspace=.22))
a = ax[0]
ys = (.80, .62, .44, .26)
for y in ys:
    a.plot([.27, .73], [y, y], color=GREY, lw=.8, zorder=1)
    a.plot([.27], [y], 'o', color=BLUE, ms=5.5, zorder=2); a.plot([.73], [y], 'o', color=RED, ms=5.5, zorder=2)
for x in (.27, .73):
    a.add_patch(Ellipse((x, .53), .24, .78, fc='none', ec=GREY, lw=.6, ls=(0, (3, 2))))
a.text(.5, .85, r'$u$', ha='center', va='center', fontsize=10); a.text(.27, 1.0, r'$A$', ha='center', va='center', fontsize=10); a.text(.73, 1.0, r'$B$', ha='center', va='center', fontsize=10)
a.text(.5, .02, r'$N=0,1,2,\dots$', ha='center', va='center', fontsize=9)
a.set(xlim=(0, 1), ylim=(-.05, 1.08)); a.axis('off'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
chi, eta = np.meshgrid(np.linspace(-np.pi, np.pi, 501), np.linspace(-np.pi, np.pi, 501))
for k, (eps, t) in enumerate(((1., '(b)'), (.3, '(c)'), (.05, '(d)'))):
    a = ax[k + 1]; q = math.exp(-eps)
    F = 1 / np.abs((1 - q * np.exp(1j * (eta + chi))) * (1 - q * np.exp(1j * (eta - chi))))
    im = a.imshow(F, origin='lower', extent=(-np.pi, np.pi) * 2, cmap=SEQ, norm=LogNorm(.25, 40), aspect='equal', interpolation='bilinear', rasterized=True)
    a.plot([0, np.pi, 0, -np.pi, 0], [np.pi, 0, -np.pi, 0, np.pi], color='black', lw=.7, ls=(0, (4, 3)))
    a.set(xticks=(-np.pi, 0, np.pi), yticks=(-np.pi, 0, np.pi)); a.set_xticklabels([r'$-\pi$', '0', r'$\pi$']); a.set_yticklabels([r'$-\pi$', '0', r'$\pi$'] if k == 0 else [])
    a.set_xlabel(r'$\chi$', labelpad=-2); a.set_title(rf'{t}  $\varepsilon={eps:g}$', loc='left', fontsize=9, pad=3)
    if k == 0:
        a.set_ylabel(r'$\eta$', labelpad=0)
cax = fig.add_axes([ax[3].get_position().x1 + .012, ax[3].get_position().y0 + .02, .009, ax[3].get_position().height - .04])
cb = fig.colorbar(im, cax=cax, ticks=(.3, 1, 3, 10, 30)); cb.ax.set_yticklabels(['0.3', '1', '3', '10', '30']); cb.ax.minorticks_off(); cb.outline.set_linewidth(.5); cb.ax.tick_params(direction='out', right=True, length=2)
cb.set_label(r"$|\langle u'|u\rangle|$", labelpad=2)
fig.savefig(os.path.join(HERE, 'fig_overlap.pdf'), bbox_inches='tight', pad_inches=.02, dpi=400); plt.close(fig)

# ---- numbers of spins
fig, a = plt.subplots(figsize=(3.3, 3.0))
M = 6
for E in range(2, 2 * M + 1, 2):                                   # lines of constant energy
    a.plot([-.45, E + .45], [E + .45, -.45], color='#aaaaaa', lw=.6, zorder=0)
style = {0: (BLUE, 'o'), 1: (GREEN, 's'), 2: (RED, '^')}
for na in range(M + 1):
    for nb in range(M + 1):
        d = abs(na - nb)
        c, m = style.get(d, (None, 'o'))
        a.plot([na], [nb], m, ms=5.5 if d <= 2 else 3.5, mfc=c or 'white', mec=c or '#777777', mew=.8, zorder=3)
for d, (c, m), t in ((0, style[0], r'scalar, $\lambda=0$'), (1, style[1], r'Weyl, $\lambda=\pm\frac{1}{2}$'), (2, style[2], r'Maxwell, $\lambda=\pm1$')):
    a.plot([], [], m, color=c, ms=5.5, label=t)
a.plot([], [], 'o', mfc='white', mec='#777777', ms=3.5, label=r'$|\lambda|\geq\frac{3}{2}$')
a.legend(loc='upper center', bbox_to_anchor=(.5, 1.23), ncol=2, frameon=False, fontsize=8, handletextpad=.2, columnspacing=1.2, labelspacing=.3)
for s in range(2, 2 * M - 1, 2):                                   # energies on the falling lines
    a.text(s / 2 + .5, s / 2 - .5, f'${s // 2 + 1}$', fontsize=7.5, color='#333333', ha='center', va='center', bbox=dict(fc='white', ec='none', pad=.8), zorder=2)
a.set(xlim=(-.5, M + .5), ylim=(-.5, M + .5), aspect='equal', xticks=range(M + 1), yticks=range(M + 1), xlabel=r'number of spins $N_A$', ylabel=r'number of spins $N_B$')
fig.savefig(os.path.join(HERE, 'fig_numbers.pdf'), bbox_inches='tight', pad_inches=.02)
