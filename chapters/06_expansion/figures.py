"""Figures of chapter.tex: python3 figures.py"""
import math
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import checks as C

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#555555', '#3a8f5c'

# ---- twelve orbitals at three fillings
fig, a = plt.subplots(figsize=(3.4, 1.35)); a.set(xlim=(-.35, 9.72), ylim=(-.72, 3.05)); a.axis('off')
fill = {r'\frac{1}{6}': [0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1], r'\frac{1}{2}': [0, 1, 2, 1, 1, 0, 2, 1, 1, 2, 0, 1], r'\frac{11}{12}': [2, 2, 2, 1, 2, 2, 2, 2, 2, 1, 2, 2]}
for col, (l, occ) in enumerate(fill.items()):
    assert sum(occ) == {0: 4, 1: 12, 2: 22}[col]
    for i, o in enumerate(occ):
        x = col * 3.6 + (i % 4) * .72; y = 2.7 - (i // 4) * 1.1
        for c, dy in ((BLUE, .22), (RED, -.22)): a.plot([x - .25, x + .25], [y + dy] * 2, color='#999999', lw=.7, zorder=1)
        if o == 1:
            a.plot([x, x], [y + .22, y - .22], color='black', lw=.9, zorder=2); a.plot(x, y + .22, 'o', color=BLUE, ms=2.6, zorder=3); a.plot(x, y - .22, 'o', color=RED, ms=2.6, zorder=3)
        if o == 2:
            for c, dy in ((BLUE, .22), (RED, -.22)): a.plot([x - .17, x + .17], [y + dy] * 2, color='black', lw=1., zorder=2); a.plot([x - .17, x + .17], [y + dy] * 2, 'o', color=c, ms=2.6, zorder=3)
    a.text(col * 3.6 + 1.08, -.42, rf'$\lambda={l}$', ha='center', va='center', fontsize=9)
fig.savefig(os.path.join(HERE, 'fig_state.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- the entries of a sphere: area against volume
fig, b = plt.subplots(figsize=(3.3, 2.35)); r = np.linspace(0, 2.35, 200)
b.fill_between(r, 0, r**2, color=GREY, alpha=.10, lw=0); b.plot(r, r**2, color=GREY, lw=1.8)
for l, c, ls in ((0, GREEN, '-'), (.5, 'black', '--')):
    b.plot(r, (1 - l) * r**3, color=c, lw=1.4, ls=ls); h = 1 / (1 - l); b.plot([h], [h * h], 'o', color=c, ms=5, zorder=5)
b.text(1.42, 3.7, r'$\lambda=0$', fontsize=9, ha='right'); b.text(1.66, 1.38, r'$\lambda=\frac{1}{2}$', fontsize=9, ha='left'); b.text(.70, 1.02, r'area$/G$', fontsize=9, ha='right')
b.annotate('horizon', (1, 1), (.42, 2.25), fontsize=8, ha='center', arrowprops=dict(arrowstyle='-', lw=.5, shrinkB=4)); b.annotate('horizon', (2, 4), (1.62, 4.62), fontsize=8, ha='center', arrowprops=dict(arrowstyle='-', lw=.5, shrinkB=4))
b.set(xlim=(0, 2.35), ylim=(0, 4.95), xlabel=r'radius of the sphere $\mu r$', ylabel=r'number of entries $/\,n_\mu^2$', xticks=(0, 1, 2), yticks=(0, 1, 2, 3, 4))
fig.savefig(os.path.join(HERE, 'fig_horizon.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- the solution
s = C.solve(); te = s.t_events[0][0]; Ne = s.sol(te)[2]; T = np.linspace(0, te + 9, 6000); Y = s.sol(T); L = np.exp(Y[0]); H = np.sqrt(Y[1]**2 + (1 - L)**2); n = Y[2] - Ne
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.3), gridspec_kw=dict(wspace=.24))
q = n <= 0; a.plot(n[q], L[q], color=BLUE, lw=1.5); a.plot(n[q], H[q], color=RED, lw=1.5, ls='--'); a.plot([-52], [np.interp(-52, n, L)], 'o', color=BLUE, ms=4.5)
a.set(xlim=(-80, 0), ylim=(0, 1.04), xlabel=r'$e$-folds before the end of inflation', xticks=(-80, -60, -40, -20, 0), yticks=(0, .25, .5, .75, 1)); a.set_xticklabels(['80', '60', '40', '20', '0'])
a.text(-40, .84, r'$H/\mu$', fontsize=9, ha='center'); a.text(-24, .19, r'$\lambda$', fontsize=9, ha='center'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
t = T - te; b.axhline(1, color='#aaaaaa', lw=.6); b.plot(t, L, color=BLUE, lw=1.5); b.plot(t, H, color=RED, lw=1.5, ls='--'); b.axvline(0, color='#aaaaaa', lw=.6)
b.set(xlim=(-6, 9), ylim=(0, 1.2), xlabel=r'time $\mu t$ from the end of inflation', xticks=(-6, -3, 0, 3, 6, 9), yticks=(0, .25, .5, .75, 1)); b.set_title('(b)', loc='left', fontsize=9, pad=3)
b.text(-4.6, .72, r'$H/\mu$', fontsize=9, ha='center'); b.text(-4.3, .28, r'$\lambda$', fontsize=9, ha='center')
fig.savefig(os.path.join(HERE, 'fig_solution.pdf'), bbox_inches='tight', pad_inches=.02)
