"""Figures of chapter.tex: python3 figures.py"""
import math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#555555', '#3a8f5c'

# ---- the sites and the matrix
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.95), gridspec_kw=dict(wspace=.12, width_ratios=(1, 1.02)))
def site(x, y, nA, nB, name, q):
    a.add_patch(FancyBboxPatch((x - .62, y - .42), 1.24, .84, boxstyle='round,pad=0.02,rounding_size=.14', fc='#f2f4f7', ec=GREY, lw=.7))
    for row, n, c in ((.18, nA, BLUE), (-.18, nB, RED)):
        a.plot([x - .4, x - .05], [y + row] * 2, color='#a5abb3', lw=1.3, zorder=1); a.plot([x - .4, x - .05], [y + row] * 2, 'o', ls='', color=c, ms=2.8, zorder=2)
        if n == 3: a.plot(x + .36, y + row, 'o', color=c, ms=5, mec='black', mew=.6, zorder=3)
        else: a.plot(x + .36, y + row, 'o', mfc='white', mec=c, ms=5, mew=.8, zorder=3)
    a.text(x, y + (.52 if name == 'full' else -.52), f'{name}, $q={q}$', ha='center', va='bottom' if name == 'full' else 'top', fontsize=8)
site(0, 0, 3, 3, 'full', '0'); site(-.85, -1.75, 3, 2, '$L$', '+1'); site(.85, -1.75, 2, 3, '$R$', '-1')
ar = dict(arrowstyle='<->', lw=.8, shrinkA=0, shrinkB=0, mutation_scale=7)
a.annotate('', (-.3, -.48), (-.78, -1.28), arrowprops=dict(color=RED, **ar)); a.annotate('', (.3, -.48), (.78, -1.28), arrowprops=dict(color=BLUE, **ar))
a.text(-.72, -.8, '$B$', color=RED, fontsize=8, ha='right', va='center'); a.text(.72, -.8, '$A$', color=BLUE, fontsize=8, ha='left', va='center')
a.set(xlim=(-1.62, 1.55), ylim=(-2.7, .95), aspect='equal'); a.axis('off'); a.set_title('(a)', loc='left', fontsize=9, pad=1)
V, F, S = '#cfe0f3', '#f6d9b8', '#cfe8d5'
cells = [(0, 0, 4, 4, V, 'V'), (4, 4, 2, 2, V, 'V'), (6, 6, 2, 2, V, 'V'), (0, 4, 4, 2, F, r'$\Psi_i$'), (4, 0, 2, 4, '#fbeedd', r'$\bar\Psi_i$'), (6, 0, 2, 4, F, r'$\Psi^c_i$'), (0, 6, 4, 2, '#fbeedd', r'$\bar\Psi^c_i$'),
         (4, 6, 2, 2, S, r'$\Xi_i$'), (6, 4, 2, 2, '#e9f5ec', r'$\Xi_i^\dagger$')]                    # row, column, height, width
for r, c, h, w_, col, t in cells:
    b.add_patch(Rectangle((c, 8 - r - h), w_, h, fc=col, ec='#8a9099', lw=.5)); b.text(c + w_ / 2, 8 - r - h / 2, t, ha='center', va='center', fontsize=8.5)
for x, t in ((2, 'full'), (5, '$L$'), (7, '$R$')):
    b.text(x, 8.2, t, ha='center', va='bottom', fontsize=8); b.text(-.2, 8 - x, t, ha='right', va='center', fontsize=8, rotation=90 if t == 'full' else 0)
b.text(4, 9.25, 'before', ha='center', va='bottom', fontsize=8, color=GREY); b.text(-1.35, 4, 'after', ha='center', va='center', rotation=90, fontsize=8, color=GREY)
b.set(xlim=(-1.8, 8.1), ylim=(-.1, 10.1), aspect='equal'); b.axis('off'); b.set_title('(b)', loc='left', fontsize=9, pad=1)
fig.savefig(os.path.join(HERE, 'fig_sites.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)
