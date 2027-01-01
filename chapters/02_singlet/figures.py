"""Figures of chapter.tex: python3 figures.py"""
import math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, LIGHT = '#1f5fa8', '#c0392b', '#555555', '#a9c6e8'

# ---- the pairs, with one group
fig, a = plt.subplots(figsize=(3.4, 1.55)); N, k = 10, 3; x0 = 3
a.add_patch(FancyBboxPatch((x0 - .42, -.42), k - 1 + .84, 1.84, boxstyle='round,pad=0,rounding_size=.25', fc='#e6eef7', ec=BLUE, lw=.8, zorder=0))
for n in range(N):
    a.add_patch(Ellipse((n, .5), .46, 1.62, fc='none', ec=GREY, lw=.5, zorder=1))
    a.plot(n, 1, 'o', ms=6, color=BLUE, zorder=2); a.plot(n, 0, 'o', ms=6, color=RED, zorder=2)
a.text(-.75, 1, 'A', color=BLUE, ha='right', va='center', fontsize=10); a.text(-.75, 0, 'B', color=RED, ha='right', va='center', fontsize=10)
a.text(x0 + 1, 1.62, r'final state $f$, after $U$', ha='center', va='bottom', color=BLUE); a.text(x0 + 1, -.62, r'initial state $i$', ha='center', va='top', color=RED)
a.text(x0 + 4.75, -.62, r'other $N-k$ pairs', ha='center', va='top', color=GREY)
a.set(xlim=(-1.3, N - .4), ylim=(-1.25, 2.2)); a.axis('off')
fig.savefig(os.path.join(HERE, 'fig_pairs.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- exchange oscillation
fig, a = plt.subplots(figsize=(3.4, 1.9)); t = np.linspace(0, 4, 400); T = 1 - .75 * np.sin(math.pi * t / 2)**2
n = 25; s = np.sqrt(T * (1 - T) / n)
a.fill_between(t, T - s, np.minimum(T + s, 1), color=LIGHT, lw=0); a.plot(t, T, color=BLUE, lw=1.3)
a.set(xlim=(0, 4), ylim=(0, 1.06), xticks=(0, 1, 2, 3, 4), yticks=(0, .25, .5, .75, 1)); a.set_xlabel(r'$Jt/\pi$', labelpad=1); a.set_ylabel(r'$q_{fi}/q_i$', labelpad=2)
fig.savefig(os.path.join(HERE, 'fig_oscillation.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)
