"""Figures of chapter.tex: python3 figures.py"""
import math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#555555', '#3a8f5c'
MPL, u = 1.220890e19, 4 * math.sqrt(math.pi) / 3

# ---- (a) three patches in a space of couples, (b) the closed section with the pairs that its horizon divides
SING = '#a5abb3'
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.75), gridspec_kw=dict(wspace=.12, width_ratios=(1.25, 1)))
rng = np.random.default_rng(4)
cent = [(.62, .62), (2.02, .78), (1.28, 1.72)]; r0 = .56
lone = [(np.array((.78, .50)), BLUE), (np.array((1.84, .92)), RED)]
seg = []                                                   # couples: two A spins and two B spins, side by side, in all of space
for _ in range(60000):
    p = np.array((rng.uniform(.0, 2.65), rng.uniform(.0, 2.35))); w = rng.uniform(0, math.pi)
    u1, u2 = np.array([math.cos(w), math.sin(w)]), np.array([-math.sin(w), math.cos(w)])
    if all(np.hypot(*(p - q)) > .33 for q, _, _ in seg) and all(np.hypot(*(p - q)) > .27 for q, _ in lone):
        seg.append((p, u1, u2))
for p, u1, u2 in seg:
    for sgn, col in ((1, BLUE), (-1, RED)):
        q = np.array([p + sgn * .055 * u2 - .085 * u1, p + sgn * .055 * u2 + .085 * u1])
        a.plot(*q.T, color=SING, lw=.9, zorder=1); a.plot(*q.T, 'o', ls='', color=col, ms=1.7, mew=0, zorder=2)
for c in cent:
    a.add_patch(Circle(c, r0, fc='none', ec=GREY, lw=.8, zorder=3))
a.plot(*zip(lone[0][0], lone[1][0]), color='black', lw=.8, ls=(0, (3, 2)), zorder=4)
for p, col in lone:
    a.plot(*p, 'o', color=col, ms=5, mec='black', mew=.6, zorder=5)
a.set(xlim=(-.05, 2.7), ylim=(-.05, 2.4), aspect='equal'); a.axis('off'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
b.add_patch(Circle((0, 0), 1, fc='#f2f4f7', ec=GREY, lw=.8)); b.plot([0, 0], [-1, 1], color='black', lw=1.1)
for sgn, col in ((-1, BLUE), (1, RED)):                    # three divided pairs: the A spins on one side, the B spins on the other
    b.plot([sgn * .42] * 2, [.62, .22], color=SING, lw=1.3, zorder=1)
    b.plot([sgn * .42] * 2, [.62, .22], 'o', ls='', color=col, ms=3, mew=0, zorder=3); b.plot(sgn * .42, -.34, 'o', color=col, ms=5, mec='black', mew=.6, zorder=3)
    b.plot(sgn * 1, 0, 'x', color='black', ms=4, mew=1, zorder=4, clip_on=False)
for y_ in (.62, .22, -.34):
    b.plot([-.42, .42], [y_, y_], color='black', lw=.8, ls=(0, (3, 2)), zorder=1)
b.text(0, -1.1, 'horizon', fontsize=8, ha='center', va='top')
b.set(xlim=(-1.12, 1.12), ylim=(-1.33, 1.12), aspect='equal'); b.axis('off'); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_blocks.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- the scales
M = [MPL * u ** (1 - 2 ** k) for k in range(5)]
fig, ax = plt.subplots(figsize=(3.4, 2.2))
k = np.arange(5); y = np.log10(M)
ax.plot(k, y, '-', color='#c9ced6', lw=1, zorder=1); ax.plot(k, y, 'o', color=BLUE, ms=5.5, zorder=3)
for x, v, s, dx, dy, ha in ((0, y[0], 'Planck mass', .16, .12, 'left'), (3, y[3], 'gauge unification\n(chapter 9)', -.18, -.95, 'right'), (4, y[4], 'inflation\n(chapter 15)', -.2, -.3, 'right')):
    ax.text(x + dx, v + dy, s, fontsize=8, ha=ha, va='bottom', linespacing=1.05)
for x, s in zip(k, ('$\\pi$', '17.5', '547', '$5.3\\!\\times\\!10^5$', '$5.0\\!\\times\\!10^{11}$')):
    ax.text(x, 20.15, s, fontsize=8, ha='center')
ax.text(-.75, 20.15, '$S=$', fontsize=8, ha='left')
ax.set(xlim=(-.85, 4.7), ylim=(12.7, 20.7), xticks=k, yticks=range(13, 21, 1)); ax.tick_params(axis='x', top=False); ax.set_xlabel('level $k$', labelpad=2); ax.set_ylabel(r'$\log_{10}(M_k/{\rm GeV})$', labelpad=2)
fig.savefig(os.path.join(HERE, 'fig_scales.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- the expansion: (a) waves of the fermions against the cost of three spins, (b) rate from rest
f4 = (383 / 720) / (9 / 16); N = np.linspace(0, 4, 1200); al = np.exp(N)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.2), gridspec_kw=dict(wspace=.3))
for w in np.arange(1.5, 6.6, 1):
    e = w / al; on = e >= 1.5 - 1e-9
    a.plot(N[on], e[on], color=BLUE, lw=1.4); a.plot(N[~on], e[~on], color='#b9bec6', lw=.9)
a.plot(0, 1.5, 'o', color=BLUE, ms=3.5, zorder=4)
a.axhline(1.5, color='black', lw=1, ls=(0, (4, 2))); a.text(2.86, 1.62, 'cost of three spins', fontsize=8, ha='right', va='bottom')
a.text(.42, 5.6, 'exchanged', color=BLUE, fontsize=8, ha='left'); a.text(.02, .1, 'not exchanged', color='#6B6B6B', fontsize=8, ha='left')
a.set(xlim=(-.06, 3), ylim=(0, 7), xlabel='$e$-folds', ylabel='energy $\\times R$'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
rate = lambda f: np.sqrt(np.clip(f + (1 - f) / al ** 4 - 1 / al ** 2, 0, None))
b.plot(N, rate(1), color='#8a9099', lw=.8); b.plot(N, rate(f4), color=BLUE, lw=1.6); b.axhline(math.sqrt(f4), color='black', lw=.9, ls=(0, (4, 2)))
b.text(3.95, .87, '0.972', fontsize=8, ha='right', va='top')
b.set(xlim=(0, 4), ylim=(0, 1.12), xlabel='$e$-folds', ylabel="$HR'$", yticks=(0, .5, 1)); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_rate.pdf'), bbox_inches='tight', pad_inches=.02)
