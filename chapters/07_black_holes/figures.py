"""The figures of chapter 7: python3 figures.py. Those of black_holes/figures.py with the range of the singlets for both species."""
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'shared', 'black_holes')); sys.dont_write_bytecode = True

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN, PALE = '#1f5fa8', '#c0392b', '#777777', '#3a8f5c', '#dbe5f1'


def evaporation(beta=1.5906):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.75), gridspec_kw=dict(width_ratios=(1, 1.2), wspace=.2))
    # conformal diagram, schematic: event horizon x = y from the center to the last point (2.4, 2.4) of the evaporation
    x = np.linspace(0, 2.4, 60); end = 2.1 + .3 * (x / 2.4)**2
    a.fill_between(x, x, end, color=PALE, lw=0); a.fill_between(x, end, 3.15, color='#e4f0e6', lw=0)
    a.plot([0, 0], [-1.5, 2.1], color='k', lw=.8); a.plot([0, 0], [2.1, 3.15], color='k', lw=.8, ls=(0, (1, 2))); a.plot([2.4, 2.4], [2.4, 3.15], color='k', lw=.8, ls=(0, (1, 2)))
    a.plot(x, end, color=RED, lw=1.5); [a.plot([0, 2.4], [q, q], color=GREEN, lw=.9) for q in (3.15, 3.22)]
    a.plot([0, 2.4], [0, 2.4], color='k', lw=.9, ls='--')
    y = np.linspace(-1.5, 2.11, 60); a.plot(.95 - .62 * ((y + 1.5) / 3.6)**1.6, y, color=GREY, lw=.9)
    a.plot([2.4, 2.65], [2.4, 2.4], color='k', lw=.5, ls=':'); a.plot([2.65, 2.65], [2.4, 3.05], color='k', lw=.8)
    a.plot([2.65, 4.85, 2.5], [3.05, .85, -1.5], color='k', lw=.8)
    for x0, d in ((.95, .34), (1.3, .22), (1.65, .10)):                   # quanta outside and their partners inside, on both sides of the horizon
        q = (5.7 - 2 * x0) / 2; a.annotate('', (x0 + d + q - .02, x0 - d + q - .02), (x0 + d, x0 - d), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=.8, mutation_scale=7, shrinkA=0, shrinkB=0))
        xe = x0 - d; ye = x0 + d; k = np.linspace(0, 1.5, 400); hit = k[np.argmax(ye + k > 2.1 + .3 * ((xe + k) / 2.4)**2)]
        a.annotate('', (xe + hit, ye + hit), (xe, ye), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=.8, mutation_scale=7, shrinkA=0, shrinkB=0))
    for t, p, c, rot in ((r'$r=r_{\rm e}$', (.42, 2.20), RED, 0), ('de Sitter', (.66, 2.68), GREEN, 0), ('interior', (.10, 1.02), 'k', 90), ('horizon', (.42, .12), 'k', 45), ('radiation', (2.72, 1.62), BLUE, 0), ('star', (.98, -1.2), GREY, 0)):
        a.text(*p, t, color=c, fontsize=8, rotation=rot)
    a.text(3.95, 1.95, r'$\mathscr{I}^+$'); a.text(4.92, .78, r'$i^0$')
    a.set_xlim(-.1, 5.25); a.set_ylim(-1.55, 3.3); a.set_aspect('equal'); a.axis('off'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
    t = np.linspace(0, 1, 800); S = (1 - t)**(2 / 3); R = beta * (1 - S); tc = 1 - (beta / (1 + beta))**1.5
    b.plot(t, S, color='k', lw=1.1); b.plot(t, R, color=BLUE, lw=1.6); b.plot(t[t > tc], S[t > tc] - .035, color=GREY, lw=1.3, ls='--', zorder=1)
    b.plot([tc], [(1 - tc)**(2 / 3)], 'o', color=BLUE, ms=4)
    b.text(.55, 1.12, 'radiation', color=BLUE); b.text(.13, .97, r'$S_{\rm H}={\cal A}/4G$'); b.text(.52, .40, 'unitary', color=GREY)
    b.set(xlim=(0, 1), ylim=(0, 1.7), xlabel=r'$t/t_{\rm L}$', ylabel=r'entropy$\,/S_0$', xticks=(0, .25, .5, .75, 1), xticklabels=('0', '0.25', '0.5', '0.75', '1')); b.set_title('(b)', loc='left', fontsize=9, pad=3)
    fig.savefig(os.path.join(HERE, 'fig_evaporation.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)


def interior(rs=1e3):
    """radius of the spheres and size of the causal patch for r_s = 1000/mu (how_an_interior_ends.py), 1/mu = 1"""
    from how_an_interior_ends import Sequence, free, interior as fall, join, kick, patch
    r1 = Sequence(1, 'late').build(np.geomspace(1.2, 20, 60)).latest(rs, 'c') * 1.013; y = rs / r1 - 1; rs2 = r1 * (1 + 1 / (9 * y)); r0 = 60.
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.5), sharex=True, gridspec_kw=dict(height_ratios=(1.25, 1), hspace=.17))
    te = 2 / 3 * r1**1.5 / math.sqrt(rs); s = np.linspace(1e-4, te, 200); a.plot(te - s, (1.5 * s * math.sqrt(rs))**(2 / 3), color=GREY, lw=.9, ls='--')
    before, first = fall(r0, -math.sqrt(rs / r0 - 1), r1), -1 / (3 * math.sqrt(y))
    for r2 in (1.4, 1., .72):                                              # possible radii of the last turn
        second = fall(r1, first, r2); vp, hx, _, _ = kick(r2, -math.sqrt(rs2 / r2 - 1)); new = free(r2, vp, hx, 1); p = join(join(before, second), new); t = np.append(0, np.cumsum(p[0])); i1, i2 = len(before[0]), len(before[0]) + len(second[0]); t = t - t[i1]
        a.plot(t[:i2 + 1], p[1][:i2 + 1], color='k', lw=1.2); a.plot(t[i2:], p[1][i2:], color=GREEN, lw=1.5 if r2 == 1. else .8); a.plot([t[i2]], [r2], 'o', color=RED, ms=3.5 if r2 == 1. else 2.2, zorder=5)
        if r2 == 1.: q, u, j1, j2 = p, t, i1, i2
    a.plot([0], [r1], 'o', color='k', ms=3.5, zorder=5); a.set_yscale('log'); a.set(xlim=(-3, 7), ylim=(.4, 60), yticks=(1, 10), yticklabels=('1', '10')); a.set_ylabel(r'$\mu\,r$', labelpad=1); a.set_title('(a)', loc='left', fontsize=9, pad=3)
    a.text(-2.7, .75, 'Schwarzschild\ninterior', color='k', fontsize=8); a.text(.35, 3.6, 'coupled pairs join', color='k', fontsize=8); a.text(4.1, .47, 'free pairs join', color=GREEN, fontsize=8)
    n = np.searchsorted(u, 7.1); k = np.unique(np.concatenate([np.arange(np.searchsorted(u, -3.1), n, 6), [j1, j2]])); v = np.array([patch(tuple(x[j:] for x in q))[0] for j in k])
    m = k <= j2; b.plot(u[k][m], v[m], color='k', lw=1.2); b.plot(u[k][k >= j2], v[k >= j2], color=GREEN, lw=1.5); b.axhline(1, color=RED, lw=.8, ls=':'); b.plot([u[j2]], v[k == j2], 'o', color=RED, ms=3.5, zorder=5)
    b.set(ylim=(0, 5), xlabel=r'$\mu\,t^\prime$', yticks=(0, 1, 2, 3, 4, 5)); b.set_ylabel(r'$3\mu V/{\cal A}$', labelpad=4); b.set_title('(b)', loc='left', fontsize=9, pad=3); b.text(-2.7, .3, 'smaller than a frame', color=RED, fontsize=8)
    fig.savefig(os.path.join(HERE, 'fig_interior.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig); print('smallest 3V/A in the figure', v.min())


if __name__ == '__main__':
    evaporation(); interior()
