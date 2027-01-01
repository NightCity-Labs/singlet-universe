"""The figures of chapter 5: python3 figures.py."""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'shared', 'gravity')); sys.dont_write_bytecode = True
from gravity import full_trace  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
BLUE, RED, GREY = '#1f5fa8', '#c0392b', '#777777'


def horizon():
    """(a) the horizon of the static patch, tiled by the entries of the matrix, (b) a piece of a local horizon that takes up heat"""
    fig, (l, ax) = plt.subplots(1, 2, figsize=(7, 2.2), gridspec_kw=dict(width_ratios=(1.12, 1), wspace=.04))
    n = 8; el = .32                                                       # n x n tiles of equal area, seen from the elevation el
    def S(u, p):                                                          # u = cos(polar angle)
        q = np.sqrt(np.maximum(1 - u * u, 0)); x, y, z = q * np.cos(p), q * np.sin(p), u
        return np.array([y, z * np.cos(el) - x * np.sin(el)]), x * np.cos(el) + z * np.sin(el)
    us, ps = np.linspace(-1, 1, n + 1), np.linspace(-np.pi, np.pi, n + 1) + np.pi / n
    th = np.linspace(0, 2 * np.pi, 200); l.fill(np.cos(th), np.sin(th), color='#dbe5f1', lw=0); l.plot(np.cos(th), np.sin(th), color=BLUE, lw=.8)
    for front in (False, True):
        for c, seg in [(u, 'u') for u in us[1:-1]] + [(p, 'p') for p in ps[:-1]]:
            v = np.linspace(-np.pi, np.pi, 400) if seg == 'u' else np.linspace(-1, 1, 400)
            xy, dep = S(np.full_like(v, c), v) if seg == 'u' else S(v, np.full_like(v, c))
            xy = np.where((dep > 0) == front, xy, np.nan); l.plot(*xy, color=BLUE, lw=.6 if front else .35, alpha=1 if front else .35)
    l.plot([0], [0], 'o', color='k', ms=3.2, zorder=9); l.text(0, -1.3, r'horizon, ${\cal A}=n^2{\cal A}_1$', ha='center')
    l.annotate('', (1.95, 0), (1.2, 0), arrowprops=dict(arrowstyle='<|-|>', color='k', lw=.6))
    g = np.linspace(0, 1.7, n + 1)
    for i in range(n):
        for j in range(n):
            l.add_patch(Polygon([(2.15 + g[i], -.85 + g[j]), (2.15 + g[i + 1], -.85 + g[j]), (2.15 + g[i + 1], -.85 + g[j + 1]), (2.15 + g[i], -.85 + g[j + 1])], facecolor='#dbe5f1', edgecolor=BLUE, lw=.5))
    l.text(3.0, -1.3, r'$n\times n$ matrix', ha='center')
    l.set_xlim(-1.15, 4.0); l.set_ylim(-1.45, 1.25); l.set_aspect('equal'); l.axis('off'); l.text(-1.15, 1.08, '(a)')
    lam = np.linspace(0, 1, 60)                                           # 0 at the early end, 1 at the final cross section
    half = lambda s: .92 - .92 * 2 / 7 * (1 - s)**2                       # half width, from 5 tiles to 7 of the same size
    P = lambda s, u, v: np.array([.55 + 3.6 * s + .42 * v * half(s), .95 + u * half(s) * .92 + .20 * v * half(s)])
    for s0, k in ((0, 5), (1, 7)):
        g = np.linspace(-1, 1, k + 1)
        for i in range(k):
            for j in range(k):
                q = [P(s0, g[i], g[j]), P(s0, g[i + 1], g[j]), P(s0, g[i + 1], g[j + 1]), P(s0, g[i], g[j + 1])]
                old = k == 5 or (0 < i < 6 and 0 < j < 6)
                ax.add_patch(Polygon(q, facecolor='#dbe5f1' if old else '#eeb4ac', edgecolor=BLUE if old else RED, lw=.5, zorder=3 if old else 3.5))
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        c = np.array([P(s, u, v) for s in lam]); hidden = (u, v) == (-1, 1)
        ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=.9, ls=':' if hidden else '-', zorder=2 if hidden else 4)
    ax.annotate('', P(.98, 0, 0) + [1.0, 0], P(.98, 0, 0) + [.44, 0], arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=.9), zorder=5)
    ax.text(5.22, .95, r'$k^\mu$', color=BLUE, va='center')
    for x0 in (1.75, 2.35, 2.95):                                         # heat
        y = np.linspace(2.65, 1.05, 200); w = .05 * np.sin(2 * np.pi * (2.65 - y) / .28) * (y > 1.2)
        ax.plot(x0 + w, y, color=RED, lw=1, zorder=6); ax.annotate('', (x0, .92), (x0, 1.12), arrowprops=dict(arrowstyle='-|>', color=RED, lw=1), zorder=6)
    ax.text(3.2, 2.5, r'heat $\delta Q$', color=RED, va='center')
    ax.annotate('', (4.15, -.42), (.55, -.42), arrowprops=dict(arrowstyle='-|>', color='k', lw=.6))
    ax.text(2.35, -.60, r'$v$', ha='center', va='top'); ax.text(.55, -.55, r'$-v_0$', ha='center', va='top'); ax.text(4.15, -.55, r'$0$', ha='center', va='top')
    ax.set_xlim(-.35, 5.6); ax.set_ylim(-1.0, 2.75); ax.set_aspect('equal'); ax.axis('off'); ax.text(-.35, 2.5, '(b)')
    fig.savefig(os.path.join(HERE, 'fig_horizon.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)


def cutoff():
    """heat traces of the vector multiplets on the four-sphere"""
    fig, ax = plt.subplots(figsize=(3.4, 2.4)); t = np.logspace(-2.5, 1, 90)
    for m, col, ls, lab, at in (('N=1 vector', GREY, '--', r'$\mathcal{N}=1$', (.31, -4.6)), ('N=2 vector', BLUE, '-.', r'$\mathcal{N}=2$', (.055, -4.6)), ('N=4 vector', RED, '-', r'$\mathcal{N}=4$', (.012, -.72))):
        ax.semilogx(t, [full_trace(m, x) for x in t], color=col, ls=ls, lw=1.4); ax.text(*at, lab, color=col, ha='left')
    ax.plot([t[0]], [-1], 'o', color=RED, ms=4, clip_on=False, zorder=5)
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(-5.5, .2); ax.set_xlabel(r'$\tau/\ell^2$'); ax.set_ylabel(r'$K(\tau)$')
    fig.savefig(os.path.join(HERE, 'fig_cutoff.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)


def ball(F, r):
    """mean square of the total of a density with the correlation F(s) in a ball of radius r, per unit of area"""
    x, w = np.polynomial.legendre.leggauss(40)
    a = min(2 * r, 30.); edges = np.concatenate([np.linspace(0, a, 41), np.linspace(a, 2 * r, 41)[1:] if 2 * r > a else []]); tot = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        z = lo + (hi - lo) * (x + 1) / 2; tot += (hi - lo) / 2 * (w * 4 * np.pi * z**2 * F(z) * np.pi / 12 * (4 * r + z) * (2 * r - z)**2).sum()
    return tot / (4 * np.pi * r**2)


def singlets():
    """(a) the A spin of a region shifts it against the exterior, (b) its mean square for a ball, and that of the spin which a field carries at its points"""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.45), gridspec_kw=dict(width_ratios=(1.05, 1), wspace=.2))
    th = np.linspace(0, 2 * np.pi, 300); d = .13; a.fill(np.cos(th) + d, np.sin(th), color='#dbe5f1', lw=0, zorder=0); a.plot(np.cos(th), np.sin(th), color='k', lw=.9, zorder=3)
    h = .2
    for iy in range(-6, 7):
        for ix in range(-10, 11):
            x, y = h * (ix + .5 * (iy % 2)), h * iy * .92
            if abs(x) > 1.9 or abs(y) > 1.3: continue
            q = np.hypot(x, y); inside = q < 1; edge = abs(q - 1) < .11; xx = x + d * inside
            a.plot([xx], [y], 'o', ms=2.6, mew=0, color=RED if edge else ('#7f9cc0' if inside else '#9a9a9a'), zorder=4 if edge else 2)
    a.annotate('', (.42, 0), (-.30, 0), arrowprops=dict(arrowstyle='-|>', color='k', lw=1.1), zorder=6); a.text(.06, .08, r'$\mathbf{J}_C$', ha='center', va='bottom', zorder=6, bbox=dict(fc='#dbe5f1', ec='none', pad=1))
    a.set_xlim(-1.95, 1.95); a.set_ylim(-1.36, 1.36); a.set_aspect('equal'); a.axis('off'); a.text(-1.95, 1.2, '(a)', bbox=dict(fc='w', ec='none', pad=1), zorder=6)
    X = lambda z: 1 + z * z
    A = lambda z: -.5 * (X(z)**-4. + 4 * X(z)**-5. - 8 * X(z)**-6.); S = lambda z: (3 - z * z) / X(z)**4
    r = np.logspace(-.7, 1.3, 90); yA = np.array([ball(A, x) for x in r]) * 40 / np.pi; k = ball(A, 1.) * 40 / np.pi / ball(S, 1.); yS = np.array([ball(S, x) for x in r]) * k
    b.axhline(1, color='k', lw=.5, ls=':'); b.semilogx(r, yA, color=BLUE, lw=1.5); m = yS < 2.3; b.semilogx(r[m], yS[m], color=GREY, lw=1.2, ls='--')
    b.set_xlim(r[0], r[-1]); b.set_ylim(0, 2.3); b.set_xlabel(r'$r/\varepsilon$'); b.set_ylabel(r'$n^2{\cal A}_1/{\cal A}$')
    b.text(7.5, .82, r'$A$ spin', color=BLUE, fontsize=8, ha='center', va='top'); b.text(1.2, 1.6, 'spin carried\nby the field', color=GREY, fontsize=8, ha='right', va='center'); b.text(.012, .92, '(b)', transform=b.transAxes)
    fig.savefig(os.path.join(HERE, 'fig_singlets.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)


if __name__ == '__main__':
    horizon(); cutoff(); singlets()
