"""Figures of chapter 14: python3 figures.py"""
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Wedge

import running as R

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#555555', '#3a8f5c'

# ---- the sphere of the family doublet
fig = plt.figure(figsize=(2.9, 2.75)); a = fig.add_axes([0, 0, 1, 1]); a.set_aspect('equal'); a.axis('off')
az, el = math.radians(20), math.radians(20)
def flat(v):
    x, y, z = v; h = -math.sin(az) * x + math.cos(az) * y; d = math.cos(az) * x + math.sin(az) * y
    return h, math.cos(el) * z - math.sin(el) * d, math.sin(el) * z + math.cos(el) * d            # right, up, toward the reader
circle = np.linspace(0, 2 * math.pi, 361); a.plot(np.cos(circle), np.sin(circle), color=GREY, lw=.8)
def path(pts, **k):
    q = np.array([flat(p) for p in pts]); front = q[:, 2] >= 0
    for s, ls, al in ((front, k.get('ls', '-'), 1.), (~front, ':', .75)):
        x, y = np.where(s, q[:, 0], np.nan), np.where(s, q[:, 1], np.nan); a.plot(x, y, color=k['color'], lw=k.get('lw', 1.), ls=ls, alpha=al, zorder=k.get('z', 2))
path([(math.cos(t), math.sin(t), 0) for t in circle], color='#999999', lw=.7)
path([(0, 0, z) for z in np.linspace(-1, 1, 3)], color='#bbbbbb', lw=.6)
def state(j, k, sign=-1):
    P = [np.eye(3)[[1, 0, 2]], np.eye(3)[[0, 2, 1]], np.eye(3)[[2, 1, 0]]]; Rj = (P[(j + 1) % 3] - P[(j + 2) % 3]) / math.sqrt(3); pl = np.eye(3) - R.proj(R.s); U = (np.eye(3) - 1j * k * P[j]) / math.sqrt(2)
    N = U @ (pl + sign * Rj) @ U.conj().T / 2; n = np.trace(N).real; return np.array([np.trace(N @ X).real / n for X in (R1, P1, G)])
P1 = R.proj(R.o) - R.proj(R.c); R1 = R.proj(R.o, R.c) + R.proj(R.c, R.o); G = R.proj(R.plus) - R.proj(R.minus)
for j, col in enumerate((RED, BLUE, GREEN)):
    path([state(j, k) for k in np.linspace(0, 1, 80)], color=col, lw=1.1, z=3); path([state(j, k) for k in np.linspace(0, -1 / 3, 40)], color=col, lw=1.8, z=4)
    p0, p1 = flat(state(j, 0)), flat(state(j, -1 / 3)); a.plot(*p0[:2], 'o', mfc='white', mec=col, ms=5, zorder=6); a.plot(*p1[:2], 'o', color=col, ms=5.5, zorder=6)
    out = 1.0; a.annotate(rf'${j + 1}$', p0[:2], xytext=[(6, -3), (8, 2), (-13, 4)][j], textcoords='offset points', fontsize=9)
top, bot = flat((0, 0, 1)), flat((0, 0, -1)); a.plot(*top[:2], 's', color='black', ms=5.5, zorder=7); a.plot(*bot[:2], 'x', color='black', ms=5, zorder=5)
a.text(top[0] + .08, top[1] + .13, r'$|e_+\rangle=\mu$', fontsize=9, ha='left', va='bottom'); a.text(bot[0] + .08, bot[1] - .12, r'$|e_-\rangle=\tau$', fontsize=9, ha='left', va='top')
a.set(xlim=(-1.2, 1.2), ylim=(-1.18, 1.2)); fig.savefig(os.path.join(HERE, 'fig_sphere.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- results
o = R.returned()
rows = [('y_b', r'$y_b$', 1.630e-2, .009e-2, 0), ('y_c', r'$y_c$', 3.56e-3, .06e-3, 0), ('y_s', r'$y_s$', 3.06e-4, .04e-4, 0), ('y_d', r'$y_d$', 1.54e-5, .02e-5, 0), ('y_u', r'$y_u$', 7.04e-6, .15e-6, 0),
        ('bs', r'$m_b/m_s$', 54.07, .12, 1), ('cs', r'$m_c/m_s$', 11.73, .03, 1), ('sl', r'$2m_s/(m_u{+}m_d)$', 27.22, .08, 1), ('ud', r'$m_u/m_d$', .453, .013, 1), ('Vus', r'$|V_{us}|$', .2252, .0007, 2), ('Vcb', r'$|V_{cb}|$', .0419, .0007, 2),
        ('Vub', r'$|V_{ub}|$', .00376, .00009, 2), ('gamma', r'$\gamma$', 66.4, 2.8, 3), ('sin2b', r'$\sin2\beta$', .710, .011, 3), ('alpha', r'$\alpha$', 84.1, 3.7, 3), ('double', r'$y_\mu y_d/y_sy_e$', 10.58, .11, 4)]
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3.1), gridspec_kw=dict(width_ratios=(1, 1.2), wspace=.17)); y = 0; ticks, names = [], []; last = 0
a.axvspan(-1, 1, color='#e4e4e4', lw=0); a.axvline(0, color='#999999', lw=.7)
for k, n, m, e, g in rows:
    y -= 1 + .5 * (g != last); last = g; a.plot([(o[k] - m) / e], [y], 'o', color=BLUE, ms=4); ticks.append(y); names.append(n)
a.set(yticks=ticks, xlim=(-3.2, 3.2), ylim=(y - .8, -.2), xlabel='(calculated $-$ measured) / uncertainty', xticks=(-3, -2, -1, 0, 1, 2, 3)); a.set_yticklabels(names, fontsize=8); a.tick_params(axis='y', length=0); a.set_title('(a)', loc='left', fontsize=9, pad=3)
gm, bt = math.radians(o['gamma']), math.radians(o['beta']); side = math.sin(bt) / math.sin(math.pi - gm - bt); ap = (side * math.cos(gm), side * math.sin(gm)); print('apex', ap)
bl, bh = (math.degrees(math.asin(v)) / 2 for v in (.699, .721))


def arc(al):                                                    # circle through (0,0) and (1,0) on which the angle is al
    t = np.linspace(.0005, .9995, 900); c0 = .5 / math.tan(math.radians(al)); r = math.hypot(.5, c0); return t, c0 + np.sqrt(np.maximum(r * r - (t - .5)**2, 0))


def draw(x, small=False):
    x.add_patch(Wedge((0, 0), 3, 66.4 - 2.8, 66.4 + 2.7, color=GREEN, alpha=.17, lw=0)); x.add_patch(Wedge((1, 0), 3, 180 - bh, 180 - bl, color=RED, alpha=.17, lw=0))
    t, lo = arc(84.1 + 3.7); _, hi = arc(84.1 - 3.0); x.fill_between(t, lo, hi, color=BLUE, alpha=.17, lw=0); t, m_ = arc(90); x.plot(t, m_, color=GREY, lw=.8, ls=':')
    x.plot([0, ap[0], 1], [0, ap[1], 0], color='black', lw=.8, zorder=5); x.plot(.2, .4, 's', mfc='white', mec='black', ms=5 + small, zorder=6); x.plot(*ap, '+', color='black', ms=6 + 3 * small, mew=1.3, zorder=8)
    x.add_patch(Ellipse((.1576, .3556), 2 * .0092, 2 * .0070, fc='none', ec=RED, lw=1.2, zorder=7))


draw(b); b.set_aspect('equal', anchor='S'); b.set(xlim=(-.06, 1.06), ylim=(0, .98), xlabel=r'$\bar\rho$', xticks=(0, .2, .4, .6, .8, 1), yticks=(0, .2, .4, .6, .8)); b.set_ylabel(r'$\bar\eta$', labelpad=1); b.set_title('(b)', loc='left', fontsize=9, pad=3)
b.text(.055, .035, r'$\gamma$', fontsize=9); b.text(.83, .025, r'$\beta$', fontsize=9); b.text(.79, .455, r'$\alpha$', fontsize=9)
z = b.inset_axes([.50, .60, .47, .37]); draw(z, True); z.set(xlim=(.125, .245), ylim=(.325, .415), xticks=(.15, .2), yticks=(.35, .4)); z.tick_params(labelsize=7); b.indicate_inset_zoom(z, edgecolor='#777777', lw=.6)
fig.savefig(os.path.join(HERE, 'fig_results.pdf'), bbox_inches='tight', pad_inches=.02)
