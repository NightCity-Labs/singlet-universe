"""Figures of chapter 12, from numbers.json (written by chapter_check.py): python3 figures.py"""
import json, math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREEN, INK, GREY = '#1f5fa8', '#c0392b', '#2e7d4f', '#222222', '#777777'
N = json.load(open(os.path.join(HERE, 'numbers.json')))
save = lambda fig, name: fig.savefig(os.path.join(HERE, name), bbox_inches='tight', pad_inches=.02)

# running couplings
sm, lr = np.array(N['sm']), np.array(N['lr']); L10 = math.log(10); R, X = N['R'] / L10, N['X'] / L10
s, u = sm[:, 0] / L10, lr[:, 0] / L10
inv = lambda g: 4 * math.pi / g**2
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw=dict(wspace=.34))
for i, col, name, pos in ((1, BLUE, '1', (5.2, 56.5)), (2, GREEN, '2', (3.6, 33.6)), (3, RED, '3', (4.2, 18.6))):
    a.plot(s, inv(sm[:, i]), color=col, lw=1.5); a.text(*pos, name, color=INK)
for i, col, name, pos in ((1, BLUE, r'$B\!-\!L$', (11.35, 55.8)), (2, GREEN, r'$L,R$', (11.9, 45.6)), (4, RED, '3', (13.3, 34.0))):
    a.plot(u, inv(lr[:, i]), color=col, lw=1.5); a.text(*pos, name, color=INK)
a.plot([X], [N['U']], 'o', color=INK, ms=3.5)
a.set(ylabel=r'$\alpha_i^{-1}$', ylim=(5, 65), yticks=(10, 20, 30, 40, 50, 60))
b.plot(s, sm[:, 4], color=RED, lw=1.5); b.plot(u, lr[:, 5], color=RED, lw=1.5); b.plot(u, lr[:, 6], color=BLUE, lw=1.5)
b.plot(np.r_[s, u], np.r_[sm[:, 2], lr[:, 2]] / math.sqrt(2), color=GREY, lw=1, ls=(0, (4, 3)), zorder=0)
b.annotate('', xy=(R, sm[-1, 4]), xytext=(R, lr[0, 6]), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.9, mutation_scale=8, shrinkA=1, shrinkB=0))
b.text(5.4, .73, r'$y_t$', color=INK); b.text(12.9, .445, r'$y_q$', color=INK); b.text(12.2, .355, r'$y_1$', color=INK); b.text(3.0, .352, r'$g_L/\sqrt{2}$', color=INK)
b.set(ylabel='Yukawa couplings', ylim=(.32, .95), yticks=(.4, .6, .8))
c.axhline(0, color='#bbbbbb', lw=.7, zorder=0); c.plot(s, sm[:, 7], color=BLUE, lw=1.5); c.plot(u, lr[:, 7], color=BLUE, lw=1.5)
c.set(ylabel=r'$\lambda_H$', ylim=(-.0085, .031), yticks=(0, .01, .02, .03))
for q, t in ((a, '(a)'), (b, '(b)'), (c, '(c)')):
    q.axvline(R, color=GREY, lw=.7, ls=':', zorder=0); q.axvline(X, color=GREY, lw=.7, ls=':', zorder=0)
    q.set(xlim=(2.3, 17.2), xticks=(4, 8, 12, 16), xlabel=r'$\log_{10}(\mu/{\rm GeV})$'); q.set_title(t, loc='left', fontsize=9, pad=3)
c.text(R - .25, .0285, r'$M_{W_R}$', color=INK, fontsize=8, ha='right'); c.text(X - .2, .0285, r'$M$', color=INK, fontsize=8, ha='right')
save(fig, 'fig_running.pdf')

# one loop, from above and from below
MZ, INV, M3 = 91.19, 128 * math.pi**2 / 27, 1.22089e19 / (4 * math.sqrt(math.pi) / 3)**7; AZ = (.6 * (1 - .2312) * 127.95, .2312 * 127.95, 1 / .118); tp = 2 * math.pi; l3 = math.log(M3 / MZ)
lR = (AZ[0] - INV - (.6 * -19 / 6 + .4 * 4) * l3 / tp) / ((4.1 - (.6 * -19 / 6 + .4 * 4)) / tp)
fig, a = plt.subplots(figsize=(3.4, 2.5)); dec = lambda l: np.log10(MZ * np.exp(l)); x, hi_, lo_ = np.linspace(0, l3, 50), np.linspace(lR, l3, 50), np.linspace(0, lR, 50)
a.plot(dec(x), INV - 7 * (l3 - x) / tp, color=RED, lw=1.3); a.plot(dec(x), INV - 19 / 6 * (l3 - x) / tp, color=GREEN, lw=1.3); a.plot(dec(hi_), INV + 4 * (l3 - hi_) / tp, color=BLUE, lw=1.3); a.plot(dec(lo_), AZ[0] - 4.1 * lo_ / tp, color=BLUE, lw=1.3)
lM = tp * (AZ[1] - AZ[2]) / (23 / 6); up_ = AZ[1] + 19 / 6 * lM / tp; lR2 = (AZ[0] - up_ - (.6 * -19 / 6 + .4 * 4) * lM / tp) / ((4.1 - (.6 * -19 / 6 + .4 * 4)) / tp); y_, h2 = np.linspace(0, lM, 50), np.linspace(lR2, lM, 50); dash = dict(lw=.9, ls=(0, (4, 2.5)))
a.plot(dec(y_), AZ[2] + 7 * y_ / tp, color=RED, **dash); a.plot(dec(y_), AZ[1] + 19 / 6 * y_ / tp, color=GREEN, **dash); a.plot(dec(h2), up_ + 4 * (lM - h2) / tp, color=BLUE, **dash)
a.plot([dec(0)] * 3, AZ, 'o', mfc='white', mec=INK, ms=4, mew=.8, zorder=5, clip_on=False)
for v, t in ((lR, r'$M_{W_R}$'), (l3, r'$M_3$')): a.axvline(dec(v), color=GREY, lw=.6, ls=':', zorder=0); a.text(dec(v) - .15, 3, t, ha='right', fontsize=8, color=INK)
a.text(5.6, 56.5, '1', color=INK); a.text(12.2, 55.4, r'$B\!-\!L$', color=INK); a.text(5.0, 34.6, '2', color=INK); a.text(6.6, 14., '3', color=INK)
a.set(xlim=(dec(0), 17.4), ylim=(0, 65), xticks=(4, 8, 12, 16), xlabel=r'$\log_{10}(\mu/{\rm GeV})$', ylabel=r'$\alpha_i^{-1}$'); save(fig, 'fig_above.pdf')

# the two masses
fig, a = plt.subplots(figsize=(3.4, 2.9))
cx, cy = N['centre']; (vx, cov), (_, vy) = N['cov']; w, v = np.linalg.eigh([[vx, cov], [cov, vy]])
a.add_patch(Ellipse((cx, cy), 2 * math.sqrt(w[1]), 2 * math.sqrt(w[0]), angle=math.degrees(math.atan2(v[1, 1], v[0, 1])), fc='#d5e0ec', ec='none', zorder=0))
line = np.array(N['line']); a.plot(line[:, 1], line[:, 2], color=GREY, lw=.9, zorder=1)
for d, x, y in line:
    if round(1000 * d) in (-20, -10, 10, 20):
        a.plot([x], [y], '|', color=GREY, ms=6, mew=.9, zorder=1); a.text(x + .25, y - .55, f'{100 * d:+.0f}%'.replace('-', '\u2212'), color=INK, fontsize=8)
(x0, y0), (x1, y1) = N['alpha']; a.plot([x0, x1], [y0, y1], color=BLUE, lw=2.4, solid_capstyle='butt', zorder=3)
a.plot([cx], [cy], 'o', color=BLUE, ms=6, mec='white', mew=.8, zorder=5)
ax_, ay_ = N['above']; a.plot([ax_], [ay_], 'o', mfc='white', mec=BLUE, mew=1.2, ms=6, zorder=5); a.text(ax_ + .3, ay_ - .1, 'from the\nPlanck mass', color=BLUE, fontsize=8, va='top', linespacing=1.1)
a.errorbar([172.60], [125.13], xerr=[.27], yerr=[.11], fmt='none', ecolor=RED, elinewidth=1.4, capsize=0, zorder=6)
lx, ly = N['leptons']; a.plot([lx], [ly], 's', mfc='white', mec=INK, ms=5, zorder=5)
a.text(lx - .2, ly, r'leptons with $y_1$', color=INK, fontsize=8, ha='right', va='center', linespacing=1.1)
a.text(171.3, 126.6, 'measured', color=RED, fontsize=8, ha='right'); a.annotate('', xy=(172.5, 125.22), xytext=(171.35, 126.55), arrowprops=dict(arrowstyle='-', color=RED, lw=.6))
a.set(xlim=(166.2, 176), ylim=(116.8, 128.4), xticks=(168, 170, 172, 174, 176), yticks=(118, 120, 122, 124, 126, 128), xlabel=r'$M_t$ (GeV)', ylabel=r'$m_H$ (GeV)')
save(fig, 'fig_plane.pdf')
