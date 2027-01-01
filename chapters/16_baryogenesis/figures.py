"""The figure of chapter 16: python3 figures.py. (a) rates of the heavy neutrinos and the expansion against the temperature, (b) the excess of matter against the decay rate of the inflaton."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matter as m

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#777777', '#2e7d4f'
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw=dict(wspace=.27))

d = m.amount(full=True); x = d['x']; M = m.MU0; T = M / x
a.plot(x, d['W'] * M, color=BLUE, lw=1.4); a.text(6.0, 2.6e7, r'$\Gamma_W$', color=BLUE)
for g, t in zip(d['widths'][1:], (r'$\Gamma_2$', r'$\Gamma_3$')): a.axhline(g * M, color=GREEN, lw=1.2); a.text(17.2, g * M * 1.25, t, color=GREEN, ha='right')
for y, t, X in ((m.YTAU, r'$\tau$', 5.3), (m.YMU, r'$\mu$', 5.3)): q = m.LEPTON_RATE * y * y * T; a.plot(x, q, color=GREY, lw=1.1, ls='--'); a.text(X, np.interp(X, x, q) * 1.45, t, color=GREY)
H = np.array([m.expansion(t) for t in T]); a.plot(x, H, color=RED, lw=1.4); a.text(5.0, 1.9e2, r'$H$', color=RED)
tot = d['families'].sum(1); k = np.argmax(tot); lo, hi = np.interp([.1 * tot[-1], .9 * tot[-1]], tot[:k], x[:k]); a.axvspan(lo, hi, color='black', alpha=.08, lw=0)
a.set_yscale('log'); a.set_xlim(4.5, 18); a.set_xticks([5, 10, 15]); a.set_ylim(2, 2e8); a.set_xlabel(r'$M_N/T$'); a.set_ylabel('rate (GeV)'); a.set_title('(a)', loc='left', fontsize=9, pad=3)

G = np.linspace(20, 62, 22); h, l = (np.array([m.amount(g, **k) for g in G]) for k in ({}, dict(line='l')))
b.fill_between(G, h, l, color=BLUE, alpha=.18, lw=0); b.plot(G, h, color=BLUE, lw=1.4); b.plot(G, l, color=BLUE, lw=.7)
b.axhline(1, color=RED, lw=1); b.text(20.8, 1.04, 'measured', color=RED, fontsize=8)
b.plot([m.GAMMA] * 2, [m.amount(), m.amount(line='l')], color='black', lw=2.2, solid_capstyle='butt'); b.annotate('30 GeV', (m.GAMMA + .3, .69), (35.5, .34), fontsize=8, ha='center', arrowprops=dict(arrowstyle='-', lw=.6))
b.set_xlim(20, 62); b.set_ylim(0, 2.0); b.set_yticks([0, .5, 1, 1.5, 2]); b.set_xlabel(r'$\Gamma_\varphi$ (GeV)'); b.set_ylabel('matter / measured'); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_matter.pdf'), bbox_inches='tight', pad_inches=.02)
