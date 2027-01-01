"""The figure of chapter 17: python3 figures.py. (a) density of a Majorana fermion from the decay of the inflaton against its mass, (b) number of odd spins in a section of level 5."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import dark as d

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42})
BLUE, RED, GREY = '#1f5fa8', '#c0392b', '#6b6b6b'
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw=dict(wspace=.3))

M = np.unique(np.r_[np.geomspace(1e5, .49 * d.MU, 200), .5 * d.MU * (1 - np.geomspace(1e-9, .02, 80))]); a.plot(M, [d.omega(x) for x in M], color=BLUE, lw=1.4)
a.axhline(.12, color=RED, lw=1); a.text(1.4e5, .2, 'measured', color=RED, fontsize=8)
a.plot([d.MODD], [d.omega()], 'o', color='black', ms=4.5); a.annotate(r'odd spin', (d.MODD * 1.25, d.omega() * .8), (1.1e8, 3e-3), fontsize=9, arrowprops=dict(arrowstyle='-', lw=.6))
a.axvline(d.MU / 2, color='black', lw=.8, ls=':'); a.text(d.MU / 2 * .55, 2e-6, r'$\mu/2$', ha='right')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(1e5, 1e14); a.set_ylim(1e-8, 1e18); a.set_yticks([1e-6, 1, 1e6, 1e12, 1e18]); a.set_xticks([1e5, 1e7, 1e9, 1e11, 1e13]); a.minorticks_off()
a.set_xlabel('mass (GeV)'); a.set_ylabel(r'$\Omega h^2$ from the decay'); a.set_title('(a)', loc='left', fontsize=9, pad=3)

H, n = d.per_section(); k = (H < d.INV[5]) & (H > 1); b.plot(H[k], n[k], color=BLUE, lw=1.4); k = H >= d.INV[5]; b.plot(H[k], n[k], color=BLUE, lw=1.1, ls='--')
b.axhline(1, color='black', lw=.8, ls=':'); b.text(4e4, 1.7, 'one per section', fontsize=8); b.axvline(d.INV[5], color=GREY, lw=.8); b.text(d.INV[5] * .6, 2.5e-9, r'$H=1/R_5$', color=GREY)
b.plot([d.GAMMA], [np.interp(-np.log(d.GAMMA), -np.log(H), n)], 'o', color='black', ms=4.5); b.text(d.GAMMA * .7, 1.2e-7, r'$H=\Gamma_\varphi$')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(1e9, 1); b.set_ylim(1e-9, 1e2); b.set_xticks([1e8, 1e6, 1e4, 1e2, 1]); b.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2]); b.minorticks_off()
b.set_xlabel('expansion rate $H$ (GeV)'); b.set_ylabel('odd spins per section'); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_dark.pdf'), bbox_inches='tight', pad_inches=.02)
