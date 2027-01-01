"""Figures of chapter 20: python3 figures.py. The numbers are those of results.py, and for the tests those of the references in the chapter."""
import math, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
sys.dont_write_bytecode = True
from results import R, BY, MASSES

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREEN, INK, GREY = '#1f5fa8', '#c0392b', '#2e7d4f', '#222222', '#777777'
save = lambda fig, name: (fig.savefig(os.path.join(HERE, name), bbox_inches='tight', pad_inches=.02), plt.close(fig))

# ---- the masses
fig, a = plt.subplots(figsize=(3.4, 3.1))
for i, (n, c, m, inp) in enumerate(MASSES):
    y = math.log10(c * 1e9); a.plot([i - .36, i + .36], [y, y], color=BLUE if not inp else GREY, lw=1.6, solid_capstyle='butt', zorder=2)
    a.plot([i], [math.log10(m * 1e9)], 'o', mfc='white', mec=INK, ms=4.2, mew=.8, zorder=3); a.text(i, y + (.55 if n not in ('H', 'W') else .55), f'${n}$', ha='center', va='bottom', fontsize=9, color=INK)
a.set(xlim=(-.8, len(MASSES) - .2), ylim=(-3.2, 13), yticks=range(-3, 13, 3), xticks=[], ylabel='mass (eV)'); a.set_yticklabels([rf'$10^{{{k}}}$' if k else '1' for k in range(-3, 13, 3)])
save(fig, 'fig_masses.pdf')

# ---- all differences
NAMES = {'couplings': 'gauge couplings', 'bosons': r'$W$, Higgs boson, top quark', 'leptons': 'charged leptons', 'neutrinos': 'neutrinos', 'quark masses': 'quark masses', 'quark mixing': 'quark mixing', 'inflation': 'inflation', 'gauge couplings': 'unification of the forces'}
fig, ax = plt.subplots(1, 2, figsize=(7, 4.0), gridspec_kw=dict(wspace=.42))
for a, groups in zip(ax, (('couplings', 'bosons', 'leptons', 'neutrinos'), ('quark masses', 'quark mixing', 'inflation', 'gauge couplings'))):
    a.axvspan(-1, 1, color='#e4e4e4', lw=0, zorder=0); a.axvline(0, color='#999999', lw=.7, zorder=1); y, ticks, names = 0, [], []
    for g in groups:
        y -= 1.05; a.text(-4.85, y, NAMES[g], fontsize=8, style='italic', color=GREY, va='center')
        for r in (q for q in R if q['group'] == g):
            y -= 1; ticks.append(y); names.append(r['label']); solid = r['independent']
            a.plot([r['pull']], [y], 'o', color=BLUE, mfc=BLUE if solid else 'white', ms=4.4, mew=.9, zorder=4)
            if r['key'] == 's12': a.plot([(r['calc'] - .3036) / .0064], [y], '|', color=INK, ms=6, mew=1, zorder=5)
    a.set(yticks=ticks, xlim=(-5, 5), ylim=(y - .8, -.3), xticks=(-4, -2, 0, 2, 4), xlabel='(calculated $-$ measured) / error'); a.set_yticklabels(names, fontsize=8.5); a.tick_params(axis='y', length=0)
save(fig, 'fig_differences.pdf')

# ---- the tests
fig, ax = plt.subplots(1, 4, figsize=(7.1, 2.35), gridspec_kw=dict(wspace=.5, width_ratios=(1.05, 1, 1.15, .8))); a, b, c, d = ax
rr = np.linspace(1e-5, .045, 300); a.axvspan(.9607, .9691, color='#dfe6ee', lw=0, zorder=0); a.plot(1 - np.sqrt(rr / 12) - rr / 4, rr, color=BLUE, lw=.8, alpha=.8); a.axhline(.036, color=GREY, lw=.8, ls=(0, (4, 3)))
a.errorbar([BY["ns"]["calc"]], [.0128], yerr=[.0012], color=BLUE, fmt='o', ms=4, elinewidth=1.2, capsize=2); a.errorbar([.9626], [.0040], yerr=[.0012], color=RED, fmt='o', ms=4, elinewidth=1.2, capsize=2)
a.set(xlim=(.953, .976), ylim=(0, .041), xticks=(.96, .97), yticks=(0, .01, .02, .03, .04), xlabel=r'$n_s$'); a.set_ylabel(r'$r$', labelpad=1); a.text(.9755, .0352, 'limit', color=GREY, fontsize=7.5, ha='right', va='top'); a.text(.9653, .0142, 'ch. 15', color=BLUE, fontsize=7.5); a.text(.9637, .0036, 'Starobinsky', color=RED, fontsize=7.5)
b.axhline(BY["s12"]["calc"], color=BLUE, lw=1.4)
fit = BY['s12']
for x, m, lo, hi in ((0, fit['meas'], fit['down'], fit['up']),
                     (1, .3036, .0064, .0064), (2, .3036, .005*.3036, .005*.3036)):
    b.errorbar([x], [m], yerr=[[lo], [hi]], color=INK if x < 2 else GREY, fmt='o',
               mfc=INK if x < 2 else 'white', ms=4, elinewidth=1.1, capsize=2)
b.set(xlim=(-.6, 2.6), ylim=(.292, .324), xticks=(0, 1, 2), yticks=(.30, .31, .32)); b.set_xticklabels(['fit', 'JUNO', 'JUNO\n6 yr'], fontsize=7.5); b.set_ylabel(r'$\sin^2\theta_{12}$', labelpad=1); b.text(-.45, .3190, 'ch. 13', color=BLUE, fontsize=7.5)
c.axhline(3.8, color=BLUE, lw=1.4); c.text(-.45, 3.45, 'ch. 13', color=BLUE, fontsize=7.5, va='top')
for x, lo, hi in ((0, 28, 122), (1, 9, 21), (2, 4.7, 20.3)): c.add_patch(Rectangle((x - .17, lo), .34, hi - lo, fc=INK if x < 1 else 'white', ec=INK if x < 1 else GREY, lw=1, zorder=4))
c.set(yscale='log', xlim=(-.6, 2.6), ylim=(2, 200), xticks=(0, 1, 2), yticks=(3, 10, 30, 100)); c.set_yticklabels(['3', '10', '30', '100']); c.minorticks_off(); c.set_xticklabels(['now', 'LEGEND', 'nEXO'], fontsize=7); c.set_ylabel(r'$m_{\beta\beta}$ (meV)', labelpad=0)
d.axhline(BY["alpha"]["calc"], color=BLUE, lw=1.4)
for x, m, up, dn in ((0, 84.1, 3.7, 3.0), (1, 84.1, .6, .6)): d.errorbar([x], [m], yerr=[[dn], [up]], color=INK if x < 1 else GREY, mfc=INK if x < 1 else 'white', fmt='o', ms=4, elinewidth=1.1, capsize=2)
d.set(xlim=(-.6, 1.6), ylim=(79, 97), xticks=(0, 1), yticks=(80, 85, 90, 95)); d.set_xticklabels(['now', 'Belle II'], fontsize=7.5); d.set_ylabel(r'$\alpha$ (degrees)', labelpad=1); d.text(-.45, 94.0, 'ch. 14', color=BLUE, fontsize=7.5)
for q, t in zip(ax, 'abcd'): q.set_title(f'({t})', loc='left', fontsize=9, pad=3)
save(fig, 'fig_tests.pdf')
