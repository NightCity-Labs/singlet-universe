"""Figures of chapter 13, from numbers.json (written by chapter_check.py): python3 figures.py"""
import json, math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, INK, GREY = '#1f5fa8', '#c0392b', '#222222', '#777777'
N = json.load(open(os.path.join(HERE, 'numbers.json')))
root = lambda e: (e / 2, (3 - e) / 4 - math.sqrt(3) / 4 * np.sqrt(1 + 2 * e - e * e), (3 - e) / 4 + math.sqrt(3) / 4 * np.sqrt(1 + 2 * e - e * e))

fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.7), gridspec_kw=dict(wspace=.28, width_ratios=(1, 1.15)))
e = np.linspace(0, .2, 300); eps = N['eps']
for y, name, dy in zip(root(e), (r'$e$', r'$\mu$', r'$\tau$'), (-.075, .05, -.09)):
    a.plot(e, y, color=BLUE, lw=1.6); a.text(.186, y[-20] + dy, name, color=INK, fontsize=10)
a.axvline(eps, color=GREY, lw=.8, ls=(0, (4, 3))); a.text(eps + .005, .74, '\u03f5' + r'$\,=1/(8\pi)$', color=INK, fontsize=9)
for y in root(np.array([eps])):
    a.plot([eps], y, 'o', color=BLUE, ms=4.5, mec='white', mew=.8, zorder=5, clip_on=False)
a.set(xlim=(0, .2), ylim=(-.03, 1.32), xticks=(0, .05, .1, .15, .2), yticks=(0, .5, 1), xlabel='\u03f5', ylabel=r'Eigenvalues of $K$'); a.set_title('(a)', loc='left', fontsize=9, pad=3)

ee = np.linspace(.0385, .0410, 200); r = root(ee)
b.plot((r[1] / r[0]) ** 2, (r[2] / r[1]) ** 2, color=GREY, lw=1.1, zorder=1)
b.plot(*N['alone'], 's', color=BLUE, ms=5.5, mec='white', mew=.8, zorder=4); b.plot(*N['both'], '^', color=BLUE, ms=7, mec='white', mew=.8, zorder=4); b.plot(*N['mixed'], 'o', color=BLUE, ms=5.5, mec='white', mew=.8, zorder=4)
b.plot(*N['measured'], 'o', mfc='none', mec=RED, ms=10, mew=1.2, zorder=5)
b.text(205.0, 16.783, 'measured', color=INK, fontsize=9)
b.text(207.05, 16.846, 'norm: pole,\nelectron: running', color=INK, fontsize=9, va='center', linespacing=1.1)
b.text(212.95, 16.765, 'both: pole', color=INK, fontsize=9, ha='right', va='center')
b.text(209.55, 16.608, 'both: running', color=INK, fontsize=9, va='center')
b.text(210.55, 16.802, 'Koide\u2019s relation', color=INK, fontsize=9)
b.set(xlim=(204.8, 214.6), ylim=(16.57, 16.88), xticks=(206, 208, 210, 212, 214), yticks=(16.6, 16.7, 16.8), xlabel=r'$m_\mu/m_e$', ylabel=r'$m_\tau/m_\mu$'); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_masses.pdf'), bbox_inches='tight', pad_inches=.02)

# ---- the neutrinos
from matplotlib.patches import Rectangle
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.9), gridspec_kw=dict(wspace=.22, width_ratios=(1, 1.25)))
ray = lambda deg, col, name, off, lw=1.6, ls='-', L=1.: (a.annotate('', xy=(L * math.cos(math.radians(deg)), L * math.sin(math.radians(deg))), xytext=(0, 0), arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, ls=ls, mutation_scale=9, shrinkA=0, shrinkB=0)),
                                                        a.text(*off, name, color=INK, fontsize=10, ha='center', va='center'))
a.axhline(0, color='#cccccc', lw=.7, zorder=0); a.axvline(0, color='#cccccc', lw=.7, zorder=0)
ray(30, BLUE, r'$|l_1\rangle$', (.97, .60)); ray(-60, BLUE, r'$|l_2\rangle$', (.62, -.94)); ray(-15, RED, r'$|\nu_3\rangle$', (1.10, -.30)); ray(75, RED, r'$|\nu_2\rangle$', (.40, 1.04))
for deg in (7.5, -37.5):
    a.plot([0, .82 * math.cos(math.radians(deg))], [0, .82 * math.sin(math.radians(deg))], color=GREY, lw=1.1, ls=(0, (4, 3)))
a.text(.90, .125, r'$|n_1\rangle$', color=INK, fontsize=9, ha='center', va='center'); a.text(.78, -.56, r'$|n_2\rangle$', color=INK, fontsize=9, ha='center', va='center')
t = np.radians(np.linspace(-37.5, 7.5, 40)); a.plot(.55 * np.cos(t), .55 * np.sin(t), color=GREY, lw=.8); a.text(.60, -.305, r'$45^\circ$', color=INK, fontsize=9, ha='center', va='center')
a.text(1.24, .07, r'$|c\rangle$', fontsize=10, color=INK, ha='center'); a.text(-.16, 1.10, r'$|z\rangle$', fontsize=10, color=INK, ha='center')
a.set(xlim=(-.3, 1.36), ylim=(-1.08, 1.24), aspect='equal', xticks=(), yticks=())
for q in a.spines.values():
    q.set_visible(False)
a.set_title('(a)', loc='left', fontsize=9, pad=3)
b.axvspan(.3036 - .0064, .3036 + .0064, color='#f3dcd9', lw=0, zorder=0)
b.add_patch(Rectangle((.2875, .02069), .3212 - .2875, .02400 - .02069, fc='#d5e0ec', ec='none', alpha=.75, zorder=1)); b.add_patch(Rectangle((.3039 - .0055, .02240 - .00057), .0109, .00109, fc='#7f9fc4', ec='none', zorder=2))
y = np.linspace(.0165, .0265, 50); b.plot(1 - 2 / 3 / (1 - y), y, color=GREY, lw=1.1, zorder=3); b.text(.3166, .0258, r'$|U_{e1}|^2=2/3$', color=INK, fontsize=9)
b.plot([N['s12']], [N['s13']], 'o', color=RED, ms=6, mec='white', mew=.8, zorder=5); b.annotate('this chapter', xy=(N['s12'] + .0004, N['s13'] + .00015), xytext=(.3232, .0250), color=INK, fontsize=9, ha='left', va='center', arrowprops=dict(arrowstyle='-', color=GREY, lw=.6, shrinkA=1, shrinkB=2))
b.plot([math.sin(math.radians(34.5)) ** 2], [math.sin(math.radians(7.807)) ** 2], 's', color=BLUE, ms=5.5, mec='white', mew=.8, zorder=5); b.text(.3223, .0185, 'King and Zhou', color=INK, fontsize=9, va='center')
b.plot([.323], [.0225], '^', color=BLUE, ms=6.5, mec='white', mew=.8, zorder=5); b.text(.3242, .0225, 'Strumia', color=INK, fontsize=9, va='center')
b.text(.3036, .0171, 'JUNO', color=INK, fontsize=9, ha='center'); b.text(.2885, .0236, r'NuFit 3$\sigma$', color=INK, fontsize=9, va='center'); b.text(.3039, .0224, r'1$\sigma$', color=INK, fontsize=9, ha='center', va='center')
b.set(xlim=(.284, .3385), ylim=(.0165, .0265), xlabel=r'$\sin^2\theta_{12}$', ylabel=r'$\sin^2\theta_{13}$', xticks=(.29, .30, .31, .32, .33), yticks=(.018, .020, .022, .024, .026)); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_neutrinos.pdf'), bbox_inches='tight', pad_inches=.02)

# ---- the couples at the two ends of a lepton, before a transition and after it
from matplotlib.patches import Circle, FancyBboxPatch
fig, a = plt.subplots(figsize=(3.35, 1.6)); a.set(xlim=(0, 6.7), ylim=(.5, 3.7), aspect='equal'); a.axis('off'); fig.subplots_adjust(0, 0, 1, 1)
FILL = {'3': RED, '2': BLUE, '1': BLUE, 'b': '#666666'}
def lepton(x, y, *couples):
    for k, two in enumerate(couples):
        a.add_patch(FancyBboxPatch((x + 1.08 * k + .05, y - .24), .84, .48, boxstyle='round,pad=0,rounding_size=.24', fc='#f1f1f1', ec=GREY, lw=.7))
        for i, n in enumerate(two):
            a.add_patch(Circle((x + 1.08 * k + .27 + .40 * i, y), .165, fc=FILL[n], ec='none')); a.text(x + 1.08 * k + .27 + .40 * i, y - .012, f'${n}$', color='white', fontsize=9, ha='center', va='center')
lepton(.05, 1.95, '3b', '21'); a.text(1.08, 2.52, 'before', color=INK, fontsize=9, ha='center'); a.text(1.08, 1.36, 'both members\nof a doublet', color=INK, fontsize=8, ha='center', va='center', linespacing=1.1)
for y, two, end, who, sw, up in ((3.05, ('2b', '31'), r'${\cal D}=1$', 'neutrino,\nupper quark', r'$3\leftrightarrow2$', 1), (.85, ('1b', '32'), r'${\cal D}=-1$', 'charged lepton,\nlower quark', r'$3\leftrightarrow1$', -1)):
    a.annotate('', xy=(3.12, y - .12 * up), xytext=(2.22, 1.95 + .16 * up), arrowprops=dict(arrowstyle='-|>', color=INK, lw=.9, mutation_scale=8, shrinkA=0, shrinkB=0)); a.text(2.40, 1.95 + .80 * up, sw, color=INK, fontsize=9, ha='center', va='center')
    lepton(3.20, y, *two); a.text(4.23, y + .46, end, color=INK, fontsize=9, ha='center', va='center'); a.text(5.42, y, who, color=INK, fontsize=8, ha='left', va='center', linespacing=1.1)
fig.savefig(os.path.join(HERE, 'fig_couples.pdf'), bbox_inches='tight', pad_inches=.02)
