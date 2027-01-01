"""Figures of chapter 15, from shared/inflation/kappa.json (written by paper_numbers.py there): python3 figures.py"""
import json, math, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6,
                     'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.major.width': .6, 'ytick.major.width': .6, 'pdf.fonttype': 42})
BLUE, RED, GREY, GREEN = '#1f5fa8', '#c0392b', '#555555', '#3a8f5c'
K = json.load(open(os.path.join(HERE, '..', '..', 'shared', 'inflation', 'kappa.json')))                    # kappa, then (n_s, r, mu) at 50.7, 51.88 and 56.2 e-folds
STAR = [(.96174, .00420), (.96256, .00403), (.96534, .00346)]             # Starobinsky at its own e-folds: conformal coupling, minimal coupling, radiation at once

# ---- blocks and potential
fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 1.75), gridspec_kw=dict(width_ratios=(1, 1.35), wspace=.5))
n0, n = .42, .58
for x, y, w, h, c, t in ((0, n, n0, n0, BLUE, r'$n_\mu$'), (n0, 0, n, n, BLUE, r'$n$'), (n0, n, n, n0, '#a9c6e8', ''), (0, 0, n0, n, '#a9c6e8', '')):
    a.add_patch(Rectangle((x, y), w, h, fc=c, ec='white', lw=1.2))
    if t:
        a.text(x + w / 2, y + h / 2, t, color='white', ha='center', va='center', fontsize=10)
a.text(n0 + n / 2, n + n0 / 2, r'$n_\mu n$', ha='center', va='center', fontsize=8, color='#1b3f6b'); a.text(n0 / 2, n / 2, r'$n_\mu n$', ha='center', va='center', fontsize=8, color='#1b3f6b')
a.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), aspect='equal'); a.axis('off'); a.set_title('(a)', loc='left', fontsize=9, pad=3)
phi = np.linspace(0, 9, 500); lam = np.exp(-phi / math.sqrt(6))
V = lambda l, k: (np.sqrt(1 - (1 - k * k) * l * l) - k * l) ** 2
b.plot(phi, V(lam, 1), color=BLUE, lw=1.4); b.plot(phi, V(lam, .5), color=GREEN, lw=1.1, ls='--'); b.plot(phi, (1 - lam ** 2) ** 2, color=RED, lw=1.1, ls='-.')
for l, v, c in ((.0476, V(.0476, 1), BLUE), (.0755, V(.0755, .5), GREEN), (.1176, (1 - .1176 ** 2) ** 2, RED)):
    b.plot([-math.sqrt(6) * math.log(l)], [v], 'o', color=c, ms=3.2, zorder=5)
b.set(xlim=(0, 9), ylim=(0, 1.06), yticks=(0, .5, 1), xticks=(0, 3, 6, 9)); b.set_xlabel(r'$\varphi/\bar M$', labelpad=1); b.set_ylabel(r'$V/3\mu^2\bar M^2$', labelpad=1); b.set_title('(b)', loc='left', fontsize=9, pad=3)
b.text(4.0, .52, 'Starobinsky', color=RED, fontsize=8); b.text(4.0, .36, r'$\gamma=\frac{1}{2}$', color=GREEN, fontsize=8); b.text(4.0, .20, r'$\gamma=1$', color=BLUE, fontsize=8)
fig.savefig(os.path.join(HERE, 'fig_blocks.pdf'), bbox_inches='tight', pad_inches=.02); plt.close(fig)

# ---- the sky
fig, (a, b) = plt.subplots(1, 2, figsize=(7, 2.6), gridspec_kw=dict(wspace=.24))
a.axvspan(.9649 - .0042, .9649 + .0042, color='#dfe6ee', lw=0, zorder=0); a.axvspan(.9679 - .0033, .9679 + .0033, color='#9fb4cc', alpha=.45, lw=0, zorder=0)
a.axhline(.036, color=GREY, lw=.8, ls=(0, (4, 3))); a.text(.9545, .0337, 'BICEP/Keck', fontsize=8, color=GREY, va='center')
a.text(.9606, .0425, 'Planck', fontsize=8, color=GREY, ha='right'); a.text(.9714, .0425, '+ACT+SPT', fontsize=8, color=GREY)
one, half = K[-1], [q for q in K if q[0] == .5][0]
for row, c, name, dx, dy in ((one, BLUE, r'$\gamma=1$', -.0008, .0024), (half, GREEN, r'$\gamma=\frac{1}{2}$', .0024, -.0022)):
    pts = np.array([row[1:3], row[4:6], row[7:9]]); a.plot(pts[:, 0], pts[:, 1], color=c, lw=2.2, solid_capstyle='round'); a.plot(*pts[1], 'o', color=c, ms=4.5)
    a.text(pts[1 if dx < 0 else 2, 0] + (dx if dx < 0 else .0006), pts[1, 1] + dy - (0 if dx < 0 else .0016), name, color=c, fontsize=9)
pts = np.array(STAR); a.plot(pts[:, 0], pts[:, 1], color=RED, lw=2.2, solid_capstyle='round'); a.plot(*pts[1], 'o', color=RED, ms=4.5); a.text(.9548, .0014, 'Starobinsky', color=RED, fontsize=9)
rr = np.linspace(1e-6, .046, 400)
for al, c in ((4, BLUE), (1, RED)):
    a.plot(1 - np.sqrt(rr / (3 * al)) - rr / 4, rr, color=c, lw=.6, alpha=.7, zorder=1)
a.set(xlim=(.954, .978), ylim=(0, .046), xlabel=r'spectral index $n_s$', ylabel=r'tensor-to-scalar ratio $r$', yticks=(0, .01, .02, .03, .04), xticks=(.955, .96, .965, .97, .975)); a.set_title('(a)', loc='left', fontsize=9, pad=3)
k = np.array([q[0] for q in K]); b.fill_between(k, [q[8] for q in K], [q[2] for q in K], color='#cfe0f3', lw=0); b.plot(k, [q[5] for q in K], color=BLUE, lw=1.6)
b.plot([1], [one[5]], 'o', color=BLUE, ms=4.5, clip_on=False, zorder=6); b.plot([.5], [half[5]], 'o', color=GREEN, ms=4.5); b.plot([0], [STAR[1][1]], 'o', color=RED, ms=4.5, clip_on=False, zorder=6)
b.text(.965, .0141, r'$\gamma=1$', color=BLUE, fontsize=9, ha='right'); b.text(.47, .0110, 'Schwarzschild–\nde Sitter', color=GREEN, fontsize=9, ha='right', linespacing=1); b.text(.035, .0026, 'Starobinsky', color=RED, fontsize=9)
b.errorbar([1.13], [.0080], yerr=[.0012], color='black', lw=1, capsize=2.5, ms=0); b.text(1.12, .0046, 'Simons\nObservatory', fontsize=7, linespacing=1, ha='center')
b.set(xlim=(0, 1.27), ylim=(0, .016), xlabel=r'entropy of an off-diagonal entry, $\gamma$', ylabel=r'$r$', xticks=(0, .25, .5, .75, 1), yticks=(0, .005, .01, .015)); b.set_title('(b)', loc='left', fontsize=9, pad=3)
fig.savefig(os.path.join(HERE, 'fig_sky.pdf'), bbox_inches='tight', pad_inches=.02)
