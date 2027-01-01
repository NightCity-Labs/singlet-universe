"""The figure of chapter 19: python3 figures.py. (a) the plane of the two numbers with the suppliers as arrows, (b) meetings of an unpaired spin after levels 2 to 5, from the table of chapter 11."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42})
BLUE, RED, GREY = '#1f5fa8', '#c0392b', '#5a5a5a'
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(wspace=.28, width_ratios=(1.12, 1)))

for x in (-1, 0, 1): a.axhline(x, color='#dddddd', lw=.6, zorder=0); a.axvline(x, color='#dddddd', lw=.6, zorder=0)
arrow = lambda p, q, c, rad, ls='-': a.annotate('', q, p, arrowprops=dict(arrowstyle='-|>', color=c, lw=1.5, ls=ls, shrinkA=7, shrinkB=7, mutation_scale=11, connectionstyle=f'arc3,rad={rad}'))
arrow((0, 1), (1, 0), BLUE, -.18); arrow((1, 0), (-1, 0), RED, .3); arrow((-1, 0), (0, -1), BLUE, .18)
for p in ((0, 1), (1, 0), (-1, 0), (0, -1)): a.plot(*p, 'o', color='black', ms=5.5, zorder=3)
a.plot(0, 0, 's', color='white', mec=GREY, mew=1.1, ms=6, zorder=3)
a.text(-.1, 1.13, 'L', ha='right', fontsize=10); a.text(1.13, -.08, 'R', ha='left', va='top', fontsize=10); a.text(-1.13, -.08, r'$\bar{\rm R}$', ha='right', va='top', fontsize=10); a.text(.1, -1.16, r'$\bar{\rm L}$', ha='left', va='top', fontsize=10)
a.text(.09, -.1, 'forces', color=GREY, ha='left', va='top', fontsize=8); a.text(.74, .74, '$h$', color=BLUE, fontsize=10); a.text(-.74, -.8, '$h$', color=BLUE, ha='right', fontsize=10); a.text(-.09, .42, 'condensate', color=RED, ha='right', va='bottom', fontsize=8)
a.set_xlim(-1.5, 1.5); a.set_ylim(-1.5, 1.5); a.set_aspect('equal'); a.set_xticks([-1, 0, 1]); a.set_yticks([-1, 0, 1]); a.set_xlabel('$A$ spins, $a$'); a.set_ylabel('$B$ spins, $b$'); a.set_title('(a)', loc='left', fontsize=9, pad=3)

for k, lo, hi, c in ((2, .004, .012, RED), (3, .126, .39, RED), (4, 130, 395, BLUE)): b.plot([k, k], [lo, hi], color=c, lw=9, solid_capstyle='butt')
b.annotate('', (5, 3e10), (5, 1e8), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=11)); b.plot([4.87, 5.13], [1e8, 1e8], color=BLUE, lw=1.6)
b.axhline(1, color='black', lw=.8, ls=':'); b.text(5.42, 1.7, 'one meeting', ha='right', fontsize=8)
b.text(2.4, 6e-3, 'too late: space expands again', color=RED, fontsize=8, va='center'); b.text(4.62, 1.3e4, 'in time: space\ncomes to rest', color=BLUE, fontsize=8, va='center', ha='right', linespacing=1.1)
b.set_yscale('log'); b.set_xlim(1.5, 5.5); b.set_ylim(1e-3, 1e11); b.set_xticks([2, 3, 4, 5]); b.set_yticks([1e-2, 1, 1e2, 1e4, 1e6, 1e8, 1e10]); b.minorticks_off()
b.set_xlabel('level'); b.set_ylabel('meetings with a partner'); b.set_title('(b)', loc='left', fontsize=9, pad=3)
if __name__ == '__main__': fig.savefig(os.path.join(HERE, 'fig_balance.pdf'), bbox_inches='tight', pad_inches=.02)
