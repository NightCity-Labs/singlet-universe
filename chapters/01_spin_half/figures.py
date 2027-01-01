"""Figure of the chapter 1: python3 figures.py writes fig_relation.pdf beside this file."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'STIX Two Text', 'DejaVu Serif'], 'mathtext.fontset': 'stix', 'font.size': 9,
                     'axes.linewidth': .6, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, RED, GREY = '#1f5fa8', '#c0392b', '#555555'


def member(ax, x, y, here=True):
    ax.add_patch(Circle((x, y), .13, fc=BLUE if here else 'white', ec=BLUE if here else GREY, lw=.8, ls='-' if here else (0, (2, 1.5)), zorder=3))


def draw():
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.05), gridspec_kw=dict(width_ratios=(1.18, 1), wspace=.34))
    line = dict(color=GREY, lw=1.3, zorder=1)
    # a pair, and what is left of it
    a.plot([0, .62], [1.45, 1.45], **line); member(a, 0, 1.45); member(a, .62, 1.45)
    member(a, 1.62, 1.45); member(a, 2.24, 1.45, here=False)
    # three quarks, and what is left of them
    tri = [(0, 0), (.62, 0), (.31, .54)]
    for i in range(3):
        a.plot([tri[i][0], tri[(i + 1) % 3][0]], [tri[i][1], tri[(i + 1) % 3][1]], **line); member(a, *tri[i])
    a.plot([1.62, 2.24], [0, 0], **line); member(a, 1.62, 0); member(a, 2.24, 0); member(a, 1.93, .54, here=False)
    for y in (1.45, .24):
        a.annotate('', (1.36, y), (.9, y), arrowprops=dict(arrowstyle='-|>', color=GREY, lw=.8, mutation_scale=7, shrinkA=0, shrinkB=0))
    a.text(1.12, 1.74, 'a pair', ha='center'); a.text(1.12, .84, 'a baryon', ha='center')
    a.text(1.93, 1.12, 'nothing left', ha='center', fontsize=8); a.text(1.93, -.33, 'two related', ha='center', fontsize=8)
    a.set(xlim=(-.18, 2.42), ylim=(-.5, 1.95), aspect='equal', anchor='N'); a.axis('off')
    # the ways to differ and to be equal
    d = range(1, 6); differ = [k * (k - 1) // 2 for k in d]; equal = [k * (k + 1) // 2 for k in d]
    b.plot(d, equal, color=RED, marker='s', ms=3.6, lw=1, mfc='white', clip_on=False); b.plot(d, differ, color=BLUE, marker='o', ms=3.8, lw=1.3, clip_on=False)
    b.axhline(1, color=GREY, lw=.6, ls=(0, (4, 3)), zorder=0)
    b.add_patch(plt.matplotlib.patches.Ellipse((2, 1), .5, 1.9, fc='none', ec=BLUE, lw=.9))
    b.text(3.25, 9.3, 'equal', color=RED, ha='right', fontsize=8.5); b.text(3.95, 3.6, 'differ', color=BLUE, ha='left', fontsize=8.5)
    b.set(xlabel='levels $d$', xlim=(.75, 5.25), ylim=(-.6, 15.6), xticks=list(d), yticks=[0, 1, 3, 6, 10, 15]); b.text(.62, 17.2, 'number of ways', fontsize=8.5)
    a.set_title('(a)', loc='left', fontsize=9, pad=2); b.set_title('(b)', loc='left', fontsize=9, pad=2, x=-.2)
    return fig


if __name__ == '__main__':
    draw().savefig(os.path.join(HERE, 'fig_relation.pdf'), bbox_inches='tight', pad_inches=.02)
    print('fig_relation.pdf written')
