"""Figures of chapter 11. Run: python3 figures.py"""
from math import e, lgamma, log, pi, sqrt

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
                     "pdf.fonttype": 42})
A, B, GREY, DARK = "#2166ac", "#b2182b", "#8c8c8c", "#333333"


def spins(ax, x, y, n, color, unpaired):
    """n spins of a species in a row; two of three (or both) in a singlet; returns the position of the unpaired one."""
    xs = [x + .3 * (i - 1) for i in range(3)]
    if unpaired:
        ax.plot(xs[:2], [y, y], color=GREY, lw=1.6, zorder=1)
        ax.plot(xs[:2], [y, y], "o", color=color, ms=4.6, zorder=2)
        ax.plot(xs[2], y, "o", color=color, ms=8, zorder=2)
        return xs[2], y
    ax.plot([xs[0], xs[1]], [y, y], color=GREY, lw=1.6, zorder=1)
    ax.plot(xs[:2], [y, y], "o", color=color, ms=4.6, zorder=2)
    ax.plot(xs[2], y, "o", mfc="white", mec=color, ms=4.6, mew=.8, ls="none", zorder=2)
    return None


def condensate():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.55, 1], "wspace": .1})
    for k, x0 in enumerate((0, 3.55)):
        for j, x in enumerate((x0, x0 + 1.5)):
            ax.add_patch(plt.Rectangle((x - .55, -.62), 1.1, 1.24, fill=False, ec=DARK, lw=.7))
        side = (0, 1.5) if k else (1.5, 0)                                  # the full sites face each other
        full, short = x0 + side[0], x0 + side[1]
        a = spins(ax, full, .3, 3, A, True)
        b = spins(ax, full, -.3, 3, B, True)
        spins(ax, short, .3, 2, A, False)
        c = spins(ax, short, -.3, 3, B, True)
        ax.annotate("", xy=c, xytext=b, arrowprops=dict(arrowstyle="-", color=GREY, lw=1.6, connectionstyle="arc3,rad=" + (".35" if b[0] > c[0] else "-.35")), zorder=1)
        ax.text(full, -.78, "full", ha="center", va="top", fontsize=8)
        ax.text(short, -.78, r"type $R$", ha="center", va="top", fontsize=8)
        if k == 0:
            first = a
        else:
            ax.annotate("", xy=a, xytext=first, arrowprops=dict(arrowstyle="-", color=A, lw=1.4, connectionstyle="arc3,rad=-.35"), zorder=1)
        ax.text(x0 + .75, -1.13, r"$\nu_R$", ha="center", va="top", fontsize=10)
    ax.set(xlim=(-.7, 5.75), ylim=(-1.5, 1.25))
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(-.7, 1.2, "(a)", va="top")
    for p in range(5):
        y = 0 if p % 2 == 0 else 1
        bx.plot([p - .3, p + .3], [y, y], color=DARK, lw=1.4 if y == 0 else 2.6)
        bx.text(p, y + (-.1 if y == 0 else .08), "1" if y == 0 else "16", ha="center", va="top" if y == 0 else "bottom", fontsize=8)
    for s, color in ((1, A), (-1, B)):
        bx.annotate("", xy=(2 + s * .78, .93), xytext=(2 + s * .12, .06), arrowprops=dict(arrowstyle="-|>", color=color, lw=1, shrinkA=0, shrinkB=0))
    bx.text(2.62, .42, r"$B\to A$", color=A, fontsize=8.5, ha="left")
    bx.text(1.38, .42, r"$A\to B$", color=B, fontsize=8.5, ha="right")
    bx.set(xlim=(-.6, 4.5), ylim=(-.3, 1.28), xticks=range(5), yticks=(0, 1), yticklabels=("0", r"$3/r$"), xlabel=r"number $p$ of blocks with an unpaired $A$ spin")
    bx.text(-.02, 1.02, "(b)", transform=bx.transAxes, ha="right", va="bottom")
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    fig.savefig("fig_condensate.pdf", bbox_inches="tight", pad_inches=.02)


def potential():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"wspace": .27, "width_ratios": [1.15, 1]})
    x = np.linspace(1e-3, 4.6, 500)
    ax.axhline(0, color=GREY, lw=.5)
    ax.plot(np.sqrt(x), x * x / 2 * (np.log(x) - 1.5), color=DARK, lw=1.2, label="one loop")
    n0 = 100
    w = np.cumsum([-(m * log(n0) - lgamma(m + 1)) for m in range(0, 461)]) / n0**2
    pick = np.arange(20, 461, 20)
    ax.plot(np.sqrt(pick / n0), w[pick], "o", color=A, ms=3.4, label=r"$-\ln W$ for $N_0=100$")
    ax.plot([sqrt(e)] * 2, [-e * e / 4, .25], color=GREY, lw=.7, ls=(0, (4, 3)))
    ax.text(sqrt(e), .3, r"$\sqrt{e}$", ha="center", va="bottom")
    ax.set(xlim=(0, 2.2), ylim=(-2.1, .8), xlabel=r"$M/\mu_0$", ylabel=r"effective potential")
    ax.legend(frameon=False, loc="lower left", fontsize=8, handlelength=1.5)
    ax.text(-.02, 1.02, "(a)", transform=ax.transAxes, ha="right", va="bottom")
    y = np.linspace(1e-6, 4, 801)
    YA, YB = np.meshgrid(y, y)
    k, more, less = 1.41, np.maximum(YA, YB), np.minimum(YA, YB)
    V = more**2 * (np.log(more) - 1.5) + less**2 * (np.log(less) - 1.5) - 8 / 3 * k * k * less**2 * (np.log(k * less) - 1.5)
    bx.contourf(YA, YB, V, levels=[-100, 0], colors=["#e8e8e8"])
    c = bx.contour(YA, YB, V, levels=[-20, -10, -5, -3.5, -2.5, -1, 0, 1, 2, 3], colors=DARK, linewidths=.7, linestyles="solid")
    bx.clabel(c, fontsize=7, fmt="%g", inline_spacing=2, manual=[(3.6, 3.6), (.3, 2.1), (2.1, .3), (1.0, .27), (.27, 1.0), (1.25, 1.25)])
    bx.plot(e, 0, "o", color=A, ms=6, clip_on=False, zorder=5)
    bx.plot(0, e, "o", color=B, ms=6, clip_on=False, zorder=5)
    bx.set(xlim=(0, 4), ylim=(0, 4), xlabel=r"$y_A=n_A/n_0$", ylabel=r"$y_B=n_B/n_0$", aspect="equal")
    bx.text(-.02, 1.02, "(b)", transform=bx.transAxes, ha="right", va="bottom")
    fig.savefig("fig_potential.pdf", bbox_inches="tight", pad_inches=.02)


condensate()
potential()
