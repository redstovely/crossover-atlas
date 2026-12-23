"""Crossover locus gamma(w) = tan(kw)/tan(mw): the crossover equation as a graph.

Colors are those of the bifurcation diagram: they tell at which event a branch
enters the physical range."""
from math import pi, cos, radians
import numpy as np
import crossovers as cx
from figstyle import *
from fig_bifurcation import COL


def fig_gamma():
    cases = [(7, 3), (8, 3), (3, 8)]
    fig, axes = plt.subplots(3, 1, figsize=(W_COL, 5.15))
    for ax, (k, m), part in zip(axes, cases, 'abc'):
        both_odd = k % 2 == 1 and m % 2 == 1
        half = [p for p in sorted({(2 * a + 1) * pi / (2 * k) for a in range(k)} | {p * pi / m for p in range(1, m)})
                if p < pi / 2 - 1e-12]
        crit = cx.critical_values(k, m)
        folds = [w for g, w, kind in crit if kind == 'fold']
        mid_pole = m % 2 == 0
        edges = [0.0] + half + ([pi / 2] if mid_pole else [])
        spans = list(zip(edges[:-1], edges[1:])) + ([] if mid_pole else [(edges[-1], pi - edges[-1])])
        ax.axhspan(-1, 1, color=SHADE, lw=0, zorder=0)
        for a, b in spans:
            central = b > pi / 2 + 1e-12
            kind = ('fold' if any(a < x < b for x in folds) else 'pitch' if (central and both_odd and k > m) or
                    (a == 0 and k < m) else 'polar' if central and k % 2 == 0 else 'always')
            w = np.linspace(a, b, 1602)[1:-1]
            w = w[np.abs(w - pi / 2) > 1e-6]
            g = cx.gamma(w, k, m); g[np.abs(g) > 6] = np.nan
            for ww in ((w,) if central else (w, pi - w)):
                ax.plot(np.degrees(ww), g, color=COL[kind], lw=1.1, zorder=3)
        for p in half + ([pi / 2] if mid_pole else []):
            for x in {p, pi - p}: ax.axvline(np.degrees(x), color=GRAY, lw=0.4, ls=':', zorder=1)
        if both_odd: ax.axvline(90, color=COL['always'], lw=1.3, zorder=2)
        for g, w, kind in crit:
            x = np.degrees([w, pi - w])
            mk, col, ms = {'fold': ('o', COL['fold'], 4.4), 'equator': ('s', COL['pitch'], 4.6),
                           'cusp': ('D', COL['pitch'], 4.2), 'polar': ('^', COL['polar'], 5.2)}[kind]
            ax.plot(x, [g, g], mk, ms=ms, mfc=col, mec='white', mew=0.6, zorder=5, clip_on=False)
        if part == 'a':                                  # the worked example, i = 70 deg
            c70 = cos(radians(70.0))
            ax.axhline(c70, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=4)
            ax.plot(np.degrees(cx.roots(k, m, c70)), [c70] * 5, 'o', ms=3.2, mfc='white', mec=INK, mew=0.7, zorder=6)
        ax.set_xlim(0, 180); ax.set_ylim(-1.35, 1.75); ax.set_yticks([-1, 0, 1]); ax.set_xticks(np.arange(0, 181, 30))
        ax.set_ylabel(r'$\gamma(w)$')
        ax2 = ax.twinx(); ax2.set_ylim(ax.get_ylim()); t = [0, 60, 90, 120, 180]
        ax2.set_yticks([cos(radians(x)) for x in t]); ax2.set_yticklabels([str(x) for x in t]); ax2.set_ylabel(r'$i$, deg')
        ax.text(-0.16, -0.17, rf'{part}) ${k}{{:}}{m}$', transform=ax.transAxes, va='top')
        ax.set_xlabel(r'$w$, deg', labelpad=1)
    fig.subplots_adjust(hspace=0.36, left=0.135, right=0.845, top=0.99, bottom=0.078)
    save(fig, 'fig_gamma')


if __name__ == '__main__':
    fig_gamma()
