"""Bifurcation diagram: latitude of every crossover against inclination."""
from math import pi, acos, degrees
import numpy as np
import crossovers as cx
from figstyle import *

COL = {'always': BLUE, 'pitch': GREEN, 'fold': ORANGE, 'polar': PURPLE}


def branches(k, m, n=1600):
    """Curves (inclination, latitude) of the crossovers in the northern
    hemisphere, parameterized by the time between passes w in (0, pi/2]; each
    is labeled with the event at which it is born."""
    q = m / k
    poles = sorted({(2 * a + 1) * pi / (2 * k) for a in range(k)} | {p * pi / m for p in range(1, m)})
    poles = [p for p in poles if p < pi / 2 - 1e-12]
    edges = [0.0] + poles + [pi / 2]
    folds = [w for g, w, kind in cx.critical_values(k, m) if kind == 'fold']
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        x = 0.5 * (1 - np.cos(np.linspace(0, pi, n + 2)[1:-1]))     # dense at the ends
        w = a + (b - a) * x
        g = cx.gamma(w, k, m)
        ok = np.abs(g) < 1
        if not ok.any():
            continue
        lat = np.degrees(np.arcsin(np.sqrt(1 - np.where(ok, g, 0)**2) * np.abs(np.cos(k * w))))
        inc = np.degrees(np.arccos(np.clip(g, -1, 1)))
        if any(a < f < b for f in folds):
            kind = 'fold'
        elif b == pi / 2 and k % 2 and m % 2 and k > m:
            kind = 'pitch'
        elif a == 0.0 and k < m:
            kind = 'pitch'
        elif b == pi / 2 and k % 2 == 0:
            kind = 'polar'
        else:
            kind = 'always'
        out.append((np.where(ok, inc, np.nan), np.where(ok, lat, np.nan), kind))
    return out


def panel(ax, bx, k, m, marks=()):
    i = np.linspace(0, 180, 721)
    turn = np.minimum(i, 180 - i)
    ax.plot(i, turn, color=GRAY, lw=0.5); ax.plot(i, -turn, color=GRAY, lw=0.5)
    for inc, lat, kind in branches(k, m):
        for s in (1, -1):
            ax.plot(inc, s * lat, color=COL[kind], lw=1.0, zorder=3)
    if k % 2 and m % 2:
        ax.plot([0, 180], [0, 0], color=BLUE, lw=1.0, zorder=3)
    crit = cx.critical_values(k, m)
    inc = np.linspace(0.05, 179.95, 14400)
    L = np.array([cx.L_theory(k, m, np.cos(np.radians(x)), crit) for x in inc])
    bx.step(inc, L, where='mid', color=INK, lw=1.0)
    for g, w, kind in crit:
        x = degrees(acos(g))
        col = COL['pitch' if kind in ('equator', 'cusp') else kind]
        for a in (ax, bx):
            a.axvline(x, color=col, lw=0.5, ls=(0, (4, 2)), zorder=1)
        bx.plot([x], [cx.L_theory(k, m, g, crit)], 'o', ms=3, mfc=col, mec='white', mew=0.4, zorder=5,
                clip_on=False)
    ax.set_ylim(-90, 90); ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlim(0, 180)
    bx.set_xlim(0, 180)
    bx.set_ylim(0, k + m + 1.2)
    bx.set_xticks(np.arange(0, 181, 30))
    ax.tick_params(labelbottom=False)
    for a in (ax, bx):
        a.spines[['top', 'right']].set_visible(False)


def fig_bifurcation():
    H = 5.55
    fig = plt.figure(figsize=(W_COL, H))
    box = lambda x, y, w, h: fig.add_axes([x / W_COL, y / H, w / W_COL, h / H])
    layout = [(13, 5, 0.43, 2.72, 2.68, 1.98, 0.50), (8, 3, 0.43, 0.42, 1.16, 1.12, 0.34), (3, 8, 1.95, 0.42, 1.16, 1.12, 0.34)]
    for part, (k, m, x, y, w, h, hs) in zip('abc', layout):
        bx = box(x, y, w, hs); ax = box(x, y + hs + 0.07, w, h)
        panel(ax, bx, k, m)
        big = k == 13
        for a in (ax, bx):
            a.set_xticks(np.arange(0, 181, 30 if big else 90))
        if not big:
            ax.set_yticks([-90, 0, 90])
        bx.set_yticks([0, k + m - 1])
        bx.set_xlabel('Inclination, deg')
        ax.text(0.02, 0.98, rf'{part}) ${k}{{:}}{m}$', transform=ax.transAxes, va='top')
        if x < 1:
            ax.set_ylabel('Latitude, deg'); bx.set_ylabel(r'$L$')
            ax.yaxis.set_label_coords(-0.29 / w, 0.5); bx.yaxis.set_label_coords(-0.29 / w, 0.5)
    save(fig, 'fig_bifurcation')


if __name__ == '__main__':
    fig_bifurcation()
