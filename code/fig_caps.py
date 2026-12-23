"""Polar stereographic (conformal) views: birth of crossovers, polar limit."""
from math import tan, radians, degrees, acos, pi, cos, sin
import numpy as np
import crossovers as cx
from figstyle import *


def polar_cap(ax, k, m, inc, rim, parallels, labels=False, ms=3.6, lw=0.9, npr=6000):
    R = tan(radians(90 - rim) / 2)
    rho = lambda la: np.tan(np.radians(90 - np.asarray(la, float)) / 2) / R
    xy = lambda la, lo: (-rho(la) * np.sin(np.radians(lo)), rho(la) * np.cos(np.radians(lo)))
    t = np.linspace(0, 2 * pi, 361)
    for lo in np.arange(0, 360, 30):
        ax.plot([0, -sin(radians(lo))], [0, cos(radians(lo))], color=GRAY, lw=0.35, ls=':', zorder=1)
    for p in parallels:
        r = float(rho(p)); ax.plot(r * np.cos(t), r * np.sin(t), color=GRAY, lw=0.35, ls=':', zorder=1)
    _, lat, lon = cx.track(k, m, inc, npr)
    x, y = xy(lat, lon); ins = lat >= rim
    ax.plot(np.where(ins, x, np.nan), np.where(ins, y, np.nan), color=BLUE, lw=lw, zorder=3, solid_joinstyle='round')
    la, lo, _, _ = cx.crossovers(k, m, inc); sel = la >= rim
    px, py = xy(la[sel], lo[sel])
    ax.plot(px, py, 'o', ms=ms, mfc=ORANGE, mec='white', mew=0.6, zorder=4)
    ax.plot(np.cos(t), np.sin(t), color=INK, lw=0.6, zorder=5)
    if labels:
        a = radians(-112.5)
        for p in tuple(parallels) + (rim,):
            r = float(rho(p)) - (0.12 if p == rim else 0)
            ax.text(r * cos(a), r * sin(a), f'{p:g}', fontsize=8, color='#555555', ha='center', va='center', zorder=6,
                    bbox=dict(fc='white', ec='none', pad=0.6))
    ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02)
    return int(sel.sum()), len(la)


def _columns(tracks, name):
    """One column per track, one row per inclination."""
    H = 5.3
    fig = plt.figure(figsize=(W_COL, H))
    d = 1.52
    for c, (k, m, incs, rim, par, expect) in enumerate(tracks):
        for r, inc in enumerate(incs):
            ax = fig.add_axes([(0.06 + 1.61 * c) / W_COL, (H - d - 0.02 - 1.76 * r) / H, d / W_COL, d / H])
            n = polar_cap(ax, k, m, inc, rim, par, labels=(r == 0))
            assert n == expect[r], (k, m, inc, n)
            # the critical inclinations of the middle row are not rounded
            lab = {(3, 2, 1): r'$i=\arccos(1/9)$', (2, 3, 1): r'$i=\arccos(2/3)$'}.get((k, m, r), rf'$i={inc:.1f}$ deg')
            ax.text(0.5, -0.005, rf'{"abcdef"[3 * c + r]}) ${k}{{:}}{m}$, ' + lab, transform=ax.transAxes, va='top', ha='center')
    save(fig, name)


def fig_conformal():
    _columns([(3, 2, [82.0, degrees(acos(1 / 9)), 85.0], 40, (60,), [(0, 0), (3, 6), (6, 12)]),
           (2, 3, [42.0, degrees(acos(2 / 3)), 54.0], 20, (40, 60), [(0, 0), (0, 0), (2, 4)])], 'fig_conformal')


def fig_polar():
    _columns([(8, 3, [88.6, 90.0, 91.4], 72, (80,), [(24, 64), (28, 72), (32, 80)]),
           (7, 3, [88.6, 90.0, 91.4], 72, (80,), [(21, 63), (21, 63), (21, 63)])], 'fig_polar')


if __name__ == '__main__':
    fig_conformal(); fig_polar()
