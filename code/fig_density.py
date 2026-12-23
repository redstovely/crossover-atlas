"""Universal map: crossovers per repeat cycle over k^2, for any repeat track."""
from math import gcd, pi, degrees, acos
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import crossovers as cx
from figstyle import *


def rho(q, i):
    """Limit of N/k^2 for k, m -> infinity with m/k = q < 1 (i in rad)."""
    q, i = np.broadcast_arrays(q, i)
    c = np.cos(i)
    with np.errstate(all='ignore'):
        su = np.sqrt(np.clip((1 - c / q) / (1 - c * c), 0, 1))
        u = np.arcsin(su)
        y = (q * u - np.arctan2(c * np.sin(u), np.cos(u))) / pi
    r = 1 - q + 4 * np.where((c < q) & (c > 0), y, 0)
    return np.where(c <= 0, 1 + q, r)


KMAX = 40      # largest k of the critical inclinations drawn


def fig_density():
    fig, ax = plt.subplots(figsize=(W_COL, 3.6))
    q = np.linspace(1e-4, 1 - 1e-4, 900)
    i = np.linspace(0, 120, 1201)
    Q, I = np.meshgrid(q, i)
    R = rho(Q, np.radians(I))
    cmap = LinearSegmentedColormap.from_list('seq', ['#f4f8fb', '#c9dfee', '#8fbedd', '#4c97c6', '#0f6cab', '#0b3f6b'])
    im = ax.pcolormesh(Q, I, R, cmap=cmap, vmin=0, vmax=2, shading='gouraud', rasterized=True)
    ax.plot(q, np.degrees(np.arccos(q)), color=INK, lw=1.0, zorder=3)
    xf, yf, xp, yp = [], [], [], []
    for k in range(2, KMAX + 1):
        for m in range(1, k):
            if gcd(k, m) == 1:
                for g, w, kind in cx.critical_values(k, m):
                    if kind == 'fold': xf.append(m / k); yf.append(degrees(acos(g)))
                    elif kind == 'equator': xp.append(m / k); yp.append(degrees(acos(g)))
    ax.plot(xf, yf, 'o', ms=0.95, mfc='#10283d', mec='none', zorder=2, rasterized=True)
    ax.plot(xp, yp, 'o', ms=1.4, mfc=GREEN, mec='none', zorder=4, rasterized=True)
    ax.axhline(90, color=INK, lw=0.6, ls=(0, (4, 2)))
    for name, k, m, inc, dx, dy, ha in [
            ('GPS', 2, 1, 55.0, -6, -7, 'right'), ('Galileo', 17, 10, 56.0, 7, 2, 'left'),
            ('GLONASS', 17, 8, 64.8, 7, 1, 'left'), ('TOPEX/Poseidon', 127, 10, 66.0, 6, 0, 'left'),
            ('Sentinel-3', 385, 27, 98.65, 6, 2, 'left'), ('ICESat-2', 1387, 91, 92.0, 6, 3, 'left')]:
        ax.plot(m / k, inc, 'o', ms=4.4, mfc=ORANGE, mec='white', mew=0.7, zorder=5)
        ax.annotate(name, (m / k, inc), xytext=(dx, dy), textcoords='offset points', fontsize=8, ha=ha, va='center')
    cax = fig.add_axes([0.135, 0.955, 0.83, 0.028]); cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.set_ticks([0, 0.5, 1, 1.5, 2]); cb.set_label('Normalized number of crossovers per cycle')
    ax.set_xlabel(r'$m/k$'); ax.set_ylabel('Inclination, deg')
    fig.subplots_adjust(left=0.135, right=0.965, top=0.835, bottom=0.10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 120); ax.set_yticks(np.arange(0, 121, 15))
    save(fig, 'fig_density', dpi=600)


if __name__ == '__main__':
    fig_density()
