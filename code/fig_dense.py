"""Dense tracks: a) conformal view of the TOPEX/Poseidon track near its turning
latitude; b) distribution of the crossover latitudes of three missions."""
from math import radians, degrees, cos, sin, tan, pi
import numpy as np
import crossovers as cx
from figstyle import *


def fig_dense():
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W_COL, 5.45), height_ratios=[1.12, 1])
    k, m, inc = 127, 10, 66.0
    lat0, lat1, dlon = 52.0, 66.0, 11.0
    rho = lambda la: np.tan(np.radians(90 - np.asarray(la, float)) / 2)
    xy = lambda la, lo: (rho(la) * np.sin(np.radians(lo)), -rho(la) * np.cos(np.radians(lo)))
    x1 = float(xy(lat0, dlon)[0]); y0, y1 = float(xy(lat0, 0)[1]), float(xy(lat1, 0)[1]); y1 += 0.06 * (y1 - y0)
    ll = np.linspace(-3 * dlon, 3 * dlon, 300)
    gx, gy = xy(np.full_like(ll, inc), ll)
    ax.plot(gx, gy, color=GRAY, lw=0.6, zorder=1)
    _, lat, lon = cx.track(k, m, inc, 6000)
    near = (lat >= lat0 - 3) & (np.abs(lon) <= 3 * dlon); x, y = xy(lat, lon)
    ax.plot(np.where(near, x, np.nan), np.where(near, y, np.nan), color=BLUE, lw=0.6, zorder=2)
    la, lo, _, _ = cx.crossovers(k, m, inc); assert len(la) == 14732
    s = (la >= lat0 - 3) & (np.abs(lo) <= 3 * dlon); px, py = xy(la[s], lo[s])
    ax.plot(px, py, 'o', ms=2.4, mfc=ORANGE, mec='white', mew=0.3, zorder=4)
    for p in (55, 60, 65):
        gx, gy = xy(np.full_like(ll, p), ll); ax.plot(gx, gy, color=GRAY, lw=0.35, ls=':', zorder=1)
        ax.text(x1 * 1.03, -rho(p) * np.cos(np.arcsin(x1 / rho(p))), f'{p}', fontsize=8, va='center')
    for q in (-10, -5, 0, 5, 10):
        gx, gy = xy(np.array([lat0 - 3, 66.0]), np.array([q, q])); ax.plot(gx, gy, color=GRAY, lw=0.35, ls=':', zorder=1)
        ax.text(-y0 * tan(radians(q)), y0 - 0.03 * (y1 - y0), f'{q}'.replace('-', '\N{MINUS SIGN}'), fontsize=8, va='top', ha='center')
    ax.set_xlim(-x1, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, -0.10, 'Longitude, deg', transform=ax.transAxes, ha='center', va='top')
    ax.text(1.10, 0.5, 'Latitude, deg', transform=ax.transAxes, va='center', rotation=90)
    stats = []
    for name, k, m, inc, col, xt, yt in [('TOPEX/Poseidon', 127, 10, 66.0, BLUE, 35, 0.52), ('Sentinel-3', 385, 27, 98.65, ORANGE, 48, 0.21),
                                         ('ICESat-2', 1387, 91, 92.0, GREEN, 56, 0.05)]:
        i_ = radians(inc); c, si, ti = cos(i_), sin(i_), abs(tan(i_)); sg = 1 if c > 0 else -1; turn = min(i_, pi - i_)
        w = np.array(cx.roots(k, m, c)); lat = np.sort(np.arctan(ti * np.abs(np.cos(m * w))))
        F = (np.arange(len(lat)) + 0.5) / len(lat)
        law = lambda ph: 2 * (k * np.arcsin(np.clip(np.tan(ph) / ti, 0, 1)) - sg * m * np.arcsin(np.clip(np.sin(ph) / si, 0, 1))) / (pi * (k - sg * m))
        bx.plot(np.degrees(np.append(lat, turn)), np.append(F, 1), color=col, lw=1.3, label=name, zorder=3)
        pm = turn * (1 - np.linspace(0, 1, 15)[1:-1]**2)
        bx.plot(np.degrees(pm), law(pm), 'o', ms=3.8, mfc='white', mec=col, mew=0.9, zorder=4)
        med = degrees(float(np.interp(0.5, F, lat))); bx.plot([med], [0.5], 'D', ms=0.1)
        stats.append((name, float(np.abs(F - law(lat)).max()), 2 / len(lat), med))
    bx.axhline(0.5, color=GRAY, lw=0.5, ls=(0, (4, 2)), zorder=1); bx.text(1.5, 0.515, 'Median', fontsize=8, color='#555555')
    bx.plot([], [], 'o', ms=3.8, mfc='white', mec=INK, mew=0.9, label='Closed form')
    bx.set_xlim(0, 90); bx.set_ylim(0, 1); bx.set_xticks(np.arange(0, 91, 15))
    bx.set_xlabel('Latitude, deg'); bx.set_ylabel('Fraction of crossovers')
    bx.legend(frameon=False, loc='upper left', handlelength=1.8)
    fig.subplots_adjust(hspace=0.24, left=0.14, right=0.965, top=0.995, bottom=0.07); fig.canvas.draw()
    for a_, t_ in ((ax, 'a)'), (bx, 'b)')): fig.text(0.02, a_.get_position().y0 - 0.055, t_, va='bottom')
    save(fig, 'fig_dense')
    assert all(d <= b for _, d, b, _ in stats)
    return stats


if __name__ == '__main__':
    print(fig_dense())
