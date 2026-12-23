"""Placing a crossover over a site: every inclination that does it."""
from math import pi
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
import crossovers as cx
import sso
from figstyle import *

SEQ = LinearSegmentedColormap.from_list('seq', ['#b9d7ea', '#6fb0d8', '#2b7fbb', '#0f5a94', '#0a2f55'])


def fig_design(k=15, m=1, lat=37.4):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W_COL, 5.0), height_ratios=[1.08, 1])
    norm = Normalize(0, 1)            # shorter interval over half a cycle
    # ---- a) latitude of the crossovers, colored by the shorter time between passes
    i = np.linspace(0, 180, 721)
    ax.plot(i, np.minimum(i, 180 - i), color=GRAY, lw=0.5)
    poles = sorted({(2 * a + 1) * pi / (2 * k) for a in range(k)} | {p * pi / m for p in range(1, m)})
    edges = [0.0] + [p for p in poles if p < pi / 2 - 1e-12] + [pi / 2]
    for a, b in zip(edges[:-1], edges[1:]):
        w = a + (b - a) * 0.5 * (1 - np.cos(np.linspace(0, pi, 5002)[1:-1]))
        g = cx.gamma(w, k, m); ok = np.abs(g) < 1
        if not ok.any(): continue
        w, g = w[ok], g[ok]
        x = np.degrees(np.arccos(g)); y = np.degrees(np.arcsin(np.sqrt(1 - g**2) * np.abs(np.cos(k * w))))
        P = np.stack([x, y], 1); seg = np.stack([P[:-1], P[1:]], 1)
        ax.add_collection(LineCollection(seg, array=2 * w[:-1] / pi, cmap=SEQ, norm=norm, lw=1.15, zorder=3, capstyle='round'))
    ax.plot([0, 180], [0, 0], color=SEQ(1.0), lw=2.0, zorder=3, clip_on=False)
    sol = cx.site_inclinations(k, m, lat)
    ax.axhline(lat, color=ORANGE, lw=0.9, zorder=4)
    ax.plot([s[0] for s in sol], [lat] * len(sol), 'o', ms=3.9, mfc=ORANGE, mec='white', mew=0.6, zorder=5)
    ax.set_xlim(0, 180); ax.set_ylim(0, 90); ax.set_xticks(np.arange(0, 181, 30)); ax.set_yticks(np.arange(0, 91, 15))
    ax.set_xlabel('Inclination, deg'); ax.set_ylabel('Crossover latitude, deg')
    cax = ax.inset_axes([0.105, 0.925, 0.24, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, SEQ), cax=cax, orientation='horizontal'); cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(['0', '0.25', '0.5'])
    cb.outline.set_linewidth(0.4)
    cax.set_xlabel('Nodal days\nbetween passes', fontsize=8, labelpad=1)
    # ---- b) the menu of solutions
    rows = []
    for inc, w in sol:
        t = m * sso.repeat_orbit(k, m, inc)[1] * min(w, pi - w) / pi
        rows.append((inc, t, float(cx.crossing_angle_deg(k, m, inc, lat))))
    for inc, t, ang in rows:
        pro = inc < 90
        bx.plot(t, ang, 'o' if pro else 's', ms=4.8, mfc=BLUE if pro else PURPLE, mec='white', mew=0.6, zorder=3)
        bx.annotate(f'{inc:.1f}', (t, ang), xytext=(-5, -1) if pro else (5, 1), textcoords='offset points', fontsize=8,
                    va='center', ha='right' if pro else 'left')
    bx.plot([], [], 'o', ms=5, mfc=BLUE, mec='white', label='Prograde')
    bx.plot([], [], 's', ms=5, mfc=PURPLE, mec='white', label='Retrograde')
    bx.legend(frameon=False, loc='lower left', handletextpad=0.2, borderaxespad=0.4)
    bx.set_xlim(0, 13.4 * m); bx.set_ylim(-5, 180); bx.set_xticks(np.arange(0, 12 * m + 1, 3 * m)); bx.set_yticks(np.arange(0, 181, 30))
    bx.set_xlabel('Time between passes, h'); bx.set_ylabel('Crossing angle, deg')
    for a_, t_ in ((ax, 'a)'), (bx, 'b)')): a_.text(-0.145, -0.115, t_, transform=a_.transAxes, va='top')
    fig.subplots_adjust(hspace=0.24, left=0.135, right=0.965, top=0.99, bottom=0.07)
    save(fig, 'fig_design')
    return rows


if __name__ == '__main__':
    for r in fig_design(): print('i=%.2f  t=%.2f h  2alpha=%.1f' % r)
