"""Shaded globes with the repeat track and its crossovers."""
from functools import lru_cache
import numpy as np
import crossovers as cx
from figstyle import *


@lru_cache(None)
def land_mask(step=0.25):
    """Boolean land mask on a regular latitude-longitude grid.

    Every meridian is scanned from the north pole (sea) southward and toggles
    between sea and land at each coastline it crosses, so that the polylines
    need not be closed at the antimeridian or around Antarctica.
    """
    lon = np.arange(-180 + step / 2, 180, step) + 1e-4
    lat = np.arange(-90 + step / 2, 90, step)
    count = np.zeros((len(lat), len(lon)), int)       # crossings north of the cell
    for lo, la in coastline():
        if len(lo) <= 3:                              # stray segments
            continue
        for x0, y0, x1, y1 in zip(lo[:-1], la[:-1], lo[1:], la[1:]):
            if x0 == x1:
                continue
            j = np.flatnonzero((lon > min(x0, x1)) & (lon < max(x0, x1)))
            y = y0 + (y1 - y0) * (lon[j] - x0) / (x1 - x0)
            count[:, j] += lat[:, None] < y
    return count % 2 == 1, step


def globe_image(view, n=900, land='#d9d3c3', sea='#eaf1f6', light=(-0.45, 0.55, 0.70)):
    """RGBA image of the globe seen from `view`, with soft shading."""
    mask, step = land_mask()
    t = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(t, t)
    r2 = X**2 + Y**2
    inside = r2 <= 1
    Z = np.sqrt(np.clip(1 - r2, 0, 1))
    P = X[..., None] * view.r + Y[..., None] * view.u + Z[..., None] * view.v
    lat = np.degrees(np.arcsin(np.clip(P[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(P[..., 1], P[..., 0]))
    i = np.clip(((lat + 90) / step).astype(int), 0, mask.shape[0] - 1)
    j = np.clip(((lon + 180) / step).astype(int), 0, mask.shape[1] - 1)
    rgb = lambda h: np.array([int(h[q:q + 2], 16) for q in (1, 3, 5)]) / 255
    img = np.where(mask[i, j][..., None], rgb(land), rgb(sea))
    lx, ly, lz = np.array(light) / np.linalg.norm(light)
    shade = 0.80 + 0.22 * np.clip(X * lx + Y * ly + Z * lz, 0, 1)
    img = np.clip(img * shade[..., None], 0, 1)
    edge = np.clip((1 - np.sqrt(r2)) * n / 2, 0, 1)          # antialiased limb
    return np.dstack([img, np.where(inside, edge, 0)])


def globe(ax, k, m, inc, az, el, lon0=0.0, ms=3.4, lw=0.95, back=True, image=True):
    view = View(az, el)
    if image:
        ax.imshow(globe_image(view), extent=(-1, 1, -1, 1), origin='lower',
                  interpolation='antialiased', zorder=0)
    th, lat, lon = cx.track(k, m, inc, 1440)
    X, Y, D = view(sphere(lat, lon + lon0))
    if back:
        ax.plot(*split(X, Y, D < 0), color=BLUE, lw=0.35, alpha=0.30, zorder=1)
    ax.plot(*split(X, Y, D >= 0), color=BLUE, lw=lw, zorder=2, solid_joinstyle='round')
    la, lo, _, _ = cx.crossovers(k, m, inc)
    X, Y, D = view(sphere(la, lo + lon0))
    f = D > 0.02
    ax.plot(X[f], Y[f], 'o', ms=ms, mfc=ORANGE, mec='white', mew=0.35, zorder=4)
    t = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(t), np.sin(t), color=INK, lw=0.6, zorder=5)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02)
    return len(la)


def fig_globes(k=13, m=5, cases=((50, 91), (70, 117), (85, 169), (110, 221))):
    """One repeat pattern, four inclinations."""
    fig = plt.figure(figsize=(W_COL, 3.86))
    for j, (inc, expect) in enumerate(cases):
        ax = fig.add_axes([0.005 + 0.5 * (j % 2), 0.585 - 0.5 * (j // 2), 0.49, 0.49 * W_COL / 3.86])
        N = globe(ax, k, m, inc, az=12, el=38, ms=2.9, lw=0.8, back=False)
        assert N == expect, (inc, N)
        ax.text(0, -1.06, rf'{"abcd"[j]}) $i={inc:g}$ deg, $N={N}$', ha='center', va='top')
    save(fig, 'fig_globes', dpi=600)


if __name__ == '__main__':
    fig_globes()
