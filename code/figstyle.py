"""Common style of the figures, colors, and small helpers.

AIAA guidelines for figures: lettering of at least 8 pt when the figure is sized
to one column (3.25 in.), lines of at least 0.28 pt, screens no lighter than
20%.  Every figure is therefore drawn at its final size, and save() refuses a
figure that is wider than one column, has smaller lettering or thinner lines, or
lets something out of the page."""
from math import cos, sin, radians
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
FIGDIR = HERE.parent / 'figures'
DATADIR = HERE.parent / 'data'

# Okabe-Ito hues: distinguishable under the common color-vision deficiencies
BLUE, ORANGE, GREEN, PURPLE = '#0072B2', '#D55E00', '#009E73', '#AA4499'
INK, GRAY, LIGHT, LAND, SEA = '#222222', '#8a8a8a', '#dcdcdc', '#e3e0d8', '#f7f9fb'

W_COL = 3.25   # journal column width, in.
MIN_PT = 8.0   # smallest lettering, pt
MIN_LW = 0.28  # thinnest line, pt
SHADE = '#c6cdd3'   # lightest screen that the journal accepts, 20%

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.linewidth': 0.6,
    'axes.labelsize': 8.5, 'legend.fontsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'lines.linewidth': 0.9, 'pdf.fonttype': 42,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.pad': 2.5,
    'ytick.major.pad': 2.5, 'axes.labelpad': 2,
})


def save(fig, name, **kw):
    fig.canvas.draw()
    w, h = fig.get_size_inches()
    if w > W_COL + 1e-6:
        raise ValueError(f'{name}: {w:.2f} in. wide, more than one column')
    small = {t.get_text(): t.get_size() for t in fig.findobj(matplotlib.text.Text)
             if t.get_visible() and t.get_text().strip() and t.get_size() < MIN_PT}
    if small:
        raise ValueError(f'{name}: lettering under {MIN_PT} pt: {small}')
    thin = [ln.get_linewidth() for ln in fig.findobj(matplotlib.lines.Line2D)
            if ln.get_visible() and ln.get_linestyle() not in ('None', '') and len(ln.get_xdata()) and ln.get_linewidth() < MIN_LW]
    if thin:
        raise ValueError(f'{name}: lines under {MIN_LW} pt: {thin[:5]}')
    b = fig.get_tightbbox(fig.canvas.get_renderer())
    if min(b.x0, b.y0) < -0.02 or b.x1 > w + 0.02 or b.y1 > h + 0.02:
        raise ValueError(f'{name}: artwork outside the page: {b.extents.round(3)} in {w} x {h} in.')
    fig.savefig(FIGDIR / f'{name}.pdf', **kw)
    plt.close(fig)


def coastline():
    """Polylines (lon, lat) in degrees; Natural Earth 1:110m, public domain."""
    out = []
    for line in open(DATADIR / 'coastline.csv'):
        if line.startswith('#') or not line.strip():
            continue
        v = np.array([float(x) for x in line.split(',')])
        out.append((v[0::2], v[1::2]))
    return out


def sphere(lat, lon):
    """Unit vectors from latitude and longitude in degrees."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


class View:
    """Orthographic view of the unit sphere from longitude az, latitude el (deg)."""

    def __init__(self, az, el):
        a, e = radians(az), radians(el)
        self.v = np.array([cos(e) * cos(a), cos(e) * sin(a), sin(e)])
        self.r = np.array([-sin(a), cos(a), 0.0])
        self.u = np.cross(self.v, self.r)

    def __call__(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        return P @ self.r, P @ self.u, P @ self.v


def split(x, y, vis):
    return np.where(vis, x, np.nan), np.where(vis, y, np.nan)
