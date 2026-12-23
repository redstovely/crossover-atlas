"""Geometry of the crossover equation: a) orbit, subsatellite point and angles in
the frame of the node; b) the two passes of a crossover, mirror images of each
other in the meridian plane of the turning point."""
from math import pi, cos, sin, atan2, asin, radians, degrees
import numpy as np
from figstyle import *
from fig_globes import globe_image


def _head(ax, view, P, color, size=9):
    X, Y, _ = view(P)
    ax.annotate('', xy=(X[-1], Y[-1]), xytext=(X[0], Y[0]), zorder=6,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=0, mutation_scale=size, shrinkA=0, shrinkB=0))


def fig_geometry():
    i = radians(55.0); c, s = cos(i), sin(i)
    orb = lambda u: np.stack([np.cos(u), c * np.sin(u), s * np.sin(u)], -1)
    Lam = lambda u: np.arctan2(c * np.sin(u), np.cos(u))
    t = np.linspace(0, 2 * pi, 721); a = np.linspace(0, 1, 90)
    fig, axes = plt.subplots(2, 1, figsize=(W_COL, 5.5))

    def curve(ax, view, P, back=False, **kw):
        X, Y, D = view(P)
        ax.plot(*split(X, Y, D >= -1e-9), solid_capstyle='butt', **kw)
        if back:
            ax.plot(*split(X, Y, D < 0), **dict(kw, lw=0.4, ls=(0, (3, 2)), alpha=0.8, zorder=1))

    def text(ax, view, P, s_, dx=0.0, dy=0.0, **kw):
        X, Y, _ = view(P)
        kw.setdefault('ha', 'center')
        ax.text(X[0] + dx, Y[0] + dy, s_, va='center', zorder=8, **kw)

    def base(ax, view):
        ax.imshow(globe_image(view, land='#eef2f5', sea='#eef2f5'), extent=(-1, 1, -1, 1), origin='lower', zorder=0)
        ax.plot(np.cos(t), np.sin(t), color=INK, lw=0.6)
        curve(ax, view, sphere(0 * t, np.degrees(t)), back=True, color=GRAY, lw=0.7, zorder=2)
        curve(ax, view, orb(t), back=True, color=BLUE, lw=1.0, zorder=2)
        X, Y, _ = view(np.array([[0, 0, 1.0], [0, 0, 1.30]]))
        ax.annotate('', xy=(X[1], Y[1]), xytext=(X[0], Y[0]),
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.6, mutation_scale=7, shrinkA=0, shrinkB=0))
        ax.text(X[1] + 0.05, Y[1], '$z$', va='center')
        az = degrees(atan2(view.v[1], view.v[0])); lo = np.radians(np.linspace(az - 150, az + 75, 80)); r = 0.17
        ring = np.stack([r * np.cos(lo), r * np.sin(lo), 0 * lo + 1.13], -1)
        X, Y, _ = view(ring); ax.plot(X, Y, color=INK, lw=0.6)
        _head(ax, view, ring[-4:], INK, 7)
        ax.text(X.max() + 0.05, Y.mean(), r'$\nu$', ha='left', va='center')
        X, Y, _ = view(np.array([[1.0, 0, 0], [1.28, 0, 0]]))
        ax.annotate('', xy=(X[1], Y[1]), xytext=(X[0], Y[0]),
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.6, mutation_scale=7, shrinkA=0, shrinkB=0))
        ax.text(X[1], Y[1] - 0.08, '$x$', ha='center', va='center')
        ax.set_aspect('equal'); ax.axis('off'); ax.set_xlim(-1.2, 1.08); ax.set_ylim(-1.05, 1.36)

    dot = lambda ax, view, P, fill=True: ax.plot(view(P)[0], view(P)[1], 'o', ms=5 if fill else 4.4,
                                                 mfc=INK if fill else 'white', mec='white' if fill else INK,
                                                 mew=0.5 if fill else 0.8, zorder=7)
    # ---- a) variables
    ax = axes[0]; view = View(52, 22); base(ax, view)
    u0 = radians(54.0); L0 = float(Lam(u0)); p0 = asin(s * sin(u0))
    curve(ax, view, sphere(np.degrees(p0 + (pi / 2 - p0) * a), 0 * a + degrees(L0)), color=GRAY, lw=0.5, zorder=2)
    curve(ax, view, orb(u0 * a), color=BLUE, lw=2.4, zorder=3)
    curve(ax, view, sphere(0 * a, np.degrees(L0 * a)), color=GREEN, lw=2.4, zorder=3)
    curve(ax, view, sphere(np.degrees(p0 * a), 0 * a + degrees(L0)), color=PURPLE, lw=2.4, zorder=3)
    d, be = 0.27, np.linspace(0, i, 30)
    curve(ax, view, np.stack([cos(d) + 0 * be, sin(d) * np.cos(be), sin(d) * np.sin(be)], -1), color=INK, lw=0.6, zorder=4)
    text(ax, view, np.array([cos(d), sin(d) * cos(i / 2), sin(d) * sin(i / 2)]), '$i$', 0.07)
    text(ax, view, orb(0.5 * u0), '$u$', -0.09, 0.05)
    text(ax, view, sphere(0, degrees(0.5 * L0)), r'$\Lambda$', 0, -0.10)
    text(ax, view, sphere(degrees(0.5 * p0), degrees(L0)), r'$\varphi$', 0.08)
    dot(ax, view, orb(u0)); dot(ax, view, orb(0.0), False)
    text(ax, view, orb(u0), '$P$', 0.03, 0.10); text(ax, view, orb(0.0), 'node', -0.04, 0.11, ha='right', fontsize=8.5)
    _head(ax, view, orb(np.radians([96, 101])), BLUE)
    # ---- b) the two passes of a crossover
    ax = axes[1]; view = View(68, 22); base(ax, view)
    h = radians(36.0); u1, u2 = pi / 2 - h, pi / 2 + h
    L1, L2 = float(Lam(u1)), float(Lam(u2)); ph = degrees(asin(s * sin(u1)))
    curve(ax, view, sphere(ph + 0 * t, np.degrees(t)), color=GRAY, lw=0.5, zorder=2)
    curve(ax, view, sphere(90 * a, 90 + 0 * a), color=INK, lw=0.6, ls=(0, (1, 1.6)), zorder=2)
    curve(ax, view, orb(u1 + (u2 - u1) * a), color=BLUE, lw=2.6, zorder=4)
    par = lambda b0, b1: sphere(ph + 0 * a, np.degrees(L1 + (L2 - L1) * (b0 + (b1 - b0) * a)))
    curve(ax, view, par(0, 1), color=ORANGE, lw=2.4, zorder=4)
    for b0 in (0.22, 0.74): _head(ax, view, par(b0, b0 + 0.04), ORANGE)
    _head(ax, view, orb(np.radians([24, 29])), BLUE); _head(ax, view, orb(np.radians([152, 157])), BLUE)
    dot(ax, view, orb(u1)); dot(ax, view, orb(u2)); dot(ax, view, orb(pi / 2), False); dot(ax, view, orb(0.0), False)
    text(ax, view, orb(u1), r'$\theta_1$', -0.12, 0.05, fontsize=11.5); text(ax, view, orb(u2), r'$\theta_2$', 0.13, 0.06, fontsize=11.5)
    text(ax, view, orb(0.0), 'node', -0.05, 0.10, ha='right', fontsize=8.5)
    text(ax, view, orb(pi / 2 - 0.55 * h), '$kw$', -0.05, 0.10, color=BLUE)
    text(ax, view, orb(pi / 2 + 0.55 * h), '$kw$', 0.08, 0.09, color=BLUE)
    for b in (0.27, 0.73):
        text(ax, view, sphere(ph, degrees(L1 + (L2 - L1) * b)), '$mw$', 0, -0.11, color=ORANGE)
    X, Y, _ = view(orb(pi / 2))
    ax.annotate('turning point', xy=(X[0], Y[0] + 0.03), xytext=(X[0] - 0.62, Y[0] + 0.20), ha='center', va='center',
                fontsize=8.5, arrowprops=dict(arrowstyle='-', color=INK, lw=0.4, shrinkA=1, shrinkB=2))
    for a_, p_ in zip(axes, 'ab'): a_.text(-0.06, 0.03, f'{p_})', transform=a_.transAxes, va='bottom')
    fig.subplots_adjust(hspace=0.03, left=0.05, right=0.97, top=0.995, bottom=0.005)
    save(fig, 'fig_geometry', dpi=600)


if __name__ == '__main__':
    fig_geometry()
