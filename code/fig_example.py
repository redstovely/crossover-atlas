"""Worked example: the 7:3 track at 70 deg and its three fundamental crossovers."""
import numpy as np
import crossovers as cx
from figstyle import *
from fig_globes import land_mask


def fig_example(k=7, m=3, inc=70.0):
    la, lo, W, _ = cx.crossovers(k, m, inc)
    assert len(la) == 35
    lats = np.array(sorted(set(np.round(np.abs(la), 6)), reverse=True)); assert len(lats) == 3
    fam = np.argmin(np.abs(lats[None] - np.abs(la)[:, None]), 1)
    cols, marks = [BLUE, GREEN, BLUE], ['o', 's', '^']      # colors: event at which they are born
    sec = 360.0 / k; a0 = -0.75 * sec
    inside = (la > -1e-9) & (np.mod(lo - a0, 360) < sec)
    assert sorted(fam[inside]) == [0, 1, 2]
    fig, ax = plt.subplots(figsize=(W_COL, 2.1))
    mask, _ = land_mask()
    ax.imshow(np.where(mask[..., None], np.array([0.925, 0.91, 0.875]), 1.0), extent=(-180, 180, -90, 90),
              origin='lower', aspect='auto', zorder=0, interpolation='antialiased')
    ax.fill_between([a0, a0 + sec], 0, 90, color='#8fa9ba', alpha=0.6, lw=0, zorder=1)
    _, lat, lon = cx.track(k, m, inc, 1440)
    brk = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
    for x, y in zip(np.split(lon, brk), np.split(lat, brk)): ax.plot(x, y, color='#4a4a4a', lw=0.6, zorder=2)
    for f in range(3):
        s = (fam == f) & ~inside
        ax.plot(lo[s], la[s], marks[f], ms=3.1, mfc='white', mec=cols[f], mew=0.8, zorder=3, clip_on=False)
        s = (fam == f) & inside
        ax.plot(lo[s], la[s], marks[f], ms=5.2, mfc=cols[f], mec='white', mew=0.5, zorder=4)
        ax.annotate(f'{lats[f]:.2f} deg' if lats[f] > 0 else 'Equator', (lo[s][0], la[s][0]), xytext=(-6, -9) if f == 0 else (6, 5),
                    textcoords='offset points', fontsize=8, zorder=6, va='center', ha='right' if f == 0 else 'left',
                    bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.85))
    ax.annotate('', xy=(a0 + sec, 82), xytext=(a0, 82), arrowprops=dict(arrowstyle='<|-|>', color=INK, lw=0.6, mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.text(a0 + sec + 6, 81, r'$360/k$ deg', fontsize=8, va='center', bbox=dict(fc='white', ec='none', pad=0.4, alpha=0.85))
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90); ax.set_xticks(np.arange(-180, 181, 60)); ax.set_yticks(np.arange(-90, 91, 30))
    ax.set_xlabel('Longitude, deg'); ax.set_ylabel('Latitude, deg')
    fig.subplots_adjust(left=0.135, right=0.965, top=0.985, bottom=0.165)
    save(fig, 'fig_example', dpi=600)


if __name__ == '__main__':
    fig_example()
