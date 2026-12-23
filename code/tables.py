"""LaTeX tables of the paper, written to ../figures."""
import json
from math import gcd, degrees, acos
import crossovers as cx
from figstyle import DATADIR, FIGDIR


def table_criticals(kmax=9):
    lines = []
    for k in range(2, kmax + 1):
        for m in range(1, k):
            if gcd(k, m) != 1:
                continue
            crit = cx.critical_values(k, m)
            ent = []
            for cs, w, kind in crit:
                v = degrees(acos(cs))
                if kind == 'equator':
                    ent.append(rf'{v:.3f}$^{{\rm a}}$')
                elif kind == 'fold':
                    ent.append(f'{v:.3f}')
                elif kind == 'polar':
                    ent.append(r'90$^{\rm b}$')
            Lmin, Lmax = k - m - 1, k + m - 1
            lines.append(rf'{k}:{m} & {Lmin} & {Lmax} & ' + ', '.join(ent) + r' \\')
    half = (len(lines) + 1) // 2
    left, right = lines[:half], lines[half:]
    out = []
    for j, l in enumerate(left):
        r = right[j] if j < len(right) else r' & & & \\'
        out.append(l[:-3].rstrip() + ' & ' + r)
    open(FIGDIR / 'table_merged.tex', 'w').write('\n'.join(out) + '\n')


def table_example(k=7, m=3, inc=70.0):
    """Rows of the worked example: zeros, time between passes, latitude, crossing angle."""
    import numpy as np
    r = np.array(cx.roots(k, m, np.cos(np.radians(inc))))
    out = []
    for w in r[r <= np.pi / 2 + 1e-12]:
        lat = np.degrees(np.arcsin(np.sin(np.radians(inc)) * abs(np.cos(k * w))))
        lat = 0.0 if lat < 1e-9 else lat
        mid = abs(w - np.pi / 2) < 1e-12
        z = f'{np.degrees(w):.0f}' if mid else f'{np.degrees(w):.2f}, {180 - np.degrees(w):.2f}'
        t = f'{m * w / np.pi:.3f}' if mid else f'{m * w / np.pi:.3f}, {m * (1 - w / np.pi):.3f}'
        out.append(rf"{z} & {t} & {'0' if lat == 0 else rf'$\pm{lat:.2f}$'} & "
                   rf"{float(cx.crossing_angle_deg(k, m, inc, lat)):.1f} & {k if mid else 2 * k} \\")
    open(FIGDIR / 'table_example.tex', 'w').write('\n'.join(out) + '\n')


def table_missions():
    """Rows of the performance table, from data/missions.json (written by verify.py)."""
    import json
    rows = {r['name']: r for r in json.load(open(DATADIR / 'missions.json'))}
    sig = lambda x: f'{x:.2f}' if x < 0.995 else (f'{x:.1f}' if x < 9.95 else f'{round(x, -1 if x >= 100 else 0):.0f}')
    out = []
    for label, key in [('Example', '7:3'), ('Example', '24:7'), ('TOPEX/Poseidon, Jason', 'TOPEX/Jason'),
                       ('Sentinel-3', 'Sentinel-3'), ('ICESat-2', 'ICESat-2')]:
        r = rows[key]
        out.append(rf"{label} & {r['k']}:{r['m']} & {r['inc']:.2f} & {r['L']} & {r['N']:,} & "
                   rf"{sig(1e3 * r['t_eig'])} & {sig(1e3 * r['t_interval'])} \\")
    open(FIGDIR / 'table_missions.tex', 'w').write('\n'.join(out) + '\n')
    print('  ICESat-2, all crossovers with coordinates: %.2f s' % rows['ICESat-2']['t_all'])
    # numbers quoted in the running text, so that they always match the last run
    checks = json.load(open(DATADIR / 'checks.json'))
    with open(FIGDIR / 'numbers.tex', 'w') as fh:
        fh.write('\\newcommand{\\ICESatAllTime}{%.2f}\n' % rows['ICESat-2']['t_all'])
        for name, value in checks.items():
            fh.write('\\newcommand{\\%s}{%s}\n' % (name, f'{value:,}'))


if __name__ == '__main__':
    table_criticals()
    table_example()
    table_missions()
