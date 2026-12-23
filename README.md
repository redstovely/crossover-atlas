# Crossover Atlas

[![verify](https://github.com/redstovely/crossover-atlas/actions/workflows/ci.yml/badge.svg)](https://github.com/redstovely/crossover-atlas/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24169522.svg)](https://doi.org/10.5281/zenodo.24169522)

How many times does a satellite ground track cross itself?

![The 13:5 ground track at four inclinations](docs/globes.png)

A track that repeats after `k` revolutions and `m` nodal days has `N = k·L` crossovers. This package gives `L`
exactly for every coprime `(k, m)` and every inclination, and computes every crossover. It is the companion code,
data and interactive tool of

> R. Vázquez, E. Tesón and A. Montero Miñán, *Exact Crossover Counts and Critical Inclinations of Repeat Ground
> Tracks* (manuscript).

**Live tool:** <https://redstovely.github.io/crossover-atlas/>

## Quick start

```bash
pip install git+https://github.com/redstovely/crossover-atlas
```

```python
import crossovers as cx

lat, lon, w, s = cx.crossovers(127, 10, 66.0)     # TOPEX/Poseidon: 14,732 crossovers
cx.crossover_count(1387, 91, 92.0)                # ICESat-2: 2,048,599
cx.critical_inclinations_deg(7, 3)                # where the count changes: 64.62 (equator), 88.27 deg (fold)
cx.site_inclinations(15, 1, 37.4)                 # the 14 inclinations with a crossover at latitude 37.4 deg
```

The high-level functions take the inclination in degrees. The low-level ones (`L_theory`, `L_explicit`, `roots`,
`roots_eig`) take its cosine, `c`. Invalid input raises `ValueError`.

## What the count does

![Latitude of the crossovers and value of L against inclination](docs/bifurcation.png)

As the inclination grows, crossovers are created and never destroyed. New ones appear only at critical inclinations:
at the equator or at the turning latitude (green), in pairs where a northbound and a southbound pass become tangent
(orange), and through the poles (purple).

## Files

| File | Purpose |
|---|---|
| `code/crossovers.py` | the library: counting law, critical inclinations, two root finders, crossover coordinates |
| `code/sso.py` | catalogue of repeat sun-synchronous orbits, `data/sso_catalogue.csv` |
| `code/verify.py` | verification suite (about half a minute); writes its log to `out/` |
| `code/figures.py` | figures and numerical tables of the paper, into `figures/` (not committed); one module `fig_*.py` per figure |
| `data/` | results quoted in the paper (`verification_log.txt`, `checks.json`, `missions.json`, timings on an Apple M1 Max), catalogue (altitudes in km, inclinations in deg), coastline |
| `code/check_tool.py` | the JavaScript core of `index.html` against `crossovers.py` (needs Node.js) |
| `index.html` | the interactive tool: one self-contained file, no installation, no network access. `#k=15&m=1&i=50.254&site=37.4,-6` in the address opens a given case |
| `tests/` | fast tests |

## Reproducing the paper

```bash
git clone https://github.com/redstovely/crossover-atlas && cd crossover-atlas
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests
python code/sso.py && python code/verify.py && python code/figures.py && python code/check_tool.py
```

`requirements.txt` pins the versions used for the paper (Python 3.12); the suite also passes with numpy 1.26 to 2.5,
scipy 1.11 to 1.18, and Python 3.12 to 3.14. Every check in the log must read `PASS`. The
suite compares the law with a brute-force search for the self-intersections of the track that uses nothing but its
definition, and with counts published by other authors. The timings in `data/missions.json` depend on the machine.

## Scope

Circular orbits with constant nodal rates (Kepler or secular J2). `verify.py` also measures what a small eccentricity
does to the count. An earlier version with exploratory scripts for eccentric orbits is kept at the tag
[`july-2026`](https://github.com/redstovely/crossover-atlas/tree/july-2026).

## Citing and license

See `CITATION.cff`; all releases are archived at <https://doi.org/10.5281/zenodo.24169522>. MIT license. The coastline
in `data/coastline.csv` and in the tool derives from [Natural Earth](https://www.naturalearthdata.com/) (public
domain).
