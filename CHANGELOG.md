# Changelog

## 2.0.0 (2026-12-23)

Library
- New functions: `crossover_count`, `L_explicit` (the count from `k`, `m` and the inclination alone), `f_max`,
  `offset`, `site_inclinations` (every inclination that places a crossover over a given latitude),
  `crossing_angle_deg`, and `sso.repeat_orbit` (altitude and nodal day of a k:m orbit).
- Fixed: `roots_eig` could return two spurious roots close to a tangency for large `k` and `m`, and one at exactly
  an equatorial pitchfork. Its result is now compared with the counting law.
- Changed: input is validated. A pair that is not coprime, an inclination outside (0, 180) deg, NaN, or an angle
  passed where a cosine is expected raises `ValueError`; some of these used to return a wrong number.
- Changed: the longitude of the reference node is `lam0_deg`, in degrees (it was `lam0`, in radians).
- Installable with `pip`.

Interactive tool
- New interface: globe, flat map and polar views, satellite in motion, crossovers colored by the event at which they
  are born, latitude of the crossovers against inclination, crossovers over a site, map of all repeat tracks.
- `k` and `m` up to 200 (it was 60), links that keep the state, keyboard control, dark and light themes.

Verification
- New checks: explicit count, distinct tangency inclinations, universal limit, crossovers over a site, counts
  published by other authors (ICESat-2 among them), small eccentricities, exact root counts in rational arithmetic.
- The second derivative of the crossover locus is now tested by finite differences (the old check could not fail).
- `verify.py` writes to `out/`; the results quoted in the paper stay in `data/` (`--record` replaces them).
- Scripts run from any directory. Continuous integration covers the pinned and the latest dependencies, the figures,
  and the catalogue, and also runs monthly.

## 1.0.0 (2026-11-12)

- Circular-case package: counting law, critical inclinations, eigenvalue and bracketing root finders,
  crossover coordinates, catalogue of repeat sun-synchronous orbits, interactive tool.
- The solver no longer returns spurious roots at exactly an equatorial or cusp pitchfork.

## july-2026 (tag)

- First public version, which accompanied an earlier draft and included exploratory scripts for eccentric orbits.
