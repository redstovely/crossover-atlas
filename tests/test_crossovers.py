"""Fast checks (a few seconds).  The full suite is code/verify.py."""
import os
import sys
from math import acos, cos, degrees, pi, radians

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import crossovers as cx  # noqa: E402


def test_published_counts():
    for k, m, inc, n in [(7, 3, 70, 35), (24, 7, 55, 384), (13, 4, 83, 156),
                         (14, 5, 110, 252), (19, 3, 81, 323),
                         (127, 10, 66.0, 14732), (385, 27, 98.65, 158235)]:
        assert k * cx.L_theory(k, m, cos(radians(inc))) == n
        assert len(cx.crossovers(k, m, inc)[0]) == n


def test_number_of_fold_inclinations():
    for k in range(2, 30):
        for m in range(1, 30):
            if k == m or np.gcd(k, m) != 1:
                continue
            folds = [c for c, _, kind in cx.critical_values(k, m) if kind == 'fold']
            assert len(folds) == (m // 2 if k > m else (k - 1) // 2)
            assert all(c < min(m / k, k / m) for c in folds)


def test_eigenvalue_method_agrees():
    for k, m, inc in [(7, 3, 70), (8, 3, 95), (3, 8, 75), (24, 7, 55), (127, 10, 66.0)]:
        c = cos(radians(inc))
        a, b = np.array(cx.roots(k, m, c)), cx.roots_eig(k, m, c)
        assert len(a) == len(b) and np.abs(a - b).max() < 1e-10


def test_pitchfork_19_3():
    ip = degrees(acos(3 / 19))
    assert 19 * cx.L_theory(19, 3, 3 / 19) == 285
    assert len(cx.roots(19, 3, 3 / 19)) == 15
    assert 19 * cx.L_theory(19, 3, cos(radians(ip + 0.01))) == 323


def test_exactly_critical_inclinations():
    # equatorial pitchfork, cusp and fold: no spurious zeros at the critical value
    assert len(cx.roots(7, 3, 3 / 7)) == cx.L_theory(7, 3, 3 / 7) == 3
    assert len(cx.roots(2, 3, 2 / 3)) == cx.L_theory(2, 3, 2 / 3) == 0
    assert len(cx.roots_eig(2, 3, 2 / 3)) == 0
    assert len(cx.roots(3, 2, 1 / 9)) == cx.L_theory(3, 2, 1 / 9) == 2


def test_one_to_one_and_polar():
    for c in (0.8, 0.0, -0.5):
        assert cx.roots(1, 1, c) == [pi / 2] and cx.L_theory(1, 1, c) == 1
    lat = cx.crossovers(8, 3, 90.0)[0]
    assert len(lat) == 72 and int(np.sum(np.abs(lat) > 90 - 1e-6)) == 56


def test_crossover_meridians():
    # crossovers lie on 2k meridians pi/k apart, at every inclination (King, 1975)
    for k, m, inc in [(7, 3, 70.0), (8, 3, 95.0), (3, 8, 75.0), (24, 7, 55.0)]:
        lon = cx.crossovers(k, m, inc)[1]
        r = lon * 2 * k / 180.0
        assert np.abs(r - np.round(r)).max() < 1e-9
        assert np.all(np.mod(np.round(r), 2) == (k - m) % 2)


def test_explicit_count_equals_counting_law():
    for k, m in [(7, 3), (8, 3), (3, 8), (13, 5), (9, 8), (8, 9), (2, 1), (1, 2), (127, 10)]:
        for inc in np.arange(0.7, 180, 1.3):
            c = cos(radians(inc))
            assert cx.L_explicit(k, m, c) == cx.L_theory(k, m, c), (k, m, inc)


def test_count_never_decreases():
    for k, m in [(13, 5), (8, 3), (3, 8), (9, 7), (7, 9)]:
        L = [cx.L_theory(k, m, cos(radians(x))) for x in np.arange(0.5, 180, 0.25)]
        assert all(b >= a for a, b in zip(L[:-1], L[1:]))
        assert L[0] == abs(k - m) - 1 and L[-1] == k + m - 1


def test_site_inclinations():
    # k-1 inclinations place a crossover at a given latitude, for k > m
    for k, m, lat in [(15, 1, 37.4), (8, 3, 20.0), (9, 7, 60.0), (2, 1, 10.0)]:
        sol = cx.site_inclinations(k, m, lat)
        assert len(sol) == k - 1
        for inc, w in sol:
            assert lat < inc < 180 - lat and 0 < w < pi
            assert abs(cx.E(w, k, m, cos(radians(inc)))) < 1e-9
            assert np.abs(np.abs(cx.crossovers(k, m, inc)[0]) - lat).min() < 1e-6


def test_icesat2_published_count():
    # Neuenschwander et al., Remote Sensing 17 (2025) 1159: 239,951 crossovers
    # per 91-day cycle between 70 S and 75 N
    lat = cx.crossovers(1387, 91, 92.0)[0]
    assert int(np.sum((lat > -70) & (lat < 75))) == 239951


@pytest.mark.parametrize('k, m', [(6, 4), (0, 1), (-7, 3), (7.0, 3), (3, 3)])
def test_invalid_pairs_are_rejected(k, m):
    for f in (lambda: cx.L_theory(k, m, 0.3), lambda: cx.roots(k, m, 0.3), lambda: cx.roots_eig(k, m, 0.3),
              lambda: cx.critical_values(k, m), lambda: cx.crossovers(k, m, 70.0), lambda: cx.track(k, m, 70.0)):
        with pytest.raises(ValueError):
            f()


def test_invalid_inclinations_are_rejected():
    for inc in (0, 180, -5, 200, float('nan')):
        with pytest.raises(ValueError):
            cx.crossovers(7, 3, inc)
    for c in (1, -1, 70, float('nan')):          # degrees passed where a cosine is expected
        for f in (cx.L_theory, cx.L_explicit, cx.roots, cx.roots_eig):
            with pytest.raises(ValueError):
                f(7, 3, c)


def test_eigenvalue_method_next_to_a_fold():
    # nearly double complex eigenvalues used to be accepted as real roots
    for k, m, c in [(314, 163, cos(radians(89.9))), (239, 322, cos(radians(87.4756))), (7, 1, 1 / 7), (5, 3, 3 / 5)]:
        assert len(cx.roots_eig(k, m, c)) == cx.L_theory(k, m, c) == len(cx.roots(k, m, c)), (k, m, c)


def test_reference_node_longitude_is_in_degrees():
    a, b = cx.crossovers(7, 3, 70.0)[1], cx.crossovers(7, 3, 70.0, lam0_deg=10.0)[1]
    assert np.allclose((b - a + 180) % 360 - 180, 10.0)


def test_sso_catalogue():
    import sso
    a, inc = sso.solve(143, 10)
    assert abs(a - sso.RE - 786.12) < 0.01 and abs(inc - 98.5446) < 1e-4
    alt, day = sso.repeat_orbit(143, 10, inc)
    assert abs(alt - (a - sso.RE)) < 1e-6 and abs(day - 24) < 1e-6      # sun-synchronous: a nodal day is a solar day
    assert len(sso.catalogue()[0]) == 329
