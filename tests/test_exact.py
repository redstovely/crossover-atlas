"""Exact root counts in rational arithmetic (Sturm sequences, sympy).

Independent of crossovers.py up to the comparison, and valid at exactly the
critical inclinations whose cosine is rational, where no floating-point count
is reliable: pitchforks and cusps (m/k, k/m), 90 deg, and the 3:2 fold (1/9).
"""
from math import gcd

import pytest

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'code'))
import crossovers as cx  # noqa: E402

sympy = pytest.importorskip('sympy')
x = sympy.symbols('x')


def exact_count(k, m, c):
    """Distinct zeros of E(., c) in (0, pi): roots in (-1, 1) of
    (1-c) U_{k+m-1}(x) + sgn(k-m) (1+c) U_{|k-m|-1}(x), x = cos w."""
    U = lambda n: sympy.chebyshevu(n, x)
    p = sympy.Poly((1 - c) * U(k + m - 1) + (1 if k > m else -1) * (1 + c) * U(abs(k - m) - 1), x)
    ends = sum(1 for e in (-1, 1) if p.eval(e) == 0)
    return p.count_roots(-1, 1) - ends


def test_exact_counts():
    R, n = sympy.Rational, 0
    for k in range(1, 10):
        for m in range(1, 10):
            if k == m or gcd(k, m) != 1:
                continue
            cs = [R(0), R(min(k, m), max(k, m)), R(1, 3), R(-2, 5), R(9, 10)]
            if (k, m) == (3, 2):
                cs += [R(1, 9), R(1, 9) + R(1, 10**9), R(1, 9) - R(1, 10**9)]
            for c in cs:
                assert exact_count(k, m, c) == cx.L_theory(k, m, float(c)) == len(cx.roots(k, m, float(c))), (k, m, c)
                n += 1
    assert n > 200
