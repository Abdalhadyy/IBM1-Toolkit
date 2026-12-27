"""Clebsch-Gordan / 3j conventions (the numbers quoted in the verification table)."""
import math

import pytest

from ibm1_toolkit import cg, wigner3j


def test_cg_known_values():
    assert cg(2, 0, 2, 0, 0, 0) ** 2 == pytest.approx(0.2, abs=1e-14)      # <2 0 2 0|0 0>^2 = 1/5
    assert cg(2, 0, 2, 0, 2, 0) ** 2 == pytest.approx(2.0 / 7.0, abs=1e-14)


def test_cg_orthogonality():
    s = sum(cg(2, 0, 2, 0, J, 0) ** 2 for J in (0, 2, 4))
    assert s == pytest.approx(1.0, abs=1e-14)


def test_cg_selection_rules():
    assert cg(2, 0, 2, 0, 6, 0) == 0.0        # J > j1 + j2
    assert cg(2, 0, 2, 0, 1, 0) == 0.0        # odd J from 2 x 2 at M = 0
    assert cg(2, 1, 2, 1, 4, 2) != 0.0


def test_wigner3j_symmetry():
    # odd permutation of columns multiplies by (-1)^(j1+j2+j3)
    a = wigner3j(2, 2, 1, 0, 1, -1)
    b = wigner3j(2, 2, 1, 1, 0, -1)        # two columns swapped, j1+j2+j3 = 5
    assert a == pytest.approx(-b, abs=1e-14)
    c = wigner3j(2, 1, 2, 1, -1, 0)        # cyclic permutation
    assert a == pytest.approx(c, abs=1e-14)


def test_full_rotation_sum_rule():
    # sum over M of <2 m 2 M-m | J M>^2 = 1 for each J, M
    for J in (0, 2, 4):
        for M in range(-J, J + 1):
            s = sum(cg(2, m, 2, M - m, J, M) ** 2 for m in range(-2, 3)
                    if -2 <= M - m <= 2)
            assert s == pytest.approx(1.0, abs=1e-12)
