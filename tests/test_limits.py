"""The analytic limits of the ECQF family: energies and B(E2) values.

Closed forms used here (N = boson number, e_B^2 units, chi_T = chi of the limit):

  U(5)  : E(n_d) = n_d * eps          B(2_1->0_1) = N
          B(4_1->2_1)/B(2_1->0_1) = 2(N-1)/N
  SU(3) : E ~ L(L+1)                  B(2_1->0_1) = (2N)(2N+3)/10
          B(4_1->2_1)/B(2_1->0_1) = (10/7)(2N-2)(2N+5)/[(2N)(2N+3)]
  O(6)  : E(4_1)/E(2_1) = 2.5         B(2_1->0_1) = N(N+4)/5
          B(4_1->2_1)/B(2_1->0_1) = (10/7)(N-1)(N+5)/[N(N+4)]

Each closed form is checked at two boson numbers (N = 7 and N = 9) so that the
N dependence itself is tested, not a single number.
"""
import pytest

from ibm1_toolkit import be2_table


def ratios(lab, N):
    e0 = lab["0_1"]["E"]
    e2 = lab["2_1"]["E"] - e0
    return {k: (lab[k]["E"] - e0) / e2 for k in
            ("4_1", "6_1", "8_1", "10_1", "0_2", "2_2")}


# ------------------------------------------------------------------ U(5)
@pytest.mark.parametrize("N", [7, 9])
def test_u5_energies(limits, N):
    _, lab, _ = limits[N]["U(5)"]
    r = ratios(lab, N)
    assert r["4_1"] == pytest.approx(2.0, abs=1e-12)
    assert r["0_2"] == pytest.approx(2.0, abs=1e-12)
    assert r["2_2"] == pytest.approx(2.0, abs=1e-12)
    assert r["6_1"] == pytest.approx(3.0, abs=1e-12)
    assert lab["3_1"]["E"] - lab["0_1"]["E"] == pytest.approx(3.0, abs=1e-12)


@pytest.mark.parametrize("N", [7, 9])
def test_u5_be2(limits, N):
    sp, lab, Q0 = limits[N]["U(5)"]
    b = be2_table(lab, Q0, [("2_1", "0_1"), ("4_1", "2_1"), ("6_1", "4_1"),
                            ("0_2", "2_1"), ("2_2", "0_1")])
    assert b["2_1->0_1"] == pytest.approx(N, rel=1e-12)
    assert b["4_1->2_1"] / b["2_1->0_1"] == pytest.approx(2 * (N - 1) / N, rel=1e-10)
    assert b["0_2->2_1"] / b["2_1->0_1"] == pytest.approx(2 * (N - 1) / N, rel=1e-10)
    assert b["2_2->0_1"] == pytest.approx(0.0, abs=1e-30)   # Delta n_d = 2


# ------------------------------------------------------------------ SU(3)
@pytest.mark.parametrize("N", [7, 9])
def test_su3_energies(limits, N):
    _, lab, _ = limits[N]["SU(3)"]
    r = ratios(lab, N)
    assert r["4_1"] == pytest.approx(20.0 / 6.0, rel=1e-10)   # L(L+1) band
    assert r["6_1"] == pytest.approx(42.0 / 6.0, rel=1e-10)
    assert r["8_1"] == pytest.approx(72.0 / 6.0, rel=1e-10)
    assert r["10_1"] == pytest.approx(110.0 / 6.0, rel=1e-10)
    # beta band head, (lambda, mu) = (2N-4, 2): Casimir difference / E(2_1)
    c2_ground = (2 * N) ** 2 + 3 * (2 * N)
    lam, mu = 2 * N - 4, 2
    c2_beta = lam ** 2 + mu ** 2 + lam * mu + 3 * lam + 3 * mu
    # E(2_1) = (3/4) * 6 = 4.5 for H = -Q.Q in the SU(3) limit
    assert r["0_2"] == pytest.approx((c2_ground - c2_beta) / 4.5, rel=1e-9)


@pytest.mark.parametrize("N", [7, 9])
def test_su3_be2(limits, N):
    _, lab, Q0 = limits[N]["SU(3)"]
    b = be2_table(lab, Q0, [("2_1", "0_1"), ("4_1", "2_1"), ("6_1", "4_1")])
    assert b["2_1->0_1"] == pytest.approx((2 * N) * (2 * N + 3) / 10.0, rel=1e-12)
    assert b["4_1->2_1"] / b["2_1->0_1"] == pytest.approx(
        (10.0 / 7.0) * (2 * N - 2) * (2 * N + 5) / ((2 * N) * (2 * N + 3)), rel=1e-10)


# ------------------------------------------------------------------ O(6)
@pytest.mark.parametrize("N", [7, 9])
def test_o6_energies(limits, N):
    _, lab, _ = limits[N]["O(6)"]
    r = ratios(lab, N)
    assert r["4_1"] == pytest.approx(2.5, abs=1e-12)
    assert r["2_2"] == pytest.approx(2.5, abs=1e-12)     # degenerate with 4_1
    assert r["6_1"] == pytest.approx(4.5, abs=1e-12)
    assert r["0_2"] == pytest.approx(4.5, abs=1e-12)     # degenerate with 6_1
    assert r["8_1"] == pytest.approx(7.0, abs=1e-12)
    assert r["10_1"] == pytest.approx(10.0, abs=1e-12)
    assert lab["0_1"]["dim"] == 1


@pytest.mark.parametrize("N", [7, 9])
def test_o6_be2(limits, N):
    _, lab, Q0 = limits[N]["O(6)"]
    b = be2_table(lab, Q0, [("2_1", "0_1"), ("4_1", "2_1"), ("6_1", "4_1"),
                            ("2_2", "0_1")])
    assert b["2_1->0_1"] == pytest.approx(N * (N + 4) / 5.0, rel=1e-12)
    assert b["4_1->2_1"] / b["2_1->0_1"] == pytest.approx(
        (10.0 / 7.0) * (N - 1) * (N + 5) / (N * (N + 4)), rel=1e-10)
    assert b["2_2->0_1"] / b["2_1->0_1"] == pytest.approx(0.0, abs=1e-30)


def test_o6_large_n_trend(limits):
    """The (4->2)/(2->0) ratio approaches 10/7 = 1.43 as N grows."""
    r = []
    for N in (7, 9):
        _, lab, Q0 = limits[N]["O(6)"]
        b = be2_table(lab, Q0, [("2_1", "0_1"), ("4_1", "2_1")])
        r.append(b["4_1->2_1"] / b["2_1->0_1"])
    assert r[1] > r[0]                      # monotone approach
    assert abs(r[1] - 10.0 / 7.0) < abs(r[0] - 10.0 / 7.0)


def test_be2_odd_sum_raises():
    """A rank-2 tensor has no M = 0 element for odd Li + Lf; be2 must say so
    instead of returning zero."""
    import numpy as np
    from ibm1_toolkit import be2
    v = np.eye(2)[0]
    with pytest.raises(ValueError):
        be2(v, 3, v, 2, np.eye(2))
    with pytest.raises(ValueError):
        be2(v, 2, v, 3, np.eye(2))


def test_be2_zero_for_forbidden_even_transition(limits):
    """An even Li + Lf transition can still vanish by a selection rule."""
    _, lab, Q0 = limits[7]["U(5)"]
    b = be2_table(lab, Q0, [("2_2", "0_1")])
    assert b["2_2->0_1"] == pytest.approx(0.0, abs=1e-30)
