"""The gamma-soft geometric solver: hard-wall limit and the sextic algebra.

Every expected number here is a formula, not a quoted value:

  hard wall (a = b = c = 0):  E(tau,n) = (hbar^2/2B)(x_{n,tau}/beta_M)^2, with
  x_{n,tau} the n-th zero of J_{tau+3/2}.  Excitation energies are differences,
  so R4/2 = (x_{1,2}^2 - x_{1,0}^2)/(x_{1,1}^2 - x_{1,0}^2), etc.

  equal depth (v = a b^2(1 - b^2/beta0^2)^2 written as a b^2 + b b^4 + c b^6):
  b = -2a/beta0^2, c = b^2/(4a), beta0^2 = -2a/b,
  barrier at beta0/sqrt(3) = sqrt(-2a/(3b)), height -8a^2/(27b).
"""
import numpy as np
import pytest

from ibm1_toolkit.geom import (GammaSoftSolver, bessel_zeros, equal_depth_c,
                               beta0, barrier, barrier_height)


def hard_wall_formula(tau, n, beta_max=1.0):
    """(x_{n,tau}/beta_M)^2 for hbar^2/2B = 1."""
    return (bessel_zeros(tau + 1.5, n)[-1] / beta_max) ** 2


def test_bessel_zeros_are_zeros():
    x = bessel_zeros(2.5, 3)
    from scipy.special import jv
    assert np.allclose(jv(2.5, x), 0.0, atol=1e-10)
    assert np.all(np.diff(x) > 0)


def test_hard_wall_is_the_bessel_spectrum():
    """a = b = c = 0: every eigenvalue equals the analytic zero squared."""
    s = GammaSoftSolver(n_max=8)
    for tau in (0, 1, 2, 3):
        w, _, _ = s.levels(tau)
        ref = np.array([hard_wall_formula(tau, n) for n in range(1, 9)])
        assert np.allclose(w, ref, rtol=1e-10, atol=1e-10), tau


def test_hard_wall_ratios():
    """The three gate ratios, from the zero formula."""
    s = GammaSoftSolver(n_max=20)
    r = s.ratios()
    x0 = bessel_zeros(1.5, 1)[0]
    den = bessel_zeros(2.5, 1)[0] ** 2 - x0 ** 2
    assert r["R4/2"] == pytest.approx((bessel_zeros(3.5, 1)[0] ** 2 - x0 ** 2) / den,
                                      rel=1e-9)
    assert r["R0/2"] == pytest.approx((bessel_zeros(1.5, 2)[1] ** 2 - x0 ** 2) / den,
                                      rel=1e-9)
    assert r["R6/2"] == pytest.approx((bessel_zeros(4.5, 1)[0] ** 2 - x0 ** 2) / den,
                                      rel=1e-9)
    # and the numbers the gate report quotes for gate (a)
    assert r["R4/2"] == pytest.approx(2.198591, abs=1e-6)
    assert r["R0/2"] == pytest.approx(3.031365, abs=1e-6)
    assert r["R6/2"] == pytest.approx(3.589817, abs=1e-6)


def test_hard_wall_independent_of_basis_size():
    a = GammaSoftSolver(n_max=6).ratios()
    b = GammaSoftSolver(n_max=24).ratios()
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-12), k


def test_equal_depth_algebra():
    """v(beta0) = 0 and the barrier is the other stationary point."""
    a, b0 = 1000.0, 0.25
    b = -2.0 * a / b0 ** 2
    c = equal_depth_c(a, b)
    s = GammaSoftSolver(a=a, b=b, c=c)
    assert beta0(a, b) == pytest.approx(b0, rel=1e-12)
    assert s.potential(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-12)
    assert s.potential(np.array([b0]))[0] == pytest.approx(0.0, abs=1e-10)
    bb = barrier(a, b)
    assert bb == pytest.approx(b0 / np.sqrt(3.0), rel=1e-12)
    assert barrier_height(a, b) == pytest.approx(-8.0 * a ** 2 / (27.0 * b), rel=1e-14)
    # the barrier is a stationary point of v, the reported one is not
    assert s.potential(np.array([bb]))[0] == pytest.approx(barrier_height(a, b), rel=1e-12)
    eps = 1e-6
    dv = (s.potential(np.array([bb + eps])) - s.potential(np.array([bb - eps])))[0]
    assert abs(dv) < 1e-4


def test_gate_report_example_numbers():
    """a = 1000, b = -32000, c = 256000: barrier at 0.1443, height 9.259 MeV."""
    a, b = 1000.0, -32000.0
    c = equal_depth_c(a, b)
    assert c == pytest.approx(256000.0, rel=1e-12)
    assert beta0(a, b) == pytest.approx(0.25, rel=1e-12)
    assert barrier(a, b) == pytest.approx(0.144337567, rel=1e-8)
    assert barrier_height(a, b) == pytest.approx(9.259259, rel=1e-7)


def test_stiff_well_freezes_beta_and_approaches_o5():
    """A stiff well at beta0 = 0.30: R4/2 -> 2.5 and E(2_1) -> 4/beta0^2."""
    b0, h2 = 0.30, 1.0
    vals = []
    for a in (1e3, 1e4, 1e5, 1e6):
        s = GammaSoftSolver(a=-2.0 * a * b0 ** 2, b=a, c=0.0, hbar2_2B=h2,
                            beta_max=0.6, n_max=60, n_quad=800)
        r = s.ratios()
        rows = s.spectrum()
        e21 = [x[0] for x in rows if (x[1], x[2], x[3]) == (1, 1, 2)][0]
        vals.append((a, r["R4/2"], e21))
    dev = [abs(v[1] - 2.5) for v in vals]
    assert all(dev[i + 1] < dev[i] for i in range(len(dev) - 1))   # monotone
    assert dev[-1] < 0.01                                          # 2.5 reached
    assert vals[-1][2] == pytest.approx(4.0 * h2 / b0 ** 2, rel=0.06)


def test_spectrum_covers_every_tau():
    """l_of_tau is general, so the spectrum is defined for any tau."""
    s = GammaSoftSolver(tau_max=5, n_max=12)
    rows = s.spectrum()
    assert rows
    Ls = {L for _, t, n, L in rows if t == 2}
    assert Ls == {2, 4}          # tau = 2: 4+ and 2+, no 0+
    assert any((t, n, L) == (5, 1, 10) for _, t, n, L in rows)
