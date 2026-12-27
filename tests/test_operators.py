"""Operator-level checks: dimensions, hermiticity, commutation, chi -> -chi."""
import numpy as np
import pytest

from ibm1_toolkit import Space, LIMITS, hamiltonian_dense, SU3_CHI


def test_dimensions(spaces):
    assert spaces[7].D == 792          # C(12,5)
    assert spaces[9].D == 2002         # C(14,5)
    assert spaces[7].n0 == 72
    assert spaces[9].n0 == 148


def test_operators_are_hermitian(spaces):
    sp = spaces[7]
    for op in (sp.ND, sp.qq(0.0), sp.qq(SU3_CHI), sp.l2()):
        d = (op - op.T.conj())
        assert (abs(d).max() if d.nnz else 0.0) == pytest.approx(0.0, abs=1e-12)


def test_hamiltonian_commutes_with_L2(spaces):
    sp = spaces[7]
    L2 = sp.dense(sp.l2())
    for tag, (eps, kappa, chi) in LIMITS.items():
        H = hamiltonian_dense(sp, eps, kappa, chi)
        assert np.abs(H @ L2 - L2 @ H).max() == pytest.approx(0.0, abs=1e-11), tag


def test_chi_mirror_symmetry(spaces):
    """The ECQF spectrum is even in chi (a known property of the family)."""
    sp = spaces[7]
    a = np.sort(np.linalg.eigvalsh(hamiltonian_dense(sp, 0.0, -1.0, SU3_CHI)))
    b = np.sort(np.linalg.eigvalsh(hamiltonian_dense(sp, 0.0, -1.0, -SU3_CHI)))
    assert np.abs(a - b).max() == pytest.approx(0.0, abs=1e-10)


def test_pair_operators_are_adjoint(spaces):
    """pair_annihilate is the hermitian conjugate of pair_create (N=7 -> 9)."""
    A, B = spaces[7], spaces[9]
    cr = A.pair_create()
    an = B.pair_annihilate()
    # cr: |7> -> |9>; an: |9> -> |7>.  Check <9|cr|7> = <7|an|9>.
    worst = 0.0
    for key, coldict in cr.items():
        for col, val in coldict.items():
            back = an.get(A.states[col], {}).get(B.index[key], 0.0)
            worst = max(worst, abs(back - val))
    assert worst == pytest.approx(0.0, abs=1e-12)
