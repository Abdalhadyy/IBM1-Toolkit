import numpy as np
import pytest

from ibm1_toolkit import (LIMITS, Space, be2, be2_odd, hamiltonian_dense,
                          label_states, states_of)
from ibm1_toolkit.cm import CMHamiltonian, P_GATE
from ibm1_toolkit.geom import l_of_tau


def test_mixed_hamiltonian_commutes_with_l2():
    H, _, L2 = CMHamiltonian(3).full(dict(P_GATE, omega=0.25))
    assert np.abs(H @ L2 - L2 @ H).max() < 1e-10


def test_o5_multiplet_dimensions():
    for t in range(10):
        dim = (t + 1) * (t + 2) * (2 * t + 3) // 6
        assert sum(2 * L + 1 for L in l_of_tau(t)) == dim


def test_be2_odd():
    sp = Space(5)
    eps, kappa, chi = LIMITS["O(6)"]
    lab = label_states(states_of(hamiltonian_dense(sp, eps, kappa, chi),
                                 sp.dense(sp.l2())))
    Q0 = sp.dense(sp.qop(0, chi))
    a, b = lab["4_1"]["vec"], lab["2_1"]["vec"]
    assert be2_odd(a, 4, b, 2, [(sp, chi)]) == pytest.approx(be2(a, 4, b, 2, Q0))
    c, d = lab["3_1"]["vec"], lab["2_2"]["vec"]
    with pytest.raises(ValueError):
        be2(c, 3, d, 2, Q0)
    assert be2_odd(c, 3, d, 2, [(sp, chi)]) > 0.1
