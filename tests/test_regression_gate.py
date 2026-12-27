"""Regression against the verification table of the original research engine.

The numbers below are the ones the research verification run reported for the
IBM-1-CM E2 gate at N = 7 with the reference parameter set P_GATE and the
boson charge e_B = 0.15 used there.  They are stored as the report gives them
(absolute B(E2) with that e_B); the package works in units of e_B^2, so the
check divides by e_B^2.

This pins the package to the engine it came from.  A change in any operator
convention will break these numbers.
"""
import pytest

from ibm1_toolkit import label_states, states_of
from ibm1_toolkit.cm import CMHamiltonian, P_GATE

E_B = 0.15   # boson charge used by the reference run

REPORT = {
    ("2_1", "0_1"): 0.35821297,
    ("4_1", "2_1"): 0.50302571,
    ("2_2", "0_1"): 0.012331183,
    ("2_2", "0_2"): 0.065708422,
    ("2_3", "0_1"): 0.0026371447,
    ("2_2", "2_1"): 0.089951184,
    ("4_1", "2_2"): 0.00022161145,
    ("2_3", "0_2"): 0.17314792,
    ("2_3", "4_1"): 0.018612238,
    ("2_3", "2_1"): 0.00014191038,
    ("2_4", "2_1"): 0.00063413969,
    ("6_1", "4_1"): 0.52566388,
}


@pytest.fixture(scope="module")
def gate():
    cm = CMHamiltonian(7, P_GATE)
    H, T, L2 = cm.full(dict(P_GATE, omega=0.0))
    sts = states_of(0.5 * (H + H.T), L2)
    lab = label_states([s for s in sts if cm.config_weight(s["vec"]) > 0.5])
    return cm, T, lab


@pytest.mark.parametrize("key", sorted(REPORT))
def test_report_be2_values(gate, key):
    cm, T, lab = gate
    i, f = key
    got = cm.be2(lab, T, i, f) * E_B ** 2
    assert got == pytest.approx(REPORT[key], rel=2e-7)


def test_report_limits_at_n7():
    """U(5) and SU(3) anchors as printed by the verification run."""
    from ibm1_toolkit import Space, hamiltonian_dense, be2_table
    sp = Space(7)
    L2 = sp.dense(sp.l2())
    u5 = label_states(states_of(hamiltonian_dense(sp, 1.0, 0.0, 0.0), L2))
    b = be2_table(u5, sp.dense(sp.qop(0, 0.0)), [("2_1", "0_1"), ("4_1", "2_1")])
    assert b["2_1->0_1"] == pytest.approx(7.0, rel=1e-12)
    assert b["4_1->2_1"] / b["2_1->0_1"] == pytest.approx(1.714286, rel=1e-6)
