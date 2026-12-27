"""The IBM-1-CM space: the omega = 0 gate, the mixing, and the E2 operator.

Gate (from the original docstrings): at omega = 0 each block must reproduce the
standalone IBM-1 spectrum of the verified engine for the same parameters, and
the full-space B(E2) of every transition of the data table must equal the
standalone IBM-1 value.
"""
import numpy as np
import pytest

from ibm1_toolkit import ecqf_spectrum, be2, label_states, states_of
from ibm1_toolkit.cm import CMHamiltonian, P_GATE, P_LIMIT

TRANS = [("2_1", "0_1"), ("4_1", "2_1"), ("2_2", "0_1"), ("2_2", "0_2"),
         ("2_3", "0_1"), ("2_2", "2_1"), ("4_1", "2_2"), ("2_3", "0_2"),
         ("2_3", "4_1"), ("2_3", "2_1"), ("2_4", "2_1"), ("6_1", "4_1")]


@pytest.fixture(scope="module")
def cm():
    return CMHamiltonian(7, P_GATE)


def standalone(N, p, reg=True):
    if reg:
        return ecqf_spectrum(N, p["eps_reg"], p["kappa_reg"], p["chi_reg"])
    return ecqf_spectrum(N + 2, p["eps_intr"], p["kappa_intr"], p["chi_intr"]) + p["Delta"]


@pytest.mark.parametrize("p", [P_GATE, P_LIMIT], ids=["gate", "limits"])
def test_omega0_blocks_match_standalone(cm, p):
    wA, wB = cm.block_spectra(dict(p, omega=0.0))
    assert np.abs(wA - np.sort(standalone(7, p))).max() == pytest.approx(0.0, abs=1e-12)
    assert np.abs(wB - np.sort(standalone(7, p, reg=False))).max() == pytest.approx(0.0, abs=1e-12)


def test_omega0_ground_state_is_the_normal_one(cm):
    p = dict(P_GATE, omega=0.0)
    H = cm.hamiltonian(p)
    assert np.linalg.eigvalsh(0.5 * (H + H.T))[0] == pytest.approx(
        float(np.min(standalone(7, p))), abs=1e-12)


def test_hamiltonian_is_hermitian_with_mixing(cm):
    H = cm.hamiltonian(dict(P_GATE, omega=0.25))
    assert np.abs(H - H.T).max() == pytest.approx(0.0, abs=1e-14)


def test_no_coupling_at_omega0(cm):
    H = cm.hamiltonian(dict(P_GATE, omega=0.0))
    assert np.abs(H[:cm.nA, cm.nA:]).max() == 0.0


def test_mixing_dimensions_and_selection_rule(cm):
    X = cm.mix_matrix()
    assert X.shape == (148, 72)
    assert int(np.count_nonzero(np.abs(X) > 1e-12)) == 288
    # only Delta n_d in {0, +2} between the two configurations
    bad = 0
    cr = cm.A.pair_create()
    for key, coldict in cr.items():
        if key not in cm.B.index:
            continue
        ndB = sum(key[m + 3] for m in (-2, -1, 0, 1, 2))
        for col, val in coldict.items():
            if abs(val) < 1e-12:
                continue
            ndA = sum(cm.A.states[col][m + 3] for m in (-2, -1, 0, 1, 2))
            if ndB - ndA not in (0, 2):
                bad += 1
    assert bad == 0


def test_e2_operator_conserves_configuration(cm):
    H, T, L2 = cm.full(dict(P_GATE, omega=0.25))
    assert np.abs(T[:cm.nA, cm.nA:]).max() == 0.0
    assert np.abs(T[cm.nA:, :cm.nA]).max() == 0.0


def test_omega0_be2_matches_standalone(cm):
    """Every transition of the data table: full-space B(E2) == standalone IBM-1."""
    p = dict(P_GATE, omega=0.0)
    H, T, L2 = cm.full(p)
    sts = states_of(0.5 * (H + H.T), L2)
    lab = label_states([s for s in sts if cm.config_weight(s["vec"]) > 0.5])

    # standalone reference at N = 7, same parameters, same conventions
    from ibm1_toolkit import Space, hamiltonian_dense
    sp = cm.A
    HA = hamiltonian_dense(sp, p["eps_reg"], p["kappa_reg"], p["chi_reg"])
    ref = label_states(states_of(HA, cm.L2_7))
    Q0A = cm.blocks(p)[2]

    worst = 0.0
    for (i, f) in TRANS:
        full = be2(lab[i]["vec"], lab[i]["L"], lab[f]["vec"], lab[f]["L"], T)
        refv = be2(ref[i]["vec"], ref[i]["L"], ref[f]["vec"], ref[f]["L"], Q0A)
        assert lab[i]["L"] == ref[i]["L"] and lab[f]["L"] == ref[f]["L"]
        worst = max(worst, abs(full - refv))
    assert worst == pytest.approx(0.0, abs=1e-12)


def test_chi_mirror_in_each_configuration_at_omega0(cm):
    """With omega = 0 each block is a standalone ECQF, so chi -> -chi is exact
    in either configuration separately."""
    p = dict(P_GATE, omega=0.0, chi_intr=0.40)
    w = np.linalg.eigvalsh(0.5 * (cm.hamiltonian(p) + cm.hamiltonian(p).T))
    for key in ("chi_reg", "chi_intr"):
        q = dict(p, **{key: -p[key]})
        w2 = np.linalg.eigvalsh(0.5 * (cm.hamiltonian(q) + cm.hamiltonian(q).T))
        assert np.abs(w - w2).max() == pytest.approx(0.0, abs=1e-10), key


def test_mixing_breaks_the_separate_mirror_symmetry(cm):
    """Flipping both chi's is still exact with omega != 0; flipping one is not."""
    p = dict(P_GATE, omega=0.20, chi_reg=-0.60, chi_intr=0.40)
    H = cm.hamiltonian(p)
    w = np.linalg.eigvalsh(0.5 * (H + H.T))
    both = dict(p, chi_reg=0.60, chi_intr=-0.40)      # flip both
    wb = np.linalg.eigvalsh(0.5 * (cm.hamiltonian(both) + cm.hamiltonian(both).T))
    assert np.abs(w - wb).max() == pytest.approx(0.0, abs=1e-10)
    one = dict(p, chi_reg=0.60)                       # flip one only
    wo = np.linalg.eigvalsh(0.5 * (cm.hamiltonian(one) + cm.hamiltonian(one).T))
    assert np.abs(w - wo).max() > 1e-3


def test_hamiltonian_commutes_with_L2_with_mixing_on(cm):
    """The mixing term is a scalar: [H, L.L] = 0 for omega != 0 as well.

    This is the test that catches a pair operator with wrong weights: with
    d+_m d+_-m counted once for every m (instead of twice for m != 0), the
    mixing term is not a scalar and this commutator is O(10) at omega = 0.2.
    """
    for om in (0.10, 0.20, 0.25):
        H, T, L2 = cm.full(dict(P_GATE, omega=om, chi_intr=0.40))
        assert np.abs(H @ L2 - L2 @ H).max() < 1e-10, om


def test_mixing_matrix_shape_and_symmetry(cm):
    """X has the right shape and the assembled H stays symmetric with mixing on.

    (That the mixing term is a scalar is checked by the L.L commutator test
    above; this one only checks the matrix shape and the symmetry of H.)
    """
    X = cm.mix_matrix()
    assert np.isfinite(X).all()
    assert X.shape == (cm.nB, cm.nA)
    H, T, L2 = cm.full(dict(P_GATE, omega=0.25))
    assert np.abs(H - H.T).max() < 1e-14
