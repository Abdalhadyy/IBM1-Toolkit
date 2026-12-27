import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ibm1_toolkit import Space, LIMITS, hamiltonian_dense, label_states, states_of


@pytest.fixture(scope="session")
def spaces():
    """The two spaces used by the gates: N = 7 (normal) and N = 9 (intruder)."""
    return {7: Space(7), 9: Space(9)}


@pytest.fixture(scope="session")
def limits(spaces):
    """{N: {tag: (space, labelled states, Q0 matrix)}} for U(5), SU(3), O(6)."""
    out = {}
    for N, sp in spaces.items():
        L2 = sp.dense(sp.l2())
        out[N] = {}
        for tag, (eps, kappa, chi) in LIMITS.items():
            H = hamiltonian_dense(sp, eps, kappa, chi)
            sts = states_of(H, L2)
            out[N][tag] = (sp, label_states(sts), sp.dense(sp.qop(0, chi)))
    return out
