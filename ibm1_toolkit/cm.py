"""IBM-1-CM: two configurations, N (normal) and N + 2 (intruder).

Built on top of the same operator construction and the same conventions as the
IBM-1 engine in this package, generalised in N.

    H = P_N H_reg P_N + P_{N+2} (H_intr + Delta) P_{N+2} + H_mix
    H_k   = eps_k n_d + kappa_k Q(chi_k).Q(chi_k)
    H_mix = omega [ (s+ s+ ) + (d+.d+) + h.c. ]      (Delta N = +-2, Delta M = 0)

E2 operator in the CM space:

    T(E2) = e_B [ Q(chi_reg) P_N + Q(chi_intr) P_{N+2} ]

Q is one body, so it conserves N: the P_N <-> P_{N+2} block of T is exactly
zero by construction.  Configuration mixing enters the physical B(E2) through
the mixed wave functions, not through an N-changing operator.

Gate: at omega = 0 each block must reproduce the standalone IBM-1 spectrum of
the same parameters (see ibm1_toolkit.ecqf.ecqf_spectrum), and the analytic
limits at N + 2 must hold.
"""
import numpy as np

from .ecqf import SU3_CHI, hamiltonian_dense
from .e2 import be2
from .space import Space
from .spectrum import Lof, states_of

#: parameter set used by the gate (a representative set, not a fit)
P_GATE = {"eps_reg": 0.8, "kappa_reg": -0.10, "chi_reg": -0.60,
          "eps_intr": 1.30, "kappa_intr": -0.06, "chi_intr": 0.00,
          "Delta": 1.50, "omega": 0.0}

#: parameter set with both configurations at a dynamical-symmetry limit
P_LIMIT = {"eps_reg": 0.0, "kappa_reg": -1.0, "chi_reg": SU3_CHI,
           "eps_intr": 0.0, "kappa_intr": -1.0, "chi_intr": 0.0,
           "Delta": 0.0, "omega": 0.0}


class CMHamiltonian:
    """Two-configuration IBM-1-CM space and Hamiltonian at a fixed N.

    Parameters
    ----------
    N : boson number of the normal configuration (intruder: N + 2)
    params : dict with keys eps_reg, kappa_reg, chi_reg, eps_intr, kappa_intr,
             chi_intr, Delta, omega
    """

    def __init__(self, N=7, params=None):
        self.N = int(N)
        self.Ni = self.N + 2
        self.params = dict(P_GATE if params is None else params)
        self.A = Space(self.N)
        self.B = Space(self.Ni)
        self.nA = self.A.n0
        self.nB = self.B.n0
        self.L2_7 = self.A.dense(self.A.l2())
        self.L2_9 = self.B.dense(self.B.l2())
        self._mix = None

    # ------------------------------------------------------------ blocks
    def blocks(self, params=None):
        """(H_A, H_B, Q0_A, Q0_B) restricted to the M = 0 subspace."""
        p = self.params if params is None else params
        HA = hamiltonian_dense(self.A, p["eps_reg"], p["kappa_reg"], p["chi_reg"])
        HB = (hamiltonian_dense(self.B, p["eps_intr"], p["kappa_intr"], p["chi_intr"])
              + p["Delta"] * np.eye(self.nB))
        Q0A = self.A.dense(self.A.qop(0, p["chi_reg"]))
        Q0B = self.B.dense(self.B.qop(0, p["chi_intr"]))
        return HA, HB, Q0A, Q0B

    def mix_matrix(self):
        """<N+2 | (s+s+)+(d+.d+) | N>, shape (nB, nA)."""
        if self._mix is not None:
            return self._mix
        cr = self.A.pair_create()
        idxB = self.B.index
        subA = {int(s): i for i, s in enumerate(self.A.sub)}
        subB = {int(s): i for i, s in enumerate(self.B.sub)}
        rows, cols, vals = [], [], []
        for key, coldict in cr.items():
            if key not in idxB:
                continue
            j = idxB[key]
            if j not in subB:
                continue
            for col, val in coldict.items():
                if col in subA:
                    rows.append(subB[j]); cols.append(subA[col]); vals.append(val)
        M = np.zeros((self.nB, self.nA))
        for r, c, v in zip(rows, cols, vals):
            M[r, c] += v
        self._mix = M
        return M

    # ------------------------------------------------------------ operators
    def hamiltonian(self, params=None):
        """full CM Hamiltonian (nA+nB square), (H, T, L2) if wanted via full()."""
        p = self.params if params is None else params
        HA, HB, Q0A, Q0B = self.blocks(p)
        n = self.nA + self.nB
        H = np.zeros((n, n))
        H[:self.nA, :self.nA] = HA
        H[self.nA:, self.nA:] = HB
        if p["omega"]:
            X = self.mix_matrix()
            H[:self.nA, self.nA:] = p["omega"] * X.T
            H[self.nA:, :self.nA] = p["omega"] * X
        return H

    def full(self, params=None):
        """(H, T, L2) on the full CM space; T = Q(chi_reg) P_N + Q(chi_intr) P_N+2."""
        p = self.params if params is None else params
        HA, HB, Q0A, Q0B = self.blocks(p)
        n = self.nA + self.nB
        H = self.hamiltonian(p)
        T = np.zeros((n, n)); L2 = np.zeros((n, n))
        T[:self.nA, :self.nA] = Q0A
        T[self.nA:, self.nA:] = Q0B
        L2[:self.nA, :self.nA] = self.L2_7
        L2[self.nA:, self.nA:] = self.L2_9
        return H, T, L2

    def states(self, params=None):
        """eigenstates of the full CM Hamiltonian, L resolved inside each block."""
        H, T, L2 = self.full(params)
        return states_of(0.5 * (H + H.T), L2)

    def block_spectra(self, params=None):
        """sorted eigenvalues of the two diagonal blocks (no mixing)."""
        HA, HB, _, _ = self.blocks(params)
        wA = np.sort(np.linalg.eigvalsh(0.5 * (HA + HA.T)))
        wB = np.sort(np.linalg.eigvalsh(0.5 * (HB + HB.T)))
        return wA, wB

    def config_weight(self, vec):
        """share of |vec|^2 in the normal configuration."""
        return float(np.sum(vec[:self.nA] ** 2))

    def be2(self, lab, T, i, f):
        """B(E2; i -> f) in units of e_B^2 for labels from label_states()."""
        return be2(lab[i]["vec"], lab[i]["L"], lab[f]["vec"], lab[f]["L"], T)
