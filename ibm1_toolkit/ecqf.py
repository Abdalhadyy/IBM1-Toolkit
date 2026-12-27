"""The ECQF Hamiltonian of IBM-1.

    H = eps * n_d + kappa * Q(chi) . Q(chi)
    Q_m(chi) = [d^+ s + s^+ d~]^(2)_m + chi [d^+ d~]^(2)_m ,
    d~_m = (-1)^m d_-m .

Dynamical-symmetry limits of this family (all at fixed N):

    U(5)  : eps = 1, kappa = 0            (chi drops out of H)
    SU(3) : kappa = -1, chi = -sqrt(7)/2
    O(6)  : kappa = -1, chi = 0

Every parameter is in the same units; the overall scale of H is set by
(eps, kappa) and is not fixed here.
"""
from math import sqrt

from .space import Space

SU3_CHI = -sqrt(7.0) / 2.0

#: (eps, kappa, chi) for the three limits used as analytic anchors
LIMITS = {
    "U(5)": (1.0, 0.0, 0.0),
    "SU(3)": (0.0, -1.0, SU3_CHI),
    "O(6)": (0.0, -1.0, 0.0),
}


def hamiltonian(space, eps, kappa, chi):
    """H = eps * n_d + kappa * Q(chi).Q(chi), sparse, on the full space."""
    H = eps * space.ND
    if kappa != 0.0:
        H = H + kappa * space.qq(chi)
    return H


def hamiltonian_dense(space, eps, kappa, chi):
    """H restricted to the M = 0 subspace (dense), ready for diagonalisation."""
    return space.dense(hamiltonian(space, eps, kappa, chi))


def limit_hamiltonian(space, tag):
    """H for one of the names in LIMITS."""
    eps, kappa, chi = LIMITS[tag]
    return hamiltonian(space, eps, kappa, chi)


def ecqf_spectrum(N, eps, kappa, chi):
    """Sorted eigenvalues of H at boson number N (full spectrum)."""
    import numpy as np
    space = Space(N)
    H = hamiltonian_dense(space, eps, kappa, chi)
    H = 0.5 * (H + H.T)
    return np.linalg.eigvalsh(H)
