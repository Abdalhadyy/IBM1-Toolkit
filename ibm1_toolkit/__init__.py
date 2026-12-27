"""ibm1-toolkit: exact IBM-1 (ECQF) spectra and B(E2) values, and an IBM-1-CM space.

Public API
----------
algebra    : wigner3j, cg
space      : Space (basis, b^+ b, pair operators, Q, Q.Q, L.L)
ecqf       : hamiltonian, LIMITS, SU3_CHI, ecqf_spectrum
e2         : e2_operator, be2, be2_table
spectrum   : states_of, label_states, multiplets, Lof
cm         : CMHamiltonian (two configurations, N and N+2)
"""
from .algebra import cg, wigner3j
from .space import Space
from .ecqf import (SU3_CHI, LIMITS, hamiltonian, hamiltonian_dense,
                   limit_hamiltonian, ecqf_spectrum)
from .e2 import e2_operator, be2, be2_odd, be2_table
from .spectrum import Lof, states_of, label_states, multiplets

__version__ = "0.1.0"

__all__ = ["cg", "wigner3j", "Space", "SU3_CHI", "LIMITS", "hamiltonian",
           "hamiltonian_dense", "limit_hamiltonian", "ecqf_spectrum",
           "e2_operator", "be2", "be2_odd", "be2_table", "Lof", "states_of",
           "label_states", "multiplets"]
