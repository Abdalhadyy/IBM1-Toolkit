"""The three dynamical-symmetry limits of the ECQF family at N = 7.

Prints the excitation energies and B(E2) values that the tests check against
closed forms.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ibm1_toolkit import (Space, LIMITS, hamiltonian_dense, states_of,
                          label_states, be2_table)

N = 7
sp = Space(N)
L2 = sp.dense(sp.l2())

TRANS = [("2_1", "0_1"), ("4_1", "2_1"), ("6_1", "4_1"),
         ("0_2", "2_1"), ("2_2", "2_1")]

print("N = %d   dim = %d   M = 0 subspace = %d" % (N, sp.D, sp.n0))
for tag, (eps, kappa, chi) in LIMITS.items():
    H = hamiltonian_dense(sp, eps, kappa, chi)
    lab = label_states(states_of(H, L2))
    Q0 = sp.dense(sp.qop(0, chi))
    b = be2_table(lab, Q0, TRANS)
    e0 = lab["0_1"]["E"]
    e2 = lab["2_1"]["E"] - e0
    print("\n%s limit   (eps=%g, kappa=%g, chi=%.6f)" % (tag, eps, kappa, chi))
    print("  E(4_1)/E(2_1) = %.6f    E(6_1)/E(2_1) = %.6f"
          % ((lab["4_1"]["E"] - e0) / e2, (lab["6_1"]["E"] - e0) / e2))
    print("  B(2_1->0_1)   = %.6f e_B^2" % b["2_1->0_1"])
    for k in ("4_1->2_1", "6_1->4_1", "0_2->2_1", "2_2->2_1"):
        print("  B(%-9s) / B(2_1->0_1) = %.6f"
              % (k, b[k] / b["2_1->0_1"]))
