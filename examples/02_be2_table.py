"""B(E2) values at an arbitrary point of the Casten triangle.

The E2 operator is the consistent Q, T(E2) = e_B * Q(chi_T), with chi_T = chi
unless the U(5) tensor (chi_T = 0) is wanted.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ibm1_toolkit import (Space, hamiltonian_dense, states_of, label_states,
                          be2_table)

N = 7
eps, kappa, chi = 0.8, -0.10, -0.60        # a representative point, not a fit
e_B = 0.15                                 # one boson charge

sp = Space(N)
L2 = sp.dense(sp.l2())
H = hamiltonian_dense(sp, eps, kappa, chi)
lab = label_states(states_of(H, L2))
Q0 = sp.dense(sp.qop(0, chi)) * e_B

TRANS = [("2_1", "0_1"), ("4_1", "2_1"), ("6_1", "4_1"), ("0_2", "2_1"),
         ("2_2", "0_1"), ("2_2", "2_1"), ("2_2", "0_2"), ("4_1", "2_2")]
b = be2_table(lab, Q0, TRANS)

e0 = lab["0_1"]["E"]
print("N = %d, eps = %g, kappa = %g, chi = %g, e_B = %g" % (N, eps, kappa, chi, e_B))
print("\nL_k      E [arb.]")
for k in ("0_1", "2_1", "4_1", "6_1", "0_2", "2_2", "3_1"):
    print("  %-6s %10.6f" % (k, lab[k]["E"] - e0))
print("\ntransition            B(E2) [e_B^2]      ratio to B(2_1->0_1)")
for k in TRANS:
    print("  %-18s %14.6f %14.6f"
          % ("%s -> %s" % k, b["%s->%s" % k], b["%s->%s" % k] / b["2_1->0_1"]))
