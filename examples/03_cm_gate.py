"""The IBM-1-CM space: the omega = 0 gate and a short mixing sweep.

At omega = 0 the two diagonal blocks must reproduce the standalone IBM-1
spectra at N and N+2.  Turning omega on mixes the configurations; the B(E2)
values then change through the mixed wave functions only, because the E2
operator conserves N.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ibm1_toolkit import ecqf_spectrum, label_states, states_of
from ibm1_toolkit.cm import CMHamiltonian, P_GATE

cm = CMHamiltonian(7, P_GATE)
p0 = dict(P_GATE, omega=0.0)

wA, wB = cm.block_spectra(p0)
refA = np.sort(ecqf_spectrum(7, p0["eps_reg"], p0["kappa_reg"], p0["chi_reg"]))
refB = np.sort(ecqf_spectrum(9, p0["eps_intr"], p0["kappa_intr"], p0["chi_intr"]) + p0["Delta"])
print("gate at omega = 0")
print("  normal   block vs standalone: max |dE| = %.2e" % np.abs(wA - refA).max())
print("  intruder block vs standalone: max |dE| = %.2e" % np.abs(wB - refB).max())

TRANS = [("2_1", "0_1"), ("4_1", "2_1"), ("0_2", "2_1")]
print("\nomega sweep (B(E2) in e_B^2, share of the normal configuration in 2_1)")
for om in (0.0, 0.05, 0.10, 0.20):
    p = dict(P_GATE, omega=om)
    H, T, L2 = cm.full(p)
    sts = states_of(0.5 * (H + H.T), L2)
    lab = label_states([s for s in sts if cm.config_weight(s["vec"]) > 0.5])
    vals = [cm.be2(lab, T, i, f) for (i, f) in TRANS]
    print("  omega = %.2f  B(2->0) = %.5f  B(4->2) = %.5f  B(0_2->2_1) = %.5f  w(2_1, normal) = %.4f"
          % (om, vals[0], vals[1], vals[2], cm.config_weight(lab["2_1"]["vec"])))
