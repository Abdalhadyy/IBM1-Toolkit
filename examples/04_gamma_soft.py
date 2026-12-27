"""The gamma-soft geometric solver (model B).

Hard wall: a = b = c = 0, so the spectrum is the Bessel zeros alone.
Sextic well: equal-depth minima, c = b^2/(4a), with the barrier at beta0/sqrt(3).
Stiff well: beta freezes and R4/2 approaches the O(5) value 2.5.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ibm1_toolkit.geom import (GammaSoftSolver, equal_depth_c, beta0,
                               barrier, barrier_height)

print("hard wall (a = b = c = 0, beta_M = 1)")
r = GammaSoftSolver().ratios()
print("  R4/2 = %.6f   R0/2 = %.6f   R6/2 = %.6f"
      % (r["R4/2"], r["R0/2"], r["R6/2"]))
print("  first levels (E, tau, n, L):")
for E, tau, n, L in GammaSoftSolver().spectrum()[:6]:
    print("    E = %9.4f   tau = %d  n = %d  L = %d" % (E, tau, n, L))

print("\nsextic well, equal-depth minima (a = 1000, beta0 = 0.25)")
a, b0 = 1000.0, 0.25
b = -2.0 * a / b0 ** 2
c = equal_depth_c(a, b)
print("  b = %.1f   c = %.1f" % (b, c))
print("  beta0 = %.5f   barrier at beta = %.5f, height = %.3f MeV"
      % (beta0(a, b), barrier(a, b), barrier_height(a, b)))
s = GammaSoftSolver(a=a, b=b, c=c, cL=0.02, hbar2_2B=0.40, beta_max=1.0,
                    n_max=40)
print("  lowest levels (E, tau, n, L):")
for E, tau, n, L in s.spectrum()[:8]:
    print("    E = %9.3f   tau = %d  n = %d  L = %d" % (E, tau, n, L))

print("\nstiff well at beta0 = 0.30 (beta freezes, O(5) limit)")
for a in (1e3, 1e4, 1e5, 1e6):
    w = GammaSoftSolver(a=-2.0 * a * 0.09, b=a, c=0.0, hbar2_2B=1.0,
                        beta_max=0.6, n_max=60, n_quad=800)
    rr = w.ratios()
    rows = w.spectrum()
    e21 = [x[0] for x in rows if (x[1], x[2], x[3]) == (1, 1, 2)][0]
    print("  a = %.0e   E(2_1) = %7.2f   R4/2 = %.5f"
          % (a, e21, rr["R4/2"]))
print("  4/beta0^2 = %.3f is the frozen-beta value of E(2_1)" % (4.0 / 0.09))
