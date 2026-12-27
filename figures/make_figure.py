"""Poster figure: ground bands of the three IBM-1 limits and the gamma-soft hard wall.

Every number comes from this package (IBM-1 spectra from ibm1_toolkit, the
gamma-soft band from ibm1_toolkit.geom); nothing is drawn by hand.

    python figures/make_figure.py            # writes figures/ibm1_ground_bands_2x2.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ibm1_toolkit import (Space, LIMITS, hamiltonian_dense, states_of,
                          label_states)
from ibm1_toolkit.geom import GammaSoftSolver

N = 7
sp = Space(N)
L2 = sp.dense(sp.l2())
GROUND_L = (0, 2, 4, 6, 8, 10)
XC, W = 0.30, 0.22
C_G, C_T = "#1f3b57", "#33393f"

panels = []
for tag, (eps, kappa, chi) in LIMITS.items():
    lab = label_states(states_of(hamiltonian_dense(sp, eps, kappa, chi), L2))
    e0, e2 = lab["0_1"]["E"], lab["2_1"]["E"] - lab["0_1"]["E"]
    panels.append({"name": tag,
                   "levels": [("%d" % lab["%d_1" % L]["L"],
                               (lab["%d_1" % L]["E"] - e0) / e2) for L in GROUND_L],
                   "R42": (lab["4_1"]["E"] - e0) / e2})

s = GammaSoftSolver(tau_max=5, n_max=20)
rows = s.spectrum()
E = {(t, n, L): e for e, t, n, L in rows}
e21 = E[(1, 1, 2)]
g = {L: E[(L // 2, 1, L)] for L in GROUND_L}   # ground band: L = 2 tau, n = 1
panels.append({"name": r"E(5): $\gamma$-soft, hard wall",
               "levels": [("%d" % L, g[L] / e21) for L in GROUND_L],
               "R42": g[4] / e21})

fig = plt.figure(figsize=(6.0, 6.0), dpi=200, facecolor="white")
fig.text(0.5, 0.966,
         "Yrast bands of the IBM-1 limits and the $\\gamma$-soft geometric solution",
         ha="center", va="center", fontsize=10.5, color=C_T)
fig.text(0.5, 0.941, "computed with ibm1-toolkit",
         ha="center", va="center", fontsize=7.8, color="#6b7580")
fig.text(0.5, 0.906,
         "IBM-1:  "
         r"$H = \varepsilon\, n_d + \kappa\, Q(\chi)\cdot Q(\chi)$,"
         r"   $Q_m(\chi) = [d^{\dagger} s + s^{\dagger}\tilde{d}]^{(2)}_m"
         r" + \chi\, [d^{\dagger}\tilde{d}]^{(2)}_m$",
         ha="center", va="center", fontsize=8.4, color="#3f4952")

left, right, gap = 0.09, 0.98, 0.10
pw = (right - left - gap) / 2.0
rows_y = ((0.600, 0.880), (0.265, 0.560))

for i, p in enumerate(panels):
    r, c = divmod(i, 2)
    y0, y1 = rows_y[r]
    ax = fig.add_axes([left + c * (pw + gap), y0, pw, y1 - y0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 20)
    ax.set_xticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c4ccd4")
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(axis="y", labelsize=6.5, colors="#5d666f", length=2.2, pad=2)
    ax.grid(axis="y", color="#e8ecf0", linewidth=0.55)
    ax.set_axisbelow(True)
    if c == 0:
        ax.set_ylabel(r"$E / E(2_1)$", fontsize=7.5, color="#5d666f", labelpad=2)
    else:
        ax.set_yticklabels([])
    for lab, y in p["levels"]:
        ax.plot([XC - W / 2, XC + W / 2], [y, y], color=C_G, lw=2.6,
                solid_capstyle="butt", zorder=3)
        ax.text(XC + W / 2 + 0.04, y, lab, ha="left", va="center",
                fontsize=7.0, color=C_G)
    cx = left + c * (pw + gap) + pw / 2
    fig.text(cx - 0.008, y0 - 0.040, p["name"] + "   ·", ha="right",
             va="center", fontsize=9.2, color=C_T)
    fig.text(cx - 0.002, y0 - 0.040, r"$R_{4/2} = %.4f$" % p["R42"],
             ha="left", va="center", fontsize=6.8, color="#8d97a1")

fig.text(0.5, 0.118,
         r"U(5): $\varepsilon = 1$, $\kappa = 0$;"
         r"   SU(3): $\varepsilon = 0$, $\kappa = -1$, $\chi = -\sqrt{7}/2$;"
         r"   O(6): $\varepsilon = 0$, $\kappa = -1$, $\chi = 0$;   N = 7.   "
         r"$\gamma$-soft: square well, N-independent.",
         ha="center", va="center", fontsize=6.2, color="#5d666f")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "ibm1_ground_bands_2x2.png")
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", out)
print({p["name"]: round(p["R42"], 6) for p in panels})
