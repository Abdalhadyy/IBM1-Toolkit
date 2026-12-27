"""The E2 operator: consistent Q.

    T(E2) = e_B * Q(chi_T),  chi_T = chi (same chi as in H)
    B(E2; Li -> Lf) = |<Lf||T||Li>|^2 / (2 Li + 1)

In the U(5) limit kappa = 0 so chi drops out of H; the U(5) tensor is used
there, chi_T = 0 (the (2,0) tensor of U(5)).

The M = 0 matrix element of a rank-2 tensor is

    <Lf 0|T_0|Li 0> = cg(Li,0,2,0,Lf,0) <Lf||T||Li> / sqrt(2 Lf + 1)

which is what be2() inverts.
"""
from math import sqrt

import numpy as np

from .algebra import cg


def e2_operator(space, chi):
    """Q_0(chi) as a sparse matrix on the full space (times 1; multiply by e_B)."""
    return space.qop(0, chi)


def be2(vi, Li, vf, Lf, Q0mat):
    """B(E2; Li -> Lf) in units of e_B^2, from M = 0 states.

    Q0mat is the M = 0 component of Q(chi_T) (already multiplied by e_B if an
    absolute value is wanted).
    """
    me = float(vf @ Q0mat @ vi)
    c = cg(Li, 0, 2, 0, Lf, 0)
    if abs(c) < 1e-12:
        if abs(Li - Lf) <= 2 <= Li + Lf:
            raise ValueError("Li + Lf is odd: the M = 0 element vanishes; "
                             "use be2_odd()")
        return 0.0
    red = me * sqrt(2 * Lf + 1) / c
    return red ** 2 / (2 * Li + 1)


def be2_table(lab, Q0mat, transitions):
    """{ "Li_k->Lf_j": B(E2) } for a list of (initial, final) labels."""
    out = {}
    for (i, f) in transitions:
        out["%s->%s" % (i, f)] = be2(lab[i]["vec"], lab[i]["L"],
                                     lab[f]["vec"], lab[f]["L"], Q0mat)
    return out


def be2_odd(vi, Li, vf, Lf, blocks):
    """B(E2; Li -> Lf) through <Lf 1|T_1|Li 0>, valid also when Li + Lf is odd.

    blocks: [(space, chi), ...] in the order the vectors are stacked, e.g.
    [(space, chi)] for IBM-1, or [(cm.A, chi_reg), (cm.B, chi_intr)] for CM.
    Requires Lf >= 1.
    """
    c = cg(Li, 0, 2, 1, Lf, 1)
    if abs(c) < 1e-12:
        return 0.0
    me, start = 0.0, 0
    for sp, chi in blocks:
        stop = start + sp.n0
        xi = np.zeros(sp.D)
        xf = np.zeros(sp.D)
        xi[sp.sub] = vi[start:stop]
        xf[sp.sub] = vf[start:stop]
        # L_+ = -sqrt(2) L_{+1},  L_{+1} = sqrt(10) [d^+ d~]^(1)_1
        raised = -sqrt(20.0) * (sp.tensor_qq(1, 1) @ xf) / sqrt(Lf * (Lf + 1))
        me += float(raised @ (sp.qop(1, chi) @ xi))
        start = stop
    red = me * sqrt(2 * Lf + 1) / c
    return red ** 2 / (2 * Li + 1)
