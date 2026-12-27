"""Diagonalisation, angular-momentum labelling and state bookkeeping.

H, Q.Q and L.L are scalars, so everything is done in the M = 0 subspace.  A
degenerate energy block is resolved by diagonalising L.L inside it, which
labels each state by its L.  In the SU(3) and O(6) limits the states are
degenerate multiplets, so the L resolution is what separates them.
"""
from math import sqrt

import numpy as np
from scipy.linalg import eigh


def Lof(eig_L2):
    """L from an eigenvalue of L.L:  L(L+1) = eig  ->  L."""
    return int(round((sqrt(4 * eig_L2 + 1) - 1) / 2))


def states_of(H, L2, tol=1e-7):
    """eigenstates of H, with L2 resolved inside each degenerate energy block.

    Returns a list of dicts {"E", "L", "vec", "dim"}, sorted by (E, -L).
    """
    w, v = eigh(0.5 * (H + H.T))
    out = []
    start = 0
    for i in range(1, len(w) + 1):
        if i == len(w) or abs(w[i] - w[start]) > tol:
            V = v[:, start:i]
            A = 0.5 * (V.T @ L2 @ V + (V.T @ L2 @ V).T)
            lw, lv = eigh(A)
            vecs = V @ lv
            for k in range(len(lw)):
                out.append({"E": float(np.mean(w[start:i])), "L": Lof(lw[k]),
                            "vec": vecs[:, k], "dim": i - start})
            start = i
    out.sort(key=lambda s: (s["E"], -s["L"]))
    return out


def label_states(sts, Ls=(0, 2, 3, 4, 6, 8, 10)):
    """label states L_k within one set (k = 1, 2, ... by increasing energy)."""
    d = {}
    for L in Ls:
        c = sorted([s for s in sts if s["L"] == L], key=lambda s: s["E"])
        for i, s in enumerate(c, 1):
            d["%d_%d" % (L, i)] = s
    return d


def multiplets(H, L2, tol=1e-6):
    """degenerate energy multiplets, resolved by L; returns list of states."""
    w, v = eigh(H)
    out = []
    start = 0
    for i in range(1, len(w) + 1):
        if i == len(w) or abs(w[i] - w[start]) > tol:
            V = v[:, start:i]
            A = 0.5 * (V.T @ L2 @ V + (V.T @ L2 @ V).T)
            lw, lv = eigh(A)
            vecs = V @ lv
            for k in range(len(lw)):
                out.append({"E": float(np.mean(w[start:i])), "L": Lof(lw[k]),
                            "vec": vecs[:, k], "dim": i - start})
            start = i
    return out
