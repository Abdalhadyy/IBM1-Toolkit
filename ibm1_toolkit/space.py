"""The IBM-1 boson space for a fixed number of bosons N.

Space      : full U(6) symmetric irrep [N],  dim = C(N+5,5).  No truncation.
Basis      : occupation numbers (n_s, n_-2, n_-1, n_0, n_1, n_2), sum = N.
             orbital 0 = s (m=0); orbitals 1..5 = d_m with m = -2,-1,0,1,2
Conventions: d~_m = (-1)^m d_-m, and the boson matrices are built directly from
             b^+_i b_j, so every operator below is exact in the full space.

The M = 0 subspace (sum_i M_OF[i] * n_i == 0) is used only for the
diagonalisation, because H, Q.Q and L.L are scalars.
"""
import itertools
from math import sqrt

import numpy as np
from scipy.sparse import csr_matrix

from .algebra import cg

M_OF = [0, -2, -1, 0, 1, 2]
M_LIST = [-2, -1, 0, 1, 2]
D_ORB = 6


class Space:
    """Full U(6) irrep [N] plus its M = 0 subspace.

    Attributes
    ----------
    N        : boson number
    states   : list of occupation tuples, one per basis state
    index    : dict mapping an occupation tuple to its column index
    D        : full dimension, C(N+5,5)
    sub, n0  : indices of the M = 0 states and their number
    BB       : BB[i][j] = b^+_i b_j as a sparse matrix on the full space
    ND       : n_d = sum_m b^+_{d_m} b_{d_m}
    """

    def __init__(self, N):
        self.N = int(N)
        self.states = [c for c in itertools.product(range(self.N + 1), repeat=D_ORB)
                       if sum(c) == self.N]
        self.index = {s: i for i, s in enumerate(self.states)}
        self.D = len(self.states)
        self.m0 = np.array([sum(M_OF[i] * s[i] for i in range(D_ORB)) == 0
                            for s in self.states])
        self.sub = np.where(self.m0)[0]
        self.n0 = len(self.sub)
        self.BB = [[self.bdag_b(i, j) for j in range(D_ORB)] for i in range(D_ORB)]
        self.ND = self.BB[M_LIST[0] + 3][M_LIST[0] + 3] * 0.0
        for m in M_LIST:
            self.ND = self.ND + self.BB[m + 3][m + 3]

    # ---------------------------------------------------------------- one body
    def bdag_b(self, i, j):
        """matrix of b^+_i b_j on the full space."""
        rows, cols, vals = [], [], []
        for col, s in enumerate(self.states):
            if i == j:
                if s[i] > 0:
                    rows.append(col); cols.append(col); vals.append(float(s[i]))
            else:
                if s[j] > 0:
                    t = list(s); t[j] -= 1; t[i] += 1
                    rows.append(self.index[tuple(t)]); cols.append(col)
                    vals.append(sqrt(s[j] * (s[i] + 1)))
        return csr_matrix((vals, (rows, cols)), shape=(self.D, self.D))

    # ---------------------------------------------------------------- two body
    def pair_create(self):
        """(s+ s+) + (d+.d+)  :  N -> N+2, M = 0

        Returns a dict {new_occupation: {old_column: value}}.
        """
        out = {}

        def acc(key, col, val):
            if val == 0.0:
                return
            d = out.setdefault(key, {})
            d[col] = d.get(col, 0.0) + val

        for col, s in enumerate(self.states):
            t = list(s); t[0] += 2                       # (s+)^2
            acc(tuple(t), col, sqrt((s[0] + 1) * (s[0] + 2)))
            for m in M_LIST:                             # (d+.d+), m <= 0
                if m > 0:
                    continue
                i, j = m + 3, -m + 3
                # the sum runs over all m = -2..2, and the pair (m, -m) occurs
                # twice for m != 0 (d+_m d+_-m = d+_-m d+_m), so the weight of
                # the m != 0 pairs is 2; m = 0 is its own partner.
                coef = (-1) ** m * (1 if m == 0 else 2)
                if i == j:
                    t = list(s); t[i] += 2
                    acc(tuple(t), col, coef * sqrt((s[i] + 1) * (s[i] + 2)))
                else:
                    t = list(s); t[i] += 1; t[j] += 1
                    acc(tuple(t), col, coef * sqrt((s[i] + 1) * (s[j] + 1)))
        return out

    def pair_annihilate(self):
        """(s s) + (d~.d~)  :  N -> N-2, M = 0

        Returns a dict {new_occupation: {old_column: value}}.
        """
        out = {}

        def acc(key, col, val):
            if val == 0.0:
                return
            d = out.setdefault(key, {})
            d[col] = d.get(col, 0.0) + val

        for col, s in enumerate(self.states):
            if s[0] >= 2:
                t = list(s); t[0] -= 2
                acc(tuple(t), col, sqrt(s[0] * (s[0] - 1)))
            for m in M_LIST:
                if m > 0:
                    continue
                i, j = m + 3, -m + 3
                coef = (-1) ** m * (1 if m == 0 else 2)
                if i == j:
                    if s[i] < 2:
                        continue
                    t = list(s); t[i] -= 2
                    acc(tuple(t), col, coef * sqrt(s[i] * (s[i] - 1)))
                else:
                    if s[i] == 0 or s[j] == 0:
                        continue
                    t = list(s); t[i] -= 1; t[j] -= 1
                    acc(tuple(t), col, coef * sqrt(s[i] * s[j]))
        return out

    # ---------------------------------------------------------------- tensors
    def tensor_qq(self, k, M):
        """[d^+ d~]^(k)_M"""
        out = None
        for m1 in M_LIST:
            for m2 in M_LIST:
                c = cg(2, m1, 2, m2, k, M)
                if c != 0.0:
                    out = _add(out, c * (-1) ** m2, self.BB[m1 + 3][-m2 + 3])
        return out

    def qop(self, M, chi):
        """Q_m(chi) = [d^+ s + s^+ d~]^(2)_m + chi [d^+ d~]^(2)_m"""
        out = None
        for m in M_LIST:
            c = cg(2, m, 0, 0, 2, M)          # [d^+ s]
            out = _add(out, c, self.BB[m + 3][0])
            c = cg(0, 0, 2, m, 2, M)          # [s^+ d~]
            out = _add(out, c * (-1) ** m, self.BB[0][-m + 3])
        qq = self.tensor_qq(2, M)
        if chi != 0.0:
            out = _add(out, chi, qq)
        return out

    def q_components(self, chi):
        """{M: Q_M(chi)} for M = -2..2."""
        return {M: self.qop(M, chi) for M in M_LIST}

    def scalar(self, ops):
        """A . A = sum_M (-1)^M A_M A_-M  (M runs over the rank's components)."""
        out = None
        for M in sorted(ops.keys()):
            if ops[M] is None:
                continue
            out = _add(out, (-1) ** M, ops[M] @ ops[-M])
        return out

    def qq(self, chi):
        """Q(chi) . Q(chi) on the full space."""
        return self.scalar(self.q_components(chi))

    def l2(self):
        """L . L on the full space."""
        u1 = {M: self.tensor_qq(1, M) for M in (-1, 0, 1)}
        return self.scalar({M: u1[M] * sqrt(10.0) for M in (-1, 0, 1)})

    # ---------------------------------------------------------------- M = 0
    def dense(self, M):
        """restrict a full-space matrix to the M = 0 subspace as a dense array."""
        return np.asarray(M[self.sub][:, self.sub].todense())


def _add(M, c, A):
    if c == 0.0:
        return M
    term = A * c
    return term if M is None else M + term
