"""Gamma-soft geometric model (model B): Bohr Hamiltonian with a sextic beta potential.

    H = -(hbar^2/2B)[ (1/beta^4) d_beta beta^4 d_beta + Lambda^2/beta^2 ] + v(beta) + cL L^2
    v(beta) = a beta^2 + b beta^4 + c beta^6

Basis: Psi = beta^{-3/2} u_{n,tau}(beta) Y_{tau L M}(Omega), with
u_{n,tau} ~ J_{tau+3/2}(x_{n,tau} beta / beta_M), so that
Lambda^2 -> tau(tau+3), L^2 -> L(L+1).
Normalization int u^2 beta dbeta = 1; the kinetic energy is exact:
(hbar^2/2B) (x_{n,tau}/beta_M)^2.

Equal-depth condition (derived, not assumed): with v = a beta^2 + b beta^4 + c beta^6,
a > 0, b < 0, the spherical minimum at beta = 0 and the deformed minimum coincide in
depth when c = b^2/(4a); then beta_0^2 = -2a/b and the barrier sits at
beta_b^2 = -2a/(3b) = beta_0^2/3, with height -8a^2/(27b).

(The gate report states the barrier at beta_b^2 = -4a/(3b) = (2/3) beta_0^2. That
point is not stationary: v'(beta) != 0 there. Solving v'(beta) = 0 for the sextic
gives the two roots beta_0^2 = -2a/b (minimum) and beta_b^2 = -2a/(3b) (maximum);
the module uses the exact algebra.)

Hard-wall limit (a = b = c = 0): the spectrum is the Bessel zeros alone, so
E(tau, n) = (hbar^2/2B) (x_{n,tau}/beta_M)^2 exactly, with no diagonalisation
error and no dependence on the basis size.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import jv
def l_of_tau(tau):
    """L values (with multiplicity) in the O(5) irrep tau, descending."""
    out = []
    for nd in range(tau // 3 + 1):
        lam = tau - 3 * nd
        out += [L for L in range(lam, 2 * lam + 1) if L != 2 * lam - 1]
    return tuple(sorted(out, reverse=True))


def bessel_zeros(nu, n, hi=None, nscan=None):
    """the first n positive zeros of J_nu (scan + brentq to machine precision)."""
    if hi is None:
        hi = (n + 2.0) * np.pi + 10.0        # asymptotic zero spacing is ~ pi
    if nscan is None:
        nscan = int(max(20000, 4000 * n))
    xs = np.linspace(1e-6, hi, nscan)
    f = jv(nu, xs)
    out = []
    for i in np.nonzero(f[:-1] * f[1:] < 0)[0]:
        out.append(brentq(lambda t: jv(nu, t), xs[i], xs[i + 1], xtol=1e-14))
        if len(out) == n:
            break
    return np.array(out)


def equal_depth_c(a, b):
    """c that makes the two minima equally deep: c = b^2 / (4a)."""
    return b ** 2 / (4.0 * a)


def beta0(a, b):
    """position of the deformed minimum: beta_0^2 = -2a/b."""
    return np.sqrt(-2.0 * a / b)


def barrier(a, b):
    """position of the barrier: beta_b^2 = -2a/(3b) = beta_0^2 / 3."""
    return np.sqrt(-2.0 * a / (3.0 * b))


def barrier_height(a, b):
    """height of the barrier above the two equal minima: -8a^2/(27b)."""
    return -8.0 * a ** 2 / (27.0 * b)


class GammaSoftSolver:
    """Diagonalise the gamma-soft Bohr Hamiltonian in the Bessel basis.

    Parameters
    ----------
    a, b, c   : coefficients of v(beta) = a beta^2 + b beta^4 + c beta^6  [MeV]
    cL        : coefficient of the L^2 term  [MeV]
    hbar2_2B  : the kinetic scale hbar^2/2B  [MeV]
    beta_max  : the wall position beta_M (hard wall when a = b = c = 0)
    n_max     : radial basis size per tau
    tau_max   : largest tau kept
    n_quad    : Gauss-Legendre points for the potential matrix elements
    """

    def __init__(self, a=0.0, b=0.0, c=0.0, cL=0.0, hbar2_2B=1.0,
                 beta_max=1.0, n_max=20, tau_max=3, n_quad=400):
        self.a, self.b, self.c, self.cL = a, b, c, cL
        self.hbar2_2B = hbar2_2B
        self.beta_max = beta_max
        self.n_max = n_max
        self.tau_max = tau_max
        x, w = np.polynomial.legendre.leggauss(n_quad)
        self.beta = 0.5 * beta_max * (x + 1.0)
        self.wq = 0.5 * beta_max * w
        self._x = {}

    # ------------------------------------------------------------ pieces
    def potential(self, beta=None):
        """v(beta) = a beta^2 + b beta^4 + c beta^6."""
        bt = self.beta if beta is None else beta
        return self.a * bt ** 2 + self.b * bt ** 4 + self.c * bt ** 6

    def zeros(self, tau):
        """the first n_max zeros of J_{tau+3/2}."""
        if tau not in self._x:
            self._x[tau] = bessel_zeros(tau + 1.5, self.n_max)
        return self._x[tau]

    def basis(self, tau):
        """(x, U): zeros and the normalized radial functions on the quadrature grid."""
        x = self.zeros(tau)
        nu = tau + 1.5
        U = jv(nu, np.outer(x, self.beta) / self.beta_max)
        # int_0^{beta_M} J_nu(x b/bM)^2 b db = bM^2 J_{nu+1}(x)^2 / 2
        U = U / (self.beta_max * np.abs(jv(nu + 1.0, x)) / np.sqrt(2.0))[:, None]
        return x, U

    # ------------------------------------------------------------ spectra
    def levels(self, tau):
        """excitation energies and radial labels for one tau."""
        x, U = self.basis(tau)
        K = np.diag(self.hbar2_2B * (x / self.beta_max) ** 2)
        V = (U * self.potential() * self.beta) @ (U * self.wq).T
        w, v = eigh(0.5 * (K + V + (K + V).T))
        return w, v, x

    def spectrum(self, tau_max=None):
        """sorted list of (E_exc, tau, n, L) for every state, cL L(L+1) included."""
        tmax = self.tau_max if tau_max is None else tau_max
        rows = []
        for tau in range(tmax + 1):
            w, v, x = self.levels(tau)
            for n, e in enumerate(w, 1):
                for L in l_of_tau(tau):
                    rows.append([e + self.cL * L * (L + 1), tau, n, L])
        e_min = min(r[0] for r in rows)
        for r in rows:
            r[0] -= e_min
        rows.sort(key=lambda r: (r[0], -r[3]))
        return rows

    def ratios(self):
        """R4/2, R0/2, R6/2 for 2_1 = (tau=1, n=1), 4_1 = (tau=2, n=1),
        0_2 = (tau=0, n=2), 6_1 = (tau=3, n=1)."""
        rows = self.spectrum()
        e = {}
        for E, tau, n, L in rows:
            e.setdefault((tau, n, L), E)
        e21 = e[(1, 1, 2)]
        return {"R4/2": e[(2, 1, 4)] / e21, "R0/2": e[(0, 2, 0)] / e21,
                "R6/2": e[(3, 1, 6)] / e21}
