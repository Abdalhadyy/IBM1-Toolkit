"""Clebsch-Gordan coefficients and 3j symbols for integer angular momenta.

Conventions (kept identical to the original research code):

    3j symbols follow the Racah formula in double precision, and

        cg(j1, m1, j2, m2, J, M) = <j1 m1 j2 m2 | J M>
                                 = (-1)^(j1-j2+M) sqrt(2J+1) wigner3j(j1,j2,J,m1,m2,-M)

    so that <2 0 2 0|0 0>^2 = 1/5 and <2 0 2 0|2 0>^2 = 2/7.
"""
from math import factorial, sqrt


def wigner3j(j1, j2, j3, m1, m2, m3):
    """3j symbol for integer j (Racah formula, double precision)."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    f = lambda n: float(factorial(int(round(n)))) if n >= 0 else 0.0
    delta = (f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3)
             / f(j1 + j2 + j3 + 1))
    pref = sqrt(delta * f(j1 + m1) * f(j1 - m1) * f(j2 + m2)
                * f(j2 - m2) * f(j3 + m3) * f(j3 - m3))
    s = 0.0
    for k in range(0, 200):
        d1 = j1 + j2 - j3 - k
        d2 = j1 - m1 - k
        d3 = j2 + m2 - k
        d4 = j3 - j2 + m1 + k
        d5 = j3 - j1 - m2 + k
        if min(d1, d2, d3, d4, d5) < 0:
            if k > j1 + j2 + j3:
                break
            continue
        s += (-1) ** k / (f(k) * f(d1) * f(d2) * f(d3) * f(d4) * f(d5))
    return (-1) ** (j1 - j2 - m3) * pref * s


def cg(j1, m1, j2, m2, J, M):
    """Clebsch-Gordan <j1 m1 j2 m2 | J M>."""
    return ((-1) ** (j1 - j2 + M)) * sqrt(2 * J + 1) * wigner3j(
        j1, j2, J, m1, m2, -M)
