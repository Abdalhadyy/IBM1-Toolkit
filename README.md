# ibm1-toolkit

Exact spectra and B(E2) values for the interacting boson model IBM-1 in its
extended consistent-Q form (ECQF), at a fixed boson number `N`, plus a
two-configuration IBM-1-CM space for configuration mixing between `N` and
`N + 2` bosons.

Everything is built from boson algebra in the **full** U(6) space: no
truncation, no approximation, no fitting. The largest space used by the tests
is `N = 9` (dimension 2002), and a full run of the test suite takes about one
second.

## What it computes

- Energy spectra of the ECQF Hamiltonian

  ```
  H = eps * n_d + kappa * Q(chi) . Q(chi)
  Q_m(chi) = [d^+ s + s^+ d~]^(2)_m + chi [d^+ d~]^(2)_m ,   d~_m = (-1)^m d_-m
  ```

- B(E2) values with the consistent-Q operator, `T(E2) = e_B * Q(chi_T)`
  (in units of `e_B`), via `B(E2; Li -> Lf) = |<Lf||T||Li>|^2 / (2 Li + 1)`.
  `be2()` works for even `Li + Lf` (its M = 0 matrix element exists); for odd
  `Li + Lf` the M = 0 element vanishes identically and `be2_odd()` is used,
  which raises the state to M = 1 and evaluates `<Lf 1|T_1|Li 0>` instead.
- The three dynamical-symmetry limits U(5), SU(3), O(6), used as analytic anchors
- A gamma-soft geometric solver (model B): the Bohr Hamiltonian with
  `v(beta) = a beta^2 + b beta^4 + c beta^6`, `Lambda^2 -> tau(tau+3)`, in the
  Bessel basis of a hard wall at `beta_M`, with exact kinetic energies
- A two-configuration space (IBM-1-CM): `H = P_N H_reg P_N + P_{N+2} (H_intr +
  Delta) P_{N+2} + H_mix`, with `H_mix = omega [(s+ s+) + (d+.d+) + h.c.]`

## Conventions

- Space: the symmetric irrep `[N]` of U(6), dimension `C(N+5,5)`.
- Basis: occupation numbers `(n_s, n_-2, n_-1, n_0, n_1, n_2)` with `sum = N`.
  Orbital 0 is `s` (`m = 0`); orbitals 1..5 are `d_m` with `m = -2,-1,0,1,2`.
- `d~_m = (-1)^m d_-m`.
- Clebsch-Gordan: `cg(j1,m1,j2,m2,J,M) = (-1)^(j1-j2+M) sqrt(2J+1) *
  wigner3j(j1,j2,J,m1,m2,-M)`; so `<2 0 2 0|0 0>^2 = 1/5` and
  `<2 0 2 0|2 0>^2 = 2/7`.
- The M = 0 subspace is used only for diagonalisation, because `H`, `Q.Q` and
  `L.L` are scalars.
- In the U(5) limit `kappa = 0`, so `chi` drops out of `H`; the U(5) tensor is
  used there, `chi_T = 0` (the `(2,0)` tensor of U(5)). In the SU(3) and O(6)
  limits `chi_T = chi` of the limit.
- Limits: U(5) at `eps = 1, kappa = 0`; SU(3) at `kappa = -1,
  chi = -sqrt(7)/2`; O(6) at `kappa = -1, chi = 0`. The overall energy scale is
  set by `(eps, kappa)` and is not fixed by the package.
- IBM-1-CM: `Delta` shifts the intruder configuration `N + 2`; the E2 operator
  is `e_B [Q(chi_reg) P_N + Q(chi_intr) P_{N+2}]`, so it conserves `N` and the
  cross block is exactly zero. Mixing enters B(E2) through the wave functions
  only.

## Install and run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt      # pytest, only for the test suite

python -m pytest                          # 61 tests, ~5 s
python examples/01_ecqf_limits.py
python examples/02_be2_table.py
python examples/03_cm_gate.py
python examples/04_gamma_soft.py
python figures/make_figure.py              # the summary figure (needs matplotlib)
```

The examples put the repository root on `sys.path`, so they run from a fresh
clone without installing the package. `pip install -e .` also works.

## Quick example

```python
from ibm1_toolkit import (Space, hamiltonian_dense, states_of, label_states,
                          be2_table)

N, eps, kappa, chi = 7, 0.8, -0.10, -0.60
sp = Space(N)
H = hamiltonian_dense(sp, eps, kappa, chi)
lab = label_states(states_of(H, sp.dense(sp.l2())))
b = be2_table(lab, sp.dense(sp.qop(0, chi)), [("2_1", "0_1"), ("4_1", "2_1")])

print(lab["2_1"]["E"] - lab["0_1"]["E"])          # first 2+ excitation energy
print(b["2_1->0_1"], b["4_1->2_1"])               # B(E2) in units of e_B^2
```

Two-configuration space:

```python
from ibm1_toolkit.cm import CMHamiltonian, P_GATE

cm = CMHamiltonian(7, P_GATE)                      # N = 7 normal, N + 2 = 9 intruder
wA, wB = cm.block_spectra(dict(P_GATE, omega=0.0))  # the two blocks, unmixed
H, T, L2 = cm.full(dict(P_GATE, omega=0.10))        # full space, mixing on
```

## The gamma-soft geometric solver (model B)

`ibm1_toolkit/geom.py` diagonalises the gamma-soft Bohr Hamiltonian in the
Bessel basis (`beta_max`, `n_max`, `tau_max` are explicit), and in the hard-wall
limit `a = b = c = 0` it reproduces the Bessel spectrum exactly
(`R4/2 = 2.198591`, `R0/2 = 3.031365`, `R6/2 = 3.589817`).
It does **not** compute B(E2) values yet (the `SO(5)` reduced matrix elements are
not implemented), it has no fitting, no data and no `N` (the geometric model has
no boson number), and its parameters are inputs, not physical statements.

The sextic algebra is `c = b^2/(4a)`, `beta_0^2 = -2a/b`, the barrier at
`beta_0/sqrt(3)` with height `-8a^2/(27b)`; note that the gate report places the
barrier at `(2/3) beta_0^2`, which is not a stationary point of `v` — the tests
use the exact algebra and prove the point is stationary.

## Figures

`figures/make_figure.py` rebuilds `figures/ibm1_ground_bands_2x2.png`, the 2x2
summary of the ground bands (U(5), SU(3), O(6) and the gamma-soft hard wall)
with `R4/2` under each panel. Every number in it is read from the package at
run time; matplotlib is the only extra dependency and it is not needed for the
package or the tests.

## What the tests check

`tests/test_limits.py` compares the numerical spectra and B(E2) values with
closed forms at **two** boson numbers (`N = 7` and `N = 9`), so that the `N`
dependence is tested and not a single number:

| limit | energies | B(E2) |
| --- | --- | --- |
| U(5) | `E(n_d) = n_d * eps` | `B(2_1->0_1) = N`, `B(4_1->2_1)/B(2_1->0_1) = 2(N-1)/N` |
| SU(3) | `L(L+1)` band, beta head at the `(2N-4,2)` Casimir difference | `B(2_1->0_1) = (2N)(2N+3)/10`, `B(4_1->2_1)/B(2_1->0_1) = (10/7)(2N-2)(2N+5)/[(2N)(2N+3)]` |
| O(6) | `R4/2 = 2.5`, `E(6_1)/E(2_1) = 4.5`, degeneracies | `B(2_1->0_1) = N(N+4)/5`, `B(4_1->2_1)/B(2_1->0_1) = (10/7)(N-1)(N+5)/[N(N+4)]` |

`tests/test_cm.py` checks the CM gate: at `omega = 0` each block reproduces
the standalone IBM-1 spectrum of the same parameters (agreement to 1e-14), the
full-space B(E2) of all twelve transitions of the reference table equals the
standalone value, the mixing matrix obeys `Delta n_d` in `{0, +2}` and
`Delta N = +2`, the E2 cross block is exactly zero, and `chi -> -chi` in a
single configuration is exact at `omega = 0` but not with mixing on.

`tests/test_geom.py` checks the geometric solver: the hard-wall spectrum
against the Bessel-zero formula for every tau and n, the three gate ratios, the
sextic equal-depth algebra (including that the barrier point is stationary) and
the approach to the O(5) value as the beta well stiffens.

`tests/test_fixes.py` covers the shared fixes: the CM Hamiltonian commutes with
L.L with mixing on, the O(5) multiplet dimensions from `l_of_tau`, and
`be2_odd()` against `be2()` on an even transition plus an odd one.

`tests/test_regression_gate.py` pins the package to the verification run it came
from: the twelve B(E2) values of the CM gate table and the N = 7 U(5) anchors,
stored as that run reported them.

`tests/test_operators.py` checks dimensions, hermiticity of every operator,
`[H, L.L] = 0` in all three limits, the exact `chi <-> -chi` symmetry of the
ECQF spectrum, and that `pair_annihilate` is the adjoint of `pair_create`.

## What this package does not do

- **No fits and no data.** It is a forward engine. There is no chi-square, no
  Bayesian inference, no parameter estimation, and no experimental data
  (no level schemes, no transition rates) included or implied.
- **No uncertainty analysis.** Nothing here propagates errors or claims that
  data constrain parameters.
- **No truncation studies.** Spaces are the full irrep `[N]`; there is no
  seniority or d-boson cutoff, and no check of how a truncated space would
  differ.
- **IBM-1-CM is a two-configuration space, not a full IBM-CM model.** Only one
  intruder configuration (`N + 2`) is included, the mixing term is the pair
  operator written above, and no three-body or higher terms are present.
- **The E2 operator is the linear (consistent-Q) one.** A quadratic operator
  would give different numbers, and is not implemented.
- **The parameters are inputs, not physical statements.** A parameter set in
  the examples is a representative point, not a fit to a nucleus.

## Provenance

The code is the research engine that was written and checked for a study of
IBM-1 parameter identifiability, reorganised into a package. The conventions,
operator definitions and numerical gates are those of that engine and are kept
unchanged; the tests reproduce its verification tables. The published
literature is not reproduced here and no result from an unpublished paper is
included.

## License

MIT. See `LICENSE`.
