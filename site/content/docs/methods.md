+++
title = "Methods"
description = "How gridflow computes a power flow: the conductor model, the element models, the solvers and how they decide that a result has converged, with their sources."
weight = 30
+++

## One model for every grid

gridflow solves one nodal model for every case. Each node terminal (a, b, c, n) that is
present and not solidly earthed is an unknown voltage. Every element contributes an
admittance matrix between its terminals, built from its primitive admittance `y` between
branch voltages `w = C·v` as `Cᵀ·y·C` (Arrillaga & Watson 2001, *Computer Modelling of
Electrical Power Systems*, §2.3). Terminals that end nowhere, such as the open end of a
line, are removed by Kron reduction (Kron 1939; Dörfler & Bullo 2013, IEEE TCAS-I 60(1)).
Zero-impedance links merge the nodes they join before anything is assembled.

Voltages are in per unit of each terminal's own base `U_n/√3`, with 1 MVA per phase, so
`y' = y·V_bi·V_bj/S_b` (Grainger & Stevenson 1994, *Power System Analysis*, §2.11, applied
per terminal). The matrix splits into the unknown terminals `L` and the source
terminals `S`:

```text
Y_LL·V_L = −Y_LS·V_S + i(V_L)
```

where `i(V)` holds the load and generator currents at the present voltages.

A **symmetric** solve keeps one terminal per node (the positive sequence) and is exact for
balanced grids. An **asymmetric** solve keeps every conductor. `Symmetry::Auto`, the
default, solves symmetric unless something in the grid is unbalanced: a node with a
neutral, without all three phases or with an earthing, a matrix line, a load or generator
with unequal per-phase values or on fewer than three phases.

## Element models

| Element | Model | Source |
|---|---|---|
| Line, sequence values | pi model; phase matrix self `(2·z₁ + z₀)/3`, mutual `(z₀ − z₁)/3` | Fortescue 1918; Kersting 2017, *Distribution System Modeling and Analysis*, 4th ed., §6.3–6.4 |
| Line, matrices | pi model over the given conductors, neutral kept | Kersting 2017, §6.4 |
| Transformer | per-phase units from `uk`, `pk`, `i0`, `p0`; magnetising branch split over both sides; windings paired by the clock number; off-nominal tap as a ratio | Chen, Chen & Lu 1991, IEEE TPWRD 6(1); Kersting 2017, ch. 8; Grainger & Stevenson 1994, §2.6, §2.9 |
| Source | ideal three-phase voltage behind `z = U_n²/S_k` (R/X and Z₀/Z₁ as given), star point earthed | IEC 60909-0:2016, §6.2 |
| Load, generator | ZIP: `I = conj(S_n)·(|u|/u_n)^k / ū`, k = 0, 1, 2; wye per phase, delta per phase pair | IEEE Task Force on Load Representation 1993, IEEE TPWRS 8(2) |
| Shunt | sequence admittances to earth | Kersting 2017, §6.3 |
| Generator control | fixed cos φ, cos φ(P), Q(U), P(U) as steady-state characteristics | EN 50549-1:2019, §4.7.2–4.7.3; VDE-AR-N 4105:2018-11 (cos φ(P) standard curve) |

Fixed cos φ and cos φ(P) depend on the active power only and set the reactive power once
per scenario. Q(U) and P(U) are part of the equations both solvers solve: each iteration
evaluates the characteristic at the current voltage, so a converged result lies on it.
There is no outer control loop and no damping factor to tune.

## Solvers

**Fixed point (default first).** With `Y_LL` factorised once,

```text
V⁺ = Y_LL⁻¹ · (b + i(V)),   b = −Y_LS·V_S
```

started from the no-load solution `Y_LL⁻¹·b`, which carries every transformer phase shift
exactly (Bolognani & Zampieri 2016, IEEE TPWRS 31(1), §III; multiphase: Bernstein, Wang,
Dall'Anese, Le Boudec & Zhao 2018, IEEE TPWRS 33(6), §III). One iteration is a load-current
update and one triangular solve. Anderson acceleration over the last five iterates speeds
it up (Walker & Ni 2011, SIAM J. Numer. Anal. 49(4)). It restarts its history when the
residual grows tenfold over the best seen (Evans, Pollock, Rebholz & Xiao 2020, SIAM J.
Numer. Anal. 58(1), §5). Without a new best for 15 iterations it stops as stagnated.

**Newton.** The current mismatch `F(V) = Y_LL·V − b − i(V)` is solved in rectangular
coordinates (current injection: Garcia, Pereira, Carneiro, da Costa & Martins 2000, IEEE
TPWRS 15(2); four conductors: Penido, de Araujo, Carneiro, Pereira & Garcia 2008, IEEE
TPWRS 23(2)). The Jacobian is `Y_LL` plus the load derivatives, taken with Wirtinger
calculus so that voltage-dependent loads and Q(U) and P(U) controls stay exact, including
the coupling of a three-phase control over its phases (Kreutz-Delgado 2009,
arXiv:0906.4835, §4). Steps are damped by backtracking on ‖F‖₂ (Armijo, factor ½; Dennis
& Schnabel 1996, *Numerical Methods for Unconstrained Optimization and Nonlinear
Equations*, §6.3).

**Auto.** `Method::Auto`, the default, runs the fixed point and falls back to Newton if
the fixed point stops. Heavily loaded and meshed grids converge either way.

**Linear algebra.** A sparse LU in the style of KLU (Davis & Palamadai Natarajan 2010,
ACM TOMS 37(3), Alg. 907), built from [faer](https://github.com/sarah-quinones/faer-rs):
an approximate minimum degree ordering of the columns on the pattern of A + Aᵀ (Amestoy,
Davis & Duff 1996, SIAM J. Matrix Anal. Appl. 17(4)), then a left-looking factorisation
with partial pivoting (Gilbert & Peierls 1988, SIAM J. Sci. Stat. Comput. 9(5)). Network
matrices are very sparse and nearly symmetric, which is where this beats supernodal
methods. The ordering is computed once per grid and symmetry and reused by every solve and
every scenario; a zero or non-finite pivot is reported as a singular grid, not solved.

## Convergence

The tolerance (default `1e-8` pu) bounds the largest voltage change of the last iteration
over all terminals. A result is returned only when it is reached. Otherwise the error
lists each method tried with its stop reason (iteration limit, stagnation, divergence,
non-finite values, singular matrix), the last residual and the terminal where it was
largest, with any Q(U) or P(U) generator at that node. The fixed point diverges where a part of the grid is tied to earth only weakly,
for example by line capacitance behind an unearthed winding; `Method::Auto` then continues
with Newton. The
fixed point runs at most 100 iterations, Newton at most 20, unless `max_iterations` says
otherwise.

## Flows after the solve

Branch currents are the element matrices times the solved voltages, so they are exact for
the converged state. A source's power is the current balance at its node, exact even for a
very stiff source. Currents through links, which have no impedance, are the minimum-norm
split of what each merged node passes on: the equal-admittance Laplacian
`L·φ = −d`, `f_uv = φ_u − φ_v` (Dörfler, Simpson-Porco & Bullo 2018, Proc. IEEE 106(5),
§II.B).

## Batches

A batch changes loads, generators and source voltages per scenario. The network and its
factorisation are therefore shared. Scenarios run in blocks of 32: every fixed-point
iteration solves all unconverged scenarios of a block with one multi-right-hand-side
triangular solve, and converged scenarios drop out (scenario-batched fixed point: Salazar
Duque, Giraldo, Vergara & Nguyen 2024, IJEPES 162, 110275). Scenarios that stop are retried
with Newton. Blocks are spread over threads. A block's arithmetic never depends on the
thread count, so results are bitwise identical for any number of threads.

## State estimation

The unknowns are the free terminal voltages, the current of every load and generator
connection, and the source voltage magnitude (in an asymmetric estimate also its negative
and zero sequence, held near zero by a 2 % prior after the unbalance limit of EN
50160:2010). Kirchhoff's current law at every terminal is linear in them and enters as an
exact constraint; measurements and pseudo-measurements enter the weighted least-squares
objective `J(x) = Σ (z_i − h_i(x))²/σ_i²` (Schweppe & Wildes 1970, IEEE TPAS 89(1);
connection currents as unknowns: Baran & Kelley 1995, IEEE TPWRS 10(1), and Lu, Teng & Liu
1995, IEEE TPWRS 10(1)). Each Gauss–Newton step solves the Lagrangian system

```text
[ HᵀWH  Cᵀ ] [ Δx ]   [ HᵀW·r ]
[ C     0  ] [ λ  ] = [ −C·x  ]
```

with the constraint rows scaled to the gain matrix (Aschmoneit, Peterson & Adrian 1977,
PICA; Abur & Gómez Expósito 2004, *Power System State Estimation*, ch. 3), damped by
backtracking on `J`. The start is the power flow of the measured or else scheduled
powers. The system is factorised as `LDLᵀ` after a diagonal shift of 1e-13 relative to each
row (`+` on the states, `−` on the constraints), which makes it quasi-definite so that any
symmetric ordering factorises without pivoting (Vanderbei 1995, SIAM J. Optim. 5(1)).
Iterative refinement against the unshifted matrix then removes the shift from every step
(Wilkinson 1963, *Rounding Errors in Algebraic Processes*, ch. 3). The factorised system is
kept while the steps shrink fast (the chord method; Kelley 1995, *Iterative Methods for
Linear and Nonlinear Equations*, ch. 5), so most estimates factorise once. Convergence is
the same test as for a power flow.

The normalized residual of measurement `i` is `r_i/√Ω_ii`, with `Ω = R − H·E·Hᵀ` and `E`
the state block of the inverse Lagrangian matrix (Handschin, Schweppe, Kohlas & Fiechter
1975, IEEE TPAS 94(2); Abur & Gómez Expósito 2004, ch. 5). It is computed when first asked
for, one solve per measurement. Source voltages are the only unknowns without a
pseudo-measurement, so the estimate is refused as `not_observable` when the variance of one
of them, its diagonal entry of `E`, exceeds (0.1 pu)², and when the factorisation fails.
