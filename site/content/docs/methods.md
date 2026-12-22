+++
title = "Methods"
description = "The conductor model, element models and solvers behind every gridflow calculation, how convergence is decided, and the sources of each equation."
weight = 30

[extra]
head_title = "Power flow methods and equations"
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
| Line with a neutral | pi model over a, b, c, n of the [four-core cable](#four-core-cables) of the given positive sequence | Carson 1926; Kersting 2017, §4.1.4 |
| Transformer | per-phase units from `uk`, `pk`, `i0`, `p0`; magnetising branch split over both sides; windings paired by the clock number; off-nominal tap as a ratio; [phase shift](#phase-shift) | Chen, Chen & Lu 1991, IEEE TPWRD 6(1); Kersting 2017, ch. 8; Grainger & Stevenson 1994, §2.6, §2.9 |
| Source | ideal three-phase voltage behind `z = U_n²/S_k` (R/X and Z₀/Z₁ as given), star point earthed | IEC 60909-0:2016, §6.2 |
| Load, generator | ZIP: `I = conj(S_n)·(|u|/u_n)^k / ū`, k = 0, 1, 2; wye per phase, delta per phase pair | IEEE Task Force on Load Representation 1993, IEEE TPWRS 8(2) |
| Shunt | sequence admittances to earth | Kersting 2017, §6.3 |
| Generator control | fixed cos φ, cos φ(P), Q(U), P(U) as steady-state characteristics | EN 50549-1:2019, §4.7.2–4.7.3; VDE-AR-N 4105:2026-03 §5.7.2.4 Fig. 7 (static Q(U)), 2018-11 §5.7.2 (simplified cos φ(P) example), IEEE 1459-2010 §3.1.1.4 (optional VA limit per connection) |

Fixed cos φ and cos φ(P) depend on the active power only and set the reactive power once
per scenario. Q(U) and P(U) are part of the equations both solvers solve: each iteration
evaluates the characteristic at the current voltage, so a converged result lies on it.
There is no outer control loop and no damping factor to tune.

### Four-core cables

A line given by sequence values with a `neutral` becomes the four-core cable whose phases have
exactly the given `z₁ = r₁ + j·x₁` per metre, by Carson's equations with earth return truncated
to their first terms (Carson 1926, *Wave propagation in overhead wires with ground return*, Bell
System Technical Journal 5(4); Kersting 2017, §4.1.4):

```text
z_ii = r_i + ωμ₀/8 + j·(ωμ₀/2π)·ln(D_e/GMR_i)
z_ij =       ωμ₀/8 + j·(ωμ₀/2π)·ln(D_e/D_ij)        D_e = 2·e^(1/2 − γ)·√(ρ/(ωμ₀)) ≈ 658.9·√(ρ/f) m
```

The phase conductor is a round aluminium conductor of the cross-section `r₁` implies
(0.028264 Ω·mm²/m, IEC 60889), `GMR = e^(−1/4)·radius`; the four cores sit at the corners of a
square in the order a, b, c, n, whose side makes the phases' geometric mean distance give
`x₁` exactly; the neutral has `ratio` times a phase's cross-section. For NAYY 4×150 SE
(0.2067 + j0.0804 Ω/km) this gives 137 mm² and a core spacing of 16.5 mm, the cable's own
dimensions. The arrangement is untransposed, as a real four-core cable is: a phase beside the
neutral couples more than the one across. Only the absolute size is assumed, and it enters
every element alike as the impedance of the earth return: a copper conductor taken as aluminium
changes that term by about 2 %. Sector-shaped cores and eddy currents change a cable's matrix by
a few percent (Urquhart & Thomson 2015, IET Generation, Transmission & Distribution 9(16));
`MatrixParameters::from_geometry` takes measured positions and radii instead.

At 50 Hz and 100 Ω·m the truncated series differs from the full one by 0.03 % for conductors
0.7 m from the earth's surface and 0.3 % at 8 m (OpenDSS `FullCarson`); it agrees with OpenDSS's
`Carson` matrices within 1e-4 ([verification](@/docs/verification.md)).

### Zigzag windings

Each phase of a zigzag winding is two half windings on two limbs in series opposition, so its
voltage to the star point is the difference of two limb voltages of the other side,
`v_p = (wᵢ − wⱼ)/n` with `n = 3·|w|/u_z`. The clock number names the pair of limbs: odd
opposite a star, even opposite a delta winding. The rated short-circuit impedance lies
between `v_p` and `wᵢ − wⱼ`.

Zero sequence cancels in the difference: the two sides are uncoupled in it, and the zigzag
side has an impedance to earth of its own. Transformer nameplates rarely give it; gridflow
takes a tenth of the short-circuit impedance, the convention of Power Grid Model. Where an
earth fault close to the transformer matters, compare with the manufacturer's value.

### Phase shift

A tap that adds `k` times the rated voltage at the angle α gives its winding the voltage
`t = 1 + k·e^{jα}`: `|t|` scales the ratio and `arg t` turns the voltage, together with
`shift_deg`. In a symmetric solve the turn is part of the complex ratio
(Zimmerman & Murillo-Sánchez 2024, [MATPOWER User's
Manual](https://matpower.org/docs/MATPOWER-manual-8.0.pdf) 8.0, §3.2, eq. 3.2).

A CGMES model's phase tap changers give their angle and ratio per step by Annex D of the CGMES
2.5 technical specification (IEC 61970-600-1 Ed. 2): linear, symmetrical (`2·atan(n·u/2)`,
§D.4.2) and asymmetrical (§D.6.2), with the series reactance between `xMin` and `xMax` by §D.4.3
and §D.6.3; see [CGMES models](@/docs/cgmes.md#what-is-read).

In an asymmetric solve it is a real matrix over the phase voltages, because a phase shifter
adds voltages of the other phases to each phase. It turns the positive sequence by φ and the
negative sequence by −φ, as a vector group does (Kirtley 2011, [Introduction to Electric Power
Systems](https://eng.libretexts.org/Bookshelves/Electrical_Engineering/Electro-Optics/Introduction_to_Electric_Power_Systems_(Kirtley)/04:_Introduction_to_symmetrical_components/4.05:_Transformers),
§4.5). The quadrature part is a difference of two phase voltages, so the zero sequence passes
unturned and sees the in-phase part of the tap only. The stage has no losses. The
short-circuit impedance is the one at the given position.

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
the fixed point stops. With a generator that [holds a voltage](#voltage-control) it runs
Newton alone. Heavily loaded and meshed grids converge either way.

**Linear algebra.** A sparse LU in the style of KLU (Davis & Palamadai Natarajan 2010,
ACM TOMS 37(3), Alg. 907): an approximate minimum degree ordering of the columns on the
pattern of A + Aᵀ (Amestoy, Davis & Duff 1996, SIAM J. Matrix Anal. Appl. 17(4)), then a
left-looking factorisation (Gilbert & Peierls 1988, SIAM J. Sci. Stat. Comput. 9(5)) whose
pivots stay on the diagonal unless a much larger entry stands below it (Duff, Erisman & Reid
2017, *Direct Methods for Sparse Matrices*, §5.2.3). Network matrices are very sparse and
nearly symmetric, which is where this beats supernodal methods. The ordering is computed once
per grid and symmetry and reused by every solve and every scenario; a zero or non-finite pivot
is reported as a singular grid, not solved. Right-hand sides are solved eight at a time.

## Reproducible results

One version of gridflow gives the same bits on every platform
(Linux, macOS and Windows, x86-64 and ARM, WebAssembly in the browser) and for any number of
threads. System math libraries disagree in the last bit (Gladman, Innocente, Mather &
Zimmermann 2024, [*Accuracy of Mathematical Functions*](https://hal.science/hal-03141101)), so
sines, cosines, exponentials and powers come from one portable implementation, the Rust port
of musl's libm; square roots and the four operations are exact everywhere (IEEE 754-2019,
§5.4.1). No code path depends on what the processor supports. A test pins the bits of power
flows, short circuits, estimation and transformer ageing on Linux, macOS, Windows and
WebAssembly. Results may differ in the last digits between versions; 32-bit x86 without SSE2
is not covered.

The guarantee ends at gridflow's results. `Complex::norm`, `Complex::arg`, `f64::sin` or NumPy's
`abs` and `angle` applied to them use the platform's functions again. Portable magnitudes are
`u_pu`, `u_neutral_pu` or `norm_sqr().sqrt()`; other functions come from the `libm` crate, and a
clippy `disallowed-methods` list, as in gridflow's
[`clippy.toml`](https://github.com/hupe1980/gridflow/blob/main/clippy.toml), keeps the platform's out.

## Convergence

The tolerance (default `1e-8` pu) bounds the largest voltage change of the last iteration
over all terminals. A result is returned only when it is reached. Otherwise the error
lists each method tried with its stop reason (iteration limit, stagnation, divergence,
non-finite values, singular matrix, unsolvable), the last residual and the terminal where it was
largest, with any generator at that node that holds a voltage or follows it by Q(U) or P(U).
Newton's attempts also give the largest current mismatch in amperes and its terminal.

**Unsolvable.** Past the nose of the PV curve no operating point exists. Newton's iterate then
settles where ‖F‖ has a non-zero minimum and the Jacobian is singular: the optimal step length
of Iwamoto & Tamura (1981, IEEE Trans. PAS 100(4)) goes to zero, and the remaining mismatch
measures how far the case is from solvable (Overbye 1994, IEEE TPWRS 9(3), §II–III). Newton
stops as `unsolvable` after four damped steps in a row that each lower ‖F‖ by less than 1 %,
and the error names the terminal with the largest mismatch: reduce the load or reinforce the
grid there.

**Kirchhoff's law per island.** Every solution carries `islands()`, one row per supplied island
(the components of supplied nodes joined by closed lines, links and transformers; Tarjan 1975,
J. ACM 22(2)). The row gives the residual of the network equations `F(V) = Y·V − b − i(V)` at the
reported voltages, element by element: the largest current mismatch in amperes, its terminal,
and the mismatch relative to the terms that meet there, `|F_k| / (Σ|y_kj|·|v_j| + Σ|i_k|)`, the
componentwise backward error of Oettli & Prager (1964, Numer. Math. 6, Theorem 1). It does not
reuse the solver's stopping test, so it shows that the equations hold, not only that the
iteration stopped moving. `Grid::check` computes the same table, and every result table, from
voltages another tool computed for the grid. The fixed point diverges where a part of the grid is tied to earth only weakly,
for example by line capacitance behind an unearthed winding; `Method::Auto` then continues
with Newton. The
fixed point runs at most 100 iterations, Newton at most 20, unless `max_iterations` says
otherwise.

## Voltage control

The generators that hold a voltage at one connection share one unknown: their reactive
power `Q` per phase connection, positive when produced. It joins the node voltages in the
current-injection Newton (da Costa, Martins & Pereira 1999, IEEE TPWRS 14(4)), with the
equation

```text
Q − clamp(Q − γ·(U − U_set + s·Q), Q_min, Q_max) = 0
```

where `U` is the mean voltage over the connections, at the generator's own node or at the node
it holds, and `s` the slope of a static var compensator, its voltage drop per reactive power
produced (Kundur 1994, *Power System Stability and Control*, §11.2.2; 0 for a machine). A
solution either meets the set point
with `Q` inside the limits, or has `Q` at a limit and the voltage on the side that limit
explains: the limits as a complementarity problem (Sundaresh & Rao 2014, Electr. Power Syst.
Res. 109), without switching nodes between types in an outer loop. The equation is piecewise
smooth, and Newton takes the piece the iterate lies on, so a generator enters and leaves a
limit as the iteration goes (Hintermüller, Ito & Kunisch 2002, SIAM J. Optim. 13(3)). `γ` is
the size of the node's admittance; it scales the equation and does not change its solutions.
Newton's step length minimizes the mismatch with each balance row divided by its node's
admittance and each hold row by `γ` (Dennis & Schnabel 1996, *Numerical Methods for
Unconstrained Optimization*, §7.1): an ideal source's admittance would otherwise drown the last
correction of a reactive power in rounding.

Newton starts from 1 pu at every node, turned by the transformers' phase shifts between the node
and its source. In transmission networks the angles may lie far from there, so on grids with a
held voltage the steps, and the norm that damps them, are those of the power balance in polar
coordinates, magnitude and angle (Tinney & Hart 1967, IEEE Trans. PAS 86(11)). With limits it solves
twice: first without them, which is the answer if every `Q` lies within its limits, and
otherwise from there with them. Where generators at their limits leave two solutions, this
start leads to the one with the high voltage.

## Flows after the solve

Branch currents are the element matrices times the solved voltages, so they are exact for
the converged state. A source's power is the current balance at its node, exact even for a
very stiff source. Links have no impedance, so their currents follow from what each merged
node passes on: where they form a tree, summed from its ends inward; around a loop, as the
minimum-norm split of the equal-admittance Laplacian
`L·φ = −d`, `f_uv = φ_u − φ_v` (Dörfler, Simpson-Porco & Bullo 2018, Proc. IEEE 106(5),
§II.B).

## Batches

A batch changes loads, generators, source voltages, branch statuses and line parameters per
scenario. Scenarios with the same statuses and impedances (a state) share the network and its
factorisation; each state's network is built when it is solved and dropped after. States
with many scenarios are solved one after another over all threads, the rest in parallel,
one state per thread. Scenarios run in blocks of 32: every fixed-point
iteration solves all unconverged scenarios of a block with one multi-right-hand-side
triangular solve, and converged scenarios drop out (scenario-batched fixed point: Salazar
Duque, Giraldo, Vergara & Nguyen 2024, IJEPES 162, 110275). Scenarios that stop are retried
with Newton. Blocks are spread over threads. A block's arithmetic never depends on the
thread count, so results are [bitwise identical](#reproducible-results) for any number of threads and on
every platform.

## Tap regulation

Tap positions are a discrete outer loop around the power flow (Peterson & Scott Meyer 1971,
IEEE TPAS 90(1)): every round is a converged power flow at given positions, and each
regulator's controlled voltage decides its next position. Regulators are ranked by the
number of regulated transformers between a source and them and decided rank by rank from
the source outward. A regulator's first move is predicted from the turns ratio: the
controlled voltage scales with the tapped winding's rated voltage, up when the tap is on the
controlled side and down otherwise, which is exact for an unloaded transformer on a stiff
source. Later moves are one position each, stopping when the strategy's condition holds, at
a limit, or between two adjacent positions that straddle the band (the one closer to the set
point is kept). For `band`, a secant through the last two solves decides whether a position
nearer the starting one is also in the band, so the result is the in-band position nearest
the start. A rank that is still moving after `2·(range + 1) + 2` rounds is an error. A
changed position only restamps its transformer; the network is rebuilt and refactorised for
it.

The controlled voltage is the positive-sequence (Fortescue 1918, AIEE Trans. 37) phase
voltage and current at the controlled side, behind the line-drop compensation impedance,
`√3·|U₁ − I₁·Z|` (Kersting 2017, *Distribution System Modeling and Analysis*, ch. 7).

In a batch, every scenario runs this search on its own. Each round solves the scenarios that
still move, grouped by their tap positions, with the lockstep batch solver on the network of
those positions. A scenario that returns to positions it has just solved reuses that solve.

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
powers, solved to 1e-3: a start only has to lie where the steps contract. Backtracking on
`J` is valid from a point that satisfies Kirchhoff's law, which such a start may not; when
the first full step raises `J`, the estimator first moves to the nearest point that does,
`min ‖Δx‖_G subject to C·Δx = −C·x` in the gain's metric `G` (the same system with the fit's
right-hand side zero: the normal step of composite-step methods; Nocedal & Wright 2006,
*Numerical Optimization*, §18.5), and continues from there.

The system is factorised as a block `LDLᵀ` in an order taken from the network rather than
computed for the larger system: pin by pin in the power flow's minimum-degree order, the
currents of the connections first eliminated at the pin, then one block of the pin's voltage
and its Kirchhoff multipliers, the source unknowns last. The factor then fills like the
admittance matrix's (George & Liu 1981, *Computer Solution of Large Sparse Positive Definite
Systems*, ch. 6). Pivoting a voltage together with the multipliers that bind it makes each
pivot a small saddle-point matrix that is invertible through the pin's own admittance, also
at a junction without any measurement: through the Schur complement of its voltage or its
multiplier part, or through their coupling, whichever bounds the multipliers, and by
Gauss–Jordan elimination with partial pivoting when none does (block pivots for symmetric
indefinite systems: Duff, Gould, Reid, Scott & Turner 1991, IMA J. Numer. Anal. 11(2);
multipliers bounded as in Bunch & Kaufman 1977, Math. Comp. 31(137)). The elimination tree and the rows of `L` are
computed once per grid (Liu 1990, SIAM J. Matrix Anal. Appl. 11(1)); each factorisation is
the up-looking algorithm with no symbolic work (Davis 2006, *Direct Methods for Sparse
Linear Systems*, ch. 4). Iterative refinement (Wilkinson 1963, *Rounding Errors in
Algebraic Processes*, ch. 3) solves each step to a residual of 1e-6 of its right-hand side,
which leaves the iteration count unchanged (inexact Newton; Dembo, Eisenstat & Steihaug
1982, SIAM J. Numer. Anal. 19(2)); a system the block factor does not solve to that is
solved by sparse LU instead. The factorised system is kept while the steps shrink fast (the
chord method; Kelley 1995, *Iterative Methods for Linear and Nonlinear Equations*, ch. 5),
so most estimates factorise once. Convergence is the same test as for a power flow.

A line-to-line reading is the magnitude (or angle) of `u_t − u_t'`, `t'` the phase after `t`; with
one conductor per node that is `(1 − a²)·u_a`, a = 1∠120°. Like a phase voltage it is a linear
form of the unknowns under a magnitude, so its row of the Jacobian has the same formula (Abur &
Gómez Expósito 2004, ch. 2).

The normalized residual of measurement `i` is `r_i/√Ω_ii`, with `Ω = R − H·E·Hᵀ` and `E`
the state block of the inverse Lagrangian matrix (Handschin, Schweppe, Kohlas & Fiechter
1975, IEEE TPAS 94(2); Abur & Gómez Expósito 2004, ch. 5). It is computed when first asked
for, one solve per measurement. Source voltages are the only unknowns without a
pseudo-measurement, so the estimate is refused as `not_observable` when the variance of one
of them, its diagonal entry of `E`, exceeds (0.1 pu)², and when the factorisation fails.

### Tap positions

A two-winding transformer's admittance depends on an in-phase tap only through the tapped
winding's voltage `u(p)`, and every entry between pins `l` and `m` scales as `1/(u_l·u_m)`.
So `Y(p) = D(p)·(Y₀ − E)·D(p) + E`, with `Y₀` the admittance at the given position, `D` the
factor `u(p₀)/u(p)` on the tapped side's pins and `E` the star point's earthing. Each
estimated tap adds one continuous unknown per transformer, shared by its phases, bounded by
its range and rounded to the nearest step afterwards (Stieners, Numair & Vanin 2026,
*Scalable Transformer Tap Estimation for Realistic MV/LV Distribution Networks*,
arXiv 2612.06052, §2.2.2, eqs. 17, 20, 21); the objective stays weighted least squares.
Kirchhoff's law becomes bilinear in the tap and the voltages. Steps linearise it (sequential
quadratic programming with the Gauss–Newton Hessian) and backtrack on the ℓ₁ merit
`J + μ·‖c(x)‖₁` (Han 1977, JOTA 22(3); Nocedal & Wright 2006, §15.4). A tap's unknown is
eliminated next to its transformer's first pin, which adds no fill. A step past the range is
projected onto it; a tap projected twice in a row is held at the limit (an active-set step;
Nocedal & Wright 2006, §16.5). The prior at the given position, σ = half the range, keeps an
unmetered tap determined; its posterior σ, the tap's diagonal entry of the inverse system,
costs one sparse solve along the elimination tree (Gilbert 1994, SIAM J. Matrix Anal. Appl.
15(1)). A second estimate at the rounded positions gives the tables.

The χ² threshold of `bad_data` inverts the regularized incomplete gamma function, from its
series and continued fraction (Abramowitz & Stegun 1964, 6.5.29 and 6.5.31), by bisection.

## Short circuit

Short-circuit currents follow the equivalent voltage source method of IEC 60909-0:2016.
The short-circuit model is the grid with the following changes:
- loads and generators without short-circuit data, shunts, line capacitances and magnetising
  branches removed;
- each source replaced by the feeder impedance `Z_Q = c·U_n²/S''_kQ`;
- for maximum currents, transformer impedances multiplied by `K_T = 0.95·c_max/(1 + 0.6·x_T)`;
- for minimum currents, line resistances raised to `[1 + 0.004·(θ − 20 °C)]·R₂₀`.

It is assembled conductor by conductor like the power flow's network and factorised once.
A node's Thevenin matrix `Z_TT` holds the entries of `Y⁻¹` for its conductors. Each entry is
computed as `(U⁻ᵀe_i)ᵀ(L⁻¹e_j)` from the LU factors (the sparse vector method; Tinney,
Brandwajn & Chan 1985, IEEE TPAS 104(2)). Both vectors are nonzero only along an
elimination path, so an entry costs a few dozen operations instead of a full solve. The pre-fault voltages `E_T` are the model's no-load state,
which carries the vector-group shifts, scaled so the faulted node's phases have magnitude
`c`. The faulted conductors carry currents `I` into the fault point `s`:

```text
(Z_TT + Z_c)·I + V_s·𝟙 = E_T,   V_s = Z_e·ΣI (earthed)   or   ΣI = 0
```

This is the phase-frame fault analysis of Kersting (2017, *Distribution System Modeling
and Analysis*, short-circuit studies). On a transposed three-wire line it reproduces the
sequence-network formulas. The fault impedance `Z_f` sits where the textbook fault models
put it (Grainger & Stevenson 1994, *Power System Analysis*, unsymmetrical faults):
- an earth fault: `Z_e = Z_f`, with the conductors joined;
- a two-conductor fault: `Z_c = Z_f/2` on each conductor;
- a three-phase fault: `Z_c = Z_f` on each phase.

Every phase choice of a fault type is solved, and the worst one is kept: the largest phase
current for maximum currents, the smallest for minimum currents.

Units that feed the fault enter in two ways:
- A machine is an admittance `1/Z` of the positive and the negative sequence behind the
  no-load voltage, with its star point unearthed. A synchronous one has
  `Z = K_G·(R_G + j·X_d'')` with `K_G = (U_n/U_rG)·c_max/(1 + x_d''·sin φ_rG)`, and `K_G = 1`
  for minimum currents; an asynchronous one `|Z| = U_rM²/(S_rM·I_LR/I_rM)`.
- A converter is a source of positive-sequence current `k·I_r` without internal impedance
  (IEC 60909-0:2016, definitions 3.25 to 3.27). It raises the voltages at the fault by
  `Z_Tj·I_j`, and the faulted conductors carry `G·Z_Tj·I_j` more, with `G` the solution matrix
  of the equations above (for three-phase faults Thurner & Braun 2018, arXiv:1802.01502,
  eq. 12 and 13).

A fault current is linear in each converter's current, so the sum of the magnitudes is the
largest current any angles of the converters can give, and that is the maximum current.
`Y` is symmetric in the phase frame, so one solve per faulted conductor gives the transfer
impedances `Z_Tj` from every converter.

The peak current is `i_p = √2·(κ·I_source + I_converters)` (Gomes Guerreiro et al. 2023, IEEE
Access 11, eq. 2): a converter limits its current to its amplitude. Without converters that is
`κ·√2·I_k''`, with `κ = 1.02 + 0.98·e^(−3R/X)`. By the standard's
method C, `R/X` is that of the fault loop in a second model whose reactances are scaled to
the equivalent frequency `0.4·f`, times 0.4. The loop impedance is `(E_t − V̄_s)/I_t` of the
reported conductor; in this model a synchronous machine takes the standard's fictitious
resistance, 0.05, 0.07 or 0.15 of `X_d''` by its rated voltage and power. The thermal equivalent current is `I_th = I_k''·√(m + n)` with `n = 1`
and `m = [e^(4·f·T_k·ln(κ−1)) − 1]/(2·f·T_k·ln(κ−1))`.

Nodes are calculated in parallel blocks, and the results do not depend on the thread count.
`Grid::fault` superposes the fault currents on the no-load state, `V = E − Y⁻¹·I`, and
reports the grid's tables at that state.

## Hosting capacity

The hosting capacity follows the approach of Bollen and Hassan (2011, *Integration of
Distributed Generation in the Power System*): an added power `P` at a node is acceptable
while every performance index stays within its limit. The indices are:
- the phase voltages, to the neutral where the node has one, within `[u_min, u_max]`;
- optionally their change against the base case (without the addition), within `Δu_max`;
- the loading of every rated line and transformer, within `max_loading`.

The margin `m(P)` is the smallest slack of all of them, in per unit or loading:

```text
m(P) = min( u_max − u_i(P),  u_i(P) − u_min,  Δu_max − s·(u_i(P) − u_i(0)),  max_loading − loading_b(P) )
```

over every phase `i` and branch `b`, with `s = +1` for generation (a rise) and `−1` for
load (a drop).

The capacity is the largest `P` with `m(P) ≥ 0` in a converged power flow. Each candidate
node gets a probe load in a copy of the grid, `P` at the chosen power factor (negative for
generation). Per node the search keeps a bracket `[P_lo, P_hi]`, where `P_lo` is feasible
and `P_hi` is infeasible or did not converge:
1. Before the bracket, the margins are extrapolated linearly to zero (by at least 1.5× and
   at most 8× per trial; after 8 trials straight to the cap).
2. Inside the bracket, the Illinois variant of regula falsi (Dowell & Jarratt 1971, BIT 11)
   chooses the next trial, kept within the inner 98 % of the bracket.
3. Where a trial did not converge, and after 12 trials in the bracket, the bracket is
   halved, in the logarithm while it spans more than a factor 4.

Steps 1 and 2 interpolate each kind of limit on its own (the smallest voltage-high,
voltage-low, voltage-change and loading margin) and take the earliest zero. The overall
`m(P)` has a kink where one kind takes over from another, for example a voltage limit at
the node and the loading of the line feeding it. Interpolating across the kink takes many
small steps; interpolating each kind does not.

The search stops when `P_hi − P_lo ≤ max(tol·P_hi, 1 W)` and reports `P_lo` with the limit
that binds at `P_hi`. These phases end every node's search within a fixed number of
rounds. Each round solves the nodes still searching as one batch; only node voltages and
branch loadings are evaluated per scenario.

## Operating envelopes

An operating envelope is a flexible power per connection added to the known load of a
time step, bounded by the voltage band and thermal ratings and recomputed each period (de
Carvalho, Capitanescu, Rasic, Toubeau & Vallée 2026, *Allocation of Dynamic Operating
Envelopes in Radial Distribution Networks*, CIRED 2026, Sec. II; Liu, Ochoa, Wong &
Theunissen 2022, IEEE Trans. Smart Grid 13(6), for envelopes from an optimal power flow).
gridflow allocates equally: the same `P` at every connection, import `P ≥ 0` drawn and
export fed in, balanced over the connection's phases.

Per step and direction the envelope is the hosting capacity of all connections together,
with the step's forecast as the base: the same margin `m(P)` without the voltage-change
term, the same bracketing search. Steps are searched in parts of 512; each round solves
the active searches of a part, import and export, as one batch. A failed base solve gives
zero with `not_converged`. Otherwise the switched network supplies a flag for each phase.
A disconnected selection gives zero with `unsupplied` before checking for an existing
violation (`base_case`).

## Contingencies

The (n−1) criterion: the grid stays within its operating limits after the loss of any
single element (Wood, Wollenberg & Sheblé 2014, *Power Generation, Operation, and Control*,
3rd ed., ch. 7). Transmission studies screen outages with distribution factors or
compensate the base factorisation for the removed branch (Alsac, Stott & Tinney 1983, IEEE
Trans. PAS 102(5)). Both assume the topology stays connected. In distribution grids an
outage often islands nodes, and the voltage profile matters as much as the flows. gridflow
therefore solves every outage exactly: one switching state per outage, its topology and
network rebuilt, the power flow solved as in a batch. The voltage and loading summary is
read while the state's network is built, so each network is built once.

## Sensitivities

At the converged state `F(x, S) = 0`, where `x` holds the real and imaginary parts of the
free pin voltages and `F` is the current balance of the Newton solver. A change `dS` of a
load's power moves the state by the implicit function theorem (Peschon, Piercy, Tinney &
Tveit 1968, IEEE Trans. PAS 87(8)):

```text
J·dx = ∂i/∂S·dS,    ∂i/∂S = 1/ū per connection (per watt),  −j/ū (per var)
```

`J = ∂F/∂x` is the Newton Jacobian at the solution, with the load and control derivatives.
For a site, `∂i/∂S` is the current of a constant-power wye connection per watt (or var). It
is drawn from each phase pin and returned through the neutral (or earth), shared evenly
over the site's phases. `J` is factorized once, and the right-hand sides are solved in
blocks of 32 sites, two columns each.

A phase voltage `u = v_p − v_n` changes by `d|u| = Re(ū·du)/|u|`. A conductor current
`i = Σ y·v` of a branch stamp changes by `di = Σ y·dv`, and its magnitude by
`Re(ī·di)/|i|`. This is the coefficient form of Christakou, Le Boudec, Paolone & Tomozei
(2013, IEEE Trans. Smart Grid 4(2)), taken from the solver's own Jacobian, so meshes,
neutral, earthing and controls are included. The loading is the largest conductor current
over the rating. Among conductors within 1e-9 of the largest, the derivative is the
largest one: the one-sided derivative of the maximum under added consumption.

A tap position `p` enters through the transformer's admittance, so the state moves by

```text
J·dx = −∂Y/∂p·V
```

(Peschon et al. 1968, for parameters of the network), and the transformer's own currents also
change directly: `di = ∂Y/∂p·v + Y·dv`. `∂Y/∂p` is a central difference of the admittance at
±1e-5 of the rated voltage, exact to about 1e-10 for every winding, earthing and tap angle.

## Distances

The distance of a node is the shortest way over closed lines with a length (Dijkstra 1959,
Numer. Math. 1), from the nearest source or a chosen node. Links and transformers count as zero.

## Simulation over time

Nothing in the grid changes between two tap movements, so a step jumps from one movement to the
next: solve, measure every controlled voltage, let the earliest delay run out, move, solve again.
Delays are definite-time, one position per movement, as the `Delay` and `TapDelay` properties of
OpenDSS's `RegControl` (EPRI, OpenDSS documentation).

A battery's energy changes at `η_c·P` while charging and at `P/η_d` while discharging, with `P`
the power at the grid connection (EPRI, OpenDSS documentation, `Storage`). The power asked for is
cut once per step to the constant power that reaches the end of the range at the end of the step.

Transformer temperatures follow the differential equations of IEC 60076-7:2005, 8.2.3, with the
load factor `K`, the loss ratio `R`, the outside temperature `θ_a` and the constants of its
Tables 5 and E.1:

```text
k₁₁·τ_o·dθ_o/dt     = ((1 + K²R)/(1 + R))^x·Δθ_or + θ_a − θ_o
k₂₂·τ_w·dΔθ_h1/dt   = k₂₁·K^y·Δθ_hr − Δθ_h1
(τ_o/k₂₂)·dΔθ_h2/dt = (k₂₁ − 1)·K^y·Δθ_hr − Δθ_h2
θ_h = θ_o + Δθ_h1 − Δθ_h2
```

While `K` and `θ_a` are constant the solutions are exponentials, so they are evaluated exactly
for any step length, where the standard's annex solves them by differences. The relative ageing
rate (6.2) is `V = 2^((θ_h − 98)/6)` for plain paper and
`V = exp(15000/383 − 15000/(θ_h + 273))` for thermally upgraded paper; the loss of life (6.3) is
its integral over time, by Gauss-Legendre quadrature.
