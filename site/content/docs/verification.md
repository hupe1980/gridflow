+++
title = "Verification and performance"
description = "gridflow against Power Grid Model, pandapower, OpenDSS, MATPOWER, CGMES models and a recorded feeder, with timings and peak memory."
weight = 60

[extra]
head_title = "Power flow benchmarks and numerical accuracy"
+++

Rust and Python tests compare gridflow with reference results from Power Grid
Model, pandapower and OpenDSS. The scripts in `oracle/` generate the fixtures
in `tests/data/` outside the published crate.

See [power flow benchmarks](#performance) for time and memory measurements
or [run the comparisons locally](#reproduce).

## Against Power Grid Model

Twenty-three grids, symmetric and asymmetric (Yd11 and reactive limits symmetric only): radial and meshed MV/LV
networks, unbalanced loads, asymmetric lines, the vector groups Dyn5, Dyn11, Yd11, YNyn0
and Yyn6, zigzag windings (Yzn5, YNzn11, Yz1, Dzn0, Dzn10, ZNd4, ZNyn7), taps on either
side, and two 40-scenario batches. Compared per node: voltage magnitude and
angle; per branch: active and reactive power at both ends; per source: its power; per load,
generator and shunt: its power, per phase in asymmetric solves.
[Power Grid Model](https://lfenergy.org/projects/power-grid-model/) 1.13.253.

| | Largest deviation |
|---|---|
| Symmetric, every grid | 1e-11 pu voltage, 4e-11 rad angle, 6e-8 relative power |
| Asymmetric, every grid | 5e-7 pu voltage, 4e-7 rad angle, 6e-7 relative power |

Deviations above 1e-10 occur only in unbalanced grids with a Dyn, Yyn or ZNyn transformer that
draws magnetising current: the tools place the zero-sequence magnetising branch differently
(gridflow splits it over both sides of each phase unit). Every other asymmetric case agrees
to 4e-11 pu; the test tolerance is 1e-6 pu.

### Voltage control

A meshed 110 kV grid with four regulated generators, two of them at one node, against Power
Grid Model's `voltage_regulator`: without limits (symmetric and asymmetric), within limits,
at limits, and 40 scenarios with their own loads and set points.

| | Largest deviation |
|---|---|
| Voltages | 1e-15 pu |
| Powers, the generators' reactive powers included | 5e-12 relative |

In the test suite 1000 random grids with random set points and limits check every result:
no limit exceeded, the set point held where none binds, and a voltage that the limit
explains where one does.

### State estimation

An MV/LV grid with voltage sensors at the substation and along the feeder and power sensors
on every load, generator and the transformer, estimated by both tools. Angles are
compared relative to the source node: Power Grid Model refers them to the slack node,
gridflow to the source.

| | Largest deviation |
|---|---|
| Symmetric, noisy measurements, against Power Grid Model | 1e-8 pu voltage |
| Asymmetric, exact measurements, against the power flow | 1.3e-8 pu voltage, 2.2e-7 rad angle |
| Asymmetric, noisy measurements, against Power Grid Model | 2e-3 pu voltage |

With exact measurements gridflow reproduces the power flow. Power Grid Model's asymmetric
estimate differs from its own power flow by 2.3e-5 pu, so the noisy asymmetric case agrees
only to within the noise. The FNN accuracy check is described in
[state estimation](@/docs/estimation.md#accuracy).

Tap estimation is checked without another tool. A synthetic MV feeder with 30 MV/LV
transformers off neutral, solved at the true taps, gives smart-meter readings with noise
(1 V, 2 %) for four seeds: every tap rounds to its true position, and the voltage error is at
most half that of the estimate at neutral taps. On two transformers the estimate matches an
exhaustive search, the fixed-tap estimate at all 25 combinations of positions with the least
`J`. The transformer model at a continuous position agrees with one rebuilt at the next step
within 1e-12. With 3,333 transformers, 3,332 taps are recovered.

Taps from a series are checked the same way: on the 30-transformer feeder with one meter
behind each, 96 steps round every tap to its true position for two seeds, where single steps
of the same series get fewer than nine in ten, and each tap's standard deviation is smaller
than any single step's. On two transformers the series estimate matches the exhaustive
search over all 25 combinations of the series objective; a one-step series equals the snapshot
estimate within 1e-5 positions; every step equals the batch estimate at the estimated taps.

### Tap regulation

Power Grid Model's automatic tap changing on MV/LV grids with a regulated distribution
transformer: a band three positions wide, line-drop compensation, a reversed tap range, an
unbalanced grid (asymmetric), an HV/MV + MV/LV cascade, each with `band`, `lowest` and
`highest` (`any_valid_tap`, `min_voltage_tap`, `max_voltage_tap`), and a 24-scenario batch.

| | |
|---|---|
| Tap positions | equal in every case and scenario |
| Node voltages, symmetric | 3e-13 pu |
| Node voltages, asymmetric | 3e-11 pu |

The benchmark's 8760-scenario regulated batch checks the positions against Power Grid
Model's as well.

### Short circuit

Power Grid Model's IEC 60909 calculation runs on three grids: an MV/LV grid with a Dyn5
transformer, an LV feeder and a 20 kV ring with two sources. Every node is faulted with
each fault type and phase choice, bolted and through a fault impedance, for maximum
currents and, on the single-level grids, for minimum currents with the low-voltage factor of a
6 % tolerance, which Power Grid Model takes. The grids have no shunts or
line capacitance, and `K_T` is off, so both tools solve the same equations.

| | Largest deviation |
|---|---|
| Fault current per conductor, 1908 values | 2e-7 relative |

Contributions are checked against hand calculations with the standard's sequence formulas, for
a converter, a synchronous generator and an asynchronous motor behind known impedances, every
fault type within 1e-9. On random grids with several converters and machines the reported
current equals the sum of every unit's own share, which no angles can exceed, and the currents
of one fault in detail balance at every node. [pandapower](#short-circuit-against-pandapower) covers
machines and converters in meshed networks.

### Hosting capacity

A bisection over Power Grid Model power flows gives the reference: 60 halvings per node,
the probe a constant-power load. The grid is a 10.5 kV feeder with a 400 kVA Dyn5
transformer and a ten-node LV tree with loads. Every node except the source node is
studied for generation at cos φ 1 and 0.95 and for load, with the 0.9–1.1 pu band and
loading 1 (as current over rated current in both tools).

| | Largest deviation |
|---|---|
| Capacity, 36 values | 1.5e-6 relative |
| Binding limit and branch | equal in every case |

The deviation is that of the branch currents: a loading-limited capacity moves one to one
with the current.

### Operating envelopes

The same grid with a forecast of five steps, every load scaled by 0.2 to 6, every load
node a connection. Power Grid Model bisects the import and the export envelope of each
step, the same power at every connection: once with the loading limit, once with the
voltage band alone. The binding limit and element agree at every step.

| | Largest deviation |
|---|---|
| Envelope, 18 non-zero values | 8.9e-6 relative |
| Binding limit and element | equal in every case, the overloaded step `base_case` in both |

Each envelope is also checked against independent power flows of its step: feasible at
the envelope, the reported limit broken just above it. For the grid as given it equals
hosting capacity's `together` mode.

### Switching and contingencies

Power Grid Model batches open every line, link and transformer of the meshed 20 kV grid
and the unbalanced MV/LV grid in turn, on both sides, on the from side and on the to side,
with the loads scaled per scenario: 91 and 97 scenarios, symmetric and, for the MV/LV
grid, asymmetric. gridflow reads the same update dataset.

| | Largest deviation |
|---|---|
| Node voltages | below 1e-6 pu |
| Energized nodes | equal in every scenario |
| Line loading | below 1e-5 |

Transformer loading is defined differently (see [Power Grid Model
input](@/docs/power-grid-model.md)). In the test suite every switched scenario and every
contingency row also equals a single solve of the switched grid, including four-wire
grids, regulated taps and 1 against 4 threads (bitwise).

### Sensitivities

The reference is central differences of Power Grid Model power flows: a probe load per
site at ±h and ±h/2, with h = 10 W at 400 V scaled with the voltage level, combined by
Richardson extrapolation, power flows to 1e-12. The grids are the hosting-capacity feeder
(symmetric, 12 sites) and the unbalanced MV/LV grid (asymmetric, 32 sites, three-phase
probes). Every phase voltage and branch loading is compared, per watt and per var.

| | Largest deviation, of the column's largest entry |
|---|---|
| Symmetric, 12 sites | 1.2e-8 |
| Asymmetric, 32 sites | 5.9e-7 |

Grids Power Grid Model cannot express are compared with central differences of gridflow's
own power flow, three sites each, per watt and per var:
- a multi-earthed four-wire feeder;
- single-phase sites on a four-wire feeder;
- the inverter-control feeder.

They agree within 1e-5 of the column's largest entry. So do the tap columns, for ratio taps and
taps at an angle on either side of two transformers in series, balanced and unbalanced, and for
the tap-regulation grids. Where conductors of a branch carry equal currents, the loading has a
kink, and the comparison is with the forward difference.

## Against pandapower

[pandapower](@/docs/pandapower.md) 3.5.6 solves these networks with its own power flow (pi
transformer model), and every column of every result table is compared:
- the Kerber Landnetz and Vorstadtnetz, and the CIGRE low- and medium-voltage networks with
  their generators and storage;
- a meshed grid fed from two external grids, with taps, parallel and derated elements, every
  kind of switch and load, storage, shunts and unsupplied parts;
- a 110/20/10 kV grid with three-winding and zigzag transformers, impedances, wards and motors;
- a 220/110 kV grid with generators, extended wards and DC lines, with and without reactive
  limits;
- a 110/20/10 kV grid of loops joined by phase shifters: phase shifts that are no multiple of
  30°, taps at an angle, ideal ones and tap tables, at each side, with two and three windings;
- the reduced model of Great Britain's and the Icelandic transmission network.

Tap controllers: over 60 seeded supply voltages and loads on a cascade of three regulated
transformers, every tap position equals that of pandapower's control loop, and voltages agree
within 1e-6 pu.

For time series, pandapower's `run_timeseries` (constant controllers, output writer) runs 48
seeded steps of load, generator, storage and external-grid profiles on the Kerber Vorstadtnetz:

| | `runpp` | `run_timeseries` |
|---|---|---|
| Voltage | 1.1e-10 pu | 1.8e-12 pu |
| Angle | 8.5e-9° | 5.5e-11° |
| Active and reactive power | 1.7e-9 of the largest flow | 8.5e-12 |
| Current | 4.7e-10 of the largest line current | 3.3e-11 |
| Loading | 3.2e-8 percentage points | 2.6e-9 |

pandapower bundles 69 networks without FACTS or direct-current elements, variants included,
from the European low-voltage feeder to the IEEE cases. On 58 of them gridflow agrees in every
column of every result table within 1e-8, per unit for voltages and otherwise relative to the
column's largest entry (at least 1); on case11_iwamoto, built to be ill-conditioned, neither
finds a solution. The other 10 are refused by name: they hold network equivalents with negative
resistances, capacitances or short-circuit voltages. With `enforce_q_lims` 17 networks with
generators agree as closely; on case24_ieee_rts pandapower [leaves a generator at a
limit](@/docs/pandapower.md#reactive-limits) its voltage does not explain.

Twenty [SimBench](https://simbench.de/) networks, every voltage level from low to extra high
voltage and the combined ones, agree as closely, and the first day of quarter hours of
1-LV-rural1, 1-MV-semiurb and 1-EHV-mixed with their own profiles within 5e-9 pu in voltage.
Read from the text of their [JSON files](@/docs/pandapower.md#without-pandapower), the bundled networks
give the same grids as from their tables. Twenty-six SimBench grids read from their
[CSV tables](@/docs/simbench.md), up to the one of 37,786 buses with every voltage level and the
scenarios with storage and DC lines, give pandapower's voltages within 5e-11 pu.
The SimBench data are under the Open Database License and loaded when the check runs
(`oracle/pandapower_check.py`), not stored in the repository.

The comparison also runs the other way: [`gpp.check(net)`](@/docs/pandapower.md#check)
puts pandapower's own voltages into gridflow's network equations. On the 78 networks both
solve (58 bundled, 20 SimBench) Kirchhoff's current law holds at pandapower's voltages within
2.5e-12 relative at every bus, so the two tools model the same grid, not only reach the same
numbers.

Unsupplied and out-of-service elements have the same NaN and zero entries. pandapower
averages the constant-impedance and constant-current shares of a bus over its elements and
applies them to everything connected there, so a voltage-dependent load sharing a bus with
other elements is solved differently from the power pandapower reports for it; gridflow
takes every load as given, and the test grid keeps such loads on buses of their own.

### Short circuit against pandapower

pandapower's `calc_sc` runs on two networks: a 110/20/10/0.4 kV industrial network with two
external grids, two synchronous generators, two motors, an asynchronous generator, a
three-winding transformer with a negative star reactance, parallel transformers and unsupplied
parts; and the CIGRE medium-voltage network with a converter unit. Three-phase and two-phase
faults at every bus, maximum currents at both low-voltage tolerances and through a fault
resistance, minimum currents without generators:

| | Largest deviation |
|---|---|
| `ikss_ka`, `skss_mw`, `ip_ka`, `ith_ka` | 1.3e-7 relative |
| `rk_ohm`, `xk_ohm` | 2.4e-7 relative |

On the 59 bundled networks gridflow can represent and the twenty SimBench networks, given uniform
short-circuit data and one converter, maximum three-phase and minimum two-phase faults at every
bus agree within 2e-10 relative, apart from the differences listed on the
[drop-in's page](@/docs/pandapower.md#short-circuit) (`oracle/pandapower_check.py`).

The converter's share in a two-phase fault is compared times √3/2; with a converter at every
load of the Kerber Landnetz gridflow's sum of magnitudes is never below pandapower's phasor sum.

## Against MATPOWER

MATPOWER's case files (release 8.0) are fetched when the check runs and compared with MATPOWER's
power-flow equations, solved by Newton's method from the User's Manual (§3.2, §4.1) without
MATPOWER or pandapower (`oracle/matpower_check.py`). Fourteen cases, from case4gs to
case2869pegase, agree in every bus voltage within 3e-13 pu. case145 and case9241pegase are refused
by name: they hold branches with negative resistance.

With reactive limits (`enforce_q_lims`) every bus whose generators hold a voltage meets the
complementarity conditions within 1e-14 pu: within its generators' summed limits at the set
point, at the upper limit at or below it, at the lower limit at or above it. 1, 6, 10, 25 and 72
buses end at a limit in case39, case118, case300, case1354pegase and case2869pegase.

## Against CGMES conformity models

The test configurations of ENTSO-E's CGMES conformity assessment scheme (release 3.0.3 for
CGMES 3.0, release 2.0 for 2.4.15) carry their published power-flow results as state variables.
gridflow reads each model without them, solves with reactive limits, as the published results
do, and compares every node both supply (`oracle/cgmes_check.py`; the models are not stored
here). Angles are compared modulo 30 degrees: the published results leave out the phase
displacement of transformer clock numbers.

| Model | Nodes | Largest deviation |
|---|---|---|
| PowerFlow (3.0) | 2 | 1.0e-6 pu, 0.000° |
| PST type 1 and 2, linear (3.0; 2.4.15 type 2) | 2 | 8.7e-9 pu, 0.000° |
| PST type 3, tabular (3.0 and 2.4.15) | 2 | 1.5e-6 pu, 0.000° |
| MiniGrid (3.0, node-breaker) | 101 | 4.2e-7 pu, 0.000° |
| MiniGrid (2.4.15, bus-branch) | 11 | 7.0e-6 pu, 0.000° |
| MicroGrid (3.0): remote regulation, a static var compensator at its rating, an asymmetrical phase shifter | 15 | 6.5e-5 pu, 0.001° |
| SmallGrid (2.4.15, bus-branch) | 118 | 1.4e-4 pu, 0.007° |
| TransformerLineTest (2.4.15): lines between 380 and 400 kV, tap changers whose `neutralU` differs from `ratedU` | 8 | 5.8e-7 pu, 0.000° |

Where the published results and the model's own steady-state hypothesis disagree, the
deviations are reported, not required to vanish:

- SmallGrid 3.0 keeps a line marked out of service in its results: gridflow leaves 26 nodes
  unsupplied, the rest within 7.4e-4 pu and 0.5°.
- RealGrid 3.0 (6,051 nodes, 94% within 1e-3 pu, 39 of its 494 regulating machines at a
  limit, 36 in its results) holds a machine at −1.41 MW in its hypothesis and +3.85 MW in its
  results.
- Svedala 3.0 holds static var compensator FT41_SVC at its target in its results, although its
  regulating control is disabled (3.1e-2 pu).
- MicroGrid 2.4.15 moves two tap changers by their controls (BE-TR2_1 from step 10 to 16,
  BE-TR2_3 from 14 to 18) and runs two machines below their `minQ` of 0; with the published
  steps and without limits gridflow agrees within 2.1e-4 pu and 0.001°.
- The 2.4.15 PST of type 1 moves its tap by its active-power control, which gridflow holds at
  the hypothesis's step and says so.

FullGrid 3.0 (DC equipment, `Clamp`, `EnergySource`, `Ground`) and RealGrid 2.4.15 (82
two-winding transformers of negative reactance, arms of three-winding transformers) are
refused by name.

Hand-written models (`tests/cgmes.rs`) check the transformer equivalent circuit with an
in-phase tap, magnetizing admittance and clock number, each Annex D phase shifter and the
three-winding star against the power balance of the specification's admittances within 1e-6
MVA, a machine holding a remote node within its reactive capability curve, and a static var
compensator's slope equation within 1e-9 pu.

## Against OpenDSS

Four-wire low-voltage feeders with an explicit neutral, earthed at the transformer and,
in the second grid, at several cabinets along the feeder, with unbalanced single-phase
loads. Compared per conductor: phase and neutral voltages and line currents.
[OpenDSS](https://opendss.epri.com/) through dss-python 0.15.7.

| | Largest deviation |
|---|---|
| Phase and neutral voltages | 4e-8 pu |
| Conductor currents | 6e-7 relative |

On a four-wire feeder with three Q(U) inverters and a P(U) inverter, the two solvers
are checked against OpenDSS VOLTVAR and VOLTWATT. With active output set to 98%
of each Q(U) inverter's VA rating and watt priority enabled, the maximum voltage
difference is below 4e-6 pu. Active and reactive powers agree within 1.2e-4 of
rating. This comparison uses a custom voltage curve and a grounded neutral.

A street of SimBench's cables (NAYY 4×240 SE and 4×150 SE, a 400 kVA transformer, single-phase
wallboxes and three-phase loads), given three-wire and [built four-wire](@/docs/model.md#four-wire-low-voltage-grids)
by gridflow (solid at the transformer, 10 Ω at each customer), against OpenDSS's four-core
cables of the same positive sequence with its own Carson matrices: phase and neutral voltages
within 6e-8 pu. The Carson matrix of an LV overhead geometry agrees with OpenDSS's
(`EarthModel=Carson`) within 1e-4 per element.

### Phase shifters

A meshed grid with unbalanced loads and, in one of two parallel paths, a phase shifter that adds
voltage at 60° or 90°. In OpenDSS it is built from single-phase transformers. Phase voltages agree
within 1.3e-8 pu.

### Simulation over time

OpenDSS in time mode, one second per step, over a day of changing loads: a 110/20 kV and a
20/0.4 kV transformer in series, each with its own regulator and delays. OpenDSS Storage over a
profile of charging and discharging.

| | |
|---|---|
| Tap movements | 25 of 26 at the same second and to the same position |
| State of charge | within 1e-4 |

The other movement differs by rule. The voltage crosses from one side of the band to the other
while a movement is pending: OpenDSS makes that movement in the new direction, gridflow starts
the first delay anew.

Transformer temperatures are compared with the examples of IEC 60076-7:2005:

| | |
|---|---|
| Overload of an OF transformer (annex E) | temperatures within 0.06 K, loss of life within 0.01 days |
| Varying load in 40 steps of three minutes (annex C) | the standard's differences with gridflow's constants give its table within 0.06 K |

gridflow solves the equations exactly, the annex by differences of three minutes. At the steep
overload of the second example the exact hot spot is up to 3.7 K below the table, and the loss
of life 7867 min instead of 8851 min. With finer differences the annex's method approaches
gridflow's result within 0.01 K.

## Against a recorded feeder

A week of real measurements, 14 to 21 November 2024, from the SoCal 28-Bus dataset (Xie, Werner,
Chen, Le, Ortega & Low, [arXiv 2504.06588](https://arxiv.org/abs/2504.06588),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The part used is a 2.4 kV bus feeding
five 2.4/0.48 kV service transformers over cables of up to 430 m, with a meter at the bus and one
behind each transformer. The dataset's operators do not know the transformers' true taps.

Taps are estimated once from the first two days (192 steps of 15 minutes). Then the other five
days are estimated with service meters' voltages held out, and the estimate is compared with what
those meters read: 476 steps, 7,140 phase voltages at 277 V.

| Held out on days 3 to 7 | Taps | Mean absolute | RMS | Largest |
|---|---|---|---|---|
| all five service meters | nominal | 6.24 V | 7.81 V | 16.12 V |
| all five service meters | estimated | **0.96 V** (0.35 %) | 1.12 V | 4.18 V |
| one at a time | nominal | 6.47 V | 7.12 V | 12.38 V |
| one at a time | estimated | **0.79 V** (0.29 %) | 0.93 V | 2.03 V |

| Transformer | Estimated tap | Rounded |
|---|---|---|
| `tr_125` | 0.24 | 0 |
| `tr_127` | −1.06 | −1 |
| `tr_121` | 0.17 | 0 |
| `tr_119` | −0.97 | −1 |
| `tr_123` | −1.88 | −2 |

Positions are in steps of 2.5 %, standard deviation 0.012 or less. Estimating them from the other
five days instead gives the same to within 0.01 of a step. They are estimates without a known
truth; what supports them is that agreement and the error at meters the fit did not see.

How to read the errors:

- Held-out meters lose their voltage only. Their powers stay in the fit, so this shows the
  voltage model and the taps, not a forecast of unmetered loads.
- The dataset bounds its sensors' error at 0.5 %, 1.4 V at this level: mean and RMS errors
  at the estimated taps lie within it.
- Banaei et al. 2026 ([arXiv 2609.29315](https://arxiv.org/abs/2609.29315)) report 0.641 V on one
  day, and 0.807 to 0.867 V on three others, at three held-out meters of a 50-node 400 V feeder
  with forecast loads. Feeder, voltage level and metering differ, so the figures do not rank the
  methods.

Conductors, lengths, nameplates and the vector group come from the dataset. Assumed, because it does
not give them: tap ranges of ±2 × 2.5 %, X/R = 12.5 and no no-load losses in the transformers, and
cables that touch. `tests/socal.rs` asserts every figure here from the 15-minute means in
`tests/data/socal`; `oracle/socal.py` rebuilds those from the dataset's public sample.

## Built-in checks

- Compare two-node solutions with closed-form answers and check power balance
  on every solved grid. Every solution in the test suite meets Kirchhoff's current law on every
  island within 1e-6 [relative](@/docs/methods.md#convergence).
- Compare symmetric and asymmetric solves on balanced grids, equivalent transformer
  clock numbers, batch and single solves, and long and short simulation steps.
- Check stored results bit for bit across thread counts, Linux, macOS, Windows
  and WebAssembly for power flow, short circuit, estimation and ageing.
- Mutate inputs randomly and require a result or a validation error. A panic fails the test.

## Weak and meshed grids

A generated corpus stresses the solver where distribution grids are hard: urban low-voltage
meshes of 9 to 30 nodes fed by one to three 630 kVA transformers, four-wire with the neutral
earthed at every customer, weak 4×50 mm² streets among 4×150 mm² ones, single- and three-phase
constant-power loads, and at every node an inverter under the VDE-AR-N 4105 Q(U) curve, a third
of them with P(U) as well. Twelve meshes at five load levels (0.2 to 2.4 times the base load)
and three feed-in levels give 180 operating points (`tests/weak_grids.rs`):

| Outcome | Points |
|---|---|
| Converged by the fixed point | 178 |
| Converged by Newton after the fixed point stopped | 0 |
| Unsolvable, with the terminal named | 2 |
| Any other failure | 0 |

Every converged point meets Kirchhoff's law within 3.3e-10 relative. The two unsolvable points
are one 18-node mesh on a single transformer at 2.4 times the base load; bisection puts its
nose at 1.94 (without feed-in) and 2.31 (with) with phase-to-neutral voltages down to 0.51 pu
there, and the test requires four fifths of every unsolvable load to converge. On a two-node
grid whose nose is known in closed form, every method converges at 99 % of it and reports
`unsolvable` at 101 %.

The corpus is synthetic. Exports from distribution system operators, with their
inconsistencies, are not part of it.

## Performance

### Time to find the lowest voltage

This study starts with prepared grids and input arrays. It times profile conversion,
the solve, result extraction and selection of the lowest supplied phase voltage
and its first scenario. Each sample runs in a fresh process after a warm-up solve.

- The hourly case has 8,760 steps on a 1,000-node feeder with 999 loads.
  The quarter-hour case repeats each profile four times and solves all 35,040 steps.
- The 96-step four-wire case disconnects node 3 at step 32 and restores it
  at step 33. It runs in gridflow only.
- `eager` and `chunks` read full node tables. `voltages` and `chunk-voltages`
  read voltage magnitudes, row keys and supply flags. Voltages use the neutral
  where present and earth otherwise.
  Power Grid Model (PGM) uses iterative current and selected node columns.

Before timing, row keys, supply flags and scenario success must agree.
The gridflow paths must match every eager voltage bit for bit. The tolerance
between engines is 1e-6 pu absolute. A failed check blocks publication.

{% include "partials/voltage-study.html" %}

### Reading branch loadings

`just bench --loadings` compares the full branch table with `loadings()` on
the hourly feeder. Seven pairs of fresh processes alternate the reader order.
The runner checks identical branch keys, loading values and peak location
before reporting read time and peak memory.

### Comparing state estimates

`just bench --estimates` measures 512 independent estimates on one thread.
The 1,000-node feeder has a voltage meter at its head and either 143 or 999
metered loads. Four snapshots repeat in order.

Single estimates reuse prepared grids and include residual diagnostics.
Batches use the same readings in one call or chunks of 64. Timing includes
reading complex node voltages and the objective. The runner verifies node
order, supply flags, success and exact result digests.

Both commands write local JSON reports. Peak memory includes inputs and Python.

### Solver calls and specialized studies

The solver table uses a radial 1,000-node feeder with 999 loads and 8,760 hourly
steps. Symmetric power flow uses a tolerance of 1e-8 pu. Model construction
is excluded. The timer stops when the call returns. Gridflow computes result
tables on demand, so the packages do different amounts of output work here.

{% include "partials/bench.html" %}

For the 1,000-node feeder, the table reports medians of 20 fresh single solves
or estimates, three batch or hosting runs, and five fault, contingency or
sensitivity runs. The envelope study is timed once. Single solves include
network assembly and ordering. Calls on the same grid reuse that work.

- **Regulated batch.** A 110/10.5 kV transformer regulates the feeder head
  to 10.3 kV ± 150 V. Power Grid Model uses `any_valid_tap`.
- **State estimation.** A voltage sensor monitors the root and a power sensor
  monitors each load. The batch varies measured powers. Single estimates include
  estimator construction. The last column uses PGM's iterative-linear estimator.
- **Short circuit.** gridflow covers every fault type and phase choice at every
  node, including peak and thermal currents. PGM batches three-phase faults.
- **Hosting capacity and envelopes.** Both use a tolerance of 1e-3 and a loading
  limit of 1.5 because the feeder head starts at 109% loading. Hosting capacity
  covers generation at each node. The envelope study searches import and export
  at every hour for all load connections, a total of 17,520 searches.
- **N-1.** Each of the 999 line outages disconnects the downstream nodes.
  gridflow includes outage summaries. PGM batches line status updates.
- **Sensitivities.** The study computes the effect of active and reactive power
  at each of 1,000 sites on all phase voltages and branch loadings.

## Reproduce

```sh
just oracle         # regenerate tests/data (Power Grid Model, OpenDSS, pandapower), check its networks and SimBench
cargo test          # compare
just python         # compare the pandapower interface
uv run --project oracle python oracle/socal.py  # rebuild and evaluate the recorded feeder (350 MB)
just bench --estimates # compare matched estimates at two metering densities
just bench --loadings  # compare full and projected branch output locally
just bench --quick  # short smoke test, temporary report
just bench          # seven runs per case, thread count and output path
uv run --project oracle python oracle/bench.py  # specialized studies, local results
```

The scripts use [uv](https://docs.astral.sh/uv/) to install pinned tools in an isolated environment.
