+++
title = "Verification and performance"
description = "gridflow's results compared with Power Grid Model, pandapower and OpenDSS on the same grids, and benchmarks you can reproduce."
weight = 60

[extra]
head_title = "Checked against Power Grid Model, pandapower, OpenDSS"
+++

gridflow's results are compared with other tools on the same grids in its test suite,
on every change. The oracles run outside the published crate: scripts in `oracle/` write
the grids and the other tool's answers to `tests/data/`, and the Rust and Python tests read
them.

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

## Built-in checks

Analytic cases with closed-form answers (a two-node line), power balance on every solved grid
(generation = load + losses), symmetric equal to asymmetric on balanced grids, transformers
with a phase shift of 30° × n equal to those with the higher clock number, batches equal to
single solves, one long simulation step equal to 900 short ones, results bitwise identical for
any thread count and on Linux, macOS, Windows and WebAssembly (stored bits of power flows, short
circuits, estimation and ageing), and randomised input mutations that must yield a result or a validation
error, never a panic.

## Performance

### Reading a complete study

`just bench` measures the time to find the lowest supplied phase voltage and its
first scenario, including conversion of the profiles and reading the output. It tests
the eager and chunked gridflow APIs with full node tables (`eager`, `chunks`)
and projected tables (`voltages`, `chunk-voltages`). Power Grid Model iterative
current uses selected node columns. The symmetric cases use 1,000 nodes, 999 loads, 8,760 hourly steps
and 35,040 quarter-hours made by repeating each hourly profile four times.
A 96-step four-wire case isolates node 3 at step 32 and restores supply at step 33.
This case runs in gridflow only.

Before timing, the runner compares keys, supply flags and successful scenarios.
All gridflow paths must match the eager voltages bit for bit. The tolerance across
engines is 1e-6 pu absolute. A failed check blocks publication. Each timing uses a
new process, a prepared grid and a warm-up solve. The report includes construction
with warm-up, solver-call time, the whole reduction, and peak resident memory
where available. A separate process measures the prepared input alone.

### Reading branch loadings

The separate `just bench --loadings` experiment compares the full branch table
and `loadings()` on the same 1,000-node hourly study. It alternates reader order
over seven pairs of fresh processes. The runner checks branch keys and loading
values by digest and verifies the peak scenario and branch before reporting
read time and peak process memory. The report stays local.

### Comparing state estimates

`just bench --estimates` compares 512 independent estimates on a 1,000-node
feeder with 143 or 999 metered loads and a feeder-head voltage measurement.
It cycles through four snapshots on one thread. Single estimates reuse four
prepared grids and include residual diagnostics. The batch paths receive the
same readings as profiles, either all at once or in chunks of 64. Timing
includes reading the complex node voltages and objective for every step.
The runner checks node order, supply, success and exact result digests.

Seven fresh processes per path and metering density run in rotating order.
Compare medians, interquartile ranges and peak process memory in the local
JSON report. Memory includes input profiles, prepared grids and Python.
These timings cover warm estimates. The solver table below includes fresh
grid runs with a different measurement protocol.

### Reading the solver timings

The table of solver calls below uses a radial 1000-node feeder with 999 loads,
batches of 8760 hourly load profiles (a year),
symmetric, tolerance 1e-8 pu; median of repeated runs except the single envelope timing, through the Python packages of both
tools. Power Grid Model 1.13.253 with its Newton-Raphson and iterative-current methods.
Model construction is excluded for both.

{% include "partials/bench.html" %}

The regulated batch feeds the same feeder through a 110/10.5 kV transformer whose
regulator keeps the feeder head at 10.3 kV ± 150 V; Power Grid Model runs `any_valid_tap`.

A state estimate of the same feeder has a voltage sensor at the root and a power sensor on
every load; its batch varies the measured powers. In those rows the last column is Power
Grid Model's iterative-linear estimator. A single estimate of a fresh grid includes
building the estimator; later estimates of the same grid reuse it and take about 0.5 ms in
Rust.

The short-circuit row is gridflow's whole table: every node, every fault type and phase
choice, with peak and thermal currents. Power Grid Model computes the three-phase fault at
every node as a batch.

The hosting-capacity row is generation at every node to a tolerance of 1e-3, with the
loading limit at 1.5 because the feeder head carries 109 % in the base case. Power Grid
Model has no hosting-capacity calculation.

The envelopes row computes the import and the export envelope of every hour of the year,
every load node a connection, to a tolerance of 1e-3 and with the loading limit at 1.5:
17 520 searches.

The N-1 row takes each of the feeder's 999 lines out in turn. The feeder is radial, so
every outage islands the nodes below it; gridflow's time includes the summary of every
outage. Power Grid Model solves the same outages as a batch of line status updates.

The sensitivities row covers every node of the feeder: 1000 sites, a watt and a var each,
every phase voltage and branch loading.

A single solve of a fresh grid includes assembling the network and ordering its matrix;
later solves of the same grid reuse both and take about 0.2 ms in Rust. Batches gain most:
scenarios share the factorisation work and run on all cores.

## Reproduce

```sh
just oracle         # regenerate tests/data (Power Grid Model, OpenDSS, pandapower), check its networks and SimBench
cargo test          # compare
just python         # compare the pandapower interface
just bench --estimates # compare matched estimates at two metering densities
just bench --loadings  # compare full and projected branch output locally
just bench --quick  # short smoke test, temporary report
just bench          # seven runs per engine, temporary report
uv run --project oracle python oracle/bench.py  # specialized studies, local results
```

The scripts need [uv](https://docs.astral.sh/uv/); they install the pinned tools in their
own environment.
