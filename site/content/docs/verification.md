+++
title = "Verification and performance"
description = "Every result checked against independent tools on the same grids, and benchmarks you can reproduce."
weight = 60
+++

gridflow's results are compared with other tools on the same grids in its test suite,
on every change. The oracles run outside the published crate: scripts in `oracle/` write
the grids and the other tool's answers to `tests/data/oracle/`, and the Rust tests read
them.

## Against Power Grid Model

Twelve grids, symmetric and asymmetric (Yd11 symmetric only): radial and meshed MV/LV
networks, unbalanced loads, asymmetric lines, the vector groups Dyn5, Dyn11, Yd11, YNyn0
and Yyn6 with taps on either side, and a 40-scenario batch. Compared per node: voltage magnitude and
angle; per branch: active and reactive power at both ends; per source: its power; per load,
generator and shunt: its power, per phase in asymmetric solves.
[Power Grid Model](https://lfenergy.org/projects/power-grid-model/) 1.13.253.

| | Largest deviation |
|---|---|
| Symmetric, every grid | 1e-11 pu voltage, 4e-11 rad angle, 6e-8 relative power |
| Asymmetric, every grid | 5e-7 pu voltage, 4e-7 rad angle, 6e-7 relative power |

Deviations above 1e-10 occur only in unbalanced grids with a Dyn or Yyn transformer that
draws magnetising current: the tools place the zero-sequence magnetising branch differently
(gridflow splits it over both sides of each phase unit). Every other asymmetric case agrees
to 4e-11 pu; the test tolerance is 1e-6 pu.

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
currents and, on the single-level grids, for minimum currents. The grids have no shunts or
line capacitance, and `K_T` is off, so both tools solve the same equations.

| | Largest deviation |
|---|---|
| Fault current per conductor, 1908 values | 2e-7 relative |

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

They agree within 1e-5 of the column's largest entry. Where conductors of a branch carry
equal currents, the loading has a kink, and the comparison is with the forward difference.

## Against pandapower

[pandapower](@/docs/pandapower.md) 3.5.6 solves five networks with its own power flow
(pi transformer model): the public Kerber Landnetz and Vorstadtnetz, the CIGRE low- and
medium-voltage benchmark networks with all their generators and storage, and a meshed
medium- and low-voltage grid fed from two external grids, with taps, parallel and derated
elements, switches of every kind, constant-impedance, constant-current, delta and
asymmetric loads, generators, storage, shunts, and out-of-service and unsupplied parts.
gridflow's `runpp` writes every column of every result table:

| | Largest deviation |
|---|---|
| Voltage | 1.1e-10 pu |
| Angle | 8.5e-9° |
| Active and reactive power | 1.0e-9 of the largest flow |
| Current | 4.4e-10 of the largest line current |
| Loading | 3.2e-8 percentage points |

Unsupplied and out-of-service elements have the same NaN and zero entries. pandapower
averages the constant-impedance and constant-current shares of a bus over its elements and
applies them to everything connected there, so a voltage-dependent load sharing a bus with
other elements is solved differently from the power pandapower reports for it; gridflow
takes every load as given, and the test grid keeps such loads on buses of their own.

## Against OpenDSS

Four-wire low-voltage feeders with an explicit neutral, earthed at the transformer and,
in the second grid, at several cabinets along the feeder, with unbalanced single-phase
loads. Compared per conductor: phase and neutral voltages and line currents.
[OpenDSS](https://opendss.epri.com/) through dss-python 0.15.7.

| | Largest deviation |
|---|---|
| Phase and neutral voltages | 4e-8 pu |
| Conductor currents | 6e-7 relative |

## Built-in checks

Analytic cases with closed-form answers (a two-node line), power balance on every solved
grid (generation = load + losses), symmetric equal to asymmetric on balanced grids,
batches equal to single solves, results bitwise identical for any thread count, and
randomised input mutations that must yield a result or a validation error, never a
panic.

## Performance

A radial 1000-node feeder with 1000 loads; batches of 8760 hourly load profiles (a year);
symmetric, tolerance 1e-8 pu; median of repeated runs, through the Python packages of both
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
just oracle         # regenerate tests/data/oracle (Power Grid Model, OpenDSS)
cargo test          # compare
just bench          # the benchmark; writes site/data/bench.json
```

The scripts need [uv](https://docs.astral.sh/uv/); they install the pinned tools in their
own environment.
