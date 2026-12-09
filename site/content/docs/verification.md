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
draws magnetising current; every other asymmetric case agrees to 4e-11 pu. This is a
modelling difference, not an error: the two tools place the
magnetising branch of a three-phase transformer differently in the zero sequence (gridflow
splits it over both sides of each phase unit). The test tolerance is 1e-6 pu.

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
building the estimator; later estimates of the same grid reuse it and take about 0.6 ms in
Rust.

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
