+++
title = "State estimation"
description = "Estimate voltages, loads and unmetered transformer taps of a distribution grid from smart-meter and feeder measurements, with observability and bad-data tests."
weight = 45

[extra]
head_title = "State estimation for low-voltage grids"
+++

A **state estimate** finds the grid state that best fits the measurements: voltages,
powers and current magnitudes from substations, feeder heads and smart meters. Loads
without a meter enter with their scheduled power as a pseudo-measurement. The result is
the same set of tables as a power flow, plus every measurement's residual. This is what a
distribution system operator needs to determine the state of low-voltage grids, for example
under § 14a EnWG.

## Measurements

Measurements are a list in the [grid model](@/docs/model.md#measurements). Each one has a
standard deviation `sigma_*`:

```json
"measurements": [
  {"kind": "voltage", "id": 50, "node": 2, "u_v": 230.5, "sigma_v": 1},
  {"kind": "power", "id": 52, "element": 30, "side": "from",
   "p_w": 94000, "q_var": 21000, "sigma_w": 500},
  {"kind": "current", "id": 53, "element": 30, "side": "from", "i_a": 139, "sigma_a": 2}
]
```

| Kind | Measures | On |
|---|---|---|
| `voltage` | magnitude, optionally the angle (`angle_rad`, a phasor measurement unit) | a node |
| `power` | active and optionally reactive power | a load, generator, source, shunt, or a side of a line or transformer |
| `current` | magnitude | a load, generator, or a side of a line or transformer |

Without `terminal`, a voltage or current is the same on every phase and a power is the
total. With `terminal` it is one phase, so a smart meter on phase b is
`"terminal": "b"`. Several measurements may share an id if they are the phases of one
sensor. A voltage at a node with a neutral is phase to neutral, otherwise phase to earth.
Power signs follow the result tables: consumed by loads, produced by generators and
sources, into a branch at its side.

## Estimate

```rust
let grid = gridflow::Grid::from_json(gridflow::examples::MEASURED)?;
let estimate = grid.estimate(&gridflow::Options::default())?;
let solution = estimate.solution();          // voltages, flows, appliance powers
let m = estimate.measurements();             // measured, estimated, residual, normalized
println!("J = {:.2} with {} degrees of freedom", estimate.objective(), estimate.degrees_of_freedom());
```

```python
estimate = gridflow.example("measured").estimate()
estimate.solution.u_pu(3)               # 0.9554
estimate.measurements.to_pandas()       # one row per measured quantity
```

`Options::pseudo_sigma` (default 0.5) sets how far an unmetered load may stray from its
schedule, relative to its power. A load whose power is measured needs no schedule. An
estimate is asymmetric when the grid needs it or a measurement names a phase. Generator
controls do not apply: an estimate takes powers as measured or scheduled. A generator that
holds a voltage has no schedule for its reactive power, so it needs a power measurement
with `q_var`; without one the estimate is refused. The source's
voltage magnitude is estimated, and its angle is the reference.

## Tap positions

MV/LV transformers rarely report their tap. A wrong tap shifts every voltage behind it by a
step, often 2.5 %, more than any meter error. `Grid::estimate_taps` estimates the taps
together with the state:

```rust
let estimate = grid.estimate_taps(None, &Options::default())?;   // or Some(&[20, 21])
let taps = estimate.taps();      // id, given, estimated, sigma, observable, at_limit, position
```

```python
estimate = grid.estimate(taps=True)     # or taps=[20, 21]
estimate.taps.to_pandas()
```

Each tap is a continuous unknown within its range, starting from its given position with
half the range as uncertainty. It is rounded to the nearest step, and the estimate's tables
are the state at the rounded positions. A tap is `observable` when the measurements shrink
its uncertainty below half of that; otherwise, for example with no meter behind the
transformer or with two transformers in parallel, it keeps its given position. A tap
estimated past its range stops at the limit with `at_limit`.

Two-winding transformers with an in-phase tap qualify. Phase shifters, zigzag windings,
transformers open on a side and transformers whose own power or current is measured do
not: naming one is refused with the reason, and `None` skips them. On a synthetic feeder
with 3,333 MV/LV transformers and smart meters at every LV node (1 V, 2 %), all but one tap
round to the true position; the estimate takes 60 ms (a first estimate at given taps: 15 ms).

## Bad data

The objective `J` is the weighted sum of squared residuals. Without bad data it follows a
χ² distribution with as many degrees of freedom as the measurements are redundant. The
**normalized residual** of a measurement is its residual over the standard deviation of that
residual. The largest one above about 3 points to the bad measurement. A measurement that no
other measurement can check (a critical one) has none: NaN.

`Estimate::bad_data(confidence)` runs both tests and removes nothing: it returns `J`, the χ²
threshold at that confidence, whether `J` exceeds it, and the row with the largest
normalized residual. Drop the measurement you judge bad and estimate again.

```python
test = estimate.bad_data(0.99)
if test["detected"]:
    print(estimate.measurements["id"][test["worst"]], test["normalized"])
```

## Observability

Without a voltage measurement, the voltage level is unknown and the estimate is refused
with `not_observable`: measure the voltage at the transformer secondary or any node. With
one source, one voltage and the schedules of unmetered loads make every grid observable;
the more is metered, the closer the estimate. With several sources, each source's voltage
needs a voltage measured near it or its power; otherwise the error names the sources left
undetermined.

`Grid::observability` answers the same question without estimating: the sources and the
taps the measurements do not determine.

```python
grid.observability()          # {"sources": [], "taps": [21]}
```

## Time series

`Grid::estimate_batch` estimates many time steps of one grid. Measurement profiles change
the measured values, and load and generator profiles change the schedules:

```python
result = grid.estimate_batch({
    "measurements": {"id": meter_ids, "value": p, "q_var": q},   # (steps, meters)
    "loads": {"id": load_ids, "p_w": schedules},
})
result.nodes["u_pu"]       # steps × node rows
result.objective           # J per step: flags steps with bad data
```

For a phase-resolved sensor, use a third axis in model phase order. Give `value`
and `q_var` the same number of phases. Voltage and current magnitudes must be
nonnegative. Powers can have either sign. NaN keeps the grid's reading.
Rust uses `Batch::measurement(MeasurementProfile::new(id, values))` with
`.terminal(t)` on the profile to address one phase.

### Find the largest mismatch

Use `Grid::estimate_batch_chunks` in Rust or `grid.estimate_batch_chunks` in
Python for independent snapshots. Both validate the entire input before the
first result and reuse the prepared estimator. The input stays in memory.
Release processed parts to limit result memory. Source, branch and line changes
are unsupported because the estimator uses a fixed network and estimates
the source voltage.

```python
import gridflow

grid = gridflow.example("measured")
readings = {"measurements": {"id": [51], "value": [[220], [221], [219]]}}
worst = None
for start, part in grid.estimate_batch_chunks(readings, chunk_size=2):
    ok = part.ok
    for k, objective in enumerate(part.objective):
        if not ok[k]:
            print("Failed", start + k, part.error(k))
        elif worst is None or objective > worst[0]:
            worst = (objective, start + k)
print(worst)  # objective, global step
```

With the same sensors and weights, a larger objective indicates a poorer fit.
The example keeps the earliest tie and returns `None` if no step succeeds.
Inspect individual residuals with a single estimate to investigate the cause.
Rust callers can extract the original inputs with `batch.scenario(k)`, including
the measurement profiles.

## Accuracy

The test suite checks the requirements of the VDE FNN guideline for low-voltage state
estimation (2025): on a radial feeder with 40 households and smart meters at 15 % of them,
over 1000 time steps, the 99th percentile of the voltage error is 0.6 % of nominal (required:
2 %) and of the line-current error 5.6 % of the rating (required: 10 %), against 13 % for
the schedules alone. Exact measurements reproduce the power flow, and estimates agree with
Power Grid Model ([verification](@/docs/verification.md)). The method is in
[methods](@/docs/methods.md#state-estimation).
