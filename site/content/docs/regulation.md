+++
title = "Tap regulation"
description = "On-load tap changers that hold a busbar or load-centre voltage in a band, with line-drop compensation and cascades, in every power flow and batch."
weight = 42

[extra]
head_title = "On-load tap changers and line-drop compensation"
+++

A **tap regulator** moves a transformer's on-load tap changer so that the voltage at one
side stays in a band around a set point. Regulated distribution transformers (rONT) do this
for low-voltage grids with PV, and every HV/MV substation does it for its feeders. gridflow
chooses the tap positions inside the power flow, in single solves and in every scenario of a
batch, and reports which position each regulator chose.

## A regulator

Give the transformer a `tap` and add a regulator with its set point and band, line to line:

```json
"regulators": [
  {"id": 40, "transformer": 20, "u_set_v": 400, "u_band_v": 10}
]
```

| Regulator field | Unit | Default | |
|---|---|---|---|
| `transformer` | | required | a transformer with a `tap`, at most one regulator each |
| `u_set_v` | V | required | set point, the centre of the band |
| `u_band_v` | V | required | band width: the voltage is kept in `u_set_v ± u_band_v/2` |
| `side` | | `to` | the controlled side |
| `r_ohm`, `x_ohm` | Ω | 0 | line-drop compensation |
| `delay_s`, `step_delay_s` | s | 15, 2 | delays in a [simulation](@/docs/simulation.md#tap-changers) |
| `status` | | `true` | |

The controlled voltage is the positive-sequence voltage of the controlled side, line to
line. With line-drop compensation it is the voltage at a virtual point behind `r + jx`
down the feeder, `√3·|U − I·Z|` with `I` the current leaving the transformer, so the
regulator holds the load centre rather than the busbar.

## Solve

```rust
let solution = grid.solve(&Options::default())?;
let r = solution.regulators();
println!("tap {} at {:.1} V ({})", r.tap[0], r.u_control[0], r.state[0].as_str());
```

```python
r = grid.solve().regulators
print(r["tap"], r["u_control"], r["state"])
```

| State | Meaning |
|---|---|
| `in_band` | the controlled voltage lies in the band |
| `outside` | the band lies between two adjacent positions; the one closer to the set point is kept |
| `at_limit` | outside the band with the tap at its end position |
| `off` | switched off, or the controlled side is not energized |

A band no position can reach is not an error: the tap stays at its limit and the state
says so. The solution is always the converged power flow at the reported positions.

## Strategies

`Options::taps` (Python `taps=`) says how a regulator chooses among the positions in its
band:

| Strategy | Position |
|---|---|
| `band` (default) | the one nearest the given position, as a tap changer stepping from there would stop |
| `lowest` | the lowest controlled voltage in the band, e.g. to leave room for PV feed-in |
| `highest` | the highest controlled voltage in the band, e.g. for load growth |
| `hold` | none: every tap stays at its given position, as in a plain power flow |

## Several regulators

Regulators in series, such as an HV/MV transformer feeding a regulated MV/LV transformer,
are decided from the source outward: an upstream tap moves every voltage downstream.
Regulators at the same distance from the source move together.

## Batches

In a batch every scenario chooses its own positions; `BatchSolution::taps(k)` gives them
per scenario, and in Python `result.regulators` holds `tap` and `u_control` shaped
(scenarios, regulators). A year of hourly scenarios with a regulated HV/MV transformer takes
about twice as long as the same year with the tap fixed (see
[performance](@/docs/verification.md#performance)).

## Delays

A power flow gives the positions at which the taps come to rest. A
[simulation](@/docs/simulation.md#tap-changers) gives each movement at its time, after the
regulator's delays.

## Power Grid Model input

`transformer_tap_regulator` rows are read as regulators. Power Grid Model's
`any_valid_tap`, `min_voltage_tap` and `max_voltage_tap` correspond to `band`, `lowest` and
`highest`; its default (no tap changing) is `hold`. Both tools choose the same positions on
the same grids (see [verification](@/docs/verification.md#tap-regulation)).
