+++
title = "Simulation over time"
description = "Step a grid through time with your own control in the loop: tap changer delays, battery state of charge, transformer hot-spot temperature and ageing."
weight = 44

[extra]
head_title = "Grid simulation: taps, batteries, transformer ageing"
+++

A [batch](@/docs/batches.md) solves scenarios that know nothing of each other. A
**simulation** solves one step after another and remembers what the last one left behind:

- **tap changers** act after their delays, one position at a time;
- **batteries** have a state of charge that limits what they deliver;
- **transformers** warm up, cool down and age.

You advance it step by step, so your own control is ordinary code between two steps.

## A control in the loop

A battery that relieves a transformer: it discharges after an hour above 80 % loading and
charges after one below 40 %. The grid is
[`substation.json`](https://github.com/hupe1980/gridflow/blob/main/examples/substation.json).

```python
import gridflow

sim = gridflow.example("substation").simulation()
battery_w = 0.0
for load_w in (120e3, 200e3, 300e3, 400e3, 420e3, 350e3, 220e3, 120e3):
    updates = {
        "loads": {"id": [40], "p_w": [load_w]},
        "generators": {"id": [50], "p_w": [battery_w]},
    }
    step = sim.step(3600, updates, ambient_c=25.0)
    loading = step.temperatures["loading"][0]
    battery_w = 80e3 if loading > 0.8 else -40e3 if loading < 0.4 else 0.0

step.temperatures["loss_of_life_h"]  # 0.36 h, against 0.73 h without the battery
```

```rust
use gridflow::{Batch, Grid, Options, Profile};

let grid = Grid::from_json(gridflow::examples::SUBSTATION)?;
let mut sim = grid.simulation(&Options::default())?;
sim.set_ambient(25.0);
let mut battery_w = 0.0;
for load_w in [120e3, 200e3, 300e3, 400e3, 420e3, 350e3, 220e3, 120e3] {
    let inputs = Batch::new(1)
        .load(Profile::new(40).p_w(vec![load_w]))
        .generator(Profile::new(50).p_w(vec![battery_w]));
    let step = sim.step(3600.0, &inputs)?;
    let loading = step.temperatures.loading[0];
    battery_w = if loading > 0.8 { 80e3 } else if loading < 0.4 { -40e3 } else { 0.0 };
}
```

## A step

A step has a length, up to 31 days, and the loads, generation, source voltages and switching
that hold during it, given like one scenario of a batch. What a step leaves out has the grid's
value, not the last step's. In Rust, `Batch::scenario(k)` takes one step out of a longer batch.

| Result | |
|---|---|
| `solution` | the power flow at the end of the step, with every table of a [solve](@/docs/getting-started.md) |
| `movements` | tap movements: `time_s`, `regulator`, `from`, `to` |
| `batteries` | `requested_w`, `power_w` (the mean delivered), `soc`, `energy_wh` |
| `temperatures` | `loading`, `top_oil_c`, `hot_spot_c`, `hot_spot_max_c`, `ageing_rate`, `loss_of_life_h` |

Step length is yours to choose. With constant inputs one long step and many short ones give the
same tap movements, charge and temperatures, as long as no battery reaches a limit.

A copy (`sim.copy()`, in Rust `clone()`) is independent: try an action on it, then take the one
you want. A step that fails is an error and leaves the simulation as it was.

## Tap changers

A regulator moves its tap once the voltage has been on the same side of its band for `delay_s`
(default 15 s), and again every `step_delay_s` (default 2 s) until the voltage is back in the
band or the tap at its limit. The delay starts anew when the voltage returns to the band or
crosses to its other side. `taps="hold"` (`Taps::Hold`) keeps every tap where it is.

Give an upstream regulator a shorter delay than a downstream one, so that the downstream tap
does not correct what the upstream tap is about to. When a band is narrower than one position,
the tap hunts; after 10,000 movements in a step that is an error naming the regulator.

## Batteries

A battery is a generator with `storage`:

```json
{"id": 50, "node": 2, "storage": {"energy_wh": 200000, "charge_max_w": 100000, "discharge_max_w": 100000}}
```

| Storage field | Unit | Default | |
|---|---|---|---|
| `energy_wh` | Wh | required | usable energy between a state of charge of 0 and 1 |
| `soc` | | 0.5 | state of charge at the start |
| `soc_min`, `soc_max` | | 0, 1 | its range |
| `efficiency_charge`, `efficiency_discharge` | | 0.95 | stored over drawn, and fed-in over taken energy |
| `charge_max_w`, `discharge_max_w` | W | no limit | at the grid connection |

`p_w` is the power asked for, positive to discharge and negative to charge. It is cut to the
power limits, and to the constant power that empties or fills the battery exactly at the end of
the step. Inverter controls apply as for any [generator](@/docs/model.md#grid-code-control), and
the charge follows delivered power. With Q(U) watt priority, a battery asked to charge
at 6 kW through a 5 kVA inverter can draw at most 5 kW before conversion losses.

Batteries and tap controllers of a pandapower network are
[read from its tables](@/docs/pandapower.md#over-time).

## Transformer temperature and ageing

A transformer with `thermal` reports the top-oil and hot-spot temperature and the ageing of its
insulation after IEC 60076-7. `{"cooling": "distribution"}` is enough: the constants come from
the standard's tables, the loss ratio from `pk_w` and `p0_w`.

| Thermal field | Unit | Default | |
|---|---|---|---|
| `cooling` | | `distribution` | `distribution`, `onan`, `onaf`, `of` or `od` |
| `loss_ratio` | | `pk_w/p0_w` | load over no-load losses at rated current |
| `top_oil_rise_k`, `hot_spot_rise_k` | K | by cooling | top oil over ambient, and hot spot over top oil, at rated current |
| `oil_minutes`, `winding_minutes` | min | by cooling | time constants |
| `oil_exponent`, `winding_exponent`, `k11`, `k21`, `k22` | | by cooling | the standard's `x`, `y` and constants |
| `upgraded_paper` | | `false` | thermally upgraded paper: normal ageing at 110 °C instead of 98 °C |

The most loaded phase heats the transformer. It starts in the steady state of its first step;
the temperature around it is 20 °C until you set another (`ambient_c`, `set_ambient`). An
`ageing_rate` of 1 is normal ageing; `loss_of_life_h` counts hours of it.

The model holds for the loads the standard allows. Above about 140 °C gas bubbles may form in
the insulation, a risk that ageing does not show.

Without a grid, from a series of load factors:

```python
day = gridflow.transformer_temperature([0.5, 1.2, 0.8], ambient_c=30.0, seconds=3600, loss_ratio=7.7)
day["hot_spot_max_c"].max()
```

```rust
use gridflow::{Cooling, Thermal};

let transformer = Thermal { loss_ratio: Some(7.7), ..Thermal::new(Cooling::Distribution) };
let day = transformer.temperatures(&[0.5, 1.2, 0.8], &[30.0; 3], 3600.0)?;
```

## Which tool for which question

| | |
|---|---|
| [Batch](@/docs/batches.md) | steps that do not depend on each other: a year of profiles, on all cores |
| Simulation | steps that do: delays, storage, heat, your own control |

[Methods](@/docs/methods.md#simulation-over-time) has the equations,
[verification](@/docs/verification.md#simulation-over-time) the comparison with OpenDSS and the
standard's examples.
