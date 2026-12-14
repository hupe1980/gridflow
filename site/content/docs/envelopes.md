+++
title = "Operating envelopes"
description = "Dynamic operating envelopes: the import and export limit every flexible connection can use at once, per forecast step, from exact unbalanced power flows."
weight = 48

[extra]
head_title = "Dynamic operating envelopes for distribution grids"
+++

A **dynamic operating envelope** is the power a flexible connection (a heat pump, a
wallbox, a PV inverter, a battery) may draw or feed in during one time step without the
grid leaving its limits. Grid operators compute envelopes from a forecast and send them
to the customers or their aggregators, instead of a fixed worst-case limit: flexible
exports in Australia, controllable consumers under § 14a EnWG in Germany.

For every scenario of a forecast batch, gridflow finds:
- the **import** envelope: the largest power every connection can draw at once;
- the **export** envelope: the largest power every connection can feed in at once;
- for each, the limit that binds: a phase voltage, a line or transformer loading.

The envelope is the same at every connection (equal allocation) and adds to the
forecast. Every value comes from exact power flows of that scenario, unbalanced and
four-wire where the grid is, with inverter controls and tap regulators acting.

## A forecast

```rust
use gridflow::{Batch, EnvelopeOptions, Profile};

// 96 quarter-hours of the household loads (W).
let forecast = Batch::new(96).load(Profile::new(40).p_w(day_ahead));
let doe = grid.envelopes(Some(&forecast), &EnvelopeOptions::default())?;
for k in 0..doe.len() {
    println!("{k}: import {:.1} kW ({}), export {:.1} kW ({})",
        doe.import_w[k] / 1e3, doe.import_limit[k].as_str(), doe.export_w[k] / 1e3, doe.export_limit[k].as_str());
}
```

```python
doe = grid.envelopes({"loads": {"id": ids, "p_w": day_ahead}})   # one row per step
doe.to_pandas()   # scenario, import_w, import_limit, import_element, import_terminal, export_…
grid.envelopes(nodes=heat_pumps, u_min_pu=0.94)                   # the grid as given
```

```sh
gridflow envelopes grid.json --batch day_ahead.json     # Power Grid Model batch update
```

The forecast is a [batch](@/docs/batches.md) like any other: load, generator, source and
switching profiles. Without one, the result is one row for the grid as given.

| Column | |
|---|---|
| `import_w`, `export_w` | the envelope per connection (W) |
| `import_limit`, `export_limit` | `voltage_low`, `voltage_high`, `loading`, `max_power`, `base_case`, `unsupplied` or `not_converged` |
| `import_element`, `export_element` | the node or branch of that limit |
| `import_terminal`, `export_terminal` | the phase of a voltage limit |

## When a connection loses supply

Forecast profiles are validated against the original grid before any scenario is searched.
An unknown ID rejects the forecast. For a valid forecast, check the reason on each row.

1. If the base solve fails, both powers are zero with `not_converged`.
2. If a selected connection lacks supply, both are zero with `unsupplied`. The element is
   the smallest disconnected node ID in the selection. The terminal is absent.
3. Otherwise an existing violation gives zero with `base_case` and its binding element.

Each step is independent. On the [example feeder](@/docs/getting-started.md), opening line 30
disconnects node 3. Including node 2 in the selection keeps the same group throughout.

```python
switching = {"branches": {"id": [30], "status": [[1], [0], [1]]}}
limits = grid.envelopes(switching, nodes=[2, 3])
assert limits["import_limit"][1] == "unsupplied"
assert limits["export_element"][1] == 3
assert limits["import_w"][0] == limits["import_w"][2]
```

The two searches test everyone importing equally or everyone exporting equally.
Independent choices within those endpoints can give different voltages and loadings.
Replay the intended dispatch before using it.

## Options

| Option | Default | |
|---|---|---|
| `nodes` | every node with a load or generator | the connections |
| `cos_phi` | 1 | power factor: import draws and export absorbs reactive power |
| `u_min_pu`, `u_max_pu` | 0.9, 1.1 | voltage band, per unit of `U_n/√3` |
| `max_loading` | 1 | largest loading of lines and transformers |
| `tolerance` | 1e-3 | relative bracket width, with a 1 W floor |
| `max_power_w` | 1e8 | largest power searched per connection, W |
| `solve` | defaults | power-flow options (Python: `symmetry`, `taps`, `threads`) |

## How it is found

Each step and direction is a [hosting-capacity](@/docs/hosting-capacity.md) search with
every connection at once (`together`), its base the step's forecast instead of the grid as
given. A bracketed result gives the last feasible lower power.
The upper trial is within the greater of 1 W and `tolerance` times the upper power.
If that trial fails to solve, the reason is `not_converged` and the lower power can be
positive. A feasible search cap gives `max_power`. All searches of up to 512 steps run as one batch per
round, so a year of hourly steps of a 1000-node feeder takes seconds
([timings](@/docs/verification.md#performance)).

Envelopes depend strongly on whether the power flow is linear or non-linear (de Carvalho
et al. 2026); these come from the full non-linear power flow. Weighted and optimized allocations are outside this calculation.
