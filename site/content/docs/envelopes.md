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
| `import_limit`, `export_limit` | `voltage_low`, `voltage_high`, `loading`, `max_power`, `base_case` or `not_converged` |
| `import_element`, `export_element` | the node or branch of that limit |
| `import_terminal`, `export_terminal` | the phase of a voltage limit |

A step whose forecast already breaks a limit has zero envelopes with `base_case` and the
element that breaks it; a step whose power flow fails has zero with `not_converged`.
Neither stops the other steps.

## Options

| Option | Default | |
|---|---|---|
| `nodes` | every node with a load or generator | the connections |
| `cos_phi` | 1 | power factor: import draws and export absorbs reactive power |
| `u_min_pu`, `u_max_pu` | 0.9, 1.1 | voltage band, per unit of `U_n/√3` |
| `max_loading` | 1 | largest loading of lines and transformers |
| `tolerance` | 1e-3 | relative accuracy of the envelope |
| `max_power_w` | 1e8 | largest power searched per connection, W |
| `solve` | defaults | power-flow options (Python: `symmetry`, `taps`, `threads`) |

## How it is found

Each step and direction is a [hosting-capacity](@/docs/hosting-capacity.md) search with
every connection at once (`together`), its base the step's forecast instead of the grid as
given. The envelope is feasible in a converged power flow, and a power at most `tolerance`
above it breaks the reported limit. All searches of up to 512 steps run as one batch per
round, so a year of hourly steps of a 1000-node feeder takes seconds
([timings](@/docs/verification.md#performance)).

Envelopes depend strongly on whether the power flow is linear or non-linear (de Carvalho
et al. 2026); these come from the full non-linear power flow. Equal allocation
is the fair baseline; optimal or weighted shares per customer need an optimal power flow
and are not covered.
