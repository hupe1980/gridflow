+++
title = "Batches"
description = "Many scenarios of one grid: load and generation profiles, source voltages, time series."
weight = 40
+++

A batch solves one grid for many scenarios, such as a year of quarter-hours or a set of
contingencies in load. Each scenario changes load and generator powers and statuses and
source voltages; the network, its factorisation and the threads are shared. With
[tap regulators](@/docs/regulation.md) every scenario chooses its own tap positions. A scenario
that does not converge does not fail the batch: it carries its own error.

A batch is a count of scenarios and one **profile** per element that changes: a value per
scenario for each field it changes. Fields not given keep the grid's value, and so does a
NaN in a single scenario. To estimate many time steps from measurements, see
[state estimation](@/docs/estimation.md#time-series).

## Rust

```rust
use gridflow::{Batch, Grid, Options, Profile, SourceProfile, Terminal};

let grid = Grid::from_json(include_str!("../examples/feeder.json"))?;
let batch = Batch::new(3)
    .load(Profile::new(40).p_w(vec![60e3, 90e3, 120e3]).q_var(vec![10e3, 20e3, 30e3]))
    .source(SourceProfile::new(10).u_ref_pu(vec![1.0, 1.02, f64::NAN]));
let result = grid.solve_batch(batch, &Options::default())?;
for k in 0..result.len() {
    println!("{k}: {:?}", result.solution(k)?.u_pu(3, Terminal::A));
}
```

| Profile field | Values | |
|---|---|---|
| `status` | one per scenario | switched on or off |
| `p_w`, `q_var` | one per scenario, or one per phase connection per scenario (scenario-major) | W, var |
| `SourceProfile::u_ref_pu` | one per scenario | pu |
| `SourceProfile::angle_rad` | one per scenario | rad |

`BatchSolution` gives per scenario `ok(k)`, `error(k)`, `iterations(k)` and the full
`solution(k)`. For every scenario at once, scenario-major (entry `k * rows + r`):

- `nodes()`: node voltages, with the node and terminal of each row as keys;
- `flows()`: branch powers, currents and loading, appliance powers, and losses per
  scenario, with the branch and appliance ids as row keys. Computed on first use over the
  batch's threads;
- `taps(k)`: the tap position of every regulator in scenario `k`.

A scenario that failed is NaN throughout. Results are bitwise identical for any
`Options::threads`.

## Python

Pass a mapping of `loads`, `generators` and `sources` to their ids and NumPy arrays shaped
`(scenarios, ids)`, or `(scenarios, ids, phases)` for per-phase powers:

```python
import numpy as np
import gridflow

grid = gridflow.load("feeder.json")
p = np.array([[60e3], [90e3], [120e3]])
result = grid.solve_batch({"loads": {"id": [40], "p_w": p, "q_var": p * 0.2}})

result.ok                    # array([ True,  True,  True])
result.nodes["u_pu"]         # shape (3, 3): scenarios × node rows
result.branches["loading"]   # shape (3, 2): scenarios × branches, NaN where a scenario failed
result.appliances["p"]       # shape (3, 2): scenarios × appliances; also q, curtailed, limited
result.losses                # shape (3,): watts per scenario
result.regulators["tap"]     # shape (3, regulators): tap positions per scenario
result.solution(1).nodes     # every table of one scenario
```

Row keys (`node`, `terminal` for nodes; `id`, `kind` for branches and appliances) are
one-dimensional. `to_pandas()` and `to_polars()` give the long form, one record per
scenario and row, ready to group or pivot:

```python
df = result.branches.to_pandas()          # scenario, id, kind, p_from, …, loading
df.groupby("id")["loading"].max()         # the highest loading of each branch over the year
```

## Power Grid Model batch updates

A Power Grid Model update dataset (`"type": "update"`, `"is_batch": true`) reads directly:
`Grid::batch_from_pgm_json` in Rust; in Python pass the JSON text to `solve_batch`. Updates
of `sym_load`, `asym_load`, `sym_gen`, `asym_gen` (`status`, `p_specified`,
`q_specified`) and `source` (`u_ref`, `u_ref_angle`) are read, dense or sparse; rows without
an id refer to the component at the same position in the input.

## Performance

Scenarios run in blocks of 32 that share each triangular solve, converged scenarios drop
out, and blocks are spread over all cores (see [methods](@/docs/methods.md#batches)). On a
1000-node feeder, a year of hourly scenarios (8760) solves in 0.77 s on one core
and in 0.13 s on fourteen; [verification](@/docs/verification.md) has the numbers.
