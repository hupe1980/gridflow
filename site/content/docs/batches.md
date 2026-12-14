+++
title = "Batches"
description = "Run time-series power flow in Rust and Python. Vary load, solar inverter ratings, Q(U) limits and switching states. Read voltages and loading in chunks."
weight = 40

[extra]
head_title = "Time-series power flow in batches"
+++

A batch solves independent scenarios on one grid. Vary load, generation,
inverter ratings, source voltages, switching states or [line parameters](#comparing-cable-types).
Scenarios with the same network share its factorisation. Each scenario
chooses its own [tap positions](@/docs/regulation.md) and reports its own errors.

Give one profile per changed element. Omit a field or use NaN in a single
scenario for the default. For meter readings, see
[state estimation](@/docs/estimation.md#time-series).

## Rust

```rust
use gridflow::{Batch, BranchProfile, Grid, Options, Profile, SourceProfile, Terminal};

let grid = Grid::from_json(gridflow::examples::FEEDER)?;
let batch = Batch::new(3)
    .load(Profile::new(40).p_w(vec![60e3, 90e3, 120e3]).q_var(vec![10e3, 20e3, 30e3]))
    .source(SourceProfile::new(10).u_ref_pu(vec![1.0, 1.02, f64::NAN]))
    .branch(BranchProfile::new(30).status(vec![true, true, false]));
let result = grid.solve_batch(batch, &Options::default())?;
for k in 0..result.len() {
    println!("{k}: {:?}", result.solution(k)?.u_pu(3, Terminal::A));
}
```

| Profile field | Values | |
|---|---|---|
| `status` | one per scenario | switched on or off |
| `p_w`, `q_var` | one per scenario, or one per phase connection per scenario (scenario-major) | W, var |
| `sn_va` | one per scenario | total inverter VA for Q(U) or cos φ(P) |
| `q_max_var` | one per scenario | absolute reactive limit in var for VDE Q(U) |
| `u_pu` | one per scenario | pu, the set point of a generator that [holds a voltage](@/docs/model.md#voltage-control) |
| `SourceProfile::u_ref_pu` | one per scenario | pu |
| `SourceProfile::angle_rad` | one per scenario | rad |
| `BranchProfile::status`, `from_status`, `to_status` | one per scenario | closed or open; `status` sets both sides |
| `LineProfile` | one per scenario | [line parameters](#comparing-cable-types) |

## Vary inverter ratings

Use `sn_va` for installed capacity and `p_w` for available watts. Set
`status` to false before installation. These profiles reuse the prepared network.

For a 6000 VA generator with [VDE Q(U)](@/docs/model.md) and a grid limit of
1800 var, the default limit is 30% of each scenario’s rating. Set `q_max_var`
to override it. Terminal voltage determines actual Q.

```rust
let batch = Batch::new(3).generator(Profile::new(50)
    .sn_va(vec![4000., f64::NAN, 10000.])
    .q_max_var(vec![900., f64::NAN, 2500.]));
```

| Scenario | Rating | Default limit | Limit with this profile |
|---|---:|---:|---:|
| 0 | 4000 VA | 1200 var | 900 var |
| 1 | 6000 VA | 1800 var | 1800 var |
| 2 | 10000 VA | 3000 var | 2500 var |

For `gridflow solve grid.json --profiles profiles.json --table appliances`,
save these arrays in `profiles.json`. Python’s `grid.solve_batch` accepts
the same mapping with `None` or `np.nan` for `null`.

```json
{"generators": {"id": [50], "sn_va": [[4000], [null], [10000]],
                "q_max_var": [[900], [null], [2500]]}}
```

Ratings and limits must be positive finite totals, even when switched off.
A limit cannot exceed the scenario rating. Custom Q(U) curves keep their
Q/sn points. With `watt_priority`, both Q(U) controls enforce the rating per
connection. For cos φ(P), the rating sets P/sn and selects the default
curve at the 4600 VA threshold. State estimation rejects inverter profiles.

## Switching

A branch profile opens or closes lines, links and transformers per scenario: a busbar
coupler, a normally open point, a feeder taken out for maintenance. Scenarios with the same
statuses form a **switching state**, solved on its own topology: islands lose their supply,
a closed ring becomes meshed. Each state's network is built when its scenarios are solved
and dropped after, so thousands of states never sit in memory together. Every scenario
equals a single solve of the switched grid. [Contingency analysis](@/docs/contingencies.md)
builds on this. State estimation keeps the grid's topology and refuses branch profiles.

`BatchSolution` gives per scenario `ok(k)`, `error(k)`, `iterations(k)` and the full
`solution(k)`. For every scenario at once, scenario-major (entry `k * rows + r`):

- `loadings()` returns `id`, `kind` and `loading` in the same branch order as `flows()`.
- `voltages()` returns just the keys, `u_neutral_pu` and `energized`, in the same row order as `nodes()`.
- `nodes()`: node voltages, with the node and terminal of each row as keys;
- `flows()`: branch powers, currents and loading, appliance powers, and losses per
  scenario, with the branch and appliance ids as row keys. Computed on first use over the
  batch's threads;
- `taps(k)`: the tap position of every regulator in scenario `k`.

Failed scenarios have NaN numerical results and false supply flags. Check `ok` first. Results are bitwise identical for any
`Options::threads` and on every platform, WebAssembly included ([reproducible
results](@/docs/methods.md#reproducible-results)).

## Python

Pass a mapping of `loads`, `generators`, `sources`, `branches` and `lines` to their ids and NumPy
arrays shaped `(scenarios, ids)`, or `(scenarios, ids, phases)` for per-phase powers.
Use integer IDs in the signed 64-bit range. Generators that hold a voltage also
take `u_pu`. An all-NaN `sn_va` column skips the rating for that generator, so
one array can cover different controls.
Branch statuses are 1 (closed), 0 (open) or NaN (the grid's):

```python
import numpy as np
import gridflow

grid = gridflow.example()
p = np.array([[60e3], [90e3], [120e3]])
result = grid.solve_batch({"loads": {"id": [40], "p_w": p, "q_var": p * 0.2}})

result.ok                    # array([ True,  True,  True])
result.nodes["u_pu"]         # shape (3, 3): scenarios × node rows; also u_neutral_pu, voltage, energized
n = result.nodes["terminal"] == "n"
(result.nodes["u_pu"][:, n] * result.nodes["base"][n]).max(axis=1)   # neutral rise per scenario, V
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

## Read just the voltage columns

Use `result.voltages()` in Rust or Python if you need customer voltage magnitudes.
It skips the full batch of complex voltages and the branch and appliance flows.
A phase is measured against its own node's neutral where present, otherwise against
earth. The neutral row itself has a NaN magnitude. Each row keeps its original index.

In Python, retain the returned table when reusing it. The two value columns take
9 bytes per scenario and terminal in NumPy, compared with 33 for `result.nodes`.
Both tables also hold row keys. These sizes exclude the solved states and temporary
buffers. If you have already read `result.nodes`, the projection shares those arrays.

## Read a year in chunks

`solve_batch_chunks` checks the entire forecast before returning an iterator. Pulling
one item solves up to the requested number of scenarios. Stopping skips later solves.
Each pair holds a zero-based global offset and an ordinary batch result. An empty
batch yields nothing. The chunk size must be positive.

```rust
for (start, part) in grid.solve_batch_chunks(batch, &Options::default(), 512)? {
    for k in 0..part.len() {
        if let Some(error) = part.error(k) {
            eprintln!("scenario {} failed: {error}", start + k);
        }
    }
}
```

In Python the default is 512 scenarios. Find the lowest supplied phase-to-neutral
voltage, keeping the earliest input scenario on ties. The `energized` column comes
from the switched network. A failed solve also has false flags, so report errors
separately. An empty study or a study without supplied phases leaves `worst` as `None`.

```python
import gridflow
import numpy as np

grid = gridflow.example().four_wire(10.0)
power = np.linspace(60e3, 120e3, 35040)[:, None]
updates = {"loads": {"id": [40], "p_w": power}}
worst = None
for start, part in grid.solve_batch_chunks(updates):
    for k in np.flatnonzero(~part.ok):
        print("Failed", start + k, part.error(int(k)))
    nodes = part.voltages()
    supplied = nodes["energized"] & (nodes["terminal"] != "n")
    if supplied.any():
        u = np.where(supplied, nodes["u_neutral_pu"], np.inf)
        k, r = np.unravel_index(u.argmin(), u.shape)
        point = (u[k, r], start + k, r, nodes["node"][r], nodes["terminal"][r])
        worst = point if worst is None else min(worst, point)
print(worst)  # pu, scenario, row, node ID, terminal
```

The iterator snapshots input profiles and releases each result to the caller.
Input memory grows with the forecast. Retaining parts or arrays also uses memory.
A larger chunk can improve thread utilization and reduce repeated network builds.
Use [simulation](@/docs/simulation.md) when one step depends on the previous one.

## Find the highest branch loading

Use `part.loadings()` when you only need the fraction of rating. A value of 1
means 100%. Zero can mean an open branch or no current. Links, unrated lines
and failed scenarios have NaN values. Check scenario errors separately.
Use the full branch table if you also need powers or currents.

```python
import gridflow
import numpy as np

grid = gridflow.example()
updates = {"loads": {"id": [40], "p_w": [[60000], [120000], [120000]]}}
peak = None
for start, part in grid.solve_batch_chunks(updates, chunk_size=2):
    for k in np.flatnonzero(~part.ok):
        print("Failed", start + k, part.error(int(k)))
    branches = part.loadings()
    loading = branches["loading"]
    if not np.isfinite(loading).any():
        continue
    k, r = np.unravel_index(np.nanargmax(loading), loading.shape)
    value = loading[k, r]
    if peak is None or value > peak[0]:
        peak = (value, start + k, branches["kind"][r], branches["id"][r])
print(peak)  # fraction, scenario, branch kind, branch ID
```

The first row in the earliest matching scenario wins a tie. If no rated
branch has a result, `peak` stays `None`. Each chunk needs one real value per
branch per scenario plus the row keys for this table.

## Comparing cable types

A line profile gives a line other parameters per scenario: impedances, capacitances and the rating, each
of the whole line as in the grid. That compares cable types, or draws the parameters of a cable nobody
knows, without a grid per case:

```python
types = {                       # R, X in Ω/km and the rating in A
    "NAYY 4x150": (0.206, 0.080, 270.0),
    "NAYY 4x240": (0.125, 0.080, 364.0),
}
km = 0.302
r, x, rated = np.array(list(types.values())).T
result = grid.solve_batch({"lines": {
    "id": [30],
    "r1_ohm": r[:, None] * km,      # shape (scenarios, lines)
    "x1_ohm": x[:, None] * km,
    "i_rated_a": rated[:, None],
}})
result.nodes["u_pu"].min(axis=1)    # lowest voltage per cable type
result.branches["loading"][:, 0]    # loading against each type's rating
```

```rust
let line = LineProfile::new(30).r1_ohm(vec![0.062, 0.038]).x1_ohm(vec![0.024, 0.024]);
let result = grid.solve_batch(Batch::new(2).line(line), &Options::default())?;
```

| Profile field | |
|---|---|
| `r1_ohm`, `x1_ohm`, `c1_f` | positive sequence |
| `r0_ohm`, `x0_ohm`, `c0_f` | zero sequence |
| `i_rated_a` | the rating that loadings refer to |

Every scenario equals a grid built with its values. Scenarios with the same values share one
network, and ratings alone need no new network. Line profiles combine with loads and switching, and
apply in envelopes; state estimation and simulations refuse them, and so do lines given as matrices.
On a line with a [neutral](@/docs/model.md#four-wire-low-voltage-grids) the positive sequence
re-derives its four cores, so cable variants work four-wire too; zero-sequence values are refused
there.

Another transformer is a matter of switching: put one per type between the same nodes and close one of
them per scenario.

## Solving a kept grid again

A `Grid` keeps its network and factorisation. To solve it with new loads, keep it and give a
batch of one instead of building a new grid:

```python
now = grid.solve_batch({"loads": {"id": [40], "p_w": [[75e3]]}}).solution(0)
```

```rust
let batch = Batch::new(1).load(Profile::new(40).p_w(vec![75e3]));
let now = grid.solve_batch(batch, &Options::default())?.solution(0)?;
```

That skips reading the grid, assembling its network and ordering its matrix. When a step depends on the one before, use a [simulation](@/docs/simulation.md).

## Power Grid Model batch updates

A Power Grid Model update dataset (`"type": "update"`, `"is_batch": true`) reads directly:
`Grid::batch_from_pgm_json` in Rust; in Python pass the JSON text to `solve_batch`. Updates
of `sym_load`, `asym_load`, `sym_gen`, `asym_gen` (`status`, `p_specified`,
`q_specified`), `voltage_regulator` (`u_ref`), `source` (`u_ref`, `u_ref_angle`) and `line`, `asym_line`, `link`,
`transformer` (`from_status`, `to_status`) are read, dense or sparse; rows without an id
refer to the component at the same position in the input.

## Performance

Scenarios run in blocks of 32 that share each triangular solve, converged scenarios drop
out, and blocks are spread over all cores (see [methods](@/docs/methods.md#batches));
[verification](@/docs/verification.md) has the timings.
