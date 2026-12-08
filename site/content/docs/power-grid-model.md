+++
title = "Power Grid Model input"
description = "Grids and batch updates in the Power Grid Model JSON format load unchanged."
weight = 50
+++

gridflow reads the [Power Grid Model](https://lfenergy.org/projects/power-grid-model/)
JSON format (version 1.0), so grids already kept in it load without conversion:

```rust
let grid = gridflow::Grid::from_pgm_json(&text)?;
let batch = grid.batch_from_pgm_json(&update_text)?;   // a batch update dataset
```

```python
grid = gridflow.load("network.json")                   # detects the format
result = grid.solve_batch(open("update.json").read())  # a batch update dataset
```

gridflow is an independent implementation that reads the format. It is not a binding or a
port of Power Grid Model, and it is not affiliated with LF Energy. The two tools agree on
the same grids (see [verification](@/docs/verification.md)).

## What is read

Rows may be dense (lists in the order of `attributes`) or sparse (objects); `null` means the
default, and `"inf"` strings are accepted.

| Component | Becomes |
|---|---|
| `node` | a three-wire node |
| `line` | a sequence line (`r1`, `x1`, `c1`, `tan1`, `r0`, `x0`, `c0`, `tan0`, `i_n`) |
| `asym_line` | a matrix line over a, b, c; a neutral conductor is Kron-reduced, as Power Grid Model does |
| `link` | a link |
| `transformer` | a transformer, with its tap position |
| `source` | a source (`sk = inf` becomes a very stiff source) |
| `sym_load`, `asym_load`, `sym_gen`, `asym_gen` | loads and generators; `type` 0, 1, 2 as constant power, impedance, current |
| `shunt` | a shunt |
| sensors, `fault`, `transformer_tap_regulator` | read and ignored: they do not take part in a power flow |

Batch updates (`"type": "update"`, `"is_batch": true`) change `status`, `p_specified` and
`q_specified` of loads and generators and `u_ref` and `u_ref_angle` of sources, dense or
sparse, with or without ids.

## What is refused, by name

Anything gridflow would compute differently is refused with an error that names it,
never silently approximated: zigzag windings, tap-dependent short-circuit values
(`uk_min`, `uk_max`, `pk_min`, `pk_max`), a zero-sequence magnetising branch that differs
from the positive sequence, switching a source in a batch, other components, and
attributes gridflow does not know.

## Beyond the format

Power Grid Model nodes are three-wire with an earthed neutral. Four-wire grids, with a
neutral conductor, earthing impedances and neutral voltage rise, need gridflow's own
[format](@/docs/model.md). `Grid::to_json` writes any loaded grid, a Power Grid Model one
included, in gridflow JSON, as a starting point.
