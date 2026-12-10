+++
title = "Power Grid Model input"
description = "Grids and batch updates in the Power Grid Model JSON format load unchanged: which components and fields are read, and where conventions differ."
weight = 55

[extra]
head_title = "Power Grid Model JSON input"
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
| `sym_voltage_sensor`, `asym_voltage_sensor` | voltage [measurements](@/docs/estimation.md): sym line to line becomes phase to earth (÷√3), asym one per phase |
| `sym_power_sensor`, `asym_power_sensor` | power measurements on a branch side or an appliance; `power_sigma` is the apparent-power deviation, split equally over P and Q; `p_sigma`, `q_sigma` override it |
| `sym_current_sensor`, `asym_current_sensor` | current magnitude measurements (`i_angle_sigma` must be `inf`) |
| `transformer_tap_regulator` | a [tap regulator](@/docs/regulation.md) (`control_side`, `u_set`, `u_band`, line-drop compensation, `status`) |
| `voltage_regulator` | [voltage control](@/docs/model.md#voltage-control) of its generator (`u_ref`, `q_min`, `q_max`, `status`); the generator's `q_specified` is ignored, as Power Grid Model does |
| `fault` | read and ignored: [short circuit](@/docs/short-circuit.md) calculates every node and fault type; the page maps the fields; short-circuit data of loads and generators exist only in gridflow's own format |

Batch updates (`"type": "update"`, `"is_batch": true`) change `status`, `p_specified` and
`q_specified` of loads and generators, `u_ref` of voltage regulators, `u_ref` and
`u_ref_angle` of sources and
`from_status` and `to_status` of lines, links and transformers, dense or sparse, with or
without ids.

Transformer loading is the largest phase current over the rated current of its side;
Power Grid Model divides the larger apparent power by `sn`. The two differ by the voltage
ratio. Line loading is the same in both.

## What is refused, by name

Anything gridflow would compute differently is refused with an error that names it,
never silently approximated: three-winding transformers, tap-dependent short-circuit values
(`uk_min`, `uk_max`, `pk_min`, `pk_max`), a zero-sequence magnetising branch that differs
from the positive sequence, switching a source in a batch, regulators of three-winding
transformers, voltage regulators of loads, batch updates of tap regulators and of the status
or limits of voltage regulators, power sensors on node injections or
three-winding transformer sides, current angle measurements, other components, and attributes
gridflow does not know.

## Beyond the format

Power Grid Model nodes are three-wire with an earthed neutral. Four-wire grids, with a
neutral conductor, earthing impedances and neutral voltage rise, need gridflow's own
[format](@/docs/model.md). `Grid::to_json` writes any loaded grid, a Power Grid Model one
included, in gridflow JSON, as a starting point.
