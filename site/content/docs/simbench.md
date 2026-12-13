+++
title = "SimBench grids"
description = "Open the CSV tables of a SimBench grid in Rust, Python or from the command line, with every element found by its name."
weight = 57

[extra]
head_title = "SimBench CSV grids in Rust and Python"
+++

[SimBench](https://simbench.de/) publishes benchmark grids from low to extra-high voltage as folders
of CSV tables: `Node.csv`, `Line.csv`, `LineType.csv` and so on. gridflow reads such a folder as it is,
without pandapower or the simbench package:

```python
import gridflow

grid = gridflow.load("1-LV-rural1--0-sw")           # the folder
solution = grid.solve()
solution.u_pu(grid.id("Node", "LV1.101 Bus 4"))
[grid.names[i] for i in solution.nodes["node"]]      # the SimBench name of each row
```

```bash
gridflow solve 1-LV-rural1--0-sw --table branches
```

In Rust the tables come as pairs of name and text, so they can also come from memory or a browser:

```rust
use gridflow::{Grid, Limits, pandapower, simbench};

let mut texts = Vec::new();
for table in simbench::tables() {
    if let Ok(text) = std::fs::read_to_string(format!("1-LV-rural1--0-sw/{table}.csv")) {
        texts.push((table, text));
    }
}
let tables = texts.iter().map(|(name, text)| (*name, text.as_str()));
let net = simbench::Network::from_csv(tables, &Limits::default())?;
let grid = Grid::from_import(net.to_model(&pandapower::Options::default())?, &Limits::default())?;
let node = grid.id("Node", "LV1.101 Bus 4");
```

`Grid::from_simbench_csv(tables)` does the same in one call, and `Grid::from_simbench_csv_with` takes
the options and limits. Every element keeps its SimBench `id` as its name: `grid.names` (Rust
`Grid::names` and `Grid::name(id)`) and `grid.id(table, name)` translate, and the command line writes
a `name` column.
`Grid.from_simbench_csv` in Python also takes a mapping of table names to texts, and
`enforce_q_lims=True` keeps power plants within `qMin` and `qMax`.

One folder is one grid. The complete data set holds every grid beside its equivalents; cut a grid out
of it with SimBench's own tools.

## What is read

| Table | Becomes |
|---|---|
| `Node` | node, numbered by row from 0; auxiliary nodes included |
| `Line` with `LineType` | sequence line with its length and rating |
| `Line` with `DCLineType` | generators at the two ends, each holding its node's `vmSetp` |
| `Transformer` with `TransformerType` | transformer at `tappos` |
| `Switch` | link, closed where `cond` is 1 |
| `ExternalNet`, `PowerPlant`, `RES` | by `calc_type`: `vavm` a source and `pvm` a generator at the node's `vmSetp`, `pq` a generator, `Ward` and `xWard` a load and a shunt |
| `Load`, `Shunt` | load, shunt |
| `Storage` | battery with `eStore` and `chargeLevel`; positive `pStor` charges it |

Elements follow pandapower's [element models](@/docs/pandapower.md#what-is-read). `autoTap` starts no
regulator; add [regulators](@/docs/regulation.md) to the grid to control its taps. Batteries take the
default efficiencies: `etaStore` and `sdStore` are not read, nor are profiles, study cases, coordinates
and measurements.

The voltages agree with pandapower's on the same grids (see
[verification](@/docs/verification.md#against-pandapower)). One difference comes from the simbench
package: simbench 1.6.3 leaves `tap_changer_type` blank, and pandapower 3 then ignores the tap positions.
Set `net.trafo["tap_changer_type"] = "Ratio"` there to compare.

## What is assumed

SimBench gives no vector group, no short-circuit power and no zero sequence, so the import fills
them in, and a blank `tappos` too. `grid.assumptions` (Python), `Grid::assumptions` (Rust) and the
notes of the command line list each by SimBench's table, row and element name, with the column
where SimBench has one:

| Rule | Open in SimBench | Taken |
|---|---|---|
| `vector_group` | every `Transformer` | Dyn for an odd clock number of `va0` (150° gives Dyn5), YNyn for an even one, as German distribution transformers are built |
| `short_circuit_power` | every `ExternalNet` | 10 GVA, R/X 0.1 |
| `zero_sequence` | every `Transformer` and `ExternalNet` | the positive sequence's impedance |
| `tap_position` | a blank `tappos` | `tapNeutr` of its type |

```text
$ gridflow solve 1-LV-rural1--0-sw
gridflow: assumed:
  - Transformer "LV1.101 Trafo 1": no vector group; taken as Dyn5 … [vector_group]
  - Transformer "LV1.101 Trafo 1": zero-sequence short-circuit voltage is blank; … [zero_sequence]
  - ExternalNet "MV1.101 Grid": short-circuit power is blank; taken as 10 GVA with R/X 0.1 [short_circuit_power]
  - ExternalNet "MV1.101 Grid": X0/X1 is blank; taken as 1, Z0 = Z1 [zero_sequence]
```

## Four-wire

SimBench's lines carry no zero-sequence data and its nodes are three-wire, so an unbalanced
solve of the grid as read has no return path to work with and the neutral's rise stays hidden.
`four_wire` builds the low-voltage part with a neutral in every NAYY 4×… cable (four equal
cores), the transformer's star point on it and the earthing you state at the customers
([grid model](@/docs/model.md#four-wire-low-voltage-grids)):

```python
grid = gridflow.load("1-LV-rural2--0-sw").four_wire(10.0)   # 10 Ω at each customer
nodes = grid.solve().nodes
nodes["u"][nodes["terminal"] == "n"].max()                   # how far the neutral rises, V
```

With a 3.7 kW wallbox on one phase at every customer of `1-LV-rural2--0-sw`, the lowest voltage
is 0.973 pu balanced and 0.930, 0.928 and 0.925 pu phase to neutral four-wire with 0, 10 and
100 Ω at the customers; the neutral rises by up to 4.7 V at 10 Ω (`uv run --project oracle
python oracle/four_wire.py --simbench` prints every SimBench low-voltage grid).

## What is refused

A node or type that does not exist (`unknown_node`, `unknown_type`), a name given twice
(`duplicate_id`), blank or unreadable numbers (`not_finite`, `not_a_number`), an unknown `calc_type`,
transformer types with a `dVa` (`phase_shifter`) and three-winding transformers
(`unsupported_element`). All problems come at once in one error that names table, row and element.
