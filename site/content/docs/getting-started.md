+++
title = "Getting started"
description = "Install gridflow, load a grid, solve the power flow and read voltages and loading, in Rust and in Python."
weight = 10

[extra]
head_title = "Get started with power flow in Rust and Python"
+++

gridflow computes the steady state of a distribution grid: node voltages per conductor,
branch currents and flows, appliance powers and losses. A grid is loaded once, validated
once, and then solved as often as needed.

## A first grid

A 10 kV source feeds a 400 kVA Dyn5 transformer, a cable runs to a load of 90 kW and
20 kvar. Save it as `feeder.json`:

```json
{
  "nodes": [
    {"id": 1, "u_rated_v": 10000},
    {"id": 2, "u_rated_v": 400},
    {"id": 3, "u_rated_v": 400}
  ],
  "sources": [{"id": 10, "node": 1}],
  "transformers": [
    {"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
     "uk": 0.04, "pk_w": 4600, "winding_from": "d", "winding_to": "yn", "clock": 5}
  ],
  "lines": [
    {"id": 30, "from": 2, "to": 3, "i_rated_a": 270,
     "sequence": {"r1_ohm": 0.0627, "x1_ohm": 0.0242, "r0_ohm": 0.25, "x0_ohm": 0.097}}
  ],
  "loads": [{"id": 40, "node": 3, "p_w": 90000, "q_var": 20000}]
}
```

Every field carries its unit in its name (`u_rated_v`, `p_w`, `r1_ohm`). The
[grid model](@/docs/model.md) lists every element and field.

## Rust

```sh
cargo add gridflow
```

```rust
use gridflow::{Grid, Options, Terminal};

let grid = Grid::from_json(&std::fs::read_to_string("feeder.json")?)?;
let solution = grid.solve(&Options::default())?;
println!("{:.4} pu", solution.u_pu(3, Terminal::A).unwrap_or_default()); // 0.9551 pu
```

`Options::default()` picks the symmetry and the method itself; set them when you need to:

```rust
use gridflow::{Method, Options, Symmetry};

let options = Options::default().symmetry(Symmetry::Asymmetric).method(Method::Newton);
```

A grid can also be built in code, without JSON: [`Model`](https://docs.rs/gridflow/latest/gridflow/model/struct.Model.html)
and its elements are plain structs with constructors and typed units, so a wrong field or
unit fails to compile.

```rust
use gridflow::model::{Line, Load, Node, SequenceParameters, Source};
use gridflow::units::{kv, kvar, kw, ohm};
use gridflow::{Grid, Model};

let model = Model {
    nodes: vec![Node::new(1, kv(0.4)), Node::new(2, kv(0.4))],
    sources: vec![Source::new(10, 1)],
    lines: vec![Line::with_sequence(20, 1, 2, SequenceParameters { r1: ohm(0.05), x1: ohm(0.02), ..Default::default() })],
    loads: vec![Load::new(30, 2, kw(20.0), kvar(5.0))],
    ..Model::default()
};
let grid = Grid::new(model)?;
```

`Grid` keeps the prepared network (admittance matrix and ordering); new loads on it are a
[batch](@/docs/batches.md), even of one scenario.

## Python

```sh
pip install gridflow
```

```python
import gridflow

grid = gridflow.load("feeder.json")      # or Power Grid Model, pandapower, SimBench
solution = grid.solve()
print(solution)                          # Solution(symmetric, fixed_point, 5 iterations, losses 3919.5 W)
print(solution.u_pu(3))                  # 0.9551…
solution.nodes.to_pandas()               # node, terminal, voltage, u, u_pu, u_neutral_pu, angle, base, energized
```

Result tables are mappings of column name to NumPy array; `to_pandas()` and `to_polars()`
convert them.

## Command line

The Python package also installs a `gridflow` command:

```sh
gridflow solve feeder.json                     # node voltages as an aligned table
gridflow solve feeder.json --table branches -f csv > branches.csv
```

The [command line](@/docs/cli.md) guide lists every command and option.

## Results

| Table | Rows | Columns |
|---|---|---|
| nodes | one per node terminal (one per node in a symmetric solve) | node, terminal, voltage (complex V to earth), u (V), u_pu, u_neutral_pu, angle (rad), base (V), energized |
| branches | lines, links, transformers | id, kind, from, to, p/q at each side (W, var, into the branch), i_from, i_to (A), loading, energized |
| conductors | one per branch conductor and side | id, side, terminal, current (complex A into the branch), loading |
| appliances | sources, loads, generators, shunts | id, kind, node, p, q (W, var; consumed by loads and shunts, produced by generators and sources), energized, curtailed (W a P(U) control holds back), limited (a control at the end of its characteristic or reducing P) |
| connections | one per phase connection of an appliance (a third per phase in a symmetric solve) | id, kind, node, terminal, to (a terminal or earth), p, q |

`u_pu` is the voltage magnitude over the node's phase-to-earth base `U_n/√3`. `u_neutral_pu` is the
phase-to-neutral voltage over the same base, as EN 50160 judges four-wire grids; it equals `u_pu` at
a node without a neutral and is NaN on the neutral's own row, whose `u` and `u_pu` are how far the
neutral has risen against earth (`nodes["u"][nodes["terminal"] == "n"].max()`).

A conductor's loading is its current over `i_rated_a` on a line (the neutral included) and over
the rated current `sn_va/(√3·u_v)` of its side on a transformer phase; a transformer neutral and a
link have none. A branch's loading is the largest of its conductors'. A solution also reports the
method that converged, its iterations and the largest voltage change of each iteration.

One value needs no table: `voltage`, `u_pu` and `u_neutral_pu` take a node and a terminal,
`current` and `loading` a branch, a side and a conductor. Each lookup takes constant time.

```python
solution.u_neutral_pu(3, "a")    # phase to neutral, per unit
solution.current(30, "to", "n")  # complex current in the neutral at the load end, A
solution.loading(30, "to", "n")  # over i_rated_a; None without a rating
```

In Rust: `solution.current(30, Side::To, Terminal::N)`. A symmetric solution answers every phase
(b and c rotated from a) and a neutral without current.

## When something is wrong

Loading reports **every** problem of a grid at once, each with the element, the field, the
rule it breaks and how to fix it:

```text
the grid has 2 problems:
  - line 30, to: node 9 does not exist [unknown_node]; fix: refer to the id of a node in the grid
  - load 40, phases: node 3 has no terminal n [unknown_terminal]; fix: connect to phases the node has
```

In Python the same arrives as `gridflow.Error` with `kind` (`invalid`) and `problems`, a
list of dicts with `element`, `id`, `field`, `rule`, `message` and `fix`.

A solve either converges within the tolerance or fails with `not_converged`, listing every
method it tried, why each stopped and where the residual was largest; there is no
best-effort answer:

```text
power flow did not converge to 1e-8 pu
  - fixed_point: stagnation after 23 iterations, residual 2.609e1 pu, largest at node 3 terminal a
  - newton: iteration limit after 20 iterations, residual 1.265e2 pu, largest at node 3 terminal a
  fix: check for overloads (loads far above what the grid can carry), very long lines or wrong units; solve a lighter scenario to see the voltage profile
```
