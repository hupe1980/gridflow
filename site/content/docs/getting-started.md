+++
title = "Getting started"
description = "Install gridflow, load a grid, solve the power flow and read voltages and loading, in Rust and in Python."
weight = 10

[extra]
head_title = "Get started with power flow in Rust and Python"
+++

The built-in feeder connects a 90 kW load to a 10 kV source through a
400 kVA transformer and a cable. Solve it without a grid file. The voltage
at node 3 is **0.9551 pu**.

## A first grid

| Model | Rust JSON constant | Python | Use |
|---|---|---|---|
| Feeder | `examples::FEEDER` | `gridflow.example()` | Power flow |
| Measured feeder | `examples::MEASURED` | `gridflow.example("measured")` | State estimation |
| Substation | `examples::SUBSTATION` | `gridflow.example("substation")` | Tap control and storage |

## Rust

```sh
cargo add gridflow
```

[CGMES models](@/docs/cgmes.md) need the feature `cim` (`cargo add gridflow --features cim`);
every other format is read by default.

```rust
use gridflow::{Grid, Options, Terminal};

let grid = Grid::from_json(gridflow::examples::FEEDER)?;
let solution = grid.solve(&Options::default())?;
println!("{:.4} pu", solution.u_pu(3, Terminal::A).ok_or("missing phase A at node 3")?); // 0.9551 pu
```

`Options::default()` selects the symmetry and solver. To choose both explicitly, use the following options.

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

grid = gridflow.example()
solution = grid.solve()
print(solution)                          # Solution(symmetric, fixed_point, 5 iterations, losses 3919.5 W)
print(solution.u_pu(3))                  # 0.9551…
print(solution.nodes["u_pu"])
```

Tables map column names to NumPy arrays. Install pandas or polars to use
`to_pandas()` or `to_polars()`. Load your own [grid model](@/docs/model.md)
with `gridflow.load(path)`.

## Command line

The Python package also installs a `gridflow` command:

```sh
gridflow example > feeder.json                # save in a new directory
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
| appliances | sources, loads, generators, shunts | id, kind, node, p, q (W, var; consumed by loads and shunts, produced by generators and sources), energized, curtailed (active magnitude withheld in W), limited (curve endpoint, active reduction or capability limit) |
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
