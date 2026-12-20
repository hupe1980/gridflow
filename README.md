# gridflow

**Power flow for distribution grids in Rust and Python.** Solve balanced or
unbalanced three-phase networks, including four-wire feeders with an explicit
neutral. Estimate grid state, calculate fault currents and test hosting capacity.

[![crates.io](https://img.shields.io/crates/v/gridflow)](https://crates.io/crates/gridflow)
[![PyPI](https://img.shields.io/pypi/v/gridflow)](https://pypi.org/project/gridflow/)
[![CI](https://github.com/hupe1980/gridflow/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/gridflow/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/gridflow/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/gridflow/) · [API reference](https://docs.rs/gridflow) · [Python package](https://pypi.org/project/gridflow/)**

```sh
cargo add gridflow      # Rust
pip install gridflow    # Python 3.11+
```

```rust
use gridflow::{Grid, Options, Terminal};

let grid = Grid::from_json(gridflow::examples::FEEDER)?;
let solution = grid.solve(&Options::default())?;
println!("{:.4} pu", solution.u_pu(3, Terminal::A).ok_or("missing phase A at node 3")?); // 0.9551 pu
```

```python
import gridflow

solution = gridflow.example().solve()
print(f"{solution.u_pu(3):.4f} pu")  # 0.9551 pu
```

```sh
gridflow example > feeder.json  # save a copy in a new directory
gridflow solve feeder.json --table branches
```

The three built-in models work offline. Use `gridflow.example("measured")` for
state estimation and `gridflow.example("substation")` for a tap regulator and
battery. Rust exposes their JSON as `gridflow::examples::MEASURED` and
`gridflow::examples::SUBSTATION`.

Other formats open with `gridflow.load` in Python and the command line, or `Grid::from_*` in
Rust: Power Grid Model and pandapower JSON, MATPOWER case files, CGMES 2.4.15 and 3.0 models
(folders, zip archives, XML) and SimBench CSV tables. `grid.names` keeps the file's names and
`grid.assumptions` lists what an import filled in. `grid.four_wire(10.0)` turns a three-wire
grid's low-voltage part into four-wire TN-C-S, so single-phase loads raise the neutral as they
do in the street.

## What it does

| | |
|---|---|
| [Power flow](https://hupe1980.github.io/gridflow/docs/methods/) | fixed point with Anderson acceleration and Newton-Raphson, chosen automatically; symmetric or unbalanced |
| [Grid model](https://hupe1980.github.io/gridflow/docs/model/) | explicit neutral and earthing, four-wire build of any low-voltage grid, transformers of every vector group with taps and phase shifts, ZIP loads |
| [Inverter and voltage control](https://hupe1980.github.io/gridflow/docs/model/#grid-code-control) | cos φ(P), Q(U) and P(U), including the VDE-AR-N 4105:2026-03 static Q(U) curve and optional active-power priority (`watt_priority`); PV nodes with reactive limits |
| [Tap regulation](https://hupe1980.github.io/gridflow/docs/regulation/) | on-load tap changers with line-drop compensation and cascades |
| [Batches](https://hupe1980.github.io/gridflow/docs/batches/) | a year of profiles, switching states or cable types, all at once or in bounded chunks |
| [Simulation over time](https://hupe1980.github.io/gridflow/docs/simulation/) | your own control between steps; tap delays, batteries, transformer ageing after IEC 60076-7 |
| [State estimation](https://hupe1980.github.io/gridflow/docs/estimation/) | weighted least squares from smart-meter and feeder measurements; unmetered transformer taps from a snapshot or a recorded series, missing readings, held-out meters, observability and bad-data tests |
| [Short circuit](https://hupe1980.github.io/gridflow/docs/short-circuit/) | IEC 60909 currents at every node for every fault type, with inverters and machines |
| [Hosting capacity](https://hupe1980.github.io/gridflow/docs/hosting-capacity/) | the largest PV system, heat pump or charging point per node |
| [Operating envelopes](https://hupe1980.github.io/gridflow/docs/envelopes/) | import and export limits of flexible connections per forecast step |
| [Contingencies](https://hupe1980.github.io/gridflow/docs/contingencies/) | N-1: every line and transformer out of service in turn |
| [Sensitivities](https://hupe1980.github.io/gridflow/docs/sensitivities/) | voltage and loading per watt, var and tap position |
| [pandapower](https://hupe1980.github.io/gridflow/docs/pandapower/) | drop-in `runpp`, `run_timeseries` and `calc_sc` |
| [MATPOWER](https://hupe1980.github.io/gridflow/docs/matpower/) | case files read as MATPOWER defines them |
| [CGMES](https://hupe1980.github.io/gridflow/docs/cgmes/) | CGMES 2.4.15 and 3.0 models (IEC 61970 CIM/XML) with the specification's transformer and phase-shifter equivalents, also with the equipment profile only |
| [Command line](https://hupe1980.github.io/gridflow/docs/cli/) | every study on a grid file, as a table, CSV or JSON |

## Model solar growth

Vary inverter ratings in one batch with `Profile::new(50).sn_va(vec![4000., f64::NAN, 10000.])`
or Python’s `generators.sn_va`. The middle scenario uses the grid rating.
VDE Q(U) scales its reactive limit with the rating unless you set `q_max_var`.
See [inverter profiles](https://hupe1980.github.io/gridflow/docs/batches/#vary-inverter-ratings).

## Read scenarios in chunks

Read one part at a time with `Grid::solve_batch_chunks` in Rust or `grid.solve_batch_chunks` in Python.
Each part retains the normal tables and errors. Add its starting offset to local indices to find
the original scenario. The input profiles stay in memory. For voltage studies,
`part.voltages()` in both languages reads just the node and terminal keys,
phase-to-neutral magnitudes and supply flags. For thermal studies,
`part.loadings()` reads branch IDs, kinds and fractions of rating without building
the full flow tables. Check `part.ok` for failures and skip missing ratings.

For a series of meter readings, use `Grid::estimate_batch_chunks` or
`grid.estimate_batch_chunks`. Each part has an objective per successful estimate.
The [time-series guide](https://hupe1980.github.io/gridflow/docs/estimation/#time-series)
shows how to find the step with the largest mismatch.

```python
import gridflow

grid = gridflow.example()
updates = {"branches": {"id": [30], "status": [[1], [0], [1]]}}
for start, part in grid.solve_batch_chunks(updates, chunk_size=2):
    print(start, part.ok, part.voltages()["energized"])

limits = grid.envelopes(updates, nodes=[3])
assert limits["import_limit"][1] == "unsupplied"
```

A disconnected selection gets zero common import and export. A failed base solve reports
`not_converged`. The two directions test equal simultaneous dispatch at every selected connection.

## Status

gridflow is before 1.0: the API may change between minor versions, noted in the
[changelog](CHANGELOG.md).

What the [verification guide](https://hupe1980.github.io/gridflow/docs/verification/) shows:

- The same results as Power Grid Model, pandapower and OpenDSS on the same grids: 58 of
  pandapower's bundled networks and 20 SimBench grids within 1e-8 in every result column,
  four-wire feeders, inverter control, phase shifters and tap delays against OpenDSS.
- MATPOWER's cases from case4gs to case2869pegase read from their `.m` files give the voltages
  of MATPOWER's equations within 3e-13 pu; with reactive limits every generator keeps the
  complementarity conditions within 1e-14 pu, and ENTSO-E's RealGrid (6,051 nodes) converges.
- The ENTSO-E CGMES conformity models gridflow can represent, MicroGrid's remote voltage
  regulation and static var compensator included, agree with their published results within
  1.4e-4 pu where the results follow the model's own steady-state hypothesis.
- pandapower's own voltages meet gridflow's network equations within 2.5e-12 on those 78
  networks, checked with `gridflow.pandapower.check`.
- Every solution reports Kirchhoff's current law per supplied island, independent of the
  solver's stopping test, and `Grid::check` does the same for another tool's voltages.
- Tap estimation recovers the taps of 3,332 of 3,333 MV/LV transformers on a synthetic grid
  with smart meters and matches an exhaustive search over all 25 positions of two
  transformers; from a series of 96 steps with one meter per transformer it recovers all 30
  taps of a feeder where single steps recover fewer than nine in ten.
- 180 operating points of generated weak, meshed, inverter-heavy low-voltage grids either
  converge or stop as `unsolvable` near the collapse point, naming the terminal.
- The same bits on Linux, macOS, Windows and WebAssembly for any number of threads. The Rust
  core forbids unsafe code.

What is not shown:

- Grids exported by distribution system operators: the stress corpus and the tap-estimation
  grids are synthetic.
- Comparison with field measurements of a real feeder (held-out meters give the comparison
  for any data set).
- Unbalanced results against pandapower's three-phase power flow; unbalanced grids are compared
  with Power Grid Model and OpenDSS.
- CGMES models with HVDC, several units at different nodes regulating one node, or controllers
  that move taps during the power flow: refused by name, or held at their steady-state step.

The [scope](https://hupe1980.github.io/gridflow/docs/scope/) lists what gridflow does not model.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
