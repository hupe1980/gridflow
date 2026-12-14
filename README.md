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

`gridflow.load` also opens Power Grid Model input, pandapower JSON files and folders of SimBench CSV
tables; `grid.names` and `grid.id(table, name)` keep the file's names, and `grid.assumptions` lists
what an import filled in, such as a vector group SimBench leaves open. In Rust: `Grid::from_pgm_json`, `from_pandapower_json` and `from_simbench_csv`.
`grid.four_wire(10.0)` turns such a three-wire grid's low-voltage part into four-wire TN-C-S, so
single-phase loads raise the neutral as they do in the street; `solution.u_neutral_pu(node, "a")` and
`solution.loading(line, "to", "n")` read a customer's voltage and a cable's neutral.

## What it does

| | |
|---|---|
| [Power flow](https://hupe1980.github.io/gridflow/docs/methods/) | fixed point with Anderson acceleration and Newton-Raphson, chosen automatically; symmetric or unbalanced |
| [Grid model](https://hupe1980.github.io/gridflow/docs/model/) | explicit neutral and earthing, four-wire build of any low-voltage grid, transformers of every vector group with taps and phase shifts, ZIP loads |
| [Inverter and voltage control](https://hupe1980.github.io/gridflow/docs/model/#grid-code-control) | cos φ(P), Q(U) and P(U), including the VDE-AR-N 4105:2026-03 static Q(U) curve and optional active-power priority (`watt_priority`); PV nodes with reactive limits |
| [Tap regulation](https://hupe1980.github.io/gridflow/docs/regulation/) | on-load tap changers with line-drop compensation and cascades |
| [Batches](https://hupe1980.github.io/gridflow/docs/batches/) | a year of profiles, switching states or cable types, all at once or in bounded chunks |
| [Simulation over time](https://hupe1980.github.io/gridflow/docs/simulation/) | your own control between steps; tap delays, batteries, transformer ageing after IEC 60076-7 |
| [State estimation](https://hupe1980.github.io/gridflow/docs/estimation/) | weighted least squares from smart-meter and feeder measurements, with bad-data detection |
| [Short circuit](https://hupe1980.github.io/gridflow/docs/short-circuit/) | IEC 60909 currents at every node for every fault type, with inverters and machines |
| [Hosting capacity](https://hupe1980.github.io/gridflow/docs/hosting-capacity/) | the largest PV system, heat pump or charging point per node |
| [Operating envelopes](https://hupe1980.github.io/gridflow/docs/envelopes/) | import and export limits of flexible connections per forecast step |
| [Contingencies](https://hupe1980.github.io/gridflow/docs/contingencies/) | N-1: every line and transformer out of service in turn |
| [Sensitivities](https://hupe1980.github.io/gridflow/docs/sensitivities/) | voltage and loading per watt, var and tap position |
| [pandapower](https://hupe1980.github.io/gridflow/docs/pandapower/) | drop-in `runpp`, `run_timeseries` and `calc_sc` |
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

## Verification

The [verification guide](https://hupe1980.github.io/gridflow/docs/verification/)
covers comparisons with Power Grid Model, pandapower and OpenDSS, numerical
tolerances and reproducible benchmarks. The Rust core forbids unsafe code.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
