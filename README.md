# gridflow

**Power flow, state estimation, short-circuit currents, hosting capacity, operating
envelopes, N-1 contingencies, sensitivities and time simulation for distribution grids in
pure Rust: symmetric and three-phase unbalanced, radial and meshed, three- and four-wire,
from high to low voltage, with Q(U) and P(U) inverter control, voltage-controlled
generators, on-load tap changers and batteries.**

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

let grid = Grid::from_json(&std::fs::read_to_string("examples/feeder.json")?)?;
let solution = grid.solve(&Options::default())?;
println!("{:.4} pu", solution.u_pu(3, Terminal::A).unwrap_or_default()); // 0.9551 pu
```

```python
import gridflow

solution = gridflow.load("examples/feeder.json").solve()
solution.nodes.to_pandas()
```

```sh
gridflow solve examples/feeder.json --table branches   # the command line, from pip install
```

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
| [Inverter and voltage control](https://hupe1980.github.io/gridflow/docs/model/#grid-code-control) | cos φ(P), Q(U) and P(U) after EN 50549-1 and VDE-AR-N 4105; PV nodes with reactive limits |
| [Tap regulation](https://hupe1980.github.io/gridflow/docs/regulation/) | on-load tap changers with line-drop compensation and cascades |
| [Batches](https://hupe1980.github.io/gridflow/docs/batches/) | a year of profiles, switching states or cable types on all cores |
| [Simulation over time](https://hupe1980.github.io/gridflow/docs/simulation/) | your own control between steps; tap delays, batteries, transformer ageing after IEC 60076-7 |
| [State estimation](https://hupe1980.github.io/gridflow/docs/estimation/) | weighted least squares from smart-meter and feeder measurements, with bad-data detection |
| [Short circuit](https://hupe1980.github.io/gridflow/docs/short-circuit/) | IEC 60909 currents at every node for every fault type, with inverters and machines |
| [Hosting capacity](https://hupe1980.github.io/gridflow/docs/hosting-capacity/) | the largest PV system, heat pump or charging point per node |
| [Operating envelopes](https://hupe1980.github.io/gridflow/docs/envelopes/) | import and export limits of flexible connections per forecast step |
| [Contingencies](https://hupe1980.github.io/gridflow/docs/contingencies/) | N-1: every line and transformer out of service in turn |
| [Sensitivities](https://hupe1980.github.io/gridflow/docs/sensitivities/) | voltage and loading per watt, var and tap position |
| [pandapower](https://hupe1980.github.io/gridflow/docs/pandapower/) | drop-in `runpp`, `run_timeseries` and `calc_sc` |
| [Command line](https://hupe1980.github.io/gridflow/docs/cli/) | every study on a grid file, as a table, CSV or JSON |

**Fast.** A year of hourly scenarios (8760 power flows) of a 1000-node feeder takes 0.57 s on one core and 0.11 s on fourteen, 4.2 and 2.5 times as fast as Power Grid Model.
[Benchmarks](https://hupe1980.github.io/gridflow/docs/verification/#performance) come with the script to
reproduce them.

**Checked.** Results are compared with Power Grid Model, pandapower and OpenDSS on the same grids
([verification](https://hupe1980.github.io/gridflow/docs/verification/)). A solve converges within its
tolerance or says why not, and every problem of a grid is reported at once with its fix.

Pure Rust, `unsafe` forbidden, no C or C++ toolchain, own linear algebra, MIT OR Apache-2.0
with permissive dependencies only. The same bits on Linux, macOS, Windows and in the browser
(WebAssembly).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
