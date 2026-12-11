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

Use it for low-voltage planning, hosting capacity for solar, heat pumps and electric
vehicles, regulated distribution transformers, time series over a year of load profiles,
neutral-current and unbalance studies, estimating the state of low-voltage grids from
smart meters, short-circuit currents for protection settings and switchgear ratings,
dynamic operating envelopes for flexible exports and § 14a controllable consumers, N-1
security and switching studies, batteries and transformer ageing under your own control,
and voltage and loading sensitivities for connection checks.

## What it does

| | |
|---|---|
| Power flow | fixed point with Anderson acceleration and Newton-Raphson, chosen and combined automatically; symmetric or asymmetric |
| Conductors | every node a set of terminals a, b, c, n: explicit neutral, earthing per terminal, neutral voltage rise as a result |
| Elements | sequence and matrix lines, links, transformers of every vector group, zigzag included, with taps and phase shifts of any angle, sources, loads and generators (wye, delta, single-phase, ZIP), shunts |
| Inverter control | fixed cos φ, cos φ(P), Q(U) and P(U) after EN 50549-1 and VDE-AR-N 4105, solved exactly in every solve and batch |
| Voltage control | generators that hold a voltage within reactive limits (PV nodes), the limits solved with the power flow; several at one node share; a set point per scenario in a batch |
| Tap regulation | on-load tap changers holding a busbar or load-centre voltage in a band (line-drop compensation, cascades); any, lowest or highest position in the band; per scenario in a batch |
| State estimation | weighted least squares from voltage, power and current measurements, pseudo-measurements for unmetered loads, normalized residuals for bad data; symmetric or asymmetric, one snapshot or a time series |
| Short circuit | IEC 60909 maximum and minimum `I_k''`, `i_p` and `I_th` at every node for every fault type, phase-to-neutral on four-wire feeders included, with the contributions of inverters, generators and motors; one fault in detail with the whole grid's currents |
| Hosting capacity | per node the largest generation or load within the voltage band, the voltage rise of VDE-AR-N 4105 and 4110 and the loading, three- or single-phase, each node alone or a whole feeder at once, exact to a tolerance; every node of a 1000-node feeder in 0.11 s |
| Operating envelopes | per forecast step the import and export power every flexible connection can use at once, within the voltage band and loading, from exact unbalanced power flows; a year of hourly steps of a 1000-node feeder in 3.3 s |
| Contingencies | N-1: every line and transformer out of service in turn, each an exact power flow on its own topology; lowest and highest voltage, highest loading, nodes and load lost, violated limits per outage; every line of a 1000-node feeder in 56 ms on 14 cores, level with Power Grid Model |
| Sensitivities | how every phase voltage and branch loading responds to a watt or var at each node, on any phase, and to each tap position, from one factorization of the power-flow Jacobian; every node of a 1000-node feeder in 15 ms |
| Batches | load, generation, source-voltage and switching profiles, each switching state on its own topology; 8760 scenarios of a 1000-node feeder in 0.73 s on one core and 0.12 s on 14, 2–3× faster than Power Grid Model |
| Simulation over time | your own control between steps that remember: tap changer delays, battery state of charge, transformer hot-spot temperature and ageing after IEC 60076-7 |
| Input | its own JSON with units in every field name; the Power Grid Model format, sensors included, so existing grids load unchanged; pandapower and SimBench networks from Python, generators and DC lines included, with a drop-in `runpp`, `run_timeseries` and `calc_sc` that write pandapower's result tables; a SimBench quarter-hour year in 0.67 s against 3 min for pandapower |
| Results | tables of voltages, branch flows and loading, conductor currents, appliance powers in total and per phase, curtailed power, tap positions, and losses |
| Command line | `gridflow solve`, `estimate`, `short-circuit`, `hosting-capacity`, `envelopes`, `contingencies`, `sensitivities` and `check` on a grid file, batches included; an aligned table, CSV or JSON |
| Errors | every validation problem of a grid at once, each naming the element, the field and the fix; a solve converges or says why not |
| Checked against | Power Grid Model (twenty-three grids, switching, voltage control, state estimation, tap regulation, short circuit, hosting capacity, envelopes, sensitivities), pandapower (its bundled and the SimBench networks, time series, short circuits, every result column) and OpenDSS (four-wire feeders, inverter control, phase shifters, tap changer delays, batteries), in the test suite |

Pure Rust, `unsafe` forbidden, no C or C++ toolchain, builds for WebAssembly, MIT OR
Apache-2.0 throughout, including the linear algebra.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
