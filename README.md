# gridflow

**Power flow for distribution grids in pure Rust: symmetric and three-phase unbalanced,
radial and meshed, from medium to low voltage.**

[![CI](https://github.com/hupe1980/gridflow/actions/workflows/ci.yml/badge.svg)](https://github.com/hupe1980/gridflow/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![unsafe](https://img.shields.io/badge/unsafe-forbidden-success)](https://github.com/hupe1980/gridflow/blob/main/src/lib.rs)

**[Documentation](https://hupe1980.github.io/gridflow/) · [API reference](https://docs.rs/gridflow)**

> 🚧 **Reserved.** Version 0.0.1 holds the name and the project setup; it has no API yet.

## What it will do

| | In the first release |
|---|---|
| Power flow | Newton-Raphson and a method for radial grids, symmetric and three-phase unbalanced (four-wire low voltage included) |
| Grid model | nodes, lines, cables, transformers, loads, generators and sources, with typed units; radial and weakly meshed |
| Input | its own JSON and the Power Grid Model input format, so existing grids load unchanged |
| Results | voltages, currents, loading per branch and losses, each with the iteration that reached it |
| Checked against | Power Grid Model and other open power-flow tools on the same grids, in CI |

Pure Rust, no C or C++ toolchain, MIT OR Apache-2.0 throughout, including the linear
algebra.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
