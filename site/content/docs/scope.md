+++
title = "Scope"
description = "What gridflow computes, which grid elements it models, and which studies it does not cover."
weight = 120
+++

gridflow computes steady-state power flow of medium- and low-voltage grids.

## Covered

| Part | Scope |
|---|---|
| Power flow | fixed point with Anderson acceleration, Newton-Raphson (current injection), automatic fallback; symmetric and asymmetric, automatic choice |
| Conductors | three- and four-wire nodes, explicit neutral, solid and impedance earthing per terminal, floating-conductor check |
| Elements | sequence and matrix lines, links, two-winding transformers (every vector group, taps), sources, loads and generators (wye, delta, single-phase, ZIP), shunts |
| Generator control | fixed cos φ, cos φ(P), Q(U) and P(U) after EN 50549-1 and VDE-AR-N 4105, in every solve and batch |
| Batches | load, generation and source-voltage profiles; lockstep blocks over all cores; voltages, branch flows and loading, appliance powers and losses of every scenario; bitwise identical for any thread count |
| Input | gridflow JSON (read and write), Power Grid Model input and batch updates |
| Results | voltages per conductor, branch flows, currents and loading, conductor currents, appliance powers in total and per phase connection, curtailed power and limited controls, losses, convergence history |
| Python | NumPy tables, pandas and polars export, batches from arrays |
| Verification | Power Grid Model and OpenDSS (four-wire feeders, inverter control) on the same grids, in the test suite |

## Not covered

- Three-winding transformers, zigzag windings, voltage regulators and tap control.
- Time-delayed or dynamic control, plant controllers and reactive power limits other than
  the characteristic's.
- State estimation and short-circuit calculation.
- Transmission-grid studies, optimal power flow, dynamics and protection.

The API may change between 0.x versions; the
[changelog](https://github.com/hupe1980/gridflow/blob/main/CHANGELOG.md) lists every change.
