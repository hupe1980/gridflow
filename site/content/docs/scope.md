+++
title = "Scope"
description = "What gridflow computes, which grid elements it models, and which studies it does not cover."
weight = 120
+++

gridflow computes steady-state power flow, state estimation, short-circuit currents,
hosting capacity, operating envelopes, contingencies and sensitivities of medium- and
low-voltage grids.

## Covered

| Part | Scope |
|---|---|
| Power flow | fixed point with Anderson acceleration, Newton-Raphson (current injection), automatic fallback; symmetric and asymmetric, automatic choice |
| Conductors | three- and four-wire nodes, explicit neutral, solid and impedance earthing per terminal, floating-conductor check |
| Elements | sequence and matrix lines, links, two-winding transformers (every vector group, taps), sources, loads and generators (wye, delta, single-phase, ZIP), shunts |
| Generator control | fixed cos φ, cos φ(P), Q(U) and P(U) after EN 50549-1 and VDE-AR-N 4105, in every solve and batch |
| Tap regulation | on-load tap changers keeping a voltage in a band, line-drop compensation, cascaded regulators; any, lowest or highest position in the band; every solve and batch |
| State estimation | weighted least squares from voltage, power and current-magnitude measurements with pseudo-measurements for unmetered loads; symmetric and asymmetric; normalized residuals for bad data; single snapshots and time series |
| Short circuit | IEC 60909 equivalent voltage source: maximum and minimum `I_k''`, `i_p` (method C) and `I_th` at every node for three-phase, two-phase, two-phase-to-earth, phase-to-earth and phase-to-neutral faults, worst phase; one fault in detail with the whole grid's currents |
| Hosting capacity | per node the largest added generation or load, three- or single-phase at any power factor, within a phase-to-neutral voltage band, a voltage change against the base case and branch loading; binding limit, element and phase; exact to a stated tolerance; each node alone or every node at once (uniform penetration of a feeder) |
| Operating envelopes | per forecast step the import and export power every connection can use at once (equal allocation) within the voltage band and branch loading; binding limit, element and phase; exact to a stated tolerance |
| Contingencies | N-1: every line and transformer (or chosen branches, links included) out of service in turn, each an exact power flow on its own topology; lowest and highest phase voltage, highest loading, nodes and load lost, violated limits; non-converged outages reported, not failed |
| Sensitivities | derivatives of every phase-to-neutral voltage and branch loading with respect to active and reactive power at every node, three- or single-phase, at the solved operating point, controls included |
| Batches | load, generation, source-voltage and branch-status profiles, each switching state on its own topology; lockstep blocks over all cores; voltages, branch flows and loading, appliance powers and losses of every scenario; bitwise identical for any thread count |
| Input | gridflow JSON (read and write), Power Grid Model input (sensors included) and batch updates, pandapower networks (Python) with a drop-in `runpp` |
| Results | voltages per conductor, branch flows, currents and loading, conductor currents, appliance powers in total and per phase connection, curtailed power and limited controls, tap positions, losses, convergence history |
| Python | NumPy tables, pandas and polars export, batches from arrays |
| Command line | `gridflow` command for every calculation on a grid file, batches included; aligned table, CSV or JSON |
| Verification | Power Grid Model, pandapower (public feeders, every result column) and OpenDSS (four-wire feeders, inverter control) on the same grids, in the test suite |

## Not covered

- Three-winding transformers, zigzag windings, single-phase step-voltage regulators.
- Time-domain tap changer behaviour: delays, operation counters, hunting.
- Time-delayed or dynamic control, plant controllers and reactive power limits other than
  the characteristic's.
- In short-circuit calculation: inverter (full-converter) and motor contributions,
  decaying and breaking currents, capacitive earth-fault currents in isolated or resonant
  earthed networks.
- In hosting capacity and operating envelopes: unequal shares per connection (optimal
  allocation), reactive-power envelopes and limits of the unit itself.
- In contingency analysis: N-2 and higher orders, outages of sources, loads and
  generators, remedial switching.
- In state estimation: current angle measurements, topology estimation and dynamic
  (Kalman) estimation.
- Transmission-grid studies, optimal power flow, dynamics and protection coordination.

The API may change between 0.x versions; the
[changelog](https://github.com/hupe1980/gridflow/blob/main/CHANGELOG.md) lists every change.
