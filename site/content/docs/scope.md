+++
title = "Scope"
description = "What gridflow computes, which grid elements it models, and which studies it does not cover."
weight = 120

[extra]
head_title = "What gridflow covers"
+++

gridflow computes steady-state power flow, state estimation, short-circuit currents,
hosting capacity, operating envelopes, contingencies and sensitivities of medium- and
low-voltage grids, and simulates them over time.

## Covered

| Part | Scope |
|---|---|
| Power flow | fixed point with Anderson acceleration, Newton-Raphson (current injection), automatic fallback; symmetric and asymmetric, automatic choice |
| Conductors | three- and four-wire nodes, explicit neutral, solid and impedance earthing per terminal, floating-conductor check; any three-wire low-voltage grid built four-wire (TN-C-S) with four-core cables from their positive sequence by Carson's equations |
| Elements | sequence and matrix lines, links, two-winding transformers (every vector group, zigzag included, taps, phase shifts of any angle), sources, loads and generators (wye, delta, single-phase, ZIP), shunts |
| Generator control | fixed cos φ, cos φ(P), Q(U) and P(U), including the VDE-AR-N 4105:2026-03 static Q(U) curve; a held voltage within reactive limits (PV nodes), at its own or a remote node of its island and with a slope, shared between generators at one node; in every solve and batch |
| Tap regulation | on-load tap changers keeping a voltage in a band, line-drop compensation, cascaded regulators; any, lowest or highest position in the band; every solve and batch |
| State estimation | weighted least squares from voltage (phase to neutral or line to line), power and current-magnitude measurements with pseudo-measurements for unmetered loads; symmetric and asymmetric; in-phase taps of two-winding transformers as unknowns, from a snapshot or once from a whole series; missing readings; held-out meters with their voltage error (mean, RMS, largest); observability; normalized residuals and the χ² test for bad data; single snapshots and time series |
| Short circuit | IEC 60909 equivalent voltage source: maximum and minimum `I_k''`, `i_p` (method C) and `I_th` at every node for three-phase, two-phase, two-phase-to-earth, phase-to-earth and phase-to-neutral faults, worst phase; contributions of converters, synchronous and asynchronous machines; the limiting impedance; one fault in detail with the whole grid's currents |
| Hosting capacity | per node the largest added generation or load, three- or single-phase at any power factor, within a phase-to-neutral voltage band, a voltage change against the base case and branch loading; binding limit, element and phase; bracket width subject to a 1 W floor; each node alone or every node at once (uniform penetration of a feeder) |
| Operating envelopes | per forecast step the import and export power every connection can use at once (equal allocation) within the voltage band and branch loading; binding limit, element and phase, zero on a disconnected selection; bracket width subject to a 1 W floor |
| Contingencies | N-1: every line and transformer (or chosen branches, links included) out of service in turn, each an exact power flow on its own topology; lowest and highest phase voltage, highest loading, nodes and load lost, violated limits; non-converged outages reported, not failed |
| Sensitivities | derivatives of every phase-to-neutral voltage and branch loading with respect to active and reactive power at every node (spread over the phases, on one or on each) and to every tap position, at the solved operating point, controls included |
| Distances | the shortest way along closed lines from the nearest source or a node |
| Batches | load, generation, voltage set-point, source-voltage, branch-status and line-parameter profiles, each switching state on its own topology; lockstep blocks over all cores, eager or in owned chunks with global offsets and supply masks; voltages, branch flows and loading, appliance powers and losses of every scenario; bitwise identical for any thread count and on every platform |
| Simulation over time | steps that depend on each other, with the caller's control in between: tap changers with definite-time delays, batteries (state of charge, efficiencies, power limits), top-oil and hot-spot temperature and ageing of oil-immersed transformers after IEC 60076-7 |
| Input | gridflow JSON (read and write), Power Grid Model input (sensors included) and batch updates, pandapower networks from their JSON files, SimBench grids from their CSV tables, MATPOWER case files and CGMES 2.4.15 and 3.0 models (CIM/XML, also equipment only), in Rust and Python, with a Python drop-in `runpp`, `run_timeseries` and `calc_sc` |
| Result check | Kirchhoff's current law per supplied island on every solution, and on voltages computed by another tool for the same grid (`check`), with every result table recomputed from them |
| Results | voltages per conductor, branch flows, currents and loading, conductor currents, appliance powers in total and per phase connection, curtailed power and limited controls, tap positions, losses, convergence history |
| Python | NumPy tables, pandas and polars export, batches from arrays |
| Command line | `gridflow` command for every calculation on a grid file, batches included; aligned table, CSV or JSON |
| Verification | Power Grid Model, pandapower (public feeders, its bundled and the SimBench networks, time series, every result column), OpenDSS (four-wire feeders, inverter control, phase shifters, tap changer delays, batteries), MATPOWER's cases and the ENTSO-E CGMES conformity models on the same grids; a recorded week of a real feeder |

## Not covered

- Distributed slack, and reactive limits that follow a capability curve during the solve (a
  CGMES curve is read at the unit's scheduled power).
- Automatic control of phase-shifting transformers, and a short-circuit voltage that varies with
  their angle (tap tables of pandapower give the one at the position).
- FACTS devices and direct-current grids.
- Single-phase step-voltage regulators, and three-winding transformers as an element of their own (pandapower's load as their star equivalent).
- In a simulation: inverse-time tap delays, time constants of inverter controls, battery
  dispatch strategies, battery ageing, dry-type transformers.
- Plant controllers.
- In short-circuit calculation: doubly fed generators, power station units, negative-sequence
  current of converters, decaying and breaking currents, capacitive earth-fault currents in isolated or resonant
  earthed networks.
- In hosting capacity and operating envelopes: unequal shares per connection (optimal
  allocation), reactive-power envelopes and limits of the unit itself.
- In contingency analysis: N-2 and higher orders, outages of sources, loads and
  generators, remedial switching.
- In state estimation: current angle measurements, phase-shifter angles, topology
  estimation, taps that move within a series, and dynamic (Kalman) estimation.
- Import of PowerFactory or PSS/E files; export to CGMES or MATPOWER. In CGMES models: HVDC,
  several units at different nodes regulating one node, and CGMES controllers (tap changers and
  shunts stay at their steady-state step).
- Optimal power flow, electromechanical and electromagnetic dynamics, and protection coordination.

The API may change between 0.x versions; the
[changelog](https://github.com/hupe1980/gridflow/blob/main/CHANGELOG.md) lists every change.
