+++
title = "MATPOWER cases"
description = "Open MATPOWER case files (.m) in Rust, Python or from the command line, solved with MATPOWER's own branch model."
weight = 58

[extra]
head_title = "MATPOWER case files in Rust and Python"
+++

A [MATPOWER](https://matpower.org/) case file, the `.m` file that defines `mpc.baseMVA`,
`mpc.bus`, `mpc.gen` and `mpc.branch`, loads without MATPOWER, Octave or pandapower:

```python
import gridflow

grid = gridflow.load("case118.m")          # detected from the content
solution = grid.solve()
solution.u_pu(69)                            # node ids are bus numbers
grid.id("branch", "7"), grid.id("gen", "2")  # rows from 1, as MATPOWER counts them
```

```rust
let grid = gridflow::Grid::from_matpower(&std::fs::read_to_string("case118.m")?)?;
```

```sh
gridflow solve case118.m --table nodes
```

On MATPOWER's own cases, case4gs to case2869pegase, every bus voltage equals the solution of
MATPOWER's equations within 3e-13 pu (see [verification](@/docs/verification.md#against-matpower)).

## What is read

The columns are those of the MATPOWER User's Manual (version 8.0, Appendix B). Versions 1 and 2
share them. Cost data, OPF limits, areas and other fields are ignored; `bus_name`, if present,
names the nodes.

| MATPOWER | gridflow |
|---|---|
| bus | a node at `BASE_KV`; out of service when its type is 4 |
| `PD`, `QD` | a constant-power load at the bus |
| `GS`, `BS` | a shunt (MW and Mvar at 1 pu) |
| first generator in service at the reference bus | the source, at `VG` and the bus's `VA`, holding the voltage exactly |
| other generator at the reference bus | an injection of `PG` |
| generator at a PV bus | a generator holding `VG`; `QMIN` and `QMAX` are its limits when `enforce_q_lims` is set (MATPOWER's `ENFORCE_Q_LIMS`) |
| generator at a PQ bus | an injection of `PG` and `QG` |
| branch with `TAP` 0, `SHIFT` 0, equal base voltages | a line: series `R + jX`, charging `B` |
| any other branch | a transformer of ratio `TAP·e^{j·SHIFT}` at the from bus, its impedance on the to side, and its charging as shunts of `B/2` at the to bus and `B/(2·TAP²)` at the from bus |
| `RATE_A` | the rating of lines (as a current at the base voltage) and transformers |

The branch admittances are those of MATPOWER's model (Manual §3.2), so the voltages are
MATPOWER's.

## What is assumed or refused

Every value filled in is listed in `grid.assumptions`:
- a `BASE_KV` of 0, which MATPOWER allows, is taken as 1 kV; per-unit results do not depend on it;
- a negative line charging, a network equivalent, becomes shunts of `B/2` at both ends, so that
  branch's flows leave it out.

Refused, every one listed with its table and row: rows with too few columns, values that are not
finite, buses numbered twice, generators and branches at buses the case does not have, a reference
bus without a generator in service, and negative resistances or transformer reactances (network
equivalents such as those in case145 and case9241pegase). A line may have a negative reactance.

## Files

MATPOWER's case files are not under MATPOWER's BSD license: they are not bundled with gridflow.
Get them from the [MATPOWER repository](https://github.com/MATPOWER/matpower/tree/master/data).
