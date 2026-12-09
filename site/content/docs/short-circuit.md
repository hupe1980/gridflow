+++
title = "Short circuit"
description = "Short-circuit currents after IEC 60909 for distribution grids: maximum and minimum, every fault type at every node, four-wire phase-to-neutral faults, peak and thermal currents, in Rust and Python."
weight = 47
+++

A **short-circuit calculation** finds the currents that flow when conductors are shorted
together or to earth. Planners need the largest currents to rate switchgear and cables, and
the smallest to check that every fault trips its protection. gridflow computes both after
the equivalent voltage source method of IEC 60909-0:2016:
- at every node, for every fault type;
- on three- and four-wire grids;
- with the grid that the power flow uses.

## Every node

```rust
use gridflow::{FaultCase, ShortCircuitOptions};

let max = grid.short_circuit(&ShortCircuitOptions::default())?;
let min = grid.short_circuit(&ShortCircuitOptions { case: FaultCase::Min, temperature_c: 80.0, ..Default::default() })?;
for r in 0..min.len() {
    println!("{} {} {}: {:.0} A", min.node[r], min.kind[r].as_str(), min.terminals[r], min.ik[r]);
}
```

```python
table = grid.short_circuit(case="min", temperature_c=80.0)
table.to_pandas()  # node, kind, terminals, ik, ip, ith
```

| Fault type | Conductors | |
|---|---|---|
| `three_phase` | `abc` | |
| `two_phase` | `bc`, `ac`, `ab` | |
| `two_phase_earth` | `bc`, `ac`, `ab` | to earth |
| `phase_earth` | `a`, `b`, `c` | to earth |
| `phase_neutral` | `an`, `bn`, `cn` | nodes with a neutral |

Each row is one node and fault type, at the worst of its phase choices. For maximum
currents that is the largest faulted phase current, and for minimum currents the smallest.
`terminals` names the conductors of the reported choice. Phases differ on untransposed
lines and with single-phase earthing.

| Column | Unit | |
|---|---|---|
| `ik` | A | initial symmetrical short-circuit current `I_k''` |
| `ip` | A | peak short-circuit current `i_p` |
| `ith` | A | thermal equivalent short-circuit current `I_th` over `duration_s` |

## Options

| Option | Default | |
|---|---|---|
| `case` | `max` | `max` or `min` |
| `kinds` | all | fault types to calculate |
| `nodes` | all energized | faulted nodes |
| `voltage_factor` | the standard's table | `c` for every node and feeder |
| `transformer_correction` | on | `K_T` on transformers, maximum currents only |
| `temperature_c` | 20 | conductor temperature for minimum currents, °C |
| `duration_s` | 1 | fault duration for `I_th`, s |
| `fault_r_ohm`, `fault_x_ohm` | 0 | fault impedance, Ω |
| `threads` | all cores | results do not depend on it |

The voltage factor `c` comes from the faulted node's nominal voltage:

| Nominal voltage | `c_max` | `c_min` |
|---|---|---|
| up to 1 kV | 1.10 | 0.95 |
| above 1 kV | 1.10 | 1.00 |

A low-voltage system with a +6 % tolerance passes `voltage_factor = 1.05` for maximum currents.

The fault impedance lies where the textbook fault models put it:
- in a two-conductor fault, between the two conductors;
- in an earth fault, from the joined conductors to earth;
- in a three-phase fault, from each phase to the star point.

## One fault in detail

`Grid::fault` solves one fault and returns the whole grid during it: the node voltages and
the currents of every branch and conductor, in the same tables as a power flow.

```rust
use gridflow::{Fault, FaultKind, Terminal};

let f = grid.fault(&Fault::new(3, FaultKind::PhaseNeutral), &ShortCircuitOptions::default())?;
let f = grid.fault(&Fault::between(3, &[Terminal::C, Terminal::N], false), &ShortCircuitOptions::default())?;
println!("{:.0} A", f.ik());
let branches = f.solution().branches();
```

```python
f = grid.fault(3, "phase_neutral", terminals="cn")
f.currents        # {"c": complex, "n": complex}, A
f.solution.branches
```

## The model

The method follows IEC 60909-0:
- An equivalent voltage source `c·U_n/√3` acts at the fault location.
- Every source is a feeder impedance `Z_Q = c·U_n²/S''_kQ` behind it, with the source's R/X
  and zero-sequence ratio. A fault at a source's node draws exactly `sk_va`.
- Loads, generators, shunts, line capacitances and magnetising branches are left out.
- For maximum currents, transformers carry `K_T = 0.95·c_max/(1 + 0.6·x_T)`.
- For minimum currents, line resistances are taken at `temperature_c`:
  `R = [1 + 0.004·(θ − 20 °C)]·R₂₀`.

The fault is solved in the phase frame, conductor by conductor, as for the power flow. A
four-wire feeder's phase-to-neutral current flows back through the neutral and its earthing,
which sequence networks cannot represent. The [methods](@/docs/methods.md#short-circuit)
page has the equations.

Not modelled:
- Current contributions of inverters (full-converter units). Maximum currents near
  inverter-based plants are underestimated by up to the plants' rated currents.
- Generator and motor contributions. Their impedance belongs in the source's `sk_va`.
- Decaying (`I_b`, `I_k`) and asymmetrical breaking currents.

A node that is not energized gets no rows, and `Grid::fault` there is an error that names
the node. In an isolated network, fed only through `d` or `y` windings, an earth fault
finds no return path, so its current is near zero. Capacitive earth-fault currents and
Petersen coils are not modelled.

## Power Grid Model

Power Grid Model's `fault` components are read and ignored: gridflow calculates every node
and fault type in one call. A Power Grid Model fault maps onto gridflow's options as
follows:

| Power Grid Model | gridflow |
|---|---|
| `fault_type` `three_phase`, `two_phase`, `two_phase_to_ground`, `single_phase_to_ground` | `three_phase`, `two_phase`, `two_phase_earth`, `phase_earth` |
| `fault_phase` (`a`, `bc`, …) | `terminals` of `Grid::fault`; the table reports the worst |
| `fault_object` | `nodes` |
| `r_f`, `x_f` | `fault_r_ohm`, `fault_x_ohm` |
| `short_circuit_voltage_scaling` | `case` |

On grids without shunts, line capacitance or off-nominal transformer ratios, with
`transformer_correction` off, both tools give the same currents (see
[verification](@/docs/verification.md)). Power Grid Model places the equivalent source at
the sources rather than at the fault and keeps shunts, and it has no `K_T`.
