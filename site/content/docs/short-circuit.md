+++
title = "Short circuit"
description = "IEC 60909 short-circuit currents at every node: maximum and minimum, every fault type, peak and thermal currents, fed by inverters, generators and motors."
weight = 46

[extra]
head_title = "IEC 60909 short-circuit calculation"
+++

A **short-circuit calculation** finds the currents that flow when conductors are shorted
together or to earth. Planners need the largest currents to rate switchgear and cables, and
the smallest to check that every fault trips its protection. gridflow computes both after
the equivalent voltage source method of IEC 60909-0:2016:
- at every node, for every fault type;
- with the contributions of inverters, generators and motors;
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
table.to_pandas()  # node, kind, terminals, ik, ip, ith, rk, xk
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
| `rk`, `xk` | Ω | the impedance that limits `ik`, fault impedance included, converters left out |

On a transposed grid `rk + j·xk` is `Z_1` for a three-phase or two-phase fault and
`(2·Z_1 + Z_0)/3` for a phase-to-earth one; for a phase-to-neutral fault it is the loop
impedance that protection is checked against. Three-phase and two-phase faults alone need no
zero-sequence line data.

## Inverters, generators and motors

A load or generator with `short_circuit` data and its rated power `sn_va` feeds the fault:

```json
{"id": 50, "node": 7, "p_w": 8000, "sn_va": 10000, "short_circuit": {"type": "converter", "k": 1.2}}
{"id": 51, "node": 3, "p_w": 400000, "sn_va": 500000, "short_circuit": {"type": "synchronous", "xdss_pu": 0.15, "rx": 0.07, "cos_phi": 0.8}}
{"id": 52, "node": 3, "p_w": 90000, "sn_va": 110000, "short_circuit": {"type": "asynchronous", "lrc_pu": 6, "rx": 0.42}}
```

| `type` | Field | Default | |
|---|---|---|---|
| `converter` | `k` | required | short-circuit current over rated current |
| `synchronous` | `xdss_pu` | required | subtransient reactance `x_d''` on the machine's rating |
| | `rx` | 0 | R/X of the subtransient impedance |
| | `cos_phi` | required | rated power factor |
| `asynchronous` | `lrc_pu` | required | locked-rotor current over rated current |
| | `rx` | required | R/X at locked rotor (0.42 for low-voltage motors with their cables) |
| both machines | `u_rated_v` | the node's | the machine's rated voltage |

| | Maximum currents | Minimum currents |
|---|---|---|
| converter (PV, battery, wallbox) | a current `k·I_r` | left out |
| synchronous machine | `K_G·(R_G + j·X_d'')` | `R_G + j·X_d''` |
| asynchronous machine | its locked-rotor impedance | left out |

The angle of a converter's fault current depends on its control, which the data do not say.
gridflow adds the magnitudes of all contributions, so a maximum current is never below what
any angles would give. A unit that is off, or has no `short_circuit` data, feeds nothing. Data
without `sn_va`, values out of range and a machine on fewer than three phases are refused.
A power flow ignores the data.

In Rust: `Load::feeding_faults(sn, ShortCircuitModel::Converter { k: 1.2 })`.

## Options

| Option | Default | |
|---|---|---|
| `case` | `max` | `max` or `min` |
| `kinds` | all | fault types to calculate |
| `nodes` | all energized | faulted nodes |
| `voltage_factor` | the standard's table | `c` for every node and feeder |
| `lv_tolerance_percent` | 10 | voltage tolerance up to 1 kV, 10 or 6: sets `c` there |
| `transformer_correction` | on | `K_T` on transformers, maximum currents only |
| `temperature_c` | 20 | conductor temperature for minimum currents, °C |
| `duration_s` | 1 | fault duration for `I_th`, s |
| `fault_r_ohm`, `fault_x_ohm` | 0 | fault impedance, Ω |
| `threads` | all cores | results do not depend on it |

The voltage factor `c` comes from the faulted node's nominal voltage:

| Nominal voltage | `c_max` | `c_min` |
|---|---|---|
| up to 1 kV, tolerance ±10 % | 1.10 | 0.90 |
| up to 1 kV, tolerance ±6 % | 1.05 | 0.95 |
| above 1 kV | 1.10 | 1.00 |

The fault impedance lies where the textbook fault models put it:
- in a two-conductor fault, between the two conductors;
- in an earth fault, from the joined conductors to earth;
- in a three-phase fault, from each phase to the star point.

## One fault in detail

`Grid::fault` solves one fault and returns the whole grid during it: the node voltages and
the currents of every branch and conductor, in the same tables as a power flow. The
appliance table holds the sources and every unit that feeds the fault, converters at the
angles that give the reported current, so the currents balance at every node.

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
f.zk              # the impedance that limits f.ik, Ω
```

## The model

The method follows IEC 60909-0:
- An equivalent voltage source `c·U_n/√3` acts at the fault location.
- Every source is a feeder impedance `Z_Q = c·U_n²/S''_kQ` behind it, with the source's R/X
  and zero-sequence ratio. A fault at a source's node draws exactly `sk_va`.
- Units with short-circuit data act as [above](#inverters-generators-and-motors); every other
  load and generator, shunts, line capacitances and magnetising branches are left out.
- For maximum currents, transformers carry `K_T = 0.95·c_max/(1 + 0.6·x_T)`.
- For minimum currents, line resistances are taken at `temperature_c`:
  `R = [1 + 0.004·(θ − 20 °C)]·R₂₀`.

The fault is solved in the phase frame, conductor by conductor, as for the power flow. A
four-wire feeder's phase-to-neutral current flows back through the neutral and its earthing,
which sequence networks cannot represent. The [methods](@/docs/methods.md#short-circuit)
page has the equations.

Not modelled:
- Negative-sequence current of converters: a converter feeds the positive sequence only.
- Doubly fed asynchronous generators, and the common correction factor `K_S` of a generator
  with its unit transformer: the two get `K_G` and `K_T` on their own.
- The decay of the current near generators: `I_th` takes the initial current throughout,
  which is on the safe side.
- Decaying (`I_b`, `I_k`) and asymmetrical breaking currents.

A node that is not energized gets no rows, and `Grid::fault` there is an error that names
the node. In an isolated network, fed only through `d`, `y` or `z` windings, an earth fault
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
| `short_circuit_voltage_scaling` | `case`, with `lv_tolerance_percent=6` for minimum currents (`c_min` 0.95) |

On grids without shunts, line capacitance or off-nominal transformer ratios, with
`transformer_correction` off, both tools give the same currents (see
[verification](@/docs/verification.md)). Power Grid Model places the equivalent source at
the sources rather than at the fault and keeps shunts, and it has no `K_T`. Its loads and
generators do not feed a fault.
