+++
title = "CGMES models"
description = "Read CGMES 2.4.15 and 3.0 models (CIM/XML) in Rust, Python and on the command line, also equipment-only ones, with every assumption listed."
weight = 59

[extra]
head_title = "CGMES (CIM) models in Rust and Python"
+++

A model in the Common Grid Model Exchange Standard, the CIM/XML profile set of IEC 61970-600
that ENTSO-E and many network operators exchange, loads without PowSyBl or any other tool.
CGMES 2.4.15 and 3.0 are read; the version is detected from the documents.

```python
import gridflow

grid = gridflow.load("MiniGrid/")           # a folder of .xml or .zip files, a .zip, or one .xml
solution = grid.solve()
node = grid.id("TopologicalNode", "8f0b6e…")  # nodes and elements by mRID
grid.assumptions                             # what was chosen where the model leaves it open
```

```rust
let eq = std::fs::read_to_string("model_EQ.xml")?;
let ssh = std::fs::read_to_string("model_SSH.xml")?;
let tp = std::fs::read_to_string("model_TP.xml")?;
let grid = gridflow::Grid::from_cgmes(&[&eq, &ssh, &tp])?;
```

```sh
gridflow solve MiniGrid/ --table nodes
```

In Rust, CGMES reading is the feature `cim`: `cargo add gridflow --features cim`. It is off by
default, so other builds carry no XML parser. The Python package and the command line include
it.

Give every document of the model together: equipment (EQ), steady-state hypothesis (SSH),
topology (TP) for a bus-branch model and, for CGMES 2.4.15, the boundary set (EQ_BD, TP_BD).
State variables (SV), diagrams and geography are not needed and are ignored. Python reads zip
archives, also zips of zips one level deep, and inflates at most the input limit (256 MiB)
whatever the archive claims.

On the ENTSO-E conformity models, the voltages agree with the published results within their
precision: see [verification](@/docs/verification.md#against-cgmes-conformity-models).

## Equipment only

Operators often publish the equipment profile first (the GB distribution operators'
CIM-based Long Term Development Statements, for example). When no document header names a
steady-state hypothesis, the model loads with its operating values filled, each listed in
`grid.assumptions` under its rule:

| Rule | What is filled |
|---|---|
| `switch_normal` | a switch in its `normalOpen` position |
| `tap_step` | a tap changer at its `normalStep` |
| `shunt_sections` | a shunt at its `normalSections` |
| `no_injection` | loads, machines and injections at zero power |
| `control_off` | a unit's voltage control off, as there is no target |
| `slack` | per island, the first external network injection, else equivalent injection, synchronous machine or power electronics connection, of largest rating, at the nominal voltage |
| `equipment_only` | once for the model: terminals connected, equipment in service unless `normallyInService` says otherwise |

The grid solves at no load; give the operating points as profiles, from measurements or a
planning case:

```python
grid = gridflow.load("published_EQ.xml")
load = grid.id("EnergyConsumer", "4f2a…")
result = grid.solve_batch({"loads": {"id": [load], "p_w": [[180e3], [240e3]]}})
```

A model whose headers name a steady-state hypothesis is read as above: an element it leaves
without its power is refused, not filled. A bus-branch model has its nodes in the topology
profile, so give its TP with the EQ.

## What is read

Nodes are connectivity nodes where a terminal names one (node-breaker), otherwise
topological nodes (bus-branch); a model may mix both, as an assembled model of a node-breaker
and a bus-branch area does. Each node is at the nominal voltage of its voltage level's base
voltage (a node in a bay, of the bay's voltage level), and a line may join two nodes of one voltage class (380 and 400 kV, 220 and 225 kV):
it is continuous in volts. Elements are named by mRID in a table named after their CIM class:
`grid.id("PowerTransformer", mrid)`.

| CIM | gridflow |
|---|---|
| `ACLineSegment`, `SeriesCompensator`, symmetric `EquivalentBranch` | a pi branch: `r + jx`, charging `gch + j·bch` split at both ends; zero impedance joins the two nodes |
| `Switch` and its subclasses (breakers, disconnectors, fuses, jumpers…) | a link, closed or open as the SSH `open` says (else `normalOpen`, an assumption) |
| `PowerTransformer` with two ends | the CGMES equivalent circuit (below) |
| `PowerTransformer` with three ends | a star of the three ends' impedances at the high-voltage rating |
| `EnergyConsumer`, `AsynchronousMachine` | a load of the SSH `p` and `q`, with its `LoadResponseCharacteristic`: constant power, current and impedance shares, or exponents 0, 1 and 2, split into one load per share |
| `SynchronousMachine`, `ExternalNetworkInjection`, `EquivalentInjection`, `PowerElectronicsConnection`, `StaticVarCompensator` | holding the voltage of its `RegulatingControl`'s terminal, at its own node or another, when control is enabled; within its reactive limits when `enforce_q_lims` is set; otherwise an injection of the SSH `p` and `q` |
| `LinearShuntCompensator`, `NonlinearShuntCompensator`, `EquivalentShunt` | a shunt of the admittance of its SSH `sections` |
| `Equipment.inService` (3.0), `Terminal.connected` | out of service, or an open end |

**Transformers.** Each end has an ideal ratio at its terminal: its rated voltage `ratedU`
times the ratio of its tap changer at the SSH `step`, and the phase displacement of its
`phaseAngleClock` (IEC 60076-1). The series impedance is that of both ends referred to end 1's
rated voltage; the magnetizing admittance is split half to each side, each behind its side's
ratio (CGMES 2.5 technical specification, IEC 61970-600-1 Ed. 2, MSPEC12). Ratio tap changers
change the ratio by `stepVoltageIncrement` per step from `ratedU`, which CGMES requires to equal
`neutralU` (MSPEC2; a model where they differ gets an assumption), or by their table, whose
`r`, `x`, `g` and `b` corrections apply in percent. Phase tap changers follow Annex D of that
specification:

| Class | Angle `α` and ratio at `n` steps from neutral | Reactance between `xMin` and `xMax` |
|---|---|---|
| `PhaseTapChangerLinear` | `n·stepPhaseShiftIncrement` | `sin²(α/2)` (D.4.3) |
| `PhaseTapChangerSymmetrical` | `2·atan(n·u/2)`, ratio 1 (D.4.2) | `sin²(α/2)` (D.4.3) |
| `PhaseTapChangerAsymmetrical` | `atan(n·u·sin θ / (1 + n·u·cos θ))`, ratio `|1 + n·u·e^{jθ}|` (D.6.2) | D.6.3 |
| `PhaseTapChangerTabular` | the table's angle and ratio | the table's corrections |

**Voltage regulation.** A unit holds the voltage of the node of its `RegulatingControl`'s
terminal at `targetValue`, its own node or another one (the high-voltage busbar of a power
station). Its reactive limits are its `InitialReactiveCapabilityCurve` at its active power,
interpolated between the curve's points and held at its ends, else `minQ` and `maxQ` (IEC
61970-301); a static var compensator's are its `capacitiveRating` and `inductiveRating` at
nominal voltage. A static var compensator with a `slope` (kV/Mvar) holds `targetValue − slope·Q`
for the reactive power `Q` it feeds in (Kundur 1994, §11.2.2).

**Slack.** Each energized island has one slack: the regulating unit of lowest positive
`referencePriority`, else the unit at the island's angle reference node (`TopologicalIsland`),
else the regulating unit of largest rating, which is an assumption. An island without a
regulating unit takes its unit of highest reference priority, holding the target of its
control or the nominal voltage, also an assumption.

## What is assumed or refused

Every value chosen is listed in `grid.assumptions`, with class and mRID: the slack where the
model names none, a slack that regulates another node (it holds the target at its own), a tap
changer or shunt whose control is enabled (it stays at its SSH step: gridflow does not run
CGMES controllers), a ratio tap changer whose `neutralU` differs from its end's `ratedU`, a
vector group taken from the windings' connection, and the zero-sequence impedance of
transformers (CGMES carries none in these profiles; only unbalanced faults depend on it).

Refused, every element listed in one error with its class, name and mRID, and what to change:

- two units at different nodes regulating one node, and a unit regulating a node outside its
  island;
- DC equipment and converters, `EnergySource`, `Clamp`, `Ground` and other classes gridflow
  cannot represent while in service;
- a two-winding transformer of negative series reactance (a network equivalent, or one arm
  of a three-winding transformer exported as three two-winding ones), and a line between nodes
  more than 10 % apart in nominal voltage;
- a terminal at a node no document defines (a missing boundary set), a node without a base
  voltage, missing or non-finite values.

## Files

The ENTSO-E conformity models are not under a licence that allows redistribution and are not
bundled with gridflow; ENTSO-E publishes them with the CGMES conformity assessment scheme.
