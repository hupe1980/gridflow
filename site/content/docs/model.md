+++
title = "Grid model"
description = "The gridflow JSON format field by field: nodes and their conductors, lines, links, transformers, sources, loads, generators, controls and shunts."
weight = 20

[extra]
head_title = "Grid model and JSON format"
+++

A grid is one JSON object with a list per element kind. Every element has an `id`, unique
across all kinds. Every field names its unit (`_v`, `_w`, `_var`, `_va`, `_ohm`, `_f`,
`_s`, `_a`, `_rad`, `_pu`); a field without a suffix is a ratio. Unknown fields are refused
by name, so a typo never passes silently. In Rust the same structure is
[`gridflow::Model`](https://docs.rs/gridflow/latest/gridflow/model/struct.Model.html).

```json
{
  "frequency_hz": 50,
  "nodes": [], "lines": [], "links": [], "transformers": [],
  "sources": [], "loads": [], "generators": [], "shunts": [], "measurements": []
}
```

All lists are optional; `frequency_hz` defaults to 50.

## Conductors and earthing

A node is a set of conductor terminals: phases `a`, `b`, `c` and the neutral `n`. A
three-wire node (`["a", "b", "c"]`, the default) refers its phases to earth. A four-wire
node (`["a", "b", "c", "n"]`) carries a neutral, which is a conductor with its own voltage
unless the node earths it. Earthing is per terminal and either solid or through an
impedance:

```json
{"id": 7, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"],
 "earthing": {"n": {"r_ohm": 10.0}}}
```

`{}` (or `{"r_ohm": 0}`) is a solid connection. Neutral voltages, neutral currents and
earth-return currents are results, not assumptions. A neutral with no path to earth or to a
source is refused when solving (`floating_conductor`): its voltage would be undefined. A
three-wire part of the grid fed only through `d`, `y` or `z` windings, or through a star-star
transformer without magnetising current from such a part (an isolated network), is referenced
to earth by a negligible capacitance at its star point, about 1e-7 of the short-circuit power,
standing in for its cables' capacitance: line-to-line values are exact and the phases sit near
1 pu to earth.

| Node field | Unit | Default | |
|---|---|---|---|
| `id` | | required | |
| `u_rated_v` | V | required | nominal line-to-line voltage; the per-unit base is `u_rated_v/√3` |
| `terminals` | | `["a","b","c"]` | conductors present |
| `earthing` | | none | terminal → `{"r_ohm", "x_ohm"}` |

## Lines and cables

A line is a pi model, given either by **sequence** values (a balanced, transposed line over
phases a, b, c, optionally with a neutral) or by full **matrices** over any conductors, neutral
included. Values are totals for the line's length.

```json
{"id": 30, "from": 2, "to": 3, "i_rated_a": 270,
 "sequence": {"r1_ohm": 0.0627, "x1_ohm": 0.0242, "c1_f": 0, "r0_ohm": 0.25, "x0_ohm": 0.097}}
```

```json
{"id": 32, "from": 3, "to": 5, "length_m": 120,
 "sequence": {"r1_ohm": 0.0248, "x1_ohm": 0.00965, "neutral": {}}}
```

```json
{"id": 31, "from": 3, "to": 4,
 "matrix": {"conductors": ["a", "b", "c", "n"],
            "r_ohm": [[0.2, 0.05, 0.05, 0.05], [0.05, 0.2, 0.05, 0.05], [0.05, 0.05, 0.2, 0.05], [0.05, 0.05, 0.05, 0.2]],
            "x_ohm": [[0.08, 0.03, 0.03, 0.03], [0.03, 0.08, 0.03, 0.03], [0.03, 0.03, 0.08, 0.03], [0.03, 0.03, 0.03, 0.08]]}}
```

| Line field | Unit | Default | |
|---|---|---|---|
| `from`, `to` | | required | node ids |
| `from_status`, `to_status` | | `true` | side connected |
| `sequence.r1_ohm`, `x1_ohm` | Ω | required | positive sequence |
| `sequence.c1_f`, `tan1` | F, – | 0 | positive-sequence shunt capacitance, loss factor |
| `sequence.r0_ohm`, `x0_ohm` | Ω | none | zero sequence; required for an asymmetric solve |
| `sequence.c0_f`, `tan0` | F, – | 0 | zero-sequence shunt |
| `sequence.neutral.ratio` | – | 1 | a neutral of this cross-section over a phase's (95/150 for 3×150/95) |
| `sequence.neutral.earth_resistivity_ohm_m` | Ω·m | 100 | earth return |
| `matrix.conductors` | | required | matrix order; present at both nodes |
| `matrix.r_ohm`, `x_ohm` | Ω | required | series matrices |
| `matrix.c_f` | F | none | nodal shunt capacitance matrix |
| `i_rated_a` | A | none | for `loading` |
| `length_m` | m | none | for [distances](#voltage-over-distance); required with a neutral |

A line with a `neutral` is a four-core cable whose phases keep the given `r1_ohm + j·x1_ohm`
exactly: its 4×4 matrix comes from Carson's equations (see [methods](@/docs/methods.md#four-core-cables)),
so it needs a `length_m` and takes no zero-sequence values; the neutral and the earth are the
return. Matrix lines and lines with a neutral keep the neutral as a conductor, so a four-wire
feeder computes neutral voltage rise, neutral current and the phase-to-neutral voltages that
EN 50160 judges (`u_neutral_pu` in the [results](@/docs/getting-started.md#results)). A
symmetric solve uses the positive sequence and needs all three phases.

### Four-wire low-voltage grids

Exports (SimBench, pandapower) give three-wire grids: the neutral hides in the zero sequence, so
the phase-to-neutral voltage equals the phase-to-earth one and a rising neutral is never seen.
`grid.four_wire(...)` builds the low-voltage part (nodes at or below 1 kV) as TN-C-S:

- every node gets a neutral, every line between two of them a `neutral` (its zero sequence is
  dropped);
- each transformer's low-voltage star point sits on the neutral (the winding must be `yn` or
  `zn`);
- the neutral is earthed solidly at the substation (a transformer or source node) and through
  the customer earthing at every other node with a load or generator; a node's own earthing
  is kept.

```python
three = gridflow.load("1-LV-rural2--0-sw")
grid = three.four_wire(10.0)    # 10 Ω at each customer
tnc = three.four_wire(None)     # earthed at the substation only
```

In Rust: `grid.four_wire(&FourWire::new(Some(Impedance::ohm(10.0))))`; on the command line:
`--four-wire 10`. The customer earthing is the operator's value and has no default: from 0 Ω
(every customer solidly earthed, close to the three-wire answer) to `None` (TN-C). Each line
whose neutral ratio you did not give (`neutral_ratio={line: 95/150}`) is listed in
`grid.assumptions` with rule `neutral_conductor`.

After the solve, `solution.u_neutral_pu(node, "a")` gives a customer's phase-to-neutral voltage
and `solution.loading(line, "from", "n")` how loaded a cable's neutral is.

### Voltage over distance

`Grid::distances` (Python `Grid.distances`) gives each node's distance from the nearest source,
or from a node you choose: the shortest way over closed lines with a `length_m`. Links and
transformers have none. Where no such way leads, the distance is missing (`None`, NaN), not
zero. Joined to the results it gives the voltage profile of a feeder:

```python
profile = grid.solve().nodes.to_pandas().merge(grid.distances().to_pandas(), on="node")
profile.plot.scatter("distance_m", "u_pu")
```

## Links

A link is a zero-impedance connection (a busbar coupler, a closed switch); the nodes it
joins become one electrical node. Link currents are reported per conductor.

| Link field | Default | |
|---|---|---|
| `from`, `to` | required | node ids |
| `from_status`, `to_status` | `true` | a link with an open side is open |

## Transformers

A two-winding, three-phase transformer, given by nameplate values.

```json
{"id": 20, "from": 1, "to": 2, "u1_v": 10000, "u2_v": 400, "sn_va": 400000,
 "uk": 0.04, "pk_w": 4600, "i0": 0.005, "p0_w": 600,
 "winding_from": "d", "winding_to": "yn", "clock": 5,
 "tap": {"side": "from", "pos": 0, "min": -2, "max": 2, "nom": 0, "size_v": 250}}
```

| Transformer field | Unit | Default | |
|---|---|---|---|
| `u1_v`, `u2_v` | V | required | rated line-to-line voltages of side 1 (`from`) and 2 (`to`) |
| `sn_va` | VA | required | rated power |
| `uk` | – | required | short-circuit voltage (0.04 = 4 %) |
| `pk_w` | W | 0 | short-circuit losses |
| `i0`, `p0_w` | –, W | 0 | no-load current and losses |
| `winding_from`, `winding_to` | | required | `y`, `yn`, `d`, `z` or `zn` (zigzag, on one side at most) |
| `clock` | | required | side 2 lags side 1 by 30° × clock |
| `shift_deg` | ° | 0 | [phase shift](#phase-shifters) on top of the clock number, −180 to 180 |
| `tap` | | none | `side`, `pos`, `min`, `max`, `nom`, `size_v` (volts per step), `angle_deg` ([angle of the added voltage](#phase-shifters), default 0); the tapped winding's voltage rises from `min` towards `max`, so `min` may lie above `max` |
| `earthing_from`, `earthing_to` | Ω | solid | star-point earthing of a `yn` or `zn` side whose node has no neutral |
| `from_status`, `to_status` | | `true` | |
| `thermal` | | none | how it heats up, for a [simulation](@/docs/simulation.md#transformer-temperature-and-ageing) |

A `yn` or `zn` winding at a four-wire node connects its star point to the node's neutral.
Every standard vector group (Dyn5, Yzn5, Dyn11, Yyn0, Yd11, YNyn0, Dzn0, …) is supported,
symmetric and asymmetric; the phase shift is exact in both. A zigzag winding carries
unbalanced load without passing its zero sequence to the other side; its zero-sequence
impedance is [a tenth of the short-circuit impedance](@/docs/methods.md#zigzag-windings). `loading` is the largest phase current of
either side over its rated current `sn_va/(√3·u_v)`, so unbalance is not averaged away.

### Phase shifters

A phase shifter sends active power through the path it lies in, or holds it back. It is a
transformer with a tap that adds voltage at an angle to the winding's own: at 90° (a
quadrature booster) it mostly turns the voltage, at 60° it turns and raises it.

```json
{"id": 21, "from": 1, "to": 2, "u1_v": 110000, "u2_v": 110000, "sn_va": 100e6, "uk": 0.1,
 "winding_from": "yn", "winding_to": "yn", "clock": 0,
 "tap": {"side": "from", "pos": 4, "min": -16, "max": 16, "size_v": 1500, "angle_deg": 90}}
```

Four positions of 1500 V at 90° on 110 kV turn side 2 by `atan(6/110)` = 3.1° further
behind side 1; on side `to` the same tap turns it ahead. Where the angle itself is known,
give it as `shift_deg`, which leaves the voltage ratio alone. Both work with every vector
group, in unbalanced grids and in every calculation; a
[tap regulator](@/docs/regulation.md) needs a tap without an angle.

## Sources

An external grid: an ideal voltage behind its short-circuit impedance, star point earthed.

| Source field | Unit | Default | |
|---|---|---|---|
| `node` | | required | |
| `u_ref_pu` | pu | 1.0 | voltage magnitude over the node's base |
| `angle_rad` | rad | 0 | angle of phase a |
| `sk_va` | VA | 1e10 | short-circuit power |
| `rx_ratio` | – | 0.1 | R/X of the source impedance |
| `z01_ratio` | – | 1.0 | zero- over positive-sequence impedance |
| `status` | | `true` | |

## Loads and generators

Loads consume, generators produce; both share one shape. Power is a total, split evenly
over the phases, or one value per phase connection.

```json
{"id": 40, "node": 3, "p_w": 90000, "q_var": 20000}
{"id": 41, "node": 7, "phases": ["a"], "p_w": 3000}
{"id": 42, "node": 7, "connection": "delta", "p_w": [1000, 2000, 1500], "model": "impedance"}
{"id": 43, "node": 7, "connection": "delta", "phases": ["a", "b"], "p_w": 2000}
```

| Load field | Unit | Default | |
|---|---|---|---|
| `node` | | required | |
| `p_w`, `q_var` | W, var | 0 | a number (total) or a list (per phase connection) |
| `phases` | | all phases of the node | `["a"]` is single-phase; the [order](#turn-a-house-connection) is the wiring |
| `connection` | | `wye` | `wye`: phase to neutral (to earth without a neutral); `delta`: phase to phase |
| `model` | | `power` | `power`, `current` or `impedance` (power ∝ voltage⁰, ¹, ²) |
| `status` | | `true` | |

A delta element over two phases is one connection between them; over three phases it is
a–b, b–c, c–a.

### Turn a house connection

`phases` is an ordered list and says how the element is wired: value k of a per-phase `p_w` or
`q_var` belongs to entry k, in wye that phase to neutral, in delta that phase to the next entry.
To move a house one phase on (a→b, b→c, c→a), change the list and nothing else:

```json
{"id": 44, "node": 7, "phases": ["a", "b", "c"], "p_w": [3000, 500, 200]}
{"id": 44, "node": 7, "phases": ["b", "c", "a"], "p_w": [3000, 500, 200]}
```

The 3 kW now load phase b. The result is the same as permuting the powers by hand, and per-phase
values of a [batch](@/docs/batches.md) follow the list too, so one profile serves every wiring.
`["c", "a", "b"]` turns it the other way. Swapping only two phases, such as `["b", "a", "c"]`,
reverses the phase sequence at the connection, which a rotating machine would notice. In Rust:
`load.on(&[Terminal::B, Terminal::C, Terminal::A])`.

### Grid-code control

A generator can follow one control of EN 50549-1:2019 (§4.7.2 reactive power, §4.7.3
active power reduction at overvoltage). It needs the inverter's rating `sn_va`, except for
a fixed cos φ. `p_w` is then the available active power, and `q_var` is left out.

```json
{"id": 50, "node": 7, "p_w": 8000, "sn_va": 10000, "control": {"mode": "q_u", "points": [[0.93, 0.436], [0.97, 0], [1.03, 0], [1.07, -0.436]]}}
{"id": 51, "node": 7, "p_w": 8000, "sn_va": 10000, "control": {"mode": "p_u", "start_pu": 1.06, "end_pu": 1.10}}
{"id": 52, "node": 7, "phases": ["b"], "p_w": 3000, "sn_va": 4600, "control": {"mode": "cos_phi_p"}}
{"id": 53, "node": 7, "p_w": 8000, "control": {"mode": "cos_phi", "cos_phi": 0.95}}
```

| `mode` | Fields | Behaviour |
|---|---|---|
| `cos_phi` | `cos_phi`, `excitation` | fixed power factor |
| `cos_phi_p` | `points` `[P/sn, cos φ]`, `excitation` | power factor from the active power; without points a simplified 2018 example using P/sn, 1 up to half the rating, then linear to 0.95 (sn ≤ 4.6 kVA) or 0.90 at the rating |
| `vde_4105_2026_q_u` | `q_max_var` | VDE-AR-N 4105:2026-03 §5.7.2.4, Figure 7, with a specified reactive limit |
| `q_u` | `points` `[U in pu, Q/sn]` | reactive power from the voltage; Q > 0 produced (over-excited) |
| `p_u` | `start_pu`, `end_pu` | feed-in reduced linearly from the available power at `start_pu` to zero at `end_pu`; a generator that draws power, such as a charging battery, is left alone |

[DKE lists Q(U) as the 2026 factory setting](https://www.dke.de/de/normen-standards/dokument?id=7235565&type=dke%7Cdokument).
Select it explicitly in gridflow. An omitted control leaves the generator at its specified
power. An explicit `cos_phi_p` always selects power factor control. Its simplified fallback
uses apparent power as the reference. For a schedule based on maximum active power,
divide each active power breakpoint in watts by `sn_va` when entering custom points.

```json
{"id": 54, "node": 7, "p_w": 2500, "sn_va": 4000, "control": {"mode": "vde_4105_2026_q_u", "q_max_var": 1200}}
```

This example supplies 1200 var at or below 0.93 pu, supplies 600 var at 0.95 pu,
exchanges zero var from 0.97 through 1.03 pu and absorbs 1200 var at or above 1.07 pu.
Enter a positive whole-generator limit up to `sn_va`. Use the equipment capability and
operator settings. The 4.6 kVA threshold alone cannot determine this limit. At a given
operating point with power factor 0.95, the magnitude is 0.31225 times apparent power
or 0.32868 times active power.

In a [batch](@/docs/batches.md#vary-inverter-ratings), the limit scales with
`sn_va` unless the scenario supplies an absolute `q_max_var`.

This preset models the static voltage curve only. Check the P–Q capability separately,
including low output. The solver applies no automatic low-power cutoff or PT1 delay.
Apparent-power limits are optional. For combined DC-coupled generation and storage under a
cos φ(P) instruction, [VDE FNN §5.7.2.5](https://www.vde.com/de/fnn/themen/tar/tar-niederspannung/erzeugungsanlagen-am-niederspannungsnetz-vde-ar-n-4105-2018)
specifies unity power factor on import. A curve starting at `[0, 1]` holds unity
for negative P. This charging rule is specific to that control choice.

`excitation` is `under` (the default: the generator absorbs reactive power and lowers the
voltage) or `over`. Characteristics are linear between their points and constant beyond the
end points; they take 2 to 64 points with strictly increasing x. The control voltage is the
mean of the voltages across the generator's connections (phase to neutral for a wye with a
neutral) over their nominal values, in a symmetric solve the positive sequence. Controls
apply in every solve and every batch scenario. A profile's `p_w` is the available power.

#### Limit inverter output

Set `watt_priority` to `true` inside either Q(U) control to enforce `sn_va`.
The default is `false`, which uses the voltage curve directly.

```json
{"id": 55, "node": 7, "p_w": 4000, "sn_va": 5000,
 "control": {"mode": "vde_4105_2026_q_u", "q_max_var": 4000, "watt_priority": true}}
```

At 1.08 pu this inverter would absorb 4 kvar. Delivering 4 kW leaves room for
3 kvar, so the result is `p = 4000`, `q = -3000`, `limited = true` and
`curtailed = 0`. Asking the same unit to charge at 6 kW gives `p = -5000`,
`q = 0` and `curtailed = 1000`. A battery's energy follows delivered power.

Each connection has an equal share of the rating. If one phase exceeds its share,
all active powers scale by the same factor to preserve their proportions and signs.
The most heavily loaded connection determines how much reactive power every
connection can exchange equally. The solver enforces both limits during iteration.
Use this assumption only for equipment with those sharing and priority rules.

`limited` also marks a curve endpoint. Compare actual Q with the requested curve
at the solved voltage to identify a reactive reduction. `curtailed` sums the
magnitudes of active reductions in watts across connections, including charging.

### Short-circuit contribution

`short_circuit` says what a load or generator feeds into a fault: a converter's current, or a
synchronous or asynchronous machine's impedance, relative to `sn_va`. Only a
[short-circuit calculation](@/docs/short-circuit.md#inverters-generators-and-motors) uses it;
that page lists the fields.

```json
{"id": 55, "node": 7, "p_w": 8000, "sn_va": 10000, "short_circuit": {"type": "converter", "k": 1.2}}
```

### Batteries

`storage` makes a generator a battery in a [simulation](@/docs/simulation.md#batteries), which
lists the fields. Every other calculation takes its `p_w` as it is, negative while it charges.

```json
{"id": 56, "node": 7, "p_w": 5000, "storage": {"energy_wh": 10000}}
```

### Voltage control

A generator with the `voltage` control holds the voltage at its connection, or at another
node, and produces the reactive power that takes (a PV node): a synchronous machine, a
compensator, a converter station. Its active power is `p_w`; `q_var` is left out.

```json
{"id": 54, "node": 3, "p_w": 200000, "control": {"mode": "voltage", "u_pu": 1.01, "q_min_var": -100000, "q_max_var": 150000}}
```

| Field | Unit | Default | |
|---|---|---|---|
| `u_pu` | pu | required | set point, over the nominal voltage of the node it holds |
| `node` | | its own | the node whose voltage it holds, in its island |
| `slope_v_per_var` | V/var | 0 | voltage drop per reactive power produced (a static var compensator's slope) |
| `q_min_var`, `q_max_var` | var | no limit | total reactive power; absorbed is negative |

- The voltage held is the same mean over the connections as for Q(U), with equal reactive
  power on each connection. A symmetric solve holds the positive sequence.
- With `node` it holds that node's voltage over the same connections, for example the
  high-voltage busbar of a power station. The node must be energized in the generator's
  island (`held_elsewhere`), and no generator at another node may hold it (`shared_hold`).
- With a slope it holds `u_pu − slope·Q/U_n` instead of `u_pu`: the voltage drops by
  `slope_v_per_var` volts for each var it produces (Kundur 1994, §11.2.2). Generators that
  share a hold have the same slope (`conflicting_slopes`).
- At a limit the generator stays there with `limited` true, and the voltage settles below
  `u_pu` at `q_max_var` or above it at `q_min_var`. In a result every generator either holds
  its voltage within its limits or is at the limit that explains the difference.
- Generators with the same connection at one node, or at nodes joined by closed links, share
  the reactive power equally, each within its own limits. Their set points must be equal
  (`conflicting_set_points`).
- These grids are solved by [Newton](@/docs/methods.md#voltage-control); `Method::Auto`
  chooses it, and `Method::FixedPoint` is refused.
- A [batch](@/docs/batches.md) can change the set point per scenario (`u_pu`). State
  estimation needs a measurement of the generator's reactive power.

## Shunts

An admittance to earth (a capacitor bank, a reactor).

| Shunt field | Unit | Default | |
|---|---|---|---|
| `node` | | required | |
| `g1_s`, `b1_s` | S | 0 | positive sequence |
| `g0_s`, `b0_s` | S | positive sequence | zero sequence |
| `status` | | `true` | |

## Regulators

A tap regulator moves a transformer's tap to keep a voltage in a band; see
[tap regulation](@/docs/regulation.md).

| Regulator field | Unit | Default | |
|---|---|---|---|
| `transformer` | | required | a transformer with a `tap` |
| `u_set_v`, `u_band_v` | V | required | set point and band width, line to line |
| `side` | | `to` | the controlled side |
| `r_ohm`, `x_ohm` | Ω | 0 | line-drop compensation |
| `delay_s`, `step_delay_s` | s | 15, 2 | time outside the band before the first movement, and between movements, in a [simulation](@/docs/simulation.md#tap-changers) |
| `status` | | `true` | |

## Measurements

Measured values for [state estimation](@/docs/estimation.md); a power flow ignores them.

| Measurement field | Unit | Default | |
|---|---|---|---|
| `kind` | | required | `voltage`, `power` or `current` |
| `node` | | required for `voltage` | |
| `element` | | required for `power`, `current` | a load, generator, source, shunt (power only), line or transformer |
| `side` | | required on a branch | `from` or `to` |
| `terminal` | | none | a phase (or `n` for a current); none: every phase alike, or the total power |
| `connection` | | `wye` | of a voltage: `wye` is phase to neutral (to earth without one); `delta` is line to line, `terminal` `a` for a–b, `b` for b–c, `c` for c–a |
| `u_v`, `sigma_v` | V | required | voltage magnitude and its standard deviation |
| `angle_rad` | rad | none | voltage angle (a phasor measurement unit) |
| `p_w`, `sigma_w` | W | required | active power and its standard deviation |
| `q_var`, `sigma_var` | var | none, `sigma_w` | reactive power and its standard deviation |
| `i_a`, `sigma_a` | A | required | current magnitude and its standard deviation |

Ids are unique across all elements, except that the phases of one sensor may share one.

## Validation

Loading checks the whole grid and reports every problem at once: unknown or duplicate ids,
a missing source, non-positive ratings, missing data for an asymmetric solve, phases a node
does not have, unused earthing and more, each with the element, the field, a rule name and
a fix. Solving adds the checks that depend on the symmetry, such as floating neutrals.
Malformed JSON (a misspelt field, a wrong type) stops at the first error, with its line
and column.
Limits (256 MiB of input, a million elements, a million scenarios) refuse oversized input
before it is parsed; `Grid::with_limits` sets others.

Elements switched off, or in a part of the grid no source energizes, stay in the result
tables with `energized` false and zero values.
