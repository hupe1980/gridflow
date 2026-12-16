+++
title = "pandapower networks"
description = "Open pandapower JSON files in Rust or Python, or replace runpp, run_timeseries and calc_sc with gridflow and keep the result tables."
weight = 56

[extra]
head_title = "Fast runpp, run_timeseries and calc_sc for pandapower"
+++

A [pandapower](https://www.pandapower.org/) network loads into gridflow in one call, and
gridflow's power flow can stand in for `pandapower.runpp`, writing the same result tables,
and so can its time series and its short-circuit calculation:

```python
import gridflow
import gridflow.pandapower as gpp

gpp.runpp(net)                         # in place of pandapower.runpp(net)
net.res_bus.vm_pu.min(), net.res_line.loading_percent.max()

results = gpp.run_timeseries(net, profiles)   # in place of pandapower.timeseries
results["res_bus.vm_pu"]               # steps × buses

gpp.calc_sc(net, case="max", ip=True)  # in place of pandapower.shortcircuit.calc_sc
net.res_bus_sc.ikss_ka.max()

grid = gridflow.Grid.from_pandapower(net)
grid.hosting_capacity()                # or any other study
```

The network's tables are read as data: pandapower itself is not imported, so any mapping
of table names to pandas DataFrames works. gridflow is not affiliated with pandapower; the
two agree on the same networks (see [verification](@/docs/verification.md#against-pandapower)).

On the Kerber Vorstadtnetz (294 buses) `runpp` takes 2.5 ms against pandapower's 8.7 ms,
conversion included, and `calc_sc` 4.4 ms against 25 ms. A quarter-hour year of SimBench
1-MV-semiurb takes 0.67 s on 14 cores and 1.8 s on one, against 3 minutes for pandapower's
`run_timeseries`. The IEEE 118-bus case with 53 generators takes 3.6 ms against 9.8 ms, and a
year of hourly steps within reactive limits 0.43 s against about 105 s (see the
[benchmark](@/docs/verification.md#performance)).

## Check pandapower's result {#check}

`gpp.check(net)` takes the voltages pandapower's own `runpp` left in `net.res_bus` and puts
them into gridflow's network equations: it returns a gridflow solution whose `islands` table
says how well Kirchhoff's current law holds at every bus, and whose other tables are the branch
flows recomputed from those voltages.

```python
import pandapower as pp

pp.runpp(net)
checked = gpp.check(net)
checked.islands["relative"].max()      # about 1e-12 when both model the same grid
```

Buses of external grids and of generators that hold a voltage are counted `unchecked`: their
power is an unknown of the solve. A large mismatch points at the bus where the two models
differ.

## Without pandapower

The file `pandapower.to_json(net, "net.json")` writes is all gridflow needs, in Rust, on the command
line and in Python without pandapower or pandas:

```rust
let grid = gridflow::Grid::from_pandapower_json(&std::fs::read_to_string("net.json")?)?;
```

```bash
gridflow solve net.json
```

```python
grid = gridflow.load("net.json")       # or Grid.from_pandapower_json(text, tap_control=True)
```

Files of pandapower 2 and 3 are read. An encrypted one is refused: write it without a key.
`Grid::from_pandapower_json_with` takes the options `enforce_q_lims` and `tap_control` and the limits
on the input's size, and `gridflow::pandapower::Network` takes tables from other sources. The folders of
CSV tables SimBench publishes have [a page of their own](@/docs/simbench.md).

## Ids

A node's id is its bus index, so `nodes=[…]` and the `node` columns of results use bus
indices. Every other element's id is an offset per table plus its index:

| Table | Offset | Becomes |
|---|---|---|
| `bus` | 0 | node |
| `line` | 1 000 000 000 | sequence line |
| `trafo` | 2 000 000 000 | transformer |
| `switch` (`et` `b`) | 3 000 000 000 | link |
| `ext_grid` | 4 000 000 000 | source |
| `load` | 5 000 000 000 | load |
| `asymmetric_load` | 6 000 000 000 | load with one power per phase |
| `sgen` | 7 000 000 000 | generator |
| `storage` | 8 000 000 000 | generator (positive power discharges) |
| `shunt` | 9 000 000 000 | shunt |
| `trafo3w`, `trafo3w_mv`, `trafo3w_lv` | 10, 11, 12 · 10⁹ | transformers of the three sides |
| `trafo3w_star` | 13 · 10⁹ | node between them |
| `impedance` | 14 · 10⁹ | sequence line |
| `ward`, `ward_z` | 15, 16 · 10⁹ | load and shunt |
| `motor` | 17 · 10⁹ | load |
| `gen` | 22 · 10⁹ | generator holding its voltage, or source if `slack` |
| `xward`, `xward_z` | 23, 24 · 10⁹ | load and shunt |
| `xward_node`, `xward_line`, `xward_gen` | 25, 26, 27 · 10⁹ | internal node, the impedance to it, and the generator holding its voltage |
| `dcline`, `dcline_to` | 28, 29 · 10⁹ | generators at the two ends |
| `tap_control` | 30 · 10⁹ | tap regulator, by transformer index |

`gpp.element_id(table, index)` gives the id of one index or an array of them, for
[batch](@/docs/batches.md) profiles:

```python
ids = gpp.element_id("load", net.load.index)
result = grid.solve_batch({"loads": {"id": ids, "p_w": p_w, "q_var": q_var}})
```

In Rust it is `gridflow::pandapower::element_id("load", 7)`.

### Names

Every row's `name` stays with its element, so a finding goes back to the GIS or PowerFactory by
name, from a file and from memory alike:

```python
grid.names[5_000_000_002]           # the name of load 2: 'LV6.201 Load 16'
grid.id("load", "LV6.201 Load 16")  # 5000000002
```

In Rust: `grid.names()` (table, index, name and id, sorted by id), `grid.name(id)` and
`grid.id(table, name)`. A three-winding transformer's name is on its `trafo3w` transformer, a ward's
and an extended ward's on its load, a DC line's on its `dcline` generator; switches at branches
become no element and have none. pandapower does not keep names unique: `grid.id` gives no id for a
name several rows of the table share (Python raises `KeyError` saying how many), and `grid.names`
lists them all. Messages of the import name named elements (`trafo 3 "T1": no vector group …`),
and the command line writes a `name` column.

## What is read

- Lines: per-km values times length, divided over `parallel` (capacitance multiplied);
  `g_us_per_km` as a loss factor; the rating `max_i_ka · df · parallel`; zero sequence when
  `r0_ohm_per_km`, `x0_ohm_per_km` and `c0_nf_per_km` are given; the length, for
  [distances](@/docs/model.md#voltage-over-distance).
- Transformers: nameplate values times `parallel`; the vector group, zigzag included, with
  any `shift_degree`: the clock number is the group's, or the nearest where it has none
  (without a group, [assumed](#what-is-assumed) from the shift), and the rest is
  [`shift_deg`](@/docs/model.md#phase-shifters).
- Taps on either side, at the given position: `Ratio` and `Symmetrical` with their
  `tap_step_degree`, `Ideal` phase shifters, and `Tabular` ones with
  `trafo_characteristic_table`, short-circuit voltages included; pandapower 2's
  `tap_phase_shifter`. Transformers that share a table each take the row of their own
  position; pandapower 3.5.6 gives them all the same one. A tap position without a tap
  changer type (as in the networks of the simbench package) leaves the rated ratio, as in pandapower.
- Iron losses above `i0 · sn` leave a purely resistive magnetising branch, as in pandapower.
- Three-winding transformers: their star equivalent, three transformers around an internal
  node, with the same taps at the terminal or the star point and the iron losses on
  `loss_side`. Star or delta windings by `vector_group` (such as `YN0yn0d5`) or the phase
  shifts. A star-point tap with a blank `tap_step_degree` acts as a ratio tap; pandapower 3.5.6
  ignores it.
- Impedances (`impedance`) with the same values in both directions, between buses of the
  same rated voltage.
- Loads: `p_mw`, `q_mvar` times `scaling`; star connected unless `type` is `delta` (any
  other type is a description); constant power, or all constant impedance, or all constant
  current.
- Shunts: their powers times `step`, or those of their step in `shunt_characteristic_table` with
  `step_dependency_table`.
- Wards: a constant power and a constant impedance. Motors: their electrical power at the
  given loading, efficiency and power factor, constant.
- Generators (`gen`): `p_mw` times `scaling`, [holding](@/docs/model.md#voltage-control)
  `vm_pu` at their bus. A `slack` generator is a source at angle 0. Extended wards
  (`xward`): a ward and a generator that holds `vm_pu` behind `r_ohm` and `x_ohm`. DC lines
  (`dcline`): a generator at each end, the power received being what the losses leave.
- A transformer with `vk_percent` of 100 or more, as networks on a common base have them, gets
  a smaller rating at the same impedance; `runpp` reports its loading at the rating given.
- Switches: an open line or transformer switch opens that side; a bus-bus switch is a link.
- In-service flags; an out-of-service bus opens the branch sides at it and switches off its
  appliances.
- External grids: `vm_pu`, `va_degree`; `s_sc_max_mva` and `rx_max` when given, otherwise
  10 GVA and 0.1 ([assumed](#what-is-assumed)). A large transmission network may have no
  solution behind it: give `s_sc_max_mva` there. `x0x_max` and `r0x0_max` give the ratio of the
  zero- to the positive-sequence impedance. `runpp` holds the bus itself.
- Short-circuit data of `gen` (`sn_mva`, `vn_kv`, `xdss_pu`, `rdss_ohm`, `cos_phi`), `sgen`
  (`sn_mva` with `k`, or with `lrc_pu` and `rx` for `generator_type` `async`) and `motor`, where
  complete: those units feed the faults of `Grid.short_circuit`.

`runpp` holds every external grid's bus voltage at its set point, as pandapower's power flow
does, and gridflow's transformer is the pi model (`trafo_model="pi"`); pandapower's default T
model differs from it by up to 1e-6 pu on the test networks. Options that do not change the
answer (`algorithm`, `init`, `tolerance_mva`, `trafo_model`, …) are accepted,
`voltage_depend_loads=False` makes every load constant power, `trafo3w_losses` is the
`loss_side` of transformers without one, and `distributed_slack=True`, `enforce_p_lims=True`,
`calculate_voltage_angles` other than `True`, `trafo_loading="power"` and unknown options are
refused. A failed run raises and leaves empty result tables with `net.converged` False.

## Reactive limits

Generators hold their voltage with any reactive power, as in pandapower, unless
`enforce_q_lims=True` keeps them within `min_q_mvar` and `max_q_mvar`. `runpp`,
`run_timeseries` and `Grid.from_pandapower` take the option:

```python
gpp.runpp(net, enforce_q_lims=True)
net.res_gen.q_mvar                    # within the limits; vm_pu differs from the set point at a limit
```

pandapower enforces limits in rounds and leaves a generator that reached one at it, even
when a later round moves its voltage to where it could hold the set point again. gridflow
[solves the limits with the power flow](@/docs/methods.md#voltage-control), so a generator is
at a limit only when the limit explains its voltage. The two answers differ on such networks.

In `runpp` and `run_timeseries`, generators at one bus share their reactive power as in
pandapower's result tables, in proportion to their limit ranges.

## Time series

`run_timeseries` runs every step of a set of profiles as gridflow batches over all cores,
in place of pandapower's `run_timeseries` with constant controllers and an output writer.
The profiles are a mapping of `(table, column)` or `"table.column"` to a DataFrame of steps
by element index, which is what SimBench gives:

```python
import simbench as sb

net = sb.get_simbench_net("1-MV-semiurb--0-sw")
profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
results = gpp.run_timeseries(net, profiles, outputs=["res_bus.vm_pu", "res_line.i_ka"])
results["res_bus.vm_pu"].min(axis=1)      # lowest voltage per quarter hour
results["converged"].all()
```

| Profile | |
|---|---|
| `load`, `sgen`, `storage`: `p_mw`, `q_mvar` | times the element's `scaling`, as in pandapower |
| `gen`: `p_mw` | times `scaling` |
| `gen`: `vm_pu` | the set point in each step |
| `ext_grid`: `vm_pu`, `va_degree` | the set point its bus holds in each step |

Elements without a profile keep their values, and the network itself is not changed. Each
output is `"res_table.column"`, any column `runpp` writes, and comes back as a DataFrame of
steps by element index; the default is `res_bus.vm_pu`, `res_line.loading_percent`,
`res_trafo.loading_percent`, `res_trafo3w.loading_percent` (where there are any),
`res_ext_grid.p_mw` and `res_ext_grid.q_mvar`. `converged` is a boolean Series per step.

A step that does not converge raises its error, naming the step; with
`continue_on_divergence=True` its rows are NaN and `converged` is False there. Profiles with
different steps, an index the table does not have, a value that is not finite, or a table
or column without a profile are refused before any power flow; empty DataFrames (SimBench
gives them for tables a network lacks) are ignored. `threads` limits the cores. Steps are
solved in parts, so memory stays bounded on large networks.

## Over time

The loaded grid runs in a [simulation](@/docs/simulation.md) with its batteries and tap
controllers:

```python
import numpy as np

grid = gridflow.Grid.from_pandapower(net, tap_control=True)
sim = grid.simulation()
batteries = gpp.element_id("storage", net.storage.index)
step = sim.step(900, {"generators": {"id": batteries, "p_w": -20e3 * np.ones(len(batteries))}})
step.batteries["soc"], step.movements   # every battery charged with up to 20 kW
```

A `storage` row with `max_e_mwh` is a battery: that energy is its capacity, `min_e_mwh` the
lowest it may hold, `soc_percent` its state of charge (half full if blank). `max_p_mw` limits
charging and `min_p_mw` discharging; a blank limit is `sn_mva`. In the grid positive power
discharges a battery, in pandapower it charges; `runpp` and `run_timeseries` keep pandapower's
sign.

With `tap_control=True` every `DiscreteTapControl` in service becomes a
[regulator](@/docs/regulation.md) with the same side and band, in every calculation with the
grid. Tap controllers of another kind, of taps with an angle or a table and of three-winding
transformers are refused; controllers of other elements are ignored.

pandapower's tables hold no efficiencies and no delays, so the defaults apply (0.95 each way,
15 s and 2 s), and no thermal data. Set them in the grid's [JSON](@/docs/model.md):

```python
import json

doc = json.loads(grid.to_json())
for regulator in doc["regulators"]:
    regulator["delay_s"] = 60
for transformer in doc["transformers"]:
    transformer["thermal"] = {"cooling": "distribution"}
grid = gridflow.Grid.from_json(json.dumps(doc))
```

## Short circuit

`calc_sc` takes pandapower's options and writes `net.res_bus_sc` for three-phase (`"3ph"`)
and two-phase (`"2ph"`) faults, with `ip_ka` and `ith_ka` on request:

```python
gpp.calc_sc(net, fault="3ph", case="max", ip=True, ith=True, tk_s=0.5)
gpp.calc_sc(net, fault="2ph", case="min", lv_tol_percent=6, bus=[4, 7])
```

The network needs the data pandapower needs, and what is missing is refused by name:
`s_sc_max_mva` and `rx_max` (`_min` for minimum currents) of external grids, `endtemp_degree`
of lines for minimum currents, the machine data of generators and motors, `sn_mva` and `k` of
static generators. As in pandapower, transformers keep their rated ratio whatever their tap
position and turn nothing, and loads and storage feed nothing.

The results agree except where pandapower 3.5.6 departs from the method:
- Several static generators: pandapower adds their currents as phasors of assumed angles,
  gridflow adds magnitudes, so its maximum current is equal or larger.
- Static generators in a two-phase fault: pandapower adds the share of a three-phase fault; a
  positive-sequence current gives √3/2 of it.
- An asynchronous static generator replaces the external grid at its bus in pandapower, and
  counts in its minimum currents.
- Generators in minimum currents: pandapower keeps the correction factor for maximum ones.
- Several generators at one bus share the correction factor of the last one there, and for the
  peak factor their reactances are scaled as one; the peak factor of a bus with a generator
  leaves out everything else at that bus.
- A bus at exactly 1 kV counts as medium voltage in pandapower; the standard's low-voltage
  factors include 1000 V.
- `ith_ka` assumes 50 Hz, and for a peak factor above 1.99 leaves out the direct current, which
  is largest there.
- `x_fault_ohm` enters the peak factor unscaled, and a capacitive fault impedance gives a peak
  factor above 2.

Earth faults (`"1ph"`), `topology="radial"`, `kappa_method="B"`, `branch_results`,
`return_all_currents`, `use_pre_fault_voltage`, wards, DC lines, doubly fed generators, power
station units and generators without an external grid are refused.
[`Grid.short_circuit` and `Grid.fault`](@/docs/short-circuit.md) on the converted grid cover
earth faults, given zero-sequence line data, and the currents of every branch.

## What is assumed

Where a network leaves a value open and pandapower has no default for it, the import fills it
in and says so: `grid.assumptions` in Python, `Grid::assumptions` in Rust, notes on stderr from
the command line (`--quiet` leaves them out). Each entry names the table, the index, the field,
a rule, the value taken and why:

| Rule | Open in the network | Taken |
|---|---|---|
| `vector_group` | `vector_group` of a `trafo` or `trafo3w` | Dyn for an odd clock number of `shift_degree`, YNyn for an even one; three-winding: YN, then d or yn by the shift of each side |
| `short_circuit_power` | `s_sc_max_mva` or `rx_max` of an `ext_grid` | 10 GVA, R/X 0.1 |
| `zero_sequence` | `x0x_max` of an `ext_grid` blank | Z0 = Z1 |
| `zero_sequence` | `r0x0_max` blank or other than `rx_max` | R/X: a source has one angle for both sequences |
| `zero_sequence` | `vk0_percent`, `vkr0_percent` (`trafo`) or `vk0_*_percent` (`trafo3w`) blank or other than the positive sequence's | the positive sequence's: a transformer has one impedance for both |

With `fault_case = "min"` the `_min` columns of the external grid count instead. The vector group
and the zero sequence change only unbalanced flows and earth faults:

```python
for a in grid.assumptions:
    print(a["table"], a["index"], a["rule"], a["message"])
```

A low-voltage network becomes four-wire (a neutral in every cable, earthed at the transformer and the
customers) with `grid.four_wire(customer_earthing_ohm)`; see [grid model](@/docs/model.md#four-wire-low-voltage-grids).

## What is refused, by name

Every in-service element or value that gridflow would compute differently is refused, all at
once, in one `gridflow.Error` whose problems name the table, the index, the field and a rule:
FACTS devices, elements of direct-current grids and other tables gridflow does not model
(`unsupported_element`); different set points at one bus (`conflicting_set_points`); with
`enforce_q_lims`, reactive capability curves (`capability_curve`); impedances that differ
between their directions or join rated voltages (`impedance`); loads mixing constant power,
current and impedance (`mixed_zip`); closed bus-bus switches with an impedance
(`switch_impedance`); tap changer types other than those above and regulated phase shifters
(`phase_shifter`); a position its tap table does not hold and impedances by spline
(`tap_table`, `step_table` for shunts); a second tap changer off its neutral position (`second_tap`); transformer
derating (`derating`); a clock number that contradicts the windings, or a phase shift that is
another multiple of 30° (`vector_group`); three-winding transformers whose star equivalent has a
negative resistance (`negative_resistance`); conductance without capacitance (`conductance`);
indices outside 0 to 10⁹ (`index_range`), missing values (`not_finite`) and text in place of a
number (`not_a_number`); energy data of
storage that contradicts itself (`out_of_range`). Out-of-service rows of these are left out.

`runpp` is pandapower's power flow without its control loop: controllers are ignored and
`run_control=True` is refused. [Tap controllers](#over-time) are read on request; gridflow's
[inverter control](@/docs/model.md#grid-code-control) applies to the converted grid.
