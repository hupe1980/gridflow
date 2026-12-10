+++
title = "pandapower networks"
description = "Load a pandapower network into gridflow in one call, or run gridflow's power flow in place of pandapower's runpp and read the same result tables."
weight = 56
+++

A [pandapower](https://www.pandapower.org/) network loads into gridflow in one call, and
gridflow's power flow can stand in for `pandapower.runpp`, writing the same result tables:

```python
import gridflow
import gridflow.pandapower as gpp

gpp.runpp(net)                         # in place of pandapower.runpp(net)
net.res_bus.vm_pu.min(), net.res_line.loading_percent.max()

grid = gridflow.Grid.from_pandapower(net)
grid.hosting_capacity()                # or any other study
```

The network's tables are read as data: pandapower itself is not imported, so any mapping
of table names to pandas DataFrames works. gridflow is not affiliated with pandapower; the
two agree on the same networks (see [verification](@/docs/verification.md#against-pandapower)).

On the Kerber Vorstadtnetz (294 buses) gridflow's `runpp` is 2.6 times as fast as
pandapower's (3.3 ms against 8.5 ms), conversion included. A year of hourly load steps as
one gridflow batch takes 22 ms on 14 cores, against 95 s for a loop of pandapower power
flows (see the [benchmark](@/docs/verification.md#performance)).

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
| `storage` | 8 000 000 000 | load (charging positive) |
| `shunt` | 9 000 000 000 | shunt |

`gpp.element_id(table, index)` gives the id of one index or an array of them, for
[batch](@/docs/batches.md) profiles:

```python
ids = gpp.element_id("load", net.load.index)
result = grid.solve_batch({"loads": {"id": ids, "p_w": p_w, "q_var": q_var}})
```

## What is read

- Lines: per-km values times length, divided over `parallel` (capacitance multiplied);
  `g_us_per_km` as a loss factor; the rating `max_i_ka · df · parallel`; zero sequence when
  `r0_ohm_per_km`, `x0_ohm_per_km` and `c0_nf_per_km` are given.
- Transformers: nameplate values times `parallel`; the vector group (or, without one, the
  phase shift: Dyn for an odd clock number, YNyn for an even one); ratio taps on either
  side. Iron losses above `i0 · sn` leave a purely resistive magnetising branch, as in
  pandapower.
- Loads: `p_mw`, `q_mvar` times `scaling`; wye or delta; constant power, or all constant
  impedance, or all constant current.
- Switches: an open line or transformer switch opens that side; a bus-bus switch is a link.
- In-service flags; an out-of-service bus opens the branch sides at it and switches off its
  appliances.
- External grids: `vm_pu`, `va_degree`; `s_sc_max_mva` and `rx_max` when given, otherwise
  gridflow's default short-circuit power (10 GVA).

`runpp` holds every external grid's bus voltage at its set point, as pandapower's power
flow does, and gridflow's transformer is the pi model (`trafo_model="pi"`); pandapower's
default T model differs from it by up to 1e-6 pu on the test networks. Options
that do not change the answer (`algorithm`, `init`, `tolerance_mva`, `trafo_model`, …) are
accepted, `voltage_depend_loads=False` makes every load constant power, and
`distributed_slack=True`, `trafo_loading="power"` and unknown options are refused. A failed
run raises and leaves empty result tables with `net.converged` False.

## What is refused, by name

Every in-service element or value that gridflow would compute differently is refused, all
at once, in one `gridflow.Error` whose problems name the table, the index, the field and a
rule: voltage-controlled generators (`gen`), motors, wards, impedances, three-winding
transformers, DC lines and other tables gridflow does not model (`unsupported_element`);
loads mixing constant power, current and impedance (`mixed_zip`); closed bus-bus switches
with an impedance (`switch_impedance`); phase-shifting or table-driven taps
(`phase_shifter`); transformer derating (`derating`); zigzag windings or a phase shift
that contradicts the vector group (`vector_group`); conductance without capacitance
(`conductance`); indices outside 0 to 10⁹ (`index_range`) and missing values
(`not_finite`). Out-of-service rows of these are left out.

pandapower's controllers act in its control loop, not in its power flow, and are ignored as
there; gridflow's own [tap regulation](@/docs/regulation.md) and [inverter
control](@/docs/model.md#grid-code-control) apply to the converted grid.
