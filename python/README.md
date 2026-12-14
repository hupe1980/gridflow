# gridflow

[![PyPI](https://img.shields.io/pypi/v/gridflow)](https://pypi.org/project/gridflow/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/hupe1980/gridflow#license)

**Power flow, state estimation, short-circuit currents, hosting capacity, operating
envelopes, N-1 contingencies, sensitivities and time simulation for distribution grids:
symmetric and three-phase unbalanced, radial and meshed, three- and four-wire, from high
to low voltage, with Q(U) and P(U) inverter control, voltage-controlled generators,
on-load tap changers and batteries.** The Python package of the Rust crate
[`gridflow`](https://crates.io/crates/gridflow).

```sh
pip install gridflow  # Python 3.11+, wheels for Linux, macOS and Windows
```

```python
import numpy as np
import gridflow

grid = gridflow.load("feeder.json")  # or Power Grid Model, pandapower, SimBench
solution = grid.solve()
solution.u_pu(3)  # 0.9551 (per unit)
solution.loading(30, "to")  # one conductor of line 30 over its rating
solution.nodes.to_pandas()  # one row per node terminal
solution.branches["loading"]  # NumPy arrays
grid.solve(taps="lowest").regulators  # tap positions chosen by tap regulators

p = np.linspace(60e3, 120e3, 8760)[:, None]  # a profile per load: (scenarios, loads)
batch = grid.solve_batch({"loads": {"id": [40], "p_w": p}})
batch.nodes["u_pu"]  # (scenarios, node rows)
batch.branches["loading"].max()  # highest loading over the year
batch.losses.sum() / 1e3  # energy lost in kWh (hourly scenarios)
open_line = np.array([[1.0], [0.0]])  # line 30 closed, then open: (scenarios, branches)
grid.solve_batch({"branches": {"id": [30], "status": open_line}}).ok

estimate = gridflow.load("measured.json").estimate()  # from the grid's measurements
estimate.measurements.to_pandas()  # residuals; a normalized one above 3 is bad data

grid.short_circuit(case="min").to_pandas()  # IEC 60909 I_k'', i_p, I_th per node and fault
grid.fault(3, "phase_earth").solution.branches  # the whole grid during one fault

grid.hosting_capacity().to_pandas()  # largest PV per node and what limits it
grid.hosting_capacity(direction="load", phase="a", max_change_pu=0.03)  # heat pumps
grid.hosting_capacity(together=True)  # the same PV at every node at once: a whole feeder
grid.envelopes({"loads": {"id": [40], "p_w": p}})  # import and export envelope per hour

n1 = grid.contingencies().to_pandas()  # N-1: voltages, loading, load lost per outage
n1[n1.violated]

s = grid.sensitivities()  # the linear model of the grid at its operating point
s.du_dp  # V per W consumed: (voltage rows, sites); s.voltages and s.sites name them
s.du_dtap  # V per tap position: (voltage rows, taps)
grid.distances()  # metres along the lines from the source, for voltage profiles

sim = grid.simulation()  # tap delays, batteries and transformer temperatures carry over
step = sim.step(900, {"loads": {"id": [40], "p_w": [80e3]}})  # your control between steps
step.solution.nodes, step.movements, step.batteries, step.temperatures
```

pandapower and SimBench files load with `gridflow.load`, without pandapower; `grid.names` keeps the
file's names (`grid.id("load", "House 7")`), and `grid.assumptions` lists what the file left open and
the import filled in. `grid.four_wire(10.0)` builds such a grid's low-voltage part four-wire (TN-C-S,
10 Ω at each customer), so single-phase loads raise the neutral; `solution.u_neutral_pu(node)` and
`solution.loading(line, "to", "n")` read a customer's voltage and a cable's neutral. A pandapower network in memory loads
in one call too, and gridflow stands in for
`pandapower.runpp`, its time series and its `calc_sc`, writing the same result tables:

```py
import gridflow.pandapower as gpp

gpp.runpp(net)  # net.res_bus, net.res_line, net.res_trafo, …
gpp.runpp(net, enforce_q_lims=True)  # generators within their reactive limits
results = gpp.run_timeseries(net, profiles)  # results["res_bus.vm_pu"]: steps × buses
gpp.calc_sc(net, case="max", ip=True)  # net.res_bus_sc: IEC 60909 at every bus
grid = gridflow.Grid.from_pandapower(net)  # node ids are bus indices; storage is a battery
```

The package installs a `gridflow` command for the shell:

```sh
gridflow solve feeder.json                       # node voltages as a table
gridflow solve grid.json --batch year.json -o nodes.csv   # Power Grid Model batch update
gridflow hosting-capacity feeder.json --max-change 0.03 -f json
gridflow contingencies grid.json --violated      # outages that break a limit
gridflow envelopes grid.json --batch day.json    # operating envelopes per step
gridflow check grid.json                         # every problem with its fix
```

Wheels are abi3 for CPython 3.11 and later; NumPy is the only dependency, pandas and
polars are optional. A grid that cannot be loaded or solved raises `gridflow.Error` with
`kind` and `problems`, each naming the element, the field and the fix.

**[Documentation](https://hupe1980.github.io/gridflow/)**

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option.
