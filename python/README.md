# gridflow

[![PyPI](https://img.shields.io/pypi/v/gridflow)](https://pypi.org/project/gridflow/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/hupe1980/gridflow#license)

**Power flow for distribution grids in Rust and Python.** Solve balanced or
unbalanced three-phase networks, including four-wire feeders with an explicit
neutral. Estimate grid state, calculate fault currents and test hosting capacity.

```sh
pip install gridflow  # Python 3.11+, wheels for Linux, macOS and Windows
```

```python
import gridflow

grid = gridflow.example()  # built-in feeder, no file needed
solution = grid.solve()
print(f"{solution.u_pu(3):.4f} pu")  # 0.9551 pu
solution.loading(30, "to")  # one conductor of line 30 over its rating
solution.nodes["u_pu"]  # one row per node terminal
solution.branches["loading"]  # NumPy arrays
grid.solve(taps="lowest").regulators  # tap positions chosen by tap regulators
```

## Time series

```python
import numpy as np
import gridflow

grid = gridflow.example()
p = np.linspace(60e3, 120e3, 8760)[:, None]  # a profile per load: (scenarios, loads)
batch = grid.solve_batch({"loads": {"id": [40], "p_w": p}})
batch.nodes["u_pu"]  # (scenarios, node rows)
assert batch.ok.all()
np.nanmax(batch.branches["loading"])  # highest loading among rated branches
batch.losses.sum() / 1e3  # energy lost in kWh (hourly scenarios)
open_line = np.array([[1.0], [0.0]])  # line 30 closed, then open: (scenarios, branches)
switching = {"branches": {"id": [30], "status": open_line}}
grid.solve_batch(switching).nodes["energized"]  # scenarios × node rows
assert grid.envelopes(switching, nodes=[3])["export_limit"][1] == "unsupplied"

# Validate the full input once, then solve only as far as you read.
for start, part in grid.solve_batch_chunks({"loads": {"id": [40], "p_w": p}}):
    for k in np.flatnonzero(~part.ok):
        print(start + k, part.error(int(k)))
    loading = part.loadings()["loading"]  # skip full branch and appliance flows
    if np.isfinite(loading).any():
        print(start, np.nanmax(loading))
    v = part.voltages()  # skip the full phasor table
    supplied = v["energized"] & (v["terminal"] != "n")
    if supplied.any():
        print(start, v["u_neutral_pu"][supplied].min())
```

## Vary inverter ratings

Set `sn_va` in VA for Q(U) or cos φ(P). Each column belongs to one generator.
Use `None` for the grid rating and status 0 before installation. VDE Q(U)
scales its reactive limit with the rating. Supply `q_max_var` to override it.

```python
import gridflow

grid = gridflow.Grid.from_json("""{
    "nodes": [{"id": 1, "u_rated_v": 400}],
    "sources": [{"id": 2, "node": 1, "u_ref_pu": 1.08}],
    "generators": [{"id": 50, "node": 1, "sn_va": 6000, "p_w": 2500,
        "control": {"mode": "vde_4105_2026_q_u", "q_max_var": 1800}}]
}""")
batch = grid.solve_batch({"generators": {"id": [50], "sn_va": [[4000], [None], [10000]]}})
assert batch.ok.all()
print(batch.appliances["q"][:, batch.appliances["id"] == 50])  # −1200, −1800, −3000 var
```

## State estimation

```python
import gridflow

measured = gridflow.example("measured")
estimate = measured.estimate(held_out=[51])  # keep meter 51 out of the fit
estimate.held_out  # its voltage error: count, mean_abs_v, rms_v, max_abs_v
estimate.measurements  # residuals and normalized residuals
estimate.bad_data(0.99)  # chi-square test and the worst reading; nothing is dropped

readings = {"measurements": {"id": [51], "value": [[220], [221], [219]]}}
for start, part in measured.estimate_batch_chunks(readings, chunk_size=2):
    ok = part.ok
    for k, objective in enumerate(part.objective):
        print(start + k, objective if ok[k] else part.error(k))
```

Unmetered transformer taps, from one snapshot or once from a recorded series, are in the
[estimation guide](https://hupe1980.github.io/gridflow/docs/estimation/#tap-positions).

[Study guides](https://hupe1980.github.io/gridflow/docs/) cover short circuits,
hosting capacity, operating envelopes, N-1 outages, sensitivities and simulation.
Use `gridflow.example("substation")` for a tap regulator and battery.
Convert tables with `solution.nodes.to_pandas()` or `solution.nodes.to_polars()`
when the corresponding package is installed.

## Import a network

`gridflow.load` opens Power Grid Model and pandapower JSON, MATPOWER case files, CGMES 2.4.15 and
3.0 models (folders, zip archives, XML) and SimBench CSV tables, without pandapower installed.
`grid.names` keeps the file's names (`grid.id("load", "House 7")`) and `grid.assumptions` lists what
the import filled in. `grid.four_wire(10.0)` builds a grid's low-voltage part four-wire (TN-C-S,
10 Ω at each customer), so single-phase loads raise the neutral. gridflow also stands in for
`pandapower.runpp`, its time series and its `calc_sc`, writing the same result tables:

```py
import gridflow
import gridflow.pandapower as gpp

gpp.runpp(net)  # net.res_bus, net.res_line, net.res_trafo, …
gpp.runpp(net, enforce_q_lims=True)  # generators within their reactive limits
results = gpp.run_timeseries(net, profiles)  # results["res_bus.vm_pu"]: steps × buses
gpp.calc_sc(net, case="max", ip=True)  # net.res_bus_sc: IEC 60909 at every bus
grid = gridflow.Grid.from_pandapower(net)  # node ids are bus indices; storage is a battery
```

## Command line

```sh
gridflow example > feeder.json                   # save in a new directory
gridflow solve feeder.json                       # node voltages as a table
gridflow solve grid.json --profiles profiles.json --table appliances  # native arrays, null keeps grid values
gridflow solve grid.json --batch year.json --table voltages -o voltages.csv   # Power Grid Model batch update
gridflow hosting-capacity feeder.json --max-change 0.03 -f json
gridflow contingencies grid.json --violated      # outages that break a limit
gridflow envelopes grid.json --batch day.json    # operating envelopes per step
gridflow check grid.json                         # every problem with its fix
gridflow estimate grid.json --taps --table taps  # estimated transformer taps
```

Wheels are abi3 for CPython 3.11 and later; NumPy is the only dependency, pandas and
polars are optional. A grid that cannot be loaded or solved raises `gridflow.Error` with
`kind` and `problems`, each naming the element, the field and the fix.

**[Documentation](https://hupe1980.github.io/gridflow/)**

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option.
