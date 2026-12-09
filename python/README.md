# gridflow

[![PyPI](https://img.shields.io/pypi/v/gridflow)](https://pypi.org/project/gridflow/)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](https://github.com/hupe1980/gridflow#license)

**Power flow and state estimation for distribution grids: symmetric and three-phase
unbalanced, radial and meshed, three- and four-wire, from medium to low voltage, with Q(U)
and P(U) inverter control and on-load tap changers.** The Python package of the Rust
crate [`gridflow`](https://crates.io/crates/gridflow).

```sh
pip install gridflow  # Python 3.11+, wheels for Linux, macOS and Windows
```

```python
import numpy as np
import gridflow

grid = gridflow.load("feeder.json")  # gridflow JSON or Power Grid Model input
solution = grid.solve()
solution.u_pu(3)  # 0.9551 (per unit)
solution.nodes.to_pandas()  # one row per node terminal
solution.branches["loading"]  # NumPy arrays
grid.solve(taps="lowest").regulators  # tap positions chosen by tap regulators

p = np.linspace(60e3, 120e3, 8760)[:, None]  # a profile per load: (scenarios, loads)
batch = grid.solve_batch({"loads": {"id": [40], "p_w": p}})
batch.nodes["u_pu"]  # (scenarios, node rows)
batch.branches["loading"].max()  # highest loading over the year
batch.losses.sum() / 1e3  # energy lost in kWh (hourly scenarios)

estimate = gridflow.load("measured.json").estimate()  # from the grid's measurements
estimate.measurements.to_pandas()  # residuals; a normalized one above 3 is bad data
```

Wheels are abi3 for CPython 3.11 and later; NumPy is the only dependency, pandas and
polars are optional. A grid that cannot be loaded or solved raises `gridflow.Error` with
`kind` and `problems`, each naming the element, the field and the fix.

**[Documentation](https://hupe1980.github.io/gridflow/)**

## License

Licensed under either of Apache License, Version 2.0 or MIT license at your option.
