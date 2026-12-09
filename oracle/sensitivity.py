"""Sensitivity oracle: central differences of Power Grid Model power flows.

Run: uv run --project oracle python oracle/sensitivity.py
Reads the Power Grid Model inputs hc_mv_lv (symmetric) and mv_lv_unbalanced (asymmetric)
in tests/data/oracle and writes sens_<case>.expected.json: per site node and per watt and
var consumed there, the derivative of every phase voltage (V, phase to earth: the grids have
no neutral) and every branch loading.

A probe load per site is zero except in its own scenarios, ±h with h = 10 W at 400 V scaled
with the voltage level, spread evenly over the phases. Loading is current over
rated current on both tools' terms: the line's i_n (the larger end, the worst phase), the
transformer's rated current per side. Power flows run to 1e-12. Power Grid Model is a black
box. Central differences at h and h/2 are combined by Richardson extrapolation
(Richardson 1911, Phil. Trans. R. Soc. A 210).
"""

from __future__ import annotations

import json
import math

import numpy as np
from generate import OUT
from power_grid_model import ComponentType as C
from power_grid_model import DatasetType, LoadGenType, PowerGridModel, initialize_array
from power_grid_model.utils import json_deserialize

CASES = [("hc_mv_lv", False), ("mv_lv_unbalanced", True)]


def state(data: dict, out: dict, asym: bool, k: int) -> tuple[list[float], list[float]]:
    """Phase voltages (V) per node and phase, and loadings per line then transformer."""
    nodes = out[C.node]
    u = nodes["u"][k]
    phase = (u.reshape(-1) if asym else u / math.sqrt(3)).tolist()
    worst = (lambda x: x.max(axis=-1)) if asym else (lambda x: x)
    line = data[C.line]
    loading = [max(float(worst(out[C.line]["i_from"][k])[j]), float(worst(out[C.line]["i_to"][k])[j])) / line["i_n"][j]
               for j in range(len(line))]
    for j, t in enumerate(data[C.transformer]):
        rated = [t["sn"] / (math.sqrt(3) * u) for u in (t["u1"], t["u2"])]
        loading.append(max(float(worst(out[C.transformer]["i_from"][k])[j]) / rated[0],
                           float(worst(out[C.transformer]["i_to"][k])[j]) / rated[1]))
    return phase, loading


def study(name: str, asym: bool) -> dict:
    data = json_deserialize((OUT / f"{name}.input.json").read_text())
    source_nodes = set(data[C.source]["node"].tolist())
    sites = [int(n) for n in data[C.node]["id"] if int(n) not in source_nodes]
    u_rated = {int(n["id"]): float(n["u_rated"]) for n in data[C.node]}
    first = 1 + max(int(a["id"].max()) for a in data.values() if len(a))
    kind = C.asym_load if asym else C.sym_load
    n = len(sites)
    probe = initialize_array(DatasetType.input, kind, n)
    probe["id"], probe["node"], probe["status"] = np.arange(first, first + n), sites, 1
    probe["type"] = LoadGenType.const_power
    probe["p_specified"], probe["q_specified"] = 0.0, 0.0
    data[kind] = np.concatenate([data[kind], probe]) if kind in data else probe
    model = PowerGridModel(data)
    # Scenarios per site: ±P and ±Q at h, then at h/2.
    steps = [(a * f, b * f) for f in (1.0, 0.5) for a, b in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]]
    m = len(steps)
    update = initialize_array(DatasetType.update, kind, (m * n, n))
    update["id"] = probe["id"][None, :]
    h = np.array([10.0 * u_rated[s] / 400.0 for s in sites])
    zero = np.zeros((m * n, n, 3)) if asym else np.zeros((m * n, n))
    p, q = zero.copy(), zero.copy()
    for k, site in enumerate(range(n)):
        for j, (a, b) in enumerate(steps):
            share = h[site] * (np.ones(3) / 3 if asym else 1.0)
            p[m * k + j, site] = a * share
            q[m * k + j, site] = b * share
    update["p_specified"], update["q_specified"] = p, q
    calc = model.calculate_power_flow(update_data={kind: update}, error_tolerance=1e-12,
                                      symmetric=not asym, max_iterations=50)
    out = {"case": name, "asymmetric": asym, "node": data[C.node]["id"].tolist(),
           "branch": data[C.line]["id"].tolist() + data[C.transformer]["id"].tolist(), "sites": []}
    for k, site in enumerate(sites):
        s = [state(data, calc, asym, m * k + j) for j in range(m)]

        def diff(a: int, key: int) -> list[float]:
            # Richardson: (4·D(h/2) − D(h))/3 cancels the h² term of the central difference.
            full = [(x - y) / (2 * h[k]) for x, y in zip(s[a][key], s[a + 1][key])]
            half = [(x - y) / h[k] for x, y in zip(s[a + 4][key], s[a + 5][key])]
            return [(4 * y - x) / 3 for x, y in zip(full, half)]

        out["sites"].append({"node": site, "du_dp": diff(0, 0), "du_dq": diff(2, 0),
                             "dloading_dp": diff(0, 1), "dloading_dq": diff(2, 1)})
    return out


def main() -> None:
    for name, asym in CASES:
        result = study(name, asym)
        (OUT / f"sens_{name}.expected.json").write_text(json.dumps(result) + "\n")
        print(name, len(result["sites"]), "sites")


if __name__ == "__main__":
    main()
