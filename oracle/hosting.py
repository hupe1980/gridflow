"""Hosting-capacity oracle: bisection over Power Grid Model power flows.

Run: uv run --project oracle python oracle/hosting.py
Writes tests/data/oracle/hc_<case>.input.json (Power Grid Model input) and
hc_<case>.expected.json: per study (direction, power factor) and candidate node the largest
power that keeps every node voltage within 0.9..1.1 pu and every branch loading at most 1,
with the binding limit and element.

The probe is a constant-power symmetric load per scenario (negative for generation). Loading
is current over rated current on both tools' terms: the line's i_n, the transformer's rated
current per side. Bisection runs 60 halvings, far below gridflow's tolerance. Power Grid
Model is a black box.
"""

from __future__ import annotations

import json
import math

import numpy as np
from generate import OUT, Builder, transformer
from power_grid_model import ComponentType as C
from power_grid_model import DatasetType, LoadGenType, PowerGridModel, initialize_array
from power_grid_model.utils import json_serialize

U_MIN, U_MAX, CAP, HALVINGS = 0.9, 1.1, 5e6, 60
STUDIES = [("generation", 1.0), ("generation", 0.95), ("load", 1.0)]


def grid() -> tuple[Builder, list[int]]:
    rng = np.random.default_rng(71)
    b = Builder()
    mv0, mv1 = b.node(10.5e3), b.node(10.5e3)
    b.add("source", node=mv0, status=1, u_ref=1.02, u_ref_angle=0.0, sk=250e6, rx_ratio=0.1, z01_ratio=1.0)
    b.line(mv0, mv1, 0.64, 0.76, i_n=400.0)
    lv = b.node(400.0)
    transformer(b, mv1, lv, u2=400.0, sn=400e3, uk=0.04, pk=4600.0)
    nodes = [lv]
    for _ in range(10):
        parent = nodes[int(rng.integers(0, len(nodes)))]
        node = b.node(400.0)
        length = rng.uniform(0.1, 0.35)
        b.line(parent, node, 0.206 * length, 0.080 * length, i_n=270.0)
        nodes.append(node)
    for node in nodes[1:]:
        b.add("sym_load", node=node, status=1, type=LoadGenType.const_power,
              p_specified=float(rng.uniform(2e3, 8e3)), q_specified=float(rng.uniform(0.0, 2e3)))
    return b, [mv1, lv, *nodes[1:]]


def margins(b: Builder, out: dict, scenarios: int, loading: bool = True) -> list[tuple[float, str, int]]:
    """Per scenario the largest violation (positive: violated), its limit and element;
    branch loading only with ``loading``."""
    rows = b.rows
    worst: list[tuple[float, str, int]] = [(-math.inf, "", -1)] * scenarios
    def take(k: int, value: float, limit: str, element: int) -> None:
        if value > worst[k][0]:
            worst[k] = (value, limit, element)
    nodes = out[C.node]
    for k in range(scenarios):
        for j, node_id in enumerate(nodes["id"][k]):
            u = nodes["u_pu"][k, j]
            take(k, u - U_MAX, "voltage_high", int(node_id))
            take(k, U_MIN - u, "voltage_low", int(node_id))
        if not loading:
            continue
        for j, row in enumerate(rows["line"]):
            i = max(out[C.line]["i_from"][k, j], out[C.line]["i_to"][k, j])
            take(k, i / row["i_n"] - 1.0, "loading", row["id"])
        for j, row in enumerate(rows["transformer"]):
            rated = [row["sn"] / (math.sqrt(3) * u) for u in (row["u1"], row["u2"])]
            i = max(out[C.transformer]["i_from"][k, j] / rated[0], out[C.transformer]["i_to"][k, j] / rated[1])
            take(k, i - 1.0, "loading", row["id"])
    return worst


def study(b: Builder, sites: list[int], direction: str, cos_phi: float) -> list[dict]:
    data = b.data()
    # One probe per candidate, zero except in its own scenario.
    n = len(sites)
    probe = initialize_array(DatasetType.input, C.sym_load, n)
    probe["id"], probe["node"], probe["status"] = np.arange(b.next_id, b.next_id + n), sites, 1
    probe["type"], probe["p_specified"], probe["q_specified"] = LoadGenType.const_power, 0.0, 0.0
    data[C.sym_load] = np.concatenate([data[C.sym_load], probe])
    model = PowerGridModel(data)
    sign = -1.0 if direction == "generation" else 1.0
    tan = math.sqrt(1.0 - cos_phi**2) / cos_phi

    def trial(powers: list[float]) -> list[tuple[float, str, int]]:
        update = initialize_array(DatasetType.update, C.sym_load, (n, n))
        update["id"] = probe["id"][None, :]
        update["p_specified"] = np.diag(sign * np.array(powers))
        update["q_specified"] = np.diag(np.array(powers) * tan)
        out = model.calculate_power_flow(update_data={C.sym_load: update}, continue_on_batch_error=True, error_tolerance=1e-12)
        result = margins(b, out, n)
        failed = set(model.batch_error.failed_scenarios) if model.batch_error else set()
        return [(math.inf, "not_converged", -1) if k in failed else m for k, m in enumerate(result)]

    lo, hi = [0.0] * n, [CAP] * n
    at_hi = trial(hi)
    capped = [m[0] <= 0.0 for m in at_hi]
    for _ in range(HALVINGS):
        mid = [(a + z) / 2 for a, z in zip(lo, hi)]
        for k, m in enumerate(trial(mid)):
            if m[0] <= 0.0:
                lo[k] = mid[k]
            else:
                hi[k], at_hi[k] = mid[k], m
    return [{"node": node, "p_w": CAP if capped[k] else lo[k],
             "limit": "max_power" if capped[k] else at_hi[k][1],
             "element": None if capped[k] else at_hi[k][2]}
            for k, node in enumerate(sites)]


def main() -> None:
    b, sites = grid()
    out = [{"direction": d, "cos_phi": pf, "nodes": study(b, sites, d, pf)} for d, pf in STUDIES]
    (OUT / "hc_mv_lv.input.json").write_text(json_serialize(b.data(), dataset_type=DatasetType.input) + "\n")
    (OUT / "hc_mv_lv.expected.json").write_text(json.dumps(out, indent=1) + "\n")
    for s in out:
        print(s["direction"], s["cos_phi"], [(n["node"], round(n["p_w"]), n["limit"], n["element"]) for n in s["nodes"]])


if __name__ == "__main__":
    main()
