"""Switching oracle: Power Grid Model batches that open branches.

Run: uv run --project oracle python oracle/contingency.py
Reads tests/data/oracle/<case>.input.json and writes n1_<case>.update.json (a Power Grid
Model batch update: scenario 0 the grid as given, then every line, link and transformer
opened on both sides, on the from side and on the to side, the loads scaled) and
n1_<case>.batch.json (per scenario node u_pu, u_angle, energized and branch loading;
symmetric and, where the grid has asymmetric data, asymmetric). Power Grid Model is a black
box.
"""

from __future__ import annotations

import json

import numpy as np
from generate import OUT
from power_grid_model import CalculationMethod, DatasetType, PowerGridModel, initialize_array
from power_grid_model.utils import json_deserialize, json_serialize

BRANCHES = ["line", "link", "transformer"]
SIDES = [(0, 0), (0, 1), (1, 0)]


def update(data: dict) -> dict:
    branches = [(c, int(i)) for c in BRANCHES if c in data for i in data[c]["id"]]
    count = 1 + len(SIDES) * len(branches)
    upd = {}
    for c in BRANCHES:
        if c not in data:
            continue
        arr = initialize_array(DatasetType.update, c, (count, len(data[c])))
        arr["id"] = data[c]["id"]
        arr["from_status"] = data[c]["from_status"]
        arr["to_status"] = data[c]["to_status"]
        upd[c] = arr
    for s, (f, t) in enumerate(SIDES):
        for j, (c, i) in enumerate(branches):
            k = 1 + s * len(branches) + j
            col = int(np.flatnonzero(data[c]["id"] == i)[0])
            upd[c]["from_status"][k, col] = f
            upd[c]["to_status"][k, col] = t
    loads = data["sym_load"] if "sym_load" in data else None
    if loads is not None:
        arr = initialize_array(DatasetType.update, "sym_load", (count, len(loads)))
        arr["id"] = loads["id"]
        scale = 0.5 + (np.arange(count) % 5)[:, None] * 0.25
        arr["p_specified"] = loads["p_specified"] * scale
        arr["q_specified"] = loads["q_specified"] * scale
        upd["sym_load"] = arr
    return upd


def solve(data: dict, upd: dict, symmetric: bool) -> dict:
    out = PowerGridModel(data).calculate_power_flow(
        symmetric=symmetric,
        error_tolerance=1e-12,
        max_iterations=50,
        calculation_method=CalculationMethod.newton_raphson,
        update_data=upd,
    )
    nodes = out["node"]
    u_pu = nodes["u_pu"] if symmetric else nodes["u_pu"].min(axis=-1)
    branches = {}
    for c in BRANCHES:
        if c in out and "loading" in out[c].dtype.names:
            branches[c] = {"id": out[c]["id"][0].tolist(), "loading": out[c]["loading"].tolist()}
    return {
        "node": {
            "id": nodes["id"][0].tolist(),
            "energized": nodes["energized"].tolist(),
            "u_pu": np.asarray(u_pu).tolist(),
            "u_angle": (nodes["u_angle"] if symmetric else nodes["u_angle"][..., 0]).tolist(),
        },
        "branches": branches,
    }


def case(name: str, asymmetric: bool) -> None:
    data = json_deserialize((OUT / f"{name}.input.json").read_text())
    upd = update(data)
    (OUT / f"n1_{name}.update.json").write_text(json_serialize(upd, dataset_type=DatasetType.update) + "\n")
    out = {"symmetric": solve(data, upd, True)}
    if asymmetric:
        out["asymmetric"] = solve(data, upd, False)
    (OUT / f"n1_{name}.batch.json").write_text(json.dumps(out) + "\n")


def main() -> None:
    case("mv_mesh", False)
    case("mv_lv_unbalanced", True)


if __name__ == "__main__":
    main()
