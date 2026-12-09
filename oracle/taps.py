"""Tap regulation oracle: Power Grid Model's automatic tap changing on MV/LV grids.

Run: uv run --project oracle python oracle/taps.py
Writes tests/data/oracle/taps_<case>.input.json (Power Grid Model input with a
transformer_tap_regulator) and taps_<case>.expected.json: per strategy the chosen tap positions
and node u_pu; for the batch case also taps_batch.update.json and per scenario answers.
Cases: a single regulator with a band three steps wide (every strategy), line-drop
compensation, a reversed tap range, an unbalanced grid (asymmetric), an HV/MV + MV/LV
cascade, and a batch of load profiles. Power Grid Model is a black box.
"""

from __future__ import annotations

import json

import numpy as np
from generate import OUT, Builder, mv_lv, transformer
from power_grid_model import CalculationMethod, ComponentType as C, DatasetType, PowerGridModel, initialize_array
from power_grid_model.enum import TapChangingStrategy as T
from power_grid_model.utils import json_serialize

STRATEGIES = {"band": T.any_valid_tap, "lowest": T.min_voltage_tap, "highest": T.max_voltage_tap}
TAP = dict(tap_pos=0, tap_min=-5, tap_max=5, tap_size=250.0)


def regulate(b: Builder, transformer_id: int, u_set: float, u_band: float, **kw) -> int:
    return b.add("transformer_tap_regulator", regulated_object=transformer_id, status=1, control_side=1,
                 u_set=u_set, u_band=u_band, line_drop_compensation_r=kw.get("r", 0.0),
                 line_drop_compensation_x=kw.get("x", 0.0))


def lv_transformer(b: Builder) -> int:
    return int(b.rows["transformer"][0]["id"])


def solve(data: dict, symmetric: bool, strategy, update: dict | None = None) -> dict:
    return PowerGridModel(data).calculate_power_flow(
        symmetric=symmetric, error_tolerance=1e-12, max_iterations=50,
        calculation_method=CalculationMethod.newton_raphson, tap_changing_strategy=strategy, update_data=update)


def answer(out: dict) -> dict:
    nodes, regs = out[C.node], out[C.transformer_tap_regulator]
    u_pu = nodes["u_pu"]
    if u_pu.ndim > (1 if nodes["id"].ndim == 1 else 2):
        u_pu = u_pu.mean(axis=-1)  # asymmetric: mean of the phases
    return {"node_id": nodes["id"].tolist(), "u_pu": u_pu.tolist(), "regulator_id": regs["id"].tolist(),
            "tap_pos": regs["tap_pos"].tolist()}


def case(name: str, b: Builder, symmetric: bool = True, strategies=STRATEGIES) -> None:
    data = b.data()
    (OUT / f"taps_{name}.input.json").write_text(json_serialize(data, dataset_type=DatasetType.input) + "\n")
    out = {"symmetric": symmetric}
    for key, strategy in strategies.items():
        out[key] = answer(solve(data, symmetric, strategy))
    (OUT / f"taps_{name}.expected.json").write_text(json.dumps(out) + "\n")


def cascade() -> Builder:
    b = Builder()
    hv = b.node(110e3)
    b.add("source", node=hv, status=1, u_ref=1.03, u_ref_angle=0.0, sk=3e9, rx_ratio=0.1, z01_ratio=1.0)
    mv0 = b.node(10.5e3)
    hv_mv = transformer(b, hv, mv0, u1=110e3, u2=10.5e3, sn=40e6, uk=0.12, pk=150e3, i0=0.001, p0=20e3,
                        winding_from=1, winding_to=2, clock=5, tap_side=0, tap_pos=0, tap_min=-9, tap_max=9,
                        tap_size=1650.0)
    mv1 = b.node(10.5e3)
    b.line(mv0, mv1, 1.2, 1.0, 0.5e-6, i_n=600.0)
    b.add("sym_load", node=mv1, status=1, type=0, p_specified=8e6, q_specified=2e6)
    lv = b.node(400.0)
    mv_lv_id = transformer(b, mv1, lv, **TAP)
    end = b.node(400.0)
    b.line(lv, end, 0.1, 0.05, i_n=400.0)
    b.add("sym_load", node=end, status=1, type=0, p_specified=150e3, q_specified=20e3)
    regulate(b, hv_mv, 10.3e3, 300.0)
    regulate(b, mv_lv_id, 400.0, 30.0)
    return b


def batch() -> None:
    b = mv_lv(31, False, **TAP)
    regulate(b, lv_transformer(b), 400.0, 20.0)
    data = b.data()
    loads = data[C.sym_load]
    n = 24
    update = initialize_array(DatasetType.update, C.sym_load, (n, len(loads)))
    update["id"] = loads["id"]
    scale = 0.2 + 2.6 * np.arange(n) / n
    update["p_specified"] = loads["p_specified"][None, :] * scale[:, None]
    update["q_specified"] = loads["q_specified"][None, :] * scale[:, None]
    (OUT / "taps_batch.input.json").write_text(json_serialize(data, dataset_type=DatasetType.input) + "\n")
    (OUT / "taps_batch.update.json").write_text(
        json_serialize({C.sym_load: update}, dataset_type=DatasetType.update) + "\n")
    out = {"symmetric": True, "band": answer(solve(data, True, T.any_valid_tap, {C.sym_load: update}))}
    (OUT / "taps_batch.expected.json").write_text(json.dumps(out) + "\n")


def main() -> None:
    b = mv_lv(21, False, **TAP)
    regulate(b, lv_transformer(b), 400.0, 30.0)
    case("single", b)
    b = mv_lv(22, False, **TAP)
    regulate(b, lv_transformer(b), 400.0, 20.0, r=0.02, x=0.01)
    case("ldc", b)
    b = mv_lv(23, False, tap_pos=0, tap_min=5, tap_max=-5, tap_size=250.0)
    regulate(b, lv_transformer(b), 400.0, 30.0)
    case("reversed", b)
    b = mv_lv(24, True, **TAP)
    regulate(b, lv_transformer(b), 400.0, 20.0)
    case("asym", b, symmetric=False)
    case("cascade", cascade())
    batch()


if __name__ == "__main__":
    main()
