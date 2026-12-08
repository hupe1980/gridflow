"""State estimation oracle: an MV/LV grid with noisy sensors, estimated by Power Grid Model.

Run: uv run --project oracle python oracle/estimation.py
Writes tests/data/oracle/se_<case>.input.json (Power Grid Model input with sensors) and
se_<case>.estimate.json (Power Grid Model's Newton-Raphson state estimate: node u_pu, u_angle).
The symmetric case gives power_sigma, the asymmetric ones p_sigma and q_sigma per phase;
se_asym_exact has no measurement errors. Sensors: voltage at the MV source node, the transformer secondary and a few LV nodes; power
of every load, generator and source, and of the transformer's from side; values from Power
Grid Model's power flow plus seeded Gaussian errors. Power Grid Model is a black box.
"""

from __future__ import annotations

import json

import numpy as np
from generate import OUT, Builder, mv_lv
from power_grid_model import CalculationMethod, ComponentType as C, DatasetType, PowerGridModel
from power_grid_model.utils import json_serialize


def power_sensor(b: Builder, prefix: str, symmetric: bool, sigma: float, **values) -> None:
    shape = np.shape(values["p_measured"])
    if symmetric:
        b.add(f"{prefix}_power_sensor", power_sigma=sigma, **values)
    else:
        b.add(f"{prefix}_power_sensor", p_sigma=np.full(shape, sigma), q_sigma=np.full(shape, sigma), **values)


def sensors(b: Builder, pf: dict, symmetric: bool, rng: np.random.Generator, noise: float) -> None:
    prefix = "sym" if symmetric else "asym"
    nodes = pf[C.node]
    lv = [i for i, u in zip(nodes["id"], b.data()[C.node]["u_rated"]) if u < 1e3]
    watched = [nodes["id"][0]] + lv[:1] + lv[5::7]
    for node in watched:
        k = int(np.flatnonzero(nodes["id"] == node)[0])
        u = np.asarray(nodes["u"][k])
        sigma = 0.002 * float(np.max(u))
        b.add(f"{prefix}_voltage_sensor", measured_object=int(node), u_sigma=sigma, u_measured=u + noise * rng.normal(0, sigma, u.shape))
    for component, terminal in [(C.sym_load, 4), (C.asym_load, 4), (C.sym_gen, 5), (C.source, 2)]:
        if component not in pf:
            continue
        out = pf[component]
        for k, obj in enumerate(out["id"]):
            p, q = np.asarray(out["p"][k]), np.asarray(out["q"][k])
            sigma = max(0.01 * float(np.max(np.hypot(p, q))), 50.0)
            power_sensor(b, prefix, symmetric, sigma, measured_object=int(obj), measured_terminal_type=terminal,
                         p_measured=p + noise * rng.normal(0, sigma, p.shape), q_measured=q + noise * rng.normal(0, sigma, q.shape))
    t = pf[C.transformer]
    p, q = np.asarray(t["p_from"][0]), np.asarray(t["q_from"][0])
    sigma = 0.005 * float(np.max(np.hypot(p, q)))
    power_sensor(b, prefix, symmetric, sigma, measured_object=int(t["id"][0]), measured_terminal_type=0,
                 p_measured=p + noise * rng.normal(0, sigma, p.shape), q_measured=q + noise * rng.normal(0, sigma, q.shape))


def case(name: str, seed: int, symmetric: bool, noise: float = 1.0) -> None:
    b = mv_lv(seed, not symmetric)
    pf = PowerGridModel(b.data()).calculate_power_flow(symmetric=symmetric, error_tolerance=1e-12, max_iterations=50,
                                                      calculation_method=CalculationMethod.newton_raphson)
    sensors(b, pf, symmetric, np.random.default_rng(seed + 100), noise)
    data = b.data()
    (OUT / f"se_{name}.input.json").write_text(json_serialize(data, dataset_type=DatasetType.input) + "\n")
    est = PowerGridModel(data).calculate_state_estimation(symmetric=symmetric, error_tolerance=1e-10, max_iterations=50,
                                                          calculation_method=CalculationMethod.newton_raphson)
    nodes = est[C.node]
    answer = {"node": {"id": nodes["id"].tolist(), "u_pu": nodes["u_pu"].tolist(), "u_angle": nodes["u_angle"].tolist()},
              "truth": {"u_pu": pf[C.node]["u_pu"].tolist(), "u_angle": pf[C.node]["u_angle"].tolist()}}
    (OUT / f"se_{name}.estimate.json").write_text(json.dumps(answer) + "\n")


def main() -> None:
    case("sym", 11, True)
    case("asym", 12, False)
    case("asym_exact", 12, False, noise=0.0)


if __name__ == "__main__":
    main()
