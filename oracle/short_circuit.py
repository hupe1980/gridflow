"""Short-circuit oracle: Power Grid Model's IEC 60909 calculation on grids prepared for it.

Run: uv run --project oracle python oracle/short_circuit.py
Writes tests/data/oracle/sc_<case>.input.json (Power Grid Model input) and
sc_<case>.expected.json: per voltage scaling (max, min) and fault (node, kind, conductors,
fault impedance) the magnitudes of the fault currents per faulted conductor.

Power Grid Model places the equivalent voltage source at the sources and keeps shunts, line
capacitance and magnetising branches. The grids here have none of these, nominal transformer
ratios and one voltage factor for all nodes, so both tools solve the same equations. The
transformer correction K_T is switched off on the gridflow side. Power Grid Model is a black
box.
"""

from __future__ import annotations

import json

import numpy as np
from generate import OUT, Builder, transformer
from power_grid_model import ComponentType as C
from power_grid_model import DatasetType, PowerGridModel, initialize_array
from power_grid_model.enum import FaultPhase as P
from power_grid_model.enum import FaultType as F
from power_grid_model.enum import ShortCircuitVoltageScaling as S
from power_grid_model.utils import json_serialize

# gridflow kind, earthed, Power Grid Model type and phases with their conductors.
KINDS = [
    ("three_phase", F.three_phase, [(P.abc, "abc")]),
    ("two_phase", F.two_phase, [(P.bc, "bc"), (P.ac, "ca"), (P.ab, "ab")]),
    ("two_phase_earth", F.two_phase_to_ground, [(P.bc, "bc"), (P.ac, "ca"), (P.ab, "ab")]),
    ("phase_earth", F.single_phase_to_ground, [(P.a, "a"), (P.b, "b"), (P.c, "c")]),
]
PHASE = {"a": 0, "b": 1, "c": 2}


def lines(b: Builder, rng: np.random.Generator, root: int, n: int, u: float, r: float, x: float, span) -> list[int]:
    nodes = [root]
    for _ in range(n):
        parent = nodes[int(rng.integers(0, len(nodes)))]
        node = b.node(u)
        length = rng.uniform(*span)
        b.line(parent, node, r * length, x * length, r0=2.5 * r * length, x0=3.2 * x * length)
        nodes.append(node)
    return nodes


def mv_lv(**group: int) -> tuple[Builder, list[int]]:
    rng = np.random.default_rng(61)
    b = Builder()
    mv0, mv1 = b.node(10.5e3), b.node(10.5e3)
    b.add("source", node=mv0, status=1, u_ref=1.0, u_ref_angle=0.0, sk=250e6, rx_ratio=0.1, z01_ratio=1.0)
    b.line(mv0, mv1, 0.64, 0.76, r0=1.9, x0=2.6)
    lv = b.node(400.0)
    transformer(b, mv1, lv, u2=400.0, i0=0.0, p0=0.0, **group)
    nodes = lines(b, rng, lv, 10, 400.0, 0.206, 0.080, (0.03, 0.15))
    return b, [mv0, mv1, *nodes]


def lv() -> tuple[Builder, list[int]]:
    rng = np.random.default_rng(62)
    b = Builder()
    root = b.node(400.0)
    b.add("source", node=root, status=1, u_ref=1.0, u_ref_angle=0.0, sk=15e6, rx_ratio=0.3, z01_ratio=1.0)
    return b, lines(b, rng, root, 9, 400.0, 0.320, 0.083, (0.02, 0.10))


def mv_mesh() -> tuple[Builder, list[int]]:
    rng = np.random.default_rng(63)
    b = Builder()
    nodes = [b.node(20e3) for _ in range(10)]
    b.add("source", node=nodes[0], status=1, u_ref=1.0, u_ref_angle=0.0, sk=400e6, rx_ratio=0.1, z01_ratio=1.0)
    b.add("source", node=nodes[6], status=1, u_ref=1.0, u_ref_angle=0.0, sk=120e6, rx_ratio=0.2, z01_ratio=1.2)
    for i in range(1, 10):
        length = rng.uniform(0.5, 3.0)
        b.line(nodes[i - 1], nodes[i], 0.125 * length, 0.11 * length, r0=0.4 * length, x0=0.35 * length)
    b.line(nodes[9], nodes[0], 0.4, 0.35, r0=1.2, x0=1.1)  # close the ring
    return b, nodes


def solve(b: Builder, sites: list[int], scaling: str, impedances: list[tuple[float, float]]) -> list[dict]:
    data = b.data()
    faults = [(node, kind, ftype, phase, terminals, rf, xf)
              for node in sites for kind, ftype, choices in KINDS for phase, terminals in choices
              for rf, xf in impedances]
    fault = initialize_array(DatasetType.input, C.fault, 1)
    fault["id"], fault["status"], fault["fault_object"] = b.id(), 1, sites[0]
    fault["fault_type"], fault["fault_phase"], fault["r_f"], fault["x_f"] = F.three_phase, P.abc, 0.0, 0.0
    data[C.fault] = fault
    update = initialize_array(DatasetType.update, C.fault, (len(faults), 1))
    update["id"] = fault["id"][0]
    for k, (node, _, ftype, phase, _, rf, xf) in enumerate(faults):
        update["fault_object"][k], update["fault_type"][k], update["fault_phase"][k] = node, ftype, phase
        update["r_f"][k], update["x_f"][k] = rf, xf
    voltage = S.maximum if scaling == "max" else S.minimum
    out = PowerGridModel(data).calculate_short_circuit(update_data={C.fault: update}, short_circuit_voltage_scaling=voltage)
    i_f = out[C.fault]["i_f"][:, 0, :]
    return [{"node": node, "kind": kind, "terminals": terminals, "r_f": rf, "x_f": xf,
             "current": [float(i_f[k, PHASE[t]]) for t in terminals]}
            for k, (node, kind, _, _, terminals, rf, xf) in enumerate(faults)]


def case(name: str, b: Builder, sites: list[int], scalings: list[str]) -> None:
    # A bolted fault as 1 nΩ: Power Grid Model 1.13 gives a different earth-fault current for
    # exactly 0 Ω at a source node whose z01_ratio is not 1, discontinuous in the fault impedance.
    impedances = [(1e-9, 0.0), (0.05, 0.02)]
    out = {s: solve(b, sites, s, impedances) for s in scalings}
    (OUT / f"sc_{name}.input.json").write_text(json_serialize(b.data(), dataset_type=DatasetType.input) + "\n")
    (OUT / f"sc_{name}.expected.json").write_text(json.dumps(out) + "\n")


def main() -> None:
    b, nodes = mv_lv()
    case("mv_lv", b, nodes, ["max"])  # c differs by level for minimum currents
    b, nodes = mv_lv(winding_from=0, winding_to=4, clock=5)
    case("yzn5", b, nodes, ["max"])
    b, nodes = lv()
    case("lv", b, nodes, ["max", "min"])
    b, nodes = mv_mesh()
    case("mv_mesh", b, nodes, ["max", "min"])


if __name__ == "__main__":
    main()
