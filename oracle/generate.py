"""Generate oracle grids and Power Grid Model answers for gridflow's tests.

Run: uv run --project oracle python oracle/generate.py
Writes tests/data/oracle/<case>.input.json (Power Grid Model input), <case>.answer.json
(Power Grid Model results, symmetric and asymmetric) and, for batch cases,
<case>.update.json and <case>.batch.json. The grids are generated here (seeded); Power Grid
Model is used only as a black box.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from power_grid_model import (
    CalculationMethod,
    ComponentType as C,
    DatasetType,
    LoadGenType,
    PowerGridModel,
    initialize_array,
)
from power_grid_model.utils import json_serialize

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "oracle"


class Builder:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {}
        self.next_id = 1

    def id(self) -> int:
        i = self.next_id
        self.next_id += 1
        return i

    def add(self, component: str, **values) -> int:
        values.setdefault("id", self.id())
        self.rows.setdefault(component, []).append(values)
        return values["id"]

    def node(self, u: float) -> int:
        return self.add("node", u_rated=u)

    def line(self, a: int, b: int, r: float, x: float, c: float = 0.0, **kw) -> int:
        defaults = dict(from_status=1, to_status=1, tan1=0.0, r0=3 * r, x0=3 * x, c0=0.6 * c, tan0=0.0, i_n=300.0)
        defaults.update(kw)
        return self.add("line", from_node=a, to_node=b, r1=r, x1=x, c1=c, **defaults)

    def data(self) -> dict:
        out = {}
        for component, rows in self.rows.items():
            arr = initialize_array(DatasetType.input, component, len(rows))
            for i, row in enumerate(rows):
                for k, v in row.items():
                    arr[k][i] = v
            out[component] = arr
        return out


def transformer(b: Builder, a: int, z: int, **kw) -> int:
    t = dict(
        from_status=1, to_status=1, u1=10.5e3, u2=420.0, sn=630e3, uk=0.06, pk=6000.0, i0=0.003, p0=800.0,
        winding_from=2, winding_to=1, clock=5, tap_side=0, tap_pos=0, tap_min=-2, tap_max=2, tap_nom=0, tap_size=250.0,
    )
    t.update(kw)
    return b.add("transformer", from_node=a, to_node=z, **t)


def lv_tree(b: Builder, rng: np.random.Generator, root: int, n: int, unbalanced: bool) -> list[int]:
    nodes = [root]
    for _ in range(n):
        parent = nodes[int(rng.integers(0, len(nodes)))]
        node = b.node(400.0)
        length = rng.uniform(0.02, 0.12)
        b.line(parent, node, 0.206 * length, 0.080 * length, 260e-9 * length, i_n=270.0)
        nodes.append(node)
        p = rng.uniform(2e3, 12e3)
        if unbalanced and rng.random() < 0.6:
            share = rng.dirichlet([1.0, 1.0, 1.0])
            b.add("asym_load", node=node, status=1, type=LoadGenType.const_power, p_specified=list(p * share), q_specified=list(0.2 * p * share))
        else:
            kind = [LoadGenType.const_power, LoadGenType.const_current, LoadGenType.const_impedance][int(rng.integers(0, 3))]
            b.add("sym_load", node=node, status=1, type=kind, p_specified=p, q_specified=0.25 * p)
    return nodes


def mv_lv(seed: int, unbalanced: bool, **trafo) -> Builder:
    rng = np.random.default_rng(seed)
    b = Builder()
    mv0 = b.node(10.5e3)
    mv1 = b.node(10.5e3)
    b.add("source", node=mv0, status=1, u_ref=1.02, u_ref_angle=0.0, sk=200e6, rx_ratio=0.1, z01_ratio=1.0)
    b.line(mv0, mv1, 0.32, 0.38, 0.25e-6, i_n=400.0)
    lv = b.node(400.0)
    transformer(b, mv1, lv, **trafo)
    nodes = lv_tree(b, rng, lv, 30, unbalanced)
    b.add("sym_gen", node=nodes[-1], status=1, type=LoadGenType.const_power, p_specified=25e3, q_specified=0.0)
    b.add("shunt", node=nodes[5], status=1, g1=0.0, b1=0.002, g0=0.0, b0=0.002)
    return b


def mv_mesh(seed: int) -> Builder:
    rng = np.random.default_rng(seed)
    b = Builder()
    nodes = [b.node(20e3) for _ in range(24)]
    b.add("source", node=nodes[0], status=1, u_ref=1.03, u_ref_angle=0.0, sk=500e6, rx_ratio=0.1, z01_ratio=1.0)
    b.add("source", node=nodes[12], status=1, u_ref=1.01, u_ref_angle=-0.02, sk=150e6, rx_ratio=0.15, z01_ratio=1.0)
    for i in range(1, 24):
        length = rng.uniform(0.5, 3.0)
        b.line(nodes[i - 1], nodes[i], 0.125 * length, 0.11 * length, 0.3e-6 * length, i_n=350.0)
    b.line(nodes[23], nodes[0], 0.4, 0.35, 0.8e-6)  # close the ring
    b.line(nodes[5], nodes[17], 0.6, 0.5, 1e-6, to_status=0)  # open end
    extra = b.node(20e3)
    b.add("link", from_node=nodes[8], to_node=extra, from_status=1, to_status=1)
    b.line(extra, nodes[20], 0.5, 0.45, 0.9e-6)
    bus = b.node(20e3)
    b.add("link", from_node=extra, to_node=bus, from_status=1, to_status=1)
    b.add("link", from_node=bus, to_node=nodes[9], from_status=1, to_status=1)  # a loop of links
    island = b.node(20e3)
    b.line(island, b.node(20e3), 0.2, 0.2)
    b.add("sym_load", node=island, status=1, type=LoadGenType.const_power, p_specified=1e5, q_specified=0.0)
    for n in nodes[1:]:
        p = rng.uniform(0.1e6, 0.6e6)
        b.add("sym_load", node=n, status=1, type=LoadGenType.const_power, p_specified=p, q_specified=0.3 * p)
    b.add("sym_load", node=bus, status=1, type=LoadGenType.const_power, p_specified=4e5, q_specified=1e5)
    b.add("sym_gen", node=nodes[15], status=1, type=LoadGenType.const_power, p_specified=1.5e6, q_specified=-2e5)
    b.add("shunt", node=nodes[3], status=1, g1=1e-5, b1=-5e-4, g0=1e-5, b0=-5e-4)
    b.add("sym_load", node=nodes[4], status=0, type=LoadGenType.const_power, p_specified=9e6, q_specified=0.0)
    return b


def asym_lines(seed: int) -> Builder:
    rng = np.random.default_rng(seed)
    b = Builder()
    mv = b.node(10.5e3)
    b.add("source", node=mv, status=1, u_ref=1.0, u_ref_angle=0.0, sk=100e6, rx_ratio=0.1, z01_ratio=1.0)
    lv = b.node(400.0)
    transformer(b, mv, lv, uk=0.04, pk=4600.0, sn=400e3, i0=0.0, p0=0.0)
    prev = lv
    for k in range(6):
        node = b.node(400.0)
        length = 0.05 + 0.02 * k
        r, x, rm, xm = 0.206 * length, 0.08 * length, 0.05 * length, 0.07 * length
        row = dict(from_node=prev, to_node=node, from_status=1, to_status=1, i_n=250.0)
        for i, a in enumerate("abcn"):
            for j, c in enumerate("abcn"[: i + 1]):
                row[f"r_{a}{c}"] = r if i == j else rm
                row[f"x_{a}{c}"] = x if i == j else xm
        if k % 2:
            for i, a in enumerate("abc"):
                for c in "abc"[: i + 1]:
                    row[f"c_{a}{c}"] = 250e-9 * length if a == c else -40e-9 * length
        else:
            row.update(c0=150e-9 * length, c1=250e-9 * length)
        b.add("asym_line", **row)
        p = rng.uniform(3e3, 9e3, 3)
        b.add("asym_load", node=node, status=1, type=LoadGenType.const_power, p_specified=list(p), q_specified=list(0.3 * p))
        prev = node
    return b


def to_lists(output: dict) -> dict:
    keep = {
        "node": ["id", "energized", "u_pu", "u_angle", "u"],
        "line": ["id", "energized", "p_from", "q_from", "i_from", "p_to", "q_to", "i_to", "loading"],
        "asym_line": ["id", "energized", "p_from", "q_from", "i_from", "p_to", "q_to", "i_to", "loading"],
        "link": ["id", "energized", "p_from", "q_from", "i_from", "p_to", "q_to", "i_to"],
        "transformer": ["id", "energized", "p_from", "q_from", "i_from", "p_to", "q_to", "i_to", "loading"],
        "source": ["id", "energized", "p", "q"],
        "sym_load": ["id", "energized", "p", "q"],
        "asym_load": ["id", "energized", "p", "q"],
        "sym_gen": ["id", "energized", "p", "q"],
        "shunt": ["id", "energized", "p", "q"],
    }
    out = {}
    for component, arr in output.items():
        name = str(component)
        if name not in keep:
            continue
        out[name] = {k: np.asarray(arr[k]).tolist() for k in keep[name] if k in arr.dtype.names}
    return out


def solve(data: dict, symmetric: bool, update=None):
    model = PowerGridModel(data)
    return model.calculate_power_flow(
        symmetric=symmetric,
        error_tolerance=1e-12,
        max_iterations=50,
        calculation_method=CalculationMethod.newton_raphson,
        update_data=update,
        continue_on_batch_error=update is not None,
    )


def write(name: str, b: Builder, asymmetric: bool = True) -> dict:
    data = b.data()
    (OUT / f"{name}.input.json").write_text(json_serialize(data, dataset_type=DatasetType.input) + "\n")
    answer = {"symmetric": to_lists(solve(data, True))}
    if asymmetric:
        answer["asymmetric"] = to_lists(solve(data, False))
    (OUT / f"{name}.answer.json").write_text(json.dumps(answer) + "\n")
    return data


def regulated(q_max: float, seed: int) -> Builder:
    """A meshed 110 kV grid with four plants holding voltages, two of them at one node; NaN: no limits."""
    rng = np.random.default_rng(seed)
    b = Builder()
    nodes = [b.node(110e3) for _ in range(10)]
    b.add("source", node=nodes[0], status=1, u_ref=1.02, u_ref_angle=0.05, sk=3e9, rx_ratio=0.1, z01_ratio=1.5)
    for i, j in [(k, (k + 1) % 10) for k in range(10)] + [(2, 7), (4, 9)]:
        length = rng.uniform(15.0, 50.0)
        b.line(nodes[i], nodes[j], 0.12 * length, 0.39 * length, 9e-9 * length, i_n=600.0)
    for n in nodes[1:]:
        p = rng.uniform(5e6, 25e6)
        b.add("sym_load", node=n, status=1, type=LoadGenType.const_power, p_specified=p, q_specified=0.4 * p)
    plants = [
        (3, 30e6, 1.03, -q_max, q_max),
        (6, 20e6, 1.03, np.nan, np.nan),
        (8, 15e6, 1.0, -q_max / 2, q_max / 3),
        (8, 10e6, 1.0, -q_max, q_max),
    ]
    for node, p, u, q_min, q_max_ in plants:
        gen = b.add("sym_gen", node=nodes[node], status=1, type=LoadGenType.const_power, p_specified=p, q_specified=0.0)
        b.add("voltage_regulator", regulated_object=gen, status=1, u_ref=u, q_min=q_min, q_max=q_max_)
    return b


def batch(name: str, b: Builder, scenarios: int, seed: int) -> None:
    data = write(name, b, asymmetric=C.voltage_regulator not in b.data())
    rng = np.random.default_rng(seed)
    loads = data[C.sym_load]
    update = initialize_array(DatasetType.update, C.sym_load, (scenarios, len(loads)))
    update["id"] = loads["id"]
    scale = rng.uniform(0.2, 1.6, (scenarios, len(loads)))
    update["p_specified"] = loads["p_specified"] * scale
    update["q_specified"] = loads["q_specified"] * scale
    update["status"] = np.where(rng.random((scenarios, len(loads))) < 0.05, 0, 1)
    source = initialize_array(DatasetType.update, C.source, (scenarios, 1))
    source["id"] = data[C.source]["id"][0]
    source["u_ref"] = rng.uniform(0.97, 1.05, (scenarios, 1))
    upd = {C.sym_load: update, C.source: source}
    if C.voltage_regulator in data:
        regulators = data[C.voltage_regulator]
        at = {g["id"]: g["node"] for g in data[C.sym_gen]}
        held = initialize_array(DatasetType.update, C.voltage_regulator, (scenarios, len(regulators)))
        held["id"] = regulators["id"]
        points = {n: rng.uniform(0.99, 1.04, scenarios) for n in sorted(set(at.values()))}
        for k, g in enumerate(regulators["regulated_object"]):
            held["u_ref"][:, k] = points[at[g]]
        upd[C.voltage_regulator] = held
    (OUT / f"{name}.update.json").write_text(json_serialize(upd, dataset_type=DatasetType.update) + "\n")
    out = solve(data, True, upd)
    nodes = out[C.node]
    (OUT / f"{name}.batch.json").write_text(json.dumps({"node": {"id": nodes["id"][0].tolist(), "u_pu": nodes["u_pu"].tolist(), "u_angle": nodes["u_angle"].tolist()}}) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write("mv_lv_radial", mv_lv(1, False, tap_pos=1))
    write("mv_lv_unbalanced", mv_lv(3, True))
    write("mv_mesh", mv_mesh(2))
    write("asym_lines", asym_lines(4))
    groups = {
        "dyn5": dict(winding_from=2, winding_to=1, clock=5),
        "dyn11": dict(winding_from=2, winding_to=1, clock=11),
        "ynyn0": dict(winding_from=1, winding_to=1, clock=0),
        "yyn6": dict(winding_from=0, winding_to=1, clock=6),
        "yd11_tap_to": dict(winding_from=1, winding_to=2, clock=11, tap_side=1, tap_pos=-2, tap_size=4.0),
        "dyn5_tap_to": dict(winding_from=2, winding_to=1, clock=5, tap_side=1, tap_pos=2, tap_size=5.0),
        "dyn5_tap_from": dict(winding_from=2, winding_to=1, clock=5, tap_side=0, tap_pos=-2, tap_size=250.0),
        "yzn5": dict(winding_from=0, winding_to=4, clock=5, tap_side=0, tap_pos=1, tap_size=250.0),
        "ynzn11": dict(winding_from=1, winding_to=4, clock=11, i0=0.02, p0=2000.0, tap_side=1, tap_pos=-1, tap_size=5.0),
        "yz1": dict(winding_from=0, winding_to=3, clock=1),
        "dzn0": dict(winding_from=2, winding_to=4, clock=0),
        "dzn10": dict(winding_from=2, winding_to=4, clock=10),
        "znd4": dict(winding_from=4, winding_to=2, clock=4),
        "znyn7": dict(winding_from=4, winding_to=1, clock=7),
    }
    for name, kw in groups.items():
        b = Builder()
        mv = b.node(10.5e3)
        b.add("source", node=mv, status=1, u_ref=1.0, u_ref_angle=0.1, sk=100e6, rx_ratio=0.1, z01_ratio=1.0)
        lv = b.node(400.0)
        transformer(b, mv, lv, **kw)
        end = b.node(400.0)
        b.line(lv, end, 0.02, 0.008, 50e-9)
        if kw["winding_to"] in (0, 2, 3):
            b.add("sym_load", node=end, status=1, type=LoadGenType.const_power, p_specified=200e3, q_specified=50e3)
        else:
            b.add("asym_load", node=end, status=1, type=LoadGenType.const_power, p_specified=[90e3, 40e3, 70e3], q_specified=[20e3, 5e3, 15e3])
        write(f"trafo_{name}", b, asymmetric=kw["winding_to"] != 2 or kw["winding_from"] == 4)
    # With limits Power Grid Model's asymmetric calculation is experimental.
    write("regulated_free", regulated(np.nan, 11))
    write("regulated_shared", regulated(60e6, 12), asymmetric=False)
    write("regulated_limited", regulated(6e6, 12), asymmetric=False)
    batch("batch_lv", mv_lv(5, False), 40, 6)
    batch("batch_regulated", regulated(60e6, 14), 40, 15)


if __name__ == "__main__":
    main()
