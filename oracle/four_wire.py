"""Four-wire LV feeders solved by OpenDSS (dss-python) as the oracle for gridflow's neutral model.

Run: uv run --project oracle python oracle/four_wire.py
Writes tests/data/oracle/<case>.gridflow.json (gridflow JSON) and <case>.dss.json (OpenDSS
node voltages and line currents). Both models are written from the same description here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from dss import DSS

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "oracle"
FREQ = 50.0


def feeder(seed: int, earth_far: bool, loads_per_node: int) -> dict:
    rng = np.random.default_rng(seed)
    n = 8
    r = np.array([[0.32, 0.05, 0.05, 0.05], [0.05, 0.32, 0.05, 0.05], [0.05, 0.05, 0.32, 0.05], [0.05, 0.05, 0.05, 0.40]])
    x = np.array([[0.25, 0.09, 0.08, 0.09], [0.09, 0.25, 0.09, 0.08], [0.08, 0.09, 0.25, 0.09], [0.09, 0.08, 0.09, 0.26]])
    c = np.array([[0.30, -0.06, -0.06, -0.06], [-0.06, 0.30, -0.06, -0.06], [-0.06, -0.06, 0.30, -0.06], [-0.06, -0.06, -0.06, 0.30]]) * 1e-6  # F/km
    lines = []
    parents = [0]
    for k in range(1, n):
        parent = int(rng.integers(max(0, k - 3), k)) if k > 1 else 0
        lines.append((parent, k, float(rng.uniform(0.04, 0.12))))
    loads = []
    for k in range(1, n):
        for _ in range(loads_per_node):
            kind = rng.choice(["single", "wye", "delta"], p=[0.6, 0.25, 0.15])
            model = int(rng.choice([1, 2, 5]))
            p = float(rng.uniform(2.0, 9.0))
            q = float(p * rng.uniform(0.0, 0.4))
            phase = int(rng.integers(1, 4))
            loads.append(dict(node=k, kind=str(kind), model=model, kw=p, kvar=q, phase=phase))
    earthing = {0: 0.05}
    if earth_far:
        earthing[n - 1] = 8.0
        earthing[3] = 12.0
    return dict(n=n, r=r, x=x, c=c, lines=lines, loads=loads, earthing=earthing)


def run_dss(f: dict) -> dict:
    d = DSS
    t = d.Text
    t.Command = "clear"
    t.Command = f"set DefaultBaseFrequency={FREQ}"
    t.Command = "new Circuit.ckt basekv=10 pu=1.0 phases=3 bus1=src angle=0 R1=1e-6 X1=1e-5 R0=1e-6 X0=1e-5"
    t.Command = ("new Transformer.t phases=3 windings=2 buses=[src.1.2.3 b0.1.2.3.4] conns=[delta wye] "
                 "kVs=[10 0.4] kVAs=[250 250] %Rs=[0.65 0.65] XHL=3.946 %noloadloss=0 %imag=0")
    rm = " | ".join(" ".join(f"{v:.10g}" for v in row[: i + 1]) for i, row in enumerate(f["r"]))
    xm = " | ".join(" ".join(f"{v:.10g}" for v in row[: i + 1]) for i, row in enumerate(f["x"]))
    cm = " | ".join(" ".join(f"{v * 1e9:.10g}" for v in row[: i + 1]) for i, row in enumerate(f["c"]))
    t.Command = f"new LineCode.lc nphases=4 units=km rmatrix=({rm}) xmatrix=({xm}) cmatrix=({cm}) Kron=no"
    for i, (a, b, length) in enumerate(f["lines"]):
        t.Command = f"new Line.l{i} phases=4 bus1=b{a}.1.2.3.4 bus2=b{b}.1.2.3.4 linecode=lc length={length} units=km"
    for node, rg in f["earthing"].items():
        t.Command = f"new Reactor.e{node} phases=1 bus1=b{node}.4 bus2=b{node}.0 R={rg} X=0"
    for i, l in enumerate(f["loads"]):
        common = f"model={l['model']} kW={l['kw']} kvar={l['kvar']} vminpu=0.3 vmaxpu=2 vlowpu=0.1"
        if l["kind"] == "single":
            t.Command = f"new Load.d{i} phases=1 bus1=b{l['node']}.{l['phase']}.4 kV=0.23094 {common}"
        elif l["kind"] == "wye":
            t.Command = f"new Load.d{i} phases=3 bus1=b{l['node']}.1.2.3.4 conn=wye kV=0.4 {common}"
        else:
            t.Command = f"new Load.d{i} phases=3 bus1=b{l['node']}.1.2.3 conn=delta kV=0.4 {common}"
    t.Command = "set VoltageBases=[10 0.4]"
    t.Command = "calcvoltagebases"
    t.Command = "set tolerance=1e-12 maxiterations=200 mode=snapshot"
    t.Command = "solve"
    c = d.ActiveCircuit
    assert c.Solution.Converged
    names = c.AllNodeNames
    v = np.array(c.AllBusVolts).reshape(-1, 2)
    nodes = {}
    for name, (re, im) in zip(names, v):
        bus, conductor = name.split(".")
        nodes.setdefault(bus, {})["abcn"[int(conductor) - 1]] = [re, im]
    currents = {}
    for i in range(len(f["lines"])):
        c.SetActiveElement(f"Line.l{i}")
        cur = np.array(c.ActiveCktElement.Currents).reshape(-1, 2)
        currents[f"l{i}"] = cur.tolist()  # 4 conductors at bus1, then 4 at bus2 (into the line)
    return dict(nodes=nodes, currents=currents)


def gridflow_json(f: dict) -> dict:
    nodes = [{"id": 1, "u_rated_v": 10000}]
    for k in range(f["n"]):
        node = {"id": 100 + k, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}
        if k in f["earthing"]:
            node["earthing"] = {"n": {"r_ohm": f["earthing"][k]}}
        nodes.append(node)
    z = 1e-6 + 1e-5j
    sk = 10e3**2 / abs(z)
    model = {
        "frequency_hz": FREQ,
        "nodes": nodes,
        "sources": [{"id": 2, "node": 1, "sk_va": sk, "rx_ratio": 0.1, "z01_ratio": 1.0}],
        "transformers": [{"id": 3, "from": 1, "to": 100, "u1_v": 10000, "u2_v": 400, "sn_va": 250000,
                          "uk": math.hypot(0.013, 0.03946), "pk_w": 0.013 * 250000,
                          "winding_from": "d", "winding_to": "yn", "clock": 1}],
        "lines": [],
        "loads": [],
    }
    for i, (a, b, length) in enumerate(f["lines"]):
        model["lines"].append({"id": 1000 + i, "from": 100 + a, "to": 100 + b, "matrix": {
            "conductors": ["a", "b", "c", "n"],
            "r_ohm": (f["r"] * length).tolist(), "x_ohm": (f["x"] * length).tolist(), "c_f": (f["c"] * length).tolist()}})
    models = {1: "power", 2: "impedance", 5: "current"}
    for i, l in enumerate(f["loads"]):
        load = {"id": 5000 + i, "node": 100 + l["node"], "model": models[l["model"]]}
        if l["kind"] == "single":
            load.update(phases=["abc"[l["phase"] - 1]], p_w=l["kw"] * 1e3, q_var=l["kvar"] * 1e3)
        elif l["kind"] == "wye":
            load.update(p_w=l["kw"] * 1e3, q_var=l["kvar"] * 1e3)
        else:
            load.update(connection="delta", p_w=l["kw"] * 1e3, q_var=l["kvar"] * 1e3)
        model["loads"].append(load)
    return model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in {
        "four_wire_radial": feeder(11, earth_far=False, loads_per_node=2),
        "four_wire_multi_earthed": feeder(12, earth_far=True, loads_per_node=3),
    }.items():
        (OUT / f"{name}.gridflow.json").write_text(json.dumps(gridflow_json(f), indent=1) + "\n")
        (OUT / f"{name}.dss.json").write_text(json.dumps(run_dss(f)) + "\n")


if __name__ == "__main__":
    main()
