"""Four-wire LV feeders solved by OpenDSS (dss-python) as the oracle for gridflow's neutral model.

Run: uv run --project oracle python oracle/four_wire.py [--simbench]
Writes tests/data/oracle/<case>.gridflow.json (gridflow JSON) and <case>.dss.json (OpenDSS
node voltages and line currents). Both models are written from the same description here.

four_wire_geometry: OpenDSS's Carson matrix (EarthModel=Carson) of a four-conductor geometry.
four_wire_street: a three-wire street of SimBench's cable types for gridflow to build four-wire;
OpenDSS gets the four-core cable of the same positive sequence (equivalent geometry computed here,
its matrix by OpenDSS's Carson), the neutral earthed solidly at the transformer and through 10 ohm
at every customer.
--simbench: every SimBench low-voltage grid (fetched, never committed: ODbL) built four-wire by
gridflow with single-phase loads solves.
"""

from __future__ import annotations

import json
import math
import sys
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


def carson_matrix(wires: list[tuple[float, float, float, float]], freq: float = FREQ) -> np.ndarray:
    """OpenDSS's series matrix (ohm per km) of wires (x m, h m, GMR m, R ohm/km), from the Yprim of
    a 1 km line with EarthModel=Carson and rho = 100 ohm m."""
    t = DSS.Text
    t.Command = "clear"
    t.Command = f"set DefaultBaseFrequency={freq}"
    t.Command = "new Circuit.c basekv=0.4 bus1=s"
    conds = []
    for k, (x, h, gmr, r) in enumerate(wires):
        t.Command = f"new WireData.w{k} GMRac={gmr} GMRunits=m Rac={r} Rdc={r} Runits=km radius={gmr / 0.7788} radunits=m"
        conds.append(f"cond={k + 1} wire=w{k} x={x} h={h}")
    n = len(wires)
    t.Command = f"new LineGeometry.g nconds={n} nphases={n} units=m {' '.join(conds)} reduce=no"
    nodes = ".".join(str(k + 1) for k in range(n))
    t.Command = f"new Line.l bus1=s.{nodes} bus2=e.{nodes} geometry=g length=1 units=km rho=100 EarthModel=Carson"
    t.Command = "set voltagebases=[0.4]"
    t.Command = "calcv"
    t.Command = "solve"
    c = DSS.ActiveCircuit
    c.SetActiveElement("Line.l")
    y = np.asarray(c.ActiveCktElement.Yprim)
    y = y.reshape(2 * n, 2 * n) if np.iscomplexobj(y) else (y[0::2] + 1j * y[1::2]).reshape(2 * n, 2 * n)
    return np.linalg.inv(-y[:n, n:])


def geometry_case() -> dict:
    # An LV overhead line: phases and a thinner neutral in a row, one phase lower.
    wires = [(-0.45, 8.0, 0.0034, 0.5939), (-0.15, 8.0, 0.0034, 0.5939), (0.15, 7.6, 0.0034, 0.5939), (0.45, 8.0, 0.0024, 1.2012)]
    z = carson_matrix(wires)
    return dict(
        frequency_hz=FREQ, earth_resistivity_ohm_m=100.0, length_m=1000.0,
        conductors=[dict(terminal=t, x_m=x, y_m=h, gmr_m=g, r_ohm_per_m=r / 1e3) for t, (x, h, g, r) in zip("abcn", wires)],
        r_ohm=z.real.tolist(), x_ohm=z.imag.tolist())


def equivalent_cable(r1: float, x1: float, ratio: float = 1.0) -> list[tuple[float, float, float, float]]:
    """The four-core cable (x, h, GMR, R ohm/km) whose phases have r1 + j x1 (ohm/km): aluminium
    cross-section from r1 (IEC 60889), cores at the corners of a square, a, b, c, n in turn."""
    w = 2 * math.pi * FREQ * 4e-7 * math.pi / (2 * math.pi) * 1e3  # ohm/km per unit of ln
    gmr = math.sqrt(2.8264e-8 / (r1 / 1e3) / math.pi) * math.exp(-0.25)
    s = gmr * math.exp(x1 / w) / 2 ** (1 / 6)
    h = 0.7
    return [(0.0, h, gmr, r1), (s, h, gmr, r1), (s, h + s, gmr, r1), (0.0, h + s, gmr * math.sqrt(ratio), r1 / ratio)]


# SimBench's low-voltage cables: r, x (ohm/km), c (nF/km).
CABLES = {"NAYY 4x150SE": (0.2067, 0.0804248, 829.9993944), "NAYY 4x240SE": (0.1267, 0.0797965, 870.0013978)}


def street() -> dict:
    rng = np.random.default_rng(23)
    n = 12
    lines = []
    for k in range(1, n):
        parent = 0 if k == 1 else int(rng.integers(max(1, k - 3), k))
        cable = "NAYY 4x240SE" if parent == 0 else "NAYY 4x150SE"
        lines.append((parent, k, float(rng.uniform(0.02, 0.06)), cable))
    loads = []
    for k in range(2, n):
        for _ in range(int(rng.integers(1, 3))):
            single = rng.random() < 0.6
            p = float(rng.choice([3.7, 7.4, 11.0])) if single else float(rng.uniform(3.0, 9.0))
            loads.append(dict(node=k, single=bool(single), phase=int(rng.integers(1, 4)), kw=p, kvar=0.2 * p))
    return dict(n=n, lines=lines, loads=loads, earthing=10.0)


def street_dss(f: dict) -> dict:
    codes = {name: (carson_matrix(equivalent_cable(r, x)), c) for name, (r, x, c) in CABLES.items()}
    d = DSS
    t = d.Text
    t.Command = "clear"
    t.Command = f"set DefaultBaseFrequency={FREQ}"
    t.Command = "new Circuit.ckt basekv=20 pu=1.0 phases=3 bus1=src angle=0 R1=1e-6 X1=1e-5 R0=1e-6 X0=1e-5"
    t.Command = ("new Transformer.t phases=3 windings=2 buses=[src.1.2.3 b0.1.2.3.0] conns=[delta wye] "
                 "kVs=[20 0.4] kVAs=[400 400] %Rs=[0.5 0.5] XHL=5.916 %noloadloss=0 %imag=0")
    for name, (z, c) in codes.items():
        rm = " | ".join(" ".join(f"{v:.12g}" for v in row[: i + 1]) for i, row in enumerate(z.real))
        xm = " | ".join(" ".join(f"{v:.12g}" for v in row[: i + 1]) for i, row in enumerate(z.imag))
        cm = " | ".join(" ".join(f"{(c if i == j and i < 3 else 0.0):.12g}" for j in range(i + 1)) for i in range(4))
        t.Command = f"new LineCode.{name.replace(' ', '_')} nphases=4 units=km rmatrix=({rm}) xmatrix=({xm}) cmatrix=({cm}) Kron=no"
    for i, (a, b, length, cable) in enumerate(f["lines"]):
        bus1 = f"b{a}.1.2.3.{0 if a == 0 else 4}"
        t.Command = f"new Line.l{i} phases=4 bus1={bus1} bus2=b{b}.1.2.3.4 linecode={cable.replace(' ', '_')} length={length} units=km"
    customers = sorted({l["node"] for l in f["loads"]})
    for k in customers:
        t.Command = f"new Reactor.e{k} phases=1 bus1=b{k}.4 bus2=b{k}.0 R={f['earthing']} X=0"
    for i, l in enumerate(f["loads"]):
        common = f"model=1 kW={l['kw']} kvar={l['kvar']} vminpu=0.3 vmaxpu=2 vlowpu=0.1"
        if l["single"]:
            t.Command = f"new Load.d{i} phases=1 bus1=b{l['node']}.{l['phase']}.4 kV=0.23094 {common}"
        else:
            t.Command = f"new Load.d{i} phases=3 bus1=b{l['node']}.1.2.3.4 conn=wye kV=0.4 {common}"
    t.Command = "set VoltageBases=[20 0.4]"
    t.Command = "calcvoltagebases"
    t.Command = "set tolerance=1e-12 maxiterations=200 mode=snapshot"
    t.Command = "solve"
    c = d.ActiveCircuit
    assert c.Solution.Converged
    v = np.array(c.AllBusVolts).reshape(-1, 2)
    nodes: dict = {}
    for name, (re, im) in zip(c.AllNodeNames, v):
        bus, conductor = name.split(".")
        if bus.startswith("b"):
            nodes.setdefault(bus, {})["abcn"[int(conductor) - 1]] = [re, im]
    return dict(nodes=nodes)


def street_gridflow(f: dict) -> dict:
    """The street as an export gives it: three-wire, lines by sequence (r0 = 4 r1, which the
    four-wire build replaces)."""
    nodes = [{"id": 1, "u_rated_v": 20000}] + [{"id": 100 + k, "u_rated_v": 400} for k in range(f["n"])]
    model = {
        "frequency_hz": FREQ,
        "nodes": nodes,
        "sources": [{"id": 2, "node": 1, "sk_va": 20e3**2 / abs(1e-6 + 1e-5j), "rx_ratio": 0.1, "z01_ratio": 1.0}],
        "transformers": [{"id": 3, "from": 1, "to": 100, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
                          "uk": math.hypot(0.01, 0.05916), "pk_w": 0.01 * 400000,
                          "winding_from": "d", "winding_to": "yn", "clock": 1}],
        "lines": [],
        "loads": [],
    }
    for i, (a, b, length, cable) in enumerate(f["lines"]):
        r, x, c = CABLES[cable]
        model["lines"].append({"id": 1000 + i, "from": 100 + a, "to": 100 + b, "length_m": length * 1e3, "sequence": {
            "r1_ohm": r * length, "x1_ohm": x * length, "c1_f": c * 1e-9 * length,
            "r0_ohm": 4 * r * length, "x0_ohm": 4 * x * length}})
    for i, l in enumerate(f["loads"]):
        load = {"id": 5000 + i, "node": 100 + l["node"], "p_w": l["kw"] * 1e3, "q_var": l["kvar"] * 1e3}
        if l["single"]:
            load["phases"] = ["abc"[l["phase"] - 1]]
        model["loads"].append(load)
    return model


def simbench_check() -> None:
    """Every SimBench LV grid with a 3.7 kW single-phase load at every customer, built four-wire
    for several customer earthings: lowest phase-to-neutral voltage and highest neutral rise.
    (As imported the grids have no zero-sequence data, so no unbalanced three-wire solve.)"""
    import gridflow
    import simbench as sb

    for code in [c for c in sb.collect_all_simbench_codes() if "-LV-" in c and c.endswith("--0-sw")]:
        model = json.loads(gridflow.Grid.from_pandapower(sb.get_simbench_net(code)).to_json())
        for k, load in enumerate(model["loads"]):
            load["phases"], load["p_w"], load["q_var"] = ["abc"[k % 3]], 3.7e3, 0.0
        grid = gridflow.Grid.from_json(json.dumps(model))
        balanced = grid.solve(symmetry="symmetric").nodes
        row = [f"{code:22} symmetric {balanced['u_pu'][balanced['base'] < 1000].min():.4f}"]
        for z in (0.0, 10.0, 100.0, None):
            nodes = grid.four_wire(z).solve().nodes
            n = nodes["terminal"] == "n"
            phase = ~n & (nodes["base"] < 1000)
            row.append(f"{z!s:>5} ohm: {np.nanmin(nodes['u_neutral_pu'][phase]):.4f} pu, {nodes['u'][n].max():4.1f} V")
        print(" | ".join(row))


def main() -> None:
    if "--simbench" in sys.argv:
        simbench_check()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in {
        "four_wire_radial": feeder(11, earth_far=False, loads_per_node=2),
        "four_wire_multi_earthed": feeder(12, earth_far=True, loads_per_node=3),
    }.items():
        (OUT / f"{name}.gridflow.json").write_text(json.dumps(gridflow_json(f), indent=1) + "\n")
        (OUT / f"{name}.dss.json").write_text(json.dumps(run_dss(f)) + "\n")
    (OUT / "four_wire_geometry.dss.json").write_text(json.dumps(geometry_case(), indent=1) + "\n")
    f = street()
    (OUT / "four_wire_street.gridflow.json").write_text(json.dumps(street_gridflow(f), indent=1) + "\n")
    (OUT / "four_wire_street.dss.json").write_text(json.dumps(street_dss(f)) + "\n")


if __name__ == "__main__":
    main()
