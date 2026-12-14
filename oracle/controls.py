"""A four-wire LV feeder with grid-code PV controls, solved by OpenDSS (dss-python) as the
oracle for gridflow's Q(U) and P(U).

Run: uv run --project oracle python oracle/controls.py
Writes the controls_feeder and controls_priority pairs under tests/data/oracle:
gridflow JSON and OpenDSS node voltages and PV powers. Both models are written from
the same description here. PVSystems run at irradiance 1 with Pmpp = available power, a kVA
large enough never to limit in controls_feeder. In controls_priority the Q(U) units
use their actual kVA rating, WattPriority and 98% active output. Both set kvarMax to rating; InvControl VOLTVAR (RefReactivePower=VARMAX)
and VOLTWATT (VoltwattYAxis=PMPPPU) with the rated voltage as reference and the mean of the
phase voltages as control voltage; the neutral is earthed at every node.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from dss import DSS

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "oracle"
FREQ = 50.0
SEGMENTS = 5
LENGTH_KM = 0.12
R = np.array([[0.32, 0.05, 0.05, 0.05], [0.05, 0.32, 0.05, 0.05], [0.05, 0.05, 0.32, 0.05], [0.05, 0.05, 0.05, 0.40]])
X = np.array([[0.25, 0.09, 0.08, 0.09], [0.09, 0.25, 0.09, 0.08], [0.08, 0.09, 0.25, 0.09], [0.09, 0.08, 0.09, 0.26]])
Q_U = [(0.94, 0.436), (0.98, 0.0), (1.0, 0.0), (1.04, -0.436)]  # shifted so the feeder sits on the slope
P_U = (1.05, 1.12)
# InvControl reads phase-to-earth voltages, gridflow the voltage across the generator's own
# connection (phase to neutral): a neutral earthed solidly at every node makes them agree.
EARTH_OHM = 1e-4

# PV: (name, segment end node, phases ("abc" or one phase), available kW, rated kVA, control)
PV = [
    ("pv0", 2, "abc", 30.0, 30.0, "q_u"),
    ("pv1", 5, "abc", 45.0, 45.0, "q_u"),
    ("pv2", 4, "a", 10.0, 10.0, "p_u"),
    ("pv3", 3, "b", 6.0, 6.0, "q_u"),
]
# Loads: (node, phase, kW, kvar), constant power.
LOADS = [(1, "b", 3.0, 0.5), (3, "c", 2.0, 0.3), (5, "b", 1.5, 0.0)]


def units(priority: bool):
    for name, node, phases, kw, kva, control in PV:
        if priority and control == "q_u":
            kw = 0.98 * kva
        yield name, node, phases, kw, kva, control


def run_dss(priority: bool) -> dict:
    d = DSS
    t = d.Text
    t.Command = "clear"
    t.Command = f"set DefaultBaseFrequency={FREQ}"
    t.Command = "new Circuit.ckt basekv=10 pu=1.0 phases=3 bus1=src angle=0 R1=1e-6 X1=1e-5 R0=1e-6 X0=1e-5"
    t.Command = ("new Transformer.t phases=3 windings=2 buses=[src.1.2.3 b0.1.2.3.4] conns=[delta wye] "
                 "kVs=[10 0.4] kVAs=[250 250] %Rs=[0.65 0.65] XHL=3.946 %noloadloss=0 %imag=0")
    rm = " | ".join(" ".join(f"{v:.10g}" for v in row[: i + 1]) for i, row in enumerate(R))
    xm = " | ".join(" ".join(f"{v:.10g}" for v in row[: i + 1]) for i, row in enumerate(X))
    t.Command = f"new LineCode.lc nphases=4 units=km rmatrix=({rm}) xmatrix=({xm}) cmatrix=(0 | 0 0 | 0 0 0 | 0 0 0 0) Kron=no"
    for k in range(SEGMENTS):
        t.Command = f"new Line.l{k} phases=4 bus1=b{k}.1.2.3.4 bus2=b{k + 1}.1.2.3.4 linecode=lc length={LENGTH_KM} units=km"
    for k in range(SEGMENTS + 1):
        t.Command = f"new Reactor.e{k} phases=1 bus1=b{k}.4 bus2=b{k}.0 R={EARTH_OHM} X=0"
    for i, (node, phase, kw, kvar) in enumerate(LOADS):
        t.Command = (f"new Load.d{i} phases=1 bus1=b{node}.{'abc'.index(phase) + 1}.4 kV=0.23094 model=1 "
                     f"kW={kw} kvar={kvar} vminpu=0.3 vmaxpu=2 vlowpu=0.1")
    vv_x = " ".join(str(x) for x, _ in Q_U)
    vv_y = " ".join(str(y) for _, y in Q_U)
    t.Command = f"new XYcurve.vv npts={len(Q_U) + 2} Xarray=[0.5 {vv_x} 1.5] Yarray=[{Q_U[0][1]} {vv_y} {Q_U[-1][1]}]"
    t.Command = f"new XYcurve.vw npts=4 Xarray=[0.5 {P_U[0]} {P_U[1]} 1.5] Yarray=[1 1 0 0]"
    t.Command = "new XYcurve.eff npts=2 Xarray=[0 1] Yarray=[1 1]"
    t.Command = "new XYcurve.ptc npts=2 Xarray=[0 100] Yarray=[1 1]"
    for name, node, phases, kw, kva, control in units(priority):
        rating = f"{kva} WattPriority=yes" if priority and control == "q_u" else str(10 * kva)
        if phases == "abc":
            bus, n, kv = f"b{node}.1.2.3.4", 3, 0.4
        else:
            bus, n, kv = f"b{node}.{'abc'.index(phases) + 1}.4", 1, 0.23094
        t.Command = (f"new PVSystem.{name} phases={n} bus1={bus} kV={kv} kVA={rating} Pmpp={kw} irradiance=1 "
                     f"pf=1 kvarMax={kva} kvarMaxAbs={kva} %cutin=0.001 %cutout=0.001 EffCurve=eff P-TCurve=ptc "
                     f"temperature=25 conn=wye")
    for name, _, _, _, _, control in PV:
        if control == "q_u":
            t.Command = (f"new InvControl.c_{name} DERList=[PVSystem.{name}] mode=VOLTVAR vvc_curve1=vv "
                         "RefReactivePower=VARMAX voltage_curvex_ref=rated monVoltageCalc=AVG deltaQ_factor=0.2 "
                         "VoltageChangeTolerance=1e-9 VarChangeTolerance=1e-9")
        else:
            t.Command = (f"new InvControl.c_{name} DERList=[PVSystem.{name}] mode=VOLTWATT voltwatt_curve=vw "
                         "VoltwattYAxis=PMPPPU voltage_curvex_ref=rated monVoltageCalc=AVG deltaP_factor=0.2 "
                         "ActivePChangeTolerance=1e-9 VoltageChangeTolerance=1e-9")
    t.Command = "set VoltageBases=[10 0.4]"
    t.Command = "calcvoltagebases"
    t.Command = "set tolerance=1e-12 maxiterations=200 maxcontroliter=5000 mode=snapshot"
    t.Command = "solve"
    c = d.ActiveCircuit
    assert c.Solution.Converged, "OpenDSS did not converge"
    names = c.AllNodeNames
    v = np.array(c.AllBusVolts).reshape(-1, 2)
    nodes: dict = {}
    for name, (re, im) in zip(names, v):
        bus, conductor = name.split(".")
        nodes.setdefault(bus, {})["abcn"[int(conductor) - 1]] = [re, im]
    pv = {}
    for name, *_ in PV:
        c.SetActiveElement(f"PVSystem.{name}")
        powers = np.array(c.ActiveCktElement.Powers).reshape(-1, 2)  # kW, kvar into the element
        pv[name] = {"p_w": float(-powers[:, 0].sum() * 1e3), "q_var": float(-powers[:, 1].sum() * 1e3)}
    return {"nodes": nodes, "pv": pv, "control_iterations": int(c.Solution.ControlIterations)}


def gridflow_json(priority: bool) -> dict:
    nodes = [{"id": 1, "u_rated_v": 10000}]
    for k in range(SEGMENTS + 1):
        node = {"id": 100 + k, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]}
        node["earthing"] = {"n": {"r_ohm": EARTH_OHM}}
        nodes.append(node)
    z = 1e-6 + 1e-5j
    model: dict = {
        "frequency_hz": FREQ,
        "nodes": nodes,
        "sources": [{"id": 2, "node": 1, "sk_va": 10e3**2 / abs(z), "rx_ratio": 0.1, "z01_ratio": 1.0}],
        "transformers": [{"id": 3, "from": 1, "to": 100, "u1_v": 10000, "u2_v": 400, "sn_va": 250000,
                          "uk": math.hypot(0.013, 0.03946), "pk_w": 0.013 * 250000,
                          "winding_from": "d", "winding_to": "yn", "clock": 1}],
        "lines": [{"id": 1000 + k, "from": 100 + k, "to": 101 + k, "matrix": {
            "conductors": ["a", "b", "c", "n"],
            "r_ohm": (R * LENGTH_KM).tolist(), "x_ohm": (X * LENGTH_KM).tolist()}} for k in range(SEGMENTS)],
        "loads": [{"id": 5000 + i, "node": 100 + node, "phases": [phase], "p_w": kw * 1e3, "q_var": kvar * 1e3}
                  for i, (node, phase, kw, kvar) in enumerate(LOADS)],
        "generators": [],
    }
    for i, (name, node, phases, kw, kva, control) in enumerate(units(priority)):
        g: dict = {"id": 6000 + i, "node": 100 + node, "p_w": kw * 1e3, "sn_va": kva * 1e3}
        if phases != "abc":
            g["phases"] = [phases]
        if control == "q_u":
            g["control"] = {"mode": "q_u", "points": [list(p) for p in Q_U]}
            if priority:
                g["control"]["watt_priority"] = True
        else:
            g["control"] = {"mode": "p_u", "start_pu": P_U[0], "end_pu": P_U[1]}
        model["generators"].append(g)
    return model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, priority in [("controls_feeder", False), ("controls_priority", True)]:
        (OUT / f"{name}.gridflow.json").write_text(json.dumps(gridflow_json(priority), indent=1) + "\n")
        (OUT / f"{name}.dss.json").write_text(json.dumps(run_dss(priority)) + "\n")


if __name__ == "__main__":
    main()
