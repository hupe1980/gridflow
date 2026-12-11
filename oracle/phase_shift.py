"""Phase shifters built from single-phase transformers in OpenDSS (dss-python) as the oracle for
gridflow's tap with an angle.

Run: uv run --project oracle python oracle/phase_shift.py
Writes tests/data/oracle/phase_shift_<angle>.gridflow.json (gridflow JSON) and .dss.json
(OpenDSS node voltages).

The phase shifter lies in one of two parallel paths and feeds unbalanced loads. Behind its
short-circuit impedance, each phase of its from side is the inner voltage, plus a share of
itself (a unit from phase to earth) and a share of the voltage between the other two phases
(a unit across them): V1a = (1 + k·cos α)·Va + k·sin α/√3·(Vc − Vb).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from dss import DSS

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "oracle"
U = 10.0  # kV
SN, UK, PK = 10e6, 0.08, 40e3
SHARE, STEPS = 0.02, 6  # added voltage per position, position
Z1, Z0, KM = 0.1 + 0.35j, 0.4 + 1.2j, (4.0, 3.0)
LOADS = [(1, 1500.0, 500.0), (2, 600.0, 100.0), (3, 2400.0, -300.0)]  # phase, kW, kvar


def run_dss(angle: float) -> dict:
    t = DSS.Text

    def new(text: str) -> None:
        t.Command = f"new {text}"

    k = SHARE * STEPS
    phase = k * math.cos(math.radians(angle))
    cross = k * math.sin(math.radians(angle)) / math.sqrt(3)
    t.Command = "clear"
    t.Command = "set DefaultBaseFrequency=50"
    new(f"Circuit.ckt basekv={U} pu=1.0 phases=3 bus1=b1 angle=0 R1=0.1 X1=1 R0=0.1 X0=1")
    line = f"phases=3 units=km r1={Z1.real} x1={Z1.imag} r0={Z0.real} x0={Z0.imag} c1=0 c0=0"
    new(f"Line.direct bus1=b1 bus2=b2 length={KM[0]} {line}")
    new(f"Line.shifted bus1=b1 bus2=b3 length={KM[1]} {line}")
    un = U / math.sqrt(3)
    ideal = "phases=1 windings=2 kvas=[100000 100000] %Rs=[0 0] XHL=1e-3 ppm_antifloat=0 %noloadloss=0 %imag=0"
    for p in (1, 2, 3):
        after, last = p % 3 + 1, (p + 1) % 3 + 1
        # m: the inner voltage; x: with the share of the own phase; b3: the from side.
        if abs(phase) > 1e-12:
            new(f"Transformer.own{p} {ideal} buses=[m.{p}.0 d{p}.1.2] kVs=[{un} {un * phase}]")
            new(f"Reactor.ow{p}a phases=1 bus1=d{p}.1 bus2=x.{p} R=1e-7 X=0")
            new(f"Reactor.ow{p}b phases=1 bus1=d{p}.2 bus2=m.{p} R=1e-7 X=0")
        else:
            new(f"Reactor.ow{p} phases=1 bus1=x.{p} bus2=m.{p} R=1e-7 X=0")
        new(f"Transformer.cross{p} {ideal} buses=[m.{last}.{after} e{p}.1.2] kVs=[{U} {U * cross}]")
        new(f"Reactor.cr{p}a phases=1 bus1=e{p}.1 bus2=b3.{p} R=1e-7 X=0")
        new(f"Reactor.cr{p}b phases=1 bus1=e{p}.2 bus2=x.{p} R=1e-7 X=0")
        z = (U * 1e3) ** 2 / SN
        r = PK / SN
        new(f"Reactor.z{p} phases=1 bus1=m.{p} bus2=b2.{p} R={r * z} X={math.sqrt(UK**2 - r**2) * z}")
    for p, kw, kvar in LOADS:
        new(f"Load.d{p} phases=1 bus1=b2.{p} kV={un} model=1 kW={kw} kvar={kvar} vminpu=0.3 vmaxpu=2")
    t.Command = f"set VoltageBases=[{U}]"
    t.Command = "calcvoltagebases"
    t.Command = "set tolerance=1e-11 maxiterations=500 mode=snapshot"
    t.Command = "solve"
    c = DSS.ActiveCircuit
    assert c.Solution.Converged
    volts = dict(zip(c.AllNodeNames, np.array(c.AllBusVolts).reshape(-1, 2).tolist(), strict=True))
    return {"nodes": {str(n): [volts[f"b{n}.{p}"] for p in (1, 2, 3)] for n in (1, 2, 3)}}


def gridflow_json(angle: float) -> dict:
    z = 0.1 + 1j
    volts = U * 1e3
    model = {
        "nodes": [{"id": n, "u_rated_v": volts} for n in (1, 2, 3)],
        "sources": [{"id": 10, "node": 1, "sk_va": volts**2 / abs(z), "rx_ratio": 0.1}],
        "lines": [],
        "transformers": [{
            "id": 30, "from": 3, "to": 2, "u1_v": volts, "u2_v": volts, "sn_va": SN, "uk": UK, "pk_w": PK,
            "winding_from": "yn", "winding_to": "yn", "clock": 0,
            "tap": {"side": "from", "pos": STEPS, "min": -8, "max": 8, "size_v": SHARE * volts, "angle_deg": angle},
        }],
        "loads": [{"id": 40 + p, "node": 2, "phases": ["abc"[p - 1]], "p_w": kw * 1e3, "q_var": kvar * 1e3}
                  for p, kw, kvar in LOADS],
    }
    for i, (to, km) in enumerate(zip((2, 3), KM, strict=True)):
        model["lines"].append({"id": 20 + i, "from": 1, "to": to, "sequence": {
            "r1_ohm": Z1.real * km, "x1_ohm": Z1.imag * km, "r0_ohm": Z0.real * km, "x0_ohm": Z0.imag * km, "c1_f": 0}})
    return model


def main() -> None:
    for angle in (90, 60):
        name = OUT / f"phase_shift_{angle}"
        name.with_suffix(".gridflow.json").write_text(json.dumps(gridflow_json(angle), indent=1) + "\n")
        name.with_suffix(".dss.json").write_text(json.dumps(run_dss(angle)) + "\n")


if __name__ == "__main__":
    main()
