"""Tap changers with delays and a battery over a day, solved by OpenDSS (dss-python) in time
mode as the oracle for gridflow's simulation.

Run: uv run --project oracle python oracle/simulation.py
Writes tests/data/oracle/simulation_taps.* and simulation_battery.* (gridflow JSON and OpenDSS
answers). Both models are written from the same description here. OpenDSS runs in steps of one
second (control mode time, one position per movement) for the taps and of one minute for the
battery; the loads change at the times of the profile.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from dss import DSS

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "oracle"
STEP_PU = 0.00625
# Two regulated transformers in series: rated power, voltages (kV), X and R in per unit,
# set point and band (V line to line), delays (s).
T1 = {"sn": 20e6, "u": (110.0, 20.0), "x": 0.12, "r": 0.005, "set": 20600.0, "band": 320.0, "delays": (40, 5)}
T2 = {"sn": 400e3, "u": (20.0, 0.4), "x": 0.04, "r": 0.011, "set": 402.0, "band": 6.5, "delays": (60, 8)}
LINE = {"r": 2.4, "x": 1.6}  # 20 kV line between them (ohm)


def profile() -> list[list[float]]:
    """[time (s), kW at 20 kV, kW at 0.4 kV]: a day in quarter hours, and short changes that end
    before or after a delay."""
    rng = np.random.default_rng(17)
    out = []
    for k in range(96):
        day = math.sin(math.pi * k / 96) ** 2
        out.append([900 * k, round(2000 + 11000 * day + 1500 * rng.random(), 1), round(40 + 290 * day + 60 * rng.random(), 1)])
        if k % 12 == 5:
            for after, factor in ((300, 0.25), (320, 1.0), (400, 0.25), (475, 1.0)):
                out.append([900 * k + after, round(out[-1][1], 1), round(out[-1][2] * (factor if factor < 1 else 4), 1)])
    return out


def taps_dss(steps: list[list[float]]) -> dict:
    t = DSS.Text
    for command in [
        "clear",
        "set DefaultBaseFrequency=50",
        "new Circuit.c basekv=110 pu=1.0 phases=3 bus1=a R1=1e-6 X1=1e-5 R0=1e-6 X0=1e-5",
        *(
            f"new Transformer.{name} phases=3 windings=2 buses=[{a} {b}] conns=[delta wye] kVs=[{d['u'][0]} {d['u'][1]}] "
            f"kVAs=[{d['sn'] / 1e3} {d['sn'] / 1e3}] %Rs=[{50 * d['r']} {50 * d['r']}] XHL={100 * d['x']} "
            "%noloadloss=0 %imag=0 wdg=2 numtaps=32 maxtap=1.1 mintap=0.9"
            for name, a, b, d in (("t1", "a", "b", T1), ("t2", "c", "d", T2))
        ),
        f"new Line.l bus1=b bus2=c length=1 units=km r1={LINE['r']} x1={LINE['x']} r0={LINE['r']} x0={LINE['x']} c1=0 c0=0",
        "new Load.mv bus1=b phases=3 conn=delta kV=20 kW=1 pf=0.95 model=1 vminpu=0.3 vmaxpu=2",
        "new Load.lv bus1=d phases=3 kV=0.4 kW=1 pf=0.97 model=1 vminpu=0.3 vmaxpu=2",
        *(
            f"new RegControl.r{name} transformer={name} winding=2 ptratio=1 vreg={d['set'] / math.sqrt(3):.9f} "
            f"band={d['band'] / math.sqrt(3):.9f} delay={d['delays'][0]} tapdelay={d['delays'][1]} maxtapchange=1"
            for name, d in (("t1", T1), ("t2", T2))
        ),
        "set VoltageBases=[110 20 0.4]",
        "calcvoltagebases",
        "set tolerance=1e-10 maxiterations=100 maxcontroliter=100 controlmode=time mode=daily stepsize=1s number=1",
    ]:
        t.Command = command
    c = DSS.ActiveCircuit
    position = {"t1": 0, "t2": 0}
    movements = []
    pending = list(steps)
    for second in range(86_400):
        while pending and pending[0][0] == second:
            _, mv, lv = pending.pop(0)
            t.Command = f"edit Load.mv kW={mv}"
            t.Command = f"edit Load.lv kW={lv}"
        c.Solution.Solve()
        assert c.Solution.Converged
        for k, name in enumerate(position):
            c.Transformers.Name = name
            c.Transformers.Wdg = 2
            now = round((c.Transformers.Tap - 1) / STEP_PU)
            if now != position[name]:
                movements.append([second, 80 + k, position[name], now])
                position[name] = now
    return {"steps": steps, "movements": movements}


def taps_gridflow() -> dict:
    z = 1e-6 + 1e-5j

    def transformer(id_: int, a: int, b: int, d: dict) -> dict:
        u1, u2 = (1e3 * u for u in d["u"])
        return {"id": id_, "from": a, "to": b, "u1_v": u1, "u2_v": u2, "sn_va": d["sn"], "uk": math.hypot(d["x"], d["r"]),
                "pk_w": d["r"] * d["sn"], "winding_from": "d", "winding_to": "yn", "clock": 1,
                "tap": {"side": "to", "pos": 0, "min": -16, "max": 16, "size_v": STEP_PU * u2}}

    def regulator(id_: int, transformer_: int, d: dict) -> dict:
        return {"id": id_, "transformer": transformer_, "u_set_v": d["set"], "u_band_v": d["band"],
                "delay_s": d["delays"][0], "step_delay_s": d["delays"][1]}

    return {
        "frequency_hz": 50.0,
        "nodes": [{"id": 1, "u_rated_v": 110e3}, {"id": 2, "u_rated_v": 20e3}, {"id": 3, "u_rated_v": 20e3},
                  {"id": 4, "u_rated_v": 400}],
        "sources": [{"id": 10, "node": 1, "sk_va": 110e3**2 / abs(z), "rx_ratio": 0.1}],
        "transformers": [transformer(20, 1, 2, T1), transformer(21, 3, 4, T2)],
        "lines": [{"id": 30, "from": 2, "to": 3, "sequence": {"r1_ohm": LINE["r"], "x1_ohm": LINE["x"]}}],
        "loads": [{"id": 40, "node": 2}, {"id": 41, "node": 4}],
        "regulators": [regulator(80, 20, T1), regulator(81, 21, T2)],
    }


BATTERY = {"kwh": 80.0, "soc": 0.35, "eta_c": 0.94, "eta_d": 0.91}


def battery_dss() -> dict:
    """Powers (kW, positive discharging) of a quarter hour each; the battery stays within its range."""
    powers = [-30.0, -42.5, -10.0, 0.0, 12.0, 38.0, 25.0, -20.0, 5.0, 31.0]
    t = DSS.Text
    for command in [
        "clear",
        "set DefaultBaseFrequency=50",
        "new Circuit.c basekv=0.4 pu=1.0 phases=3 bus1=a R1=0.01 X1=0.01 R0=0.01 X0=0.01",
        f"new Storage.s phases=3 bus1=a kV=0.4 kVA=100 kWrated=100 kWhrated={BATTERY['kwh']} kWhstored={BATTERY['kwh'] * BATTERY['soc']} "
        f"%reserve=0 %EffCharge={100 * BATTERY['eta_c']} %EffDischarge={100 * BATTERY['eta_d']} %IdlingkW=0 "
        "pf=1 DispMode=EXTERNAL State=IDLING",
        "set VoltageBases=[0.4]",
        "calcvoltagebases",
        "set tolerance=1e-10 mode=daily stepsize=60s number=1",
    ]:
        t.Command = command
    c = DSS.ActiveCircuit
    soc = []
    for p in powers:
        state = "IDLING" if p == 0 else "DISCHARGING" if p > 0 else "CHARGING"
        t.Command = f"edit Storage.s %Charge={abs(p)} %Discharge={abs(p)} State={state}"
        for _ in range(15):
            c.Solution.Solve()
            assert c.Solution.Converged
        t.Command = "? Storage.s.kWhstored"
        soc.append(float(t.Result) / BATTERY["kwh"])
    return {"seconds": 900, "power_w": [1e3 * p for p in powers], "soc": soc}


def battery_gridflow() -> dict:
    return {
        "nodes": [{"id": 1, "u_rated_v": 400}],
        "sources": [{"id": 10, "node": 1, "sk_va": 0.4e3**2 / math.hypot(0.01, 0.01), "rx_ratio": 1.0}],
        "generators": [{"id": 50, "node": 1, "storage": {
            "energy_wh": 1e3 * BATTERY["kwh"], "soc": BATTERY["soc"],
            "efficiency_charge": BATTERY["eta_c"], "efficiency_discharge": BATTERY["eta_d"]}}],
    }


def main() -> None:
    def write(name: str, data: dict) -> None:
        (OUT / name).write_text(json.dumps(data) + "\n")

    write("simulation_taps.gridflow.json", taps_gridflow())
    write("simulation_taps.dss.json", taps_dss(profile()))
    write("simulation_battery.gridflow.json", battery_gridflow())
    write("simulation_battery.dss.json", battery_dss())


if __name__ == "__main__":
    main()
