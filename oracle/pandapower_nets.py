"""pandapower oracle: public feeders and a meshed MV/LV grid with pandapower's power flow.

Run: uv run --project oracle python oracle/pandapower_nets.py
Writes tests/data/pandapower/<name>.json: the element tables and pandapower's result tables
(`runpp` with the pi transformer model, the model gridflow uses), as plain JSON in pandas'
"split" layout, so the tests need no pandapower. pandapower is a black box.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandapower as pp
import pandapower.networks as pn

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "pandapower"
TABLES = [
    "bus", "line", "trafo", "load", "asymmetric_load", "sgen", "storage", "shunt",
    "ext_grid", "switch",
]
RESULTS = [
    "res_bus", "res_line", "res_trafo", "res_load", "res_asymmetric_load", "res_sgen",
    "res_storage", "res_shunt", "res_ext_grid", "res_switch",
]


def meshed() -> pp.pandapowerNet:
    """Every supported element and case: a meshed MV ring fed from two external grids,
    taps, parallel and derated elements, switches of every kind, ZIP and delta loads, an
    asymmetric load, generators, storage, shunts, out-of-service and unsupplied parts."""
    net = pp.create_empty_network()
    mv = [pp.create_bus(net, 20.0) for _ in range(4)]
    lv = [pp.create_bus(net, 0.4) for _ in range(12)]
    pp.create_ext_grid(net, mv[0], vm_pu=1.02)
    pp.create_ext_grid(net, mv[2], vm_pu=1.01, va_degree=0.5)
    cable = "NA2XS2Y 1x95 RM/25 12/20 kV"
    pp.create_line(net, mv[0], mv[1], 2.0, cable)
    pp.create_line(net, mv[1], mv[2], 1.5, cable, parallel=2)
    pp.create_line(net, mv[2], mv[3], 1.0, cable, df=0.8)
    pp.create_line(net, mv[3], mv[0], 2.5, cable)
    pp.create_line_from_parameters(
        net, mv[1], mv[3], 3.0, r_ohm_per_km=0.3, x_ohm_per_km=0.35, c_nf_per_km=11.0,
        max_i_ka=0.3, g_us_per_km=0.5,
    )
    pp.create_transformer(net, mv[1], lv[0], "0.63 MVA 20/0.4 kV", tap_pos=1)
    pp.create_transformer(net, mv[3], lv[1], "0.4 MVA 20/0.4 kV", tap_pos=-2, parallel=2)
    t = pp.create_transformer(net, mv[2], lv[9], "0.25 MVA 20/0.4 kV")
    net.trafo.loc[t, ["vector_group", "shift_degree"]] = ["Dyn11", 330.0]
    pp.create_transformer(net, mv[0], lv[8], "0.25 MVA 20/0.4 kV", in_service=False)
    nayy = "NAYY 4x150 SE"
    pp.create_line(net, lv[0], lv[2], 0.15, nayy)
    pp.create_line(net, lv[2], lv[3], 0.10, nayy)
    pp.create_line(net, lv[1], lv[4], 0.12, nayy)
    pp.create_line(net, lv[4], lv[5], 0.08, nayy, parallel=2)
    ring = pp.create_line(net, lv[3], lv[5], 0.20, nayy)
    dead = pp.create_line(net, lv[2], lv[6], 0.05, nayy)
    pp.create_line(net, lv[9], lv[7], 0.10, nayy, in_service=False)
    pp.create_line(net, lv[3], lv[10], 0.04, nayy)
    pp.create_line(net, lv[4], lv[11], 0.06, nayy)
    pp.create_switch(net, lv[5], ring, "l", closed=False)
    pp.create_switch(net, lv[3], lv[7], "b", closed=True)
    pp.create_switch(net, lv[7], lv[8], "b", closed=False)
    pp.create_switch(net, mv[1], 0, "t", closed=True)
    pp.create_switch(net, lv[2], dead, "l", closed=True)
    net.bus.loc[lv[6], "in_service"] = False
    pp.create_load(net, lv[2], 0.030, 0.010)
    # pandapower averages the ZIP shares of a bus over its elements, so a voltage-dependent
    # load is only solved as given on a bus of its own.
    pp.create_load(net, lv[10], 0.040, 0.012, const_z_p_percent=100, const_z_q_percent=100)
    pp.create_load(net, lv[11], 0.025, 0.005, const_i_p_percent=100, const_i_q_percent=100)
    pp.create_load(net, lv[5], 0.050, 0.020, type="delta", scaling=0.8)
    pp.create_load(net, lv[7], 0.010, 0.002)
    pp.create_load(net, lv[5], 0.090, 0.0, in_service=False)
    pp.create_load(net, mv[3], 0.400, 0.100)
    pp.create_asymmetric_load(net, lv[4], p_a_mw=0.012, q_a_mvar=0.002, p_b_mw=0.004)
    pp.create_sgen(net, lv[5], 0.035, q_mvar=-0.005)
    pp.create_sgen(net, lv[9], 0.020, scaling=0.5)
    pp.create_sgen(net, mv[1], 0.300, q_mvar=0.05)
    pp.create_storage(net, lv[3], 0.015, max_e_mwh=0.1, q_mvar=0.002)
    pp.create_shunt(net, lv[0], q_mvar=-0.02, p_mw=0.001)
    pp.create_shunt(net, mv[3], q_mvar=0.1, step=2, vn_kv=20.0)
    return net


NETS = {
    "kerber_landnetz": pn.create_kerber_landnetz_kabel_1,
    "kerber_vorstadtnetz": pn.create_kerber_vorstadtnetz_kabel_1,
    "cigre_lv": pn.create_cigre_network_lv,
    "cigre_mv": lambda: pn.create_cigre_network_mv(with_der="all"),
    "meshed": meshed,
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in NETS.items():
        net = make()
        pp.runpp(net, trafo_model="pi", tolerance_mva=1e-11)
        doc = {}
        for table in TABLES + RESULTS:
            df = net[table].drop(columns=["geo", "name", "std_type"], errors="ignore")
            doc[table] = json.loads(df.to_json(orient="split", double_precision=15))
        (OUT / f"{name}.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        print(name, len(net.bus), "buses, min vm", round(float(net.res_bus.vm_pu.min()), 6))


if __name__ == "__main__":
    main()
