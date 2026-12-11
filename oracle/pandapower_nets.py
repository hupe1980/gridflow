"""pandapower oracle: public feeders and a meshed MV/LV grid with pandapower's power flow.

Run: uv run --project oracle python oracle/pandapower_nets.py
Writes tests/data/pandapower/<name>.json: the element tables and pandapower's result tables
(`runpp` with the pi transformer model, the model gridflow uses), and
tests/data/pandapower/timeseries/kerber_vorstadtnetz.json: seeded load, generator, storage
and external grid profiles with pandapower's `run_timeseries` outputs,
tests/data/pandapower/tap_control/cascade.json: discrete tap controllers in its control loop, and
tests/data/pandapower/shortcircuit/<name>.json: networks with `calc_sc` results for several
option sets; plain JSON in pandas' "split" layout, so the tests need no pandapower.
pandapower is a black box.
"""

from __future__ import annotations

import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
import pandapower.shortcircuit as sc
from pandapower.control import ConstControl, DiscreteTapControl
from pandapower.timeseries import DFData, OutputWriter, run_timeseries

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "pandapower"
TABLES = [
    "bus", "line", "trafo", "trafo3w", "impedance", "load", "asymmetric_load", "motor",
    "sgen", "storage", "shunt", "ward", "ext_grid", "switch", "gen", "xward", "dcline",
]


def tap_table(net: pp.pandapowerNet) -> list[str]:
    """The name of the tap table where the network has one."""
    name = "trafo_characteristic_table"
    return [name] if name in net and len(net[name]) else []

RESULTS = [
    "res_bus", "res_line", "res_trafo", "res_trafo3w", "res_impedance", "res_load",
    "res_asymmetric_load", "res_motor", "res_sgen", "res_storage", "res_shunt", "res_ward",
    "res_ext_grid", "res_switch", "res_gen", "res_xward", "res_dcline",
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
    t = pp.create_transformer(net, mv[2], lv[9], "0.25 MVA 20/0.4 kV", tap_pos=2)
    net.trafo.loc[t, ["vector_group", "shift_degree"]] = ["Dyn11", 330.0]
    # A tap position without a tap changer type (as in SimBench): no tap changer.
    net.trafo["tap_changer_type"] = net.trafo["tap_changer_type"].astype(object)
    net.trafo.loc[t, "tap_changer_type"] = None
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


def industrial() -> pp.pandapowerNet:
    """110/20/10 kV three-winding transformers (terminal and star-point taps, iron losses on
    another side, a negative star arm, delta tertiaries, an open side, one out of service),
    open two-winding transformers, impedances, wards, motors, zigzag and clockless vector groups, free-text load types."""
    net = pp.create_empty_network()
    hv = [pp.create_bus(net, 110.0) for _ in range(2)]
    mv = [pp.create_bus(net, 20.0) for _ in range(5)]
    lv = [pp.create_bus(net, 10.0) for _ in range(5)]
    low = [pp.create_bus(net, 0.4) for _ in range(3)]
    pp.create_ext_grid(net, hv[0], vm_pu=1.01)
    pp.create_line(net, hv[0], hv[1], 10.0, "184-AL1/30-ST1A 110.0")
    std = "63/25/38 MVA 110/20/10 kV"
    pp.create_transformer3w(net, hv[0], mv[0], lv[0], std, tap_pos=3)
    three = dict(
        vn_hv_kv=112.0, vn_mv_kv=20.5, vn_lv_kv=10.4, sn_hv_mva=40.0, sn_mv_mva=40.0,
        sn_lv_mva=15.0, vk_hv_percent=11.0, vk_mv_percent=6.0, vk_lv_percent=17.5,
        vkr_hv_percent=0.4, vkr_mv_percent=0.45, vkr_lv_percent=0.5, pfe_kw=30.0, i0_percent=0.1,
        tap_neutral=0, tap_min=-9, tap_max=9, tap_step_percent=1.5, tap_changer_type="Ratio",
        tap_step_degree=0.0,  # blank, pandapower ignores a star-point tap
    )
    star = pp.create_transformer3w_from_parameters(  # medium-voltage arm of negative reactance
        net, hv[1], mv[1], lv[1], **{**three, "vk_lv_percent": 25.0}, shift_mv_degree=0,
        shift_lv_degree=150, tap_side="hv", tap_pos=-4, tap_at_star_point=True,
    )
    other = pp.create_transformer3w_from_parameters(
        net, hv[1], mv[2], lv[2], **three, shift_mv_degree=150, shift_lv_degree=330,
        tap_side="mv", tap_pos=2, tap_at_star_point=True,
    )
    opened = pp.create_transformer3w_from_parameters(
        net, hv[1], mv[3], lv[3], **three, shift_mv_degree=0, shift_lv_degree=0,
        tap_side="lv", tap_pos=1,
    )
    pp.create_transformer3w_from_parameters(
        net, hv[0], mv[3], lv[4], **three, tap_side="hv", tap_pos=0, in_service=False,
    )
    net.trafo3w["loss_side"] = ["hv", "mv", "lv", "hv", "hv"]
    net.trafo3w["vector_group"] = net.trafo3w["vector_group"].astype(object)
    net.trafo3w.loc[[star, other, opened], "vector_group"] = ["YN0yn0d5", "Dyn5yn11", None]
    pp.create_switch(net, lv[3], opened, "t3", closed=False)
    pp.create_switch(net, mv[3], opened, "t3", closed=True)
    pp.create_impedance(net, mv[0], mv[4], rft_pu=0.01, xft_pu=0.04, sn_mva=10.0)
    pp.create_impedance(
        net, lv[0], lv[4], rft_pu=0.02, xft_pu=0.03, sn_mva=5.0, gf_pu=0.001, bf_pu=0.01,
        gt_pu=0.001, bt_pu=0.01,
    )
    pp.create_impedance(net, mv[0], mv[1], rft_pu=0.1, xft_pu=0.1, sn_mva=1.0, in_service=False)
    for b, p in zip([*mv, *lv[:3], lv[4]], (9.0, 14.0, 12.0, 8.0, 2.0, 11.0, 3.0, 4.0, 1.0), strict=True):
        pp.create_load(net, b, p, 0.3 * p, type="MV Load")
    pp.create_ward(net, mv[4], ps_mw=0.8, qs_mvar=0.2, pz_mw=0.5, qz_mvar=-0.3)
    pp.create_ward(net, mv[2], ps_mw=0.4, qs_mvar=0.1, pz_mw=0.2, qz_mvar=0.1, in_service=False)
    pp.create_motor(net, lv[4], pn_mech_mw=1.2, cos_phi=0.88, efficiency_percent=94.0,
                    loading_percent=80.0, scaling=0.9)
    pp.create_motor(net, lv[0], pn_mech_mw=2.0, cos_phi=0.9, in_service=False)
    group = dict(sn_mva=0.1, vn_hv_kv=20.0, vn_lv_kv=0.4, vkr_percent=1.8, vk_percent=4.0,
                 pfe_kw=0.2, i0_percent=0.3)
    for b, (name, shift) in zip(low, (("Yzn5", 150.0), ("Dyn", 330.0), ("Dzn0", 0.0)), strict=True):
        pp.create_transformer_from_parameters(
            net, mv[4], b, **group, vector_group=name, shift_degree=shift)
        pp.create_load(net, b, 0.05, 0.01, type="Haushalt")
    # Open transformer switches: low side, high side, and an isolated bus behind one.
    for end, at in ((low[0], low[0]), (low[0], mv[4]), (pp.create_bus(net, 0.4),) * 2):
        t = pp.create_transformer_from_parameters(
            net, mv[4], end, **group, vector_group="Dyn5", shift_degree=150.0,
            tap_side="hv", tap_pos=1, tap_neutral=0, tap_min=-2, tap_max=2, tap_step_percent=2.5,
            tap_changer_type="Ratio")
        pp.create_switch(net, at, t, "t", closed=False)
    # Switched open at both ends: no voltage, unlike a branch out of service.
    line = pp.create_line(net, hv[0], hv[1], 10.0, "184-AL1/30-ST1A 110.0")
    unit = pp.create_transformer(net, mv[0], low[0], "0.4 MVA 20/0.4 kV")
    for bus, element, kind in ((hv[0], line, "l"), (hv[1], line, "l"), (mv[0], unit, "t"), (low[0], unit, "t")):
        pp.create_switch(net, bus, element, kind, closed=False)
    return net


def transmission() -> pp.pandapowerNet:
    """220/110 kV with every element that holds a voltage: generators alone, at one bus with
    different limits, at a coupled bus and at the external grid, a slack generator, extended
    wards, DC lines in both directions, and parts that are out of service or unsupplied."""
    net = pp.create_empty_network()
    ehv = [pp.create_bus(net, 220.0) for _ in range(6)]
    hv = [pp.create_bus(net, 110.0) for _ in range(6)]
    pp.create_ext_grid(net, ehv[0], vm_pu=1.03, va_degree=2.0)
    overhead = "490-AL1/64-ST1A 220.0"
    for a, b, km in ((0, 1, 60.0), (1, 2, 45.0), (2, 3, 80.0), (3, 0, 50.0), (1, 3, 70.0)):
        pp.create_line(net, ehv[a], ehv[b], km, overhead)
    pp.create_line(net, ehv[4], ehv[5], 20.0, overhead)  # an island of its own slack generator
    for a, b, km in ((0, 1, 25.0), (1, 2, 18.0), (2, 3, 30.0)):
        pp.create_line(net, hv[a], hv[b], km, "243-AL1/39-ST1A 110.0")
    unit = dict(sn_mva=150.0, vn_hv_kv=220.0, vn_lv_kv=110.0, vkr_percent=0.3, vk_percent=12.0,
                pfe_kw=60.0, i0_percent=0.05, shift_degree=150.0)
    pp.create_transformer_from_parameters(net, ehv[1], hv[0], **unit)
    pp.create_transformer_from_parameters(net, ehv[2], hv[3], **unit)
    pp.create_switch(net, hv[2], hv[4], "b", closed=True)
    pp.create_switch(net, hv[4], hv[5], "b", closed=False)
    for b, p in ((ehv[1], 80.0), (ehv[2], 140.0), (ehv[5], 20.0), (hv[0], 30.0), (hv[1], 45.0),
                 (hv[2], 25.0), (hv[3], 40.0), (hv[4], 5.0)):
        pp.create_load(net, b, p, 0.3 * p)
    pp.create_gen(net, ehv[3], 120.0, vm_pu=1.02, scaling=0.9, min_q_mvar=-60.0, max_q_mvar=90.0)
    pp.create_gen(net, hv[1], 15.0, vm_pu=1.01, min_q_mvar=-5.0, max_q_mvar=8.0)
    pp.create_gen(net, hv[1], 25.0, vm_pu=1.01, min_q_mvar=-20.0, max_q_mvar=30.0)
    pp.create_gen(net, hv[1], 10.0, vm_pu=1.01)
    pp.create_gen(net, hv[2], 12.0, vm_pu=1.005, min_q_mvar=-9.0, max_q_mvar=1.0)
    pp.create_gen(net, hv[4], 8.0, vm_pu=1.005, min_q_mvar=-4.0, max_q_mvar=2.0)
    pp.create_gen(net, ehv[0], 30.0, vm_pu=1.03, min_q_mvar=-15.0, max_q_mvar=25.0)
    pp.create_gen(net, ehv[4], 0.0, vm_pu=1.0, slack=True)
    pp.create_gen(net, hv[3], 50.0, vm_pu=1.07, in_service=False)
    pp.create_gen(net, hv[5], 5.0, vm_pu=1.0)
    ward = dict(ps_mw=6.0, qs_mvar=2.0, pz_mw=3.0, qz_mvar=-1.5, r_ohm=1.0, x_ohm=14.0)
    pp.create_xward(net, hv[3], **ward, vm_pu=1.02)
    pp.create_xward(net, ehv[2], **ward, vm_pu=0.99)
    pp.create_xward(net, hv[0], **ward, vm_pu=1.05, in_service=False)
    dc = dict(loss_percent=1.2, loss_mw=0.4)
    pp.create_dcline(net, ehv[1], ehv[2], p_mw=30.0, **dc, vm_from_pu=1.015, vm_to_pu=1.01,
                     min_q_from_mvar=-40.0, max_q_from_mvar=40.0)
    pp.create_dcline(net, hv[0], ehv[3], p_mw=-12.0, **dc, vm_from_pu=1.0, vm_to_pu=1.02)
    pp.create_dcline(net, hv[3], ehv[3], p_mw=9.0, **dc, vm_from_pu=1.1, vm_to_pu=1.1,
                     in_service=False)
    return net


def limited() -> pp.pandapowerNet:
    """The same grid with the generators at hv[1], hv[2] and ehv[3] at their limits."""
    net = transmission()
    net.gen.loc[[0, 1, 2, 3], ["min_q_mvar", "max_q_mvar"]] = [
        [-60.0, 5.0], [-2.0, 1.0], [-4.0, 3.0], [-1.0, 2.0]]
    return net


def phase_shifters() -> pp.pandapowerNet:
    """A 110 kV and a 20 kV ring joined by transformers with every kind of phase shift: no
    multiple of 30 degrees, taps at an angle, ideal phase shifters and tap tables, at each side,
    with two and three windings, at the terminals and the star point."""
    net = pp.create_empty_network()
    hv = [pp.create_bus(net, 110.0) for _ in range(7)]
    mv = [pp.create_bus(net, 20.0) for _ in range(9)]
    lv = [pp.create_bus(net, 10.0) for _ in range(6)]
    pp.create_ext_grid(net, hv[0], vm_pu=1.01, s_sc_max_mva=3500.0, rx_max=0.1,
                       s_sc_min_mva=2000.0, rx_min=0.15)
    for k, b in enumerate(hv):
        pp.create_line(net, b, hv[(k + 1) % 7], 8.0 + k, "184-AL1/30-ST1A 110.0")
    for k, b in enumerate(mv):
        pp.create_line(net, b, mv[(k + 1) % 9], 4.0 + k, "NA2XS2Y 1x150 RM/25 12/20 kV")
    tables = []
    for number, (angle, z) in enumerate(((3.0, 1.0), (-2.5, 1.1), (4.0, 0.9), (-3.0, 1.05), (2.0, 0.95))):
        for step in (-1, 0, 1):
            row = {"id_characteristic": number, "step": step, "voltage_ratio": 1 + 0.015 * step,
                   "angle_deg": angle * step, "vk_percent": 12.0 * z**step, "vkr_percent": 0.4 * z**step}
            for side, vk, vkr in (("hv", 11.0, 0.4), ("mv", 6.0, 0.45), ("lv", 17.5, 0.5)):
                row |= {f"vk_{side}_percent": vk * z**step, f"vkr_{side}_percent": vkr * z**step}
            tables.append(row)
    net["trafo_characteristic_table"] = pd.DataFrame(tables)

    def tap(side: str, pos: int, kind: str = "Ratio", percent: float = np.nan, degree: float = np.nan,
            table: int | None = None) -> dict:
        return dict(tap_side=side, tap_pos=pos, tap_neutral=0, tap_min=-9, tap_max=9,
                    tap_step_percent=percent, tap_step_degree=degree, tap_changer_type=kind,
                    tap_dependency_table=table is not None, id_characteristic_table=table)

    two = dict(sn_mva=25.0, vn_hv_kv=110.0, vn_lv_kv=20.0, vkr_percent=0.4, vk_percent=12.0, pfe_kw=14.0,
               i0_percent=0.07)
    for k, (group, shift, changer) in enumerate((
        (None, 2.5, tap("hv", 0, percent=1.5)),
        ("YNyn0", 0.0, tap("hv", 3, percent=1.2, degree=90.0)),
        ("YNyn0", 0.0, tap("lv", -2, "Symmetrical", percent=1.5, degree=60.0)),
        ("YNyn0", 357.0, tap("hv", -4, percent=-1.0, degree=-120.0)),
        ("YNyn0", 0.0, tap("hv", 2, "Ideal", degree=1.5)),
        ("YNyn", -1.0, tap("lv", 3, "Ideal", percent=1.0)),
        ("YNyn0", 0.0, tap("hv", 1, "Tabular", table=0)),
        ("YNyn0", 1.0, tap("lv", -1, "Tabular", table=1)),
        ("YNyn0", 0.0, tap("lv", 0, "Tabular", table=2)),
    )):
        pp.create_transformer_from_parameters(
            net, hv[k % 7], mv[k], **two, vector_group=group, shift_degree=shift, **changer)
    # Off the rings: a delta winding, and one opened by a switch.
    pp.create_transformer_from_parameters(
        net, hv[2], lv[0], **{**two, "vn_lv_kv": 10.0}, vector_group="YNd5", shift_degree=147.0,
        **tap("hv", 2, percent=1.5, degree=80.0))
    opened = pp.create_transformer_from_parameters(
        net, hv[3], mv[0], **two, vector_group="YNyn0", shift_degree=4.0, **tap("lv", 2, percent=1.5, degree=90.0))
    pp.create_switch(net, mv[0], opened, "t", closed=False)
    three = dict(
        vn_hv_kv=110.0, vn_mv_kv=20.0, vn_lv_kv=10.0, sn_hv_mva=40.0, sn_mv_mva=40.0, sn_lv_mva=15.0,
        vk_hv_percent=11.0, vk_mv_percent=6.0, vk_lv_percent=17.5, vkr_hv_percent=0.4, vkr_mv_percent=0.45,
        vkr_lv_percent=0.5, pfe_kw=30.0, i0_percent=0.1)
    for k, (group, shifts, star, changer) in enumerate((
        (None, (0.0, 150.0), False, tap("hv", 3, percent=1.0, degree=60.0)),
        ("YN0yn0d5", (2.0, 148.0), True, tap("hv", 2, percent=1.5, degree=90.0)),
        ("YN0yn0yn0", (-1.5, 3.0), True, tap("mv", -2, percent=1.0, degree=45.0)),
        (None, (0.0, 0.0), False, tap("mv", 2, "Ideal", degree=1.0)),
        ("YN0yn0d5", (0.0, 150.0), False, tap("lv", 1, "Tabular", table=3)),
        ("YN0yn0d5", (0.0, 150.0), True, tap("hv", -1, "Tabular", table=4)),
    )):
        table = changer.pop("id_characteristic_table")
        dependent = changer.pop("tap_dependency_table")
        t = pp.create_transformer3w_from_parameters(
            net, hv[k + 1], mv[k + 2], lv[k], **three, vector_group=group, shift_mv_degree=shifts[0],
            shift_lv_degree=shifts[1], tap_at_star_point=star, **changer)
        net.trafo3w.loc[t, ["tap_dependency_table", "id_characteristic_table"]] = [dependent, table]
    net.trafo3w["tap_dependency_table"] = net.trafo3w["tap_dependency_table"].astype(bool)
    for k, b in enumerate((*mv, *lv)):
        pp.create_load(net, b, 4.0 + 0.5 * k, 1.0)
    return net


def start_shifted(net: pp.pandapowerNet) -> None:
    """Results to start from: pandapower does not find the solution from its own start, so the
    shifts of the rated ratios rise in steps."""
    columns = [("trafo", "shift_degree"), ("trafo3w", "shift_mv_degree"), ("trafo3w", "shift_lv_degree")]
    shifts = [net[t][c].copy() for t, c in columns]
    for k in range(5):
        for (table, column), shift in zip(columns, shifts, strict=True):
            net[table][column] = shift.where(shift < 180, shift - 360) * k / 4
        pp.runpp(net, trafo_model="pi", max_iteration=30, init="results" if k else "dc")
    for (table, column), shift in zip(columns, shifts, strict=True):
        net[table][column] = shift


NETS = {
    "kerber_landnetz": pn.create_kerber_landnetz_kabel_1,
    "kerber_vorstadtnetz": pn.create_kerber_vorstadtnetz_kabel_1,
    "cigre_lv": pn.create_cigre_network_lv,
    "cigre_mv": lambda: pn.create_cigre_network_mv(with_der="all"),
    "meshed": meshed,
    "industrial": industrial,
    "phase_shifters": phase_shifters,
    "gb_reduced": pn.GBreducednetwork,
    "iceland": pn.iceland,
    "transmission": transmission,
    "transmission_limited": limited,
}


# runpp options of a network, kept in the fixture.
OPTIONS = {"transmission_limited": {"enforce_q_lims": True}}

LOGGED = [
    "res_bus.vm_pu", "res_bus.va_degree", "res_line.loading_percent", "res_line.i_ka",
    "res_trafo.loading_percent", "res_ext_grid.p_mw", "res_ext_grid.q_mvar",
    "res_load.p_mw", "res_sgen.p_mw", "res_storage.p_mw",
]


def tap_control() -> None:
    """Discrete tap controllers in pandapower's control loop, 60 seeded cases of supply voltage
    and loads: a 110/20 kV transformer tapped at its high-voltage side, below it a 20/0.4 kV one
    with a set point and a tap at the low-voltage side, and one that feeds a 20 kV bus from
    0.4 kV and regulates its high-voltage side."""
    net = pp.create_empty_network()
    hv, mv, far = pp.create_bus(net, 110.0), pp.create_bus(net, 20.0), pp.create_bus(net, 20.0)
    lv, up = pp.create_bus(net, 0.4), pp.create_bus(net, 20.0)
    pp.create_ext_grid(net, hv, s_sc_max_mva=1e9, rx_max=0.1)  # gridflow sees it as stiff
    tap = dict(tap_neutral=0, tap_pos=0, tap_changer_type="Ratio", pfe_kw=0.0, i0_percent=0.0,
               shift_degree=0)
    pp.create_transformer_from_parameters(
        net, hv, mv, 40.0, 110.0, 20.0, 0.4, 12.0, tap_side="hv", tap_min=-9, tap_max=9,
        tap_step_percent=1.5, **tap)
    pp.create_line(net, mv, far, 6.0, "NA2XS2Y 1x150 RM/25 12/20 kV")
    pp.create_transformer_from_parameters(
        net, far, lv, 0.63, 20.0, 0.4, 1.2, 4.0, tap_side="lv", tap_min=-4, tap_max=4,
        tap_step_percent=2.5, **tap)
    pp.create_transformer_from_parameters(
        net, up, lv, 0.4, 20.0, 0.4, 1.2, 4.0, tap_side="hv", tap_min=-4, tap_max=4,
        tap_step_percent=2.0, **tap)
    for bus in (mv, lv, up):
        pp.create_load(net, bus, 0.0)
    DiscreteTapControl(net, 0, 1.0, 1.025, side="lv", level=0)
    DiscreteTapControl.from_tap_step_percent(net, 1, 1.01, side="lv", tol=2e-3, level=1)
    DiscreteTapControl(net, 2, 0.99, 1.015, side="hv", level=2)
    rng = np.random.default_rng(18)
    cases = []
    for _ in range(60):
        net.trafo["tap_pos"] = 0
        vm = float(rng.uniform(0.9, 1.1))
        p = rng.uniform([0.0, -1.0, 0.0], [30.0, 1.0, 0.6])
        net.ext_grid["vm_pu"] = vm
        net.load["p_mw"], net.load["q_mvar"] = p, 0.3 * p
        pp.runpp(net, run_control=True, trafo_model="pi", tolerance_mva=1e-11)
        cases.append({"vm_pu": vm, "p_mw": p.tolist(), "tap_pos": net.trafo.tap_pos.tolist(),
                      "bus_vm_pu": net.res_bus.vm_pu.tolist()})
    net.trafo["tap_pos"] = 0
    doc = {"cases": cases, "controllers": [
        {"element": "trafo", "element_index": c.element_index, "side": c.side,
         "vm_lower_pu": float(c.vm_lower_pu), "vm_upper_pu": float(c.vm_upper_pu)}
        for c in net.controller.object]}
    for table in ("bus", "line", "trafo", "load", "ext_grid"):
        doc[table] = split(net[table].drop(columns=["geo", "name", "std_type"], errors="ignore"))
    (OUT / "tap_control").mkdir(exist_ok=True)
    path = OUT / "tap_control" / "cascade.json"
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print("tap control", len(cases), "cases, positions",
          [len({c["tap_pos"][k] for c in cases}) for k in range(3)])


def split(df: pd.DataFrame) -> dict:
    return json.loads(df.to_json(orient="split", double_precision=15))


def timeseries() -> None:
    """48 seeded steps on the Kerber Vorstadtnetz with PV, a battery and scaling factors:
    constant controllers write the profiles, pandapower's output writer logs the results."""
    rng = np.random.default_rng(13)
    random.seed(2026)
    net = pn.create_kerber_vorstadtnetz_kabel_1()
    buses = net.load.bus.to_numpy()
    for k, b in enumerate(buses[::12]):
        pp.create_sgen(net, b, 0.01, scaling=0.9 if k % 2 else 1.0)
    pp.create_storage(net, buses[5], 0.0, max_e_mwh=0.05)
    net.load.loc[net.load.index[::7], "scaling"] = 1.2
    steps = 48
    profiles = {
        ("load", "p_mw"): rng.uniform(0.0, 2.0, (steps, len(net.load))) * net.load.p_mw.to_numpy(),
        ("load", "q_mvar"): rng.uniform(0.0, 0.004, (steps, len(net.load))),
        ("sgen", "p_mw"): rng.uniform(0.0, 0.03, (steps, len(net.sgen))),
        ("storage", "p_mw"): rng.uniform(-0.02, 0.02, (steps, len(net.storage))),
        ("ext_grid", "vm_pu"): rng.uniform(0.98, 1.04, (steps, len(net.ext_grid))),
        ("ext_grid", "va_degree"): rng.uniform(-1.0, 1.0, (steps, len(net.ext_grid))),
    }
    frames = {}
    for (table, column), values in profiles.items():
        frame = pd.DataFrame(values, columns=net[table].index)
        frames[f"{table}.{column}"] = frame
        source = DFData(frame)
        ConstControl(net, table, column, element_index=net[table].index,
                     data_source=source, profile_name=net[table].index)
    writer = OutputWriter(net, output_path=None, log_variables=[])
    for name in LOGGED:
        writer.log_variable(*name.split("."))
    run_timeseries(net, time_steps=range(steps), trafo_model="pi", tolerance_mva=1e-11,
                   verbose=False)
    doc = {"profiles": {k: split(f) for k, f in frames.items()},
           "outputs": {k: split(writer.output[k]) for k in LOGGED}}
    for table in TABLES:
        df = net[table].drop(columns=["geo", "name", "std_type"], errors="ignore")
        doc[table] = split(df)
    # The controllers wrote the last step into the tables: the profiles' first values back.
    for (table, column), values in profiles.items():
        doc[table] = split(pd.DataFrame(**doc[table]).assign(**{column: values[0]}))
    (OUT / "timeseries").mkdir(exist_ok=True)
    path = OUT / "timeseries" / "kerber_vorstadtnetz.json"
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print("timeseries", steps, "steps, min vm", round(float(writer.output["res_bus.vm_pu"].min().min()), 6))


def industry_sc() -> pp.pandapowerNet:
    """110/20/10/0.4 kV with machines: two external grids, meshed cables, a generator at 10 kV, a
    low-voltage generator, motors at 10 and 0.4 kV, an asynchronous generator, a
    three-winding transformer with taps and a negative star arm, parallel transformers, an
    impedance, switches, and parts that are out of service or unsupplied."""
    net = pp.create_empty_network()
    hv = [pp.create_bus(net, 110.0) for _ in range(2)]
    mv = [pp.create_bus(net, 20.0) for _ in range(4)]
    ind = [pp.create_bus(net, 10.0) for _ in range(3)]
    low = [pp.create_bus(net, 0.4) for _ in range(5)]
    feeder = dict(s_sc_max_mva=3500.0, rx_max=0.1, s_sc_min_mva=2000.0, rx_min=0.15)
    pp.create_ext_grid(net, hv[0], vm_pu=1.03, va_degree=5.0, **feeder)
    pp.create_ext_grid(net, mv[3], s_sc_max_mva=400.0, rx_max=0.3, s_sc_min_mva=250.0, rx_min=0.4)
    pp.create_ext_grid(net, hv[1], **feeder, in_service=False)
    pp.create_line(net, hv[0], hv[1], 12.0, "184-AL1/30-ST1A 110.0")
    pp.create_transformer3w_from_parameters(
        net, hv[1], mv[0], ind[0], vn_hv_kv=112.0, vn_mv_kv=20.5, vn_lv_kv=10.4, sn_hv_mva=40.0,
        sn_mv_mva=40.0, sn_lv_mva=15.0, vk_hv_percent=11.0, vk_mv_percent=6.0,
        vk_lv_percent=25.0, vkr_hv_percent=0.4, vkr_mv_percent=0.45, vkr_lv_percent=0.5,
        pfe_kw=30.0, i0_percent=0.1, shift_mv_degree=0, shift_lv_degree=150, tap_side="hv",
        tap_pos=-4, tap_neutral=0, tap_min=-9, tap_max=9, tap_step_percent=1.5,
        tap_changer_type="Ratio",
    )
    cable = "NA2XS2Y 1x150 RM/25 12/20 kV"
    for a, b, km in ((0, 1, 3.0), (1, 2, 2.0), (2, 3, 4.0), (3, 0, 5.0)):
        pp.create_line(net, mv[a], mv[b], km, cable, parallel=2 if km == 2.0 else 1)
    pp.create_transformer(net, mv[1], low[0], "0.63 MVA 20/0.4 kV", tap_pos=1)
    pp.create_transformer(net, mv[2], low[1], "0.4 MVA 20/0.4 kV", tap_pos=-2, parallel=2)
    pp.create_line(net, low[0], low[2], 0.12, "NAYY 4x150 SE")
    tie = pp.create_line(net, low[2], low[1], 0.2, "NAYY 4x150 SE")
    pp.create_switch(net, low[1], tie, "l", closed=False)
    pp.create_switch(net, low[1], low[3], "b", closed=True)
    pp.create_impedance(net, ind[0], ind[1], rft_pu=0.01, xft_pu=0.05, sn_mva=10.0)
    pp.create_line(net, ind[1], ind[2], 0.4, "NA2XS2Y 1x240 RM/25 6/10 kV")
    net.line["endtemp_degree"] = np.linspace(80.0, 160.0, len(net.line))
    net.bus.loc[low[4], "in_service"] = True  # without supply
    pp.create_gen(net, ind[1], 5.0, sn_mva=8.0, vn_kv=10.5, xdss_pu=0.16, rdss_ohm=0.12, cos_phi=0.8)
    pp.create_gen(net, low[2], 0.1, sn_mva=0.15, vn_kv=0.4, xdss_pu=0.12, rdss_ohm=0.01, cos_phi=0.9)
    pp.create_gen(net, ind[2], 5.0, in_service=False)
    motor = dict(lrc_pu=5.5, efficiency_percent=95.0, efficiency_n_percent=95.0)
    pp.create_motor(net, ind[2], 2.0, 0.88, **motor, cos_phi_n=0.88, vn_kv=10.0, rx=0.1)
    pp.create_motor(net, low[3], 0.09, 0.85, **motor, cos_phi_n=0.86, vn_kv=0.4, rx=0.42)
    pp.create_motor(net, low[3], 0.09, 0.85, in_service=False)
    pp.create_sgen(net, low[0], 0.05, sn_mva=0.06, lrc_pu=6.0, rx=0.3, generator_type="async",
                   current_source=False)
    for b in (ind[2], low[1], low[2], low[4]):
        pp.create_load(net, b, 0.05, 0.02)
    return net


def inverter_sc() -> pp.pandapowerNet:
    """CIGRE's medium-voltage network with its open points and one converter unit."""
    net = pn.create_cigre_network_mv(with_der=False)
    net.ext_grid["s_sc_min_mva"], net.ext_grid["rx_min"] = 4000.0, 0.12
    net.line["endtemp_degree"] = 80.0
    pp.create_sgen(net, 8, 3.0, sn_mva=3.3, k=1.2)
    pp.create_sgen(net, 9, 3.0, sn_mva=3.3, current_source=False)
    return net


def inverters_sc() -> pp.pandapowerNet:
    """Kerber's village network with a converter at every load: no angles of theirs may exceed
    gridflow's sum of magnitudes."""
    net = pn.create_kerber_landnetz_kabel_1()
    net.ext_grid["s_sc_max_mva"], net.ext_grid["rx_max"] = 120.0, 0.35
    for b in net.load.bus.to_numpy():
        pp.create_sgen(net, b, 0.02, sn_mva=0.022, k=1.1)
    return net


# Option sets of calc_sc. Minimum currents without generators: pandapower keeps their
# correction for maximum currents.
SHORT_CIRCUITS = {
    "industry": (industry_sc, [
        dict(fault=f, case="max", ip=True, ith=True, **more)
        for f in ("3ph", "2ph")
        for more in ({}, {"lv_tol_percent": 6, "tk_s": 0.3}, {"r_fault_ohm": 0.05})
    ]),
    "cigre_mv": (inverter_sc, [
        dict(fault=f, case=c, ip=True, ith=True) for f in ("3ph", "2ph") for c in ("max", "min")
    ]),
    "phase_shifters": (phase_shifters, [dict(fault=f, ip=True) for f in ("3ph", "2ph")]),
    "kerber_landnetz": (inverters_sc, [dict(fault=f, ip=True) for f in ("3ph", "2ph")]),
}


def short_circuits() -> None:
    folder = OUT / "shortcircuit"
    folder.mkdir(exist_ok=True)
    for name, (make, runs) in SHORT_CIRCUITS.items():
        random.seed(2026)
        net = make()
        doc = {}
        for table in TABLES + tap_table(net):
            df = net[table].drop(columns=["geo", "name", "std_type"], errors="ignore")
            doc[table] = split(df)
        doc["runs"] = []
        for options in runs:
            sc.calc_sc(net, **options)
            doc["runs"].append({"options": options, "res_bus_sc": split(net.res_bus_sc)})
        if name == "industry":
            net.gen["in_service"] = False
            net.sgen["in_service"] = False  # pandapower counts it in minimum currents too
            for fault in ("3ph", "2ph"):
                options = dict(fault=fault, case="min", ip=True, ith=True)
                sc.calc_sc(net, **options)
                doc["runs"].append({"options": options, "without": ["gen", "sgen"],
                                    "res_bus_sc": split(net.res_bus_sc)})
        (folder / f"{name}.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        print("short circuit", name, len(doc["runs"]), "runs, max ikss",
              round(float(net.res_bus_sc.ikss_ka.max()), 4))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in NETS.items():
        random.seed(2026)  # the Kerber builders draw line types at random
        net = make()
        options = OPTIONS.get(name, {})
        if name == "phase_shifters":
            start_shifted(net)
            options = {"init": "results"}
        pp.runpp(net, trafo_model="pi", tolerance_mva=1e-11, **options)
        doc = {"options": options}
        for table in TABLES + tap_table(net) + RESULTS:
            df = net[table].drop(columns=["geo", "name", "std_type"], errors="ignore")
            doc[table] = json.loads(df.to_json(orient="split", double_precision=15))
        (OUT / f"{name}.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        print(name, len(net.bus), "buses, min vm", round(float(net.res_bus.vm_pu.min()), 6))
    timeseries()
    tap_control()
    short_circuits()


if __name__ == "__main__":
    main()
