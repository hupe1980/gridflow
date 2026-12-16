"""pandapower's bundled networks and SimBench: every network gridflow can represent agrees
with pandapower, with and without reactive limits and in short circuit, SimBench time series
agree, and so do networks read from pandapower's JSON text and SimBench's CSV tables.

Run: uv run --project oracle python oracle/pandapower_check.py
Networks are loaded from the installed packages at run time and nothing is written
(SimBench data, Meinecke et al. 2020, Energies 13(12), 3290, are under the Open Database
License). Exits 1 when any result table deviates by more than 1e-6 or is refused for another
reason than those of BEYOND.
"""

from __future__ import annotations

import inspect
import json
import logging
import random
import sys
import warnings

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pandapower.shortcircuit as sc
import pandas as pd
import simbench as sb
from simbench.networks import extract_simbench_grids_from_csv as sbx
from simbench.networks.simbench_code import get_simbench_code_and_parameters

import gridflow
import gridflow.pandapower as gpp

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)  # calc_sc warns on every thermal current
TOLERANCE = 1e-6
# Every LV, MV, HV and EHV network and the combined ones.
CODES = [
    *(f"1-LV-{t}--0-sw" for t in ("rural1", "rural2", "rural3", "semiurb4", "semiurb5", "urban6")),
    *(f"1-MV-{t}--0-sw" for t in ("rural", "semiurb", "urban", "comm")),
    "1-HV-mixed--0-sw",
    "1-HV-urban--0-sw",
    *(f"1-MVLV-{t}-all-0-sw" for t in ("rural", "semiurb", "urban", "comm")),
    "1-HVMV-mixed-all-0-sw",
    "1-HVMV-urban-all-0-sw",
    "1-EHV-mixed--0-sw",
    "1-EHVHV-mixed-all-0-sw",
]
# Scenarios with storage and DC lines, and the whole grid of every level.
CSV_CODES = [
    *CODES,
    "1-LV-semiurb4--2-sw",
    "1-MV-comm--2-sw",
    "1-HV-urban--2-sw",
    "1-EHV-mixed--2-sw",
    "1-MVLV-rural-all-1-sw",
    "1-EHVHVMVLV-mixed-all-2-sw",
]
STEPS = 96
# Why gridflow refuses a network: equivalents that are no physical line or transformer
# (negative resistance, capacitance or short-circuit voltage).
BEYOND = {"negative", "out_of_range", "negative_resistance"}
# Tables with power electronics and direct-current elements, which gridflow does not model.
UNMODELLED = ("svc", "tcsc", "ssc", "vsc", "bus_dc", "line_dc")
# Networks with more than one variant, by the argument that selects it.
VARIANTS = {
    "create_cigre_network_mv": [{"with_der": d} for d in (False, "pv_wind", "all")],
    "create_synthetic_voltage_control_lv_network": [
        {"network_class": c}
        for c in ("rural_1", "rural_2", "village_1", "village_2", "suburb_1")
    ],
    "ieee_european_lv_asymmetric": [
        {"scenario": c} for c in ("on_peak_566", "off_peak_1", "off_peak_1440")
    ],
    "mv_oberrhein": [{"scenario": c} for c in ("load", "generation")],
}


def worst(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.nanmax(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def bundled() -> list[tuple[str, pp.pandapowerNet]]:
    """Every network pandapower ships that builds without further arguments, with its
    variants, and has no in-service element gridflow does not model."""
    found = []
    for name, make in sorted(inspect.getmembers(pn, inspect.isfunction)):
        parameters = inspect.signature(make).parameters.values()
        required = [p for p in parameters if p.default is p.empty and p.kind is p.POSITIONAL_OR_KEYWORD]
        if required:
            continue
        for options in VARIANTS.get(name, [{}]):
            random.seed(2026)  # some builders draw at random
            try:
                net = make(**options)
            except Exception as e:  # needs a download or an extra package
                print(f"{name:60} not built: {type(e).__name__}")
                continue
            if not isinstance(net, pp.pandapowerNet) or len(net.bus) == 0:
                continue
            tables = (net.get(t) for t in UNMODELLED)
            if any(t is not None and len(t) and ("in_service" not in t or t.in_service.any()) for t in tables):
                continue
            found.append((" ".join([name, *map(str, options.values())]), net))
    return found


def left_limit(net: pp.pandapowerNet) -> bool:
    """Whether pandapower holds a generator at a reactive limit that its voltage does not
    explain: it fixes a limited generator for good, also where a later round could free it."""
    q, vm, g = net.res_gen.q_mvar, net.res_gen.vm_pu, net.gen
    if not {"min_q_mvar", "max_q_mvar"} <= set(g.columns):
        return False
    at_low = (q - g.min_q_mvar).abs() < 1e-6
    at_high = (q - g.max_q_mvar).abs() < 1e-6
    stuck = (at_low & ~at_high & (vm < g.vm_pu - 1e-7)) | (at_high & ~at_low & (vm > g.vm_pu + 1e-7))
    return bool((stuck & g.in_service & (vm > 0)).any())


def tables(net: pp.pandapowerNet) -> dict[str, pd.DataFrame]:
    return {t: net[t].copy() for t in gpp._RESULTS if t in net and len(net[t])}


def worst_result(got: dict[str, pd.DataFrame], want: dict[str, pd.DataFrame]) -> float:
    """The largest deviation over every column of every result table: per unit for voltages,
    otherwise relative to the column's largest entry (at least 1)."""
    out = 0.0
    for table, expected in want.items():
        for column in expected.columns:
            a, b = (f[column].to_numpy(dtype=float) for f in (got[table], expected))
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                print(f"  {table}.{column}: other missing values")
                return np.inf
            scale = max(1.0, float(np.nanmax(np.abs(b), initial=0.0)))
            deviation = float(np.nanmax(np.abs(a - b), initial=0.0)) / scale
            if deviation > TOLERANCE:
                print(f"  {table}.{column}: {deviation:.1e}")
            out = max(out, deviation)
    return out


def reference(net: pp.pandapowerNet, **options: bool) -> None:
    """pandapower's power flow as exact as it gets."""
    try:
        pp.runpp(net, trafo_model="pi", tolerance_mva=1e-10, **options)
    except pp.LoadflowNotConverged:  # large networks stop short of it
        pp.runpp(net, trafo_model="pi", tolerance_mva=1e-8, **options)


def runpp(net: pp.pandapowerNet, **options: bool) -> float | str:
    """The largest deviation, or why there is nothing to compare."""
    try:
        reference(net, **options)
    except pp.LoadflowNotConverged:
        try:
            gpp.runpp(net, **options)
        except gridflow.Error as e:
            if e.kind != "not_converged":
                raise
            return "neither finds a solution"
        # pandapower's rounds of limits may end without a solution.
        return "only gridflow finds a solution" if options else np.inf
    want = tables(net)
    if options and left_limit(net):
        gpp.runpp(net, **options)
        return "pandapower leaves a generator at a limit it could leave"
    gpp.runpp(net, **options)
    return worst_result(tables(net), want)


def residual(net: pp.pandapowerNet) -> float | str:
    """pandapower's own voltages checked on gridflow's model: the largest relative current
    mismatch of any island (gridflow.pandapower.check)."""
    try:
        reference(net)
    except pp.LoadflowNotConverged:
        return "pandapower finds no solution"
    islands = gpp.check(net).islands
    return float(islands["relative"].max(initial=0.0))


def with_short_circuit_data(net: pp.pandapowerNet) -> None:
    """Gives a power flow network uniform short-circuit data and leaves out what calc_sc does
    not take or where pandapower departs from the method (see the stored networks for
    generators): external grids in place of slack generators, no other generators, one
    converter, 50 Hz."""
    net.f_hz = 50.0
    for table in ("ward", "xward", "dcline", "motor"):
        net[table]["in_service"] = False
    slack = net.gen.slack.fillna(False).astype(bool) & net.gen.in_service.astype(bool)
    for b in set(net.gen.bus[slack]) - set(net.ext_grid.bus):
        pp.create_ext_grid(net, b)
    net.gen["in_service"] = False
    for column, value in {"s_sc_max_mva": 3e3, "s_sc_min_mva": 2e3, "rx_max": 0.1, "rx_min": 0.2}.items():
        net.ext_grid[column] = value
    net.line["endtemp_degree"] = np.linspace(40.0, 160.0, len(net.line))
    net.sgen["in_service"] = np.arange(len(net.sgen)) == 0
    net.sgen["sn_mva"] = net.sgen.p_mw.abs() + 0.1
    net.sgen["k"], net.sgen["current_source"], net.sgen["generator_type"] = 1.2, True, None


def short_circuit(net: pp.pandapowerNet) -> float:
    """The largest relative deviation of maximum three-phase and minimum two-phase faults at
    every bus. Left out, as pandapower departs from the method: the peak and thermal current
    at a capacitive fault impedance (its peak factor exceeds 2), the thermal current at a peak
    factor near 2 (it drops the direct-current share), and minimum currents of networks with a
    bus at exactly 1 kV (it takes it for medium voltage)."""
    with_short_circuit_data(net)
    out = 0.0
    for fault, case in (("3ph", "max"), ("2ph", "min")):
        if case == "min" and (net.bus.vn_kv == 1.0).any():
            continue
        options = dict(fault=fault, case=case, ip=True, ith=True)
        gpp.calc_sc(net, **options)
        a = net.res_bus_sc.astype(float)
        sc.calc_sc(net, **options)
        b = net.res_bus_sc.astype(float)
        capacitive, undamped = b.xk_ohm < 0, b.ip_ka > 1.98 * np.sqrt(2) * b.ikss_ka
        a["ip_ka"] = a.ip_ka.where(~capacitive, b.ip_ka)
        a["ith_ka"] = a.ith_ka.where(~(capacitive | undamped), b.ith_ka)
        if not a.isna().equals(b.isna()):
            return np.inf
        # rk_ohm may vanish, so impedances are compared to their magnitude.
        z = np.hypot(b.rk_ohm, b.xk_ohm)
        scale = b.abs().assign(rk_ohm=z, xk_ohm=z)
        out = max(out, float(((a - b).abs() / scale).max().max()))
    return out


def timeseries(code: str) -> float:
    """The first day of quarter hours, against a loop of pandapower power flows."""
    net = sb.get_simbench_net(code)
    profiles = {
        key: frame.iloc[:STEPS]
        for key, frame in sb.get_absolute_values(net, profiles_instead_of_study_cases=True).items()
    }
    got = gpp.run_timeseries(net, profiles)
    deviation = 0.0
    for k in range(STEPS):
        for (table, column), frame in profiles.items():
            if len(frame.columns):
                net[table].loc[frame.columns, column] = frame.iloc[k].to_numpy()
        pp.runpp(net, trafo_model="pi", tolerance_mva=1e-8)
        deviation = max(deviation, worst(got["res_bus.vm_pu"].iloc[k], net.res_bus.vm_pu))
    return deviation


def taps() -> float:
    """pandapower 3: a Symmetrical tap without an angle acts as a Ratio tap."""
    net = sb.get_simbench_net("1-MV-urban--0-sw")
    net.trafo["tap_changer_type"] = "Ratio"
    pp.runpp(net, trafo_model="pi", tolerance_mva=1e-8)
    ratio = net.res_bus.vm_pu.to_numpy()
    net.trafo["tap_changer_type"] = "Symmetrical"
    pp.runpp(net, trafo_model="pi", tolerance_mva=1e-8)
    symmetrical = net.res_bus.vm_pu.to_numpy()
    gpp.runpp(net)
    return max(worst(ratio, symmetrical), worst(ratio, net.res_bus.vm_pu))


def difference(a: object, b: object) -> float:
    """The largest relative difference of two JSON values; infinite for other differences."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return max((difference(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return max((difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, float) and isinstance(b, float) and a != b:
        return abs(a - b) / max(abs(a), abs(b))
    return 0.0 if a == b else np.inf


def from_text(net: pp.pandapowerNet) -> float:
    """A network read from the text of its file is the one read from its tables, up to the
    15 decimals pandapower writes."""
    a = gridflow.Grid.from_pandapower(net).to_json()
    b = gridflow.Grid.from_pandapower_json(pp.to_json(net)).to_json()
    return difference(json.loads(a), json.loads(b))


def csv_texts(code: str) -> dict[str, str]:
    """The tables of a SimBench grid as the texts of its CSV files."""
    _, parameters = get_simbench_code_and_parameters(code)
    path = sbx.complete_data_path(parameters[5])
    data = sbx.get_extracted_csv_data(sbx.get_relevant_subnets(parameters, path), path)
    return {
        name: table.to_csv(sep=";", index=False, na_rep="NULL")
        for name, table in data.items()
        if isinstance(table, pd.DataFrame) and len(table.columns) and "Profile" not in name
    }


def simbench_csv(code: str) -> float:
    """Voltages from the CSV tables. The simbench package leaves ``tap_changer_type`` blank,
    which makes pandapower 3 ignore the tap positions; they count here."""
    texts = csv_texts(code)
    named = gridflow.Grid.from_simbench_csv(texts)
    model = json.loads(named.to_json())
    for source in model["sources"]:
        source["sk_va"] = 1e13
    grid = gridflow.Grid.from_json(json.dumps(model))
    solved = gpp._solve_ideal(grid, model, {}, 1).nodes
    u = dict(zip(solved["node"].tolist(), solved["u_pu"][0].tolist(), strict=True))
    net = sb.get_simbench_net(code)
    net.trafo["tap_changer_type"] = "Ratio"
    reference(net)
    got = np.array([u[named.id("Node", name)] for name in net.bus.name])
    return worst(np.where(got > 0, got, np.nan), net.res_bus.vm_pu)


def main() -> int:
    failed, beyond = False, 0
    nets = bundled()
    checks = [(name, lambda net=net: runpp(net)) for name, net in nets]
    checks += [
        (f"{name} limits", lambda net=net: runpp(net, enforce_q_lims=True))
        for name, net in nets
        if len(net.gen)
    ]
    checks += [(c, lambda c=c: runpp(sb.get_simbench_net(c))) for c in CODES]
    checks += [(f"{name} pandapower's voltages", lambda net=net: residual(net)) for name, net in nets]
    checks += [
        (f"{c} pandapower's voltages", lambda c=c: residual(sb.get_simbench_net(c))) for c in CODES
    ]
    checks += [(f"{name} as a file", lambda net=net: from_text(net)) for name, net in nets]
    checks += [(f"{c} as CSV tables", lambda c=c: simbench_csv(c)) for c in CSV_CODES]
    # Last on the bundled networks: it changes them.
    checks += [(f"{name} short circuit", lambda net=net: short_circuit(net)) for name, net in nets]
    checks += [
        (f"{c} short circuit", lambda c=c: short_circuit(sb.get_simbench_net(c))) for c in CODES
    ]
    checks += [
        (f"run_timeseries {c}", lambda c=c: timeseries(c))
        for c in ("1-LV-rural1--0-sw", "1-MV-semiurb--0-sw", "1-EHV-mixed--0-sw")
    ]
    checks.append(("Symmetrical tap as Ratio", taps))
    for name, check in checks:
        try:
            deviation = check()
        except gridflow.Error as e:
            rules = {p["rule"] for p in e.problems or []}
            known = bool(rules) and rules <= BEYOND
            print(f"{name:60} {'beyond the model' if known else 'REFUSED'}: {str(e)[:200]}", flush=True)
            failed |= not known
            beyond += known
            continue
        if isinstance(deviation, str):
            print(f"{name:60} not compared: {deviation}", flush=True)
            continue
        failed |= not deviation <= TOLERANCE
        print(f"{name:60} {deviation:.1e}", flush=True)
    print(f"{len(nets)} bundled and {len(CODES)} SimBench networks; {beyond} runs beyond the model")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
