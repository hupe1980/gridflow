"""Benchmark gridflow against Power Grid Model on the same grids, same machine, and against
pandapower on a public feeder, a transmission test case and a SimBench network.

Run: uv run --project oracle python oracle/bench.py [--quick | --pandapower]
These solve-only and specialized timings are exploratory. Use just bench for
validated comparisons that consume equivalent output. Power Grid Model and gridflow solve the same input (power flow, state
estimation, short circuit, N-1); times are the median of repeated runs, construction of the
model excluded. pandapower and gridflow's drop-in `runpp` solve the Kerber Vorstadtnetz,
conversion included, and the IEEE 118-bus case with generators holding voltages; both
`run_timeseries` run a SimBench year of quarter hours.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
from power_grid_model import (
    CalculationMethod,
    ComponentType as C,
    DatasetType,
    LoadGenType,
    PowerGridModel,
    initialize_array,
)
from power_grid_model.enum import FaultPhase, FaultType, TapChangingStrategy
from power_grid_model.utils import json_serialize

import gridflow

ROOT = Path(__file__).resolve().parent.parent


def radial(nodes: int, seed: int = 1) -> dict:
    """A 10 kV feeder tree with one 0.4 kV transformer station per 25 nodes."""
    rng = np.random.default_rng(seed)
    n = initialize_array(DatasetType.input, C.node, nodes)
    n["id"] = np.arange(nodes)
    n["u_rated"] = 10e3
    parent = np.array([0] + [int(rng.integers(max(0, k - 40), k)) for k in range(1, nodes)])
    lines = initialize_array(DatasetType.input, C.line, nodes - 1)
    lines["id"] = np.arange(nodes, 2 * nodes - 1)
    lines["from_node"] = parent[1:]
    lines["to_node"] = np.arange(1, nodes)
    lines["from_status"] = lines["to_status"] = 1
    length = rng.uniform(0.1, 0.6, nodes - 1)
    lines["r1"], lines["x1"], lines["c1"], lines["tan1"] = 0.2 * length, 0.1 * length, 0.25e-6 * length, 0.0
    lines["r0"], lines["x0"], lines["c0"], lines["tan0"] = 0.6 * length, 0.3 * length, 0.15e-6 * length, 0.0
    lines["i_n"] = 300.0
    source = initialize_array(DatasetType.input, C.source, 1)
    source["id"], source["node"], source["status"], source["u_ref"] = 2 * nodes, 0, 1, 1.03
    loads = initialize_array(DatasetType.input, C.sym_load, nodes - 1)
    loads["id"] = np.arange(2 * nodes + 1, 3 * nodes)
    loads["node"] = np.arange(1, nodes)
    loads["status"] = 1
    loads["type"] = LoadGenType.const_power
    loads["p_specified"] = rng.uniform(2e3, 12e3, nodes - 1)
    loads["q_specified"] = 0.3 * loads["p_specified"]
    return {C.node: n, C.line: lines, C.source: source, C.sym_load: loads}


def measured_feeder(data, stride=1):
    """Meter the feeder head and one load in every stride."""
    nodes = len(data[C.node])
    loads = data[C.sym_load][::stride]
    vs = initialize_array(DatasetType.input, C.sym_voltage_sensor, 1)
    vs["id"], vs["measured_object"], vs["u_sigma"], vs["u_measured"] = 4 * nodes, 0, 20.0, 10.3e3
    ps = initialize_array(DatasetType.input, C.sym_power_sensor, len(loads))
    ps["id"] = 4 * nodes + 1 + np.arange(len(loads))
    ps["measured_object"], ps["measured_terminal_type"], ps["power_sigma"] = loads["id"], 4, 200.0
    ps["p_measured"], ps["q_measured"] = loads["p_specified"], loads["q_specified"]
    se_data = {**data, C.sym_voltage_sensor: vs, C.sym_power_sensor: ps}
    return se_data


def profiles(data: dict, scenarios: int, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hours = np.arange(scenarios)
    daily = 0.6 + 0.4 * np.sin(2 * np.pi * (hours % 24) / 24 - 1.5)
    return daily[:, None] * rng.uniform(0.5, 1.5, (scenarios, len(data[C.sym_load])))


def median_time(run, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        run()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def pandapower_section(steps: int) -> dict:
    """Kerber Vorstadtnetz (294 buses): one power flow with pandapower and with gridflow's
    drop-in runpp, and a year of hourly load steps: pandapower's power flow per step (loads
    updated in place, the fastest pandapower loop) against one gridflow batch. And calc_sc of
    both with a converter at every third load."""
    import warnings

    warnings.filterwarnings("ignore")
    import copy

    import pandapower as pp
    import pandapower.networks as pn
    from pandapower.shortcircuit import calc_sc

    import gridflow.pandapower as gpp

    net = pn.create_kerber_vorstadtnetz_kabel_1()
    loads = net.load
    fed = copy.deepcopy(net)
    fed.ext_grid["s_sc_max_mva"], fed.ext_grid["rx_max"] = 120.0, 0.35
    for b in loads.bus.to_numpy()[::3]:
        pp.create_sgen(fed, b, 0.01, sn_mva=0.01, k=1.1)
    rng = np.random.default_rng(3)
    scale = rng.lognormal(0.0, 0.4, (steps, len(loads)))
    p0, q0 = loads.p_mw.to_numpy(), loads.q_mvar.to_numpy()

    def pandapower_year():
        for k in range(steps):
            net.load["p_mw"] = p0 * scale[k]
            net.load["q_mvar"] = q0 * scale[k]
            pp.runpp(net)
        net.load["p_mw"], net.load["q_mvar"] = p0, q0

    grid = gridflow.Grid.from_pandapower(net)
    update = {"loads": {"id": gpp.element_id("load", loads.index), "p_w": p0 * 1e6 * scale,
                        "q_var": q0 * 1e6 * scale}}
    return {
        "buses": len(net.bus),
        "converters": len(fed.sgen),
        "steps": steps,
        "pandapower": pp.__version__,
        "seconds": {
            "runpp": {
                "gridflow": median_time(lambda: gpp.runpp(net), 50),
                "pandapower": median_time(lambda: pp.runpp(net), 50),
            },
            "calc_sc": {
                "gridflow": median_time(lambda: gpp.calc_sc(fed, ip=True, ith=True), 50),
                "pandapower": median_time(lambda: calc_sc(fed, ip=True, ith=True), 20),
            },
            "year": {
                "gridflow_1_thread": median_time(lambda: grid.solve_batch(update, symmetry="symmetric", threads=1), 3),
                "gridflow": median_time(lambda: grid.solve_batch(update, symmetry="symmetric"), 3),
                "pandapower": median_time(pandapower_year, 1),
            },
        },
    }


def generator_section(steps: int, pandapower_steps: int) -> dict:
    """IEEE 118-bus case (53 generators holding a voltage): one power flow with pandapower and
    with gridflow's drop-in runpp, without and with the generators' reactive limits, and a
    year of hourly load steps with limits, pandapower's loop timed on fewer steps and scaled."""
    import warnings

    warnings.filterwarnings("ignore")
    import pandapower as pp
    import pandapower.networks as pn

    import gridflow.pandapower as gpp

    net = pn.case118()
    loads = net.load
    scale = np.random.default_rng(3).lognormal(0.0, 0.1, (steps, len(loads)))
    p0, q0 = loads.p_mw.to_numpy().copy(), loads.q_mvar.to_numpy().copy()

    def pandapower_steps_run():
        for k in range(pandapower_steps):
            net.load["p_mw"] = p0 * scale[k]
            net.load["q_mvar"] = q0 * scale[k]
            pp.runpp(net, enforce_q_lims=True)
        net.load["p_mw"], net.load["q_mvar"] = p0, q0

    grid = gridflow.Grid.from_pandapower(net, enforce_q_lims=True)
    update = {"loads": {"id": gpp.element_id("load", loads.index), "p_w": p0 * 1e6 * scale,
                        "q_var": q0 * 1e6 * scale}}

    def year(**kw):
        return grid.solve_batch(update, symmetry="symmetric", **kw)

    assert year().ok.all()
    return {
        "buses": len(net.bus),
        "generators": len(net.gen),
        "steps": steps,
        "pandapower_steps": pandapower_steps,
        "seconds": {
            "runpp": {
                "gridflow": median_time(lambda: gpp.runpp(net), 50),
                "pandapower": median_time(lambda: pp.runpp(net), 50),
            },
            "runpp_limits": {
                "gridflow": median_time(lambda: gpp.runpp(net, enforce_q_lims=True), 50),
                "pandapower": median_time(lambda: pp.runpp(net, enforce_q_lims=True), 50),
            },
            "year": {
                "gridflow_1_thread": median_time(lambda: year(threads=1), 3),
                "gridflow": median_time(year, 3),
                "pandapower": median_time(pandapower_steps_run, 1) * steps / pandapower_steps,
            },
        },
    }


def simbench_section(week: int = 672) -> dict:
    """SimBench 1-MV-semiurb, a quarter-hour year of its own profiles: gridflow's
    run_timeseries against pandapower's run_timeseries (constant controllers, output writer
    logging the same outputs), the latter timed on one week and scaled to the year.
    SimBench data (ODbL) are loaded at run time."""
    import warnings

    warnings.filterwarnings("ignore")
    import pandapower as pp
    import simbench as sb
    from pandapower.control import ConstControl
    from pandapower.timeseries import DFData, OutputWriter, run_timeseries

    import gridflow.pandapower as gpp

    code = "1-MV-semiurb--0-sw"
    net = sb.get_simbench_net(code)
    profiles = sb.get_absolute_values(net, profiles_instead_of_study_cases=True)
    profiles = {k: v for k, v in profiles.items() if len(v.columns)}
    steps = len(next(iter(profiles.values())))
    outputs = list(gpp._DEFAULT_OUTPUTS)

    def pandapower_week():
        n = sb.get_simbench_net(code)
        for (table, column), frame in profiles.items():
            ConstControl(n, table, column, element_index=frame.columns,
                         data_source=DFData(frame.iloc[:week]), profile_name=frame.columns)
        writer = OutputWriter(n, output_path=None, log_variables=[])
        for name in outputs:
            writer.log_variable(*name.split("."))
        run_timeseries(n, time_steps=range(week), verbose=False)

    return {
        "network": code,
        "buses": len(net.bus),
        "loads": len(net.load),
        "sgens": len(net.sgen),
        "steps": steps,
        "week": week,
        "seconds": {
            "gridflow_1_thread": median_time(lambda: gpp.run_timeseries(net, profiles, threads=1), 3),
            "gridflow": median_time(lambda: gpp.run_timeseries(net, profiles), 3),
            "pandapower": median_time(pandapower_week, 1) * steps / week,
        },
    }


def main() -> None:
    if "--study" in sys.argv:
        from study_bench import main as study
        sys.argv.remove("--study")
        study()
        return
    quick = "--quick" in sys.argv
    if "--pandapower" in sys.argv:
        if quick:
            raise SystemExit("--quick and --pandapower are separate modes")
        out = {}
        out["pandapower"] = pandapower_section(8760)
        out["generators"] = generator_section(8760, 876)
        out["simbench"] = simbench_section()
        print(json.dumps({k: out[k] for k in ("pandapower", "generators", "simbench")}, indent=2))
        return
    nodes, scenarios = 1000, (876 if quick else 8760)
    data = radial(nodes)
    text = json_serialize(data, dataset_type=DatasetType.input)
    scale = profiles(data, scenarios)
    p = data[C.sym_load]["p_specified"] * scale
    q = data[C.sym_load]["q_specified"] * scale
    results: dict[str, dict[str, float]] = {}

    # Single symmetric solve, fresh model each time (construction excluded).
    def pgm_single(method):
        models = [PowerGridModel(data) for _ in range(20)]
        it = iter(models)
        return median_time(lambda: next(it).calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=method), 20)

    grids = iter([gridflow.Grid.from_pgm_json(text) for _ in range(20)])
    results["single"] = {
        "gridflow": median_time(lambda: next(grids).solve(symmetry="symmetric"), 20),
        "pgm_newton": pgm_single(CalculationMethod.newton_raphson),
        "pgm_iterative_current": pgm_single(CalculationMethod.iterative_current),
    }

    # Batch: one scenario per hour, load p and q.
    update = initialize_array(DatasetType.update, C.sym_load, (scenarios, len(p[0])))
    update["id"] = data[C.sym_load]["id"]
    update["p_specified"], update["q_specified"] = p, q
    grid = gridflow.Grid.from_pgm_json(text)
    ids = data[C.sym_load]["id"]
    model = PowerGridModel(data)
    for label, threads, pgm_threading in [("batch_1_thread", 1, -1), ("batch_all_threads", None, 0)]:
        results[label] = {
            "gridflow": median_time(lambda: grid.solve_batch({"loads": {"id": ids, "p_w": p, "q_var": q}}, symmetry="symmetric", threads=threads), 3),
        }
        for name, method in [("pgm_newton", CalculationMethod.newton_raphson), ("pgm_iterative_current", CalculationMethod.iterative_current)]:
            results[label][name] = median_time(lambda: model.calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=method, update_data={C.sym_load: update}, threading=pgm_threading), 3)

    # The same batch with a Q(U) inverter at every load node (gridflow only: PGM has no
    # voltage control), all threads.
    model_json = json.loads(grid.to_json())
    model_json["generators"] = [
        {"id": 10 * nodes + k, "node": int(node), "p_w": 4e3, "sn_va": 6e3,
         "control": {"mode": "q_u", "points": [[0.93, 0.436], [0.97, 0.0], [1.03, 0.0], [1.07, -0.436]]}}
        for k, node in enumerate(data[C.sym_load]["node"])
    ]
    controlled = gridflow.Grid.from_json(json.dumps(model_json))
    results["batch_q_u"] = {
        "gridflow": median_time(lambda: controlled.solve_batch({"loads": {"id": ids, "p_w": p, "q_var": q}}, symmetry="symmetric"), 3),
    }

    # The same batch fed through a regulated 110/10.5 kV transformer (±9 × 1.5 % on the HV
    # side, 10.3 kV ± 150 V at the feeder head), all threads; Power Grid Model with
    # any_valid_tap.
    hv = initialize_array(DatasetType.input, C.node, 1)
    hv["id"], hv["u_rated"] = 5 * nodes, 110e3
    trafo = initialize_array(DatasetType.input, C.transformer, 1)
    for k, v in dict(id=5 * nodes + 1, from_node=5 * nodes, to_node=0, from_status=1, to_status=1, u1=110e3, u2=10.5e3,
                     sn=40e6, uk=0.12, pk=150e3, i0=0.001, p0=20e3, winding_from=1, winding_to=2, clock=5, tap_side=0,
                     tap_pos=0, tap_min=-9, tap_max=9, tap_nom=0, tap_size=1650.0).items():
        trafo[k] = v
    regulator = initialize_array(DatasetType.input, C.transformer_tap_regulator, 1)
    for k, v in dict(id=5 * nodes + 2, regulated_object=5 * nodes + 1, status=1, control_side=1, u_set=10.3e3, u_band=300.0,
                     line_drop_compensation_r=0.0, line_drop_compensation_x=0.0).items():
        regulator[k] = v
    source = data[C.source].copy()
    source["node"], source["u_ref"] = 5 * nodes, 1.0
    tap_data = {**data, C.node: np.concatenate([data[C.node], hv]), C.source: source, C.transformer: trafo,
                C.transformer_tap_regulator: regulator}
    tap_grid = gridflow.Grid.from_pgm_json(json_serialize(tap_data, dataset_type=DatasetType.input))
    tap_model = PowerGridModel(tap_data)
    results["batch_taps"] = {
        "gridflow": median_time(lambda: tap_grid.solve_batch({"loads": {"id": ids, "p_w": p, "q_var": q}}, symmetry="symmetric"), 3),
        "pgm_newton": median_time(lambda: tap_model.calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=CalculationMethod.newton_raphson, update_data={C.sym_load: update}, threading=0, tap_changing_strategy=TapChangingStrategy.any_valid_tap), 3),
        "pgm_iterative_current": median_time(lambda: tap_model.calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=CalculationMethod.iterative_current, update_data={C.sym_load: update}, threading=0, tap_changing_strategy=TapChangingStrategy.any_valid_tap), 3),
    }
    taps = tap_grid.solve_batch({"loads": {"id": ids, "p_w": p, "q_var": q}}, symmetry="symmetric").regulators["tap"]
    reference = tap_model.calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=CalculationMethod.newton_raphson, update_data={C.sym_load: update}, threading=0, tap_changing_strategy=TapChangingStrategy.any_valid_tap)
    assert np.array_equal(taps[:, 0], reference[C.transformer_tap_regulator]["tap_pos"][:, 0]), "tap positions differ from Power Grid Model"

    # State estimation: the source node's voltage and every load's power measured (Power Grid
    # Model needs every injection measured), single and over the same scenarios.
    loads = data[C.sym_load]
    se_data = measured_feeder(data)
    ps = se_data[C.sym_power_sensor]
    se_text = json_serialize(se_data, dataset_type=DatasetType.input)

    def pgm_estimate(method, update=None, threading=-1, runs=1):
        # One fresh model per run, as for the single power flow.
        models = iter([PowerGridModel(se_data) for _ in range(runs)])
        return lambda: next(models).calculate_state_estimation(symmetric=True, error_tolerance=1e-8, calculation_method=method, update_data=update, threading=threading)

    se_grids = iter([gridflow.Grid.from_pgm_json(se_text) for _ in range(20)])
    results["estimate"] = {
        "gridflow": median_time(lambda: next(se_grids).estimate(symmetry="symmetric"), 20),
        "pgm_newton": median_time(pgm_estimate(CalculationMethod.newton_raphson, runs=20), 20),
        "pgm_iterative_linear": median_time(pgm_estimate(CalculationMethod.iterative_linear, runs=20), 20),
    }
    se_grid = gridflow.Grid.from_pgm_json(se_text)
    se_update = initialize_array(DatasetType.update, C.sym_power_sensor, (scenarios, len(loads)))
    se_update["id"] = ps["id"]
    se_update["p_measured"], se_update["q_measured"] = p, q
    measured = {"measurements": {"id": ps["id"], "value": p, "q_var": q}}
    results["estimate_batch"] = {
        "gridflow": median_time(lambda: se_grid.estimate_batch(measured, symmetry="symmetric"), 3),
        "pgm_newton": median_time(pgm_estimate(CalculationMethod.newton_raphson, {C.sym_power_sensor: se_update}, 0, runs=3), 3),
        "pgm_iterative_linear": median_time(pgm_estimate(CalculationMethod.iterative_linear, {C.sym_power_sensor: se_update}, 0, runs=3), 3),
    }

    # Short circuit: gridflow every fault type at every node (maximum currents, worst phase)
    # in one call; Power Grid Model the three-phase fault at every node as a batch.
    sc_grid = gridflow.Grid.from_pgm_json(text)
    fault = initialize_array(DatasetType.input, C.fault, 1)
    fault["id"], fault["status"], fault["fault_type"], fault["fault_phase"], fault["fault_object"] = 6 * nodes, 1, FaultType.three_phase, FaultPhase.abc, 0
    fault["r_f"], fault["x_f"] = 0.0, 0.0
    sc_model = PowerGridModel({**data, C.fault: fault})
    sc_update = initialize_array(DatasetType.update, C.fault, (nodes, 1))
    sc_update["id"], sc_update["fault_object"] = 6 * nodes, np.arange(nodes)[:, None]
    results["short_circuit"] = {
        "gridflow": median_time(lambda: sc_grid.short_circuit(), 5),
        "pgm": median_time(lambda: sc_model.calculate_short_circuit(update_data={C.fault: sc_update}, threading=0), 5),
    }
    # The same with converters, which Power Grid Model leaves out of its short circuits.
    fed = json.loads(sc_grid.to_json())
    fed["generators"] = [
        {"id": 10 * nodes + int(n), "node": int(n), "p_w": 0.0, "sn_va": 1e4,
         "short_circuit": {"type": "converter", "k": 1.2}}
        for n in np.random.default_rng(5).choice([n["id"] for n in fed["nodes"]], 300, replace=False)
    ]
    fed_grid = gridflow.Grid.from_json(json.dumps(fed))
    results["short_circuit_converters"] = {
        "gridflow_1_thread": median_time(lambda: fed_grid.short_circuit(threads=1), 5),
        "gridflow": median_time(lambda: fed_grid.short_circuit(), 5),
    }

    # Hosting capacity: generation at every node, each a search over lockstep batches. The
    # feeder head carries 109 % in the base case, so the loading limit is raised to 150 %.
    hc_grid = gridflow.Grid.from_pgm_json(text)
    results["hosting_capacity"] = {"gridflow": median_time(lambda: hc_grid.hosting_capacity(max_loading=1.5), 3)}

    # N-1: every line out of service in turn, each outage a power flow on its own topology
    # (the feeder is radial, so every outage islands the nodes below it). Power Grid Model:
    # a batch with one line status update per scenario.
    n1 = initialize_array(DatasetType.update, C.line, (len(data[C.line]), 1))
    n1["id"] = data[C.line]["id"][:, None]
    n1["from_status"], n1["to_status"] = 0, 0
    results["contingencies"] = {
        "gridflow": median_time(lambda: hc_grid.contingencies(symmetry="symmetric"), 5),
        "pgm_newton": median_time(lambda: model.calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=CalculationMethod.newton_raphson, update_data={C.line: n1}, threading=0), 5),
        "pgm_iterative_current": median_time(lambda: model.calculate_power_flow(symmetric=True, error_tolerance=1e-8, calculation_method=CalculationMethod.iterative_current, update_data={C.line: n1}, threading=0), 5),
    }

    # Operating envelopes: per hour of the year the import and export envelope of every load
    # node at once (two searches per hour over lockstep batches), loading limit as above.
    results["envelopes"] = {
        "gridflow": median_time(lambda: hc_grid.envelopes({"loads": {"id": ids, "p_w": p, "q_var": q}}, max_loading=1.5, symmetry="symmetric"), 1),
    }

    # Sensitivities: voltage and loading derivatives for power at every node, one Jacobian.
    results["sensitivities"] = {"gridflow": median_time(lambda: hc_grid.sensitivities(), 5)}

    pandapower = pandapower_section(876 if quick else 8760)
    generators = generator_section(876 if quick else 8760, 88 if quick else 876)
    simbench = simbench_section(96 if quick else 672)

    machine = {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor(), "cpus": os.cpu_count(), "python": platform.python_version()}
    out = {"nodes": nodes, "scenarios": scenarios, "gridflow": gridflow.__version__, "power_grid_model": version("power-grid-model"), "machine": machine, "seconds": results, "pandapower": pandapower, "generators": generators, "simbench": simbench}
    print(f"{nodes} nodes, {scenarios} scenarios, {machine['machine']} ({machine['cpus']} cpus)")
    for label, row in results.items():
        cells = "  ".join(f"{k} {v * 1e3:9.2f} ms" for k, v in row.items())
        print(f"{label:18} {cells}")
    if not quick:
        target = Path(tempfile.mkdtemp()) / "bench.json"
        print(target)
        target.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
