"""The Python package: loading, solving, tables, batches, errors."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gridflow

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "tests" / "data" / "oracle"
FEEDER = ROOT / "examples" / "feeder.json"


@pytest.mark.parametrize("readme", [ROOT / "README.md", ROOT / "python" / "README.md"])
def test_readme_python_examples_run(
    readme: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "examples").mkdir()
    for name in ("feeder.json", "measured.json"):
        text = (ROOT / "examples" / name).read_text()
        for target in (tmp_path / name, tmp_path / "examples" / name):
            target.write_text(text)
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", readme.read_text(), re.S)
    assert blocks, f"no Python example in {readme}"
    for block in blocks:
        exec(compile(block, str(readme), "exec"), {})


def test_solution_metadata_and_tables() -> None:
    sol = gridflow.load(FEEDER).solve(symmetry="asymmetric", method="newton")
    assert sol.symmetry == "asymmetric" and sol.method == "newton"
    assert sol.iterations == len(sol.residuals) and sol.residuals[-1] <= sol.tolerance
    assert sol.version == gridflow.__version__
    nodes = sol.nodes
    assert set(nodes) >= {"node", "terminal", "voltage", "u_pu", "energized"}
    assert nodes["voltage"].dtype == np.complex128 and nodes.rows == 9
    a = sol.appliances
    fed = a["p"][a["kind"] == "source"].sum()
    drawn = a["p"][a["kind"] == "load"].sum()
    assert abs(fed - drawn - sol.losses) < 1e-3
    assert sol.branches["loading"][0] > 0
    v = sol.voltage(3, "b")
    assert v is not None and abs(v) > 200
    c = sol.connections
    assert set(c) == {"id", "kind", "node", "terminal", "to", "p", "q"}
    for k in range(a.rows):
        rows = (c["id"] == a["id"][k]) & (c["kind"] == a["kind"][k])
        assert abs(c["p"][rows].sum() - a["p"][k]) < 1e-6 * max(1.0, abs(a["p"][k]))
    with pytest.raises(ValueError):
        sol._native.table("nope")


def test_dataframes() -> None:
    sol = gridflow.load(FEEDER).solve()
    assert len(sol.nodes.to_pandas()) == sol.nodes.rows
    assert "voltage_re" in sol.nodes.to_polars().columns


def test_power_grid_model_input_and_batch() -> None:
    grid = gridflow.load(ORACLE / "batch_lv.input.json")
    batch = grid.solve_batch((ORACLE / "batch_lv.update.json").read_text(), symmetry="symmetric")
    answer = json.loads((ORACLE / "batch_lv.batch.json").read_text())
    assert len(batch) == 40 and batch.ok.all()
    nodes = batch.nodes
    ids = list(nodes["node"])
    columns = [ids.index(i) for i in answer["node"]["id"]]
    assert np.abs(nodes["u_pu"][:, columns] - np.array(answer["node"]["u_pu"])).max() < 1e-6
    assert batch.branches["p_from"].shape[0] == 40


def test_batch_from_arrays_matches_single_solves() -> None:
    grid = gridflow.load(FEEDER)
    scale = np.linspace(0.2, 1.5, 70)
    p = (90e3 * scale)[:, None]
    batch = grid.solve_batch({"loads": {"id": [40], "p_w": p, "q_var": p * 0.2}}, threads=3)
    assert batch.ok.all() and (batch.iterations > 0).all()
    single = gridflow.Grid.from_json(
        FEEDER.read_text().replace(
            '"p_w": 90000, "q_var": 20000', f'"p_w": {p[5, 0]}, "q_var": {p[5, 0] * 0.2}'
        )
    ).solve()
    assert abs(batch.solution(5).u_pu(3) - single.u_pu(3)) < 1e-9  # type: ignore[operator]
    # Batch flows are the scenarios' own tables, with row keys.
    b, a, one = batch.branches, batch.appliances, batch.solution(5)
    assert list(b["id"]) == list(one.branches["id"]) and b["loading"].shape == (70, b.rows)
    assert np.array_equal(b["p_from"][5], one.branches["p_from"])
    assert np.array_equal(a["p"][5], one.appliances["p"])
    assert batch.losses.shape == (70,) and batch.losses[5] == one.losses
    long = b.to_pandas()
    assert len(long) == 70 * b.rows and {"scenario", "id", "loading"} <= set(long.columns)
    assert long["id"].iloc[b.rows] == b["id"][0] and long["scenario"].iloc[b.rows] == 1


def test_batch_arrays_with_many_ids_and_phases() -> None:
    grid = gridflow.load(ORACLE / "batch_lv.input.json")
    model = json.loads(grid.to_json())
    ids = [load["id"] for load in model["loads"]]
    scale = 0.5 + np.arange(4)[:, None] * 0.25 + np.arange(len(ids))[None, :] * 0.01
    p = scale * 1e3
    p[1, 0] = np.nan  # keeps the grid's value
    totals = grid.solve_batch({"loads": {"id": ids, "p_w": p}}, symmetry="symmetric")
    per_phase = grid.solve_batch(
        {"loads": {"id": ids, "p_w": np.repeat(p[:, :, None] / 3, 3, axis=2)}},
        symmetry="symmetric",
    )
    assert np.allclose(totals.nodes["u_pu"], per_phase.nodes["u_pu"], rtol=0, atol=1e-12)
    for k in (0, 1, 3):
        for load, value in zip(model["loads"], p[k], strict=True):
            if not np.isnan(value):
                load["p_w"] = float(value)
        single = gridflow.Grid.from_json(json.dumps(model)).solve(symmetry="symmetric")
        assert np.abs(totals.solution(k).nodes["u_pu"] - single.nodes["u_pu"]).max() < 1e-9
        model = json.loads(grid.to_json())


def test_failed_scenario_is_marked() -> None:
    grid = gridflow.load(FEEDER)
    p = np.array([[90e3], [9e9]])
    batch = grid.solve_batch({"loads": {"id": [40], "p_w": p}})
    assert list(batch.ok) == [True, False]
    error = batch.error(1)
    assert isinstance(error, gridflow.Error) and error.kind == "not_converged"
    with pytest.raises(gridflow.Error):
        batch.solution(1)
    assert np.isnan(batch.branches["p_from"][1]).all()
    assert np.isnan(batch.losses[1]) and np.isnan(batch.nodes["u_pu"][1]).all()


def test_all_failed_batch_keeps_row_keys() -> None:
    batch = gridflow.load(FEEDER).solve_batch({"loads": {"id": [40], "p_w": [[9e9], [9e9]]}})
    nodes = batch.nodes
    assert not batch.ok.any() and len(nodes["node"]) == 3
    assert nodes["u_pu"].shape == (2, 3) and np.isnan(nodes["u_pu"]).all()


def test_invalid_grid_lists_every_problem() -> None:
    with pytest.raises(gridflow.Error) as info:
        gridflow.Grid.from_json(
            '{"nodes": [{"id": 1, "u_rated_v": -1}, {"id": 1, "u_rated_v": 400}]}'
        )
    error = info.value
    assert error.kind == "invalid"
    rules = {p["rule"] for p in error.problems}
    assert rules == {"not_positive", "duplicate_id", "no_source"}
    assert all(p["fix"] for p in error.problems)


@pytest.mark.parametrize("text", ["", "{", "[]", '{"nodes": 1}', '{"version": "1.0"}', "\x1b"])
def test_malformed_input_raises_gridflow_error(text: str) -> None:
    with pytest.raises(gridflow.Error) as info:
        gridflow.Grid.from_json(text)
    assert info.value.kind == "parse"
    with pytest.raises(gridflow.Error):
        gridflow.Grid.from_pgm_json(text)


def test_bad_options_raise_value_error() -> None:
    grid = gridflow.load(FEEDER)
    with pytest.raises(ValueError, match="symmetry"):
        grid.solve(symmetry="balanced")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shaped"):
        grid.solve_batch({"loads": {"id": [40], "p_w": [1.0, 2.0]}})


def test_batch_status_must_be_zero_one_or_nan() -> None:
    grid = gridflow.load(FEEDER)
    with pytest.raises(ValueError, match="status"):
        grid.solve_batch({"loads": {"id": [40], "status": [[0.5]]}})


def test_controlled_generators_report_their_state() -> None:
    model = json.loads((ORACLE / "controls_feeder.gridflow.json").read_text())
    grid = gridflow.Grid.from_json(json.dumps(model))
    a = grid.solve().appliances
    row = {int(i): k for k, i in enumerate(a["id"])}
    # pv1: Q(U) at its limit; pv2: P(U) curtails part of 10 kW.
    assert a["limited"][row[6001]] and a["q"][row[6001]] == pytest.approx(-0.436 * 45e3, rel=1e-6)
    assert a["limited"][row[6002]] and a["curtailed"][row[6002]] > 0
    assert a["p"][row[6002]] + a["curtailed"][row[6002]] == pytest.approx(10e3)
    assert not a["limited"][row[6000]] and a["curtailed"][row[6000]] == 0
    batch = grid.solve_batch({"generators": {"id": [6002], "p_w": np.array([[2e3], [10e3]])}})
    b = batch.appliances
    assert b["limited"].shape == (2, b.rows) and b["limited"].dtype == np.bool_
    assert np.array_equal(b["curtailed"][1], a["curtailed"]) and np.array_equal(b["q"][1], a["q"])


def _measured_feeder(u_v: float, p_w: float, q_var: float) -> gridflow.Grid:
    model = json.loads(FEEDER.read_text())
    model["measurements"] = [
        {"kind": "voltage", "id": 100, "node": 2, "u_v": u_v, "sigma_v": 0.5},
        {"kind": "power", "id": 101, "element": 40, "p_w": p_w, "q_var": q_var, "sigma_w": 100},
    ]
    return gridflow.Grid.from_json(json.dumps(model))


def test_estimate_reproduces_the_power_flow_and_reports_residuals() -> None:
    sol = gridflow.load(FEEDER).solve()
    v = sol.voltage(2)
    assert v is not None
    u = abs(v)
    grid = _measured_feeder(u, 90e3, 20e3)
    est = grid.estimate()
    assert est.solution.method == "wls"
    assert est.solution.u_pu(3) == pytest.approx(sol.u_pu(3), abs=1e-9)
    m = est.measurements
    assert list(m["quantity"]) == ["u", "p", "q"] and list(m["id"]) == [100, 101, 101]
    assert np.all(np.abs(m["residual"] / m["sigma"]) < 1e-6)
    assert est.objective < 1e-9 and "degrees of freedom" in repr(est)


def test_estimate_without_a_voltage_is_not_observable() -> None:
    model = json.loads(FEEDER.read_text())
    model["measurements"] = [
        {"kind": "power", "id": 101, "element": 40, "p_w": 9e4, "sigma_w": 100}
    ]
    with pytest.raises(gridflow.Error) as info:
        gridflow.Grid.from_json(json.dumps(model)).estimate()
    assert info.value.kind == "not_observable"


def test_estimate_batch_matches_single_estimates() -> None:
    sol = gridflow.load(FEEDER).solve()
    v = sol.voltage(2)
    assert v is not None
    u = abs(v)
    p = np.array([60e3, 90e3, 120e3])
    grid = _measured_feeder(u, 90e3, 20e3)
    batch = grid.estimate_batch(
        {
            "measurements": {
                "id": [100, 101],
                "value": np.column_stack([[u] * 3, p]),
                "q_var": np.column_stack([[np.nan] * 3, p / 4.5]),
            }
        }
    )
    assert batch.ok.all() and batch.objective.shape == (3,)
    for k in range(3):
        single = _measured_feeder(u, p[k], p[k] / 4.5).estimate()
        assert batch.solution(k).u_pu(3) == pytest.approx(single.solution.u_pu(3), abs=1e-12)
        assert batch.objective[k] == pytest.approx(single.objective, abs=1e-9)
    assert batch.nodes["u_pu"].shape[0] == 3


def test_tap_regulators_choose_positions_like_power_grid_model() -> None:
    grid = gridflow.load(ORACLE / "taps_single.input.json")
    expected = json.loads((ORACLE / "taps_single.expected.json").read_text())
    for taps in ("band", "lowest", "highest"):
        r = grid.solve(taps=taps).regulators
        assert r["tap"].tolist() == expected[taps]["tap_pos"]
        assert r["state"].tolist() == ["in_band"]
        assert 385 <= r["u_control"][0] <= 415
    held = grid.solve(taps="hold").regulators
    assert held["tap"].tolist() == [0]
    with pytest.raises(ValueError, match="taps must be"):
        grid.solve(taps="nearest")  # type: ignore[arg-type]


def test_a_regulated_batch_reports_taps_per_scenario() -> None:
    grid = gridflow.load(ORACLE / "taps_batch.input.json")
    update = (ORACLE / "taps_batch.update.json").read_text()
    expected = json.loads((ORACLE / "taps_batch.expected.json").read_text())["band"]
    r = grid.solve_batch(update).regulators
    assert r["tap"].shape == (len(expected["tap_pos"]), 1)
    assert r["tap"].astype(int).tolist() == expected["tap_pos"]
    assert np.all(np.isfinite(r["u_control"]))


def test_short_circuit_table_agrees_with_power_grid_model() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "sc_lv.input.json").read_text())
    expected = json.loads((ORACLE / "sc_lv.expected.json").read_text())["max"]
    table = grid.short_circuit(kinds=["three_phase", "phase_earth"], transformer_correction=False)
    assert set(table) == {"node", "kind", "terminals", "ik", "ip", "ith", "rk", "xk"}
    assert set(table["kind"]) == {"three_phase", "phase_earth"}
    bolted = [f for f in expected if f["kind"] == "three_phase" and f["r_f"] < 1e-6]
    for f in bolted:
        row = np.flatnonzero((table["node"] == f["node"]) & (table["kind"] == "three_phase"))[0]
        assert table["ik"][row] == pytest.approx(max(f["current"]), rel=1e-6)
        assert (
            table["ik"][row] * np.sqrt(2) <= table["ip"][row] <= 2 * np.sqrt(2) * table["ik"][row]
        )
        assert table["ith"][row] >= table["ik"][row]


def test_one_fault_in_detail() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "sc_lv.input.json").read_text())
    node = json.loads((ORACLE / "sc_lv.expected.json").read_text())["min"][-1]["node"]
    fault = grid.fault(node, "two_phase", terminals="ca", case="min")
    assert set(fault.currents) == {"a", "c"}
    assert abs(fault.currents["a"] + fault.currents["c"]) < 1e-6 * fault.ik
    assert fault.ik == pytest.approx(abs(fault.currents["a"]))
    sol = fault.solution
    assert sol.method == "short_circuit"
    va, vb, vc = (sol.voltage(node, t) for t in ("a", "b", "c"))
    assert va is not None and vb is not None and vc is not None
    assert abs(va - vc) < 1e-6 * abs(vb)
    assert "FaultSolution(ik=" in repr(fault)
    row = grid.short_circuit(nodes=[node], kinds=["two_phase"], case="min")
    assert abs(fault.zk) == pytest.approx(np.hypot(row["rk"][0], row["xk"][0]), rel=1e-6)


def test_units_feed_a_fault_and_the_tolerance_sets_the_voltage_factor() -> None:
    doc = {
        "nodes": [{"id": 1, "u_rated_v": 400}],
        "sources": [{"id": 2, "node": 1, "sk_va": 1e7}],
        "generators": [
            {
                "id": 3,
                "node": 1,
                "p_w": 0,
                "sn_va": 1e5,
                "short_circuit": {"type": "converter", "k": 1.2},
            }
        ],
    }
    grid = gridflow.Grid.from_json(json.dumps(doc))
    rated = 1e5 / np.sqrt(3) / 400
    feeder = 1e7 / np.sqrt(3) / 400
    table = grid.short_circuit(kinds=["three_phase"])
    assert table["ik"][0] == pytest.approx(feeder + 1.2 * rated, rel=1e-9)
    assert set(grid.fault(1).solution.appliances["id"]) == {2, 3}
    for tolerance, c in ((10, 0.90), (6, 0.95)):
        low = grid.short_circuit(
            kinds=["three_phase"], case="min", lv_tolerance_percent=tolerance, fault_r_ohm=1e3
        )
        assert low["ik"][0] == pytest.approx(c * 400 / np.sqrt(3) / 1e3, rel=1e-4)
    with pytest.raises(gridflow.Error, match="tolerance"):
        grid.fault(1, lv_tolerance_percent=8)


def test_short_circuit_options_are_validated() -> None:
    grid = gridflow.load(FEEDER)
    with pytest.raises(ValueError, match="case must be max or min"):
        grid.short_circuit(case="typical")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind must be"):
        grid.fault(1, "arc")  # type: ignore[arg-type]
    with pytest.raises(gridflow.Error) as err:
        grid.short_circuit(nodes=[999_999])
    assert err.value.problems[0]["rule"] == "unknown_node"


def test_hosting_capacity_agrees_with_power_grid_model() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "hc_mv_lv.input.json").read_text())
    study = json.loads((ORACLE / "hc_mv_lv.expected.json").read_text())[0]
    table = grid.hosting_capacity(max_power_w=5e6, tolerance=1e-6)
    assert set(table) == {"node", "p_w", "limit", "element", "terminal"}
    for want in study["nodes"]:
        row = np.flatnonzero(table["node"] == want["node"])[0]
        assert table["p_w"][row] == pytest.approx(want["p_w"], rel=1e-5)
        assert table["limit"][row] == want["limit"]
    capped = np.flatnonzero(table["limit"] == "max_power")
    assert (table["element"][capped] == -1).all() and (table["terminal"][capped] == "").all()


def test_hosting_capacity_options_are_validated() -> None:
    grid = gridflow.load(FEEDER)
    with pytest.raises(ValueError, match="direction must be generation or load"):
        grid.hosting_capacity(direction="storage")  # type: ignore[arg-type]
    with pytest.raises(gridflow.Error) as err:
        grid.hosting_capacity(u_min_pu=1.2, nodes=[999_999])
    assert {p["rule"] for p in err.value.problems} == {"out_of_range", "unknown_node"}


def test_hosting_capacity_together_is_one_power_for_every_node() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "hc_mv_lv.input.json").read_text())
    alone = grid.hosting_capacity(max_power_w=5e6)
    lv = alone["node"][alone["limit"] != "max_power"]
    together = grid.hosting_capacity(nodes=lv, together=True)
    assert len(set(together["p_w"])) == 1 and len(set(together["limit"])) == 1
    assert together["p_w"][0] * len(lv) > alone["p_w"][alone["limit"] != "max_power"].min()
    assert together["p_w"][0] <= alone["p_w"][alone["limit"] != "max_power"].min()


def test_sensitivities_predict_a_small_load() -> None:
    grid = gridflow.load(FEEDER)
    sens = grid.sensitivities()
    rows, sites = sens.voltages.rows, sens.sites.rows
    assert sens.du_dp.shape == (rows, sites)
    assert sens.dloading_dq.shape == (sens.branches.rows, sites)
    data = json.loads(FEEDER.read_text())
    data.setdefault("loads", []).append({"id": 9999, "node": 3, "p_w": 1000.0})
    after = gridflow.Grid.from_json(json.dumps(data)).solve()
    c = int(np.flatnonzero(sens.sites["node"] == 3)[0])
    r = int(np.flatnonzero((sens.voltages["node"] == 3) & (sens.voltages["terminal"] == "a"))[0])
    assert sens.voltages["u"][r] == pytest.approx(abs(grid.solve().voltage(3, "a") or 0))
    change = abs(after.voltage(3, "a") or 0) - sens.voltages["u"][r]
    assert change < 0 and change == pytest.approx(1000.0 * sens.du_dp[r, c], rel=1e-3)


def test_sensitivities_options_are_validated() -> None:
    grid = gridflow.load(FEEDER)
    with pytest.raises(gridflow.Error) as err:
        grid.sensitivities(nodes=[999_999], phase="b", symmetry="symmetric")
    assert {p["rule"] for p in err.value.problems} == {"unknown_node", "needs_asymmetric"}
    single = grid.sensitivities(nodes=[3], phase="b")
    assert single.solution.symmetry == "asymmetric"
    assert single.sites["node"].tolist() == [3] and single.sites["phase"].tolist() == ["b"]
    assert set(grid.sensitivities().sites["phase"]) == {""}


def test_sensitivities_of_each_phase_and_tap() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "taps_asym.input.json").read_text())
    each = grid.sensitivities(phase="each")
    b = grid.sensitivities(phase="b")
    columns = each.sites["phase"] == "b"
    assert np.array_equal(each.sites["node"][columns], b.sites["node"])
    assert np.array_equal(each.du_dp[:, columns], b.du_dp)
    taps = each.taps.rows
    assert taps > 0 and each.du_dtap.shape == (each.voltages.rows, taps)
    assert each.dloading_dtap.shape == (each.branches.rows, taps)
    # One position further, as far as the linear model reaches.
    model = json.loads(grid.to_json())
    model["regulators"] = []
    by_id = {t["id"]: t for t in model["transformers"]}
    for t, position in zip(each.taps["transformer"], each.taps["position"], strict=True):
        by_id[t]["tap"]["pos"] = int(position)
    by_id[int(each.taps["transformer"][0])]["tap"]["pos"] += 1
    moved = gridflow.Grid.from_json(json.dumps(model)).sensitivities()
    change = moved.voltages["u"] - each.voltages["u"]
    assert change == pytest.approx(each.du_dtap[:, 0], rel=0.1, abs=0.01)
    assert np.abs(change).max() > 1


def test_distances_follow_the_lengths_of_lines() -> None:
    model = json.loads(FEEDER.read_text())
    del model["lines"][0]["length_m"]
    assert np.isnan(gridflow.Grid.from_json(json.dumps(model)).distances()["distance_m"][-1])
    model["lines"][0]["length_m"] = 300.0
    grid = gridflow.Grid.from_json(json.dumps(model))
    d = grid.distances()
    assert d["node"].tolist() == [1, 2, 3] and d["distance_m"].tolist() == [0, 0, 300]
    assert grid.distances(3)["distance_m"].tolist() == [300, 300, 0]
    with pytest.raises(gridflow.Error, match="99"):
        grid.distances(99)


def test_branch_profiles_switch_scenarios() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "mv_mesh.input.json").read_text())
    data = json.loads((ORACLE / "mv_mesh.input.json").read_text())
    line = data["data"]["line"][2]["id"]
    batch = grid.solve_batch(
        {"branches": {"id": [line], "status": np.array([[1.0], [0.0], [np.nan]])}}
    )
    assert batch.ok.all()
    assert np.array_equal(batch.nodes["u_pu"][0], batch.nodes["u_pu"][2])
    assert not np.array_equal(batch.nodes["u_pu"][0], batch.nodes["u_pu"][1])
    opened = json.loads(json.dumps(data))
    for row in opened["data"]["line"]:
        if row["id"] == line:
            row["from_status"] = row["to_status"] = 0
    single = gridflow.Grid.from_pgm_json(json.dumps(opened)).solve()
    assert np.allclose(batch.solution(1).nodes["u_pu"], single.nodes["u_pu"], atol=1e-9)
    with pytest.raises(ValueError, match="use 0, 1 or NaN"):
        grid.solve_batch({"branches": {"id": [line], "to_status": np.array([[2.0]])}})


def test_contingencies_table() -> None:
    grid = gridflow.Grid.from_pgm_json((ORACLE / "mv_lv_unbalanced.input.json").read_text())
    table = grid.contingencies()
    assert set(table) == {
        "outage",
        "kind",
        "converged",
        "u_min_pu",
        "u_min_node",
        "u_max_pu",
        "u_max_node",
        "loading_max",
        "loading_branch",
        "nodes_lost",
        "load_lost_w",
        "violated",
    }
    assert table["outage"][0] == -1 and table["kind"][0] == "" and table["nodes_lost"][0] == 0
    assert table["converged"].all() and (table["nodes_lost"] > 0).any()
    assert set(table["kind"][1:]) <= {"line", "transformer"}
    with pytest.raises(gridflow.Error) as err:
        grid.contingencies(branches=[999_999], max_loading=0)
    assert {p["rule"] for p in err.value.problems} == {"out_of_range", "unknown_element"}


def test_envelopes_agree_with_the_oracle() -> None:
    text = (ORACLE / "hc_mv_lv.input.json").read_text()
    grid = gridflow.Grid.from_pgm_json(text)
    expected = json.loads((ORACLE / "doe_mv_lv.expected.json").read_text())
    loads = json.loads(text)["data"]["sym_load"]
    steps = expected["studies"][0]["steps"]
    scale = np.array([s["scale"] for s in steps])[:, None]
    batch = {
        "loads": {
            "id": [x["id"] for x in loads],
            "p_w": scale * np.array([x["p_specified"] for x in loads]),
            "q_var": scale * np.array([x["q_specified"] for x in loads]),
        }
    }
    for study in expected["studies"]:  # with the loading limit, and the voltage band alone
        table = grid.envelopes(
            batch,
            nodes=expected["connections"],
            max_loading=1.0 if study["loading"] else 1e6,
            tolerance=1e-7,
            max_power_w=5e6,
        )
        assert list(table["scenario"]) == list(range(len(steps)))
        for k, step in enumerate(study["steps"]):
            for side in ("import", "export"):
                assert table[f"{side}_limit"][k] == step[side]["limit"]
                assert table[f"{side}_w"][k] == pytest.approx(step[side]["p_w"], rel=1e-5, abs=1.0)
    given = grid.envelopes()
    assert len(given["import_w"]) == 1 and given["import_w"][0] > 0
    with pytest.raises(gridflow.Error) as err:
        grid.envelopes(nodes=[999_999], u_max_pu=0.9)
    assert {p["rule"] for p in err.value.problems} == {"out_of_range", "unknown_node"}


def _substation() -> dict[str, Any]:
    """A regulated transformer with thermal data, a load (40) and a battery (50)."""
    return {
        "nodes": [{"id": 1, "u_rated_v": 20000}, {"id": 2, "u_rated_v": 400}],
        "sources": [{"id": 10, "node": 1}],
        "transformers": [
            {
                "id": 20, "from": 1, "to": 2, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
                "uk": 0.04, "pk_w": 4600, "i0": 0.003, "p0_w": 600,
                "winding_from": "d", "winding_to": "yn", "clock": 5,
                "tap": {"side": "from", "pos": 0, "min": -4, "max": 4, "size_v": 300},
                "thermal": {"cooling": "distribution"},
            }
        ],
        "loads": [{"id": 40, "node": 2, "p_w": 100e3}],
        "generators": [
            {"id": 50, "node": 2, "storage": {"energy_wh": 100e3, "efficiency_charge": 0.9}}
        ],
        "regulators": [
            {"id": 80, "transformer": 20, "u_set_v": 400, "u_band_v": 8, "delay_s": 60}
        ],
    }  # fmt: skip


def test_a_simulation_remembers_taps_charge_and_temperature() -> None:
    sim = gridflow.Grid.from_json(json.dumps(_substation())).simulation()
    low = {"sources": {"id": [10], "u_ref_pu": [0.97]}}
    first = sim.step(45, low)
    assert first.movements.rows == 0 and first.time_s == 45
    second = sim.step(30, low, ambient_c=5.0)
    np.testing.assert_allclose(second.movements["time_s"], [60, 62])
    assert list(second.movements["to"]) == [-1, -2]
    assert second.solution.regulators["tap"][0] == -2
    assert second.solution.regulators["state"][0] == "in_band"
    assert "2 tap movements" in repr(second)

    charge = {"generators": {"id": [50], "p_w": [-20e3]}, "loads": {"id": [40], "p_w": [300e3]}}
    trial = sim.copy()
    step = trial.step(3600, charge)
    np.testing.assert_allclose(step.batteries["soc"], [0.5 + 0.9 * 0.2])
    assert trial.soc(50) == step.batteries["soc"][0] and sim.soc(50) == 0.5
    assert sim.soc(40) is None and sim.time_s == 75

    # The series without a grid gives the simulation's temperatures.
    loading = step.temperatures["loading"][0]
    sim = gridflow.Grid.from_json(json.dumps(_substation())).simulation(taps="hold")
    hot = [sim.step(3600, u, ambient_c=10.0).temperatures for u in ({}, charge, charge)]
    k = [t["loading"][0] for t in hot]
    assert abs(k[1] - loading) < 0.05
    alone = gridflow.transformer_temperature(k, 10.0, 3600, loss_ratio=4600 / 600)
    np.testing.assert_allclose(alone["hot_spot_c"], [t["hot_spot_c"][0] for t in hot])
    np.testing.assert_allclose(alone["loss_of_life_h"][-1], hot[-1]["loss_of_life_h"][0])


def test_a_refused_step_leaves_the_simulation_as_it_was() -> None:
    sim = gridflow.Grid.from_json(json.dumps(_substation())).simulation()
    other = sim.copy()
    for bad, kind in (
        ({"loads": {"id": [40], "p_w": [50e6]}}, "not_converged"),
        ({"loads": {"id": [99], "p_w": [1.0]}}, "invalid"),
    ):
        with pytest.raises(gridflow.Error) as info:
            sim.step(900, bad, ambient_c=-20.0)
        assert info.value.kind == kind
    with pytest.raises(gridflow.Error, match="31 days"):
        sim.step(-1)
    with pytest.raises(ValueError, match="shaped"):
        sim.step(900, {"loads": {"id": [40], "p_w": [1.0, 2.0]}})
    with pytest.raises(gridflow.Error, match="delays"):
        gridflow.load(FEEDER).simulation(taps="lowest")  # type: ignore[arg-type]
    a, b = sim.step(900).temperatures, other.step(900).temperatures
    assert a["hot_spot_c"][0] == b["hot_spot_c"][0]


def test_transformer_temperature_is_validated() -> None:
    with pytest.raises(gridflow.Error, match="load factor -1"):
        gridflow.transformer_temperature([-1.0], 20.0, 60, loss_ratio=5)
    with pytest.raises(ValueError, match="cooling"):
        gridflow.transformer_temperature([1.0], 20.0, 60, loss_ratio=5, cooling="air")  # type: ignore[arg-type]
    rated = gridflow.transformer_temperature([1.0], 20.0, 60, loss_ratio=5)
    np.testing.assert_allclose(rated["hot_spot_c"], [98.0])
    np.testing.assert_allclose(rated["ageing_rate"], [1.0])


def test_the_simulation_guide_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[2]
    guide = (root / "site/content/docs/simulation.md").read_text(encoding="utf-8")
    blocks = [b.split("```")[0] for b in guide.split("```python\n")[1:]]
    assert len(blocks) == 2
    monkeypatch.chdir(root)
    names: dict[str, Any] = {}
    for block in blocks:
        exec(block, names)
    np.testing.assert_allclose(names["step"].temperatures["loss_of_life_h"], [0.36], atol=0.005)
    np.testing.assert_allclose(names["day"]["hot_spot_max_c"].max(), 97.5, atol=0.1)


def test_cable_types_compare_in_one_batch() -> None:
    """Candidates side by side, one closed per scenario."""
    model = json.loads(FEEDER.read_text())
    line = model["lines"].pop()
    types = {
        101: {"r1_ohm": 0.0627, "x1_ohm": 0.0242},
        102: {"r1_ohm": 0.0375, "x1_ohm": 0.0240, "c1_f": 9e-8},
    }
    candidates = [{**line, "id": i, "sequence": t} for i, t in types.items()]
    grid = gridflow.Grid.from_json(json.dumps({**model, "lines": candidates}))
    batch = grid.solve_batch({"branches": {"id": list(types), "status": np.eye(len(types))}})
    for k, candidate in enumerate(candidates):
        alone = gridflow.Grid.from_json(json.dumps({**model, "lines": [candidate]})).solve()
        assert batch.nodes["u_pu"][k] == pytest.approx(alone.nodes["u_pu"], abs=1e-9)
        loading = batch.solution(k).branches["loading"]
        assert loading[k] == pytest.approx(alone.branches["loading"][0])


def test_line_parameters_per_scenario_equal_grids_built_with_them() -> None:
    model = json.loads(FEEDER.read_text())
    line = model["lines"][0]
    grid = gridflow.Grid.from_json(json.dumps(model))
    r, x = np.array([[0.0627], [0.0375], [np.nan]]), np.array([[0.0242], [0.0240], [np.nan]])
    rated = np.array([[200.0], [300.0], [np.nan]])
    lines = {"id": [line["id"]], "r1_ohm": r, "x1_ohm": x, "i_rated_a": rated}
    batch = grid.solve_batch({"lines": lines})
    for k in range(2):
        sequence = {**line["sequence"], "r1_ohm": r[k, 0], "x1_ohm": x[k, 0]}
        changed = {**line, "sequence": sequence, "i_rated_a": rated[k, 0]}
        alone = gridflow.Grid.from_json(
            json.dumps({**model, "lines": [changed, *model["lines"][1:]]})
        ).solve()
        np.testing.assert_allclose(batch.nodes["u_pu"][k], alone.nodes["u_pu"], rtol=1e-9)
        np.testing.assert_allclose(
            batch.branches["loading"][k], alone.branches["loading"], rtol=1e-7
        )
    np.testing.assert_allclose(batch.nodes["u_pu"][2], grid.solve().nodes["u_pu"], rtol=1e-9)
    with pytest.raises(gridflow.Error, match="scenario 1"):
        grid.solve_batch({"lines": {"id": [line["id"]], "r1_ohm": [[0.1], [-0.1]]}})
    with pytest.raises(ValueError, match="lines has no field"):
        grid.solve_batch({"lines": {"id": [line["id"]], "length_m": [[0.1]]}})


SIMBENCH = {
    "Node": "id;type;vmSetp;vaSetp;vmR\nGrid;busbar;1.02;0.0;0.4\nEnd;busbar;NULL;NULL;0.4\n",
    "Line": "id;nodeA;nodeB;type;length\nL1;Grid;End;NAYY;0.2\n",
    "LineType": "id;r;x;b;iMax;type\nNAYY;0.2067;0.0804248;260.752;270;cable\n",
    "ExternalNet": "id;node;calc_type\nSupply;Grid;vavm\n",
    "Load": "id;node;profile;pLoad;qLoad;sR\nHouse;End;H0-A;0.02;0.004;0.0204\n",
}


def test_simbench_tables_load_from_texts_and_folders(tmp_path: Path) -> None:
    for name, text in SIMBENCH.items():
        (tmp_path / f"{name}.csv").write_text(text, encoding="utf-8")
    (tmp_path / "LoadProfile.csv").write_text("not read", encoding="utf-8")
    grid = gridflow.load(tmp_path)
    assert grid.names == {
        0: "Grid",
        1: "End",
        1_000_000_000: "L1",
        5_000_000_000: "House",
        4_000_000_000: "Supply",
    }
    sol = grid.solve()
    assert sol.u_pu(grid.id("Node", "End")) == pytest.approx(
        gridflow.Grid.from_simbench_csv(SIMBENCH).solve().u_pu(1), abs=1e-12
    )
    assert 1.0 < sol.nodes["u_pu"][1] < 1.02
    with pytest.raises(gridflow.Error, match='Line "L1": type "NAYX"') as e:
        gridflow.Grid.from_simbench_csv(
            {**SIMBENCH, "Line": SIMBENCH["Line"].replace("NAYY", "NAYX")}
        )
    assert e.value.problems[0]["rule"] == "unknown_type"
    with pytest.raises(FileNotFoundError, match=r"Node\.csv"):
        gridflow.load(tmp_path.parent)


def test_imports_list_what_they_assumed() -> None:
    grid = gridflow.Grid.from_simbench_csv(SIMBENCH)
    assert grid.assumptions == [
        {
            "table": "ExternalNet",
            "index": 0,
            "field": None,
            "rule": "short_circuit_power",
            "value": "10 GVA",
            "message": 'ExternalNet "Supply": short-circuit power is blank; '
            "taken as 10 GVA with R/X 0.1",
        },
        {
            "table": "ExternalNet",
            "index": 0,
            "field": None,
            "rule": "zero_sequence",
            "value": "1",
            "message": 'ExternalNet "Supply": X0/X1 is blank; taken as 1, Z0 = Z1',
        },
    ]
    # The same entries from the Rust core's tuples, in the same order.
    native = [tuple(a.values()) for a in grid.assumptions]
    assert native == grid._native.assumptions()
    assert gridflow.Grid.from_json(grid.to_json()).assumptions == []


FOUR_WIRE = {
    "nodes": [
        {"id": 1, "u_rated_v": 10000},
        {"id": 2, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"], "earthing": {"n": {}}},
        {"id": 3, "u_rated_v": 400, "terminals": ["a", "b", "c", "n"]},
    ],
    "sources": [{"id": 10, "node": 1}],
    "transformers": [
        {
            "id": 20,
            "from": 1,
            "to": 2,
            "u1_v": 10000,
            "u2_v": 400,
            "sn_va": 250000,
            "uk": 0.04,
            "pk_w": 3250,
            "winding_from": "d",
            "winding_to": "yn",
            "clock": 5,
        }
    ],
    "lines": [
        {
            "id": 30,
            "from": 2,
            "to": 3,
            "matrix": {
                "conductors": ["a", "b", "c", "n"],
                "r_ohm": [
                    [0.04, 0.01, 0.01, 0.01],
                    [0.01, 0.04, 0.01, 0.01],
                    [0.01, 0.01, 0.04, 0.01],
                    [0.01, 0.01, 0.01, 0.04],
                ],
                "x_ohm": [
                    [0.03, 0.012, 0.012, 0.012],
                    [0.012, 0.03, 0.012, 0.012],
                    [0.012, 0.012, 0.03, 0.012],
                    [0.012, 0.012, 0.012, 0.03],
                ],
            },
        }
    ],
    "loads": [{"id": 40, "node": 3, "phases": ["a"], "p_w": 10000, "q_var": 0}],
}


def test_voltages_against_the_neutral() -> None:
    grid = gridflow.Grid.from_json(json.dumps(FOUR_WIRE))
    nodes = grid.solve().nodes
    neutral = nodes["terminal"] == "n"
    assert np.isnan(nodes["u_neutral_pu"][neutral]).all()
    at = (nodes["node"] == 3) & (nodes["terminal"] == "a")
    v_n = nodes["voltage"][(nodes["node"] == 3) & neutral][0]
    expected = abs(nodes["voltage"][at][0] - v_n) / nodes["base"][at][0]
    assert nodes["u_neutral_pu"][at][0] == pytest.approx(expected, rel=1e-15)
    assert nodes["u_neutral_pu"][at][0] < nodes["u_pu"][at][0]
    # The batch gives the same bits per scenario, computed in the core like u_pu.
    batch = grid.solve_batch({"loads": {"id": [40], "p_w": np.array([[10e3], [10e3]])}}).nodes
    assert batch["u_neutral_pu"].shape == (2, len(nodes["node"]))
    np.testing.assert_array_equal(batch["u_neutral_pu"][1], nodes["u_neutral_pu"])
    np.testing.assert_array_equal(batch["u_pu"][1], nodes["u_pu"])


def test_four_wire_builds_tn_c_s() -> None:
    grid = gridflow.load(FEEDER)
    four = grid.four_wire(10.0, neutral_ratio={30: 1.0})
    model = json.loads(four.to_json())
    node = next(n for n in model["nodes"] if n["id"] == 3)
    assert node["terminals"] == ["a", "b", "c", "n"]
    assert node["earthing"] == {"n": {"r_ohm": 10.0, "x_ohm": 0.0}}
    assert model["lines"][0]["sequence"]["neutral"] == {
        "ratio": 1.0,
        "earth_resistivity_ohm_m": 100.0,
    }
    assert four.assumptions == []
    taken = grid.four_wire(complex(10, 2)).assumptions
    assert [a["rule"] for a in taken] == ["neutral_conductor"]
    nodes = four.solve().nodes
    assert nodes["u"][nodes["terminal"] == "n"].max() >= 0.0
    # The same grid as Rust builds it from the same document.
    assert gridflow.Grid.from_json(four.to_json()).to_json() == four.to_json()


def test_lookups_of_one_conductor_and_node() -> None:
    sol = gridflow.load(FEEDER).four_wire(10.0, neutral_ratio={30: 1.0}).solve()
    c = sol.conductors
    for k in range(len(c["id"])):
        id, side, t = int(c["id"][k]), str(c["side"][k]), str(c["terminal"][k])
        assert sol.current(id, side, t) == c["current"][k]  # type: ignore[arg-type]
        loading = sol.loading(id, side, t)  # type: ignore[arg-type]
        assert (loading is None) == bool(np.isnan(c["loading"][k]))
        assert loading is None or loading == c["loading"][k]
    i_n = sol.current(30, "to", "n")
    assert i_n is not None
    assert sol.loading(30, "to", "n") == pytest.approx(abs(i_n) / 270.0, rel=1e-12)
    assert sol.loading(20, "to", "n") is None
    n = sol.nodes
    for k in range(len(n["node"])):
        got = sol.u_neutral_pu(int(n["node"][k]), str(n["terminal"][k]))  # type: ignore[arg-type]
        want = n["u_neutral_pu"][k]
        assert got is not None and (got == want or (np.isnan(got) and np.isnan(want)))
    assert sol.current(3, "from") is None
    with pytest.raises(ValueError, match="from or to"):
        sol.current(30, "form")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="a, b, c or n"):
        sol.loading(30, "to", "x")  # type: ignore[arg-type]


def test_four_wire_refuses_invalid_options() -> None:
    grid = gridflow.load(FEEDER)
    with pytest.raises(gridflow.Error) as e:
        grid.four_wire(float("nan"), earth_resistivity_ohm_m=-1.0)
    text = str(e.value)
    assert "customer" in text and "earth_resistivity_ohm_m" in text


def test_names_and_ids_of_an_import() -> None:
    net = {
        "bus": {
            "columns": ["vn_kv", "name"],
            "index": [0, 1],
            "data": [[0.4, "Station"], [0.4, None]],
        },
        "ext_grid": {"columns": ["bus"], "index": [0], "data": [[0]]},
        "load": {
            "columns": ["bus", "p_mw", "name"],
            "index": [0, 1],
            "data": [[1, 0.01, "House"], [1, 0.01, "House"]],
        },
    }
    text = json.dumps(
        {
            "_module": "pandapower.auxiliary",
            "_class": "pandapowerNet",
            "_object": {
                "f_hz": 50.0,
                **{
                    k: {
                        "_module": "pandas.core.frame",
                        "_class": "DataFrame",
                        "_object": json.dumps(v),
                        "orient": "split",
                    }
                    for k, v in net.items()
                },
            },
        }
    )
    grid = gridflow.Grid.from_pandapower_json(text)
    assert grid.names == {0: "Station", 5_000_000_000: "House", 5_000_000_001: "House"}
    assert grid.id("bus", "Station") == 0
    with pytest.raises(KeyError, match="2 load rows are named 'House'"):
        grid.id("load", "House")
    with pytest.raises(KeyError, match="no bus element is named 'Street'"):
        grid.id("bus", "Street")
    assert grid.four_wire(None).names == grid.names
    assert gridflow.Grid.from_json(grid.to_json()).names == {}
