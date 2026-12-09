"""The Python package: loading, solving, tables, batches, errors."""

from __future__ import annotations

import json
import re
from pathlib import Path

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
