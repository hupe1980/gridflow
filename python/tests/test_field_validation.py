"""Estimates on recorded data: missing readings, held-out measurements and their errors."""

from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest

import gridflow
from gridflow.cli import main


def _without(*ids: int) -> gridflow.Grid:
    doc = json.loads(gridflow.example("measured").to_json())
    doc["measurements"] = [m for m in doc["measurements"] if m["id"] not in ids]
    return gridflow.Grid.from_json(json.dumps(doc))


def test_held_out_readings_are_compared_not_fitted() -> None:
    grid = gridflow.example("measured")
    held = grid.estimate(held_out=[51])
    plain = _without(51).estimate()
    assert held.solution.u_pu(3) == pytest.approx(plain.solution.u_pu(3), abs=1e-9)
    assert held.objective == pytest.approx(plain.objective, abs=1e-9)
    assert held.degrees_of_freedom == plain.degrees_of_freedom
    m = held.measurements
    rows = np.flatnonzero(m["held_out"])
    assert list(m["id"][rows]) == [51]
    errors = held.held_out
    assert errors["count"] == 1
    assert errors["mean_abs_v"] == pytest.approx(abs(m["residual"][rows[0]]))


def test_an_unknown_held_out_id_is_refused() -> None:
    with pytest.raises(gridflow.Error) as info:
        gridflow.example("measured").estimate(held_out=[999])
    assert info.value.kind == "invalid"
    assert "999" in str(info.value)


def test_a_missing_reading_drops_out_of_its_step() -> None:
    grid = gridflow.example("measured")
    batch = grid.estimate_batch(
        {"measurements": {"id": [51], "value": np.array([[220.0], [np.nan], [221.0]])}},
        held_out=[],
    )
    assert batch.ok.all()
    assert batch.objective[1] == pytest.approx(_without(51).estimate().objective, abs=1e-9)
    step = batch.estimate(1)
    assert step.degrees_of_freedom == grid.estimate().degrees_of_freedom - 1
    m = step.measurements
    row = int(np.flatnonzero(m["id"] == 51)[0])
    assert np.isnan(m["measured"][row]) and not m["held_out"][row]


def test_a_batch_reports_held_out_errors_per_step() -> None:
    grid = gridflow.example("measured")
    batch = grid.estimate_batch(
        {"measurements": {"id": [51], "value": np.array([[220.0], [np.nan]])}}, held_out=[51]
    )
    table = batch.held_out
    assert list(table["count"]) == [1, 0]
    assert np.isnan(table["mean_abs_v"][1])
    chunks = list(
        grid.estimate_batch_chunks(
            {"measurements": {"id": [51], "value": np.array([[220.0], [np.nan]])}},
            chunk_size=1,
            held_out=[51],
        )
    )
    assert [int(part.held_out["count"][0]) for _, part in chunks] == [1, 0]


def test_observability_ignores_held_out_voltages() -> None:
    obs = gridflow.example("measured").observability(held_out=[50, 51])
    assert obs["sources"]


def test_the_command_line_holds_out_and_summarises(
    tmp_path: object, capsys: pytest.CaptureFixture[str]
) -> None:
    from pathlib import Path

    path = Path(str(tmp_path)) / "measured.json"
    path.write_text(gridflow.example("measured").to_json(), encoding="utf-8")
    assert (
        main(["estimate", str(path), "--held-out", "51", "--table", "held-out", "--format", "csv"])
        == 0
    )
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows[0]["count"] == "1"
    assert float(rows[0]["mean_abs_v"]) >= 0


def _feeder() -> gridflow.Grid:
    """One 20/0.4 kV transformer (tap ±2 of 2.5 %, given 0) with a voltage reading upstream
    (id 9000) and a smart meter behind it (id 100)."""
    return gridflow.Grid.from_json(
        json.dumps(
            {
                "nodes": [
                    {"id": 1, "u_rated_v": 20000},
                    {"id": 2, "u_rated_v": 400},
                ],
                "sources": [{"id": 10, "node": 1}],
                "transformers": [
                    {
                        "id": 60,
                        "from": 1,
                        "to": 2,
                        "u1_v": 20000,
                        "u2_v": 400,
                        "sn_va": 400000,
                        "uk": 0.04,
                        "pk_w": 4600,
                        "winding_from": "d",
                        "winding_to": "yn",
                        "clock": 5,
                        "tap": {"side": "from", "pos": 0, "min": -2, "max": 2, "size_v": 500},
                    }
                ],
                "loads": [{"id": 70, "node": 2, "p_w": 60000, "q_var": 12000}],
                "measurements": [
                    {"kind": "voltage", "id": 9000, "node": 1, "u_v": 11547, "sigma_v": 23},
                    {"kind": "voltage", "id": 100, "node": 2, "u_v": 230, "sigma_v": 2},
                ],
            }
        )
    )


def _series() -> dict[str, dict[str, object]]:
    """24 steps of varying load on :func:`_feeder` with its tap at +1: the schedules and the
    readings, exact."""
    grid = _feeder()
    doc = json.loads(grid.to_json())
    doc["transformers"][0]["tap"]["pos"] = 1
    truth = gridflow.Grid.from_json(json.dumps(doc))
    load = 60000.0 * (0.6 + 0.4 * np.abs(np.sin(np.arange(24) / 4)))
    flow = truth.solve_batch(
        {"loads": {"id": [70], "p_w": load[:, None], "q_var": 0.2 * load[:, None]}}
    )

    def u(k: int, node: int, rated: float) -> float:
        pu = flow.solution(k).u_pu(node)
        assert pu is not None
        return float(pu * rated / np.sqrt(3))

    u_mv = np.array([u(k, 1, 20000) for k in range(24)])
    u_lv = np.array([u(k, 2, 400) for k in range(24)])
    updates = {
        "loads": {"id": [70], "p_w": load[:, None], "q_var": 0.2 * load[:, None]},
        "measurements": {"id": [9000, 100], "value": np.stack([u_mv, u_lv], axis=1)},
    }
    return updates


def test_a_series_estimates_each_tap_once() -> None:
    grid = _feeder()
    updates = _series()
    batch = grid.estimate_batch(updates, taps=True)
    taps = batch.estimated_taps
    assert list(taps["id"]) == [60]
    assert list(taps["position"]) == [1]
    assert bool(taps["observable"][0])
    assert batch.ok.all()
    assert len(grid.estimate_batch(updates).estimated_taps["id"]) == 0


def test_the_estimated_taps_set_a_grid_to_stream() -> None:
    grid = _feeder()
    updates = _series()
    batch = grid.estimate_batch(updates, taps=True)
    at = grid.at_taps(batch.estimated_taps)
    chunks = list(at.estimate_batch_chunks(updates, chunk_size=2))
    objectives = np.concatenate([part.objective for _, part in chunks])
    np.testing.assert_allclose(objectives, batch.objective, rtol=1e-9)
    with pytest.raises(gridflow.Error, match="unknown_tap"):
        grid.at_taps({"id": [424242], "position": [0]})


def test_the_command_line_estimates_taps_from_a_series(
    tmp_path: object, capsys: pytest.CaptureFixture[str]
) -> None:
    from pathlib import Path

    grid_path = Path(str(tmp_path)) / "feeder.json"
    grid_path.write_text(_feeder().to_json(), encoding="utf-8")
    profiles = {
        component: {k: np.asarray(v).tolist() for k, v in spec.items()}
        for component, spec in _series().items()
    }
    profiles["measurements"]["value"][3][1] = float("nan")
    profiles_path = Path(str(tmp_path)) / "week.json"
    profiles_path.write_text(json.dumps(profiles), encoding="utf-8")
    args = ["estimate", str(grid_path), "--profiles", str(profiles_path), "--format", "csv"]
    assert main([*args, "--taps", "--table", "taps"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows[0]["id"] == "60" and rows[0]["position"] == "1"
    assert main([*args, "--table", "steps"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(rows) == 24


def test_a_line_to_line_meter_is_batched_and_held_out() -> None:
    model = json.loads(gridflow.example("measured").to_json())
    sensor = {"kind": "voltage", "node": 3, "connection": "delta", "u_v": 380, "sigma_v": 1}
    model["measurements"] += [{**sensor, "id": 60, "terminal": t} for t in "abc"]
    grid = gridflow.Grid.from_json(json.dumps(model))
    readings = np.array([[[381.0, 382.0, 383.0]], [[381.0, np.nan, 383.0]]])
    batch = grid.estimate_batch({"measurements": {"id": [60], "value": readings}}, held_out=[60])
    assert batch.held_out["count"].tolist() == [3, 2]
    table = batch.estimate(0).measurements
    rows = np.flatnonzero(table["id"] == 60)
    assert [table["quantity"][k] for k in rows] == ["u_ll"] * 3
    assert table["measured"][rows].tolist() == [381.0, 382.0, 383.0]
    u = batch.solution(0)
    a, b = u.voltage(3, "a"), u.voltage(3, "b")
    assert a is not None and b is not None
    assert abs(table["estimated"][rows[0]] - abs(a - b)) < 1e-6
