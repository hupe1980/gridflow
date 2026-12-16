"""Tap positions in the state estimate, observability and the bad-data test."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

import gridflow
from gridflow.cli import main


def model(taps: list[int]) -> dict[str, object]:
    """An MV feeder with one 20/0.4 kV transformer per tap, each feeding an LV node with a
    load."""
    nodes: list[dict[str, object]] = [{"id": 1, "u_rated_v": 20000}]
    transformers, loads = [], []
    for k, pos in enumerate(taps):
        nodes += [{"id": 100 + k, "u_rated_v": 20000}, {"id": 200 + k, "u_rated_v": 400}]
        transformers.append(
            {
                "id": 20 + k,
                "from": 100 + k,
                "to": 200 + k,
                "u1_v": 20000,
                "u2_v": 400,
                "sn_va": 400000,
                "uk": 0.04,
                "pk_w": 4600,
                "winding_from": "d",
                "winding_to": "yn",
                "clock": 5,
                "tap": {"side": "from", "pos": pos, "min": -2, "max": 2, "size_v": 500},
            }
        )
        loads.append({"id": 40 + k, "node": 200 + k, "p_w": 60000 + 20000 * k, "q_var": 10000})
    lines = [
        {"id": 30 + k, "from": 1, "to": 100 + k, "sequence": {"r1_ohm": 0.4, "x1_ohm": 0.35}}
        for k in range(len(taps))
    ]
    return {
        "nodes": nodes,
        "sources": [{"id": 10, "node": 1}],
        "lines": lines,
        "transformers": transformers,
        "loads": loads,
    }


def metered(truth: list[int], skip: tuple[int, ...] = ()) -> dict[str, object]:
    """The model at neutral taps, with the voltages and powers of the model at ``truth``."""
    sol = gridflow.Grid.from_json(json.dumps(model(truth))).solve(symmetry="symmetric")
    m = model([0] * len(truth))
    measurements: list[dict[str, object]] = [
        {"kind": "voltage", "id": 900, "node": 1, "u_v": abs(sol.voltage(1) or 0), "sigma_v": 20}
    ]
    for k in range(len(truth)):
        if k in skip:
            continue
        u = abs(sol.voltage(200 + k) or 0)
        measurements.append(
            {"kind": "voltage", "id": 910 + k, "node": 200 + k, "u_v": u, "sigma_v": 0.5}
        )
        p = 60000 + 20000 * k
        measurements.append(
            {
                "kind": "power",
                "id": 930 + k,
                "element": 40 + k,
                "p_w": p,
                "q_var": 10000,
                "sigma_w": 500,
            }
        )
    m["measurements"] = measurements
    return m


def test_the_estimate_recovers_unmetered_taps() -> None:
    grid = gridflow.Grid.from_json(json.dumps(metered([2, -1])))
    est = grid.estimate(symmetry="symmetric", taps=True)
    taps = est.taps
    assert taps["id"].tolist() == [20, 21]
    assert taps["position"].tolist() == [2, -1]
    assert taps["observable"].all()
    assert (taps["sigma"] < 0.3).all()
    assert grid.estimate(symmetry="symmetric").taps.rows == 0
    only = grid.estimate(symmetry="symmetric", taps=[21]).taps
    assert only["id"].tolist() == [21]


def test_observability_names_a_tap_without_meters() -> None:
    grid = gridflow.Grid.from_json(json.dumps(metered([1, 1], skip=(1,))))
    obs = grid.observability(symmetry="symmetric")
    assert obs == {"sources": [], "taps": [21]}
    assert grid.observability(taps=False)["taps"] == []


def test_bad_data_flags_and_leaves_the_choice_to_the_caller() -> None:
    m = metered([0, 0])
    clean = gridflow.Grid.from_json(json.dumps(m)).estimate(symmetry="symmetric")
    assert not clean.bad_data()["detected"]
    m["measurements"][1]["u_v"] += 10  # type: ignore[index]
    est = gridflow.Grid.from_json(json.dumps(m)).estimate(symmetry="symmetric")
    test = est.bad_data(0.99)
    assert test["detected"]
    assert test["worst"] is not None
    assert est.measurements["id"][test["worst"]] == 910
    assert test["threshold"] > 0


def test_a_phase_shifter_is_refused_by_name() -> None:
    m = metered([0, 0])
    m["transformers"][0]["tap"]["angle_deg"] = 30  # type: ignore[index]
    grid = gridflow.Grid.from_json(json.dumps(m))
    with pytest.raises(gridflow.Error) as err:
        grid.estimate(symmetry="symmetric", taps=[20])
    assert "phase_shifter" in str(err.value)


def test_the_command_line_prints_taps_and_observability(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(metered([2, -1], skip=())))
    assert (
        main(["estimate", str(path), "--taps", "--table", "taps", "--symmetry", "symmetric"]) == 0
    )
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [r["position"] for r in rows] == ["2", "-1"]
    assert main(["observability", str(path), "--symmetry", "symmetric"]) == 0
    assert capsys.readouterr().out.strip().splitlines()[0].startswith("kind")
