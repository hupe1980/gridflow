"""The island table of every solution and the check of voltages computed elsewhere."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gridflow
from gridflow.cli import main

ROOT = Path(__file__).resolve().parents[2]
FEEDER = str(ROOT / "examples" / "feeder.json")
DATA = ROOT / "tests" / "data" / "pandapower"


def test_every_solution_reports_its_islands() -> None:
    sol = gridflow.example().solve()
    islands = sol.islands
    assert list(islands) == [
        "island",
        "nodes",
        "sources",
        "unchecked",
        "mismatch",
        "kind",
        "id",
        "terminal",
        "relative",
    ]
    assert islands["island"].tolist() == [1]
    assert islands["nodes"].tolist() == [3]
    assert islands["relative"].max() < 1e-9
    assert gridflow.example("measured").estimate().solution.islands.rows == 1


def test_checking_a_solution_reproduces_its_flows() -> None:
    grid = gridflow.example()
    sol = grid.solve(symmetry="asymmetric")
    checked = grid.check(sol.nodes, symmetry="asymmetric")
    assert checked.method == "given"
    np.testing.assert_allclose(checked.branches["p_from"], sol.branches["p_from"], rtol=1e-9)
    assert checked.islands["relative"].max() < 1e-6


def test_check_takes_a_dataframe_and_locates_a_wrong_voltage() -> None:
    pd = pytest.importorskip("pandas")
    grid = gridflow.example()
    frame = grid.solve(symmetry="asymmetric").nodes.to_pandas()
    frame.loc[(frame.node == 3) & (frame.terminal == "a"), "voltage"] *= 1.01
    islands = grid.check(frame, symmetry="asymmetric").islands
    assert islands["relative"][0] > 1e-3
    assert islands["id"][0] in (2, 3)
    assert isinstance(frame, pd.DataFrame)


def test_invalid_voltages_are_listed_at_once() -> None:
    grid = gridflow.example()
    voltages = {
        "node": [1, 99, 3],
        "terminal": ["a", "a", "a"],
        "voltage": [5773.0, 230.0, complex(math.nan, 0.0)],
    }
    with pytest.raises(gridflow.Error) as err:
        grid.check(voltages, symmetry="symmetric")
    rules = {p["rule"] for p in err.value.problems}
    assert {"unknown_node", "not_finite", "missing"} <= rules


def test_mismatched_columns_are_refused() -> None:
    with pytest.raises(ValueError, match="one entry per row"):
        gridflow.example().check({"node": [1, 2], "terminal": ["a"], "voltage": [1.0, 2.0]})


def test_an_unsolvable_grid_says_so() -> None:
    model = json.loads(gridflow.example().to_json())
    model["loads"][0]["p_w"] = 2e6
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_json(json.dumps(model)).solve()
    assert "unsolvable" in str(err.value)
    assert "cannot carry this load" in str(err.value)


@pytest.mark.parametrize("name", sorted(p.stem for p in DATA.glob("*.json")))
def test_pandapower_results_pass_gridflow_check(name: str) -> None:
    pd = pytest.importorskip("pandas")
    import gridflow.pandapower as gpp

    doc: dict[str, Any] = json.loads((DATA / f"{name}.json").read_text())
    options = doc.pop("options")
    net = {k: pd.DataFrame(**v) for k, v in doc.items()}
    checked = gpp.check(net, **options)
    assert checked.method == "given"
    # pandapower's own voltages meet gridflow's network equations to rounding.
    assert checked.islands["relative"].max() < 1e-12
    assert checked.islands["unchecked"].min() >= 1  # the external grid's bus is the slack


def test_the_command_checks_a_voltages_csv(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    sol = gridflow.load(FEEDER).solve()
    path = tmp_path / "v.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node", "terminal", "u", "angle_deg"])
        for node, terminal, v in zip(
            sol.nodes["node"], sol.nodes["terminal"], sol.nodes["voltage"], strict=True
        ):
            w.writerow([node, terminal, abs(v), math.degrees(np.angle(v))])
    assert main(["check", FEEDER, "--voltages", str(path), "-f", "csv"]) == 0
    out = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert out[0]["island"] == "1"
    assert float(out[0]["relative"]) < 1e-6
    assert main(["solve", FEEDER, "--table", "islands", "-f", "csv"]) == 0
    assert "relative" in capsys.readouterr().out


def test_the_command_checks_its_own_nodes_table(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "nodes.csv"
    assert main(["solve", FEEDER, "--table", "nodes", "-f", "csv", "-o", str(path)]) == 0
    assert main(["check", FEEDER, "--voltages", str(path), "-f", "csv"]) == 0
    out = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert float(out[0]["relative"]) < 1e-9


def test_the_command_names_the_voltage_columns(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "v.csv"
    path.write_text("node,terminal,u_v\n3,a,230\n")
    assert main(["check", FEEDER, "--voltages", str(path)]) == 1
    assert "voltage_re, voltage_im or u, angle_deg" in capsys.readouterr().err


def test_the_command_escapes_a_bad_csv_field(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "v.csv"
    path.write_text("node,terminal,u,angle_deg\n3,\x1b[2J,230,0\n")
    assert main(["check", FEEDER, "--voltages", str(path)]) == 1
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "terminal must be" in err
