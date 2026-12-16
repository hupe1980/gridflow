"""MATPOWER case files from Python and the command line."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

import gridflow
from gridflow.cli import main

CASE = """function mpc = two
% two buses
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
\t1\t3\t0\t0\t0\t0\t1\t1\t0\t110\t1\t1.1\t0.9;
\t2\t1\t50\t10\t0\t0\t1\t1\t0\t110\t1\t1.1\t0.9;
];
mpc.gen = [1 0 0 300 -300 1.02 100 1 300 0];
mpc.branch = [1 2 0.01 0.05 0.02 100 100 100 0 0 1 -360 360];
"""


def test_a_case_file_is_detected_and_solved(tmp_path: Path) -> None:
    path = tmp_path / "two.m"
    path.write_text(CASE)
    grid = gridflow.load(path)
    solution = grid.solve()
    assert solution.u_pu(1) == pytest.approx(1.02, abs=1e-12)
    assert 0.9 < (solution.u_pu(2) or 0.0) < 1.02
    assert grid.id("branch", "1") is not None
    assert grid.id("gen", "1") is not None


def test_problems_name_the_row() -> None:
    with pytest.raises(gridflow.Error) as e:
        gridflow.Grid.from_matpower(CASE.replace("1 2 0.01", "1 9 0.01"))
    assert e.value.kind == "invalid"
    assert e.value.problems[0]["element"] == "branch"
    assert "branch 1" in str(e.value)


def test_the_command_solves_a_case(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    path = tmp_path / "two.m"
    path.write_text(CASE)
    assert main(["solve", str(path), "--table", "nodes", "-f", "csv"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [r["node"] for r in rows] == ["1", "2"]
