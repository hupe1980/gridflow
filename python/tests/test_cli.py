"""The ``gridflow`` command line."""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

import gridflow
from gridflow.cli import main

ROOT = Path(__file__).resolve().parents[2]
FEEDER = str(ROOT / "examples" / "feeder.json")
MEASURED = str(ROOT / "examples" / "measured.json")
ORACLE = ROOT / "tests" / "data" / "oracle"
TAPS = ORACLE / "taps_cascade.input.json"


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert main(list(argv)) == 0
    return capsys.readouterr().out


def rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def test_solve_prints_the_node_table_as_csv(capsys: pytest.CaptureFixture[str]) -> None:
    out = rows(run(capsys, "solve", FEEDER))
    sol = gridflow.load(FEEDER).solve()
    assert [r["node"] for r in out] == [str(n) for n in sol.nodes["node"]]
    assert [float(r["u_pu"]) for r in out] == sol.nodes["u_pu"].tolist()  # full precision
    assert {"voltage_re", "voltage_im"} <= set(out[0])


def test_formats_and_output_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    records = json.loads(run(capsys, "solve", FEEDER, "--table", "branches", "-f", "json"))
    assert [r["id"] for r in records] == [30, 20] and isinstance(records[0]["loading"], float)
    table = run(capsys, "short-circuit", FEEDER, "-f", "table").splitlines()
    assert table[0].split()[:3] == ["node", "kind", "terminals"]
    target = tmp_path / "hc.csv"
    assert run(capsys, "hosting-capacity", FEEDER, "--max-change", "0.03", "-o", str(target)) == ""
    hc = rows(target.read_text())
    assert {r["limit"] for r in hc} <= {"voltage_change", "loading", "max_power", "voltage_high"}


def test_batch_gives_the_long_form(capsys: pytest.CaptureFixture[str]) -> None:
    out = rows(
        run(
            capsys,
            "solve",
            str(ORACLE / "batch_lv.input.json"),
            "--batch",
            str(ORACLE / "batch_lv.update.json"),
        )
    )
    assert out[0]["scenario"] == "0" and len({r["scenario"] for r in out}) > 1


def test_estimate_and_sensitivities(capsys: pytest.CaptureFixture[str]) -> None:
    measured = rows(run(capsys, "estimate", MEASURED))
    assert {"id", "quantity", "residual"} <= set(measured[0])
    sens = rows(run(capsys, "sensitivities", FEEDER, "--nodes", "3"))
    assert list(sens[0]) == ["node", "terminal", "u", "3"]
    assert float(sens[-1]["3"]) < 0
    each = rows(run(capsys, "sensitivities", FEEDER, "--nodes", "3", "--phase", "each"))
    assert list(each[0]) == ["node", "terminal", "u", "3:a", "3:b", "3:c"]
    taps = rows(run(capsys, "sensitivities", str(TAPS), "--of", "du_dtap"))
    transformers = [t["id"] for t in json.loads(TAPS.read_text())["data"]["transformer"]]
    assert list(taps[0]) == ["node", "terminal", "u", *map(str, transformers)]
    assert any(float(r[str(transformers[0])]) for r in taps)


def test_errors_name_every_problem(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"nodes": [{"id": 1, "u_rated_v": -5}]}')
    assert main(["check", str(bad)]) == 1
    captured = capsys.readouterr()
    err = captured.err
    assert captured.out == ""
    assert "no_source" in err and "not_positive" in err and err.count("fix:") == 2
    assert main(["check", str(tmp_path / "missing.json")]) == 1
    assert run(capsys, "check", FEEDER).startswith(f"{FEEDER}: valid (3 nodes")
    with pytest.raises(SystemExit) as usage:
        main(["solve", FEEDER, "--batch", FEEDER, "--table", "conductors"])
    assert usage.value.code == 2


def test_python_m_runs_the_command() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "gridflow", "--version"], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == f"gridflow {gridflow.__version__}"


def test_a_failed_batch_scenario_is_never_silent(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    update = {
        "version": "1.0",
        "type": "update",
        "is_batch": True,
        "attributes": {},
        "data": [
            {"sym_load": [{"id": 9, "p_specified": 1e4}]},
            {"sym_load": [{"id": 9, "p_specified": 1e10}]},  # voltage collapse
        ],
    }
    path = tmp_path / "update.json"
    path.write_text(json.dumps(update))
    assert main(["solve", str(ORACLE / "batch_lv.input.json"), "--batch", str(path)]) == 0
    captured = capsys.readouterr()
    assert "warning: 1 scenarios failed, first 1" in captured.err
    out = rows(captured.out)
    assert {r["scenario"]: r["ok"] for r in out} == {"0": "True", "1": "False"}
    assert all(r["energized"] == "False" for r in out if r["ok"] == "False")
    assert all(r["u_pu"] == "" for r in out if r["scenario"] == "1")
    assert any(r["u_pu"] != "" for r in out if r["scenario"] == "0")


def test_control_characters_never_reach_the_terminal(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    evil = tmp_path / "evil.json"
    evil.write_text('{"nodes": [], "\\u001b[2Jcolour": 1}')
    assert main(["check", str(evil)]) == 1
    captured = capsys.readouterr()
    assert "\x1b" not in captured.err and "\\u{1b}" in captured.err and captured.out == ""


def test_files_above_the_input_limit_are_refused_unread(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gridflow, "_MAX_BYTES", 64)
    big = tmp_path / "big.json"
    big.write_text(" " * 1000 + "{}")
    with pytest.raises(gridflow.Error) as err:
        gridflow.load(big)
    assert err.value.kind == "limit"
    assert main(["solve", FEEDER, "--batch", str(big)]) == 1
    assert "limit" in capsys.readouterr().err


def test_contingencies(capsys: pytest.CaptureFixture[str]) -> None:
    grid = str(ORACLE / "mv_lv_unbalanced.input.json")
    out = rows(run(capsys, "contingencies", grid))
    assert out[0]["outage"] == "-1" and {"violated", "nodes_lost", "load_lost_w"} <= set(out[0])
    tight = rows(run(capsys, "contingencies", grid, "--max-loading", "1e-6", "--violated"))
    assert tight and all(r["violated"] == "True" for r in tight)
    assert len(rows(run(capsys, "contingencies", grid, "--violated"))) <= len(out)


def test_envelopes(capsys: pytest.CaptureFixture[str]) -> None:
    grid = str(ORACLE / "mv_mesh.input.json")
    given = rows(run(capsys, "envelopes", grid))
    assert len(given) == 1 and {"import_w", "export_limit"} <= set(given[0])
    # A switching forecast from a Power Grid Model batch update: one row per scenario.
    update = ORACLE / "n1_mv_mesh.update.json"
    steps = rows(run(capsys, "envelopes", grid, "--batch", str(update), "--cos-phi", "0.95"))
    assert len(steps) == len(json.loads(update.read_text())["data"])
    assert all(float(r["import_w"]) >= 0 for r in steps)


def test_assumptions_are_noted_once_per_kind(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    tables = {
        "Node": "id;type;vmSetp;vaSetp;vmR\nGrid;busbar;1.02;0.0;0.4\n",
        "ExternalNet": "id;node;calc_type\nA\x1b[2J;Grid;vavm\nB;Grid;vavm\n",
    }
    for name, text in tables.items():
        (tmp_path / f"{name}.csv").write_text(text, encoding="utf-8")
    assert main(["solve", str(tmp_path)]) == 0
    err = capsys.readouterr().err.splitlines()
    assert err[0] == "gridflow: assumed:"
    assert err[1].endswith("[short_circuit_power] (and 1 more ExternalNet rows)")
    assert err[2].endswith("[zero_sequence] (and 1 more ExternalNet rows)")
    assert "\x1b" not in err[1] and len(err) == 3
    assert main(["solve", "-q", str(tmp_path)]) == 0
    assert capsys.readouterr().err == ""
    assert main(["check", str(tmp_path)]) == 0
    assert capsys.readouterr().err.startswith("gridflow: assumed:")


def test_four_wire(capsys: pytest.CaptureFixture[str]) -> None:
    out = rows(run(capsys, "solve", FEEDER, "--four-wire", "10", "-f", "csv"))
    assert {r["terminal"] for r in out if r["node"] == "3"} == {"a", "b", "c", "n"}
    assert main(["solve", FEEDER, "--four-wire", "none", "-f", "csv"]) == 0
    err = capsys.readouterr().err
    assert err.startswith("gridflow: assumed:") and "[neutral_conductor]" in err
    with pytest.raises(SystemExit):
        main(["solve", FEEDER, "--four-wire", "ten"])
    out = rows(run(capsys, "solve", FEEDER, "--table", "conductors", "-f", "csv"))
    assert "loading" in out[0] and out[0]["loading"] != ""


def test_named_grids_get_a_name_column(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    tables = {
        "Node": "id;type;vmSetp;vaSetp;vmR\nGrid;busbar;1.0;0.0;0.4\nEnd\x1b[2J;busbar;;;0.4\n",
        "Line": "id;nodeA;nodeB;type;length\nL1;Grid;End\x1b[2J;NAYY;0.2\n",
        "LineType": "id;r;x;b;iMax;type\nNAYY;0.2067;0.0804248;260.752;270;cable\n",
        "ExternalNet": "id;node;calc_type;Sk2;Rk2\nSupply;Grid;vavm;100;0.1\n",
    }
    for name, text in tables.items():
        (tmp_path / f"{name}.csv").write_text(text, encoding="utf-8")
    out = rows(run(capsys, "solve", str(tmp_path), "-q", "-f", "csv"))
    assert list(out[0])[:2] == ["node", "name"] and out[0]["name"] == "Grid"
    branches = rows(run(capsys, "solve", str(tmp_path), "-q", "-f", "csv", "--table", "branches"))
    assert list(branches[0])[:2] == ["id", "name"] and branches[0]["name"] == "L1"
    aligned = run(capsys, "solve", str(tmp_path), "-q", "-f", "table")
    assert "\x1b" not in aligned and "End\\x1b[2J" in aligned
    assert "name" not in rows(run(capsys, "solve", FEEDER, "-f", "csv"))[0]


def test_unsupplied_envelope(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    update = tmp_path / "outage.json"
    update.write_text(
        json.dumps(
            {
                "version": "1.0",
                "type": "update",
                "is_batch": True,
                "attributes": {},
                "data": [{"line": [{"id": 30, "from_status": 0, "to_status": 0}]}],
            }
        )
    )
    (row,) = rows(run(capsys, "envelopes", FEEDER, "--batch", str(update)))
    for side in ("import", "export"):
        assert row[side + "_limit"] == "unsupplied"
        assert row[side + "_element"] == "3"
        assert float(row[side + "_w"]) == 0


def test_voltage_projection_requires_batch(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["solve", FEEDER, "--table", "voltages"])
    assert exc.value.code == 2
    assert "requires --batch" in capsys.readouterr().err
    args = [
        "solve",
        str(ORACLE / "batch_lv.input.json"),
        "--batch",
        str(ORACLE / "batch_lv.update.json"),
    ]
    full = rows(run(capsys, *args))
    narrow = rows(run(capsys, *args, "--table", "voltages"))
    assert list(narrow[0]) == ["scenario", "node", "terminal", "u_neutral_pu", "energized", "ok"]
    assert narrow == [{k: r[k] for k in narrow[0]} for r in full]


def test_streamed_voltage_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from gridflow.cli import write

    def unexpected_expansion(self: gridflow.Table) -> None:
        pytest.fail("the writer expanded all scenarios before emitting rows")

    monkeypatch.setattr(gridflow.Table, "_records", unexpected_expansion)
    grid = gridflow.load(FEEDER).four_wire(10.0)
    for updates in ({}, {"loads": {"id": [40], "p_w": [[60000.0], [5e8]]}}):
        table = grid.solve_batch(updates).voltages()
        out = io.StringIO()
        write(table, "json", out)
        records = json.loads(out.getvalue())
        out = io.StringIO()
        write(table, "csv", out)
        parsed = rows(out.getvalue())
        assert len(parsed) == len(records) == table.rows * table["energized"].shape[0]
        if updates:
            assert records[-1]["scenario"] == 1
            assert records[0]["u_neutral_pu"] is not None
            assert all(
                r["u_neutral_pu"] is None
                for r in records
                if r["scenario"] == 1 or r["terminal"] == "n"
            )
            assert parsed[-1]["u_neutral_pu"] == ""


def test_loading_projection_on_command_line(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["solve", FEEDER, "--table", "loadings"])
    assert exc.value.code == 2
    assert "--table branches" in capsys.readouterr().err
    args = [
        "solve",
        str(ORACLE / "batch_lv.input.json"),
        "--batch",
        str(ORACLE / "batch_lv.update.json"),
        "--table",
    ]
    full = rows(run(capsys, *args, "branches"))
    narrow = rows(run(capsys, *args, "loadings"))
    assert list(narrow[0]) == ["scenario", "id", "kind", "loading", "ok"]
    assert narrow == [{k: r[k] for k in narrow[0]} for r in full]


@pytest.mark.parametrize("name", ["feeder", "measured", "substation"])
def test_example_export(name: str, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    text = run(capsys, "example", name)
    assert text == (ROOT / "examples" / f"{name}.json").read_text()
    path = tmp_path / "model.json"
    path.write_text(text)
    assert rows(run(capsys, "solve", str(path)))
    if name == "feeder":
        assert run(capsys, "example") == text


def test_example_refuses_paths(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["example", FEEDER])
    assert exc.value.code == 2
    assert capsys.readouterr().out == ""


def test_output_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert main(["solve", FEEDER, "-o", str(tmp_path / "missing" / "out.csv")]) == 1
    output = capsys.readouterr()
    assert "out.csv" in output.err and not output.out


def test_example_normalizes_windows_checkout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("gridflow._native.example_json", lambda name: "{\r\n}\r\n")
    assert run(capsys, "example") == "{\n}\n"


def test_generator_profiles(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    grid = tmp_path / "grid.json"
    grid.write_text("""{"nodes":[{"id":1,"u_rated_v":400}],
        "sources":[{"id":2,"node":1,"u_ref_pu":1.08}],
        "generators":[{"id":3,"node":1,"sn_va":6000,
        "control":{"mode":"vde_4105_2026_q_u","q_max_var":1800}}]}""")
    path = tmp_path / "profiles.json"
    path.write_text('{"generators":{"id":[3],"sn_va":[[4000],[null],[10000]]}}')
    args = ["solve", str(grid), "--profiles", str(path), "--table", "appliances"]
    out = rows(run(capsys, *args))
    assert [float(r["q"]) for r in out if r["id"] == "3"] == pytest.approx([-1200, -1800, -3000])
    path.write_text('{"generators":{"id":[3],"sn_va":[[4000],[10000]],"q_max_var":[[900],[null]]}}')
    out = rows(run(capsys, *args))
    assert [float(r["q"]) for r in out if r["id"] == "3"] == pytest.approx([-900, -3000])
    for bad in [
        "{",
        "[]",
        '{"generators":{"sn_va":[[0]]}}',
        '{"generators":{"id":[3.5],"sn_va":[[4000]]}}',
        '{"generators":{"id":[3],"sn_va":[[4000]],"sn_va":[[6000]]}}',
        '{"generators":{"id":[3],"sn_va":[[0]]}}',
    ]:
        path.write_text(bad)
        assert main(args) == 1
        assert "error:" in capsys.readouterr().err
