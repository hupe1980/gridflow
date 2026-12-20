"""CGMES models from Python and the command line: files, folders, zip archives and texts."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pytest

import gridflow
from gridflow.cli import main

HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
    'xmlns:cim="http://iec.ch/TC57/CIM100#">\n'
)
CIM = "http://iec.ch/TC57/CIM100#"


def obj(mrid: str, cls: str, *fields: tuple[str, str]) -> str:
    """One object; a value starting with ``#`` is a reference, with ``:`` an enumeration."""
    body = [f"<cim:IdentifiedObject.mRID>{mrid}</cim:IdentifiedObject.mRID>"]
    for name, value in fields:
        if value.startswith("#"):
            body.append(f'<cim:{name} rdf:resource="#_{value[1:]}"/>')
        elif value.startswith(":"):
            body.append(f'<cim:{name} rdf:resource="{CIM}{value[1:]}"/>')
        else:
            body.append(f"<cim:{name}>{value}</cim:{name}>")
    return f'<cim:{cls} rdf:ID="_{mrid}">' + "".join(body) + f"</cim:{cls}>\n"


def uid(n: int) -> str:
    return f"00000000-0000-4000-8000-{n:012d}"


A, B = uid(2), uid(3)

# The equipment: two nodes at 110 kV, a line, a load and the grid holding 112 kV.
EQUIPMENT = (
    HEAD
    + "".join(
        [
            obj(uid(1), "BaseVoltage", ("BaseVoltage.nominalVoltage", "110")),
            obj(A, "TopologicalNode", ("TopologicalNode.BaseVoltage", f"#{uid(1)}")),
            obj(B, "TopologicalNode", ("TopologicalNode.BaseVoltage", f"#{uid(1)}")),
            obj(uid(4), "ACLineSegment", ("ACLineSegment.r", "2"), ("ACLineSegment.x", "8")),
            obj(
                uid(5),
                "Terminal",
                ("Terminal.ConductingEquipment", f"#{uid(4)}"),
                ("Terminal.TopologicalNode", f"#{A}"),
                ("ACDCTerminal.sequenceNumber", "1"),
            ),
            obj(
                uid(6),
                "Terminal",
                ("Terminal.ConductingEquipment", f"#{uid(4)}"),
                ("Terminal.TopologicalNode", f"#{B}"),
                ("ACDCTerminal.sequenceNumber", "2"),
            ),
            obj(uid(7), "EnergyConsumer"),
            obj(
                uid(8),
                "Terminal",
                ("Terminal.ConductingEquipment", f"#{uid(7)}"),
                ("Terminal.TopologicalNode", f"#{B}"),
            ),
            obj(
                uid(9),
                "ExternalNetworkInjection",
                ("ExternalNetworkInjection.referencePriority", "1"),
                ("RegulatingCondEq.RegulatingControl", f"#{uid(11)}"),
            ),
            obj(
                uid(10),
                "Terminal",
                ("Terminal.ConductingEquipment", f"#{uid(9)}"),
                ("Terminal.TopologicalNode", f"#{A}"),
            ),
            obj(
                uid(11),
                "RegulatingControl",
                ("RegulatingControl.Terminal", f"#{uid(10)}"),
                ("RegulatingControl.mode", ":RegulatingControlModeKind.voltage"),
            ),
        ]
    )
    + "</rdf:RDF>\n"
)

# The steady-state hypothesis: the load's power and the grid's set point.
HYPOTHESIS = (
    HEAD
    + "".join(
        [
            obj(uid(7), "EnergyConsumer", ("EnergyConsumer.p", "20"), ("EnergyConsumer.q", "5")),
            obj(
                uid(9),
                "ExternalNetworkInjection",
                ("ExternalNetworkInjection.p", "0"),
                ("ExternalNetworkInjection.q", "0"),
                ("RegulatingCondEq.controlEnabled", "true"),
            ),
            obj(
                uid(11),
                "RegulatingControl",
                ("RegulatingControl.targetValue", "112"),
                ("RegulatingControl.enabled", "true"),
            ),
        ]
    )
    + "</rdf:RDF>\n"
)


def check(grid: gridflow.Grid) -> None:
    solution = grid.solve()
    a, b = grid.id("TopologicalNode", A), grid.id("TopologicalNode", B)
    assert a is not None and b is not None
    assert solution.u_pu(a) == pytest.approx(112 / 110, abs=1e-12)
    assert 0.9 < (solution.u_pu(b) or 0.0) < 112 / 110
    assert grid.id("ACLineSegment", uid(4)) is not None


def test_texts() -> None:
    check(gridflow.Grid.from_cgmes([EQUIPMENT, HYPOTHESIS]))


def test_a_folder_is_detected(tmp_path: Path) -> None:
    (tmp_path / "model_EQ.xml").write_text(EQUIPMENT)
    (tmp_path / "model_SSH.xml").write_text(HYPOTHESIS)
    check(gridflow.load(tmp_path))


def test_a_zip_of_zips_is_detected(tmp_path: Path) -> None:
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("model_SSH.xml", HYPOTHESIS)
    path = tmp_path / "model.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model_EQ.xml", EQUIPMENT)
        z.writestr("ssh.zip", inner.getvalue())
        z.writestr("readme.txt", "not a document")
    check(gridflow.load(path))


def test_an_archive_inflating_past_the_limit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gridflow, "_MAX_BYTES", 1000)
    path = tmp_path / "bomb.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model_EQ.xml", " " * 100_000)
    with pytest.raises(gridflow.Error) as e:
        gridflow.Grid.from_cgmes(path)
    assert e.value.kind == "limit"


def test_problems_name_class_and_mrid() -> None:
    with pytest.raises(gridflow.Error) as e:
        gridflow.Grid.from_cgmes([EQUIPMENT])
    assert "EnergyConsumer" in str(e.value) and uid(7) in str(e.value)
    assert e.value.problems[0]["element"] == "EnergyConsumer"


def test_the_command_solves_a_folder(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    (tmp_path / "EQ.xml").write_text(EQUIPMENT)
    (tmp_path / "SSH.xml").write_text(HYPOTHESIS)
    assert main(["solve", str(tmp_path), "--table", "nodes", "-f", "csv"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(rows) == 2


def _declaring(document: str, profile: str) -> str:
    """The document with a model header declaring ``profile``."""
    header = (
        'xmlns:md="http://iec.ch/TC57/61970-552/ModelDescription/1#">\n'
        '<md:FullModel rdf:about="urn:uuid:00000000-0000-4000-8000-000000000000">'
        f"<md:Model.profile>{profile}</md:Model.profile></md:FullModel>\n"
    )
    return document.replace(
        'xmlns:cim="http://iec.ch/TC57/CIM100#">\n', f'xmlns:cim="{CIM}" ' + header, 1
    )


def test_an_equipment_model_loads_and_takes_profiles(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    (tmp_path / "model_EQ.xml").write_text(
        _declaring(EQUIPMENT, "http://iec.ch/TC57/ns/CIM/CoreEquipment-EU/3.0")
    )
    grid = gridflow.load(tmp_path)
    rules = {a["rule"] for a in grid.assumptions}
    assert {"equipment_only", "no_injection", "slack"} <= rules
    load = grid.id("EnergyConsumer", uid(7))
    assert load is not None
    a, b = grid.id("TopologicalNode", A), grid.id("TopologicalNode", B)
    result = grid.solve_batch({"loads": {"id": [load], "p_w": [[0.0], [20e6]]}})
    idle, loaded = result.solution(0), result.solution(1)
    assert idle.u_pu(a) == pytest.approx(1.0, abs=1e-12)
    assert idle.u_pu(b) == pytest.approx(1.0, abs=1e-9)
    assert (loaded.u_pu(b) or 1.0) < 1.0
    assert main(["solve", str(tmp_path), "--table", "nodes", "-f", "csv"]) == 0
    assert len(list(csv.DictReader(io.StringIO(capsys.readouterr().out)))) == 2


def test_a_hypothesis_document_fills_nothing() -> None:
    hypothesis = _declaring(HYPOTHESIS, "http://iec.ch/TC57/ns/CIM/SteadyStateHypothesis-EU/3.0")
    without_load = hypothesis.replace("<cim:EnergyConsumer.p>20</cim:EnergyConsumer.p>", "")
    with pytest.raises(gridflow.Error) as e:
        gridflow.Grid.from_cgmes([EQUIPMENT, without_load])
    assert uid(7) in str(e.value)
    grid = gridflow.Grid.from_cgmes([EQUIPMENT, hypothesis])
    assert not {a["rule"] for a in grid.assumptions} & {"equipment_only", "no_injection"}
