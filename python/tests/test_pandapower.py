"""pandapower networks against pandapower's own power flow (fixtures from
oracle/pandapower_nets.py), refusals, options and the id scheme."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gridflow
import gridflow.pandapower as gpp

pd = pytest.importorskip("pandas")

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "pandapower"
NETS = sorted(p.stem for p in DATA.glob("*.json"))


def fixture(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    doc = json.loads((DATA / f"{name}.json").read_text())
    net = {k: pd.DataFrame(**v) for k, v in doc.items() if not k.startswith("res_")}
    want = {k: pd.DataFrame(**v) for k, v in doc.items() if k.startswith("res_")}
    return net, want


def values(df: Any, column: str) -> np.ndarray:
    return np.asarray(pd.to_numeric(df[column], errors="coerce"), dtype=float)


@pytest.mark.parametrize("name", NETS)
def test_runpp_agrees_with_pandapower(name: str) -> None:
    net, want = fixture(name)
    gpp.runpp(net)
    assert net["converged"] is True
    flow = np.nanmax(np.abs(values(want["res_ext_grid"], "p_mw")))
    current = np.nanmax(values(want["res_line"], "i_ka"))
    for table, expected in want.items():
        got = net[table]
        assert list(got.index) == list(expected.index), table
        for column in expected.columns:
            a, b = values(got, column), values(expected, column)
            assert np.array_equal(np.isnan(a), np.isnan(b)), (table, column)
            # Ten times tighter than the targets of the guide, to catch any regression.
            if column.startswith("vm"):
                tol = 1e-9
            elif column.startswith("va"):
                tol = 1e-7
            elif column.endswith(("_mw", "_mvar")):
                tol = 1e-8 * flow
            elif column.endswith("_ka"):
                tol = 1e-8 * current
            else:
                tol = 1e-6  # loading in percentage points
            assert np.nanmax(np.abs(a - b), initial=0.0) <= tol, (table, column)


def test_unrepresentable_elements_are_refused_at_once() -> None:
    net, _ = fixture("kerber_landnetz")
    net["gen"] = pd.DataFrame({"bus": [3], "p_mw": [0.01], "vm_pu": [1.0], "in_service": [True]})
    net["load"].loc[0, "const_z_p_percent"] = 50.0
    net["switch"] = pd.DataFrame(
        {"bus": [2], "element": [3], "et": ["b"], "closed": [True], "z_ohm": [0.1]}
    )
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    assert err.value.kind == "invalid"
    found = {(p["element"], p["id"], p["rule"]) for p in err.value.problems}
    assert found == {
        ("gen", 0, "unsupported_element"),
        ("load", 0, "mixed_zip"),
        ("switch", 0, "switch_impedance"),
    }


def test_out_of_service_unsupported_rows_are_accepted() -> None:
    net, _ = fixture("kerber_landnetz")
    net["gen"] = pd.DataFrame({"bus": [3], "p_mw": [0.01], "in_service": [False]})
    gridflow.Grid.from_pandapower(net)


def test_indices_and_values_are_checked() -> None:
    net, _ = fixture("kerber_landnetz")
    net["load"] = net["load"].rename(index={net["load"].index[0]: 10**9})
    net["line"].loc[0, "length_km"] = float("nan")
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    rules = {(p["element"], p["rule"], p["field"]) for p in err.value.problems}
    assert rules == {("load", "index_range", None), ("line", "not_finite", "length_km")}


def test_transformer_cases_are_refused() -> None:
    net, _ = fixture("meshed")
    trafo = net["trafo"]
    trafo.loc[0, "vector_group"] = "Yzn5"
    trafo.loc[1, "tap_changer_type"] = "Ideal"
    trafo.loc[2, "df"] = 0.9
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    found = {(p["id"], p["rule"]) for p in err.value.problems}
    assert found == {(0, "vector_group"), (1, "phase_shifter"), (2, "derating")}


def test_a_refused_run_leaves_no_stale_results() -> None:
    net, _ = fixture("kerber_landnetz")
    gpp.runpp(net)
    assert len(net["res_bus"]) == len(net["bus"])
    net["gen"] = pd.DataFrame({"bus": [3], "p_mw": [0.01], "in_service": [True]})
    with pytest.raises(gridflow.Error):
        gpp.runpp(net)
    assert net["converged"] is False
    written = [t for t in net if str(t).startswith("res_")]
    assert len(written) == 10 and all(len(net[t]) == 0 for t in written)


def test_options() -> None:
    net, _ = fixture("meshed")
    with pytest.raises(ValueError, match="distributed"):
        gpp.runpp(net, distributed_slack=True)
    with pytest.raises(ValueError, match="trafo_loading"):
        gpp.runpp(net, trafo_loading="power")
    with pytest.raises(TypeError, match="voltage_depend_load"):
        gpp.runpp(net, voltage_depend_load=False)
    gpp.runpp(net, algorithm="nr", init="auto", trafo_model="t", tolerance_mva=1e-9)
    z = int(net["load"].index[net["load"]["const_z_p_percent"] == 100][0])
    assert net["res_load"].loc[z, "p_mw"] != pytest.approx(net["load"].loc[z, "p_mw"], rel=1e-6)
    gpp.runpp(net, voltage_depend_loads=False)
    assert net["res_load"].loc[z, "p_mw"] == pytest.approx(net["load"].loc[z, "p_mw"], rel=1e-12)


def test_id_scheme() -> None:
    assert gpp.element_id("bus", 7) == 7
    assert gpp.element_id("load", 3) == 5_000_000_003
    assert list(gpp.element_id("line", [0, 2])) == [1_000_000_000, 1_000_000_002]
    with pytest.raises(ValueError, match="no gridflow id"):
        gpp.element_id("gen", 0)
    net, _ = fixture("kerber_landnetz")
    solution = gridflow.Grid.from_pandapower(net).solve()
    assert set(solution.nodes["node"]) == set(net["bus"].index)


def test_studies_run_on_a_converted_grid() -> None:
    net, _ = fixture("kerber_landnetz")
    grid = gridflow.Grid.from_pandapower(net)
    leaves = [int(b) for b in net["load"]["bus"][:2]]
    table = grid.hosting_capacity(nodes=leaves)
    assert list(table["node"]) == leaves and np.all(table["p_w"] > 0)


def test_a_batch_built_with_element_ids_equals_single_solves() -> None:
    net, _ = fixture("kerber_landnetz")
    loads = net["load"]
    scale = np.array([0.5, 1.0, 2.0])[:, None]
    p = scale * (loads["p_mw"].to_numpy() * 1e6)
    q = scale * (loads["q_mvar"].to_numpy() * 1e6)
    ids = gpp.element_id("load", loads.index)
    batch = gridflow.Grid.from_pandapower(net).solve_batch(
        {"loads": {"id": ids, "p_w": p, "q_var": q}}, symmetry="symmetric"
    )
    for k, factor in enumerate(scale[:, 0]):
        scaled = dict(
            net, load=loads.assign(p_mw=loads["p_mw"] * factor, q_mvar=loads["q_mvar"] * factor)
        )
        single = gridflow.Grid.from_pandapower(scaled).solve(symmetry="symmetric")
        assert list(batch.nodes["node"]) == list(single.nodes["node"])
        np.testing.assert_allclose(batch.nodes["u_pu"][k], single.nodes["u_pu"], rtol=0, atol=1e-9)


def test_a_shunt_without_rated_voltage_takes_its_bus_voltage() -> None:
    net, _ = fixture("meshed")
    gpp.runpp(net)
    given = net["res_shunt"].copy()
    net["shunt"]["vn_kv"] = float("nan")
    gpp.runpp(net)
    pd.testing.assert_frame_equal(net["res_shunt"], given, rtol=1e-12)


def test_a_converted_grid_keeps_the_short_circuit_power() -> None:
    net, _ = fixture("kerber_landnetz")
    sources = json.loads(gridflow.Grid.from_pandapower(net).to_json())["sources"]
    assert "sk_va" not in sources[0] or sources[0]["sk_va"] == 1e10  # gridflow's default
    net["ext_grid"] = net["ext_grid"].assign(s_sc_max_mva=100.0, rx_max=0.2)
    source = json.loads(gridflow.Grid.from_pandapower(net).to_json())["sources"][0]
    assert source["sk_va"] == 1e8 and source["rx_ratio"] == 0.2
