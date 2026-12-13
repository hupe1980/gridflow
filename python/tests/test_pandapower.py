"""pandapower networks against pandapower's own power flow and short circuits (fixtures from
oracle/pandapower_nets.py), refusals, options and the id scheme."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gridflow
import gridflow.pandapower as gpp

pd = pytest.importorskip("pandas")

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "pandapower"
NETS = sorted(p.stem for p in DATA.glob("*.json"))
OPTIONS = {name: json.loads((DATA / f"{name}.json").read_text())["options"] for name in NETS}


def fixture(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    doc = json.loads((DATA / f"{name}.json").read_text())
    doc.pop("options")
    net = {k: pd.DataFrame(**v) for k, v in doc.items() if not k.startswith("res_")}
    want = {k: pd.DataFrame(**v) for k, v in doc.items() if k.startswith("res_")}
    return net, want


def values(df: Any, column: str) -> np.ndarray:
    return np.asarray(pd.to_numeric(df[column], errors="coerce"), dtype=float)


@pytest.mark.parametrize("name", NETS)
def test_runpp_agrees_with_pandapower(name: str) -> None:
    net, want = fixture(name)
    gpp.runpp(net, **OPTIONS[name])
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
    net["svc"] = pd.DataFrame({"bus": [3], "set_vm_pu": [1.0], "in_service": [True]})
    net["load"].loc[0, "const_z_p_percent"] = 50.0
    net["switch"] = pd.DataFrame(
        {"bus": [2], "element": [3], "et": ["b"], "closed": [True], "z_ohm": [0.1]}
    )
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    assert err.value.kind == "invalid"
    found = {(p["element"], p["id"], p["rule"]) for p in err.value.problems}
    assert found == {
        ("svc", 0, "unsupported_element"),
        ("load", 0, "mixed_zip"),
        ("switch", 0, "switch_impedance"),
    }


def test_text_matters_only_in_columns_that_are_read() -> None:
    net, _ = fixture("kerber_landnetz")
    want = gridflow.Grid.from_pandapower(net).to_json()
    net["bus"]["step"] = "first"
    assert gridflow.Grid.from_pandapower(net).to_json() == want
    net["load"]["p_mw"] = net["load"]["p_mw"].astype(object)
    index = net["load"].index[1]
    net["load"].loc[index, "p_mw"] = "much"
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    found = [(p["element"], p["id"], p["field"], p["rule"]) for p in err.value.problems]
    assert found == [("load", index, "p_mw", "not_a_number")]


def test_the_no_load_current_counts_by_magnitude() -> None:
    for name, table in (("industrial", "trafo"), ("industrial", "trafo3w")):
        net, _ = fixture(name)
        net[table]["pfe_kw"] = 0.0
        want = gridflow.Grid.from_pandapower(net).to_json()
        net[table]["i0_percent"] *= -1.0
        assert gridflow.Grid.from_pandapower(net).to_json() == want


def test_machines_without_a_rating_still_load() -> None:
    net, _ = fixture("kerber_landnetz")
    net["sgen"] = pd.DataFrame(
        {
            "bus": [3],
            "p_mw": [0.01],
            "q_mvar": [0.0],
            "sn_mva": [0.0],
            "k": [1.1],
            "in_service": [True],
        }
    )
    gridflow.Grid.from_pandapower(net)


def test_out_of_service_unsupported_rows_are_accepted() -> None:
    net, _ = fixture("kerber_landnetz")
    net["svc"] = pd.DataFrame({"bus": [3], "in_service": [False]})
    net["gen"] = pd.DataFrame({"bus": [3], "p_mw": [0.01], "in_service": [False]})
    gridflow.Grid.from_pandapower(net)


def test_lines_keep_their_length() -> None:
    net, _ = fixture("cigre_lv")
    grid = gridflow.Grid.from_pandapower(net)
    lines = json.loads(grid.to_json())["lines"]
    assert [x["length_m"] for x in lines] == pytest.approx(
        (values(net["line"], "length_km") * 1e3).tolist()
    )
    assert np.nanmax(grid.distances()["distance_m"]) > 100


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
    trafo.loc[0, "vector_group"] = "Yzn6"
    trafo.loc[1, "tap_changer_type"] = "Magic"
    trafo.loc[2, "df"] = 0.9
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    found = {(p["id"], p["rule"]) for p in err.value.problems}
    assert found == {(0, "vector_group"), (1, "phase_shifter"), (2, "derating")}


def test_a_refused_run_leaves_no_stale_results() -> None:
    net, _ = fixture("kerber_landnetz")
    gpp.runpp(net)
    assert len(net["res_bus"]) == len(net["bus"])
    net["svc"] = pd.DataFrame({"bus": [3], "in_service": [True]})
    with pytest.raises(gridflow.Error):
        gpp.runpp(net)
    assert net["converged"] is False
    written = [t for t in net if str(t).startswith("res_")]
    assert len(written) == 17 and all(len(net[t]) == 0 for t in written)


def test_options() -> None:
    net, _ = fixture("meshed")
    with pytest.raises(ValueError, match="distributed"):
        gpp.runpp(net, distributed_slack=True)
    with pytest.raises(ValueError, match="enforce_p_lims"):
        gpp.runpp(net, enforce_p_lims=True)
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
        gpp.element_id("svc", 0)
    net, _ = fixture("kerber_landnetz")
    solution = gridflow.Grid.from_pandapower(net).solve()
    assert set(solution.nodes["node"]) == set(net["bus"].index)


def test_studies_run_on_a_converted_grid() -> None:
    net, _ = fixture("kerber_landnetz")
    grid = gridflow.Grid.from_pandapower(net)
    leaves = [int(b) for b in net["load"]["bus"][:2]]
    table = grid.hosting_capacity(nodes=leaves)
    assert list(table["node"]) == leaves and np.all(table["p_w"] > 0)


@pytest.mark.parametrize("name", ["kerber_landnetz", "phase_shifters"])
def test_a_batch_built_with_element_ids_equals_single_solves(name: str) -> None:
    net, _ = fixture(name)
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


SC = {p.stem: json.loads(p.read_text()) for p in sorted((DATA / "shortcircuit").glob("*.json"))}


def sc_fixture(name: str, run: int = 0) -> tuple[dict[str, Any], dict[str, Any], Any]:
    doc = SC[name]
    net = {k: pd.DataFrame(**v) for k, v in doc.items() if k != "runs"}
    case = doc["runs"][run]
    for table in case.get("without", ()):
        net[table]["in_service"] = False
    return net, case["options"], pd.DataFrame(**case["res_bus_sc"]).astype(float)


@pytest.mark.parametrize(
    ("name", "run"), [(n, k) for n, d in SC.items() for k in range(len(d["runs"]))]
)
def test_calc_sc_agrees_with_pandapower(name: str, run: int) -> None:
    net, options, want = sc_fixture(name, run)
    gpp.calc_sc(net, **options)
    got = net["res_bus_sc"]
    assert list(got.index) == list(want.index) and list(got.columns) == list(want.columns)
    assert np.array_equal(got.isna(), want.isna())
    if name != "industry" and options.get("case", "max") == "max":
        # The share of converters: pandapower adds that of a three-phase fault to a two-phase
        # one, where positive-sequence currents give sqrt(3)/2 of it, and adds several as
        # phasors of assumed angles, never above gridflow's sum of magnitudes.
        three = options["fault"] == "3ph"
        u = net["bus"]["vn_kv"]
        source = 1.1 * u / (math.sqrt(3) if three else 2) / np.hypot(want["rk_ohm"], want["xk_ohm"])
        theirs = (want["ikss_ka"] - source) * (1 if three else math.sqrt(3) / 2)
        ours = got["ikss_ka"] - source
        assert (ours >= theirs * (1 - 1e-9) - 1e-12).all()
        assert (ours <= theirs * (1.001 if name == "cigre_mv" else 1.1) + 1e-12).all()
        if name == "cigre_mv":
            np.testing.assert_allclose(ours, theirs, rtol=1e-6, atol=1e-9)
            peak = want["ip_ka"] - math.sqrt(2) * (want["ikss_ka"] - source) + math.sqrt(2) * ours
            np.testing.assert_allclose(got["ip_ka"], peak, rtol=1e-6)
        got, want = got[["rk_ohm", "xk_ohm"]], want[["rk_ohm", "xk_ohm"]]
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_calc_sc_writes_the_buses_asked_for() -> None:
    net, _, want = sc_fixture("industry")
    buses = [5, 2]
    gpp.calc_sc(net, bus=buses)
    got = net["res_bus_sc"]
    assert list(got.index) == buses
    assert list(got.columns) == ["ikss_ka", "skss_mw", "rk_ohm", "xk_ohm"]
    np.testing.assert_allclose(got["ikss_ka"], want.loc[buses, "ikss_ka"], rtol=1e-6)
    gpp.calc_sc(net, bus=2, topology="auto", check_connectivity=False, inverse_y=False)
    assert list(net["res_bus_sc"].index) == [2]


def test_calc_sc_refuses_what_it_does_not_model() -> None:
    net, _, _ = sc_fixture("industry")
    net["gen"] = net["gen"].assign(power_station_trafo=[0.0, np.nan, np.nan])
    net["gen"].loc[1, "xdss_pu"] = np.nan
    net["motor"].loc[0, "lrc_pu"] = 0.0
    net["sgen"].loc[0, "generator_type"] = "async_doubly_fed"
    net["trafo"] = net["trafo"].assign(power_station_unit=[False, True])
    net["ext_grid"].loc[0, "rx_max"] = np.nan
    net["ward"] = pd.DataFrame({"bus": [3], "pz_mw": [1.0], "in_service": [True]})
    with pytest.raises(gridflow.Error) as err:
        gpp.calc_sc(net)
    found = {(p["element"], p["id"], p["field"]) for p in err.value.problems}
    assert found == {
        ("gen", 0, "power_station_trafo"),
        ("gen", 1, "xdss_pu"),
        ("motor", 0, "lrc_pu"),
        ("sgen", 0, "generator_type"),
        ("trafo", 1, "power_station_unit"),
        ("ext_grid", 0, "rx_max"),
        ("ward", 0, None),
    }
    assert len(net["res_bus_sc"]) == 0

    net, _, _ = sc_fixture("cigre_mv")
    net["sgen"].loc[0, "k"] = np.nan
    net["line"].loc[4, "endtemp_degree"] = np.nan
    with pytest.raises(gridflow.Error, match="sgen 0: k"):
        gpp.calc_sc(net)
    with pytest.raises(gridflow.Error, match="endtemp_degree"):
        gpp.calc_sc(net, case="min")
    net, _, _ = sc_fixture("industry")
    net["ext_grid"]["in_service"] = False
    with pytest.raises(gridflow.Error, match="gen 0 feeds a part"):
        gpp.calc_sc(net)


@pytest.mark.parametrize(
    "options",
    [
        {"fault": "1ph"},
        {"case": "mean"},
        {"lv_tol_percent": 8},
        {"topology": "radial"},
        {"kappa_method": "B"},
        {"branch_results": True},
        {"return_all_currents": True},
        {"use_pre_fault_voltage": True},
        {"bus": [10**6]},
    ],
)
def test_calc_sc_options_are_refused_by_name(options: dict[str, Any]) -> None:
    net, _, _ = sc_fixture("cigre_mv")
    gpp.calc_sc(net)
    with pytest.raises(ValueError, match=next(iter(options)).split("_")[0]):
        gpp.calc_sc(net, **options)
    assert len(net["res_bus_sc"]) == 0
    with pytest.raises(TypeError, match="unknown option"):
        gpp.calc_sc(net, faults="3ph")


def test_a_converted_grid_keeps_the_short_circuit_data() -> None:
    net, _, _ = sc_fixture("industry")
    grid = gridflow.Grid.from_pandapower(net)
    model = json.loads(grid.to_json())
    units = {e["id"]: e for e in (*model["loads"], *model["generators"]) if e.get("short_circuit")}
    ids = [("gen", 0), ("gen", 1), ("motor", 0), ("motor", 1), ("sgen", 0)]
    assert set(units) == {gpp.element_id(t, i) for t, i in ids}
    assert units[gpp.element_id("gen", 0)]["short_circuit"]["type"] == "synchronous"
    assert units[gpp.element_id("sgen", 0)]["sn_va"] == pytest.approx(6e4)
    # Neither a power flow nor a grid without the data changes.
    bare = {k: v for k, v in net.items() if k != "motor"}
    bare["motor"] = net["motor"].drop(columns="lrc_pu")
    a, b = (
        grid.solve(symmetry="symmetric"),
        gridflow.Grid.from_pandapower(bare).solve(symmetry="symmetric"),
    )
    assert np.array_equal(a.nodes["u_pu"], b.nodes["u_pu"])


def timeseries_fixture() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    doc = json.loads((DATA / "timeseries" / "kerber_vorstadtnetz.json").read_text())
    profiles = {k: pd.DataFrame(**v) for k, v in doc.pop("profiles").items()}
    outputs = {k: pd.DataFrame(**v) for k, v in doc.pop("outputs").items()}
    net = {k: pd.DataFrame(**v) for k, v in doc.items()}
    return net, profiles, outputs


def test_timeseries_agrees_with_pandapower() -> None:
    net, profiles, want = timeseries_fixture()
    got = gpp.run_timeseries(net, profiles, outputs=list(want))
    assert got["converged"].all()
    flow = np.nanmax(np.abs(want["res_ext_grid.p_mw"].to_numpy()))
    current = np.nanmax(want["res_line.i_ka"].to_numpy())
    for name, expected in want.items():
        frame = got[name]
        assert list(frame.index) == list(expected.index), name
        assert list(frame.columns) == list(expected.columns), name
        a, b = frame.to_numpy(dtype=float), expected.to_numpy(dtype=float)
        column = name.split(".")[1]
        if column.startswith("vm"):
            tol = 1e-9
        elif column.startswith("va"):
            tol = 1e-7
        elif column.endswith(("_mw", "_mvar")):
            tol = 1e-8 * flow
        elif column.endswith("_ka"):
            tol = 1e-8 * current
        else:
            tol = 1e-6
        assert np.nanmax(np.abs(a - b)) <= tol, name


def test_timeseries_defaults_and_leaves_the_network_unchanged() -> None:
    net, profiles, _ = timeseries_fixture()
    gpp.runpp(net)
    before = {k: net[k].copy() for k in ("load", "sgen", "ext_grid", "res_bus")}
    got = gpp.run_timeseries(net, {**profiles, "gen.p_mw": pd.DataFrame(index=range(48))})
    assert set(got) == {*gpp._DEFAULT_OUTPUTS, "converged"}
    for k, frame in before.items():
        pd.testing.assert_frame_equal(net[k], frame)


def test_timeseries_refuses_bad_profiles_and_outputs() -> None:
    net, profiles, _ = timeseries_fixture()
    load = profiles["load.p_mw"]
    bad: list[tuple[dict[Any, Any], str]] = [
        ({("svc", "set_vm_pu"): load}, "no profile for svc.set_vm_pu"),
        ({"load.p_mw": load.rename(columns={load.columns[0]: 9999})}, "no index 9999"),
        ({"sgen.p_mw": profiles["sgen.p_mw"].where(profiles["sgen.p_mw"] < 0.01)}, "not finite"),
        ({"load.p_mw": load, "sgen.p_mw": profiles["sgen.p_mw"].iloc[:10]}, "other steps"),
        ({}, "no steps"),
    ]
    for given, message in bad:
        with pytest.raises(ValueError, match=message):
            gpp.run_timeseries(net, given)
    with pytest.raises(ValueError, match=r"unknown output 'res_bus\.vm'"):
        gpp.run_timeseries(net, profiles, outputs=["res_bus.vm"])


def test_timeseries_divergence_raises_or_is_flagged() -> None:
    net, _ = fixture("kerber_landnetz")
    p = pd.DataFrame(np.tile(net["load"]["p_mw"].to_numpy(), (4, 1)), columns=net["load"].index)
    p.iloc[2] *= 1e4
    p.index = pd.Index([10, 11, 12, 13])
    with pytest.raises(gridflow.Error, match="step 12"):
        gpp.run_timeseries(net, {"load.p_mw": p})
    got = gpp.run_timeseries(net, {"load.p_mw": p}, continue_on_divergence=True)
    assert list(got["converged"]) == [True, True, False, True]
    vm = got["res_bus.vm_pu"]
    assert vm.loc[12].isna().all() and not vm.loc[[10, 11, 13]].isna().any().any()


def test_timeseries_steps_across_chunks_equal_single_runs() -> None:
    net, _ = fixture("kerber_landnetz")
    steps = 2100
    scale = np.linspace(0.2, 1.5, steps)[:, None]
    p = pd.DataFrame(scale * net["load"]["p_mw"].to_numpy(), columns=net["load"].index)
    got = gpp.run_timeseries(net, {"load.p_mw": p}, outputs="res_bus.vm_pu")
    assert set(got) == {"res_bus.vm_pu", "converged"}
    for k in (0, 2047, 2048, steps - 1):
        single = {t: df.copy() for t, df in net.items()}
        single["load"]["p_mw"] = p.iloc[k].to_numpy()
        gpp.runpp(single)
        np.testing.assert_allclose(
            got["res_bus.vm_pu"].loc[k].to_numpy(), single["res_bus"]["vm_pu"], atol=1e-12
        )


def test_tap_applies_only_with_a_tap_changer_type() -> None:
    def vm(tap_pos: float, kind: Any, column: bool = True) -> np.ndarray:
        net, _ = fixture("kerber_landnetz")
        trafo = net["trafo"]
        trafo[["tap_side", "tap_neutral", "tap_min", "tap_max"]] = ["hv", 0, -5, 5]
        trafo["tap_step_percent"] = 2.5
        trafo["tap_pos"] = tap_pos
        trafo["tap_changer_type"] = pd.Series([kind] * len(trafo), index=trafo.index, dtype=object)
        if not column:
            net["trafo"] = trafo.drop(columns="tap_changer_type")
        gpp.runpp(net)
        return np.asarray(net["res_bus"]["vm_pu"])

    neutral = vm(0.0, "Ratio")
    for blank in (None, math.nan, ""):
        np.testing.assert_array_equal(vm(-2.0, blank), neutral)
    tapped = vm(-2.0, "Ratio")
    assert np.nanmax(np.abs(tapped - neutral)) > 1e-3
    np.testing.assert_allclose(vm(-2.0, "Symmetrical"), tapped, atol=1e-12)
    np.testing.assert_array_equal(vm(-2.0, None, column=False), tapped)


def test_refusals_are_grouped_by_table_and_rule() -> None:
    net, _ = fixture("kerber_landnetz")
    net["svc"] = pd.DataFrame({"bus": [3, 4, 5], "in_service": [True] * 3})
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    assert len(err.value.problems) == 3
    assert "svc 0 cannot be represented in gridflow (and 2 more svc rows)" in str(err.value)


def refused(net: dict[str, Any]) -> set[tuple[str, int, str]]:
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    assert all(p["message"] and p["fix"] for p in err.value.problems)
    return {(p["element"], p["id"], p["rule"]) for p in err.value.problems}


def test_rows_that_cannot_be_represented_are_refused() -> None:
    net, _ = fixture("industrial")
    three, z, motor, ward = (net[t] for t in ("trafo3w", "impedance", "motor", "ward"))
    for table in (three, z, motor, ward):
        table["in_service"] = True
    three.loc[0, "loss_side"] = "star"
    three.loc[1, "shift_lv_degree"] = 0.0  # YN0yn0d5
    three.loc[2, "vector_group"] = "Dyn5zn11"
    three.loc[3, "vkr_hv_percent"] = 5.0
    three.loc[4, "vk_mv_percent"] = float("nan")
    z.loc[0, "rtf_pu"] = 0.02
    z.loc[1, "to_bus"] = net["bus"].index[0]
    z.loc[2, "bt_pu"] = 0.5
    motor.loc[0, "cos_phi"] = 0.0
    motor.loc[1, "efficiency_percent"] = float("nan")
    ward.loc[0, "pz_mw"] = float("nan")
    net["xward"] = pd.DataFrame({"bus": [3], "in_service": [True]}, index=[6])
    assert refused(net) == {
        ("trafo3w", 0, "loss_side"),
        ("trafo3w", 1, "vector_group"),
        ("trafo3w", 2, "vector_group"),
        ("trafo3w", 3, "negative_resistance"),
        ("trafo3w", 4, "not_finite"),
        ("impedance", 0, "impedance"),
        ("impedance", 1, "impedance"),
        ("impedance", 2, "impedance"),
        ("motor", 0, "motor"),
        ("motor", 1, "not_finite"),
        ("ward", 0, "not_finite"),
        ("xward", 6, "not_finite"),
    }
    for table in (three, z, motor, ward, net["xward"]):
        table["in_service"] = False
    gridflow.Grid.from_pandapower(net)


@pytest.mark.parametrize(
    ("group", "shift", "ok"),
    [
        ("Dyn", 150.0, True),
        ("Yzn5", 150.0, True),
        ("YNzn", 330.0, True),
        ("Dzn0", 0.0, True),
        ("ZNd4", 120.0, True),
        ("Dyn", 0.0, False),
        ("Dyn", 10.0, True),
        ("YNyn0", 17.0, True),
        ("Dyn5", 163.5, True),
        ("nan", 17.0, True),
        ("Dyn5", 330.0, False),
        ("Yzn6", 180.0, False),
        ("Zzn0", 0.0, False),
        ("Iii0", 0.0, False),
    ],
)
def test_vector_groups(group: str, shift: float, ok: bool) -> None:
    net, _ = fixture("kerber_landnetz")
    net["trafo"]["vector_group"] = group
    net["trafo"]["shift_degree"] = shift
    if not ok:
        assert refused(net) == {("trafo", 0, "vector_group")}
        return
    gpp.runpp(net)
    angle = net["res_trafo"]["va_hv_degree"] - net["res_trafo"]["va_lv_degree"]
    assert abs((float(angle.iloc[0]) - shift + 180) % 360 - 180) < 5


def test_a_blank_shift_is_that_of_the_clock_number() -> None:
    net, want = fixture("kerber_landnetz")
    net["trafo"]["vector_group"], net["trafo"]["shift_degree"] = "Dyn5", np.nan
    gpp.runpp(net)
    assert np.allclose(net["res_bus"]["va_degree"], want["res_bus"]["va_degree"], atol=1e-6)
    net["trafo"]["vector_group"] = None
    assert refused(net) == {("trafo", 0, "not_finite")}
    net, _ = fixture("phase_shifters")
    net["trafo3w"].loc[0, "shift_lv_degree"] = np.nan  # no vector group
    net["trafo3w"].loc[4, "shift_lv_degree"] = np.nan  # YN0yn0d5
    assert refused(net) == {("trafo3w", 0, "not_finite")}


def test_load_types_are_descriptions_unless_delta() -> None:
    net, want = fixture("kerber_landnetz")
    net["load"]["type"] = "MV Load"
    gpp.runpp(net)
    assert np.allclose(net["res_bus"]["vm_pu"], want["res_bus"]["vm_pu"], atol=1e-9)


def test_new_tables_in_a_timeseries() -> None:
    net, want = fixture("industrial")
    load = net["load"]
    frame = pd.DataFrame(np.outer([1.0, 0.5], load["p_mw"]), columns=load.index)
    default = gpp.run_timeseries(net, {("load", "p_mw"): frame})
    assert "res_trafo3w.loading_percent" in default
    names = ["res_trafo3w.p_hv_mw", "res_impedance.i_to_ka", "res_ward.p_mw", "res_motor.q_mvar"]
    out = gpp.run_timeseries(net, {("load", "p_mw"): frame}, outputs=names)
    for name in names:
        table, column = name.split(".")
        got, expected = out[name].iloc[0].to_numpy(), values(want[table], column)
        assert np.allclose(got, expected, atol=1e-6), name


def test_a_converted_three_winding_transformer_solves_unbalanced() -> None:
    net, _ = fixture("industrial")
    net["line"]["r0_ohm_per_km"], net["line"]["x0_ohm_per_km"] = 0.3, 1.2
    net["line"]["c0_nf_per_km"] = 5.0
    for n in ("rft0_pu", "xft0_pu", "rtf0_pu", "xtf0_pu"):
        net["impedance"][n] = 0.1
    net["load"] = net["load"][net["load"]["bus"].isin([3, 4])]
    net["trafo"]["in_service"] = net["motor"]["in_service"] = net["ward"]["in_service"] = False
    grid = gridflow.Grid.from_pandapower(net)
    both = [grid.solve(symmetry=s, tolerance=1e-9).nodes for s in ("symmetric", "asymmetric")]
    phase_a = np.asarray(both[1]["terminal"]) == "a"
    keep = np.asarray(both[0]["node"]) < 10**9
    a = np.abs(np.asarray(both[0]["voltage"]))[keep]
    b = np.abs(np.asarray(both[1]["voltage"]))[phase_a][
        np.asarray(both[1]["node"])[phase_a] < 10**9
    ]
    assert np.allclose(a, b, rtol=1e-7)


def test_unknown_buses_are_refused() -> None:
    for table, columns in (
        ("trafo3w", ["hv_bus"]),
        ("impedance", ["from_bus", "to_bus"]),
        ("ward", ["bus"]),
        ("motor", ["bus"]),
    ):
        net, _ = fixture("industrial")
        net[table].loc[0, columns] = 99
        with pytest.raises(gridflow.Error, match=r"unknown_node|not in the bus table"):
            gridflow.Grid.from_pandapower(net)


def test_limits_bind_only_when_enforced() -> None:
    net, _ = fixture("transmission_limited")
    gpp.runpp(net)
    q, high = values(net["res_gen"], "q_mvar"), values(net["gen"], "max_q_mvar")
    assert np.any(q > high + 1)
    gpp.runpp(net, enforce_q_lims=True)
    q, low = values(net["res_gen"], "q_mvar"), values(net["gen"], "min_q_mvar")
    assert not np.any(q > high + 1e-6) and not np.any(q < low - 1e-6)
    free = gridflow.Grid.from_pandapower(net).to_json()
    kept = gridflow.Grid.from_pandapower(net, enforce_q_lims=True).to_json()
    assert "q_max_var" in kept and "q_max_var" not in free


def test_static_generators_are_clipped_with_the_limits() -> None:
    net, _ = fixture("transmission")
    net["sgen"] = pd.DataFrame(
        {"bus": [1], "p_mw": [1.0], "q_mvar": [5.0], "scaling": [0.5], "in_service": [True]}
    ).assign(min_q_mvar=-1.0, max_q_mvar=2.0)
    gpp.runpp(net)
    assert net["res_sgen"].loc[0, "q_mvar"] == pytest.approx(2.5)
    gpp.runpp(net, enforce_q_lims=True)
    assert net["res_sgen"].loc[0, "q_mvar"] == pytest.approx(1.0)


def test_contradictory_generators_are_refused() -> None:
    net, _ = fixture("transmission")
    net["gen"].loc[2, "vm_pu"] = 1.02  # beside generator 1
    net["gen"].loc[5, "vm_pu"] = 1.02  # behind a closed switch to generator 4
    net["gen"].loc[6, "vm_pu"] = 1.0  # at the external grid
    net["gen"]["reactive_capability_curve"] = [True] + [False] * (len(net["gen"]) - 1)
    with pytest.raises(gridflow.Error) as err:
        gpp.runpp(net, enforce_q_lims=True)
    found = {(p["element"], p["id"], p["rule"]) for p in err.value.problems}
    conflicts = {("gen", i, "conflicting_set_points") for i in (2, 5, 6)}
    assert found == conflicts | {("gen", 0, "capability_curve")}


@pytest.mark.parametrize("limits", [False, True])
def test_generator_profiles_equal_single_runs(limits: bool) -> None:
    net, _ = fixture("transmission_limited" if limits else "transmission")
    steps = 12
    t = np.arange(steps)
    frames = {
        ("gen", "p_mw"): pd.DataFrame({0: 80.0 + 5 * t, 4: 1.0 * t, 7: 1.0 * t}),
        # Generators 1 to 3 share a bus; 7 is the slack generator of an island.
        ("gen", "vm_pu"): pd.DataFrame(
            {
                i: w * np.sin(t) + 1.01
                for i, w in ((0, 0.02), (1, 0.01), (2, 0.01), (3, 0.01), (7, 0.03))
            }
        ),
    }
    names = ["res_bus.vm_pu", "res_gen.q_mvar", "res_gen.p_mw", "res_ext_grid.q_mvar"]
    names += ["res_dcline.q_to_mvar", "res_xward.q_mvar"]
    net["dcline"].loc[:, ["vm_from_pu", "vm_to_pu"]] = [[1.015, 1.01], [1.0, 1.01], [1.1, 1.1]]
    net["dcline"].loc[1, "in_service"] = False  # its end holds the bus of generator 0
    got = gpp.run_timeseries(net, frames, outputs=names, enforce_q_lims=limits)
    assert got["converged"].all()
    for k in range(steps):
        single = {name: df.copy() for name, df in net.items()}
        for (table, column), frame in frames.items():
            single[table].loc[frame.columns, column] = frame.iloc[k].to_numpy()
        gpp.runpp(single, enforce_q_lims=limits)
        for name in names:
            table, column = name.split(".")
            np.testing.assert_allclose(
                got[name].loc[k].to_numpy(dtype=float), values(single[table], column), atol=1e-6
            )


def test_set_points_at_a_reference_take_no_profile() -> None:
    net, _ = fixture("transmission")
    for table, index in (("gen", 6), ("ext_grid", 0)):
        with pytest.raises(ValueError, match=f"{table} {index} shares its bus"):
            gpp.run_timeseries(net, {f"{table}.vm_pu": pd.DataFrame({index: [1.0, 1.01]})})


def test_a_transformer_on_a_common_base_keeps_its_impedance_and_loading() -> None:
    net, _ = fixture("transmission")
    gpp.runpp(net)
    want = {t: net[t].copy() for t in ("res_bus", "res_trafo")}
    for column in ("sn_mva", "vk_percent", "vkr_percent"):
        net["trafo"][column] *= 100.0
    net["trafo"]["i0_percent"] /= 100.0
    gpp.runpp(net)
    np.testing.assert_allclose(net["res_bus"]["vm_pu"], want["res_bus"]["vm_pu"], atol=1e-9)
    np.testing.assert_allclose(
        net["res_trafo"]["loading_percent"] * 100, want["res_trafo"]["loading_percent"], rtol=1e-7
    )


# Networks over time: batteries and tap controllers.


def storage_net(**columns: Any) -> dict[str, Any]:
    net, _ = fixture("kerber_landnetz")
    row: dict[str, Any] = {
        "bus": net["load"]["bus"].iloc[3],
        "p_mw": 0.0,
        "q_mvar": 0.0,
        "scaling": 1.0,
        "sn_mva": math.nan,
        "soc_percent": math.nan,
        "min_e_mwh": 0.0,
        "max_e_mwh": 0.02,
        "in_service": True,
    }
    net["storage"] = pd.DataFrame([row | columns])
    return net


def battery(net: dict[str, Any]) -> dict[str, Any]:
    doc = json.loads(gridflow.Grid.from_pandapower(net).to_json())
    (found,) = (g for g in doc["generators"] if g["id"] == gpp.element_id("storage", 0))
    return dict(found)


def test_storage_becomes_a_battery() -> None:
    net = storage_net(
        p_mw=0.004, q_mvar=0.001, scaling=0.5, soc_percent=40.0, min_e_mwh=0.002, max_p_mw=0.006
    )
    net["storage"]["min_p_mw"] = -0.008
    found = battery(net)
    assert found["p_w"] == pytest.approx(-2000.0)
    assert found["q_var"] == pytest.approx(-500.0)
    store = found["storage"]
    assert store["energy_wh"] == pytest.approx(20e3)
    assert (store["soc"], store["soc_min"]) == pytest.approx((0.4, 0.1))
    assert (store["charge_max_w"], store["discharge_max_w"]) == pytest.approx((6000.0, 8000.0))

    sim = gridflow.Grid.from_pandapower(net).simulation()
    ids = gpp.element_id("storage", net["storage"].index)
    step = sim.step(900.0, {"generators": {"id": ids, "p_w": [-8000.0]}})
    assert step.batteries["power_w"][0] == pytest.approx(-6000.0)  # the limit
    assert sim.soc(int(ids[0])) == pytest.approx(0.4 + 6000.0 * 0.25 * 0.95 / 20e3, abs=1e-9)


@pytest.mark.parametrize("percent", range(101))
def test_storage_at_its_lowest_energy_is_accepted(percent: int) -> None:
    net = storage_net(max_e_mwh=0.01, min_e_mwh=min(percent, 99) / 1e4, soc_percent=percent)
    assert battery(net)["storage"]["soc"] == pytest.approx(percent / 100)


def test_storage_limits_fall_back_to_the_rated_power() -> None:
    store = battery(storage_net(sn_mva=0.005, max_p_mw=-0.001))["storage"]
    assert (store["charge_max_w"], store["discharge_max_w"]) == (0.0, 5000.0)
    assert store["soc"] == 0.5
    assert "charge_max_w" not in battery(storage_net())["storage"]


def test_storage_without_energy_is_a_generator() -> None:
    for columns in ({"max_e_mwh": 0.0}, {"max_e_mwh": math.nan}):
        assert "storage" not in battery(storage_net(**columns))
    assert "storage" not in battery(storage_net(soc_percent=400.0, in_service=False))


def test_storage_out_of_range_is_refused() -> None:
    net = storage_net(soc_percent=120.0)
    rows = [net["storage"].iloc[0].to_dict() for _ in range(3)]
    rows[1] |= {"soc_percent": 50.0, "min_e_mwh": 0.03}
    rows[2] |= {"soc_percent": math.nan, "min_e_mwh": 0.015}
    net["storage"] = pd.DataFrame(rows)
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net)
    found = {(p["element"], p["id"], p["field"], p["rule"]) for p in err.value.problems}
    assert found == {
        ("storage", 0, "soc_percent", "out_of_range"),
        ("storage", 1, "min_e_mwh", "out_of_range"),
        ("storage", 2, "soc_percent", "not_finite"),
    }
    gpp.runpp(net)  # a power flow does not need the energy
    assert net["res_storage"]["p_mw"].tolist() == [0.0, 0.0, 0.0]


def controller(kind: str = "DiscreteTapControl", base: type = object, **given: Any) -> Any:
    """What pandapower's controller table holds, without pandapower."""
    attributes = {"element": "trafo", "side": "lv", "vm_lower_pu": 0.99, "vm_upper_pu": 1.02}
    return type(kind, (base,), attributes | given)()


def with_controllers(net: dict[str, Any], *controllers: Any) -> dict[str, Any]:
    net["controller"] = pd.DataFrame(
        {"object": list(controllers), "in_service": [True] * len(controllers)}
    )
    return net


def cascade() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    doc = json.loads((DATA / "tap_control" / "cascade.json").read_text())
    cases, given = doc.pop("cases"), doc.pop("controllers")
    net = {k: pd.DataFrame(**v) for k, v in doc.items()}
    return with_controllers(net, *(controller(**c) for c in given)), cases


def test_tap_controllers_agree_with_pandapowers_control_loop() -> None:
    net, cases = cascade()
    grid = gridflow.Grid.from_pandapower(net, tap_control=True)
    p = np.array([c["p_mw"] for c in cases]) * 1e6
    batch = grid.solve_batch(
        {
            "loads": {"id": gpp.element_id("load", net["load"].index), "p_w": p, "q_var": 0.3 * p},
            "sources": {
                "id": gpp.element_id("ext_grid", net["ext_grid"].index),
                "u_ref_pu": np.array([[c["vm_pu"]] for c in cases]),
            },
        }
    )
    assert batch.ok.all()
    regulators = batch.regulators
    order = [list(regulators["id"]).index(gpp.element_id("tap_control", i)) for i in range(3)]
    want = np.array([c["tap_pos"] for c in cases])
    assert min(len(set(column)) for column in want.T) > 3
    assert np.array_equal(regulators["tap"][:, order], want)
    vm = np.abs(batch.nodes["voltage"]) / batch.nodes["base"]
    assert np.abs(vm - np.array([c["bus_vm_pu"] for c in cases])).max() < 1e-6


def test_tap_controllers_act_on_request_only() -> None:
    net, cases = cascade()
    net["ext_grid"]["vm_pu"] = cases[0]["vm_pu"]
    assert gridflow.Grid.from_pandapower(net).solve().regulators.rows == 0
    gpp.runpp(net, run_control=False)
    with pytest.raises(ValueError, match="tap_control=True"):
        gpp.runpp(net, run_control=True)


def test_only_ratio_taps_are_regulated() -> None:
    """A regulator takes the voltage to move with the winding's ratio."""
    net, _ = cascade()
    net["trafo"].loc[0, "tap_step_degree"] = 90.0
    net["trafo"]["tap_dependency_table"] = [False, True, False]
    net["trafo"]["id_characteristic_table"] = [None, 0, None]
    row = {"id_characteristic": 0, "step": 0, "voltage_ratio": 1.0, "angle_deg": 0.0}
    net["trafo_characteristic_table"] = pd.DataFrame([{**row, "vk_percent": 4, "vkr_percent": 1}])
    gridflow.Grid.from_pandapower(net)
    net["trafo"].loc[0, "tap_pos"] = 1
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net, tap_control=True)
    assert {(p["element"], p["rule"]) for p in err.value.problems} == {
        ("controller", "phase_shifter")
    }
    assert len(err.value.problems) == 2
    net, _ = cascade()
    net["trafo"]["tap_changer_type"] = "Ideal"
    net["trafo"]["tap_step_percent"], net["trafo"]["tap_step_degree"] = 0.0, 1.0
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net, tap_control=True)
    assert {p["rule"] for p in err.value.problems} == {"phase_shifter"}


def test_controllers_of_pandapower_2_are_read() -> None:
    net, _ = cascade()
    old = type("DiscreteTapControl", (), {"tid": 0, "trafotable": "trafo", "side": "lv"})()
    old.vm_lower_pu, old.vm_upper_pu = 1.0, 1.025
    grid = gridflow.Grid.from_pandapower(with_controllers(net, old), tap_control=True)
    (regulator,) = json.loads(grid.to_json())["regulators"]
    assert (regulator["u_set_v"], regulator["u_band_v"]) == pytest.approx((20250.0, 500.0))


def test_tap_controllers_without_effect_are_left_out() -> None:
    net, _ = cascade()
    net["trafo"].loc[1, "in_service"] = False
    net = with_controllers(
        net,
        controller(element_index=np.array([1, 2])),
        controller(element_index=0, side="hv"),  # an external grid holds that bus
        controller(element_index=7),
        controller("ConstControl", element_index=0),
        controller(element="trafo3w", element_index=0),  # there is none
        controller("ContinuousTapControl", type("TrafoController", (), {}), element_index=0),
    )
    net["controller"].loc[5, "in_service"] = False
    grid = gridflow.Grid.from_pandapower(net, tap_control=True)
    assert [r["id"] for r in json.loads(grid.to_json())["regulators"]] == [
        gpp.element_id("tap_control", 2)
    ]


def test_tap_controllers_that_cannot_be_represented_are_refused() -> None:
    net, _ = cascade()
    net["trafo"].loc[2, "tap_changer_type"] = None
    net["trafo3w"] = pd.DataFrame({"in_service": [True]})
    base = type("TrafoController", (), {})
    net = with_controllers(
        net,
        controller("ContinuousTapControl", base, element_index=0),
        controller("VmSetTapControl", element_index=0),
        controller(element="trafo3w", element_index=0),
        controller(element_index=0),
        controller(element=None, element_index=None, trafotable="trafo", tid=0),
        controller(element_index=2),
        controller(element_index=1, vm_lower_pu=1.02, vm_upper_pu=1.0),
    )
    with pytest.raises(gridflow.Error) as err:
        gridflow.Grid.from_pandapower(net, tap_control=True)
    assert {(p["element"], p["id"], p["rule"]) for p in err.value.problems} == {
        ("trafo3w", 0, "not_finite"),  # the bare row itself
        ("controller", 0, "unsupported_element"),
        ("controller", 1, "unsupported_element"),
        ("controller", 2, "unsupported_element"),
        ("controller", 4, "conflicting_controllers"),
        ("controller", 5, "no_tap_changer"),
        ("controller", 6, "out_of_range"),
    }


def test_the_guides_simulation_runs() -> None:
    net, _ = cascade()
    net["storage"] = storage_net(p_mw=0.01, soc_percent=20.0, max_e_mwh=0.1, max_p_mw=0.01)[
        "storage"
    ]
    net["storage"]["bus"] = 3
    net["trafo"]["pfe_kw"] = 1.0  # thermal data needs the no-load losses
    page = Path(__file__).resolve().parents[2] / "site/content/docs/pandapower.md"
    section = page.read_text(encoding="utf-8").split("## Over time", 1)[1].split("\n## ", 1)[0]
    scope: dict[str, Any] = {"gridflow": gridflow, "gpp": gpp, "net": AsAttributes(net)}
    for block in section.split("```python\n")[1:]:
        exec(block.split("```", 1)[0], scope)
    assert scope["step"].batteries["soc"][0] == pytest.approx(0.2 + 0.01 * 0.25 * 0.95 / 0.1)
    doc = json.loads(scope["grid"].to_json())
    assert {r["delay_s"] for r in doc["regulators"]} == {60}
    assert scope["grid"].simulation().step(60).temperatures.rows == 3


class AsAttributes(dict[str, Any]):
    """Tables as attributes, as a pandapower network has them."""

    __getattr__ = dict.__getitem__


def test_tap_data_without_a_counterpart_is_refused() -> None:
    """Every tap gridflow would compute differently, by table, index and rule."""
    net, _ = fixture("phase_shifters")
    trafo, three = net["trafo"], net["trafo3w"]
    trafo.loc[4, "tap_step_percent"] = 1.0  # ideal by degrees and by percent
    trafo.loc[6, "tap_pos"] = 5  # no such row
    trafo.loc[7, "id_characteristic_table"] = None
    trafo["tap2_pos"], trafo["tap2_neutral"] = 0.0, 0.0
    trafo["tap2_side"], trafo["tap2_changer_type"] = "hv", "Ratio"
    trafo.loc[1, "tap2_pos"] = 2.0
    three.loc[4, "tap_pos"] = 7
    blank = dict.fromkeys(net["trafo_characteristic_table"].columns)  # used by no transformer
    net["trafo_characteristic_table"] = pd.concat(
        [net["trafo_characteristic_table"].astype(object), pd.DataFrame([blank], dtype=object)]
    )
    assert refused(net) == {
        ("trafo", 1, "second_tap"),
        ("trafo", 4, "phase_shifter"),
        ("trafo", 6, "tap_table"),
        ("trafo", 7, "tap_table"),
        ("trafo3w", 4, "tap_table"),
    }
    net, _ = fixture("kerber_landnetz")
    net["trafo"] = net["trafo"].drop(columns=["tap_dependency_table"], errors="ignore")
    net["trafo"]["tap_dependent_impedance"] = True
    assert refused(net) == {("trafo", 0, "tap_table")}


def test_the_loading_of_a_transformer_refers_to_its_own_rating() -> None:
    net, want = fixture("phase_shifters")
    # Its tap table replaces this value, so nothing else changes.
    net["trafo"].loc[6, "vk_percent"] = 100.0
    gpp.runpp(net, **OPTIONS["phase_shifters"])
    got, expected = (values(x["res_trafo"], "loading_percent") for x in (net, want))
    assert got == pytest.approx(expected, abs=1e-6)


def test_distances_pass_through_three_winding_transformers() -> None:
    net, _ = fixture("industrial")
    grid = gridflow.Grid.from_pandapower(net)
    distances = grid.distances()
    reach = dict(zip(distances["node"].tolist(), distances["distance_m"].tolist(), strict=True))
    model = json.loads(grid.to_json())
    assert any(x["id"] // gpp.OFFSETS["trafo3w_line"] == 1 for x in model["lines"])
    closed = [t for t in model["transformers"] if t["from_status"] and t["to_status"]]
    assert all(reach[t["from"]] == reach[t["to"]] or math.isnan(reach[t["from"]]) for t in closed)
    assert not any(math.isnan(reach[b]) for b in (3, 4, 5))


def test_phase_shifters_of_pandapower_2() -> None:
    """Without tap changer types the flag ``tap_phase_shifter`` makes an ideal phase shifter."""
    net, want = fixture("kerber_landnetz")
    net["trafo"] = net["trafo"].drop(columns=["tap_changer_type", "vector_group"], errors="ignore")
    net["trafo"] = net["trafo"].assign(
        tap_side="lv", tap_pos=3, tap_neutral=0, tap_step_percent=0.0, tap_step_degree=2.0
    )
    net["trafo"]["tap_phase_shifter"] = True
    gpp.runpp(net)
    turned = values(net["res_bus"], "va_degree") - values(want["res_bus"], "va_degree")
    low = values(net["bus"], "vn_kv") < 1
    assert np.allclose(turned[low], 6.0) and np.allclose(turned[~low], 0.0)


def test_angles_cannot_be_left_out() -> None:
    net, _ = fixture("kerber_landnetz")
    gpp.runpp(net, calculate_voltage_angles=True)
    for value in (False, "auto"):
        with pytest.raises(ValueError, match="phase shifts"):
            gpp.runpp(net, calculate_voltage_angles=value)


def test_names_of_a_network_in_memory() -> None:
    net, _ = fixture("industrial")
    for name, df in net.items():
        if hasattr(df, "columns"):
            df["name"] = [f"{name} {i}" for i in df.index]
    grid = gridflow.Grid.from_pandapower(net)
    assert grid.names[gpp.element_id("trafo3w", 0)] == "trafo3w 0"
    assert grid.id("bus", "bus 3") == 3
    assert all(name == f"{t} {i}" for t, i, name, _ in grid._native.names())
