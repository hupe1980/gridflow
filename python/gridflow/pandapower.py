"""pandapower networks: load one as a :class:`gridflow.Grid`, or run gridflow's power flow,
a time series or the short-circuit calculation in place of pandapower's and read pandapower's
result tables.

    >>> import gridflow, gridflow.pandapower as gpp  # doctest: +SKIP
    >>> grid = gridflow.Grid.from_pandapower(net)  # doctest: +SKIP
    >>> gpp.runpp(net); net.res_bus.vm_pu.min()  # doctest: +SKIP
    >>> gpp.run_timeseries(net, profiles)["res_bus.vm_pu"]  # doctest: +SKIP
    >>> gpp.calc_sc(net, ip=True); net.res_bus_sc.ikss_ka.max()  # doctest: +SKIP

The network's tables are read as data: pandapower itself is not imported, so any mapping of
table names to pandas DataFrames will do. Element models follow pandapower's documentation
(Thurner et al. 2018, IEEE Trans. Power Systems 33(6), 6510-6521). Node ids are bus indices;
every other element's id is ``OFFSETS[table] + index`` (:func:`element_id`). Every element
or value gridflow cannot represent is refused, all at once, in one :class:`gridflow.Error`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from . import Error, Grid, Solution, _native

if TYPE_CHECKING:
    import pandas

__all__ = ["OFFSETS", "calc_sc", "check", "element_id", "from_net", "run_timeseries", "runpp"]

_STRIDE = 10**9
OFFSETS: Mapping[str, int] = dict(_native.pandapower_offsets())
"""The id offset per pandapower table: an element's gridflow id is offset + index."""

# How closely a held bus voltage meets its set point: ten times tighter than the solve.
_HOLD_PU = 1e-11


def element_id(table: str, index: Any) -> Any:
    """The gridflow id of the element at ``index`` (an int or an array) of a pandapower table."""
    if table not in OFFSETS:
        raise ValueError(f"no gridflow id for table {table!r}; known: {', '.join(OFFSETS)}")
    if isinstance(index, (int, np.integer)):
        return OFFSETS[table] + int(index)
    return OFFSETS[table] + np.asarray(index, dtype=np.int64)


# Controllers besides DiscreteTapControl that act on transformers.
_TAP_CONTROL = {"TrafoController", "VmSetTapControl", "TapDependentImpedance"}


def _numbers(column: pandas.Series) -> bytes | None:
    """A column as 64-bit floats, blanks as NaN; `None` if it holds anything else."""
    try:
        values = column.to_numpy(dtype=float, na_value=math.nan)
    except (TypeError, ValueError):
        return None
    return np.asarray(values, dtype="<f8").tobytes()


def _index(df: pandas.DataFrame) -> bytes:
    """The index as 64-bit floats; NaN where it is no number."""
    raw: Any = df.index.to_numpy()
    if not np.issubdtype(raw.dtype, np.number):
        raw = [x if isinstance(x, (int, float, np.number)) else math.nan for x in raw]
    return np.asarray(raw, dtype="<f8").tobytes()


def _tables(net: Mapping[str, Any]) -> list[Any]:
    """The columns the conversion reads, of every table with rows."""
    tables = []
    for name in _native.pandapower_tables():
        df = net.get(name)
        if df is None or not hasattr(df, "columns") or len(df) == 0:
            continue
        kinds = {c: _native.pandapower_column(c) for c in df.columns if isinstance(c, str)}
        numbers = []
        texts = []
        for c, kind in kinds.items():
            if kind == "text":
                texts.append((c, [x if isinstance(x, str) else None for x in df[c]]))
            elif kind == "number":
                values = _numbers(df[c])
                if values is None:
                    # Refused by row if the conversion reads the column of this table.
                    texts.append((c, [str(x) for x in df[c]]))
                else:
                    numbers.append((c, values))
        tables.append((name, _index(df), numbers, texts))
    return tables


def _controllers(net: Mapping[str, Any]) -> list[Any]:
    """The controllers in service, by the attributes the conversion reads."""
    df = net.get("controller")
    if df is None or not hasattr(df, "columns") or len(df) == 0:
        return []
    service = df["in_service"].fillna(False) if "in_service" in df.columns else [True] * len(df)
    out = []
    for index, control, on in zip(df.index, df["object"], service, strict=True):
        if not on:
            continue
        moves_taps = bool(_TAP_CONTROL & {c.__name__ for c in type(control).__mro__})
        # pandapower 2 names the table and the index differently.
        table = getattr(control, "element", None) or getattr(control, "trafotable", "trafo")
        ids = getattr(control, "element_index", None)
        ids = getattr(control, "tid", None) if ids is None else ids
        band = [getattr(control, f"vm_{end}_pu", None) for end in ("lower", "upper")]
        known = moves_taps or type(control).__name__ == "DiscreteTapControl"
        out.append(
            (
                int(index),
                type(control).__name__,
                moves_taps,
                str(table),
                None if ids is None or not known else [int(i) for i in np.atleast_1d(ids)],
                str(getattr(control, "side", "")),
                *(float(v) if known and v is not None else math.nan for v in band),
            )
        )
    return out


def _convert(
    net: Mapping[str, Any],
    *,
    limits: bool = False,
    tap_control: bool = False,
    power_flow: tuple[bool, str] | None = None,
    short_circuit: tuple[str, int] | None = None,
) -> Grid:
    """The network as a grid: for every calculation, or as pandapower's power flow (constant
    power of every load, side of the iron losses) or short circuit (case, voltage tolerance)
    sees it."""
    return Grid(
        _native.Grid.from_pandapower(
            float(net.get("f_hz", 50.0) or 50.0),
            _tables(net),
            _controllers(net) if tap_control else [],
            limits,
            tap_control,
            power_flow,
            short_circuit,
        )
    )


def _fused(links: list[dict[str, Any]]) -> dict[int, int]:
    """One bus for every group of buses that closed switches join."""
    root: dict[int, int] = {}

    def find(b: int) -> int:
        while root.setdefault(b, b) != b:
            root[b] = root[root[b]]
            b = root[b]
        return b

    for link in links:
        if link["from_status"] and link["to_status"]:
            root[find(link["from"])] = find(link["to"])
    return {b: find(b) for b in root}


def _clipped(df: pandas.DataFrame, q: np.ndarray) -> np.ndarray:
    """Reactive powers (one per row of ``df``, last axis) within the rows' limits."""
    for name, clip in (("min_q_mvar", np.maximum), ("max_q_mvar", np.minimum)):
        if name in df.columns:
            bound = df[name].to_numpy(dtype=float)
            q = np.where(np.isfinite(bound), clip(q, bound), q)
    return q


def from_net(
    net: Mapping[str, Any], *, enforce_q_lims: bool = False, tap_control: bool = False
) -> Grid:
    """A pandapower network as a :class:`gridflow.Grid` (also ``Grid.from_pandapower``).

    External grids keep their short-circuit power (``s_sc_max_mva``, ``rx_max``) when given
    and take gridflow's default (10 GVA) otherwise. With ``enforce_q_lims`` generators keep
    within ``min_q_mvar`` and ``max_q_mvar``. Generators, static generators and motors whose
    short-circuit data is complete contribute to :meth:`Grid.short_circuit`.

    ``storage`` rows become generators (positive power discharges) and, with ``max_e_mwh``,
    batteries of :meth:`Grid.simulation`. With ``tap_control`` every ``DiscreteTapControl`` in
    service becomes a tap regulator; other controllers of transformers are refused."""
    return _convert(net, limits=enforce_q_lims, tap_control=tap_control)


# runpp options: accepted because they do not change the answer.
_NO_EFFECT = {
    "algorithm",
    "init",
    "max_iteration",
    "tolerance_mva",
    "check_connectivity",
    "numba",
    "trafo_model",
    "switch_rx_ratio",
    "delta_q",
    "recycle",
    "neglect_open_switch_branches",
    "lightsim2grid",
    "v_debug",
    "only_v_results",
    "init_vm_pu",
    "init_va_degree",
}
_RESULTS = {
    "res_bus": ["vm_pu", "va_degree", "p_mw", "q_mvar"],
    "res_line": [
        "p_from_mw",
        "q_from_mvar",
        "p_to_mw",
        "q_to_mvar",
        "pl_mw",
        "ql_mvar",
        "i_from_ka",
        "i_to_ka",
        "i_ka",
        "vm_from_pu",
        "va_from_degree",
        "vm_to_pu",
        "va_to_degree",
        "loading_percent",
    ],
    "res_trafo": [
        "p_hv_mw",
        "q_hv_mvar",
        "p_lv_mw",
        "q_lv_mvar",
        "pl_mw",
        "ql_mvar",
        "i_hv_ka",
        "i_lv_ka",
        "vm_hv_pu",
        "va_hv_degree",
        "vm_lv_pu",
        "va_lv_degree",
        "loading_percent",
    ],
    "res_trafo3w": [
        "p_hv_mw",
        "q_hv_mvar",
        "p_mv_mw",
        "q_mv_mvar",
        "p_lv_mw",
        "q_lv_mvar",
        "pl_mw",
        "ql_mvar",
        "i_hv_ka",
        "i_mv_ka",
        "i_lv_ka",
        "vm_hv_pu",
        "va_hv_degree",
        "vm_mv_pu",
        "va_mv_degree",
        "vm_lv_pu",
        "va_lv_degree",
        "va_internal_degree",
        "vm_internal_pu",
        "loading_percent",
    ],
    "res_impedance": [
        "p_from_mw",
        "q_from_mvar",
        "p_to_mw",
        "q_to_mvar",
        "pl_mw",
        "ql_mvar",
        "i_from_ka",
        "i_to_ka",
    ],
    "res_load": ["p_mw", "q_mvar"],
    "res_asymmetric_load": ["p_mw", "q_mvar"],
    "res_sgen": ["p_mw", "q_mvar"],
    "res_storage": ["p_mw", "q_mvar"],
    "res_shunt": ["p_mw", "q_mvar", "vm_pu"],
    "res_ward": ["p_mw", "q_mvar", "vm_pu"],
    "res_motor": ["p_mw", "q_mvar"],
    "res_gen": ["p_mw", "q_mvar", "va_degree", "vm_pu"],
    "res_xward": ["p_mw", "q_mvar", "vm_pu", "va_internal_degree", "vm_internal_pu"],
    "res_dcline": [
        "p_from_mw",
        "q_from_mvar",
        "p_to_mw",
        "q_to_mvar",
        "pl_mw",
        "vm_from_pu",
        "va_from_degree",
        "vm_to_pu",
        "va_to_degree",
    ],
    "res_ext_grid": ["p_mw", "q_mvar"],
    "res_switch": ["i_ka", "loading_percent", "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"],
}


def _power_flow_options(options: Mapping[str, Any]) -> tuple[bool, str, bool]:
    """``runpp``'s options: constant power of every load, side of three-winding iron losses,
    reactive limits."""
    constant_power, losses, limits = False, "hv", False
    for key, value in options.items():
        if key in _NO_EFFECT:
            continue
        if key == "voltage_depend_loads":
            constant_power = not value
        elif key == "trafo3w_losses":
            losses = str(value)
        elif key == "enforce_q_lims":
            limits = bool(value)
        elif key in ("distributed_slack", "enforce_p_lims"):
            if value:
                raise ValueError(f"{key}=True is not supported by gridflow")
        elif key == "calculate_voltage_angles":
            if not value or value == "auto":
                raise ValueError(
                    f"calculate_voltage_angles={value!r} is not supported: gridflow always "
                    "applies the phase shifts of transformers"
                )
        elif key == "run_control":
            if value:
                raise ValueError(
                    "run_control=True is not supported by runpp; Grid.from_pandapower(net, "
                    "tap_control=True) regulates the taps of DiscreteTapControl controllers"
                )
        elif key == "trafo_loading":
            if value != "current":
                raise ValueError(
                    "gridflow rates transformers by current: trafo_loading must be 'current'"
                )
        else:
            raise TypeError(f"runpp() got an unknown option {key!r}")
    return constant_power, losses, limits


def runpp(net: Any, **options: Any) -> None:
    """gridflow's power flow in place of ``pandapower.runpp``: converts ``net``, solves it
    (balanced, external grids ideal as in pandapower) and writes pandapower's result table
    of every table it converts.

    Options that do not change the answer are accepted; ``enforce_q_lims=True`` keeps
    generators within ``min_q_mvar`` and ``max_q_mvar``, also where pandapower leaves one at
    a limit it could leave; ``voltage_depend_loads=False`` makes every load constant
    power; ``trafo3w_losses`` is the side (hv, mv or lv) of the iron losses of three-winding
    transformers without a ``loss_side``; ``distributed_slack=True``,
    ``enforce_p_lims=True``, ``calculate_voltage_angles`` other than True and
    ``trafo_loading="power"`` are refused (``ValueError``),
    unknown options too (``TypeError``). On any error the result tables are removed and
    ``net.converged`` is False."""
    import pandas as pd

    constant_power, losses, limits = _power_flow_options(options)
    try:
        grid = _convert(net, limits=limits, power_flow=(constant_power, losses))
        model = json.loads(grid.to_json())
        single = grid.solve(symmetry="symmetric", tolerance=1e-10)
        batch = _solve_ideal(grid, model, {}, 1, threads=1)
        error = batch.error(0)
        if error is not None:
            raise error
        everything = {f"{t}.{c}" for t, cols in _RESULTS.items() for c in cols}
        found = _results(net, _Steps(single, batch), model, everything, limits)
        results = {
            # One array per table: pandas builds that faster than one per column.
            table: pd.DataFrame(
                np.column_stack([a[0] for a in cols.values()]), index=idx, columns=list(cols)
            )
            for table, (idx, cols) in found.items()
        }
        for table, names in _RESULTS.items():
            if table not in results:
                results[table] = pd.DataFrame(np.empty((0, len(names))), columns=names)
    except BaseException:
        # No result of an earlier run may survive a failed one.
        for table, columns in _RESULTS.items():
            net[table] = pd.DataFrame(np.empty((0, len(columns))), columns=columns)
        net["converged"] = False
        raise
    for table, frame in results.items():
        net[table] = frame
    net["converged"] = True


def check(net: Any, **options: Any) -> Solution:
    """pandapower's own result checked on gridflow's model of ``net``: run
    ``pandapower.runpp(net)`` first, then this reads ``net.res_bus`` (``vm_pu``, ``va_degree``
    of every supplied bus), converts ``net`` as :func:`runpp` does (same options) and returns
    :meth:`gridflow.Grid.check`'s solution: branch flows recomputed from pandapower's voltages
    and :attr:`gridflow.Solution.islands`, how well Kirchhoff's current law holds at them.
    Buses where a generator holds the voltage count as unchecked: their reactive power is an
    unknown of the solve."""
    constant_power, losses, limits = _power_flow_options(options)
    grid = _convert(net, limits=limits, power_flow=(constant_power, losses))
    res, bus = net["res_bus"], net["bus"]
    vm = res["vm_pu"].to_numpy(dtype=float, na_value=math.nan)
    va = np.radians(res["va_degree"].to_numpy(dtype=float, na_value=math.nan))
    vn = bus["vn_kv"].reindex(res.index).to_numpy(dtype=float) * 1e3 / math.sqrt(3.0)
    supplied = np.isfinite(vm) & np.isfinite(va)
    voltage = (vm * vn * np.exp(1j * va))[supplied]
    nodes = np.asarray(res.index, dtype=np.int64)[supplied]
    # The internal node of an extended ward holds a voltage: pandapower reports it per ward.
    xward = net.get("res_xward")
    if xward is not None and len(xward) and "vm_internal_pu" in xward:
        vm_x = xward["vm_internal_pu"].to_numpy(dtype=float, na_value=math.nan)
        va_x = np.radians(xward["va_internal_degree"].to_numpy(dtype=float, na_value=math.nan))
        buses = net["xward"]["bus"].reindex(xward.index).to_numpy()
        vn_x = bus["vn_kv"].reindex(buses).to_numpy(dtype=float) * 1e3 / math.sqrt(3.0)
        live = np.isfinite(vm_x) & np.isfinite(va_x)
        voltage = np.concatenate([voltage, (vm_x * vn_x * np.exp(1j * va_x))[live]])
        ids = element_id("xward_node", np.asarray(xward.index, dtype=np.int64))
        nodes = np.concatenate([nodes, ids[live]])
    return grid.check(
        {"node": nodes, "terminal": ["a"] * len(nodes), "voltage": voltage}, symmetry="symmetric"
    )


# calc_sc options: accepted because they do not change the answer. A topology of "auto" or
# "meshed" matters to the peak factor's method B only.
_SC_NO_EFFECT = {"check_connectivity", "inverse_y"}
_SC_REFUSED = ("branch_results", "return_all_currents", "use_pre_fault_voltage")


def calc_sc(
    net: Any,
    bus: Any = None,
    fault: str = "3ph",
    case: str = "max",
    lv_tol_percent: int = 10,
    topology: str = "auto",
    ip: bool = False,
    ith: bool = False,
    tk_s: float = 1.0,
    kappa_method: str = "C",
    r_fault_ohm: float = 0.0,
    x_fault_ohm: float = 0.0,
    **options: Any,
) -> None:
    """gridflow's short-circuit currents in place of ``pandapower.shortcircuit.calc_sc``:
    writes ``net.res_bus_sc`` with ``ikss_ka``, ``skss_mw``, ``ip_ka`` and ``ith_ka`` if asked
    for, ``rk_ohm`` and ``xk_ohm``, for every bus or those of ``bus``; blank at a bus without
    supply.

    Three-phase (``"3ph"``) and two-phase (``"2ph"``) faults. The network needs the data
    pandapower needs: ``s_sc_max_mva`` and ``rx_max`` (or ``_min``) of external grids,
    ``endtemp_degree`` of lines for minimum currents, the machine data of generators and
    motors, ``sn_mva`` and ``k`` of static generators. Tap positions, loads and storage are
    left out, as in pandapower.

    Earth faults, ``topology="radial"``, ``kappa_method="B"``, ``branch_results``,
    ``return_all_currents`` and ``use_pre_fault_voltage`` are refused (``ValueError``),
    unknown options too (``TypeError``); :meth:`Grid.short_circuit` and :meth:`Grid.fault`
    cover earth faults and branch currents. On any error ``net.res_bus_sc`` is emptied."""
    import pandas as pd

    columns = ["ikss_ka", "skss_mw"]
    columns += ["ip_ka"] if ip else []
    columns += ["ith_ka"] if ith else []
    columns += ["rk_ohm", "xk_ohm"]
    try:
        for key, value in options.items():
            if key in _SC_REFUSED:
                if value:
                    raise ValueError(f"{key}=True is not supported by gridflow")
            elif key not in _SC_NO_EFFECT:
                raise TypeError(f"calc_sc() got an unknown option {key!r}")
        if fault not in ("3ph", "2ph"):
            raise ValueError(
                f"fault must be '3ph' or '2ph', not {fault!r}; Grid.from_pandapower(net) and "
                "Grid.short_circuit cover earth faults"
            )
        if case not in ("max", "min"):
            raise ValueError(f"case must be 'max' or 'min', not {case!r}")
        if lv_tol_percent not in (6, 10):
            raise ValueError(f"lv_tol_percent must be 6 or 10, not {lv_tol_percent!r}")
        if topology not in ("auto", "meshed"):
            raise ValueError(f"topology must be 'auto' or 'meshed', not {topology!r}")
        if str(kappa_method).upper() != "C":
            raise ValueError(f"kappa_method must be 'C', not {kappa_method!r}")
        index = net["bus"].index if bus is None else pd.Index(np.atleast_1d(bus))
        unknown = index[~index.isin(net["bus"].index)]
        if len(unknown):
            raise ValueError(f"bus {_show(unknown[0])} is not in the bus table")
        grid = _convert(net, short_circuit=(case, lv_tol_percent))
        model = json.loads(grid.to_json())
        machines = [
            g["node"]
            for g in model["generators"]
            if g["status"] and g["short_circuit"]["type"] == "synchronous"
        ]
        nodes = list(dict.fromkeys([*(int(b) for b in index), *machines]))
        three = fault == "3ph"
        # pandapower puts the fault impedance in each phase; between two phases it is twice.
        z = 1.0 if three else 2.0
        t = grid.short_circuit(
            case="max" if case == "max" else "min",
            kinds=["three_phase" if three else "two_phase"],
            nodes=nodes,
            lv_tolerance_percent=lv_tol_percent,
            transformer_correction=False,
            duration_s=tk_s,
            fault_r_ohm=z * r_fault_ohm,
            fault_x_ohm=z * x_fault_ohm,
        )
        pos, found = _lookup(t["node"], np.asarray(index, dtype=np.int64))
        supplied = set(t["node"].tolist())
        for g in model["generators"]:
            if g["node"] in machines and g["node"] not in supplied:
                i = g["id"] - OFFSETS["gen"]
                problem = {"element": "gen", "id": i, "field": "bus", "rule": "no_external_grid"}
                problem["message"] = f"gen {i} feeds a part of the network without external grid"
                problem["fix"] = "connect that part to an external grid"
                error = Error(f"{problem['message']}; {problem['fix']}")
                error.kind, error.problems = "invalid", [problem]
                raise error

        def at(name: str) -> np.ndarray:
            out = np.full(len(index), np.nan)
            out[found] = t[name][pos[found]]
            return out

        u = net["bus"]["vn_kv"].reindex(index).to_numpy(dtype=float)
        ik = at("ik") / 1e3
        result = {"ikss_ka": ik, "skss_mw": ik * u * (math.sqrt(3) if three else 1 / math.sqrt(3))}
        result |= {"ip_ka": at("ip") / 1e3, "ith_ka": at("ith") / 1e3}
        result |= {"rk_ohm": at("rk"), "xk_ohm": at("xk")}
        frame = pd.DataFrame({c: result[c] for c in columns}, index=index)
    except BaseException:
        net["res_bus_sc"] = pd.DataFrame(np.empty((0, len(columns))), columns=columns)
        raise
    net["res_bus_sc"] = frame


class _Steps:
    """Solution values with a leading step axis; the topology (energized flags, branch
    ends) is the same in every step."""

    def __init__(self, single: Any, batch: Any = None) -> None:
        nodes = single.nodes
        self.node_ids = np.asarray(nodes["node"], dtype=np.int64)
        energized = np.asarray(nodes["energized"], dtype=bool)
        base = np.asarray(nodes["base"], dtype=float)
        v = (batch.nodes if batch is not None else nodes)["voltage"]
        v = np.asarray(v).reshape(-1, len(self.node_ids))
        self.vm = np.where(energized, np.abs(v) / base, np.nan)
        self.va = np.where(energized, np.degrees(np.angle(v)), np.nan)
        app = single.appliances
        self.app_ids = np.asarray(app["id"], dtype=np.int64)
        apps = batch.appliances if batch is not None else app
        self.app = {
            n: np.array(apps[n], dtype=float).reshape(-1, len(self.app_ids)) for n in ("p", "q")
        }
        br = single.branches
        self.br_ids = np.asarray(br["id"], dtype=np.int64)
        self.br_live = np.asarray(br["energized"], dtype=bool)
        self.br_from = np.asarray(br["from"], dtype=np.int64)
        brs = batch.branches if batch is not None else br
        self.br = {
            n: np.asarray(brs[n], dtype=float).reshape(-1, len(self.br_ids))
            for n in ("p_from", "q_from", "p_to", "q_to", "i_from", "i_to", "loading")
        }
        self.steps = self.vm.shape[0]


def _source_targets(model: dict[str, Any], steps: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    live = [s for s in model["sources"] if s["status"]]
    target = np.array([s["u_ref_pu"] * np.exp(1j * s["angle_rad"]) for s in live], dtype=complex)
    return live, np.broadcast_to(target, (steps, len(live))).copy()


def _solve_ideal(
    grid: Grid,
    model: dict[str, Any],
    update: dict[str, Any],
    steps: int,
    target: np.ndarray | None = None,
    threads: int | None = None,
) -> Any:
    """Solve ``steps`` scenarios with every live source's internal voltage corrected, per
    step, until its bus voltage equals the set point; each correction shrinks the error by
    about z_source/z_grid (below 1e-4), so one or two rounds suffice."""
    live, default = _source_targets(model, steps)
    target = default if target is None else target
    update = dict(update)
    if not live:
        return grid.solve_batch(update, symmetry="symmetric", tolerance=1e-10, threads=threads)
    ids = np.array([s["id"] for s in live], dtype=np.int64)
    base = {n["id"]: n["u_rated_v"] / math.sqrt(3) for n in model["nodes"]}
    emf = target.copy()
    batch = None
    for _ in range(5):
        update["sources"] = {
            "id": ids,
            "u_ref_pu": np.abs(emf),
            "angle_rad": np.angle(emf),
        }
        batch = grid.solve_batch(update, symmetry="symmetric", tolerance=1e-10, threads=threads)
        nodes = batch.nodes
        pos, _ = _lookup(
            np.asarray(nodes["node"], dtype=np.int64), np.array([s["node"] for s in live])
        )
        v = np.asarray(nodes["voltage"])[:, pos] / np.array([base[s["node"]] for s in live])
        miss = np.where(np.isfinite(v) & (v != 0), target - v, 0)
        if np.max(np.abs(miss), initial=0.0) < _HOLD_PU:
            break
        emf += miss
    else:
        error = Error(
            "the external grids do not settle at their set points: two of them hold different "
            "voltages at almost the same point"
        )
        error.kind = "not_converged"
        raise error
    return batch


def _lookup(ids: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of `keys` in `ids` and whether each was found."""
    order = np.argsort(ids, kind="stable")
    pos = np.searchsorted(ids, keys, sorter=order)
    pos = np.minimum(pos, max(len(ids) - 1, 0))
    found = (len(ids) > 0) & (ids[order[pos]] == keys) if len(ids) else np.zeros(len(keys), bool)
    return order[pos] if len(ids) else pos, found


def _scatter_add(out: np.ndarray, pos: np.ndarray, values: np.ndarray) -> None:
    """out[:, pos[j]] += values[:, j], with repeated positions summed."""
    steps, n = out.shape
    if len(pos) == 0 or steps == 0:
        return
    flat = (np.arange(steps)[:, None] * n + pos[None, :]).ravel()
    out += np.bincount(flat, weights=values.ravel(), minlength=steps * n).reshape(steps, n)


def _open_ratio(t: dict[str, Any]) -> complex:
    """Voltage at the open side over that at the closed side of a transformer (volts)."""
    u: dict[str, complex] = {"from": t["u1_v"], "to": t["u2_v"]}
    tap = t.get("tap")
    if tap is not None:
        up = 1 if tap["max"] >= tap["min"] else -1
        added = up * (tap["pos"] - tap["nom"]) * tap["size_v"]
        u[tap["side"]] += added * np.exp(1j * math.radians(tap.get("angle_deg", 0.0)))
    r, g = t["pk_w"] / t["sn_va"], t["p0_w"] / t["sn_va"]
    z = complex(r, math.sqrt(max(t["uk"] ** 2 - r**2, 0.0)))
    y = complex(g, -math.sqrt(max(t["i0"] ** 2 - g**2, 0.0)))
    ratio = (
        u["from"]
        / u["to"]
        * np.exp(1j * math.radians(30 * t["clock"] + t.get("shift_deg", 0.0)))
        * (1 + z * y / 2)
    )
    if t["from_status"]:
        return complex(1 / ratio)
    return complex(ratio / (1 + z * y / 2) ** 2)


# pandapower's reactive limit of a generator without one (Mvar).
_OPEN_MVAR = 1e9


def _share(net: Any, v: _Steps, model: dict[str, Any], enforced: bool) -> None:
    """Share the reactive power of external grids, generators and DC lines at one bus as
    pandapower reports it: in proportion to the ranges of their limits, an external grid's
    being zero; equally without any range. ``enforced`` limits hold, and the rest is shared
    among the others."""
    fused = _fused(model["links"])
    groups: dict[int, list[int]] = {}
    for e in (*model["sources"], *model["generators"]):
        if e["status"] and (e["id"] < OFFSETS["load"] or e["id"] >= OFFSETS["gen"]):
            groups.setdefault(fused.get(e["node"], e["node"]), []).append(e["id"])
    columns = {
        "gen": ("gen", "min_q_mvar", "max_q_mvar"),
        "dcline": ("dcline", "min_q_from_mvar", "max_q_from_mvar"),
        "dcline_to": ("dcline", "min_q_to_mvar", "max_q_to_mvar"),
    }
    keys = {offset: key for key, offset in OFFSETS.items()}
    references = {s["id"] for s in model["sources"]}
    for ids in groups.values():
        if len(ids) < 2:
            continue
        low, high = np.zeros(len(ids)), np.zeros(len(ids))
        for j, i in enumerate(ids):
            table, *names = columns.get(keys[i - i % _STRIDE], ("",))
            for bound, name, limit in zip(
                (low, high), names, (-_OPEN_MVAR, _OPEN_MVAR), strict=False
            ):
                given = net[table][name].get(i % _STRIDE) if name in net[table].columns else None
                bound[j] = given if given is not None and math.isfinite(given) else limit
        pos, _ = _lookup(v.app_ids, np.array(ids, dtype=np.int64))
        total = v.app["q"][:, pos].sum(axis=1, keepdims=True) / 1e6
        free = np.ones((len(total), len(ids)), dtype=bool)
        bounded = np.array([enforced and i not in references for i in ids])
        q = np.zeros(free.shape)
        for _ in ids:
            rest = total - np.where(free, 0.0, q).sum(axis=1, keepdims=True)
            span = np.where(free, high - low, 0.0).sum(axis=1, keepdims=True)
            start = np.where(free, low, 0.0).sum(axis=1, keepdims=True)
            count = np.maximum(free.sum(axis=1, keepdims=True), 1)
            part = np.where(span > 0, (rest - start) / np.where(span > 0, span, 1.0), 0.0)
            share = np.where(span > 0, low + part * (high - low), rest / count)
            q = np.where(free, share, q)
            over = free & bounded & ((q > high) | (q < low))
            if not over.any():
                break
            q = np.where(over, np.clip(q, low, high), q)
            free &= ~over
        v.app["q"][:, pos] = q * 1e6


_Columns = dict[str, tuple[Any, dict[str, np.ndarray]]]


def _results(
    net: Any, v: _Steps, model: dict[str, Any], wanted: set[str], enforced: bool = False
) -> _Columns:
    """pandapower's result columns, each shaped (steps, rows), for the tables of the wanted
    ``res_table.column`` names: table -> (index, {column: values})."""
    S = v.steps
    tables = {name.split(".", 1)[0] for name in wanted}
    bus_power = bool(wanted & {"res_bus.p_mw", "res_bus.q_mvar"})

    def at(buses: Any) -> tuple[np.ndarray, np.ndarray]:
        keys = np.asarray(buses, dtype=float)
        ok = np.isfinite(keys)
        pos, found = _lookup(v.node_ids, np.where(ok, keys, -1).astype(np.int64))
        found &= ok
        return np.where(found, v.vm[:, pos], np.nan), np.where(found, v.va[:, pos], np.nan)

    out: _Columns = {}
    bus = net["bus"]
    bus_index = np.asarray(bus.index, dtype=np.int64)
    service = (
        bus["in_service"].fillna(False).to_numpy(dtype=bool)
        if "in_service" in bus.columns
        else np.ones(len(bus), dtype=bool)
    )
    bus_p, bus_q = np.zeros((S, len(bus))), np.zeros((S, len(bus)))
    _share(net, v, model, enforced)

    def powers(key: str, index: Any) -> tuple[np.ndarray, np.ndarray]:
        """Active and reactive power of the appliances ``key`` (MW, Mvar); 0 without one."""
        pos, found = _lookup(v.app_ids, element_id(key, np.asarray(index, dtype=np.int64)))
        p, q = (np.where(found, v.app[n][:, pos] / 1e6, 0.0) for n in ("p", "q"))
        return p, q

    def to_buses(buses: Any, p: np.ndarray, q: np.ndarray) -> None:
        bpos, found = _lookup(bus_index, np.nan_to_num(buses, nan=-1).astype(np.int64))
        _scatter_add(bus_p, bpos[found], p[:, found])
        _scatter_add(bus_q, bpos[found], q[:, found])

    off = {e["id"] for e in (*model["sources"], *model["generators"]) if not e["status"]}

    def held(key: str, index: Any, buses: Any) -> tuple[np.ndarray, np.ndarray]:
        """Bus voltages of generators; pandapower: zero where one does not run."""
        vm, va = at(buses)
        idle = np.isnan(vm) | np.array([element_id(key, int(i)) in off for i in index])
        return np.where(idle, 0.0, vm), np.where(idle, 0.0, va)

    for table, sign in (
        ("load", 1.0),
        ("asymmetric_load", 1.0),
        ("storage", 1.0),
        ("shunt", 1.0),
        ("ward", 1.0),
        ("motor", 1.0),
        ("xward", 1.0),
        ("sgen", -1.0),
        ("gen", -1.0),
        ("ext_grid", -1.0),
    ):
        df = net.get(table)
        if df is None or len(df) == 0 or (f"res_{table}" not in tables and not bus_power):
            continue
        p, q = powers(table, df.index)
        if table == "storage":  # a generator of the model, a load in pandapower's sign
            p, q = 0.0 - p, 0.0 - q
        buses = df["bus"].to_numpy(dtype=float)
        cols = {"p_mw": p, "q_mvar": q}
        if table in ("ward", "xward"):
            pz, qz = powers(f"{table}_z", df.index)
            cols = {"p_mw": p + pz, "q_mvar": q + qz}
        if table == "xward":
            index = np.asarray(df.index, dtype=np.int64)
            pos, found = _lookup(v.br_ids, element_id("xward_line", index))
            cols["p_mw"] += np.where(found, v.br["p_from"][:, pos] / 1e6, 0.0)
            cols["q_mvar"] += np.where(found, v.br["q_from"][:, pos] / 1e6, 0.0)
            inner = at(element_id("xward_node", index))
            cols |= {"vm_internal_pu": inner[0], "va_internal_degree": inner[1]}
        if table == "gen":
            cols["vm_pu"], cols["va_degree"] = held(table, df.index, buses)
        elif table in ("shunt", "ward", "xward"):
            cols["vm_pu"], _ = at(buses)
        if f"res_{table}" in tables:
            out[f"res_{table}"] = (df.index, {n: cols[n] for n in _RESULTS[f"res_{table}"]})
        if bus_power:
            to_buses(buses, sign * cols["p_mw"], sign * cols["q_mvar"])
    df = net.get("dcline")
    if df is not None and len(df) and "res_dcline" in tables:
        # pandapower leaves DC lines out of the bus powers.
        ends: dict[str, Any] = {}
        for key, side in (("dcline", "from"), ("dcline_to", "to")):
            buses = df[f"{side}_bus"].to_numpy(dtype=float)
            p, q = powers(key, df.index)
            vm, va = held(key, df.index, buses)
            ends |= {f"p_{side}_mw": -p, f"q_{side}_mvar": -q}
            ends |= {f"vm_{side}_pu": vm, f"va_{side}_degree": va}
        ends["pl_mw"] = ends["p_from_mw"] + ends["p_to_mw"]
        out["res_dcline"] = (df.index, {n: ends[n] for n in _RESULTS["res_dcline"]})

    if "res_bus" in tables:
        vm, va = at(bus_index)
        out["res_bus"] = (
            bus.index,
            {
                "vm_pu": vm,
                "va_degree": va,
                "p_mw": np.where(service, bus_p, np.nan),
                "q_mvar": np.where(service, bus_q, np.nan),
            },
        )

    omega = 2 * math.pi * float(net.get("f_hz", 50.0) or 50.0)
    open_ends = {}
    for line in model.get("lines", []):
        if line["from_status"] != line["to_status"]:
            seq = line["sequence"]
            y = 1j * omega * seq["c1_f"] * (1 - 1j * seq.get("tan1", 0.0))
            open_ends[line["id"]] = (
                bool(line["from_status"]),
                complex(seq["r1_ohm"], seq["x1_ohm"]) * y / 2,
            )
    in_service = set(bus_index[service].tolist())
    # A transformer side opened by a switch shows the winding's own voltage (no current
    # flows out of it); a side at a bus out of service shows none.
    windings: dict[int, tuple[bool, int, complex]] = {}
    for t in model.get("transformers", []):
        open_from = t["to_status"] and not t["from_status"]
        if t["from_status"] != t["to_status"] and t["from" if open_from else "to"] in in_service:
            windings[t["id"]] = (open_from, t["to" if open_from else "from"], _open_ratio(t))

    def branch(ids: np.ndarray) -> dict[str, np.ndarray]:
        pos, found = _lookup(v.br_ids, ids)
        live = found & v.br_live[pos]
        scale = {"p": 1e6, "q": 1e6, "i": 1e3, "l": 0.01}
        return {n: np.where(live, x[:, pos] / scale[n[0]], 0.0) for n, x in v.br.items()}

    def terminal(ids: np.ndarray, buses: Any, from_side: bool) -> tuple[np.ndarray, np.ndarray]:
        """Voltage at one side of the transformers ``ids``."""
        vm, va = at(buses)
        keys = np.asarray(buses, dtype=float)
        for k, i in enumerate(ids.tolist()):
            open_from, node, ratio = windings.get(i, (not from_side, 0, 1.0))
            if open_from != from_side or not math.isfinite(keys[k]):
                continue
            m, a = at([node])
            u = m[:, 0] * np.exp(1j * np.radians(a[:, 0])) * ratio
            vm[:, k] = np.abs(u) * base[node] / base[int(keys[k])]
            va[:, k] = np.degrees(np.angle(u))
        return vm, va

    def isolated(df: pandas.DataFrame, kind: str, ends: tuple[str, str]) -> np.ndarray:
        """In-service branches switched open at both ends: pandapower gives them no voltage."""
        out = np.zeros(len(df), dtype=bool)
        sw = net.get("switch")
        if sw is None or len(sw) == 0:
            return out
        sw = sw[(sw["et"].astype(str) == kind) & ~sw["closed"].fillna(False).astype(bool)]
        opened = set(zip(sw["element"], sw["bus"], strict=True))
        for k in np.flatnonzero(df.index.isin(sw["element"])).tolist():
            i, row = df.index[k], df.iloc[k]
            out[k] = all((i, row[end]) in opened for end in ends) and row.get("in_service", True)
        return out

    base = {n["id"]: n["u_rated_v"] for n in model["nodes"]}
    rating = {t["id"]: t["sn_va"] for t in model.get("transformers", [])}
    for table, (a, b) in (
        ("line", ("from_bus", "to_bus")),
        ("impedance", ("from_bus", "to_bus")),
        ("trafo", ("hv_bus", "lv_bus")),
    ):
        df = net.get(table)
        if f"res_{table}" not in tables or df is None or len(df) == 0:
            continue
        ids = element_id(table, np.asarray(df.index, dtype=np.int64))
        x = branch(ids)
        pf, qf, pt, qt = (x[n] for n in ("p_from", "q_from", "p_to", "q_to"))
        i_f, i_t, loading = x["i_from"], x["i_to"], x["loading"]
        if table == "trafo":
            # The rating in the grid may be lower (a short-circuit voltage of 100 % and more).
            own = df["sn_mva"].to_numpy(dtype=float) * 1e6
            if "parallel" in df:
                par = df["parallel"].to_numpy(dtype=float)
                own = own * np.where(par > 0, par, 1.0)
            used = np.array([rating.get(i, math.nan) for i in ids.tolist()])
            loading = np.where(loading > 0, loading * used / own, loading)
        buses = (df[a].to_numpy(dtype=float), df[b].to_numpy(dtype=float))
        ends = {"p_from_mw": pf, "q_from_mvar": qf, "p_to_mw": pt, "q_to_mvar": qt}
        loss = {"pl_mw": pf + pt, "ql_mvar": qf + qt}
        if table == "impedance":
            data = {**ends, **loss, "i_from_ka": i_f, "i_to_ka": i_t}
        elif table == "line":
            (vf, af), (vt, at_) = at(buses[0]), at(buses[1])
            live = np.isin(ids, v.br_ids[v.br_live])
            # One side open: pandapower reports the voltage at the open end of the pi model,
            # u_open = u / (1 + Z·Y/2), not the voltage of the bus behind the switch.
            for k in np.flatnonzero(live):
                end = open_ends.get(int(ids[k]))
                if end is None:
                    continue
                to_open, zy = end
                if to_open:
                    u = vf[:, k] * np.exp(1j * np.radians(af[:, k])) / (1 + zy)
                    vt[:, k], at_[:, k] = np.abs(u), np.degrees(np.angle(u))
                else:
                    u = vt[:, k] * np.exp(1j * np.radians(at_[:, k])) / (1 + zy)
                    vf[:, k], af[:, k] = np.abs(u), np.degrees(np.angle(u))
            for y in (vf, af, vt, at_, i_f, i_t, loading):
                y[:, isolated(df, "l", (a, b))] = np.nan
            data = {
                **ends,
                **loss,
                "i_from_ka": i_f,
                "i_to_ka": i_t,
                "i_ka": np.maximum(i_f, i_t),
                "vm_from_pu": vf,
                "va_from_degree": af,
                "vm_to_pu": vt,
                "va_to_degree": at_,
                "loading_percent": loading,
            }
        else:
            (vf, af), (vt, at_) = terminal(ids, buses[0], True), terminal(ids, buses[1], False)
            for y in (vf, af, vt, at_):
                y[:, isolated(df, "t", (a, b))] = np.nan
            # pandapower: no current at an unsupplied side, and so no loading.
            i_f, i_t = np.where(np.isnan(vf), np.nan, i_f), np.where(np.isnan(vt), np.nan, i_t)
            loading = np.where(np.isnan(i_f) | np.isnan(i_t), np.nan, loading)
            data = {
                "p_hv_mw": pf,
                "q_hv_mvar": qf,
                "p_lv_mw": pt,
                "q_lv_mvar": qt,
                **loss,
                "i_hv_ka": i_f,
                "i_lv_ka": i_t,
                "vm_hv_pu": vf,
                "va_hv_degree": af,
                "vm_lv_pu": vt,
                "va_lv_degree": at_,
                "loading_percent": loading,
            }
        out[f"res_{table}"] = (df.index, data)

    df = net.get("trafo3w")
    if "res_trafo3w" in tables and df is not None and len(df):
        index = np.asarray(df.index, dtype=np.int64)
        data = {"pl_mw": np.zeros((S, len(df))), "ql_mvar": np.zeros((S, len(df)))}
        loading = np.zeros((S, len(df)))
        for s, key in (("hv", "trafo3w"), ("mv", "trafo3w_mv"), ("lv", "trafo3w_lv")):
            ids, hv = element_id(key, index), s == "hv"
            x, side = branch(ids), "from" if hv else "to"
            vm, va = terminal(ids, df[f"{s}_bus"].to_numpy(dtype=float), hv)
            amps = np.where(np.isnan(vm), np.nan, x[f"i_{side}"])
            data |= {f"p_{s}_mw": x[f"p_{side}"], f"q_{s}_mvar": x[f"q_{side}"]}
            data |= {f"i_{s}_ka": amps, f"vm_{s}_pu": vm, f"va_{s}_degree": va}
            data["pl_mw"] = data["pl_mw"] + x[f"p_{side}"]
            data["ql_mvar"] = data["ql_mvar"] + x[f"q_{side}"]
            rated = df[f"sn_{s}_mva"].to_numpy(dtype=float) / math.sqrt(3)
            rated = rated / df[f"vn_{s}_kv"].to_numpy(dtype=float)
            loading = np.maximum(loading, amps / rated * 100)  # NaN where a side is unsupplied
        turned = {t["id"]: t["clock"] for t in model["transformers"] if t["clock"]}
        turn = np.array([30.0 * turned.get(int(i), 0) for i in element_id("trafo3w", index)])
        vm, va = at(element_id("trafo3w_star", index))
        data["vm_internal_pu"] = vm
        data["va_internal_degree"] = (va + turn + 180.0) % 360.0 - 180.0
        data["loading_percent"] = loading
        out["res_trafo3w"] = (df.index, data)

    sw = net.get("switch")
    if "res_switch" in tables and sw is not None and len(sw):
        et = sw["et"].astype(str).to_numpy()
        closed = sw["closed"].fillna(False).to_numpy(dtype=bool)
        element = sw["element"].to_numpy(dtype=np.int64)
        keys = np.where(et == "l", element_id("line", element), element_id("trafo", element))
        pos, found = _lookup(v.br_ids, keys)
        at_branch = np.isin(et, ("l", "t"))
        live = found & v.br_live[pos] & closed & at_branch
        at_from = v.br_from[pos] == sw["bus"].to_numpy(dtype=np.int64)
        # pandapower: the current at a transformer's switch, the larger end's for a line.
        both = v.br["i_from"][:, pos], v.br["i_to"][:, pos]
        current = np.where(et == "l", np.maximum(*both), np.where(at_from, *both)) / 1e3
        i_ka = np.where(at_branch, np.where(live, current, 0.0), np.where(closed, np.nan, 0.0))
        in_ka = (
            sw["in_ka"].to_numpy(dtype=float) if "in_ka" in sw.columns else np.full(len(sw), np.nan)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            loading = np.where(in_ka > 0, i_ka / in_ka * 100, np.nan)
        nan = np.full((S, len(sw)), np.nan)
        out["res_switch"] = (
            sw.index,
            {
                "i_ka": i_ka,
                "loading_percent": loading,
                "p_from_mw": nan,
                "q_from_mvar": nan,
                "p_to_mw": nan,
                "q_to_mvar": nan,
            },
        )
    return out


# run_timeseries: profile keys and the gridflow batch field each one sets.
_PROFILES = {
    ("load", "p_mw"): ("loads", "p_w"),
    ("load", "q_mvar"): ("loads", "q_var"),
    ("storage", "p_mw"): ("generators", "p_w"),
    ("storage", "q_mvar"): ("generators", "q_var"),
    ("sgen", "p_mw"): ("generators", "p_w"),
    ("sgen", "q_mvar"): ("generators", "q_var"),
    ("gen", "p_mw"): ("generators", "p_w"),
    ("gen", "vm_pu"): ("generators", "u_pu"),
    ("ext_grid", "vm_pu"): ("sources", "vm_pu"),
    ("ext_grid", "va_degree"): ("sources", "va_degree"),
}
_DEFAULT_OUTPUTS = (
    "res_bus.vm_pu",
    "res_line.loading_percent",
    "res_trafo.loading_percent",
    "res_ext_grid.p_mw",
    "res_ext_grid.q_mvar",
)
# Values held per chunk of steps, so memory stays bounded on large networks.
_CHUNK_VALUES = 1 << 22
_MAX_CHUNK = 2048


def run_timeseries(
    net: Mapping[str, Any],
    profiles: Mapping[Any, Any],
    *,
    outputs: Any = None,
    continue_on_divergence: bool = False,
    enforce_q_lims: bool = False,
    threads: int | None = None,
) -> dict[str, Any]:
    """A time series of ``net`` as gridflow batches, in place of pandapower's
    ``run_timeseries`` with constant controllers and an output writer.

    ``profiles`` maps ``(table, column)`` or ``"table.column"`` to a DataFrame of steps by
    element index, as SimBench's ``get_absolute_values`` returns: ``p_mw`` and ``q_mvar`` of
    ``load``, ``sgen`` and ``storage`` (times the element's ``scaling``, as in pandapower),
    ``p_mw`` (times ``scaling``) and ``vm_pu`` of ``gen``, ``vm_pu`` and ``va_degree`` of
    ``ext_grid``. Elements without a profile keep their values; empty frames are ignored.
    Every external grid holds its bus voltage and ``enforce_q_lims`` limits generators, as in
    :func:`runpp`.

    Returns ``{"res_table.column": DataFrame}`` (steps by element index) for each of
    ``outputs`` (any column :func:`runpp` writes; default bus voltages, line and transformer
    loading, external grid powers) and ``"converged"``, a boolean Series per step. A step
    that does not converge raises its error naming the step, or with
    ``continue_on_divergence=True`` has NaN rows. ``net`` is not changed."""
    import pandas as pd

    wanted = _outputs(outputs, net)
    grid = _convert(net, limits=enforce_q_lims, power_flow=(False, "hv"))
    model = json.loads(grid.to_json())
    steps, update = _profiles(net, profiles, model, enforce_q_lims)
    single = grid.solve(symmetry="symmetric", tolerance=1e-10)
    tables = {name.split(".", 1)[0] for name in wanted}
    rows = max(
        [len(model["nodes"]), len(single.branches["id"]), len(single.appliances["id"])]
        + [len(net[t[4:]]) for t in tables if net.get(t[4:]) is not None],
    )
    chunk = int(min(_MAX_CHUNK, max(1, _CHUNK_VALUES // max(rows, 1))))
    live, _ = _source_targets(model, 0)
    pieces: dict[str, list[np.ndarray]] = {name: [] for name in wanted}
    index: dict[str, Any] = {}
    ok_all: list[np.ndarray] = []
    for start in range(0, len(steps), chunk):
        part = slice(start, min(start + chunk, len(steps)))
        n = part.stop - part.start
        sub: dict[str, Any] = {}
        for kind, fields in update.items():
            if kind != "sources":
                sub[kind] = {
                    "id": fields["id"],
                    **{f: a[part] for f, a in fields.items() if f != "id"},
                }
        target = None
        if "sources" in update:
            target = update["sources"]["target"][part]
        batch = _solve_ideal(grid, model, sub, n, target, threads)
        ok = np.asarray(batch.ok, dtype=bool)
        if not continue_on_divergence and not ok.all():
            k = int(np.flatnonzero(~ok)[0])
            cause = batch.error(k)
            error = Error(f"step {_show(steps[part.start + k])} did not converge: {cause}")
            error.kind = getattr(cause, "kind", "not_converged")
            raise error from cause
        columns = _results(net, _Steps(single, batch), model, set(wanted), enforce_q_lims)
        for name in wanted:
            table, column = name.split(".", 1)
            idx, cols = columns.get(table, (pd.Index([]), {}))
            values = cols.get(column, np.empty((n, 0)))
            values = np.where(ok[:, None], values, np.nan)
            pieces[name].append(values)
            index[name] = idx
        ok_all.append(ok)
    del live
    result: dict[str, Any] = {
        name: pd.DataFrame(np.concatenate(parts), index=steps, columns=index[name])
        for name, parts in pieces.items()
    }
    result["converged"] = pd.Series(np.concatenate(ok_all), index=steps, name="converged")
    return result


def _show(value: Any) -> str:
    """A step label or index for a message: 12, not np.int64(12)."""
    if isinstance(value, np.generic):
        value = value.item()
    return repr(value) if isinstance(value, str) else str(value)


def _outputs(outputs: Any, net: Mapping[str, Any]) -> list[str]:
    three = net.get("trafo3w")
    default = [*_DEFAULT_OUTPUTS]
    if three is not None and len(three):
        default.append("res_trafo3w.loading_percent")
    names = list(
        default if outputs is None else ([outputs] if isinstance(outputs, str) else outputs)
    )
    valid = [f"{t}.{c}" for t, cols in _RESULTS.items() for c in cols]
    bad = [n for n in names if n not in valid]
    if bad:
        raise ValueError(
            f"unknown output {bad[0]!r}; outputs are 'res_table.column' of: {', '.join(valid)}"
        )
    return list(dict.fromkeys(names))


def _profiles(
    net: Mapping[str, Any], profiles: Mapping[Any, Any], model: dict[str, Any], limits: bool
) -> tuple[Any, dict[str, Any]]:
    """The steps and the batch update of ``profiles``; refuses what it cannot apply."""
    frames: list[tuple[str, str, Any]] = []
    for key, frame in profiles.items():
        table, column = key if isinstance(key, tuple) else [*str(key).split(".", 1), ""][:2]
        if not hasattr(frame, "columns") or not hasattr(frame, "index"):
            raise TypeError(
                f"profile {table}.{column} is not a DataFrame of steps by element index"
            )
        if len(frame.columns) == 0:
            continue  # SimBench gives empty frames for tables a network lacks
        if (table, column) not in _PROFILES:
            known = ", ".join(f"{t}.{c}" for t, c in _PROFILES)
            raise ValueError(f"no profile for {table}.{column}; profiles are: {known}")
        frames.append((table, column, frame))
    if not frames:
        raise ValueError("the profiles give no steps: pass at least one non-empty DataFrame")
    steps = frames[0][2].index
    for table, column, frame in frames:
        if not frame.index.equals(steps):
            raise ValueError(
                f"profile {table}.{column} has other steps than {frames[0][0]}.{frames[0][1]}: "
                "every profile needs the same index"
            )
    S = len(steps)
    present = {kind: {e["id"] for e in model[kind]} for kind in ("loads", "generators", "sources")}
    update: dict[str, Any] = {}
    # Generators at the bus of a reference give their power; the reference holds the voltage.
    fused = _fused(model["links"])
    idle = {
        g["id"]: fused.get(g["node"], g["node"])
        for g in model["generators"]
        if g["id"] >= OFFSETS["gen"] and g["status"] and "control" not in g
    }
    shared = {s["id"] for s in model["sources"] if fused.get(s["node"], s["node"]) in idle.values()}

    def apply(kind: str, field: str, ids: np.ndarray, values: np.ndarray) -> None:
        entry = update.setdefault(kind, {"id": np.empty(0, np.int64)})
        new = ids[~np.isin(ids, entry["id"])]
        if len(new):
            entry["id"] = np.concatenate([entry["id"], new])
            for f, a in list(entry.items()):
                if f != "id":
                    entry[f] = np.concatenate([a, np.full((S, len(new)), np.nan)], axis=1)
        arr = entry.setdefault(field, np.full((S, len(entry["id"])), np.nan))
        pos, _ = _lookup(entry["id"], ids)
        arr[:, pos] = values

    for table, column, frame in frames:
        df = net.get(table)
        cols = np.asarray(frame.columns)
        if df is None:
            raise ValueError(f"profile {table}.{column}: the network has no {table} table")
        in_table = np.isin(cols, np.asarray(df.index))
        if not in_table.all():
            missing = cols[~in_table][0]
            raise ValueError(f"profile {table}.{column}: {table} has no index {_show(missing)}")
        values = np.asarray(frame.to_numpy(dtype=float))
        bad = ~np.isfinite(values)
        if bad.any():
            k, j = (int(x[0]) for x in np.nonzero(bad))
            raise ValueError(
                f"profile {table}.{column}: {table} {_show(cols[j])} "
                f"at step {_show(steps[k])} is not finite"
            )
        kind, field = _PROFILES[(table, column)]
        ids = element_id(table, cols.astype(np.int64))
        if column == "vm_pu":
            at_reference = np.isin(ids, [*idle, *shared])
            if at_reference.any():
                raise ValueError(
                    f"profile {table}.vm_pu: {table} {_show(cols[at_reference][0])} shares its bus "
                    "with another element that holds the voltage there"
                )
            if table == "gen":  # a slack generator is a source
                slack = np.isin(ids, list(present["sources"]))
                if slack.any():
                    apply("sources", "vm_pu", ids[slack], values[:, slack])
        keep = np.isin(ids, list(present[kind]))  # rows the conversion left out
        ids, values = ids[keep], values[:, keep]
        if not len(ids):
            continue
        if limits and (table, column) == ("sgen", "q_mvar"):
            values = _clipped(df.reindex(cols[keep]), values)
        if field in ("p_w", "q_var"):
            scaling = (
                df["scaling"].reindex(cols[keep]).to_numpy(dtype=float)
                if "scaling" in df.columns
                else np.ones(len(ids))
            )
            values = values * np.where(np.isfinite(scaling), scaling, 1.0) * 1e6
            if table == "storage":
                values = 0.0 - values
        apply(kind, field, ids, values)
    if "sources" in update:
        given = update.pop("sources")
        live = [s for s in model["sources"] if s["status"]]
        lid = np.array([s["id"] for s in live], dtype=np.int64)
        vm = np.array([s["u_ref_pu"] for s in live])[None, :].repeat(S, 0)
        va = np.array([s["angle_rad"] for s in live])[None, :].repeat(S, 0)
        pos, found = _lookup(given["id"], lid)
        for f, arr, conv in (("vm_pu", vm, 1.0), ("va_degree", va, math.pi / 180)):
            if f in given:
                src = given[f][:, pos] * conv
                arr[:] = np.where(found & np.isfinite(src), src, arr)
        update["sources"] = {"target": vm * np.exp(1j * va)}
    return steps, update
