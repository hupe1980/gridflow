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
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from . import Error, Grid

if TYPE_CHECKING:
    import pandas

__all__ = ["OFFSETS", "calc_sc", "element_id", "from_net", "run_timeseries", "runpp"]

_STRIDE = 10**9
OFFSETS: Mapping[str, int] = {
    "bus": 0,
    "line": 1 * _STRIDE,
    "trafo": 2 * _STRIDE,
    "switch": 3 * _STRIDE,
    "ext_grid": 4 * _STRIDE,
    "load": 5 * _STRIDE,
    "asymmetric_load": 6 * _STRIDE,
    "sgen": 7 * _STRIDE,
    "storage": 8 * _STRIDE,
    "shunt": 9 * _STRIDE,
    # A three-winding transformer is three transformers (hv, mv, lv) around a star node.
    "trafo3w": 10 * _STRIDE,
    "trafo3w_mv": 11 * _STRIDE,
    "trafo3w_lv": 12 * _STRIDE,
    "trafo3w_star": 13 * _STRIDE,
    "impedance": 14 * _STRIDE,
    # A ward is a constant-power load and a shunt.
    "ward": 15 * _STRIDE,
    "ward_z": 16 * _STRIDE,
    "motor": 17 * _STRIDE,
    # The extra node and line of a three-winding transformer with a negative star reactance,
    # and the shunts that keep its iron losses at the star node.
    "trafo3w_aux": 18 * _STRIDE,
    "trafo3w_line": 19 * _STRIDE,
    "trafo3w_shunt": 20 * _STRIDE,
    "trafo3w_aux_shunt": 21 * _STRIDE,
    # A generator holds its bus voltage; a slack generator is a source.
    "gen": 22 * _STRIDE,
    # An extended ward is a ward and a generator behind an impedance.
    "xward": 23 * _STRIDE,
    "xward_z": 24 * _STRIDE,
    "xward_node": 25 * _STRIDE,
    "xward_line": 26 * _STRIDE,
    "xward_gen": 27 * _STRIDE,
    # A DC line is a generator at each end.
    "dcline": 28 * _STRIDE,
    "dcline_to": 29 * _STRIDE,
    # The regulator of a transformer with a tap controller, by transformer index.
    "tap_control": 30 * _STRIDE,
}
"""The id offset per pandapower table: an element's gridflow id is offset + index."""

# In-service rows of these tables cannot be represented.
_UNSUPPORTED = (
    "asymmetric_sgen",
    "svc",
    "tcsc",
    "ssc",
    "vsc",
    "shunt_dc",
    "line_dc",
    "load_dc",
    "source_dc",
    "b2b_vsc",
)
# Nor can these in a short-circuit calculation.
_UNSUPPORTED_SC = ("ward", "xward", "dcline")
# pandapower's power flow holds an external grid's bus voltage exactly. runpp models it as a
# stiff source (well conditioned) whose internal voltage is corrected until the bus voltage is
# the set point.
_STIFF_SK_VA = 1e13
# How closely a held bus voltage meets its set point: ten times tighter than the solve.
_HOLD_PU = 1e-11
_VECTOR_GROUP = re.compile(r"^(YN|Y|D|ZN|Z)(yn|y|d|zn|z)(\d{1,2})?$")
_VECTOR_GROUP_3W = re.compile(r"^(YN|Y|D)0?(yn|y|d)(\d{1,2})?(yn|y|d)(\d{1,2})?$")
# Windings that turn the voltage by an odd multiple of 30 degrees against a star.
_ODD = ("d", "z", "zn")
# Reactance of the transformer in a star arm whose own reactance is negative; a line in
# series carries the rest.
_ARM_X = 0.1


def element_id(table: str, index: Any) -> Any:
    """The gridflow id of the element at ``index`` (an int or an array) of a pandapower table."""
    if table not in OFFSETS:
        raise ValueError(f"no gridflow id for table {table!r}; known: {', '.join(OFFSETS)}")
    if isinstance(index, (int, np.integer)):
        return OFFSETS[table] + int(index)
    return OFFSETS[table] + np.asarray(index, dtype=np.int64)


class _Reader:
    """The network's tables and the problems found while converting them."""

    def __init__(self, net: Mapping[str, Any]) -> None:
        self.net = net
        self.problems: list[dict[str, Any]] = []

    def problem(
        self, table: str, index: int | None, field: str | None, rule: str, message: str, fix: str
    ) -> None:
        self.problems.append(
            {
                "element": table,
                "id": index,
                "field": field,
                "rule": rule,
                "message": message,
                "fix": fix,
            }
        )

    def rows(self, table: str) -> pandas.DataFrame | None:
        df = self.net.get(table) if hasattr(self.net, "get") else None
        if df is None or not hasattr(df, "columns") or len(df) == 0:
            return None
        frame: pandas.DataFrame = df
        return frame

    def column(self, df: pandas.DataFrame, name: str, default: float = math.nan) -> np.ndarray:
        if name in df.columns:
            return np.asarray(df[name], dtype=float)  # None and pandas NA become NaN
        return np.full(len(df), default)

    def flags(self, df: pandas.DataFrame, name: str = "in_service") -> np.ndarray:
        if name not in df.columns:
            return np.ones(len(df), dtype=bool)
        return np.asarray(df[name].fillna(False).to_numpy(dtype=bool))

    def indices(self, table: str, df: pandas.DataFrame) -> list[int]:
        """The table's indices as ints; -1 (and a problem) where one is out of range."""
        raw = np.asarray(df.index.to_numpy(), dtype=float)
        ok = np.isfinite(raw) & (raw == np.round(raw)) & (raw >= 0) & (raw < _STRIDE)
        for i in (int(x) for x in np.flatnonzero(~ok)):
            self.problem(
                table,
                None,
                None,
                "index_range",
                f"{table} index {df.index[i]!r} is not an integer in [0, 10^9)",
                "renumber the table with integers below 10^9",
            )
        return [int(x) if good else -1 for x, good in zip(raw, ok, strict=True)]

    def finite(self, table: str, index: int, values: dict[str, float]) -> bool:
        bad = [k for k, v in values.items() if not math.isfinite(v)]
        for k in bad:
            self.problem(
                table,
                index,
                k,
                "not_finite",
                f"{table} {index}: {k} is not finite",
                f"give {k} a finite value or take the element out of service",
            )
        return not bad


_BRANCH_SWITCH = {"l": "line", "t": "trafo", "t3": "trafo3w"}


def _closed_sides(
    r: _Reader, bus_ok: dict[int, bool]
) -> tuple[dict[tuple[str, int, int], bool], list[dict[str, Any]]]:
    """Branch sides opened by line and transformer switches, and links for bus-bus switches."""
    sides: dict[tuple[str, int, int], bool] = {}
    links: list[dict[str, Any]] = []
    df = r.rows("switch")
    if df is None:
        return sides, links
    idx = r.indices("switch", df)
    bus = r.column(df, "bus")
    element = r.column(df, "element")
    closed = r.flags(df, "closed")
    z = r.column(df, "z_ohm", 0.0)
    kinds = df["et"].astype(str).to_numpy() if "et" in df.columns else np.full(len(df), "b")
    for k, i in enumerate(idx):
        if i < 0:
            continue
        b, e, et = int(bus[k]), int(element[k]), kinds[k]
        if et in _BRANCH_SWITCH:
            key = (_BRANCH_SWITCH[et], e, b)
            sides[key] = sides.get(key, True) and bool(closed[k])
        elif et == "b":
            if closed[k] and np.isfinite(z[k]) and z[k] > 0:
                r.problem(
                    "switch",
                    int(i),
                    "z_ohm",
                    "switch_impedance",
                    f"switch {i} is a closed bus-bus switch with an impedance of {z[k]} ohm",
                    "model the impedance as a line, or set z_ohm to 0",
                )
                continue
            links.append(
                {
                    "id": int(OFFSETS["switch"] + i),
                    "from": b,
                    "to": e,
                    "from_status": bool(closed[k] and bus_ok.get(b, False)),
                    "to_status": bool(closed[k] and bus_ok.get(e, False)),
                }
            )
        else:
            r.problem(
                "switch",
                int(i),
                "et",
                "unsupported_element",
                f"switch {i} at a {et!r} element",
                "only b, l, t and t3 switches are supported",
            )
    return sides, links


def _group(value: Any) -> str:
    """A vector group; empty without one, for which pandapower writes the text ``nan``."""
    text = value.strip() if isinstance(value, str) else ""
    return "" if text in ("nan", "None") else text


def _clock(shift: float) -> int | None:
    """The clock number of a phase shift in degrees; None when it is no multiple of 30."""
    c = shift / 30.0
    return round(c) % 12 if math.isfinite(c) and abs(c - round(c)) < 1e-9 else None


def _turned(degrees: float) -> float:
    """An angle between -180 and 180 degrees."""
    return (degrees + 180.0) % 360.0 - 180.0


def _split(shift: float, odd: bool | None = None) -> tuple[int, float]:
    """A phase shift in degrees as the nearest clock number, odd or even where the windings
    ask for one, and the rest."""
    if odd is None:
        number = round(shift / 30.0)
    else:
        number = 2 * round((shift / 30.0 - odd) / 2) + odd
    rest = shift - 30.0 * number
    return number % 12, rest if abs(rest) > 1e-9 else 0.0


def _given_shift(
    r: _Reader, table: str, i: int, field: str, shift: float, number: str | None
) -> float | None:
    """A phase shift in degrees; a blank one is that of the clock number ``number``, and
    without one a problem."""
    if math.isfinite(shift):
        return shift
    if number is not None:
        return 30.0 * int(number)
    r.problem(
        table,
        i,
        field,
        "not_finite",
        f"{table} {i} has neither a phase shift nor a clock number",
        f"give {field}, or a vector_group with clock numbers",
    )
    return None


def _windings(r: _Reader, i: int, group: Any, shift: float) -> tuple[str, str, int, float] | None:
    """The windings, the clock number and the remaining phase shift of a two-winding
    transformer."""

    def refuse(field: str, message: str, fix: str) -> None:
        r.problem("trafo", i, field, "vector_group", f"trafo {i}: {message}", fix)

    group = _group(group)
    if not group:
        known = _given_shift(r, "trafo", i, "shift_degree", shift, None)
        if known is None:
            return None
        number, rest = _split(known)
        return ("d" if number % 2 else "yn", "yn", number, rest)
    m = _VECTOR_GROUP.match(group)
    if m is None:
        refuse(
            "vector_group",
            f"vector group {group!r} is not supported",
            "use a Y, YN, D, Z or ZN winding on each side (e.g. Dyn5)",
        )
        return None
    hv, lv = m.group(1).lower(), m.group(2)
    if hv in ("z", "zn") and lv in ("z", "zn"):
        refuse("vector_group", f"{group} is zigzag on both sides", "make one side star or delta")
        return None
    known = _given_shift(r, "trafo", i, "shift_degree", shift, m.group(3))
    if known is None:
        return None
    shift = known
    given, clock = None if m.group(3) is None else int(m.group(3)) % 12, _clock(shift)
    if given is not None and clock is not None and given != clock:
        refuse(
            "shift_degree",
            f"shift_degree {shift} does not match vector group {group}",
            "make shift_degree 30 times the clock number",
        )
        return None
    odd = (hv in _ODD) != (lv in _ODD)
    if given is None:
        number, rest = _split(shift, None if clock is not None else odd)
    else:
        number, rest = given, 0.0 if clock is not None else _turned(shift - 30.0 * given)
    if odd != bool(number % 2):
        refuse(
            "vector_group",
            f"{group} cannot have clock number {number}",
            "use an odd clock number when exactly one side is delta or zigzag, else an even one",
        )
        return None
    return hv, lv, number, rest


def _windings_3w(
    r: _Reader, i: int, group: Any, shift_mv: float, shift_lv: float
) -> dict[str, tuple[str, str, int, float]] | None:
    """The windings, clock numbers and remaining phase shifts of the star equivalent's three
    transformers; the star node is at the high-voltage side's phase, 30 degrees behind it for a
    delta winding."""

    def refuse(message: str, fix: str) -> None:
        r.problem("trafo3w", i, "vector_group", "vector_group", f"trafo3w {i}: {message}", fix)

    group = _group(group)
    m = _VECTOR_GROUP_3W.match(group)
    numbers = (None, None) if m is None else (m.group(3), m.group(5))
    shifts = []
    if m is not None or not group:
        for side, value, number in zip(("mv", "lv"), (shift_mv, shift_lv), numbers, strict=True):
            known = _given_shift(r, "trafo3w", i, f"shift_{side}_degree", value, number)
            if known is None:
                return None
            shifts.append(known)
    if group:
        if m is None:
            refuse(
                f"vector group {group!r} is not supported",
                "use star and delta windings (e.g. YN0yn0d5)",
            )
            return None
        hv, kinds = m.group(1).lower(), (m.group(2), m.group(4))
    else:
        odd = [_split(x)[0] % 2 for x in shifts]
        hv, kinds = "yn", ("d" if odd[0] else "yn", "d" if odd[1] else "yn")
    split = []
    for kind, number, shift in zip(kinds, numbers, shifts, strict=True):
        odd_arm, clock = (hv == "d") != (kind == "d"), _clock(shift)
        if clock is not None and number is not None and int(number) % 12 != clock:
            refuse(
                f"{group} does not match shifts of {shift_mv} and {shift_lv} degrees",
                "make each shift 30 times the clock number",
            )
            return None
        if clock is not None:
            split.append((clock, 0.0))
        elif number is not None:
            split.append((int(number) % 12, _turned(shift - 30.0 * int(number))))
        else:
            split.append(_split(shift, odd_arm))
        if odd_arm != bool(split[-1][0] % 2):
            refuse(
                f"{group} cannot have clock number {split[-1][0]}",
                "use an odd clock number between star and delta, else an even one",
            )
            return None
    (mv, rest_mv), (lv, rest_lv) = split
    turn = 1 if hv == "d" else 0
    return {
        "hv": (hv, "yn", turn, 0.0),
        "mv": ("yn", kinds[0], (mv - turn) % 12, rest_mv),
        "lv": ("yn", kinds[1], (lv - turn) % 12, rest_lv),
    }


# What a tap table gives for the impedance.
_IMPEDANCE = ("vk_percent", "vkr_percent")
_IMPEDANCE_3W = tuple(f"{v}_{s}_percent" for s in ("hv", "mv", "lv") for v in ("vk", "vkr"))


class _Tap(NamedTuple):
    """An acting tap: positions, and the voltage one adds in percent at an angle in degrees;
    or, of an ideal phase shifter, the angle by which it turns its side ahead."""

    side: str
    pos: int
    nom: int
    lo: int
    hi: int
    percent: float
    degree: float
    ideal: float = 0.0

    def ratio(self) -> complex:
        """The tapped winding's voltage over its rated one."""
        step = self.percent / 100 * (self.pos - self.nom)
        return 1 + step * complex(
            math.cos(math.radians(self.degree)), math.sin(math.radians(self.degree))
        )


class _Taps:
    """The tap changers of a transformer table at their positions. pandapower 3: a tap acts on
    a named side, by tap changer type; a blank type is no tap changer (tables without the
    column: any). ``Ratio`` and ``Symmetrical`` add ``tap_step_percent`` at
    ``tap_step_degree``, ``Ideal`` turns by one or the other, and with ``tap_dependency_table``
    the row of ``trafo_characteristic_table`` gives ratio, angle and impedance."""

    def __init__(self, r: _Reader, table: str, df: pandas.DataFrame) -> None:
        def objects(name: str) -> Any:
            return df[name].to_numpy() if name in df.columns else [None] * len(df)

        def flags(name: str) -> Any:
            return r.flags(df, name) if name in df.columns else np.zeros(len(df), dtype=bool)

        self.table = table
        self.pos = [r.column(df, n) for n in ("tap_pos", "tap_neutral", "tap_min", "tap_max")]
        self.step = r.column(df, "tap_step_percent")
        self.degree = np.nan_to_num(r.column(df, "tap_step_degree", 0.0))
        self.side = objects("tap_side")
        self.has_type = "tap_changer_type" in df.columns
        self.type = objects("tap_changer_type")
        self.by_table = flags("tap_dependency_table")
        self.characteristic = r.column(df, "id_characteristic_table")
        # pandapower 2: phase shifters by a flag, impedances by spline characteristics.
        none = np.zeros(len(df), dtype=bool)
        self.shifter = none if self.has_type else flags("tap_phase_shifter")
        splines = "tap_dependency_table" not in df.columns
        self.spline = flags("tap_dependent_impedance") if splines else none
        self.second = [r.column(df, n) for n in ("tap2_pos", "tap2_neutral")]
        self.second_side, self.second_type = objects("tap2_side"), objects("tap2_changer_type")
        rows = r.net.get("trafo_characteristic_table")
        self.rows: dict[tuple[float, float], dict[str, float]] = {}
        if rows is not None and self.by_table.any():
            names = ("voltage_ratio", "angle_deg", *_IMPEDANCE, *_IMPEDANCE_3W)
            values = {n: r.column(rows, n) for n in names}
            keys = zip(r.column(rows, "id_characteristic"), r.column(rows, "step"), strict=True)
            for k, (number, step) in enumerate(keys):
                self.rows[float(number), float(step)] = {n: float(v[k]) for n, v in values.items()}

    @property
    def static(self) -> np.ndarray:
        """The rows whose position fixes a phase shift or a row of the tap table."""
        ideal = np.array([kind == "Ideal" for kind in self.type], dtype=bool)
        return np.asarray(self.by_table | self.shifter | ideal)

    def row(self, r: _Reader, k: int, i: int, impedance: tuple[str, ...]) -> dict[str, float]:
        """Ratio, angle and the ``impedance`` columns of the tap table at the position of row k;
        empty without one, or (with a problem) when the table does not have them."""
        if self.spline[k]:
            r.problem(
                self.table,
                i,
                "tap_dependent_impedance",
                "tap_table",
                f"{self.table} {i}: spline characteristics of the impedance are not supported",
                "use tap_dependency_table and trafo_characteristic_table",
            )
        if not self.by_table[k]:
            return {}
        columns = ("voltage_ratio", "angle_deg", *impedance)
        found = self.rows.get((float(self.characteristic[k]), float(self.pos[0][k])), {})
        values = {c: found.get(c, math.nan) for c in columns}
        if all(math.isfinite(v) for v in values.values()):
            return values
        r.problem(
            self.table,
            i,
            "id_characteristic_table",
            "tap_table",
            f"{self.table} {i}: trafo_characteristic_table has no complete row for tap_pos "
            f"{self.pos[0][k]:g}",
            f"add the position with {', '.join(columns)}, or set tap_dependency_table to False",
        )
        return {}

    def at(
        self, r: _Reader, k: int, i: int, sides: tuple[str, ...], row: dict[str, float]
    ) -> _Tap | None:
        """The acting tap of row k, whose values of the tap table are ``row``; None without
        one, or (with a problem) when it is not supported."""

        def refuse(field: str, rule: str, message: str, fix: str) -> None:
            r.problem(self.table, i, field, rule, f"{self.table} {i}: {message}", fix)

        second = self.second[0][k] - self.second[1][k]
        kind = self.second_type[k]
        if (
            math.isfinite(second)
            and second != 0
            and self.second_side[k] in sides
            and (not self.has_type or (isinstance(kind, str) and kind.strip() != ""))
        ):
            refuse(
                "tap2_pos",
                "second_tap",
                "a second tap changer is not supported",
                "set tap2_pos to tap2_neutral and fold its ratio into the rated voltage",
            )
        kind, step, side = self.type[k], float(self.step[k]), str(self.side[k])
        named = isinstance(kind, str) and kind.strip() != ""
        if side not in sides or not math.isfinite(self.pos[0][k]):
            return None
        if self.by_table[k]:
            if not row:
                return None
            # One step from the rated voltage to the row's.
            angle = math.radians(row["angle_deg"])
            added = row["voltage_ratio"] * complex(math.cos(angle), math.sin(angle)) - 1
            degree = math.degrees(math.atan2(added.imag, added.real))
            return _Tap(side, 1, 0, 0, 1, abs(added) * 100, degree)
        if not (named or not self.has_type):
            return None
        given = [float(p[k]) for p in self.pos]
        given = [v if math.isfinite(v) else given[0] for v in given]
        if kind == "Ideal" or self.shifter[k]:
            step, degree, off = float(np.nan_to_num(step)), self.degree[k], given[0] - given[1]
            half = off * step / 200
            if (step != 0 and degree != 0) or abs(half) > 1:
                refuse(
                    "tap_step_degree",
                    "phase_shifter",
                    "an ideal phase shifter turns by tap_step_degree or by tap_step_percent",
                    "give one of them, below 200 percent in all",
                )
                return None
            turn = off * degree if degree != 0 else math.degrees(2 * math.asin(half))
            return _Tap(side, 0, 0, 0, 0, 0.0, 0.0, float(turn))
        if named and kind not in ("Ratio", "Symmetrical", "Tabular"):
            refuse(
                "tap_changer_type",
                "phase_shifter",
                f"tap changer type {kind!r} is not supported",
                "use 'Ratio', 'Symmetrical' or 'Ideal', or a tap table",
            )
            return None
        if kind == "Tabular" or not math.isfinite(step):
            return None
        if any(v != round(v) for v in given):
            refuse(
                "tap_pos",
                "tap_position",
                "tap positions must be whole numbers",
                "round the tap positions",
            )
            return None
        pos, nom, lo, hi = (round(v) for v in given)
        # The range matters to a regulator only: it covers the position and the neutral one.
        lo, hi = min(lo, hi, nom, pos), max(lo, hi, nom, pos)
        return _Tap(side, pos, nom, lo, hi, step, _turned(float(self.degree[k])))


def _rebase(vk_percent: Any) -> Any:
    """How far the rating of a transformer is taken down so that vk_percent is below 100: the
    impedance vk·U²/S stays the same. Networks on a common base have such transformers."""
    return np.where(np.asarray(vk_percent) >= 100, np.asarray(vk_percent) / 99, 1.0)


def _apply_tap(t: dict[str, Any], side: str, tap: _Tap, kv: float) -> None:
    """Gives transformer ``t`` the tap at its side ``side``, of rated voltage ``kv``."""
    if tap.ideal:
        ahead = tap.ideal if side == "from" else -tap.ideal
        t["shift_deg"] = _turned(t.get("shift_deg", 0.0) + ahead)
    if tap.percent:
        lo, hi = (tap.hi, tap.lo) if tap.percent < 0 else (tap.lo, tap.hi)
        size = abs(tap.percent) / 100 * kv * 1e3
        t["tap"] = {"side": side, "pos": tap.pos, "min": lo, "max": hi, "nom": tap.nom}
        t["tap"] |= {"size_v": size} | ({"angle_deg": tap.degree} if tap.degree else {})


def _known_bus(
    r: _Reader, table: str, i: int, field: str, bus: int, bus_vn: dict[int, float]
) -> bool:
    if bus not in bus_vn:
        message = f"{table} {i}: {field} {bus} is not in the bus table"
        r.problem(table, i, field, "unknown_bus", message, "connect it to an existing bus")
    return bus in bus_vn


def _trafo3w(
    r: _Reader,
    doc: dict[str, Any],
    bus_vn: dict[int, float],
    live: Any,
    sides: dict[tuple[str, int, int], bool],
    losses: str,
    fault: _Fault | None,
) -> None:
    """Three-winding transformers as their star equivalent: the pairwise short-circuit
    voltages, each on the smaller rating of its pair, give the arms' impedances by half sums
    (IEC 60909-0:2016, 6.3.2), each arm a transformer between its bus and the star node. In a
    short-circuit model each pair carries its own correction factor (6.3.3)."""
    df = r.rows("trafo3w")
    if df is None:
        return
    names = ("hv", "mv", "lv")
    col = {
        n: r.column(df, n)
        for s in names
        for n in (f"{s}_bus", f"sn_{s}_mva", f"vn_{s}_kv", f"vk_{s}_percent", f"vkr_{s}_percent")
    }
    pfe, i0 = r.column(df, "pfe_kw", 0.0), r.column(df, "i0_percent", 0.0)
    shift = {s: r.column(df, f"shift_{s}_degree", 0.0) for s in ("mv", "lv")}
    groups = df["vector_group"].to_numpy() if "vector_group" in df.columns else [None] * len(df)
    sided = df["loss_side"].to_numpy() if "loss_side" in df.columns else [losses] * len(df)
    at_star = (
        r.flags(df, "tap_at_star_point")
        if "tap_at_star_point" in df.columns
        else np.zeros(len(df), dtype=bool)
    )
    taps, service = _Taps(r, "trafo3w", df), r.flags(df)
    for k, i in enumerate(r.indices("trafo3w", df)):
        if i < 0:
            continue
        # An out-of-service row that cannot be represented is left out, not refused.
        probe = r if service[k] else _Reader(r.net)
        need = {n: float(v[k]) for n, v in col.items()}
        if not probe.finite("trafo3w", i, need):
            continue
        before = len(probe.problems)
        windings = _windings_3w(probe, i, groups[k], shift["mv"][k], shift["lv"][k])
        row = taps.row(probe, k, i, _IMPEDANCE_3W)
        tap = None if fault else taps.at(probe, k, i, names, row)
        if sided[k] not in names:
            probe.problem(
                "trafo3w",
                i,
                "loss_side",
                "loss_side",
                f"trafo3w {i}: iron losses at {sided[k]!r}",
                "use hv, mv or lv",
            )
        # pandapower takes the impedance at the position in short circuits too.
        need |= row
        sn = [need[f"sn_{s}_mva"] for s in names]
        # Pairs hv-mv, mv-lv, hv-lv in per unit of 1 MVA.
        pairs = []
        for s, rating in zip(names, (min(sn[:2]), min(sn[1:]), min(sn[0], sn[2])), strict=True):
            vk, vkr = need[f"vk_{s}_percent"] / 100, need[f"vkr_{s}_percent"] / 100
            if not (rating > 0 and 0 <= vkr < vk):
                probe.problem(
                    "trafo3w",
                    i,
                    f"vk_{s}_percent",
                    "short_circuit_voltage",
                    f"trafo3w {i}: vk_{s}_percent and vkr_{s}_percent give no reactance",
                    "give vk_percent above vkr_percent, vkr_percent of at least 0, ratings above 0",
                )
                break
            z = complex(vkr, math.sqrt(vk**2 - vkr**2))
            if fault:
                low = {"hv": "mv", "mv": "lv", "lv": "lv"}[s]
                z *= fault.k_t(bus_vn.get(int(need[f"{low}_bus"]), math.inf), z.imag)
            pairs.append(z / rating)
        if len(pairs) == 3:
            hm, ml, hl = pairs
            arms = [(hm + hl - ml) / 2, (hm + ml - hl) / 2, (ml + hl - hm) / 2]
            if min(z.real for z in arms) < -1e-12:
                probe.problem(
                    "trafo3w",
                    i,
                    "vkr_hv_percent",
                    "negative_resistance",
                    f"trafo3w {i}: the star equivalent has a negative resistance",
                    "check vkr_hv_percent, vkr_mv_percent and vkr_lv_percent",
                )
        hv_bus = int(need["hv_bus"])
        _known_bus(probe, "trafo3w", i, "hv_bus", hv_bus, bus_vn)
        if windings is None or len(probe.problems) > before:
            continue
        star, vn_hv = OFFSETS["trafo3w_star"] + i, need["vn_hv_kv"]
        node = {"id": star, "u_rated_v": bus_vn[hv_bus] * 1e3}
        doc["nodes"].append(node)
        for s, rating, z in zip(names, sn, arms, strict=True):
            bus, v_star = int(need[f"{s}_bus"]), vn_hv
            arm_tap = tap if tap is not None and tap.side == s else None
            if arm_tap is not None and at_star[k] and arm_tap.percent:
                # The same ratio and angle by the turns on the star node's side.
                ratio = arm_tap.ratio()
                v_star = vn_hv / abs(ratio)
                turn = math.degrees(math.atan2(ratio.imag, ratio.real))
                arm_tap = arm_tap._replace(percent=0.0, ideal=turn)
            here = s == sided[k]
            p0 = float(pfe[k]) * 1e3 if here and math.isfinite(pfe[k]) else 0.0
            no_load = float(i0[k]) / 100 if here and math.isfinite(i0[k]) else 0.0
            no_load = max(no_load, p0 / (rating * 1e6))
            inner = star
            if z.imag <= 0:
                # At most one arm: the reactances of two arms add up to a pair's.
                rest = (z.imag - _ARM_X / rating) * v_star**2
                z = complex(z.real, _ARM_X / rating)
                inner, on = OFFSETS["trafo3w_aux"] + i, bool(service[k])
                doc["nodes"].append({**node, "id": inner})
                seq = {"r1_ohm": 0.0, "x1_ohm": rest, "r0_ohm": 0.0, "x0_ohm": rest, "c1_f": 0.0}
                line: dict[str, Any] = {
                    "id": OFFSETS["trafo3w_line"] + i,
                    "from": star,
                    "to": inner,
                }
                line |= {"length_m": 0.0, "from_status": on, "to_status": on}
                doc["lines"].append({**line, "sequence": seq})
                if no_load > 0:
                    g = p0 / (v_star * 1e3) ** 2 / 2
                    y = no_load * rating / v_star**2 / 2
                    b = -math.sqrt(max(y**2 - g**2, 0.0))
                    for name, at, sign in (
                        ("trafo3w_shunt", star, 1),
                        ("trafo3w_aux_shunt", inner, -1),
                    ):
                        g_b = {f"{n}{q}_s": sign * v for n, v in (("g", g), ("b", b)) for q in "10"}
                        shunt = {"id": OFFSETS[name] + i, "node": at, "status": on}
                        doc["shunts"].append({**shunt, **g_b})
            uk = z * rating
            resistance = max(uk.real, 0.0)
            end = bool(service[k] and live(bus) and sides.get(("trafo3w", i, bus), True))
            hv_side = s == "hv"
            w = windings[s]
            t: dict[str, Any] = {
                "id": OFFSETS["trafo3w" if hv_side else f"trafo3w_{s}"] + i,
                "from": bus if hv_side else inner,
                "to": inner if hv_side else bus,
                "u1_v": (need["vn_hv_kv"] if hv_side else v_star) * 1e3,
                "u2_v": (v_star if hv_side else need[f"vn_{s}_kv"]) * 1e3,
                "sn_va": rating * 1e6,
                "uk": math.hypot(resistance, uk.imag),
                "pk_w": resistance * rating * 1e6,
                "p0_w": p0,
                "i0": no_load,
                "winding_from": w[0],
                "winding_to": w[1],
                "clock": w[2],
                "shift_deg": w[3],
                "from_status": end if hv_side else bool(service[k]),
                "to_status": bool(service[k]) if hv_side else end,
            }
            if arm_tap is not None:
                _apply_tap(t, "from" if hv_side else "to", arm_tap, need[f"vn_{s}_kv"])
            doc["transformers"].append(t)


def _impedances(
    r: _Reader, doc: dict[str, Any], bus_vn: dict[int, float], live: Any, omega: float
) -> None:
    """Per-unit branches (on their own rating and the buses' voltage) as lines."""
    df = r.rows("impedance")
    if df is None:
        return
    z_names = ("rft_pu", "xft_pu", "rtf_pu", "xtf_pu")
    y_names = ("gf_pu", "bf_pu", "gt_pu", "bt_pu")
    col = {n: r.column(df, n) for n in ("from_bus", "to_bus", "sn_mva", *z_names)}
    col |= {n: r.column(df, n, 0.0) for n in y_names}
    zero = [r.column(df, n) for n in ("rft0_pu", "xft0_pu", "rtf0_pu", "xtf0_pu")]
    zero += [np.nan_to_num(r.column(df, n, 0.0)) for n in ("bf0_pu", "bt0_pu")]
    service = r.flags(df)
    for k, i in enumerate(r.indices("impedance", df)):
        if i < 0:
            continue
        probe = r if service[k] else _Reader(r.net)
        c = {n: float(v[k]) for n, v in col.items()}
        if not probe.finite("impedance", i, c):
            continue
        a, b = int(c["from_bus"]), int(c["to_bus"])
        g, b1 = c["gf_pu"], c["bf_pu"]
        if c["rft_pu"] != c["rtf_pu"] or c["xft_pu"] != c["xtf_pu"]:
            why, fix = "differs between its two directions", "give both directions the same values"
        elif g != c["gt_pu"] or b1 != c["bt_pu"]:
            why, fix = "has different shunts at its ends", "give both ends the same shunt"
        elif b1 < 0 or g < 0 or (g > 0 and b1 == 0):
            why, fix = "has a shunt a line cannot have", "model the shunt in the shunt table"
        elif bus_vn.get(a) != bus_vn.get(b):
            why, fix = "joins buses of different rated voltage", "use a transformer"
        elif c["sn_mva"] <= 0 or c["rft_pu"] < 0 or (c["rft_pu"] == 0 and c["xft_pu"] == 0):
            why, fix = "is zero or negative", "give sn_mva and the impedance positive values"
        else:
            why = fix = ""
        if why:
            message = f"impedance {i} {why}"
            probe.problem("impedance", i, None, "impedance", message, fix)
            continue
        if not _known_bus(probe, "impedance", i, "from_bus", a, bus_vn):
            continue
        base = bus_vn[a] ** 2 / c["sn_mva"]
        seq = {"r1_ohm": c["rft_pu"] * base, "x1_ohm": c["xft_pu"] * base}
        seq["c1_f"] = 2 * b1 / base / omega
        if b1 > 0:
            seq["tan1"] = g / b1
        z0 = [float(v[k]) for v in zero]
        if math.isfinite(sum(z0)) and z0[:2] == z0[2:4] and z0[4] == z0[5]:
            seq |= {"r0_ohm": z0[0] * base, "x0_ohm": z0[1] * base}
            seq["c0_f"] = 2 * z0[4] / base / omega
        line = {"id": OFFSETS["impedance"] + i, "from": a, "to": b, "sequence": seq}
        line["from_status"] = bool(service[k] and live(a))
        line["to_status"] = bool(service[k] and live(b))
        doc["lines"].append(line)


def _wards_and_motors(
    r: _Reader, doc: dict[str, Any], bus_vn: dict[int, float], live: Any, plants: list[_Plant]
) -> None:
    """Wards: a constant power and a constant impedance (its power at rated voltage);
    extended wards also a generator without active power behind an impedance, added to
    ``plants``. Motors: their electrical power at the given loading, constant."""

    def rows(table: str, names: tuple[str, ...]) -> Any:
        df = r.rows(table)
        if df is None:
            return
        col = {n: r.column(df, n, 1.0 if n == "scaling" else math.nan) for n in ("bus", *names)}
        service = r.flags(df)
        for k, i in enumerate(r.indices(table, df)):
            values = {n: float(v[k]) for n, v in col.items()}
            probe = r if service[k] else _Reader(r.net)
            if i >= 0 and probe.finite(table, i, values):
                bus = int(values["bus"])
                yield i, bus, bool(service[k] and live(bus)), values, probe

    parts = ("ps_mw", "qs_mvar", "pz_mw", "qz_mvar")
    for table, names in (("ward", parts), ("xward", (*parts, "r_ohm", "x_ohm", "vm_pu"))):
        for i, bus, status, v, probe in rows(table, names):
            if not _known_bus(probe, table, i, "bus", bus, bus_vn):
                continue
            load = {"id": OFFSETS[table] + i, "node": bus, "status": status}
            doc["loads"].append({**load, "p_w": v["ps_mw"] * 1e6, "q_var": v["qs_mvar"] * 1e6})
            y = 1 / bus_vn[bus] ** 2
            shunt = {"id": OFFSETS[f"{table}_z"] + i, "node": bus, "status": status}
            doc["shunts"].append({**shunt, "g1_s": v["pz_mw"] * y, "b1_s": -v["qz_mvar"] * y})
            if table == "ward":
                continue
            node = OFFSETS["xward_node"] + i
            doc["nodes"].append({"id": node, "u_rated_v": bus_vn[bus] * 1e3})
            line = {"id": OFFSETS["xward_line"] + i, "from": bus, "to": node}
            seq = {"r1_ohm": v["r_ohm"], "x1_ohm": v["x_ohm"], "c1_f": 0.0}
            doc["lines"].append(
                {**line, "sequence": seq, "from_status": status, "to_status": status}
            )
            plants.append(_Plant(table, "xward_gen", i, node, 0.0, v["vm_pu"], status))
    given = ("pn_mech_mw", "efficiency_percent", "loading_percent", "cos_phi", "scaling")
    for i, bus, status, v, probe in rows("motor", given):
        if not (0 < v["cos_phi"] <= 1 and v["efficiency_percent"] > 0):
            probe.problem(
                "motor",
                i,
                "cos_phi",
                "motor",
                f"motor {i}: cos_phi {v['cos_phi']}, efficiency {v['efficiency_percent']} %",
                "give cos_phi in (0, 1] and a positive efficiency",
            )
            continue
        p = v["pn_mech_mw"] / v["efficiency_percent"] * v["loading_percent"] * v["scaling"] * 1e6
        q = abs(p) * math.sqrt(1 / v["cos_phi"] ** 2 - 1)
        load = {"id": OFFSETS["motor"] + i, "node": bus, "status": status}
        doc["loads"].append({**load, "p_w": p, "q_var": q})


class _Fault(NamedTuple):
    """The conditions of a short-circuit calculation."""

    case: str
    tolerance: int

    def k_t(self, u_low_kv: float, x: float) -> float:
        """The correction factor of a network transformer of per-unit reactance ``x`` for
        maximum currents, 1 for minimum ones (IEC 60909-0:2016, 6.3.3)."""
        if self.case == "min":
            return 1.0
        c_max = 1.05 if self.tolerance == 6 and u_low_kv <= 1.0 else 1.10
        return 0.95 * c_max / (1 + 0.6 * x)


def _units(r: _Reader, fault: _Fault | None) -> dict[int, dict[str, Any]]:
    """The generators and motors that contribute to fault currents, by gridflow id: bus,
    service, rated power and short-circuit data. With ``fault`` those of its case, and what
    is missing or not modelled is refused; without, those whose data is complete."""
    out: dict[int, dict[str, Any]] = {}
    minimum = fault is not None and fault.case == "min"

    def unit(table: str, i: int, k: int, col: dict[str, np.ndarray]) -> dict[str, float] | None:
        """The row's values, if all are given; with ``fault`` refuses others."""
        v = {n: float(c[k]) for n, c in col.items()}
        given = all(map(math.isfinite, v.values()))
        if fault is None:
            return v if given else None
        before = len(r.problems)
        for n, x in v.items():
            least = n in ("bus", "rx", "rdss_ohm")
            if not (math.isfinite(x) and (x > 0 or (least and x == 0))):
                r.problem(
                    table,
                    i,
                    n,
                    "short_circuit_data",
                    f"{table} {i}: {n} {x:g} gives no short-circuit contribution",
                    f"give {n}, or take the element out of service",
                )
        return v if len(r.problems) == before else None

    def add(table: str, i: int, v: dict[str, float], sn_mva: float, data: dict[str, Any]) -> None:
        unit: dict[str, Any] = {"node": int(v["bus"]), "sn_va": sn_mva * 1e6}
        out[OFFSETS[table] + i] = {**unit, "short_circuit": data}

    def refuse(table: str, i: int, field: str, what: str, fix: str) -> None:
        if fault is not None:
            r.problem(table, i, field, "unsupported_element", f"{table} {i} {what}", fix)

    df = r.rows("gen")
    if df is not None:
        names = ("bus", "sn_mva", "vn_kv", "xdss_pu", "rdss_ohm", "cos_phi")
        col = {n: r.column(df, n) for n in names}
        station, raised = r.column(df, "power_station_trafo"), r.column(df, "pg_percent", 0.0)
        service = r.flags(df)
        for k, i in enumerate(r.indices("gen", df)):
            if i < 0 or not service[k]:
                continue
            if math.isfinite(station[k]):
                what, fix = "is part of a power station unit", "leave power_station_trafo blank"
                refuse("gen", i, "power_station_trafo", what, fix)
            if math.isfinite(raised[k]) and raised[k] != 0:
                what = "runs permanently above its rated voltage"
                refuse("gen", i, "pg_percent", what, "leave pg_percent blank")
            v = unit("gen", i, k, col)
            if v is None:
                continue
            base = v["vn_kv"] ** 2 / v["sn_mva"]
            data: dict[str, Any] = {"type": "synchronous", "xdss_pu": v["xdss_pu"]}
            data |= {"rx": v["rdss_ohm"] / (v["xdss_pu"] * base), "cos_phi": v["cos_phi"]}
            add("gen", i, v, v["sn_mva"], {**data, "u_rated_v": v["vn_kv"] * 1e3})
    df = r.rows("sgen")
    if df is not None:
        kinds = df["generator_type"].to_numpy() if "generator_type" in df.columns else None
        source = (
            r.flags(df, "current_source")
            if "current_source" in df.columns
            else np.ones(len(df), dtype=bool)
        )
        converter = {n: r.column(df, n) for n in ("bus", "sn_mva", "k")}
        machine = {n: r.column(df, n) for n in ("bus", "sn_mva", "lrc_pu", "rx")}
        service = r.flags(df)
        for k, i in enumerate(r.indices("sgen", df)):
            if i < 0 or not service[k]:
                continue
            kind = kinds[k] if kinds is not None else None
            if kind == "async_doubly_fed":
                what = "is a doubly fed asynchronous generator"
                refuse("sgen", i, "generator_type", what, "take it out of service")
            elif minimum:
                continue
            elif kind == "async":
                v = unit("sgen", i, k, machine)
                if v is not None:
                    data = {"type": "asynchronous", "lrc_pu": v["lrc_pu"], "rx": v["rx"]}
                    add("sgen", i, v, v["sn_mva"], data)
            elif source[k]:
                v = unit("sgen", i, k, converter)
                if v is not None:
                    add("sgen", i, v, v["sn_mva"], {"type": "converter", "k": v["k"]})
    df = r.rows("motor")
    if df is not None and not minimum:
        rated = ("pn_mech_mw", "efficiency_n_percent", "cos_phi_n", "lrc_pu", "rx", "vn_kv")
        col = {n: r.column(df, n) for n in ("bus", *rated)}
        service = r.flags(df)
        for k, i in enumerate(r.indices("motor", df)):
            v = unit("motor", i, k, col) if i >= 0 and service[k] else None
            if v is None:
                continue
            sn = v["pn_mech_mw"] / (v["efficiency_n_percent"] / 100 * v["cos_phi_n"])
            data = {"type": "asynchronous", "lrc_pu": v["lrc_pu"], "rx": v["rx"]}
            add("motor", i, v, sn, {**data, "u_rated_v": v["vn_kv"] * 1e3})
    return out


class _Plant(NamedTuple):
    """A row of ``table`` that holds a bus voltage, with its gridflow id under ``key``."""

    table: str
    key: str
    row: int
    bus: int
    p_w: float
    vm_pu: float
    on: bool
    limits_mvar: tuple[float, float] = (math.nan, math.nan)

    @property
    def id(self) -> int:
        return OFFSETS[self.key] + self.row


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


def _plants(r: _Reader, doc: dict[str, Any], live: Any, ideal: bool, limits: bool) -> list[_Plant]:
    """The rows of ``gen`` and ``dcline`` that hold a voltage; slack generators become
    sources at angle 0."""
    plants: list[_Plant] = []
    df = r.rows("gen")
    if df is not None:
        names = ("bus", "p_mw", "vm_pu", "scaling")
        col = {n: r.column(df, n, 1.0 if n == "scaling" else math.nan) for n in names}
        bounds = [r.column(df, n) for n in ("min_q_mvar", "max_q_mvar")]
        service = r.flags(df)
        slack = r.flags(df, "slack") if "slack" in df.columns else np.zeros(len(df), dtype=bool)
        for k, i in enumerate(r.indices("gen", df)):
            v = {n: float(c[k]) for n, c in col.items()}
            if i < 0 or (not service[k] and not all(map(math.isfinite, v.values()))):
                continue
            if not r.finite("gen", i, v):
                continue
            on = bool(service[k] and live(v["bus"]))
            if slack[k]:
                source: dict[str, Any] = {
                    "id": OFFSETS["gen"] + i,
                    "node": int(v["bus"]),
                    "status": on,
                }
                source |= {"u_ref_pu": v["vm_pu"], "angle_rad": 0.0}
                doc["sources"].append({**source, "sk_va": _STIFF_SK_VA} if ideal else source)
                continue
            p = v["p_mw"] * v["scaling"] * 1e6
            q = (float(bounds[0][k]), float(bounds[1][k]))
            plants.append(_Plant("gen", "gen", i, int(v["bus"]), p, v["vm_pu"], on, q))
    df = r.rows("dcline")
    if df is not None:
        ends = ("from_bus", "to_bus", "p_mw", "loss_percent", "loss_mw", "vm_from_pu", "vm_to_pu")
        col = {n: r.column(df, n, 0.0 if n[:4] == "loss" else math.nan) for n in ends}
        bounds = [r.column(df, f"{m}_q_{e}_mvar") for e in ("from", "to") for m in ("min", "max")]
        service = r.flags(df)
        for k, i in enumerate(r.indices("dcline", df)):
            v = {n: float(c[k]) for n, c in col.items()}
            if i < 0 or (not service[k] and not all(map(math.isfinite, v.values()))):
                continue
            if not r.finite("dcline", i, v):
                continue
            # The sending end takes its power from the grid, the receiving end delivers what
            # the losses leave.
            sent = abs(v["p_mw"])
            received = sent * (1 - v["loss_percent"] / 100) - v["loss_mw"]
            power = (-sent, received) if v["p_mw"] > 0 else (received, -sent)
            for e, (key, end) in enumerate((("dcline", "from"), ("dcline_to", "to"))):
                bus = int(v[f"{end}_bus"])
                q = (float(bounds[2 * e][k]), float(bounds[2 * e + 1][k]))
                on = bool(service[k] and live(bus))
                vm = v[f"vm_{end}_pu"]
                plants.append(_Plant("dcline", key, i, bus, power[e] * 1e6, vm, on, q))
    if limits:
        for table in ("gen", "sgen"):
            df = r.rows(table)
            if df is None or "reactive_capability_curve" not in df.columns:
                continue
            curved = r.flags(df, "reactive_capability_curve") & r.flags(df)
            for i in df.index[curved]:
                r.problem(
                    table,
                    int(i),
                    "reactive_capability_curve",
                    "capability_curve",
                    f"{table} {i} takes its reactive limits from a capability curve",
                    "give min_q_mvar and max_q_mvar, or leave enforce_q_lims off",
                )
    return plants


def _hold(r: _Reader, doc: dict[str, Any], plants: list[_Plant], ideal: bool, limits: bool) -> None:
    """Generators for the plants: each holds its bus voltage, within its reactive limits if
    ``limits``; one at the bus of a reference, which holds the voltage, gives its power."""
    fused = _fused(doc["links"])
    held: dict[int, tuple[float, str]] = {}
    angles: dict[int, float] = {}
    for s in doc["sources"]:
        if s["status"]:
            table = "gen" if s["id"] >= OFFSETS["gen"] else "ext_grid"
            index = s["id"] - OFFSETS[table]
            bus = fused.get(s["node"], s["node"])
            vm, other = held.setdefault(bus, (s["u_ref_pu"], f"{table} {index}"))
            angle = angles.setdefault(bus, s["angle_rad"])
            if ideal and (vm, angle) != (s["u_ref_pu"], s["angle_rad"]):
                r.problem(
                    table,
                    index,
                    "vm_pu",
                    "conflicting_set_points",
                    f"{table} {index} and {other} hold different voltages at one bus",
                    "give every element that holds a bus voltage the same set point",
                )
    references = set(held)
    for g in plants:
        generator: dict[str, Any] = {"id": g.id, "node": g.bus, "p_w": g.p_w, "status": g.on}
        bus = fused.get(g.bus, g.bus)
        if g.on:
            vm, other = held.setdefault(bus, (g.vm_pu, f"{g.table} {g.row}"))
            if abs(vm - g.vm_pu) > 1e-9:
                r.problem(
                    g.table,
                    g.row,
                    "vm_pu",
                    "conflicting_set_points",
                    f"{g.table} {g.row} holds {g.vm_pu} pu where {other} holds {vm} pu",
                    "give every element that holds a bus voltage the same set point",
                )
            if bus not in references:
                generator["control"] = {"mode": "voltage", "u_pu": vm}
                if limits:
                    for name, q in zip(("q_min_var", "q_max_var"), g.limits_mvar, strict=True):
                        if math.isfinite(q):
                            generator["control"][name] = q * 1e6
        doc["generators"].append(generator)


def _convert(
    net: Mapping[str, Any],
    *,
    ideal: bool = False,
    constant_power: bool = False,
    losses: str = "hv",
    limits: bool = False,
    fault: _Fault | None = None,
    batteries: bool = False,
    tap_control: bool = False,
) -> dict[str, Any]:
    """The network as a gridflow model. ``ideal``: external grids hold their bus voltage;
    ``limits``: reactive limits of generators apply (``enforce_q_lims``); ``fault``: the
    short-circuit model, without tap positions, corrected as the standard asks for;
    ``batteries``: storage carries its energy data; ``tap_control``: discrete tap controllers
    become regulators."""
    r = _Reader(net)
    for table in _UNSUPPORTED + (_UNSUPPORTED_SC if fault else ()):
        df = r.rows(table)
        if df is None:
            continue
        for k in (int(x) for x in np.flatnonzero(r.flags(df))):
            r.problem(
                table,
                int(df.index[k]),
                None,
                "unsupported_element",
                f"{table} {df.index[k]} cannot be represented in gridflow",
                "take it out of service or replace it by supported elements",
            )
    doc: dict[str, Any] = {"frequency_hz": float(net.get("f_hz", 50.0) or 50.0)}
    omega = 2 * math.pi * doc["frequency_hz"]

    buses = r.rows("bus")
    if buses is None:
        raise _error(
            [
                {
                    "element": "bus",
                    "id": None,
                    "field": None,
                    "rule": "empty",
                    "message": "the network has no buses",
                    "fix": "add buses",
                }
            ]
        )
    bus_idx = r.indices("bus", buses)
    vn = r.column(buses, "vn_kv")
    bus_service = r.flags(buses)
    bus_ok: dict[int, bool] = {}
    bus_vn: dict[int, float] = {}
    nodes = []
    for k, i in enumerate(bus_idx):
        if i < 0 or not r.finite("bus", i, {"vn_kv": vn[k]}):
            continue
        bus_ok[i], bus_vn[i] = bool(bus_service[k]), float(vn[k])
        nodes.append({"id": i, "u_rated_v": vn[k] * 1e3})
    doc["nodes"] = nodes

    def live(b: float) -> bool:
        return bool(bus_ok.get(int(b), False)) if math.isfinite(b) else False

    sides, links = _closed_sides(r, bus_ok)
    doc["links"] = links

    lines = []
    df = r.rows("line")
    if df is not None:
        idx = r.indices("line", df)
        c = {
            n: r.column(df, n)
            for n in (
                "from_bus",
                "to_bus",
                "length_km",
                "r_ohm_per_km",
                "x_ohm_per_km",
                "c_nf_per_km",
                "max_i_ka",
            )
        }
        g = r.column(df, "g_us_per_km", 0.0)
        hot = r.column(df, "endtemp_degree") if fault and fault.case == "min" else None
        df_ = r.column(df, "df", 1.0)
        par = r.column(df, "parallel", 1.0)
        zero = {n: r.column(df, n) for n in ("r0_ohm_per_km", "x0_ohm_per_km", "c0_nf_per_km")}
        service = r.flags(df)
        for k, i in enumerate(idx):
            if i < 0:
                continue
            need = {
                n: c[n][k]
                for n in (
                    "from_bus",
                    "to_bus",
                    "length_km",
                    "r_ohm_per_km",
                    "x_ohm_per_km",
                    "c_nf_per_km",
                )
            }
            if not service[k] and not all(math.isfinite(v) for v in need.values()):
                continue
            if not r.finite("line", i, need):
                continue
            n, length = par[k] if math.isfinite(par[k]) and par[k] > 0 else 1.0, need["length_km"]
            cap = need["c_nf_per_km"]
            seq: dict[str, float] = {
                "r1_ohm": need["r_ohm_per_km"] * length / n,
                "x1_ohm": need["x_ohm_per_km"] * length / n,
                "c1_f": cap * 1e-9 * length * n,
            }
            if hot is not None and service[k]:
                if not r.finite("line", i, {"endtemp_degree": float(hot[k])}):
                    continue
                # R at the end temperature (IEC 60909-0:2016, 7.1).
                seq["r1_ohm"] *= 1 + 0.004 * (hot[k] - 20)
            gk = g[k] if math.isfinite(g[k]) and not fault else 0.0
            if gk > 0:
                if cap <= 0:
                    r.problem(
                        "line",
                        i,
                        "g_us_per_km",
                        "conductance",
                        f"line {i} has a conductance but no capacitance",
                        "give c_nf_per_km, or set g_us_per_km to 0",
                    )
                    continue
                seq["tan1"] = gk * 1e-6 / (omega * cap * 1e-9)
            z = [zero[n_][k] for n_ in ("r0_ohm_per_km", "x0_ohm_per_km", "c0_nf_per_km")]
            if all(math.isfinite(v) for v in z):
                seq.update(
                    r0_ohm=z[0] * length / n,
                    x0_ohm=z[1] * length / n,
                    c0_f=z[2] * 1e-9 * length * n,
                )
            fb, tb = int(need["from_bus"]), int(need["to_bus"])
            line: dict[str, Any] = {
                "id": OFFSETS["line"] + i,
                "from": fb,
                "to": tb,
                "sequence": seq,
                "length_m": length * 1e3,
                "from_status": bool(service[k] and live(fb) and sides.get(("line", i, fb), True)),
                "to_status": bool(service[k] and live(tb) and sides.get(("line", i, tb), True)),
            }
            imax, d = c["max_i_ka"][k], df_[k] if math.isfinite(df_[k]) else 1.0
            if math.isfinite(imax) and imax > 0:
                line["i_rated_a"] = imax * 1e3 * d * n
            lines.append(line)
    doc["lines"] = lines

    trafos = []
    df = r.rows("trafo")
    if df is not None:
        idx = r.indices("trafo", df)
        num = {
            n: r.column(df, n)
            for n in (
                "hv_bus",
                "lv_bus",
                "sn_mva",
                "vn_hv_kv",
                "vn_lv_kv",
                "vk_percent",
                "vkr_percent",
            )
        }
        pfe, i0 = r.column(df, "pfe_kw", 0.0), r.column(df, "i0_percent", 0.0)
        shift = r.column(df, "shift_degree", 0.0)
        groups = df["vector_group"].to_numpy() if "vector_group" in df.columns else [None] * len(df)
        taps = _Taps(r, "trafo", df)
        par, der = r.column(df, "parallel", 1.0), r.column(df, "df", 1.0)
        service = r.flags(df)
        station = "power_station_unit"
        unit = r.flags(df, station) if fault and station in df.columns else None
        for k, i in enumerate(idx):
            if i < 0:
                continue
            need = {n: v[k] for n, v in num.items()}
            # An out-of-service row that cannot be represented is left out, not refused.
            probe = _Reader(net) if not service[k] else r
            if not probe.finite("trafo", i, need):
                continue
            before = len(probe.problems)
            w = _windings(probe, i, groups[k], shift[k])
            row = taps.row(probe, k, i, _IMPEDANCE)
            tap = None if fault else taps.at(probe, k, i, ("hv", "lv"), row)
            if math.isfinite(der[k]) and der[k] != 1.0:
                probe.problem(
                    "trafo",
                    i,
                    "df",
                    "derating",
                    f"trafo {i} has a derating factor of {der[k]}",
                    "fold the derating into sn_mva, or set df to 1",
                )
            if unit is not None and unit[k]:
                probe.problem(
                    "trafo",
                    i,
                    station,
                    "unsupported_element",
                    f"trafo {i} is part of a power station unit",
                    "set power_station_unit to False",
                )
            n = par[k] if math.isfinite(par[k]) and par[k] > 0 else 1.0
            # pandapower corrects the impedance at the position by the factor of the rated one.
            rated = need["vk_percent"] / 100, need["vkr_percent"] / 100
            need |= row
            vk, base = need["vk_percent"] / 100, float(_rebase(need["vk_percent"]))
            sn = need["sn_mva"] * 1e6 * n / base
            t: dict[str, Any] = {
                "id": OFFSETS["trafo"] + i,
                "from": int(need["hv_bus"]),
                "to": int(need["lv_bus"]),
                "u1_v": need["vn_hv_kv"] * 1e3,
                "u2_v": need["vn_lv_kv"] * 1e3,
                "sn_va": sn,
                "uk": vk / base,
                "pk_w": need["vkr_percent"] / 100 / base * sn,
                "p0_w": (pfe[k] if math.isfinite(pfe[k]) else 0.0) * 1e3 * n,
            }
            if fault:
                x = math.sqrt(max(rated[0] ** 2 - rated[1] ** 2, 0.0))
                k_t = fault.k_t(bus_vn.get(int(need["lv_bus"]), math.inf), x)
                t["uk"], t["pk_w"] = t["uk"] * k_t, t["pk_w"] * k_t
            # Iron losses above i0·sn leave no magnetising reactance; pandapower then takes
            # the magnetising branch as purely resistive, so i0 covers the losses.
            # pandapower takes the magnitude of i0_percent.
            magnetising = abs(i0[k] if math.isfinite(i0[k]) else 0.0) / 100 * base
            t["i0"] = max(magnetising, t["p0_w"] / sn)
            if w is None or len(probe.problems) > before:
                continue
            t["winding_from"], t["winding_to"], t["clock"], t["shift_deg"] = w
            if tap is not None:
                side = "to" if tap.side == "lv" else "from"
                _apply_tap(t, side, tap, need[f"vn_{tap.side}_kv"])
            hv, lv = t["from"], t["to"]
            t["from_status"] = bool(service[k] and live(hv) and sides.get(("trafo", i, hv), True))
            t["to_status"] = bool(service[k] and live(lv) and sides.get(("trafo", i, lv), True))
            trafos.append(t)
    doc["transformers"], doc["shunts"] = trafos, []
    _trafo3w(r, doc, bus_vn, live, sides, losses, fault)
    if fault:
        # The equivalent voltage source drives magnitudes only (IEC 60909-0:2016): phase
        # shifts are left out, as in pandapower.
        for t in trafos:
            t |= {"winding_from": "yn", "winding_to": "yn", "clock": 0, "shift_deg": 0.0}
    _impedances(r, doc, bus_vn, live, omega)

    sources = []
    df = r.rows("ext_grid")
    if df is not None:
        idx = r.indices("ext_grid", df)
        bus, vm, va = (
            r.column(df, "bus"),
            r.column(df, "vm_pu", 1.0),
            r.column(df, "va_degree", 0.0),
        )
        case = fault.case if fault else "max"
        sk, rx = r.column(df, f"s_sc_{case}_mva"), r.column(df, f"rx_{case}")
        service = r.flags(df)
        for k, i in enumerate(idx):
            if i < 0 or not r.finite(
                "ext_grid", int(i), {"bus": bus[k], "vm_pu": vm[k], "va_degree": va[k]}
            ):
                continue
            s: dict[str, Any] = {
                "id": OFFSETS["ext_grid"] + int(i),
                "node": int(bus[k]),
                "u_ref_pu": vm[k],
                "angle_rad": math.radians(va[k]),
                "status": bool(service[k] and live(bus[k])),
            }
            if fault:
                given = {f"s_sc_{case}_mva": float(sk[k]), f"rx_{case}": float(rx[k])}
                if service[k] and not r.finite("ext_grid", int(i), given):
                    continue
                s |= {"u_ref_pu": 1.0, "angle_rad": 0.0}
                if service[k]:
                    s |= {"sk_va": sk[k] * 1e6, "rx_ratio": rx[k]}
            elif ideal:
                s["sk_va"] = _STIFF_SK_VA
            elif math.isfinite(sk[k]) and sk[k] > 0:
                s["sk_va"] = sk[k] * 1e6
                if math.isfinite(rx[k]) and rx[k] > 0:
                    s["rx_ratio"] = rx[k]
            sources.append(s)
    doc["sources"] = sources
    if fault:
        units = _units(r, fault)
        doc["loads"], doc["shunts"] = [], []
        doc["generators"] = [
            {"id": i, "p_w": 0.0, "status": live(u["node"]), **u} for i, u in units.items()
        ]
        if r.problems:
            raise _error(r.problems)
        return doc
    plants = _plants(r, doc, live, ideal, limits)

    loads: list[dict[str, Any]] = []
    gens: list[dict[str, Any]] = []
    for table, out, kind in (
        ("load", loads, "zip"),
        ("storage", gens, "power"),
        ("sgen", gens, "power"),
    ):
        df = r.rows(table)
        if df is None:
            continue
        idx = r.indices(table, df)
        bus, p, q = r.column(df, "bus"), r.column(df, "p_mw"), r.column(df, "q_mvar", 0.0)
        scaling = r.column(df, "scaling", 1.0)
        service = r.flags(df)
        if limits and table == "sgen":
            q = _clipped(df, q)
        if table == "storage":  # positive power charges it; a generator's discharges
            p, q = 0.0 - p, 0.0 - q
        shares: list[np.ndarray] | None = None
        if kind == "zip":
            shares = [
                r.column(df, n, math.nan)
                for n in (
                    "const_z_p_percent",
                    "const_i_p_percent",
                    "const_z_q_percent",
                    "const_i_q_percent",
                )
            ]
            if "const_z_p_percent" not in df.columns:  # pandapower 2: one share for p and q
                zs, cs = r.column(df, "const_z_percent", 0.0), r.column(df, "const_i_percent", 0.0)
                shares = [zs, cs, zs, cs]
            shares = [np.where(np.isfinite(s), s, 0.0) for s in shares]
        types = (
            df["type"].astype(str).to_numpy()
            if (kind == "zip" and "type" in df.columns)
            else np.full(len(df), "wye")
        )
        for k, i in enumerate(idx):
            if i < 0:
                continue
            if not r.finite(
                table, i, {"bus": bus[k], "p_mw": p[k], "q_mvar": q[k], "scaling": scaling[k]}
            ):
                continue
            e: dict[str, Any] = {
                "id": OFFSETS[table] + i,
                "node": int(bus[k]),
                "p_w": p[k] * scaling[k] * 1e6,
                "q_var": q[k] * scaling[k] * 1e6,
                "status": bool(service[k] and live(bus[k])),
            }
            if shares is not None and not constant_power:
                zp, ip, zq, iq = (s[k] for s in shares)
                if zp == zq and ip == iq and zp + ip in (0, 100) and 0 in (zp, ip):
                    if zp == 100:
                        e["model"] = "impedance"
                    elif ip == 100:
                        e["model"] = "current"
                elif service[k]:
                    r.problem(
                        table,
                        i,
                        "const_z_p_percent",
                        "mixed_zip",
                        f"{table} {i} mixes constant power, current and impedance",
                        "split it into one load per share",
                    )
                    continue
            if types[k] == "delta":  # any other type is a description
                e["connection"] = "delta"
            out.append(e)

    df = r.rows("asymmetric_load")
    if df is not None:
        idx = r.indices("asymmetric_load", df)
        bus, scaling = r.column(df, "bus"), r.column(df, "scaling", 1.0)
        ps = [r.column(df, f"p_{ph}_mw", 0.0) for ph in "abc"]
        qs = [r.column(df, f"q_{ph}_mvar", 0.0) for ph in "abc"]
        types = (
            df["type"].astype(str).to_numpy() if "type" in df.columns else np.full(len(df), "wye")
        )
        service = r.flags(df)
        for k, i in enumerate(idx):
            if i < 0:
                continue
            given = {f"p_{ph}_mw": ps[j][k] for j, ph in enumerate("abc")}
            given |= {f"q_{ph}_mvar": qs[j][k] for j, ph in enumerate("abc")}
            if not r.finite("asymmetric_load", i, {"bus": bus[k], "scaling": scaling[k], **given}):
                continue
            e = {
                "id": OFFSETS["asymmetric_load"] + i,
                "node": int(bus[k]),
                "phases": ["a", "b", "c"],
                "p_w": [ps[j][k] * scaling[k] * 1e6 for j in range(3)],
                "q_var": [qs[j][k] * scaling[k] * 1e6 for j in range(3)],
                "status": bool(service[k] and live(bus[k])),
            }
            if types[k] == "delta":
                e["connection"] = "delta"
            loads.append(e)
    doc["loads"], doc["generators"] = loads, gens

    shunts = doc["shunts"]
    df = r.rows("shunt")
    if df is not None:
        idx = r.indices("shunt", df)
        bus, p, q = r.column(df, "bus"), r.column(df, "p_mw", 0.0), r.column(df, "q_mvar", 0.0)
        vk, step = r.column(df, "vn_kv"), r.column(df, "step", 1.0)
        service = r.flags(df)
        for k, i in enumerate(idx):
            if i < 0:
                continue
            v = (
                vk[k]
                if math.isfinite(vk[k])
                else (bus_vn.get(int(bus[k]), math.nan) if math.isfinite(bus[k]) else math.nan)
            )
            if not r.finite(
                "shunt",
                i,
                {"bus": bus[k], "p_mw": p[k], "q_mvar": q[k], "vn_kv": float(v), "step": step[k]},
            ):
                continue
            # Consumption S = p + jq at the rated voltage: y = conj(S) / vn².
            y = step[k] * 1e6 / (v * 1e3) ** 2
            shunts.append(
                {
                    "id": OFFSETS["shunt"] + i,
                    "node": int(bus[k]),
                    "g1_s": p[k] * y,
                    "b1_s": -q[k] * y,
                    "status": bool(service[k] and live(bus[k])),
                }
            )
    _wards_and_motors(r, doc, bus_vn, live, plants)
    _hold(r, doc, plants, ideal, limits)
    if batteries:
        _batteries(r, doc)
    if tap_control:
        _tap_control(r, doc, bus_vn)

    if r.problems:
        raise _error(r.problems)
    return doc


def _batteries(r: _Reader, doc: dict[str, Any]) -> None:
    """The energy data of ``storage`` rows in service: the range ``min_e_mwh`` to
    ``max_e_mwh``, ``soc_percent``, and the limits of ``p_mw`` (positive charges), else the
    rated power."""
    df = r.rows("storage")
    if df is None:
        return
    most, least = r.column(df, "max_e_mwh"), r.column(df, "min_e_mwh", 0.0)
    soc = r.column(df, "soc_percent")
    sn = r.column(df, "sn_mva")
    charge, discharge = r.column(df, "max_p_mw"), 0.0 - r.column(df, "min_p_mw")
    generators = {g["id"]: g for g in doc["generators"]}
    service = r.flags(df)
    for k, i in enumerate(r.indices("storage", df)):
        g = generators.get(OFFSETS["storage"] + i) if i >= 0 else None
        if g is None or not service[k] or not (0 < most[k] < math.inf):
            continue
        low = least[k] if math.isfinite(least[k]) else 0.0
        if not 0 <= low < most[k]:
            message = f"storage {i}: min_e_mwh {low} is not between 0 and max_e_mwh {most[k]}"
            fix = "give the lowest energy content, below max_e_mwh"
            r.problem("storage", i, "min_e_mwh", "out_of_range", message, fix)
            continue
        store = {"energy_wh": most[k] * 1e6, "soc_min": low / most[k]}
        if math.isfinite(soc[k]):
            # The bounds are quotients too: equal up to rounding is equal.
            store["soc"] = min(max(soc[k] / 100, store["soc_min"]), 1.0)
            if abs(store["soc"] - soc[k] / 100) > 1e-9:
                message = f"storage {i}: soc_percent {soc[k]} is outside its energy range"
                fix = "give a state of charge from min_e_mwh / max_e_mwh to 100 percent"
                r.problem("storage", i, "soc_percent", "out_of_range", message, fix)
                continue
        elif store["soc_min"] > 0.5:
            message = f"storage {i}: soc_percent is blank"
            fix = "give the state of charge in percent of max_e_mwh"
            r.problem("storage", i, "soc_percent", "not_finite", message, fix)
            continue
        for name, limit in (("charge_max_w", charge[k]), ("discharge_max_w", discharge[k])):
            given = limit if math.isfinite(limit) else sn[k]
            if math.isfinite(given):
                store[name] = max(given, 0.0) * 1e6
        g["storage"] = store


# Controllers besides DiscreteTapControl that act on transformers.
_OTHER_TAP_CONTROL = {"TrafoController", "VmSetTapControl", "TapDependentImpedance"}


def _tap_control(r: _Reader, doc: dict[str, Any], bus_vn: dict[int, float]) -> None:
    """pandapower's ``DiscreteTapControl`` objects as regulators. Left out, as their control
    does nothing: transformers that are missing or out of service, and those with an external
    grid at the controlled bus. Controllers that do not act on transformers are ignored."""
    df = r.rows("controller")
    if df is None:
        return
    transformers = {t["id"] - OFFSETS["trafo"]: t for t in doc["transformers"]}
    grids = r.rows("ext_grid")
    working: dict[str, set[Any]] = {}
    for table in ("trafo", "trafo3w"):
        rows = r.rows(table)
        working[table] = set() if rows is None else set(rows.index[r.flags(rows)])
    rows = r.rows("trafo")
    static = set() if rows is None else set(rows.index[_Taps(r, "trafo", rows).static])
    held = set() if grids is None else set(r.column(grids, "bus")[r.flags(grids)])
    regulators: dict[int, dict[str, Any]] = {}
    for index, control in zip(df.index[r.flags(df)], df["object"][r.flags(df)], strict=True):

        def refuse(
            rule: str, message: str, fix: str, index: int = int(index), field: str = "object"
        ) -> None:
            r.problem("controller", index, field, rule, f"controller {index} {message}", fix)

        kind = type(control).__name__
        tapped = bool(_OTHER_TAP_CONTROL & {c.__name__ for c in type(control).__mro__})
        if kind != "DiscreteTapControl" and not tapped:
            continue
        # pandapower 2 names the table and the index differently.
        element = str(getattr(control, "element", None) or getattr(control, "trafotable", "trafo"))
        ids = getattr(control, "element_index", None)
        ids = getattr(control, "tid", None) if ids is None else ids
        if ids is not None:
            ids = [int(i) for i in np.atleast_1d(ids) if int(i) in working.get(element, ())]
            if not ids:
                continue
        if kind != "DiscreteTapControl" or ids is None:
            refuse(
                "unsupported_element",
                f"is a {kind}",
                "use a DiscreteTapControl, or take it out of service",
            )
            continue
        if element != "trafo":
            refuse(
                "unsupported_element",
                f"regulates a {element}",
                "only two-winding transformers can be regulated",
            )
            continue
        low, high = float(control.vm_lower_pu), float(control.vm_upper_pu)
        if not 0 < low < high < math.inf:
            refuse(
                "out_of_range", f"has the band {low} to {high} pu", "give vm_lower_pu < vm_upper_pu"
            )
            continue
        side = "from" if control.side == "hv" else "to"
        for i in ids:
            t = transformers.get(i)
            if t is None or t[side] in held:
                continue
            tap = t.get("tap")
            if i in static or (tap or {}).get("angle_deg"):
                refuse(
                    "phase_shifter",
                    f"regulates trafo {i}, whose tap shifts the phase or has a tap table",
                    "regulate ratio taps only, or take the controller out of service",
                )
            elif tap is None or tap["min"] == tap["max"]:
                refuse(
                    "no_tap_changer",
                    f"regulates trafo {i}, which has no tap changer with a range",
                    "give tap_changer_type, tap_pos, tap_min, tap_max and tap_step_percent",
                )
            elif i in regulators:
                refuse(
                    "conflicting_controllers",
                    f"regulates trafo {i}, as another controller does",
                    "leave one controller per transformer in service",
                )
            else:
                vn = bus_vn[t[side]] * 1e3
                regulators[i] = {
                    "id": OFFSETS["tap_control"] + i,
                    "transformer": t["id"],
                    "side": side,
                    "u_set_v": (low + high) / 2 * vn,
                    "u_band_v": (high - low) * vn,
                }
    doc["regulators"] = list(regulators.values())


def _clipped(df: pandas.DataFrame, q: np.ndarray) -> np.ndarray:
    """Reactive powers (one per row of ``df``, last axis) within the rows' limits."""
    for name, clip in (("min_q_mvar", np.maximum), ("max_q_mvar", np.minimum)):
        if name in df.columns:
            bound = df[name].to_numpy(dtype=float)
            q = np.where(np.isfinite(bound), clip(q, bound), q)
    return q


def _error(problems: list[dict[str, Any]]) -> Error:
    """One error for all problems; the message names each table and rule once."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for p in problems:
        groups.setdefault((p["element"], p["rule"]), []).append(p)
    parts = [
        g[0]["message"] if len(g) == 1 else f"{g[0]['message']} (and {len(g) - 1} more {t} rows)"
        for (t, _), g in groups.items()
    ]
    head = "; ".join(parts[:5]) + (f"; {len(parts) - 5} more kinds" if len(parts) > 5 else "")
    error = Error(f"the pandapower network cannot be converted: {head}")
    error.kind = "invalid"
    error.problems = problems
    return error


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
    doc = _convert(net, limits=enforce_q_lims, batteries=True, tap_control=tap_control)
    units = _units(_Reader(net), None)
    for e in (*doc["loads"], *doc["generators"]):
        if e["id"] in units:
            e.update({k: units[e["id"]][k] for k in ("sn_va", "short_circuit")})
    return Grid.from_json(json.dumps(doc))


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
    try:
        model = _convert(
            net, ideal=True, constant_power=constant_power, losses=losses, limits=limits
        )
        grid = Grid.from_json(json.dumps(model))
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
        model = _convert(net, fault=_Fault(case, lv_tol_percent))
        machines = [
            g["node"]
            for g in model["generators"]
            if g["status"] and g["short_circuit"]["type"] == "synchronous"
        ]
        nodes = list(dict.fromkeys([*(int(b) for b in index), *machines]))
        three = fault == "3ph"
        # pandapower puts the fault impedance in each phase; between two phases it is twice.
        z = 1.0 if three else 2.0
        t = Grid.from_json(json.dumps(model)).short_circuit(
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
                raise _error([problem])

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
        * np.exp(1j * math.radians(30 * t["clock"] + t["shift_deg"]))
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
            # The rating in the grid may be lower (`_rebase`).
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
    model = _convert(net, ideal=True, limits=enforce_q_lims)
    steps, update = _profiles(net, profiles, model, enforce_q_lims)
    grid = Grid.from_json(json.dumps(model))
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
