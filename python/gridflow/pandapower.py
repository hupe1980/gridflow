"""pandapower networks: load one as a :class:`gridflow.Grid`, or run gridflow's power flow
in place of pandapower's and read pandapower's result tables.

    >>> import gridflow, gridflow.pandapower as gpp  # doctest: +SKIP
    >>> grid = gridflow.Grid.from_pandapower(net)  # doctest: +SKIP
    >>> gpp.runpp(net); net.res_bus.vm_pu.min()  # doctest: +SKIP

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
from typing import TYPE_CHECKING, Any

import numpy as np

from . import Error, Grid

if TYPE_CHECKING:
    import pandas

__all__ = ["OFFSETS", "element_id", "from_net", "runpp"]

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
}
"""The id offset per pandapower table: an element's gridflow id is offset + index."""

# In-service rows of these tables cannot be represented.
_UNSUPPORTED = (
    "gen",
    "motor",
    "ward",
    "xward",
    "impedance",
    "trafo3w",
    "dcline",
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
# pandapower's power flow holds an external grid's bus voltage exactly. runpp models it as a
# stiff source (well conditioned) whose internal voltage is corrected until the bus voltage is
# the set point.
_STIFF_SK_VA = 1e13
_VECTOR_GROUP = re.compile(r"^(YN|Y|D)(yn|y|d)(\d{1,2})$")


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
        if et in ("l", "t"):
            key = ("line" if et == "l" else "trafo", e, b)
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
                "only b, l and t switches are supported",
            )
    return sides, links


def _windings(r: _Reader, i: int, group: Any, shift: float) -> tuple[str, str, int] | None:
    clock_from_shift = None
    if math.isfinite(shift):
        c = shift / 30.0
        if c == round(c):
            clock_from_shift = round(c) % 12
    if isinstance(group, str) and group.strip():
        m = _VECTOR_GROUP.match(group.strip())
        if m is None:
            r.problem(
                "trafo",
                i,
                "vector_group",
                "vector_group",
                f"trafo {i}: vector group {group!r} is not supported (zigzag or unknown)",
                "use a Y, YN or D winding on each side (e.g. Dyn5)",
            )
            return None
        hv, lv, clock = m.group(1).lower(), m.group(2), int(m.group(3)) % 12
        if clock_from_shift is not None and clock_from_shift != clock:
            r.problem(
                "trafo",
                i,
                "shift_degree",
                "vector_group",
                f"trafo {i}: shift_degree {shift} does not match vector group {group}",
                "make shift_degree 30 times the clock number",
            )
            return None
        if (hv == "d") == (lv == "d") and clock % 2:
            r.problem(
                "trafo",
                i,
                "vector_group",
                "vector_group",
                f"trafo {i}: {group} has an odd clock between like windings",
                "use a clock number possible for the windings",
            )
            return None
        return hv, lv, clock
    if clock_from_shift is None:
        r.problem(
            "trafo",
            i,
            "shift_degree",
            "vector_group",
            f"trafo {i}: shift_degree {shift} is not a multiple of 30",
            "give a vector group, or a shift of 30 times a clock number",
        )
        return None
    clock = clock_from_shift
    return ("d", "yn", clock) if clock % 2 else ("yn", "yn", clock)


def _convert(
    net: Mapping[str, Any], *, ideal: bool = False, constant_power: bool = False
) -> dict[str, Any]:
    r = _Reader(net)
    for table in _UNSUPPORTED:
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
            gk = g[k] if math.isfinite(g[k]) else 0.0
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
        tap = {
            n: r.column(df, n)
            for n in ("tap_pos", "tap_neutral", "tap_min", "tap_max", "tap_step_percent")
        }
        tap_deg = r.column(df, "tap_step_degree", 0.0)
        tap_side = df["tap_side"].to_numpy() if "tap_side" in df.columns else [None] * len(df)
        tap_type = (
            df["tap_changer_type"].to_numpy()
            if "tap_changer_type" in df.columns
            else [None] * len(df)
        )
        tap_table = (
            r.flags(df, "tap_dependency_table")
            if "tap_dependency_table" in df.columns
            else np.zeros(len(df), dtype=bool)
        )
        par, der = r.column(df, "parallel", 1.0), r.column(df, "df", 1.0)
        service = r.flags(df)
        for k, i in enumerate(idx):
            if i < 0:
                continue
            need = {n: v[k] for n, v in num.items()}
            # An out-of-service row that cannot be represented is left out, not refused.
            probe = _Reader(net) if not service[k] else r
            if not probe.finite("trafo", i, need):
                continue
            w = _windings(probe, i, groups[k], shift[k])
            if math.isfinite(der[k]) and der[k] != 1.0:
                probe.problem(
                    "trafo",
                    i,
                    "df",
                    "derating",
                    f"trafo {i} has a derating factor of {der[k]}",
                    "fold the derating into sn_mva, or set df to 1",
                )
                w = None
            n = par[k] if math.isfinite(par[k]) and par[k] > 0 else 1.0
            sn = need["sn_mva"] * 1e6 * n
            t: dict[str, Any] = {
                "id": OFFSETS["trafo"] + i,
                "from": int(need["hv_bus"]),
                "to": int(need["lv_bus"]),
                "u1_v": need["vn_hv_kv"] * 1e3,
                "u2_v": need["vn_lv_kv"] * 1e3,
                "sn_va": sn,
                "uk": need["vk_percent"] / 100,
                "pk_w": need["vkr_percent"] / 100 * sn,
                "p0_w": (pfe[k] if math.isfinite(pfe[k]) else 0.0) * 1e3 * n,
            }
            # Iron losses above i0·sn leave no magnetising reactance; pandapower then takes
            # the magnetising branch as purely resistive, so i0 covers the losses.
            t["i0"] = max((i0[k] if math.isfinite(i0[k]) else 0.0) / 100, t["p0_w"] / sn)
            if math.isfinite(tap["tap_pos"][k]) and math.isfinite(tap["tap_step_percent"][k]):
                ttype = tap_type[k]
                if (
                    tap_table[k]
                    or (isinstance(ttype, str) and ttype not in ("Ratio",))
                    or (math.isfinite(tap_deg[k]) and tap_deg[k] != 0)
                ):
                    probe.problem(
                        "trafo",
                        i,
                        "tap_changer_type",
                        "phase_shifter",
                        f"trafo {i}: only ratio taps without tables are supported",
                        "use a ratio tap changer (tap_changer_type 'Ratio')",
                    )
                    w = None
                else:
                    vals = [tap[n_][k] for n_ in ("tap_pos", "tap_neutral", "tap_min", "tap_max")]
                    vals = [v if math.isfinite(v) else vals[0] for v in vals]
                    if any(v != round(v) for v in vals):
                        probe.problem(
                            "trafo",
                            i,
                            "tap_pos",
                            "tap_position",
                            f"trafo {i}: tap positions must be whole numbers",
                            "round the tap positions",
                        )
                        w = None
                    else:
                        pos, nom, lo, hi = (round(v) for v in vals)
                        lo, hi = min(lo, hi), max(lo, hi)
                        step = tap["tap_step_percent"][k]
                        side = "to" if str(tap_side[k]) == "lv" else "from"
                        vside = need["vn_lv_kv"] if side == "to" else need["vn_hv_kv"]
                        if step < 0:
                            lo, hi = hi, lo
                        t["tap"] = {
                            "side": side,
                            "pos": pos,
                            "min": lo,
                            "max": hi,
                            "nom": nom,
                            "size_v": abs(step) / 100 * vside * 1e3,
                        }
            if w is None:
                continue
            t["winding_from"], t["winding_to"], t["clock"] = w
            hv, lv = t["from"], t["to"]
            t["from_status"] = bool(service[k] and live(hv) and sides.get(("trafo", i, hv), True))
            t["to_status"] = bool(service[k] and live(lv) and sides.get(("trafo", i, lv), True))
            trafos.append(t)
    doc["transformers"] = trafos

    sources = []
    df = r.rows("ext_grid")
    if df is not None:
        idx = r.indices("ext_grid", df)
        bus, vm, va = (
            r.column(df, "bus"),
            r.column(df, "vm_pu", 1.0),
            r.column(df, "va_degree", 0.0),
        )
        sk, rx = r.column(df, "s_sc_max_mva"), r.column(df, "rx_max")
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
            if ideal:
                s["sk_va"] = _STIFF_SK_VA
            elif math.isfinite(sk[k]) and sk[k] > 0:
                s["sk_va"] = sk[k] * 1e6
                if math.isfinite(rx[k]) and rx[k] > 0:
                    s["rx_ratio"] = rx[k]
            sources.append(s)
    doc["sources"] = sources

    loads: list[dict[str, Any]] = []
    gens: list[dict[str, Any]] = []
    for table, out, kind in (
        ("load", loads, "zip"),
        ("storage", loads, "power"),
        ("sgen", gens, "power"),
    ):
        df = r.rows(table)
        if df is None:
            continue
        idx = r.indices(table, df)
        bus, p, q = r.column(df, "bus"), r.column(df, "p_mw"), r.column(df, "q_mvar", 0.0)
        scaling = r.column(df, "scaling", 1.0)
        service = r.flags(df)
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
            if types[k] == "delta":
                e["connection"] = "delta"
            elif types[k] not in ("wye", "nan", "None"):
                r.problem(
                    table,
                    i,
                    "type",
                    "connection",
                    f"{table} {i}: type {types[k]!r}",
                    "use wye or delta",
                )
                continue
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

    shunts = []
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
    doc["shunts"] = shunts

    if r.problems:
        raise _error(r.problems)
    return doc


def _error(problems: list[dict[str, Any]]) -> Error:
    head = "; ".join(p["message"] for p in problems[:3])
    more = f" (and {len(problems) - 3} more)" if len(problems) > 3 else ""
    error = Error(f"the pandapower network cannot be converted: {head}{more}")
    error.kind = "invalid"
    error.problems = problems
    return error


def from_net(net: Mapping[str, Any]) -> Grid:
    """A pandapower network as a :class:`gridflow.Grid` (also ``Grid.from_pandapower``).

    External grids keep their short-circuit power (``s_sc_max_mva``, ``rx_max``) when given
    and take gridflow's default (10 GVA) otherwise."""
    return Grid.from_json(json.dumps(_convert(net)))


# runpp options: accepted because they do not change the answer.
_NO_EFFECT = {
    "algorithm",
    "init",
    "max_iteration",
    "tolerance_mva",
    "calculate_voltage_angles",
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
    "enforce_q_lims",
    "init_vm_pu",
    "init_va_degree",
    "trafo3w_losses",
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
    "res_load": ["p_mw", "q_mvar"],
    "res_asymmetric_load": ["p_mw", "q_mvar"],
    "res_sgen": ["p_mw", "q_mvar"],
    "res_storage": ["p_mw", "q_mvar"],
    "res_shunt": ["p_mw", "q_mvar", "vm_pu"],
    "res_ext_grid": ["p_mw", "q_mvar"],
    "res_switch": ["i_ka", "loading_percent", "p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"],
}


def runpp(net: Any, **options: Any) -> None:
    """gridflow's power flow in place of ``pandapower.runpp``: converts ``net``, solves it
    (balanced, external grids ideal as in pandapower) and writes ``res_bus``, ``res_line``,
    ``res_trafo``, ``res_load``, ``res_asymmetric_load``, ``res_sgen``, ``res_storage``,
    ``res_shunt``, ``res_ext_grid`` and ``res_switch``.

    Options that do not change the answer are accepted; ``voltage_depend_loads=False`` makes
    every load constant power; ``distributed_slack=True`` and ``trafo_loading="power"`` are
    refused (``ValueError``), unknown options too (``TypeError``). On any error the result
    tables are removed and ``net.converged`` is False."""
    import pandas as pd

    constant_power = False
    for key, value in options.items():
        if key in _NO_EFFECT:
            continue
        if key == "voltage_depend_loads":
            constant_power = not value
        elif key == "distributed_slack":
            if value:
                raise ValueError(
                    "gridflow has no distributed slack: distributed_slack=True is refused"
                )
        elif key == "trafo_loading":
            if value != "current":
                raise ValueError(
                    "gridflow rates transformers by current: trafo_loading must be 'current'"
                )
        else:
            raise TypeError(f"runpp() got an unknown option {key!r}")
    try:
        model = _convert(net, ideal=True, constant_power=constant_power)
        results = _results(net, _solve_ideal(model), model)
    except BaseException:
        # No result of an earlier run may survive a failed one.
        for table, columns in _RESULTS.items():
            net[table] = pd.DataFrame(columns=columns, dtype=float)
        net["converged"] = False
        raise
    for table, frame in results.items():
        net[table] = frame
    net["converged"] = True


def _solve_ideal(model: dict[str, Any]) -> Any:
    """Solve with every source's internal voltage corrected until its bus voltage equals the
    set point; each correction shrinks the error by about z_source/z_grid (below 1e-4)."""
    grid = Grid.from_json(json.dumps(model))
    solution = grid.solve(symmetry="symmetric", tolerance=1e-10)
    live = [s for s in model["sources"] if s["status"]]
    if not live:
        return solution
    ids = np.array([s["id"] for s in live], dtype=np.int64)
    target = np.array([s["u_ref_pu"] * np.exp(1j * s["angle_rad"]) for s in live])
    base = {n["id"]: n["u_rated_v"] / math.sqrt(3) for n in model["nodes"]}
    emf = target.copy()
    for _ in range(4):
        v = np.array([solution.voltage(s["node"]) or 0j for s in live]) / [
            base[s["node"]] for s in live
        ]
        miss = np.where(v != 0, target - v, 0)
        if np.max(np.abs(miss)) < 1e-12:
            break
        emf += miss
        batch = grid.solve_batch(
            {
                "sources": {
                    "id": ids,
                    "u_ref_pu": np.abs(emf)[None, :],
                    "angle_rad": np.angle(emf)[None, :],
                }
            },
            symmetry="symmetric",
            tolerance=1e-10,
            threads=1,
        )
        error = batch.error(0)
        if error is not None:
            raise error
        solution = batch.solution(0)
    return solution


def _lookup(ids: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions of `keys` in `ids` and whether each was found."""
    order = np.argsort(ids, kind="stable")
    pos = np.searchsorted(ids, keys, sorter=order)
    pos = np.minimum(pos, max(len(ids) - 1, 0))
    found = (len(ids) > 0) & (ids[order[pos]] == keys) if len(ids) else np.zeros(len(keys), bool)
    return order[pos] if len(ids) else pos, found


def _results(net: Any, solution: Any, model: dict[str, Any]) -> dict[str, pandas.DataFrame]:
    import pandas as pd

    nodes = solution.nodes
    node_ids = np.asarray(nodes["node"], dtype=np.int64)
    node_vm = np.where(nodes["energized"], nodes["u_pu"], np.nan)
    node_va = np.where(nodes["energized"], np.degrees(nodes["angle"]), np.nan)

    def at(buses: Any) -> tuple[np.ndarray, np.ndarray]:
        keys = np.asarray(buses, dtype=float)
        ok = np.isfinite(keys)
        pos, found = _lookup(node_ids, np.where(ok, keys, -1).astype(np.int64))
        found &= ok
        return np.where(found, node_vm[pos], np.nan), np.where(found, node_va[pos], np.nan)

    out: dict[str, pandas.DataFrame] = {}
    bus = net["bus"]
    bus_index = np.asarray(bus.index, dtype=np.int64)
    service = (
        bus["in_service"].fillna(False).to_numpy(dtype=bool)
        if "in_service" in bus.columns
        else np.ones(len(bus), dtype=bool)
    )
    bus_p, bus_q = np.zeros(len(bus)), np.zeros(len(bus))

    app = solution.appliances
    app_ids = np.asarray(app["id"], dtype=np.int64)
    for table, sign in (
        ("load", 1.0),
        ("asymmetric_load", 1.0),
        ("storage", 1.0),
        ("shunt", 1.0),
        ("sgen", -1.0),
        ("ext_grid", -1.0),
    ):
        df = net.get(table)
        if df is None or len(df) == 0:
            continue
        pos, found = _lookup(app_ids, element_id(table, np.asarray(df.index, dtype=np.int64)))
        p = np.where(found, app["p"][pos] / 1e6, 0.0)
        q = np.where(found, app["q"][pos] / 1e6, 0.0)
        frame = pd.DataFrame({"p_mw": p, "q_mvar": q}, index=df.index)
        buses = df["bus"].to_numpy(dtype=float)
        if table == "shunt":
            frame["vm_pu"] = at(buses)[0]
        bpos, bfound = _lookup(bus_index, np.nan_to_num(buses, nan=-1).astype(np.int64))
        np.add.at(bus_p, bpos[bfound], sign * p[bfound])
        np.add.at(bus_q, bpos[bfound], sign * q[bfound])
        out[f"res_{table}"] = frame

    vm, va = at(bus_index)
    out["res_bus"] = pd.DataFrame(
        {
            "vm_pu": vm,
            "va_degree": va,
            "p_mw": np.where(service, bus_p, np.nan),
            "q_mvar": np.where(service, bus_q, np.nan),
        },
        index=bus.index,
    )

    br = solution.branches
    br_ids = np.asarray(br["id"], dtype=np.int64)
    omega = 2 * math.pi * float(net.get("f_hz", 50.0) or 50.0)
    open_ends = {}
    for line in model.get("lines", []):
        if line["from_status"] != line["to_status"]:
            q = line["sequence"]
            y = 1j * omega * q["c1_f"] * (1 - 1j * q.get("tan1", 0.0))
            open_ends[line["id"]] = (
                bool(line["from_status"]),
                complex(q["r1_ohm"], q["x1_ohm"]) * y / 2,
            )
    for table, (a, b) in (("line", ("from_bus", "to_bus")), ("trafo", ("hv_bus", "lv_bus"))):
        df = net.get(table)
        if df is None or len(df) == 0:
            continue
        ids = element_id(table, np.asarray(df.index, dtype=np.int64))
        pos, found = _lookup(br_ids, ids)
        live = found & np.asarray(br["energized"])[pos]

        def col(
            name: str, scale: float, live: np.ndarray = live, pos: np.ndarray = pos
        ) -> np.ndarray:
            return np.where(live, np.asarray(br[name])[pos] / scale, 0.0)

        pf, qf, pt, qt = (col(n, 1e6) for n in ("p_from", "q_from", "p_to", "q_to"))
        i_f, i_t = col("i_from", 1e3), col("i_to", 1e3)
        loading = col("loading", 0.01)
        vf, af = at(df[a].to_numpy(dtype=float))
        vt, at_ = at(df[b].to_numpy(dtype=float))
        if table == "line":
            # One side open: pandapower reports the voltage at the open end of the pi model,
            # u_open = u / (1 + Z·Y/2), not the voltage of the bus behind the switch.
            for k in np.flatnonzero(live):
                end = open_ends.get(int(ids[k]))
                if end is None:
                    continue
                to_open, zy = end
                if to_open:
                    u = vf[k] * np.exp(1j * np.radians(af[k])) / (1 + zy)
                    vt[k], at_[k] = abs(u), np.degrees(np.angle(u))
                else:
                    u = vt[k] * np.exp(1j * np.radians(at_[k])) / (1 + zy)
                    vf[k], af[k] = abs(u), np.degrees(np.angle(u))
            data = {
                "p_from_mw": pf,
                "q_from_mvar": qf,
                "p_to_mw": pt,
                "q_to_mvar": qt,
                "pl_mw": pf + pt,
                "ql_mvar": qf + qt,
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
            # pandapower: no current at an unsupplied side, and so no loading.
            i_f, i_t = np.where(np.isnan(vf), np.nan, i_f), np.where(np.isnan(vt), np.nan, i_t)
            loading = np.where(np.isnan(i_f) | np.isnan(i_t), np.nan, loading)
            data = {
                "p_hv_mw": pf,
                "q_hv_mvar": qf,
                "p_lv_mw": pt,
                "q_lv_mvar": qt,
                "pl_mw": pf + pt,
                "ql_mvar": qf + qt,
                "i_hv_ka": i_f,
                "i_lv_ka": i_t,
                "vm_hv_pu": vf,
                "va_hv_degree": af,
                "vm_lv_pu": vt,
                "va_lv_degree": at_,
                "loading_percent": loading,
            }
        out[f"res_{table}"] = pd.DataFrame(data, index=df.index)

    sw = net.get("switch")
    if sw is not None and len(sw):
        et = sw["et"].astype(str).to_numpy()
        closed = sw["closed"].fillna(False).to_numpy(dtype=bool)
        element = sw["element"].to_numpy(dtype=np.int64)
        keys = np.where(et == "l", element_id("line", element), element_id("trafo", element))
        pos, found = _lookup(br_ids, keys)
        live = found & np.asarray(br["energized"])[pos] & closed & np.isin(et, ("l", "t"))
        at_from = np.asarray(br["from"])[pos] == sw["bus"].to_numpy(dtype=np.int64)
        current = (
            np.where(at_from, np.asarray(br["i_from"])[pos], np.asarray(br["i_to"])[pos]) / 1e3
        )
        i_ka = np.where(
            np.isin(et, ("l", "t")), np.where(live, current, 0.0), np.where(closed, np.nan, 0.0)
        )
        in_ka = (
            sw["in_ka"].to_numpy(dtype=float) if "in_ka" in sw.columns else np.full(len(sw), np.nan)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            loading = np.where(in_ka > 0, i_ka / in_ka * 100, np.nan)
        nan = np.full(len(sw), np.nan)
        out["res_switch"] = pd.DataFrame(
            {
                "i_ka": i_ka,
                "loading_percent": loading,
                "p_from_mw": nan,
                "q_from_mvar": nan,
                "p_to_mw": nan,
                "q_to_mvar": nan,
            },
            index=sw.index,
        )
    for table, cols in _RESULTS.items():
        out.setdefault(table, pd.DataFrame(columns=cols, dtype=float))
    return out
