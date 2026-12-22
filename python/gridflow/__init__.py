"""Power flow, state estimation, short circuit, hosting capacity and sensitivities for
distribution grids, backed by the Rust
crate ``gridflow``.

    >>> import gridflow
    >>> grid = gridflow.example()
    >>> sol = grid.solve()
    >>> round(sol.u_pu(3), 4)
    0.9551

Grids load from gridflow JSON, Power Grid Model input JSON, pandapower JSON, a folder of
SimBench tables, a MATPOWER case or a CGMES model (:func:`load` detects the format); every
problem of a grid is reported at once as a :class:`gridflow.Error`, and ``Grid.assumptions``
lists the values an import filled in where the file left them open. Tap regulators choose
their positions in ``Grid.solve``. ``Grid.estimate`` turns the grid's measurements into an
:class:`Estimate`, with unmetered taps and held-out meters if asked; ``Grid.estimate_batch``
does so for a recorded series, estimating its taps once from every step.
``Grid.short_circuit`` and ``Grid.fault`` compute short-circuit currents (IEC 60909);
``Grid.hosting_capacity`` the largest generation or load per node; ``Grid.sensitivities``
how voltages and loadings respond to power at each node and to each tap; ``Grid.distances``
how far each node is from the source. ``Grid.simulation`` steps through time with tap
changer delays, batteries and transformer temperatures. Results are :class:`Table` objects
whose columns are NumPy arrays. ``Grid.from_pandapower`` reads a pandapower network;
:mod:`gridflow.pandapower` also offers a drop-in ``runpp``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict

import numpy as np
import numpy.typing as npt

from . import _native
from ._native import Error, __version__

if TYPE_CHECKING:
    import pandas
    import polars

__all__ = [
    "Assumption",
    "BadData",
    "BatchSolution",
    "Columns",
    "Error",
    "Estimate",
    "FaultSolution",
    "Grid",
    "HeldOutErrors",
    "Observability",
    "Sensitivities",
    "Simulation",
    "Solution",
    "Step",
    "Table",
    "__version__",
    "example",
    "load",
    "read_text",
    "transformer_temperature",
]

Symmetry = Literal["auto", "symmetric", "asymmetric"]
Method = Literal["auto", "fixed_point", "newton"]
Taps = Literal["band", "lowest", "highest", "hold"]
Terminal = Literal["a", "b", "c", "n"]
Side = Literal["from", "to"]
SitePhase = Literal["a", "b", "c", "each"]
FaultCase = Literal["max", "min"]
FaultKind = Literal["three_phase", "two_phase", "two_phase_earth", "phase_earth", "phase_neutral"]
Direction = Literal["generation", "load"]
Cooling = Literal["distribution", "onan", "onaf", "of", "od"]


class Assumption(TypedDict):
    """A value an import or :meth:`Grid.four_wire` filled in where nothing stated it: ``table``
    and ``index`` (the pandapower index, the SimBench row from 0, or ``lines`` and the line id of
    the four-wire build), the ``field`` left open (None when the file has no column for it), a
    stable ``rule`` (``vector_group``, ``short_circuit_power``, ``zero_sequence``,
    ``tap_position``, ``neutral_conductor``), the ``value`` taken as text and a ``message`` that
    says why."""

    table: str
    index: int | None
    field: str | None
    rule: str
    value: str
    message: str


class Observability(TypedDict):
    """What the measurements leave undetermined (:meth:`Grid.observability`): ``sources`` whose
    voltage and transformers whose ``taps`` they do not determine."""

    sources: list[int]
    taps: list[int]


class HeldOutErrors(TypedDict):
    """The errors of an estimate at its held-out voltage readings, in volts
    (:attr:`Estimate.held_out`): how many were compared (``count``), the mean absolute
    (``mean_abs_v``), root-mean-square (``rms_v``) and largest absolute error (``max_abs_v``);
    NaN when ``count`` is 0."""

    count: int
    mean_abs_v: float
    rms_v: float
    max_abs_v: float


class BadData(TypedDict):
    """The bad-data tests of an estimate (:meth:`Estimate.bad_data`): the ``objective`` J, its
    ``degrees_of_freedom``, the χ² ``threshold`` J stays below without bad data, whether J
    exceeds it (``detected``), and the measurement row with the largest normalized residual
    (``worst``, None without one) and that residual (``normalized``)."""

    objective: float
    degrees_of_freedom: int
    threshold: float
    detected: bool
    worst: int | None
    normalized: float


class Columns(Protocol):
    """Anything that gives a column by name: a :class:`Table`, a dict of arrays or a pandas or
    polars DataFrame."""

    def __getitem__(self, name: str, /) -> Any: ...


_DTYPES = {"f8": "<f8", "i8": "<i8", "c16": "<c16", "bool": "?"}


def _column(kind: str, payload: Any, shape: tuple[int, ...] | None = None) -> npt.NDArray[Any]:
    if kind == "str":
        array = np.asarray(payload, dtype=object)
        array.setflags(write=False)
    else:
        array = np.frombuffer(payload, dtype=_DTYPES[kind])
    return array.reshape(shape) if shape is not None else array


class Table(Mapping[str, "npt.NDArray[Any]"]):
    """Columns of NumPy arrays (read-only), one entry per row.

    In batch results, row keys (such as ``id``) are one-dimensional and value columns are
    shaped (scenarios, rows); ``to_pandas`` and ``to_polars`` give the long form, one record
    per scenario and row with a ``scenario`` column.
    """

    def __init__(self, columns: dict[str, npt.NDArray[Any]]) -> None:
        self._columns = columns

    @classmethod
    def _from_native(cls, columns: list[tuple[str, str, Any]]) -> Table:
        return cls({name: _column(kind, payload) for name, kind, payload in columns})

    def __getitem__(self, name: str) -> npt.NDArray[Any]:
        return self._columns[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        """Number of columns; ``rows`` is the number of rows."""
        return len(self._columns)

    @property
    def rows(self) -> int:
        """Number of rows."""
        return len(next(iter(self._columns.values()), ()))

    def __repr__(self) -> str:
        return f"Table({self.rows} rows: {', '.join(self._columns)})"

    def _records(self) -> dict[str, npt.NDArray[Any]]:
        """Columns of one entry per record: batch columns in long form."""
        wide = [c for c in self._columns.values() if c.ndim == 2]
        if not wide:
            return dict(self._columns)
        scenarios, rows = wide[0].shape
        out: dict[str, npt.NDArray[Any]] = {"scenario": np.repeat(np.arange(scenarios), rows)}
        for name, column in self._columns.items():
            out[name] = column.reshape(-1) if column.ndim == 2 else np.tile(column, scenarios)
        return out

    def to_pandas(self) -> pandas.DataFrame:
        """A pandas DataFrame (needs pandas)."""
        import pandas

        return pandas.DataFrame(self._records())

    def to_polars(self) -> polars.DataFrame:
        """A polars DataFrame (needs polars); complex columns become real and imaginary parts."""
        import polars

        data: dict[str, Any] = {}
        for name, column in self._records().items():
            if np.iscomplexobj(column):
                data[f"{name}_re"] = column.real
                data[f"{name}_im"] = column.imag
            else:
                data[name] = column
        return polars.DataFrame(data)


class Solution:
    """A converged power flow."""

    def __init__(self, native: _native.Solution) -> None:
        self._native = native

    @property
    def method(self) -> str:
        """``fixed_point`` or ``newton``."""
        return self._native.method

    @property
    def symmetry(self) -> str:
        """``symmetric`` or ``asymmetric``."""
        return self._native.symmetry

    @property
    def iterations(self) -> int:
        """Iterations of the method that converged."""
        return self._native.iterations

    @property
    def residuals(self) -> list[float]:
        """Largest voltage change per iteration (per unit)."""
        return self._native.residuals

    @property
    def tolerance(self) -> float:
        """The tolerance reached (per unit)."""
        return self._native.tolerance

    @property
    def losses(self) -> float:
        """Total losses in watts."""
        return self._native.losses

    @property
    def version(self) -> str:
        """The gridflow version that computed this solution."""
        return self._native.version

    @property
    def nodes(self) -> Table:
        """node, terminal, voltage (complex V), u, u_pu, u_neutral_pu, angle, base, energized."""
        return Table._from_native(self._native.table("nodes"))

    @property
    def branches(self) -> Table:
        """id, kind, from, to, p_from, q_from, p_to, q_to, i_from, i_to, loading, energized."""
        return Table._from_native(self._native.table("branches"))

    @property
    def conductors(self) -> Table:
        """id, side, terminal, current (complex A into the branch), loading (NaN unrated)."""
        return Table._from_native(self._native.table("conductors"))

    @property
    def appliances(self) -> Table:
        """id, kind, node, p, q, energized, curtailed (active magnitude withheld
        in W) and limited (curve endpoint, active reduction or capability limit)."""
        return Table._from_native(self._native.table("appliances"))

    @property
    def regulators(self) -> Table:
        """Tap regulators: id, transformer, tap, u_control (V, line to line), state
        (``in_band``, ``outside``, ``at_limit``, ``off``)."""
        return Table._from_native(self._native.table("regulators"))

    @property
    def connections(self) -> Table:
        """id, kind, node, terminal, to (a terminal or ``earth``), p, q: per phase connection."""
        return Table._from_native(self._native.table("connections"))

    @property
    def islands(self) -> Table:
        """Kirchhoff's current law per supplied island at these voltages, independent of the
        solver's step test: island (lowest node id), nodes, sources, unchecked (conductors
        not evaluated: held voltages in :meth:`Grid.check`), mismatch (A) at the conductor with
        the largest relative mismatch, kind (``node``, or ``transformer`` for a star point),
        id, terminal (``""`` for a star point) and relative (mismatch over the sum of the
        magnitudes of the currents that meet there). Empty for a fault."""
        return Table._from_native(self._native.table("islands"))

    def voltage(self, node: int, terminal: Terminal = "a") -> complex | None:
        """Complex phase-to-earth voltage of a node terminal in volts."""
        v = self._native.voltage(node, terminal)
        return None if v is None else complex(*v)

    def u_pu(self, node: int, terminal: Terminal = "a") -> float | None:
        """Phase-to-earth voltage magnitude of a node terminal relative to U_n/√3."""
        return self._native.u_pu(node, terminal)

    def u_neutral_pu(self, node: int, terminal: Terminal = "a") -> float | None:
        """Phase-to-neutral voltage magnitude relative to U_n/√3, as EN 50160 judges four-wire
        grids; phase to earth at a node without a neutral, NaN for the neutral itself."""
        return self._native.u_neutral_pu(node, terminal)

    def current(self, branch: int, side: Side, terminal: Terminal = "a") -> complex | None:
        """Complex current into a branch at one side and conductor in amperes."""
        i = self._native.current(branch, side, terminal)
        return None if i is None else complex(*i)

    def loading(self, branch: int, side: Side, terminal: Terminal = "a") -> float | None:
        """Current of one conductor over its rating; None without a rating (a transformer
        neutral, a link, an unrated line)."""
        return self._native.loading(branch, side, terminal)

    def __repr__(self) -> str:
        return (
            f"Solution({self.symmetry}, {self.method}, {self.iterations} iterations, "
            f"losses {self.losses:.1f} W)"
        )


def _ids(ids: Sequence[int]) -> list[int]:
    """Integer ids; a string is refused rather than read as digits."""
    if isinstance(ids, (str, bytes)):
        raise TypeError("give a sequence of measurement ids, not a string")
    return [int(i) for i in ids]


def _tap_ids(taps: bool | Sequence[int]) -> list[int] | None:
    """The transformer ids of ``taps``: None for every qualifying one (True), [] for none."""
    if taps is True:
        return None
    if taps is False:
        return []
    return [int(t) for t in taps]


class Estimate:
    """An estimated state: the power-flow tables of the estimate and its measurements."""

    def __init__(self, native: _native.Estimate) -> None:
        self._native = native

    @property
    def solution(self) -> Solution:
        """The estimated state as power-flow tables (method ``wls``)."""
        return Solution(self._native.solution())

    @property
    def measurements(self) -> Table:
        """id, quantity (u, u_ll line to line, angle, p, q, i), terminal ("" for balanced or
        total), measured, estimated, sigma, residual, normalized (NaN for a critical or held-out
        measurement) and held_out; SI units. A normalized residual above about 3 points to a bad
        measurement. A reading missing in a batch step has measured NaN."""
        return Table._from_native(self._native.measurements())

    @property
    def held_out(self) -> HeldOutErrors:
        """The errors at the held-out voltage readings (``Grid.estimate(held_out=...)``), in
        volts: the field comparison against meters the estimate did not see."""
        return self._native.held_out()  # type: ignore[return-value]

    @property
    def taps(self) -> Table:
        """Estimated taps (``Grid.estimate(taps=...)``): id, given, estimated (continuous
        position), sigma, observable, at_limit, and position (the step the tables use: the
        nearest one if observable, else the given one). Empty without tap estimation."""
        return Table._from_native(self._native.taps())

    def bad_data(self, confidence: float = 0.99) -> BadData:
        """The χ² test of J at ``confidence`` and the largest normalized residual. Nothing is
        removed: drop the measurement you judge bad and estimate again."""
        return self._native.bad_data(confidence)  # type: ignore[return-value]

    @property
    def objective(self) -> float:
        """Weighted sum of squared residuals J, pseudo-measurements included."""
        return self._native.objective

    @property
    def degrees_of_freedom(self) -> int:
        """Measured quantities minus free unknowns: the redundancy of the measurement set."""
        return self._native.degrees_of_freedom

    def __repr__(self) -> str:
        return (
            f"Estimate(J {self.objective:.3g}, {self.degrees_of_freedom} degrees of freedom, "
            f"{self.measurements.rows} measured quantities)"
        )


class FaultSolution:
    """One fault solved: the currents into the fault and the grid during it."""

    def __init__(self, native: _native.FaultSolution) -> None:
        self._native = native

    @property
    def solution(self) -> Solution:
        """Node, branch, conductor and appliance tables during the fault (method
        ``short_circuit``); the appliance table lists the sources and the loads and
        generators that contribute."""
        return Solution(self._native.solution())

    @property
    def currents(self) -> dict[str, complex]:
        """Per faulted conductor, the current from the grid into the fault (A)."""
        return {t: complex(re, im) for t, re, im in self._native.currents()}

    @property
    def ik(self) -> float:
        """Initial symmetrical short-circuit current ``I_k''`` (A): the largest phase current."""
        return self._native.ik

    @property
    def ip(self) -> float:
        """Peak short-circuit current ``i_p`` (A)."""
        return self._native.ip

    @property
    def ith(self) -> float:
        """Thermal equivalent short-circuit current ``I_th`` (A)."""
        return self._native.ith

    @property
    def zk(self) -> complex:
        """The impedance (Ω) that limits ``ik``, the fault impedance included and converters
        left out."""
        return complex(*self._native.zk)

    def __repr__(self) -> str:
        return f"FaultSolution(ik={self.ik:.6g} A, ip={self.ip:.6g} A)"


class Sensitivities:
    """How phase voltages and branch loadings respond to power consumed at each site and to the
    position of each tap, at the operating point of :meth:`Grid.solve`. Matrices are NumPy
    arrays with one row per row of ``voltages`` (or ``branches``) and one column per row of
    ``sites`` (or ``taps``); generation is negative consumption."""

    def __init__(self, native: _native.Sensitivities) -> None:
        self._native = native
        self._sites = Table._from_native(native.sites())
        self._taps = Table._from_native(native.taps())
        self._voltages = Table._from_native(native.voltages())
        self._branches = Table._from_native(native.branches())

    def _matrix(self, name: str, rows: Table, columns: Table) -> npt.NDArray[np.float64]:
        data = _column("f8", self._native.matrix(name))
        return data.reshape(columns.rows, rows.rows).T

    @property
    def sites(self) -> Table:
        """The columns of the power matrices: node and phase (empty where the power is spread
        over the node's phases)."""
        return self._sites

    @property
    def taps(self) -> Table:
        """The columns of the tap matrices: transformer and its position at the operating
        point."""
        return self._taps

    @property
    def voltages(self) -> Table:
        """The voltage rows: node, terminal (a phase) and u, the phase voltage at the operating
        point in V (to the neutral where the node has one)."""
        return self._voltages

    @property
    def branches(self) -> Table:
        """The branch rows: id and loading at the operating point (NaN without a rating)."""
        return self._branches

    @property
    def du_dp(self) -> npt.NDArray[np.float64]:
        """∂u/∂P in V/W, shaped (voltage rows, sites)."""
        return self._matrix("du_dp", self._voltages, self._sites)

    @property
    def du_dq(self) -> npt.NDArray[np.float64]:
        """∂u/∂Q in V/var, shaped (voltage rows, sites)."""
        return self._matrix("du_dq", self._voltages, self._sites)

    @property
    def dloading_dp(self) -> npt.NDArray[np.float64]:
        """∂loading/∂P in 1/W, shaped (branches, sites)."""
        return self._matrix("dloading_dp", self._branches, self._sites)

    @property
    def dloading_dq(self) -> npt.NDArray[np.float64]:
        """∂loading/∂Q in 1/var, shaped (branches, sites)."""
        return self._matrix("dloading_dq", self._branches, self._sites)

    @property
    def du_dtap(self) -> npt.NDArray[np.float64]:
        """∂u per tap position in V, shaped (voltage rows, taps)."""
        return self._matrix("du_dtap", self._voltages, self._taps)

    @property
    def dloading_dtap(self) -> npt.NDArray[np.float64]:
        """∂loading per tap position, shaped (branches, taps)."""
        return self._matrix("dloading_dtap", self._branches, self._taps)

    @property
    def solution(self) -> Solution:
        """The power flow at the operating point."""
        return Solution(self._native.solution())

    def __repr__(self) -> str:
        return (
            f"Sensitivities({self._sites.rows} sites, {self._taps.rows} taps, "
            f"{self._voltages.rows} voltages, {self._branches.rows} branches)"
        )


class BatchSolution:
    """Results of a batch: per scenario a solution or the error that says why."""

    def __init__(self, native: _native.BatchSolution) -> None:
        self._native = native
        self._flow_columns: dict[str, npt.NDArray[Any]] | None = None
        self._nodes: Table | None = None

    def __len__(self) -> int:
        return len(self._native)

    @property
    def symmetry(self) -> str:
        """``symmetric`` or ``asymmetric``."""
        return self._native.symmetry

    @property
    def ok(self) -> npt.NDArray[np.bool_]:
        """Per scenario: converged."""
        return np.frombuffer(self._native.ok(), dtype="?")

    @property
    def iterations(self) -> npt.NDArray[np.int64]:
        """Per scenario: iterations (-1 when it failed)."""
        return np.frombuffer(self._native.iterations(), dtype="<i8")

    @property
    def objective(self) -> npt.NDArray[np.float64]:
        """Per scenario of an estimate: the objective J; NaN for a power flow or a failure."""
        return np.frombuffer(self._native.objective(), dtype="<f8")

    @property
    def held_out(self) -> Table:
        """Per scenario of an estimate with ``held_out`` ids: count, mean_abs_v, rms_v and
        max_abs_v over the held-out voltage readings present in that step (volts; NaN with
        none, for a power flow or a failure)."""
        return Table._from_native(self._native.held_out())

    def error(self, scenario: int) -> Error | None:
        """The error of a scenario that failed."""
        return self._native.error(scenario)

    def solution(self, scenario: int) -> Solution:
        """The full solution of one scenario; raises its error if it failed."""
        return Solution(self._native.solution(scenario))

    @property
    def estimated_taps(self) -> Table:
        """The taps estimated once from every step (``Grid.estimate_batch(taps=...)``), with
        the columns of :attr:`Estimate.taps`; the steps are estimated at their positions.
        Empty without tap estimation."""
        return Table._from_native(self._native.estimated_taps())

    def estimate(self, scenario: int) -> Estimate:
        """One scenario of an estimate in full: its measurements (a reading missing in the step
        has measured NaN), degrees of freedom, bad-data test and covariance. Estimated again
        on each call, at the cost of one ``Grid.estimate``; raises its error if it failed."""
        return Estimate(self._native.estimate(scenario))

    def voltages(self) -> Table:
        """Read just node, terminal, u_neutral_pu and energized, in node table order.

        Value columns have shape (scenarios, rows). Neutral rows and failed voltages
        are NaN. Check ok before interpreting supply. Keep the table for repeated use.
        """
        if self._nodes is not None:
            return Table(
                {k: self._nodes[k] for k in ("node", "terminal", "u_neutral_pu", "energized")}
            )
        table = Table._from_native(self._native.voltages())
        return Table(
            {
                k: v if k in ("node", "terminal") else v.reshape(len(self), table.rows)
                for k, v in table.items()
            }
        )

    @property
    def nodes(self) -> Table:
        """Keys (node, terminal, base) and (scenarios, rows) columns voltage, energized, u_pu and
        u_neutral_pu (against the node's neutral, NaN on the neutral's row)."""
        if self._nodes is None:
            columns: dict[str, npt.NDArray[Any]] = {}
            for name, kind, payload in self._native.nodes():
                columns[name] = _column(kind, payload)
            rows = len(columns["node"])
            for name in ("voltage", "u_pu", "u_neutral_pu", "energized"):
                columns[name] = columns[name].reshape(len(self), rows)
            self._nodes = Table(columns)
        return self._nodes

    def loadings(self) -> Table:
        """Read only branch id, kind and fraction of rating, in branch table order.

        Loading has shape (scenarios, branches). Links, unrated lines and failed
        solves have NaN loading. Check ok first. Keep the table for repeated use.
        """
        if self._flow_columns is not None:
            f = self._flow_columns
            ids = f["branch_id"]
            return Table(
                {
                    "id": ids,
                    "kind": f["branch_kind"],
                    "loading": f["loading"].reshape(len(self), len(ids)),
                }
            )
        table = Table._from_native(self._native.loadings())
        return Table({**table, "loading": table["loading"].reshape(len(self), table.rows)})

    def _flows(self) -> dict[str, npt.NDArray[Any]]:
        if self._flow_columns is None:
            self._flow_columns = {
                name: _column(kind, payload) for name, kind, payload in self._native.flows()
            }
        return self._flow_columns

    @property
    def branches(self) -> Table:
        """Row keys (id, kind) and, shaped (scenarios, branches): p_from, q_from, p_to, q_to,
        i_from, i_to, loading; NaN where a scenario failed."""
        f = self._flows()
        columns: dict[str, npt.NDArray[Any]] = {"id": f["branch_id"], "kind": f["branch_kind"]}
        for name in ("p_from", "q_from", "p_to", "q_to", "i_from", "i_to", "loading"):
            columns[name] = f[name].reshape(len(self), len(columns["id"]))
        return Table(columns)

    @property
    def appliances(self) -> Table:
        """Row keys (id, kind) and, shaped (scenarios, appliances): p, q, curtailed, limited;
        NaN (False for limited) where a scenario failed."""
        f = self._flows()
        columns: dict[str, npt.NDArray[Any]] = {
            "id": f["appliance_id"],
            "kind": f["appliance_kind"],
        }
        for name in ("p", "q", "curtailed", "limited"):
            columns[name] = f[name].reshape(len(self), len(columns["id"]))
        return Table(columns)

    @property
    def regulators(self) -> Table:
        """Row keys (id) and, shaped (scenarios, regulators): tap, u_control; NaN where a
        scenario failed."""
        columns = {
            name: _column(kind, payload) for name, kind, payload in self._native.regulators()
        }
        for name in ("tap", "u_control"):
            columns[name] = columns[name].reshape(len(self), len(columns["id"]))
        return Table(columns)

    @property
    def losses(self) -> npt.NDArray[np.float64]:
        """Per scenario: total losses in watts; NaN where a scenario failed."""
        return self._flows()["losses"]

    def __repr__(self) -> str:
        return f"BatchSolution({len(self)} scenarios, {int((~self.ok).sum())} failed)"


class Step:
    """The result of :meth:`Simulation.step`."""

    def __init__(self, native: _native.Step) -> None:
        self._native = native

    @property
    def time_s(self) -> float:
        """The end of the step, in seconds since the start of the simulation."""
        return self._native.time_s

    @property
    def solution(self) -> Solution:
        """The power flow at the end of the step, after its last tap movement."""
        return Solution(self._native.solution())

    @property
    def movements(self) -> Table:
        """Tap movements within the step: time_s, regulator, from, to."""
        return Table._from_native(self._native.table("movements"))

    @property
    def batteries(self) -> Table:
        """id, requested_w, power_w (the mean power delivered; positive discharges), soc and
        energy_wh at the end of the step."""
        return Table._from_native(self._native.table("batteries"))

    @property
    def temperatures(self) -> Table:
        """Transformers with thermal data: id, loading, top_oil_c and hot_spot_c at the end of
        the step, hot_spot_max_c within it, ageing_rate (its mean; 1 is normal) and
        loss_of_life_h since the start of the simulation."""
        return Table._from_native(self._native.table("temperatures"))

    def __repr__(self) -> str:
        return f"Step(until {self.time_s:g} s, {self.movements.rows} tap movements)"


class Simulation:
    """A grid that is stepped through time; see :meth:`Grid.simulation`. Tap positions with
    their delays, states of charge and transformer temperatures carry over from step to step;
    control is ordinary code between the steps."""

    def __init__(self, native: _native.Simulation) -> None:
        self._native = native

    def step(
        self,
        seconds: float,
        updates: Mapping[str, _UpdateSpec] | None = None,
        *,
        ambient_c: float | None = None,
    ) -> Step:
        """Advance by ``seconds`` (at most 31 days) and return the result.

        ``updates`` is a mapping as for :meth:`Grid.solve_batch` without the scenario axis:
        ``{"loads": {"id": ids, "p_w": powers}}`` with one value per id (or three, one per
        phase). It holds during the step; what it leaves out keeps the grid's value, not the
        last step's. A battery is a generator with storage data: its ``p_w`` is the power asked
        for, positive to discharge, cut to what its limits and its energy allow.

        ``ambient_c`` is the temperature around the transformers from now on; 20 °C at the
        start. A step that raises :class:`Error` leaves the simulation as it was.
        """
        lifted = {
            component: {
                field: values if field == "id" else np.asarray(values, dtype="<f8")[None]
                for field, values in spec.items()
            }
            for component, spec in (updates or {}).items()
        }
        return Step(self._native.step(seconds, _arrays(lifted)[1], ambient_c))

    def copy(self) -> Simulation:
        """An independent simulation in the same state, to try an action."""
        return Simulation(self._native.copy())

    __copy__ = copy

    @property
    def time_s(self) -> float:
        """The time since the start in seconds."""
        return self._native.time_s

    def soc(self, generator: int) -> float | None:
        """The state of charge of a battery; None for a generator without storage."""
        return self._native.soc(generator)

    def __repr__(self) -> str:
        return f"Simulation({self.time_s:g} s)"


def transformer_temperature(
    loading: npt.ArrayLike,
    ambient_c: npt.ArrayLike,
    seconds: float,
    *,
    loss_ratio: float,
    cooling: Cooling = "distribution",
    top_oil_rise_k: float | None = None,
    hot_spot_rise_k: float | None = None,
    oil_minutes: float | None = None,
    winding_minutes: float | None = None,
    oil_exponent: float | None = None,
    winding_exponent: float | None = None,
    k11: float | None = None,
    k21: float | None = None,
    k22: float | None = None,
    upgraded_paper: bool = False,
) -> Table:
    """Temperatures and ageing of an oil-immersed transformer after IEC 60076-7, without a
    grid: one row per step of ``seconds`` with top_oil_c, hot_spot_c, hot_spot_max_c,
    ageing_rate and loss_of_life_h (since the start).

    ``loading`` is load current over rated current per step, ``ambient_c`` the outside
    temperature per step or one for all. ``loss_ratio`` is load losses over no-load losses at
    rated current; what else is left out comes from the standard's tables for ``cooling``. The
    first step starts in its steady state.
    """
    k = np.ascontiguousarray(np.atleast_1d(np.asarray(loading, dtype="<f8")))
    ambient = np.asarray(ambient_c, dtype="<f8")
    if k.ndim != 1 or ambient.ndim > 1:
        raise ValueError("loading and ambient_c must be one-dimensional")
    if ambient.ndim == 0:
        ambient = np.full(k.shape, ambient, dtype="<f8")
    return Table._from_native(
        _native.transformer_temperature(
            k.tobytes(),
            np.ascontiguousarray(ambient).tobytes(),
            seconds,
            cooling,
            loss_ratio,
            top_oil_rise_k,
            hot_spot_rise_k,
            oil_minutes,
            winding_minutes,
            oil_exponent,
            winding_exponent,
            k11,
            k21,
            k22,
            upgraded_paper,
        )
    )


_UpdateSpec = Mapping[str, Any]


def _arrays(
    updates: Mapping[str, _UpdateSpec],
) -> tuple[int, list[tuple[str, bytes, list[tuple[str, bytes, int]]]]]:
    """Batch updates as id-major bytes for the native layer."""
    count: int | None = None
    native: list[tuple[str, bytes, list[tuple[str, bytes, int]]]] = []
    for component, spec in updates.items():
        ids = np.asarray(spec["id"])
        if ids.ndim != 1:
            raise ValueError(f"{component}.id must be one-dimensional")
        if ids.size and (
            ids.dtype.kind not in "iu"
            or (ids.dtype.kind == "u" and int(ids.max()) > np.iinfo(np.int64).max)
        ):
            raise ValueError(f"{component}.id must contain signed 64-bit integer ids")
        ids = ids.astype("<i8", copy=False)
        columns = []
        for field, values in spec.items():
            if field == "id":
                continue
            array = np.ascontiguousarray(values, dtype="<f8")
            if field in ("sn_va", "q_max_var", "u_pu") and array.ndim != 2:
                raise ValueError(f"{component}.{field} must be shaped (scenarios, {len(ids)})")
            if array.ndim not in (2, 3) or array.shape[1] != len(ids):
                raise ValueError(
                    f"{component}.{field} must be shaped (scenarios, {len(ids)}[, phases]), "
                    f"not {array.shape}"
                )
            if count is None:
                count = array.shape[0]
                if count > 1_000_000:
                    raise ValueError("a batch can have at most 1,000,000 scenarios")
            elif array.shape[0] != count:
                raise ValueError(
                    f"{component}.{field} has {array.shape[0]} scenarios, others {count}"
                )
            width = 1 if array.ndim == 2 else array.shape[2]
            # Id-major, so each element's profile is one contiguous run.
            columns.append((field, np.swapaxes(array, 0, 1).tobytes(), width))
        native.append((component, ids.tobytes(), columns))
    return count or 0, native


def _check_chunk_size(chunk_size: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")


def _chunks(cursor: _native.BatchChunks) -> Iterator[tuple[int, BatchSolution]]:
    while (item := cursor.pull()) is not None:
        yield item[0], BatchSolution(item[1])
        del item


class Grid:
    """A validated grid, ready to solve."""

    def __init__(self, native: _native.Grid) -> None:
        self._native = native
        self._names: list[tuple[str, int, str, int]] | None = None

    @classmethod
    def from_json(cls, text: str) -> Grid:
        """Read gridflow JSON."""
        return cls(_native.Grid.from_json(text))

    @classmethod
    def from_pgm_json(cls, text: str) -> Grid:
        """Read Power Grid Model input JSON (format version 1.0)."""
        return cls(_native.Grid.from_pgm_json(text))

    @classmethod
    def from_pandapower(
        cls, net: Mapping[str, Any], *, enforce_q_lims: bool = False, tap_control: bool = False
    ) -> Grid:
        """Read a pandapower network (any mapping of table names to pandas DataFrames); see
        :mod:`gridflow.pandapower`. Node ids are bus indices. ``enforce_q_lims``: generators
        keep within ``min_q_mvar`` and ``max_q_mvar``. ``tap_control``: its
        ``DiscreteTapControl`` controllers become tap regulators."""
        from .pandapower import from_net

        return from_net(net, enforce_q_lims=enforce_q_lims, tap_control=tap_control)

    @classmethod
    def from_pandapower_json(
        cls, text: str, *, enforce_q_lims: bool = False, tap_control: bool = False
    ) -> Grid:
        """Read the text ``pandapower.to_json(net)`` gives, without pandapower; ids and options
        as for :meth:`from_pandapower`."""
        return cls(_native.Grid.from_pandapower_json(text, enforce_q_lims, tap_control))

    @classmethod
    def from_matpower(cls, text: str, *, enforce_q_lims: bool = False) -> Grid:
        """Read the text of a MATPOWER case file (``case9.m``). Node ids are bus numbers;
        branches and generators are named by their row from 1, ``grid.id("branch", "7")``,
        loads and shunts by their bus. ``enforce_q_lims``: generators at PV buses keep within
        ``QMIN`` and ``QMAX``, as MATPOWER's ``ENFORCE_Q_LIMS``."""
        return cls(_native.Grid.from_matpower(text, enforce_q_lims))

    @classmethod
    def from_cgmes(
        cls,
        source: str | os.PathLike[str] | Sequence[str],
        *,
        enforce_q_lims: bool = False,
    ) -> Grid:
        """Read a CGMES 2.4.15 or 3.0 model: a path to a folder, a zip archive or an XML file,
        or the texts of its documents (equipment, steady-state hypothesis, topology; state
        variables are not needed). Zip archives may hold further zip archives, one level
        deep. Nodes and elements are named by mRID in a table named after their CIM class,
        ``grid.id("ACLineSegment", mrid)``; what cannot be represented raises
        :class:`Error` listing every element. ``enforce_q_lims``: regulating units keep within
        ``minQ`` and ``maxQ``."""
        if isinstance(source, (str, os.PathLike)):
            documents = _cgmes_documents(source)
        else:
            documents = list(source)
        return cls(_native.Grid.from_cgmes(documents, enforce_q_lims))

    @classmethod
    def from_simbench_csv(
        cls,
        source: str | os.PathLike[str] | Mapping[str, str],
        *,
        enforce_q_lims: bool = False,
    ) -> Grid:
        """Read a SimBench grid: the folder of its CSV tables (``Node.csv``, ``Line.csv``, …),
        or a mapping of table names to their texts. :attr:`Grid.names` and :meth:`Grid.id`
        translate between its names and ids. ``enforce_q_lims``: generators keep within
        ``qMin`` and ``qMax``."""
        return cls(_native.Grid.from_simbench(_simbench(source), enforce_q_lims))

    @property
    def assumptions(self) -> list[Assumption]:
        """The values a pandapower or SimBench import filled in where the file left them open,
        such as a transformer's vector group, in the order of the file's tables and rows, then
        those of :meth:`four_wire`; empty for other grids.

            >>> for a in gridflow.load("1-LV-rural1--0-sw").assumptions:  # doctest: +SKIP
            ...     print(a["message"])
            Transformer "LV1.101 Trafo 1": no vector group; taken as Dyn5 ...
        """
        return [
            Assumption(table=t, index=i, field=f, rule=r, value=v, message=m)
            for t, i, f, r, v, m in self._native.assumptions()
        ]

    def _named(self) -> list[tuple[str, int, str, int]]:
        if self._names is None:
            self._names = self._native.names()
        return self._names

    @property
    def names(self) -> dict[int, str]:
        """The names a pandapower or SimBench file gives the grid's elements, by id: each on
        the element with its row's own id (a three-winding transformer's on its high-voltage
        side, a ward's on its load, a DC line's on the generator at its first bus). Empty for
        a grid from gridflow's or Power Grid Model's format.

            >>> grid = gridflow.load("1-LV-rural1--0-sw")  # doctest: +SKIP
            >>> nodes = grid.solve().nodes
            >>> [grid.names.get(i) for i in nodes["node"]][:1]
            ['LV1.101 Bus 1']
        """
        return {i: name for _, _, name, i in self._named()}

    def id(self, table: str, name: str) -> int:
        """The id of the element of ``table`` (``load`` in pandapower, ``Load`` in SimBench)
        with this name. Raises :class:`KeyError` when none or several elements have it."""
        found = [i for t, _, n, i in self._named() if t == table and n == name]
        if len(found) == 1:
            return found[0]
        if found:
            raise KeyError(f"{len(found)} {table} rows are named {name!r}: ids {found}")
        raise KeyError(f"no {table} element is named {name!r}")

    def to_json(self) -> str:
        """The grid as gridflow JSON: the values, without the assumptions."""
        return self._native.to_json()

    def four_wire(
        self,
        customer_earthing_ohm: float | complex | None,
        *,
        substation_earthing_ohm: float | complex = 0.0,
        earth_resistivity_ohm_m: float = 100.0,
        neutral_ratio: Mapping[int, float] | None = None,
    ) -> Grid:
        """The grid with its low-voltage part (nodes at or below 1 kV) four-wire, TN-C-S: a
        neutral in every node and line, the transformer's star point on it, earthed at the
        substation and through ``customer_earthing_ohm`` at every node with a load or generator
        (``None``: at the substation only). A complex value is R + jX. Lines get a neutral as
        large as a phase unless ``neutral_ratio`` gives its cross-section over a phase's by line
        id; each one taken is listed in :attr:`assumptions`.

            >>> grid = gridflow.load("1-LV-rural1--0-sw").four_wire(10.0)  # doctest: +SKIP
            >>> nodes = grid.solve().nodes
            >>> nodes["u"][nodes["terminal"] == "n"].max()  # how far the neutral rises, in volts
        """

        def z(value: float | complex) -> tuple[float, float]:
            value = complex(value)
            return (value.real, value.imag)

        return Grid(
            self._native.four_wire(
                None if customer_earthing_ohm is None else z(customer_earthing_ohm),
                z(substation_earthing_ohm),
                float(earth_resistivity_ohm_m),
                [(int(k), float(v)) for k, v in (neutral_ratio or {}).items()],
            )
        )

    def solve(
        self,
        symmetry: Symmetry = "auto",
        method: Method = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        acceleration: bool = True,
        taps: Taps = "band",
    ) -> Solution:
        """Solve the power flow; raises :class:`Error` when it does not converge.

        Tap regulators choose their positions: ``band`` the in-band position nearest the given
        one, ``lowest`` or ``highest`` the lowest or highest voltage in the band, ``hold``
        keeps every tap as given.
        """
        return Solution(
            self._native.solve(symmetry, method, tolerance, max_iterations, acceleration, taps)
        )

    def check(self, voltages: Columns, symmetry: Symmetry = "auto") -> Solution:
        """Evaluate voltages computed elsewhere (pandapower, OpenDSS, a measurement campaign)
        on this grid: every table recomputed from them and :attr:`Solution.islands`, how well
        Kirchhoff's current law holds there. Nothing is solved; the method is ``given``.

        ``voltages`` has columns ``node``, ``terminal`` and ``voltage`` (complex phase-to-earth
        volts), one row per conductor of every supplied node, as :attr:`Solution.nodes` has
        them. A symmetric check needs phase a; b, c and the neutral, when given, must follow
        it. Raises :class:`Error` listing every unknown, duplicate, missing or non-finite row.
        """
        node = np.ascontiguousarray(np.asarray(voltages["node"]), dtype="<i8")
        terminal = [str(t) for t in np.asarray(voltages["terminal"])]
        voltage = np.ascontiguousarray(np.asarray(voltages["voltage"]), dtype="<c16")
        return Solution(self._native.check(node.tobytes(), terminal, voltage.tobytes(), symmetry))

    def solve_batch(
        self,
        updates: str | Mapping[str, _UpdateSpec],
        symmetry: Symmetry = "auto",
        method: Method = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        acceleration: bool = True,
        threads: int | None = None,
        taps: Taps = "band",
    ) -> BatchSolution:
        """Solve many scenarios; tap regulators regulate each scenario (``taps`` as for
        :meth:`solve`).

        ``updates`` is a Power Grid Model batch update (JSON text) or a mapping of
        ``loads``, ``generators``, ``sources``, ``branches`` and ``lines`` to
        ``{"id": ids, field: array}``, where each array has one row per scenario and one
        column per id (and a third axis of three values for per-phase powers); NaN keeps the
        grid's value. Fields: ``p_w``, ``q_var``, ``status`` (loads, generators), ``u_pu``
        (generators that hold a voltage), ``sn_va`` (Q(U) or cos φ(P) generator rating
        in VA), ``q_max_var`` (absolute VDE Q(U) limit in var, NaN scales the grid
        limit with the scenario rating),
        ``u_ref_pu``, ``angle_rad`` (sources), ``status``,
        ``from_status``, ``to_status`` (``branches``: lines, links, transformers; 0 open,
        1 closed), and ``r1_ohm``, ``x1_ohm``, ``c1_f``, ``r0_ohm``, ``x0_ohm``, ``c0_f``,
        ``i_rated_a`` (``lines``: values of the whole line, as in the grid). A scenario that
        switches branches is solved on its own topology.
        """
        args = (symmetry, method, tolerance, max_iterations, acceleration, threads, taps)
        if isinstance(updates, str):
            return BatchSolution(self._native.solve_batch_pgm(updates, *args))
        count, native = _arrays(updates)
        return BatchSolution(self._native.solve_batch_arrays(count, native, *args))

    def solve_batch_chunks(
        self,
        updates: str | Mapping[str, _UpdateSpec],
        *,
        chunk_size: int = 512,
        symmetry: Symmetry = "auto",
        method: Method = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        acceleration: bool = True,
        threads: int | None = None,
        taps: Taps = "band",
    ) -> Iterator[tuple[int, BatchSolution]]:
        """Validate and snapshot all profiles now, then solve one chunk per pull.

        Each pair holds a zero-based start and an independent batch result. Add
        the start to a local scenario index to find its input row. Stop iterating
        to skip the rest. Input storage still scales with the whole forecast.
        """
        _check_chunk_size(chunk_size)
        if isinstance(updates, str):
            text, count = updates, 0
            native: list[tuple[str, bytes, list[tuple[str, bytes, int]]]] = []
        else:
            text = None
            count, native = _arrays(updates)
        cursor = self._native.solve_batch_chunks(
            text,
            count,
            native,
            chunk_size,
            symmetry,
            method,
            tolerance,
            max_iterations,
            acceleration,
            threads,
            taps,
        )

        return _chunks(cursor)

    def simulation(
        self,
        symmetry: Symmetry = "auto",
        method: Method = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        acceleration: bool = True,
        taps: Literal["band", "hold"] = "band",
    ) -> Simulation:
        """A simulation over time that starts from this grid: :meth:`Simulation.step` advances
        it with the loads of each step, and your own control runs in between.

        Taps move after the delays of their regulators (``delay_s``, ``step_delay_s``) or are
        held. Generators with ``storage`` are batteries; transformers with ``thermal`` report
        their temperatures and ageing.

            sim = grid.simulation()
            for load_w in (60e3, 90e3, 120e3):
                step = sim.step(900, {"loads": {"id": [40], "p_w": [load_w]}})
        """
        return Simulation(
            self._native.simulation(symmetry, method, tolerance, max_iterations, acceleration, taps)
        )

    def estimate(
        self,
        symmetry: Symmetry = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        pseudo_sigma: float = 0.5,
        taps: bool | Sequence[int] = False,
        held_out: Sequence[int] = (),
    ) -> Estimate:
        """Estimate the state from the grid's measurements (weighted least squares).

        Loads and generators without a power measurement enter with their scheduled power,
        uncertain by ``pseudo_sigma`` (relative; at least 100 VA per connection). ``auto`` is
        asymmetric when the grid needs it or a measurement names a phase. ``taps`` estimates
        transformer tap positions too: True for every transformer that qualifies, or a list of
        transformer ids (see :attr:`Estimate.taps`). ``held_out`` lists measurement ids kept out
        of the fit and compared with the estimate (:attr:`Estimate.held_out`). Raises
        :class:`Error` (kind ``not_observable``) when the measurements do not determine the
        state, ``invalid`` for a held-out id that is no measurement.
        """
        native = self._native.estimate(
            symmetry, tolerance, max_iterations, pseudo_sigma, _tap_ids(taps), _ids(held_out)
        )
        return Estimate(native)

    def at_taps(self, taps: Table | Mapping[str, Sequence[int]]) -> Grid:
        """The grid with each transformer of ``taps`` at its ``position``: the taps an estimate
        chose (:attr:`Estimate.taps`, :attr:`BatchSolution.estimated_taps`), to solve or
        estimate at them again, for example a long series in chunks. Only the ``id`` and
        ``position`` columns are read; an id that is no transformer with a tap, or a position
        outside its range, raises :class:`Error` (kind ``invalid``) naming it."""
        ids = [int(i) for i in taps["id"]]
        positions = [int(p) for p in taps["position"]]
        return Grid(self._native.at_taps(ids, positions))

    def observability(
        self,
        taps: bool | Sequence[int] = True,
        symmetry: Symmetry = "auto",
        pseudo_sigma: float = 0.5,
        held_out: Sequence[int] = (),
    ) -> Observability:
        """What the measurements leave undetermined, without estimating: sources whose voltage
        they do not determine, and the transformers of ``taps`` (as in :meth:`estimate`) whose
        tap they do not determine. ``held_out`` measurements do not count."""
        native = self._native.observability(symmetry, pseudo_sigma, _tap_ids(taps), _ids(held_out))
        return native  # type: ignore[return-value]

    def estimate_batch(
        self,
        updates: Mapping[str, _UpdateSpec],
        symmetry: Symmetry = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        pseudo_sigma: float = 0.5,
        threads: int | None = None,
        taps: bool | Sequence[int] = False,
        held_out: Sequence[int] = (),
    ) -> BatchSolution:
        """Estimate many time steps; ``updates`` as for :meth:`solve_batch`, plus
        ``measurements`` with ``value`` (u_v, p_w or i_a by kind) and ``q_var``, shaped
        (scenarios, ids) or (scenarios, ids, phases) for phase-resolved sensors. NaN is a
        reading missing in that step: it drops out of that step's fit. Loads and generators
        change the pseudo-measurements; sources are refused (their voltage is estimated).
        ``held_out`` measurement ids are compared per step, never fitted
        (``BatchSolution.held_out``). ``BatchSolution.objective`` flags steps with bad data.
        ``taps`` (as in :meth:`estimate`) estimates each tap once from every step, each step
        keeping its own state (:attr:`BatchSolution.estimated_taps`); the steps are then
        estimated at those taps. A step that cannot be estimated refuses it (kind
        ``invalid``, one problem per step), as the taps would come from a subset.
        """
        count, native = _arrays(updates)
        return BatchSolution(
            self._native.estimate_batch_arrays(
                count,
                native,
                symmetry,
                tolerance,
                max_iterations,
                pseudo_sigma,
                threads,
                _tap_ids(taps),
                _ids(held_out),
            )
        )

    def estimate_batch_chunks(
        self,
        updates: Mapping[str, _UpdateSpec],
        *,
        chunk_size: int = 512,
        symmetry: Symmetry = "auto",
        tolerance: float = 1e-8,
        max_iterations: int | None = None,
        pseudo_sigma: float = 0.5,
        threads: int | None = None,
        held_out: Sequence[int] = (),
    ) -> Iterator[tuple[int, BatchSolution]]:
        """Validate and snapshot all inputs now, then estimate one chunk per pull.

        Updates and options follow :meth:`estimate_batch`. Each pair contains the
        first global scenario index and its batch. Inspect ``part.ok`` before
        comparing objectives. Drop processed parts to limit result memory.
        """
        _check_chunk_size(chunk_size)
        count, native = _arrays(updates)
        return _chunks(
            self._native.estimate_batch_chunks(
                count,
                native,
                symmetry,
                tolerance,
                max_iterations,
                pseudo_sigma,
                threads,
                chunk_size,
                _ids(held_out),
            )
        )

    def short_circuit(
        self,
        case: FaultCase = "max",
        kinds: Iterable[FaultKind] | None = None,
        nodes: Iterable[int] | None = None,
        voltage_factor: float | None = None,
        lv_tolerance_percent: int = 10,
        transformer_correction: bool = True,
        temperature_c: float = 20.0,
        duration_s: float = 1.0,
        fault_r_ohm: float = 0.0,
        fault_x_ohm: float = 0.0,
        threads: int | None = None,
    ) -> Table:
        """Short-circuit currents by the IEC 60909 equivalent voltage source: one row per node
        and fault type with ``node``, ``kind``, ``terminals`` (the worst faulted conductors),
        ``ik``, ``ip`` and ``ith`` in amperes, and the impedance ``rk``, ``xk`` (Ω) that
        limits ``ik``.

        ``case="max"`` takes ``c_max`` and the transformer correction ``K_T``; ``"min"``
        takes ``c_min`` and conductor resistances at ``temperature_c``. Up to 1 kV the
        factors are 1.10 and 0.90 at ``lv_tolerance_percent=10``, 1.05 and 0.95 at 6;
        ``voltage_factor`` overrides them everywhere. Loads and generators with
        ``short_circuit`` data contribute: synchronous machines always, converters and
        asynchronous machines to maximum currents.

        The fault impedance lies between the conductors of a two-conductor fault, from the
        joined conductors to earth in an earth fault, and from each phase to the star point
        of a three-phase fault.
        """
        return Table._from_native(
            self._native.short_circuit(
                case,
                None if kinds is None else list(kinds),
                None if nodes is None else [int(n) for n in nodes],
                voltage_factor,
                lv_tolerance_percent,
                transformer_correction,
                temperature_c,
                duration_s,
                fault_r_ohm,
                fault_x_ohm,
                threads,
            )
        )

    def hosting_capacity(
        self,
        direction: Direction = "generation",
        phase: Terminal | None = None,
        cos_phi: float = 1.0,
        u_min_pu: float = 0.9,
        u_max_pu: float = 1.1,
        max_change_pu: float | None = None,
        max_loading: float = 1.0,
        nodes: Iterable[int] | None = None,
        tolerance: float = 1e-3,
        max_power_w: float = 1e8,
        together: bool = False,
        taps: Taps = "band",
        threads: int | None = None,
    ) -> Table:
        """Nodal hosting capacity: per node the largest generation (or load) that keeps every
        voltage within ``u_min_pu``..``u_max_pu``, the change against the base case within
        ``max_change_pu`` and every branch loading at most ``max_loading``, each node on its
        own. One row per node with ``node``, ``p_w``, ``limit`` (``voltage_high``,
        ``voltage_low``, ``voltage_change``, ``loading``, ``not_converged``, ``max_power`` or
        ``base_case``), ``element`` (the binding node or branch, -1 for none) and ``terminal``
        (the binding conductor, empty for none).

        ``phase`` connects a single-phase unit, else every phase of the node. ``cos_phi`` below 1
        absorbs reactive power for generation and draws it for load. Voltages are phase to
        neutral where the node has a neutral. The search stops at relative width ``tolerance``
        with a 1 W floor. ``together=True`` adds the same power at every node at once:
        the uniform penetration a feeder takes, the same on every row.
        """
        return Table._from_native(
            self._native.hosting_capacity(
                direction,
                phase,
                cos_phi,
                u_min_pu,
                u_max_pu,
                max_change_pu,
                max_loading,
                None if nodes is None else [int(n) for n in nodes],
                tolerance,
                max_power_w,
                together,
                taps,
                threads,
            )
        )

    def contingencies(
        self,
        branches: Iterable[int] | None = None,
        u_min_pu: float = 0.9,
        u_max_pu: float = 1.1,
        max_loading: float = 1.0,
        symmetry: Symmetry = "auto",
        taps: Taps = "band",
        threads: int | None = None,
    ) -> Table:
        """Contingency analysis (N-1): the grid as given, then each branch (every closed line
        and transformer, or ``branches``) out of service in turn, each a full power flow on its
        own topology. One row per study with ``outage`` (-1 for the grid as given), ``kind``,
        ``converged``, ``u_min_pu`` and ``u_min_node``, ``u_max_pu`` and ``u_max_node`` (phase
        voltages of energized nodes), ``loading_max`` and ``loading_branch``, ``nodes_lost``
        and ``load_lost_w`` (nodes no longer energized and their scheduled load) and
        ``violated`` (a limit broken, or not converged).
        """
        return Table._from_native(
            self._native.contingencies(
                None if branches is None else [int(b) for b in branches],
                u_min_pu,
                u_max_pu,
                max_loading,
                symmetry,
                taps,
                threads,
            )
        )

    def envelopes(
        self,
        batch: str | Mapping[str, _UpdateSpec] | None = None,
        nodes: Iterable[int] | None = None,
        cos_phi: float = 1.0,
        u_min_pu: float = 0.9,
        u_max_pu: float = 1.1,
        max_loading: float = 1.0,
        tolerance: float = 1e-3,
        max_power_w: float = 1e8,
        symmetry: Symmetry = "auto",
        taps: Taps = "band",
        threads: int | None = None,
    ) -> Table:
        """Dynamic operating envelopes: per scenario of a forecast ``batch`` (as for
        :meth:`solve_batch`; ``None``: the grid as given) the largest power every connection
        (every node with a load or generator, or ``nodes``) can draw (import) or feed in
        (export) at once, the same at each, on top of the scenario, keeping every phase voltage
        within ``u_min_pu``..``u_max_pu`` and every branch loading at most ``max_loading``.
        One row per scenario with ``scenario``, ``import_w``, ``import_limit``,
        ``import_element``, ``import_terminal`` and the same for ``export``; limits as for
        :meth:`hosting_capacity`. A failed base solve gives zero with ``not_converged``.
        A disconnected selection gives zero with ``unsupplied`` and the smallest
        affected node ID. A supplied base outside its limits gives zero with
        ``base_case``. Only equal simultaneous dispatch is tested.
        """
        pgm, count, native = None, 0, None
        if isinstance(batch, str):
            pgm = batch
        elif batch is not None:
            count, native = _arrays(batch)
        return Table._from_native(
            self._native.envelopes(
                pgm,
                count,
                native,
                None if nodes is None else [int(n) for n in nodes],
                cos_phi,
                u_min_pu,
                u_max_pu,
                max_loading,
                tolerance,
                max_power_w,
                symmetry,
                taps,
                threads,
            )
        )

    def sensitivities(
        self,
        nodes: Iterable[int] | None = None,
        phase: SitePhase | None = None,
        transformers: Iterable[int] | None = None,
        symmetry: Symmetry = "auto",
        taps: Taps = "band",
        threads: int | None = None,
    ) -> Sensitivities:
        """Sensitivities at the operating point of :meth:`solve`: the derivative of every phase
        voltage and branch loading with respect to the power consumed at each site (every
        energized node, or ``nodes``) and to the position of each tap (or those of
        ``transformers``). The power is spread over
        the node's phases, on one ``phase``, or with ``"each"`` on each of them in turn, one
        column per node and phase. One factorization of the power-flow Jacobian serves all;
        inverter controls respond and tap positions are held."""
        return Sensitivities(
            self._native.sensitivities(
                None if nodes is None else [int(n) for n in nodes],
                phase,
                None if transformers is None else [int(t) for t in transformers],
                symmetry,
                taps,
                threads,
            )
        )

    def distances(self, node: int | None = None) -> Table:
        """How far each node is from the nearest source, or from ``node``: ``node`` and
        ``distance_m``, the shortest way over closed lines with a length (``length_m``). Links
        and transformers have none. NaN where no such way leads."""
        return Table._from_native(self._native.distances(node))

    def fault(
        self,
        node: int,
        kind: FaultKind = "three_phase",
        terminals: str | None = None,
        case: FaultCase = "max",
        voltage_factor: float | None = None,
        lv_tolerance_percent: int = 10,
        transformer_correction: bool = True,
        temperature_c: float = 20.0,
        duration_s: float = 1.0,
        fault_r_ohm: float = 0.0,
        fault_x_ohm: float = 0.0,
    ) -> FaultSolution:
        """One fault in detail: the grid's voltages and branch currents during it.

        ``kind`` sets whether the fault is earthed and its default conductors (``abc``,
        ``bc``, ``bc``, ``a``, ``an``); ``terminals`` such as ``"ac"`` or ``"cn"`` picks
        others. Options as for :meth:`short_circuit`.
        """
        return FaultSolution(
            self._native.fault(
                node,
                kind,
                terminals,
                case,
                voltage_factor,
                lv_tolerance_percent,
                transformer_correction,
                temperature_c,
                duration_s,
                fault_r_ohm,
                fault_x_ohm,
            )
        )

    def __repr__(self) -> str:
        return f"Grid({self._native.element_count()} elements)"


# The crate's default input limit (`Limits::bytes`): a larger file is refused before it is
# read whole.
_MAX_BYTES = 256 << 20


_ExampleName = Literal["feeder", "measured", "substation"]


def example(name: _ExampleName = "feeder") -> Grid:
    """Load a fresh built-in model without reading a file.

    Use ``feeder`` for power flow, ``measured`` for estimation or ``substation``
    for tap regulation and storage. Unknown names raise ValueError.
    """
    return Grid.from_json(_native.example_json(name))


def read_text(path: str | os.PathLike[str]) -> str:
    """Read an input file, refusing one above the input limit (256 MiB) with
    :class:`Error` of kind ``limit`` before reading it whole."""
    with open(path, encoding="utf-8") as f:
        text = f.read(_MAX_BYTES + 1)
    if len(text) > _MAX_BYTES:
        error = Error(
            f"input has more than {_MAX_BYTES} bytes, more than the limit of {_MAX_BYTES}"
        )
        error.kind = "limit"
        error.problems = []
        raise error
    return text


def _simbench(source: str | os.PathLike[str] | Mapping[str, str]) -> list[tuple[str, str]]:
    """The texts of SimBench tables by name."""
    if isinstance(source, Mapping):
        return list(source.items())
    folder = os.fspath(source)
    paths = {name: os.path.join(folder, f"{name}.csv") for name in _native.simbench_tables()}
    if not os.path.isfile(paths["Node"]):
        raise FileNotFoundError(f"{folder}: no SimBench grid, for there is no Node.csv")
    return [(name, read_text(path)) for name, path in paths.items() if os.path.isfile(path)]


def _limit_error(size: int) -> Error:
    error = Error(f"input has {size} bytes, more than the limit of {_MAX_BYTES}")
    error.kind = "limit"
    error.problems = []
    return error


def _unzip(data: bytes, depth: int, budget: list[int]) -> list[str]:
    """The XML documents of a zip archive, nested archives `depth` levels deep, inflating at
    most ``budget[0]`` bytes in all: an archive's stated sizes are not trusted."""
    import io
    import zipfile

    out = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in sorted(archive.infolist(), key=lambda i: i.filename):
            name = info.filename.lower()
            if info.is_dir() or not name.endswith((".xml", ".zip")):
                continue
            with archive.open(info) as member:
                content = member.read(budget[0] + 1)
            if len(content) > budget[0]:
                raise _limit_error(_MAX_BYTES - budget[0] + len(content))
            budget[0] -= len(content)
            if name.endswith(".zip"):
                if depth > 0:
                    out += _unzip(content, depth - 1, budget)
            else:
                out.append(content.decode("utf-8"))
    return out


def _cgmes_documents(source: str | os.PathLike[str]) -> list[str]:
    """The XML documents of a CGMES model in a folder, a zip archive or one file."""
    path = os.fspath(source)
    paths = (
        sorted(os.path.join(path, n) for n in os.listdir(path)) if os.path.isdir(path) else [path]
    )
    budget = [_MAX_BYTES]
    documents = []
    for p in paths:
        lower = p.lower()
        if lower.endswith(".zip"):
            if os.path.getsize(p) > budget[0]:
                raise _limit_error(os.path.getsize(p))
            with open(p, "rb") as f:
                documents += _unzip(f.read(), 1, budget)
        elif lower.endswith(".xml") or not os.path.isdir(path):
            text = read_text(p)
            if len(text) > budget[0]:
                raise _limit_error(_MAX_BYTES - budget[0] + len(text))
            budget[0] -= len(text)
            documents.append(text)
    if not documents:
        raise FileNotFoundError(f"{path}: no CGMES documents (.xml or .zip)")
    return documents


def _is_cgmes(path: str) -> bool:
    """A CGMES model: a zip archive, or XML text that declares RDF."""
    if os.path.isdir(path):
        return any(n.lower().endswith((".xml", ".zip")) for n in os.listdir(path))
    if path.lower().endswith(".zip"):
        return True
    with open(path, "rb") as f:
        head = f.read(4096)
    return head.lstrip().startswith(b"<") and b"rdf:RDF" in head


def _is_matpower(text: str) -> bool:
    """A MATPOWER case: no JSON, assignments to ``mpc.bus`` and ``mpc.branch``."""
    head = text.lstrip()[:1]
    return head not in ("{", "[") and "mpc.bus" in text and "mpc.branch" in text


def load(path: str | os.PathLike[str]) -> Grid:
    """Read a grid: a file of gridflow JSON, Power Grid Model input JSON, pandapower JSON or a
    MATPOWER case, a CGMES model (XML file, zip archive or folder), or a folder of SimBench
    tables (detected from the content)."""
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "Node.csv")):
        return Grid.from_simbench_csv(path)
    if _is_cgmes(os.fspath(path)):
        return Grid.from_cgmes(path)
    if os.path.isdir(path):
        return Grid.from_simbench_csv(path)  # raises FileNotFoundError naming Node.csv
    text = read_text(path)
    if _is_matpower(text):
        return Grid.from_matpower(text)
    try:
        head = json.loads(text)
    except json.JSONDecodeError:
        return Grid.from_json(text)  # raises gridflow.Error with the position
    if isinstance(head, dict):
        if "version" in head and "data" in head:
            return Grid.from_pgm_json(text)
        if head.get("_class") == "pandapowerNet":
            return Grid.from_pandapower_json(text)
    return Grid.from_json(text)
