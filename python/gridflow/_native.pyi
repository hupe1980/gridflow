from typing import Any, final

__all__ = [
    "BatchChunks",
    "BatchSolution",
    "Error",
    "Estimate",
    "FaultSolution",
    "Grid",
    "Sensitivities",
    "Simulation",
    "Solution",
    "Step",
    "__version__",
    "example_json",
    "pandapower_column",
    "pandapower_offsets",
    "pandapower_tables",
    "simbench_tables",
    "transformer_temperature",
]

__version__: str

def example_json(name: str) -> str: ...

class Error(ValueError):
    kind: str
    problems: list[dict[str, Any]]

_Columns = list[tuple[str, str, Any]]
_Update = tuple[str, bytes, list[tuple[str, bytes, int]]]

@final
class Grid:
    @staticmethod
    def from_json(text: str) -> Grid: ...
    @staticmethod
    def from_pgm_json(text: str) -> Grid: ...
    @staticmethod
    def from_pandapower_json(text: str, enforce_q_lims: bool, tap_control: bool) -> Grid: ...
    @staticmethod
    def from_matpower(text: str, enforce_q_lims: bool) -> Grid: ...
    @staticmethod
    def from_cgmes(documents: list[str], enforce_q_lims: bool) -> Grid: ...
    @staticmethod
    def from_simbench(tables: list[tuple[str, str]], enforce_q_lims: bool) -> Grid: ...
    @staticmethod
    def from_pandapower(
        f_hz: float,
        tables: list[
            tuple[str, bytes, list[tuple[str, bytes]], list[tuple[str, list[str | None]]]]
        ],
        controllers: list[tuple[int, str, bool, str, list[int] | None, str, float, float]],
        enforce_q_lims: bool,
        tap_control: bool,
        power_flow: tuple[bool, str] | None,
        short_circuit: tuple[str, int] | None,
    ) -> Grid: ...
    def assumptions(self) -> list[tuple[str, int | None, str | None, str, str, str]]: ...
    def names(self) -> list[tuple[str, int, str, int]]: ...
    def to_json(self) -> str: ...
    def four_wire(
        self,
        customer: tuple[float, float] | None,
        substation: tuple[float, float],
        earth_resistivity_ohm_m: float,
        neutral_ratio: list[tuple[int, float]],
    ) -> Grid: ...
    def at_taps(self, ids: list[int], positions: list[int]) -> Grid: ...
    def element_count(self) -> int: ...
    def short_circuit(
        self,
        case: str,
        kinds: list[str] | None,
        nodes: list[int] | None,
        voltage_factor: float | None,
        lv_tolerance_percent: int,
        transformer_correction: bool,
        temperature_c: float,
        duration_s: float,
        fault_r_ohm: float,
        fault_x_ohm: float,
        threads: int | None,
    ) -> _Columns: ...
    def sensitivities(
        self,
        nodes: list[int] | None,
        phase: str | None,
        transformers: list[int] | None,
        symmetry: str,
        taps: str,
        threads: int | None,
    ) -> Sensitivities: ...
    def distances(self, node: int | None) -> _Columns: ...
    def hosting_capacity(
        self,
        direction: str,
        phase: str | None,
        cos_phi: float,
        u_min_pu: float,
        u_max_pu: float,
        max_change_pu: float | None,
        max_loading: float,
        nodes: list[int] | None,
        tolerance: float,
        max_power_w: float,
        together: bool,
        taps: str,
        threads: int | None,
    ) -> _Columns: ...
    def contingencies(
        self,
        branches: list[int] | None,
        u_min_pu: float,
        u_max_pu: float,
        max_loading: float,
        symmetry: str,
        taps: str,
        threads: int | None,
    ) -> _Columns: ...
    def envelopes(
        self,
        pgm: str | None,
        count: int,
        updates: list[_Update] | None,
        nodes: list[int] | None,
        cos_phi: float,
        u_min_pu: float,
        u_max_pu: float,
        max_loading: float,
        tolerance: float,
        max_power_w: float,
        symmetry: str,
        taps: str,
        threads: int | None,
    ) -> _Columns: ...
    def fault(
        self,
        node: int,
        kind: str,
        terminals: str | None,
        case: str,
        voltage_factor: float | None,
        lv_tolerance_percent: int,
        transformer_correction: bool,
        temperature_c: float,
        duration_s: float,
        fault_r_ohm: float,
        fault_x_ohm: float,
    ) -> FaultSolution: ...
    def solve(
        self,
        symmetry: str,
        method: str,
        tolerance: float,
        max_iterations: int | None,
        acceleration: bool,
        taps: str,
    ) -> Solution: ...
    def check(
        self, nodes: bytes, terminals: list[str], voltages: bytes, symmetry: str
    ) -> Solution: ...
    def simulation(
        self,
        symmetry: str,
        method: str,
        tolerance: float,
        max_iterations: int | None,
        acceleration: bool,
        taps: str,
    ) -> Simulation: ...
    def estimate(
        self,
        symmetry: str,
        tolerance: float,
        max_iterations: int | None,
        pseudo_sigma: float,
        taps: list[int] | None,
        held_out: list[int],
    ) -> Estimate: ...
    def observability(
        self, symmetry: str, pseudo_sigma: float, taps: list[int] | None, held_out: list[int]
    ) -> dict[str, list[int]]: ...
    def estimate_batch_arrays(
        self,
        count: int,
        updates: list[_Update],
        symmetry: str,
        tolerance: float,
        max_iterations: int | None,
        pseudo_sigma: float,
        threads: int | None,
        taps: list[int] | None,
        held_out: list[int],
    ) -> BatchSolution: ...
    def estimate_batch_chunks(
        self,
        count: int,
        updates: list[_Update],
        symmetry: str,
        tolerance: float,
        max_iterations: int | None,
        pseudo_sigma: float,
        threads: int | None,
        chunk_size: int,
        held_out: list[int],
    ) -> BatchChunks: ...
    def solve_batch_pgm(
        self,
        text: str,
        symmetry: str,
        method: str,
        tolerance: float,
        max_iterations: int | None,
        acceleration: bool,
        threads: int | None,
        taps: str,
    ) -> BatchSolution: ...
    def solve_batch_arrays(
        self,
        count: int,
        updates: list[_Update],
        symmetry: str,
        method: str,
        tolerance: float,
        max_iterations: int | None,
        acceleration: bool,
        threads: int | None,
        taps: str,
    ) -> BatchSolution: ...
    def solve_batch_chunks(
        self,
        text: str | None,
        count: int,
        updates: list[_Update],
        chunk_size: int,
        symmetry: str,
        method: str,
        tolerance: float,
        max_iterations: int | None,
        acceleration: bool,
        threads: int | None,
        taps: str,
    ) -> BatchChunks: ...

def transformer_temperature(
    loading: bytes,
    ambient_c: bytes,
    seconds: float,
    cooling: str,
    loss_ratio: float | None,
    top_oil_rise_k: float | None,
    hot_spot_rise_k: float | None,
    oil_minutes: float | None,
    winding_minutes: float | None,
    oil_exponent: float | None,
    winding_exponent: float | None,
    k11: float | None,
    k21: float | None,
    k22: float | None,
    upgraded_paper: bool,
) -> _Columns: ...

@final
class Simulation:
    def step(self, seconds: float, updates: list[_Update], ambient_c: float | None) -> Step: ...
    def copy(self) -> Simulation: ...
    @property
    def time_s(self) -> float: ...
    def soc(self, generator: int) -> float | None: ...

@final
class Step:
    @property
    def time_s(self) -> float: ...
    def solution(self) -> Solution: ...
    def table(self, name: str) -> _Columns: ...

@final
class FaultSolution:
    def solution(self) -> Solution: ...
    def currents(self) -> list[tuple[str, float, float]]: ...
    @property
    def ik(self) -> float: ...
    @property
    def ip(self) -> float: ...
    @property
    def ith(self) -> float: ...
    @property
    def zk(self) -> tuple[float, float]: ...

@final
class Sensitivities:
    def solution(self) -> Solution: ...
    def sites(self) -> _Columns: ...
    def taps(self) -> _Columns: ...
    def voltages(self) -> _Columns: ...
    def branches(self) -> _Columns: ...
    def matrix(self, name: str) -> bytes: ...

@final
class Estimate:
    def solution(self) -> Solution: ...
    @property
    def objective(self) -> float: ...
    @property
    def degrees_of_freedom(self) -> int: ...
    def measurements(self) -> _Columns: ...
    def taps(self) -> _Columns: ...
    def bad_data(self, confidence: float) -> dict[str, float | int | bool | None]: ...
    def held_out(self) -> dict[str, float | int]: ...

@final
class Solution:
    @property
    def method(self) -> str: ...
    @property
    def symmetry(self) -> str: ...
    @property
    def iterations(self) -> int: ...
    @property
    def residuals(self) -> list[float]: ...
    @property
    def tolerance(self) -> float: ...
    @property
    def losses(self) -> float: ...
    @property
    def version(self) -> str: ...
    def table(self, name: str) -> _Columns: ...
    def voltage(self, node: int, terminal: str) -> tuple[float, float] | None: ...
    def u_pu(self, node: int, terminal: str) -> float | None: ...
    def u_neutral_pu(self, node: int, terminal: str) -> float | None: ...
    def current(self, branch: int, side: str, terminal: str) -> tuple[float, float] | None: ...
    def loading(self, branch: int, side: str, terminal: str) -> float | None: ...

@final
class BatchChunks:
    def pull(self) -> tuple[int, BatchSolution] | None: ...

@final
class BatchSolution:
    def __len__(self) -> int: ...
    @property
    def symmetry(self) -> str: ...
    def ok(self) -> bytes: ...
    def iterations(self) -> bytes: ...
    def objective(self) -> bytes: ...
    def held_out(self) -> _Columns: ...
    def error(self, k: int) -> Error | None: ...
    def solution(self, k: int) -> Solution: ...
    def estimate(self, k: int) -> Estimate: ...
    def estimated_taps(self) -> _Columns: ...
    def voltages(self) -> _Columns: ...
    def nodes(self) -> _Columns: ...
    def regulators(self) -> _Columns: ...
    def loadings(self) -> _Columns: ...
    def flows(self) -> _Columns: ...

def pandapower_column(column: str) -> str | None: ...
def pandapower_offsets() -> list[tuple[str, int]]: ...
def pandapower_tables() -> list[str]: ...
def simbench_tables() -> list[str]: ...
