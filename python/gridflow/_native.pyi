from typing import Any, final

__all__ = ["BatchSolution", "Error", "Estimate", "Grid", "Solution", "__version__"]

__version__: str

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
    def to_json(self) -> str: ...
    def element_count(self) -> int: ...
    def solve(
        self,
        symmetry: str,
        method: str,
        tolerance: float,
        max_iterations: int | None,
        acceleration: bool,
        taps: str,
    ) -> Solution: ...
    def estimate(
        self,
        symmetry: str,
        tolerance: float,
        max_iterations: int | None,
        pseudo_sigma: float,
    ) -> Estimate: ...
    def estimate_batch_arrays(
        self,
        count: int,
        updates: list[_Update],
        symmetry: str,
        tolerance: float,
        max_iterations: int | None,
        pseudo_sigma: float,
        threads: int | None,
    ) -> BatchSolution: ...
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

@final
class Estimate:
    def solution(self) -> Solution: ...
    @property
    def objective(self) -> float: ...
    @property
    def degrees_of_freedom(self) -> int: ...
    def measurements(self) -> _Columns: ...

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

@final
class BatchSolution:
    def __len__(self) -> int: ...
    @property
    def symmetry(self) -> str: ...
    def ok(self) -> bytes: ...
    def iterations(self) -> bytes: ...
    def objective(self) -> bytes: ...
    def error(self, k: int) -> Error | None: ...
    def solution(self, k: int) -> Solution: ...
    def nodes(self) -> _Columns: ...
    def regulators(self) -> _Columns: ...
    def flows(self) -> _Columns: ...
