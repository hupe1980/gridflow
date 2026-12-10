"""Operating-envelope oracle: bisection over Power Grid Model power flows.

Run: uv run --project oracle python oracle/envelopes.py
Uses the hosting-capacity grid (tests/data/oracle/hc_mv_lv.input.json) and writes
doe_mv_lv.expected.json: per forecast step (every load scaled) the largest power that every
load node can draw (import) or feed in (export) at once, the same at each, keeping every node
voltage within 0.9..1.1 pu and every branch loading at most 1, with the binding limit and
element; a step whose forecast already breaks a limit is base_case. A second study drops
the loading limit, so the voltage band binds.

The envelope is a constant-power symmetric load per connection. Bisection runs 60 halvings.
Power Grid Model is a black box.
"""

from __future__ import annotations

import json

import numpy as np
from generate import OUT
from hosting import CAP, HALVINGS, grid, margins
from power_grid_model import ComponentType as C
from power_grid_model import DatasetType, LoadGenType, PowerGridModel, initialize_array

SCALES = [0.2, 1.0, 2.0, 3.0, 6.0]


def main() -> None:
    b, _ = grid()
    data = b.data()
    loads = data[C.sym_load].copy()
    nodes = sorted({int(n) for n in loads["node"]})
    n = len(nodes)
    probe = initialize_array(DatasetType.input, C.sym_load, n)
    probe["id"], probe["node"], probe["status"] = np.arange(b.next_id, b.next_id + n), nodes, 1
    probe["type"], probe["p_specified"], probe["q_specified"] = LoadGenType.const_power, 0.0, 0.0
    data[C.sym_load] = np.concatenate([loads, probe])
    model = PowerGridModel(data)
    # Scenarios: per step, import then export.
    cases = [(k, sign) for k in range(len(SCALES)) for sign in (1.0, -1.0)]
    studies = [{"loading": loading, "steps": study(b, model, data, loads, n, cases, loading)} for loading in (True, False)]
    (OUT / "doe_mv_lv.expected.json").write_text(json.dumps({"connections": nodes, "studies": studies}, indent=1) + "\n")
    for st in studies:
        for step in st["steps"]:
            print(st["loading"], step["scale"], *[(d, round(step[d]["p_w"]), step[d]["limit"], step[d]["element"]) for d in ("import", "export")])


def study(b, model, data, loads, n, cases, loading: bool) -> list[dict]:
    s = len(cases)

    def trial(powers: list[float]) -> list[tuple[float, str, int]]:
        update = initialize_array(DatasetType.update, C.sym_load, (s, len(loads) + n))
        update["id"] = data[C.sym_load]["id"][None, :]
        for j, (k, sign) in enumerate(cases):
            update["p_specified"][j] = np.concatenate([loads["p_specified"] * SCALES[k], np.full(n, sign * powers[j])])
            update["q_specified"][j] = np.concatenate([loads["q_specified"] * SCALES[k], np.zeros(n)])
        out = model.calculate_power_flow(update_data={C.sym_load: update}, continue_on_batch_error=True, error_tolerance=1e-12)
        result = margins(b, out, s, loading)
        failed = set(model.batch_error.failed_scenarios) if model.batch_error else set()
        return [(float("inf"), "not_converged", -1) if j in failed else m for j, m in enumerate(result)]

    base = trial([0.0] * s)
    lo, hi = [0.0] * s, [CAP] * s
    at_hi = trial(hi)
    capped = [m[0] <= 0.0 for m in at_hi]
    for _ in range(HALVINGS):
        mid = [(a + z) / 2 for a, z in zip(lo, hi)]
        for j, m in enumerate(trial(mid)):
            if m[0] <= 0.0:
                lo[j] = mid[j]
            else:
                hi[j], at_hi[j] = mid[j], m

    def result(j: int) -> dict:
        if base[j][0] > 0.0:
            return {"p_w": 0.0, "limit": "base_case", "element": base[j][2]}
        if capped[j]:
            return {"p_w": CAP, "limit": "max_power", "element": None}
        return {"p_w": lo[j], "limit": at_hi[j][1], "element": at_hi[j][2]}

    return [{"scale": SCALES[k], "import": result(2 * k), "export": result(2 * k + 1)} for k in range(len(SCALES))]

if __name__ == "__main__":
    main()
