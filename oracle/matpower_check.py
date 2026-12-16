"""MATPOWER's case files read by gridflow against MATPOWER's own power-flow equations.

The case files of MATPOWER 8.0 are fetched when the check runs (they are not under MATPOWER's
BSD license and are not stored here). The reference solves the equations of the MATPOWER User's
Manual 8.0 directly: the bus admittance matrix of §3.2 (eqs. 3.2-3.4) and Newton's method in
polar coordinates (§4.1), written here from the manual; neither MATPOWER nor pandapower is
used. Every case gridflow reads must agree in every bus voltage within 1e-8 pu.

With reactive limits (``enforce_q_lims``) every bus that holds a voltage is checked against the
complementarity conditions instead: its generators within their summed limits hold the set
point, at the upper limit the voltage is at or below it, at the lower limit at or above it.
"""

from __future__ import annotations

import re
import sys
import urllib.request

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

import gridflow

RELEASE = "8.0"
CASES = [
    "case4gs",
    "case5",
    "case6ww",
    "case9",
    "case14",
    "case24_ieee_rts",
    "case30",
    "case39",
    "case57",
    "case89pegase",
    "case118",
    "case145",
    "case300",
    "case1354pegase",
    "case2869pegase",
    "case9241pegase",
]
TOLERANCE = 1e-8


def fetch(case: str) -> str:
    url = f"https://raw.githubusercontent.com/MATPOWER/matpower/{RELEASE}/data/{case}.m"
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - a fixed https URL
        return response.read().decode("utf-8")


def matrices(text: str) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    lines = [line.split("%")[0] if "'" not in line else line for line in text.splitlines()]
    text = "\n".join(lines).replace("...\n", " ")
    base = float(re.search(r"mpc\.baseMVA\s*=\s*([^;\n]+)", text).group(1))

    def matrix(name: str) -> np.ndarray:
        body = re.search(r"mpc\." + name + r"\s*=\s*\[(.*?)\]", text, re.S).group(1)
        rows = [r.split() for r in re.split(r"[;\n]", body) if r.split()]
        return np.array([[float(x.replace("Inf", "inf")) for x in r] for r in rows])

    return base, matrix("bus"), matrix("gen"), matrix("branch")


def reference(text: str) -> dict[int, complex]:
    """Bus voltages (per unit) of MATPOWER's power flow without reactive limits."""
    base, bus, gen, branch = matrices(text)
    bus = bus[bus[:, 1] != 4]
    number = bus[:, 0].astype(int)
    index = {b: k for k, b in enumerate(number)}
    n = len(number)
    live = (branch[:, 10] > 0) & np.isin(branch[:, 0], number) & np.isin(branch[:, 1], number)
    branch = branch[live]
    f = np.array([index[int(b)] for b in branch[:, 0]], dtype=int)
    t = np.array([index[int(b)] for b in branch[:, 1]], dtype=int)
    ys = 1 / (branch[:, 2] + 1j * branch[:, 3])
    tap = np.where(branch[:, 8] == 0, 1.0, branch[:, 8]) * np.exp(1j * np.radians(branch[:, 9]))
    ytt = ys + 1j * branch[:, 4] / 2
    yff, yft, ytf = ytt / (tap * np.conj(tap)), -ys / np.conj(tap), -ys / tap
    rows, cols = np.r_[f, f, t, t], np.r_[f, t, f, t]
    y = sp.csr_matrix((np.r_[yff, yft, ytf, ytt], (rows, cols)), shape=(n, n))
    y = y + sp.diags((bus[:, 4] + 1j * bus[:, 5]) / base)
    gen = gen[(gen[:, 7] > 0) & np.isin(gen[:, 0], number)]
    kind = bus[:, 1].astype(int)
    s = -(bus[:, 2] + 1j * bus[:, 3]) / base
    v = bus[:, 7] * np.exp(1j * np.radians(bus[:, 8]))
    with_gen = set()
    for g in gen:
        k = index[int(g[0])]
        s[k] += (g[1] + 1j * g[2]) / base
        if kind[k] in (2, 3) and k not in with_gen:
            v[k] = g[5] * np.exp(1j * np.radians(bus[k, 8]))
        with_gen.add(k)
    kind = np.array([k if (k == 1 or i in with_gen) else 1 for i, k in enumerate(kind)])
    pv, pq = np.where(kind == 2)[0], np.where(kind == 1)[0]
    pvpq = np.r_[pv, pq]
    for _ in range(40):
        mismatch = v * np.conj(y @ v) - s
        residual = np.r_[mismatch[pvpq].real, mismatch[pq].imag]
        if np.max(np.abs(residual), initial=0.0) < 1e-11:
            break
        current = y @ v
        dv = sp.diags(v / np.abs(v))
        ds_dvm = sp.diags(v) @ np.conj(y @ dv) + sp.diags(np.conj(current)) @ dv
        ds_dva = 1j * sp.diags(v) @ np.conj(sp.diags(current) - y @ sp.diags(v))
        jacobian = sp.bmat(
            [
                [ds_dva[pvpq][:, pvpq].real, ds_dvm[pvpq][:, pq].real],
                [ds_dva[pq][:, pvpq].imag, ds_dvm[pq][:, pq].imag],
            ],
            format="csc",
        )
        step = -spl.spsolve(jacobian, residual)
        angle, magnitude = np.angle(v), np.abs(v)
        angle[pvpq] += step[: len(pvpq)]
        magnitude[pq] += step[len(pvpq) :]
        v = magnitude * np.exp(1j * angle)
    else:
        raise RuntimeError("MATPOWER's equations do not converge")
    return dict(zip(number.tolist(), v.tolist(), strict=True))


def compare(text: str) -> float:
    expected = reference(text)
    solution = gridflow.Grid.from_matpower(text).solve(tolerance=1e-10)
    nodes = solution.nodes
    got = dict(
        zip(nodes["node"].tolist(), (nodes["voltage"] / nodes["base"]).tolist(), strict=True)
    )
    return max(abs(got[b] - v) for b, v in expected.items())


def complementarity(text: str) -> tuple[float, int]:
    """The largest violation of the reactive-limit conditions (pu of voltage or of the limit
    range) and the number of buses at a limit, with ``enforce_q_lims``."""
    _, bus, gen, _ = matrices(text)
    kind = {int(b[0]): int(b[1]) for b in bus}
    gen = gen[gen[:, 7] > 0]
    held: dict[int, list[float]] = {}
    for g in gen:
        b = int(g[0])
        if kind.get(b) == 2:
            entry = held.setdefault(b, [g[5], 0.0, 0.0])
            entry[1] += g[4]
            entry[2] += g[3]
    solution = gridflow.Grid.from_matpower(text, enforce_q_lims=True).solve(tolerance=1e-10)
    nodes, appliances = solution.nodes, solution.appliances
    u = dict(
        zip(nodes["node"].tolist(), (abs(nodes["voltage"]) / nodes["base"]).tolist(), strict=True)
    )
    q: dict[int, float] = {}
    for node, k, value in zip(appliances["node"], appliances["kind"], appliances["q"], strict=True):
        if k == "generator":
            q[int(node)] = q.get(int(node), 0.0) + value / 1e6
    worst, limited = 0.0, 0
    for b, (vg, qmin, qmax) in held.items():
        qb, ub = q.get(b, 0.0), u[b]
        width = max(qmax - qmin, 1.0) if np.isfinite(qmax - qmin) else 1.0
        if qb >= qmax - 1e-6 * width:
            limited += 1
            violation = max(ub - vg, 0.0)
        elif qb <= qmin + 1e-6 * width:
            limited += 1
            violation = max(vg - ub, 0.0)
        else:
            violation = abs(ub - vg)
        out_of_range = max(qb - qmax, qmin - qb, 0.0) / width
        worst = max(worst, violation, out_of_range)
    return worst, limited


def main() -> int:
    failed = False
    for case in CASES:
        text = fetch(case)
        try:
            deviation = compare(text)
        except RuntimeError as e:
            print(f"{case:20} not compared: {e}", flush=True)
            continue
        except gridflow.Error as e:
            print(f"{case:20} refused: {str(e)[:160]}", flush=True)
            continue
        failed |= not deviation <= TOLERANCE
        violation, limited = complementarity(text)
        failed |= not violation <= TOLERANCE
        print(
            f"{case:20} {deviation:.1e} pu; with limits {violation:.1e}, {limited} at a limit",
            flush=True,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
