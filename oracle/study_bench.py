"""Compare voltage, branch loading and state estimation workloads including output."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from pathlib import Path

import gridflow
import numpy as np
from bench import (
    ROOT,
    C,
    CalculationMethod,
    DatasetType,
    PowerGridModel,
    initialize_array,
    json_serialize,
    measured_feeder,
    profiles,
    radial,
)

CASES = {"hourly": 8760, "quarter": 35040, "switched": 96}
THREADS = sorted({1, os.cpu_count() or 1})
TARGET = ROOT / "site/data/bench.json"
CHUNK = 512
SAMPLES = 7


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"][
        "version"
    ]
    require(gridflow.__version__ == version, "stale gridflow installation")
    return {
        "revision": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "gridflow": version,
        "pgm": importlib.metadata.version("power-grid-model"),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "arch": platform.machine(),
        "os_release": platform.release(),
        "cpus": max(THREADS),
        "native": digest(Path(gridflow._native.__file__).read_bytes()),
        "lock": digest(
            (ROOT / "oracle/uv.lock").read_bytes() + (ROOT / "Cargo.lock").read_bytes()
        ),
    }


def check_wheel(wheel):
    with zipfile.ZipFile(wheel) as archive:
        files = [
            name
            for name in archive.namelist()
            if name.startswith("gridflow/") and not name.endswith("/")
        ]
        require(
            "gridflow/__init__.py" in files
            and any(name.endswith((".so", ".pyd")) for name in files),
            "incomplete wheel",
        )
        for name in files:
            installed = Path(gridflow.__file__).parent.parent / name
            require(
                installed.is_file() and installed.read_bytes() == archive.read(name),
                "installed package differs from release wheel",
            )
    return digest(wheel.read_bytes())


def release_wheel(build):
    """Rebuild from the clean checkout and match the actual installed package."""
    require(not build["dirty"], "publication requires a clean checkout")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                "uv",
                "build",
                "--wheel",
                "--python",
                sys.executable,
                "--out-dir",
                tmp,
                "python",
            ],
            cwd=ROOT,
            check=True,
        )
        (wheel,) = Path(tmp).glob("*.whl")
        return check_wheel(wheel)


def peak():
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1024 if sys.platform == "linux" else 1
    )


def engines(case):
    require(case in CASES, "unknown workload")
    return ["eager", "chunks", "voltages", "chunk-voltages"] + (
        [] if case == "switched" else ["pgm"]
    )


def fixture(case, quick):
    if case == "switched":
        status = np.ones((96, 1))
        status[32] = 0
        text = (ROOT / "examples/feeder.json").read_text()
        return text, {"branches": {"id": [30], "status": status}}, None
    data = radial(1000, 1)
    scale = profiles(data, 24 if quick else 8760, 2)
    if case == "quarter":
        scale = scale.repeat(4, axis=0)
    loads = data[C.sym_load]
    updates = {
        "id": loads["id"],
        "p_w": scale * loads["p_specified"],
        "q_var": scale * loads["q_specified"],
    }
    return (
        json_serialize(data, dataset_type=DatasetType.input),
        {"loads": updates},
        data,
    )


def compare(reference, key, values, same_build):
    expected = reference[key]
    require(values.shape == expected.shape, f"{key} shape mismatch")
    if key == "voltage" and not same_build:
        require(
            np.allclose(values, expected, rtol=0, atol=1e-6, equal_nan=True),
            "voltage exceeds 1e-6 pu",
        )
    else:
        require(
            values.dtype == expected.dtype
            and np.array_equal(values.view("u1"), expected.view("u1")),
            f"{key} mismatch",
        )


def sample(case, engine, threads, quick, reference=None, prepare_only=False):
    require(
        engine in engines(case) and threads in THREADS,
        "unsupported engine or thread count",
    )
    text, updates, data = fixture(case, quick)
    switched = case == "switched"
    steps = len(updates["branches"]["status"] if switched else updates["loads"]["p_w"])
    start = time.perf_counter()
    if engine == "pgm":
        grid = PowerGridModel(data)
        method = CalculationMethod.iterative_current
        grid.calculate_power_flow(calculation_method=method)
    else:
        grid = (
            gridflow.Grid.from_json(text).four_wire(10.0)
            if switched
            else gridflow.Grid.from_pgm_json(text)
        )
        grid.solve()
    constructed = time.perf_counter() - start
    if prepare_only:
        return peak()
    best = (float("inf"), -1, -1)
    checked = 0
    rows = 0
    captured = []

    def consume(offset, ids, term, volt, supplied, ok):
        nonlocal checked, best, rows
        rows += volt.size
        require(offset == checked and ok.all(), "out of order or failed scenario")
        require(
            volt.shape == supplied.shape == (len(ok), len(ids)), "row count mismatch"
        )
        if switched:
            expected = ~(
                (np.arange(offset, offset + len(ok))[:, None] == 32) & (ids == 3)
            )
            require(np.array_equal(supplied, expected), "wrong island mask")
        else:
            require(
                supplied.all() and len(ids) == 1000, "unexpected outage or missing node"
            )
        phase = term != "n"
        mask = supplied & phase
        valid = np.where(mask, volt, np.inf)
        require(np.isfinite(valid[mask]).all(), "non-finite supplied voltage")
        k, r = divmod(int(valid.argmin()), len(ids))
        best = min(best, (float(valid[k, r]), offset + k, r))
        if reference:
            captured.append(
                (ids.copy(), term.copy(), volt.copy(), supplied.copy(), ok.copy())
            )
        checked += len(ok)

    begin = time.perf_counter()
    if engine == "pgm":
        load = updates["loads"]
        update = initialize_array(DatasetType.update, C.sym_load, load["p_w"].shape)
        update["id"], update["p_specified"], update["q_specified"] = (
            load["id"],
            load["p_w"],
            load["q_var"],
        )
        solving = time.perf_counter()
        out = grid.calculate_power_flow(
            symmetric=True,
            error_tolerance=1e-8,
            calculation_method=method,
            update_data={C.sym_load: update},
            threading=-1 if threads == 1 else 0,
            output_component_types={C.node: ["id", "energized", "u_pu"]},
        )[C.node]
        solve_s = time.perf_counter() - solving
        ids = out["id"][0].astype("i8")
        require((out["id"] == ids).all(), "inconsistent node order")
        consume(
            0,
            ids,
            np.full(len(ids), "a"),
            out["u_pu"],
            out["energized"].astype(bool),
            np.ones(steps, bool),
        )
    else:
        args = {
            "threads": threads,
            "symmetry": "asymmetric" if switched else "symmetric",
        }
        if engine in ("chunks", "chunk-voltages"):
            parts = grid.solve_batch_chunks(updates, chunk_size=CHUNK, **args)
        else:
            parts = iter([(0, grid.solve_batch(updates, **args))])
        solve_s = time.perf_counter() - begin
        while True:
            solving = time.perf_counter()
            item = next(parts, None)
            solve_s += time.perf_counter() - solving
            if item is None:
                break
            offset, part = item
            nodes = (
                part.voltages()
                if engine in ("voltages", "chunk-voltages")
                else part.nodes
            )
            consume(
                offset,
                nodes["node"],
                nodes["terminal"].astype("U1"),
                nodes["u_neutral_pu"],
                nodes["energized"],
                part.ok,
            )
            del item, part, nodes
    elapsed = time.perf_counter() - begin
    rss = peak()
    require(checked == steps and np.isfinite(best[0]), "incomplete study")
    if reference:
        ids, term = captured[0][:2]
        require(
            all(
                np.array_equal(x[0], ids) and np.array_equal(x[1], term)
                for x in captured
            ),
            "chunk keys changed",
        )
        columns = dict(
            node=ids,
            terminal=term,
            **{
                name: np.concatenate([x[i] for x in captured])
                for i, name in enumerate(("voltage", "supply", "success"), 2)
            },
        )
        if engine == "eager":
            np.savez(reference, **columns)
        else:
            with np.load(reference) as expected:
                for key, value in columns.items():
                    compare(expected, key, value, engine != "pgm")
    fixture_hash = hashlib.sha256(text.encode())
    for spec in updates.values():
        for value in spec.values():
            fixture_hash.update(np.ascontiguousarray(value))
    return {
        "seconds": elapsed,
        "construct_warm_s": constructed,
        "solve_s": solve_s,
        "peak_rss_bytes": rss,
        "minimum": best,
        "steps": steps,
        "checked_rows": rows,
        "fixture": fixture_hash.hexdigest(),
    }


def worker(case, engine, threads, quick, reference=None, prepare_only=False):
    require(engine in engines(case) and threads in THREADS, "unsupported sample")
    args = [
        sys.executable,
        __file__,
        "--worker",
        json.dumps([case, engine, threads, quick, reference, prepare_only]),
    ]
    return json.loads(subprocess.check_output(args, text=True))


def summarize(samples, prepared):
    seconds = [s["seconds"] for s in samples]
    q1, med, q3 = statistics.quantiles(seconds, n=4, method="inclusive")
    rss = [s["peak_rss_bytes"] for s in samples]
    peak_bytes = statistics.median(rss) if None not in rss else None
    return {
        "samples": samples,
        "median_s": med,
        "iqr_s": q3 - q1,
        "peak_rss_bytes": peak_bytes,
        "prepared_rss_bytes": prepared,
        "rss_note": None if peak_bytes else "RSS unavailable on this platform",
    }


def run(quick=False):
    rows = []
    for case in CASES:
        for threads in THREADS:
            names = engines(case)
            with tempfile.TemporaryDirectory() as tmp:
                reference = str(Path(tmp) / "answer.npz")
                checks = {e: worker(case, e, threads, quick, reference) for e in names}
            baseline = checks["eager"]
            prepared = {
                e: worker(case, e, threads, quick, prepare_only=True) for e in names
            }
            samples = {e: [] for e in names}
            for i in range(2 if quick else SAMPLES):
                for engine in names[i % len(names) :] + names[: i % len(names)]:
                    result = worker(case, engine, threads, quick)
                    for key in ["fixture", "steps", "checked_rows"]:
                        require(result[key] == baseline[key], f"mismatched {key}")
                    require(
                        result["minimum"] == checks[engine]["minimum"],
                        "timed answer changed",
                    )
                    samples[engine].append(result)
            for engine in names:
                row = dict(
                    case=case,
                    threads=threads,
                    engine=engine,
                    steps_measured=baseline["steps"],
                    steps_projected=None,
                    fixture=baseline["fixture"],
                    checked_rows=baseline["checked_rows"],
                    verdict="pass",
                    **summarize(samples[engine], prepared[engine]),
                )
                print(
                    case,
                    threads,
                    engine,
                    round(row["median_s"], 4),
                    row["peak_rss_bytes"],
                    flush=True,
                )
                rows.append(row)
    return rows


def drift(rows, previous):
    old = {(r["fixture"], r["threads"], r["engine"]): r["median_s"] for r in previous}
    for r in rows:
        prior = old.get((r["fixture"], r["threads"], r["engine"]))
        if prior and abs(r["median_s"] / prior - 1) > 0.1:
            print(
                "Review timing drift over 10%",
                r["case"],
                r["threads"],
                r["engine"],
                file=sys.stderr,
            )


def publish(report, target):
    require(
        not report["quick"] and not report["build"]["dirty"] and report["wheel"],
        "release build required",
    )
    require(report["build"] == identity(), "build changed during study")
    fixtures = {}
    expected = {(c, t, e) for c in CASES for t in THREADS for e in engines(c)}
    for row in report["results"]:
        key = (row["case"], row["threads"], row["engine"])
        require(
            key in expected
            and row["verdict"] == "pass"
            and row["steps_measured"] == CASES[key[0]],
            "invalid workload",
        )
        expected.remove(key)
        require(
            fixtures.setdefault(row["case"], row["fixture"]) == row["fixture"],
            "mismatched fixture",
        )
        for sample in row["samples"]:
            require(
                sample["steps"] == row["steps_measured"]
                and sample["fixture"] == row["fixture"]
                and sample["checked_rows"] == row["checked_rows"]
                and sample["seconds"] > 0,
                "invalid sample identity",
            )
        require(
            len(row["samples"]) == SAMPLES
            and statistics.median(s["seconds"] for s in row["samples"])
            == row["median_s"],
            "invalid samples",
        )
    require(not expected, "incomplete report")
    out = json.loads(target.read_text())
    old = out.get("study", {})
    if all(
        old.get("build", {}).get(k) == report["build"][k]
        for k in ("arch", "system", "cpus")
    ):
        drift(report["results"], old.get("results", []))
    out["study"] = report
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / target.name
        stage.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        stage.replace(target)


def loading_sample(engine, quick=False):
    """The same hourly input and peak reduction for both branch readers."""
    require(engine in ("branches", "loadings"), "unknown loading reader")
    text, updates, _ = fixture("hourly", quick)
    grid = gridflow.Grid.from_pgm_json(text)
    grid.solve()
    start = time.perf_counter()
    batch = grid.solve_batch(updates, threads=max(THREADS), symmetry="symmetric")
    solved = time.perf_counter()
    require(batch.ok.all(), "failed loading scenario")
    table = batch.branches if engine == "branches" else batch.loadings()
    loading = table["loading"]
    step, row = np.unravel_index(np.nanargmax(loading), loading.shape)
    end = time.perf_counter()
    rss = peak()
    # Compare every output bit outside the timed interval, including keys and NaNs.
    answer = hashlib.sha256(table["id"])
    answer.update(json.dumps(table["kind"].tolist()).encode())
    answer.update(loading)
    return {
        "seconds": end - start,
        "read_s": end - solved,
        "peak_rss_bytes": rss,
        "maximum": [
            float(loading[step, row]),
            int(step),
            int(row),
            int(table["id"][row]),
        ],
        "digest": answer.hexdigest(),
    }


def loading_study():
    samples = {"branches": [], "loadings": []}
    expected = None
    for i in range(SAMPLES):
        for engine in reversed(samples) if i % 2 else samples:
            args = [sys.executable, __file__, "--loading-worker", engine]
            result = json.loads(subprocess.check_output(args, text=True))
            answer = (result["digest"], result["maximum"])
            if expected is None:
                expected = answer
            require(answer == expected, "branch loading results differ")
            samples[engine].append(result)
    return {
        name: {
            **summarize(rows, None),
            "median_read_s": statistics.median(r["read_s"] for r in rows),
        }
        for name, rows in samples.items()
    }


ESTIMATE_PATHS = ("single", "batch", "chunks")
ESTIMATE_STEPS = 512
ESTIMATE_CHUNK = 64


def estimate_sample(engine, stride, quick=False):
    """Consume matched estimates including the objective and complex node voltages."""
    require(engine in ESTIMATE_PATHS, "unknown estimate reader")
    steps = 9 if quick else ESTIMATE_STEPS
    data = measured_feeder(radial(20 if quick else 1000), stride)
    sensors = data[C.sym_power_sensor]
    scales = np.array([0.75, 1.0, 1.15, 0.9])[:, None]
    p = scales * sensors["p_measured"]
    q = scales * sensors["q_measured"]
    order = np.arange(steps) % len(scales)
    updates = {
        "measurements": {"id": sensors["id"], "value": p[order], "q_var": q[order]}
    }
    grids = []
    for active, reactive in zip(p, q, strict=True):
        sensors["p_measured"], sensors["q_measured"] = active, reactive
        text = json_serialize(data, dataset_type=DatasetType.input)
        grid = gridflow.Grid.from_pgm_json(text)
        grid.estimate(symmetry="symmetric")
        grids.append(grid)
    grid = grids[0]
    expected_ids = data[C.node]["id"]
    voltages = hashlib.sha256()
    objectives = hashlib.sha256()
    seen = 0

    def consume(nodes, objective):
        nonlocal seen
        v = nodes["voltage"]
        require(
            np.array_equal(nodes["node"], expected_ids) and nodes["energized"].all(),
            "wrong estimate node order or supply",
        )
        require(
            np.isfinite(v).all() and np.isfinite(objective).all(), "invalid estimate"
        )
        require(v.size == len(data[C.node]) * len(objective), "wrong estimate shape")
        voltages.update(np.ascontiguousarray(v))
        objectives.update(np.ascontiguousarray(objective))
        seen += len(objective)

    start = time.perf_counter()
    if engine == "single":
        for index in order:
            result = grids[index].estimate(symmetry="symmetric")
            consume(result.solution.nodes, np.array([result.objective]))
    else:
        if engine == "chunks":
            parts = grid.estimate_batch_chunks(
                updates,
                chunk_size=4 if quick else ESTIMATE_CHUNK,
                symmetry="symmetric",
                threads=1,
            )
        else:
            parts = [(0, grid.estimate_batch(updates, symmetry="symmetric", threads=1))]
        for offset, part in parts:
            require(offset == seen and part.ok.all(), "incomplete estimate batch")
            consume(part.nodes, part.objective)
            del part
    seconds = time.perf_counter() - start
    require(seen == steps, "missing estimates")
    return {
        "seconds": seconds,
        "peak_rss_bytes": peak(),
        "meters": len(sensors),
        "voltage": voltages.hexdigest(),
        "objective": objectives.hexdigest(),
    }


def estimate_study(stride):
    rows = {k: [] for k in ESTIMATE_PATHS}
    expected = None
    for i in range(SAMPLES):
        shift = i % len(ESTIMATE_PATHS)
        for engine in ESTIMATE_PATHS[shift:] + ESTIMATE_PATHS[:shift]:
            args = [sys.executable, __file__, "--estimate-worker", engine, str(stride)]
            sample = json.loads(subprocess.check_output(args, text=True))
            answer = (sample["meters"], sample["voltage"], sample["objective"])
            if expected is None:
                expected = answer
            require(answer == expected, "estimate results differ")
            rows[engine].append(sample)
    return {name: summarize(samples, None) for name, samples in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--publish", action="store_true")
    mode.add_argument(
        "--loadings", action="store_true", help="compare hourly branch readers locally"
    )
    mode.add_argument(
        "--loading-worker", choices=["branches", "loadings"], help=argparse.SUPPRESS
    )
    mode.add_argument(
        "--estimates",
        action="store_true",
        help="compare matched state estimates locally",
    )
    mode.add_argument("--estimate-worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.estimate_worker:
        engine, stride = args.estimate_worker
        print(json.dumps(estimate_sample(engine, int(stride)), allow_nan=False))
        return
    if args.estimates:
        report = {
            "build": identity(),
            "threads": 1,
            "steps": ESTIMATE_STEPS,
            "chunk_size": ESTIMATE_CHUNK,
            "results": {"sparse": estimate_study(7), "full": estimate_study(1)},
        }
        target = Path(tempfile.mkdtemp()) / "estimates.json"
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(target)
        return
    if args.loading_worker:
        print(json.dumps(loading_sample(args.loading_worker), allow_nan=False))
        return
    if args.loadings:
        report = {
            "build": identity(),
            "threads": max(THREADS),
            "steps": CASES["hourly"],
            "results": loading_study(),
        }
        target = Path(tempfile.mkdtemp()) / "loadings.json"
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(target)
        return
    if args.worker:
        case, engine, threads, quick, reference, prepare_only = json.loads(args.worker)
        print(json.dumps(sample(case, engine, threads, quick, reference, prepare_only)))
        return
    build = identity()
    wheel = release_wheel(build) if args.publish else None
    report = {
        "schema": 2,
        "build": build,
        "wheel": wheel,
        "quick": args.quick,
        "chunk_size": CHUNK,
        "scope": "profile conversion through minimum supplied phase voltage, pu",
        "seeds": [1, 2],
        "tolerance": 1e-8,
        "methods": {"gridflow": "auto", "pgm": "iterative_current"},
        "axis": {
            "hourly": "1 h",
            "quarter": "15 min repeated hourly profiles",
            "switched": "15 min, outage at 32",
        },
        "voltage": "phase to neutral where present, otherwise phase to earth",
        "skipped": {"switched/pgm": "explicit four-wire case"},
        "results": run(args.quick),
    }
    if args.publish:
        publish(report, TARGET)
        target = TARGET
    else:
        target = Path(tempfile.mkdtemp()) / "study.json"
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(target)


if __name__ == "__main__":
    main()
