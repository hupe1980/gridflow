"""The ``gridflow`` command: every calculation of the package from the shell.

    gridflow solve grid.json                       # node voltages as a table
    gridflow solve grid.json --table branches -f csv > branches.csv
    gridflow solve grid.json --batch update.json   # Power Grid Model batch update
    gridflow hosting-capacity grid.json --max-change 0.03
    gridflow contingencies grid.json --violated    # N-1: outages that break a limit
    gridflow envelopes grid.json --batch day.json  # import and export envelopes per step
    gridflow solve simbench-folder --four-wire 10  # four-wire, 10 ohm earthing per customer
    gridflow check grid.json --voltages v.csv      # another tool's voltages: islands balance?

A grid is a file of gridflow, Power Grid Model or pandapower JSON, or a folder of SimBench CSV
tables.

Output is an aligned table on a terminal and CSV otherwise (``--format`` chooses); complex
columns become ``_re`` and ``_im`` columns. A grid that cannot be loaded or solved prints
every problem to stderr and exits with status 1. What a pandapower or SimBench import or the
four-wire build filled in is noted on stderr (``--quiet`` leaves it out).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterator, Sequence
from typing import Any, TextIO, get_args

import numpy as np

from . import (
    Assumption,
    Error,
    Grid,
    Sensitivities,
    Table,
    __version__,
    _ExampleName,
    _native,
    load,
    read_text,
)

_BATCH_TABLES = ("nodes", "voltages", "loadings", "branches", "appliances", "regulators")
_SOLUTION_TABLES = (
    "nodes",
    "branches",
    "conductors",
    "appliances",
    "connections",
    "regulators",
    "islands",
)


def _records(table: Table) -> tuple[list[str], Iterator[tuple[Any, ...]]]:
    """Column names and rows, complex columns split into real and imaginary parts."""
    names: list[str] = []
    columns: list[Any] = []
    for name, column in table.items():
        if np.iscomplexobj(column):
            names += [f"{name}_re", f"{name}_im"]
            columns += [column.real, column.imag]
        else:
            names.append(name)
            columns.append(column)
    shape = next((c.shape for c in columns if c.ndim == 2), None)
    if shape is None:
        return names, zip(*(map(_plain, c) for c in columns), strict=True)

    def batch_rows(scenarios: int) -> Iterator[tuple[Any, ...]]:
        # Convert one scenario at a time. Never tile row keys over the full batch.
        for k in range(scenarios):
            values = [(c[k] if c.ndim == 2 else c).tolist() for c in columns]
            for row in zip(*values, strict=True):
                yield (k, *row)

    return ["scenario", *names], batch_rows(shape[0])


def _printable(text: str) -> str:
    """``text`` with control characters escaped: names come from the grid's file."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in text)


def notes(assumptions: Sequence[Assumption], shown: int = 10) -> list[str]:
    """The assumptions of an import as lines, one per table and rule with the others counted."""
    groups: dict[tuple[str, str], list[Assumption]] = {}
    for a in assumptions:
        groups.setdefault((a["table"], a["rule"]), []).append(a)
    lines = []
    for (table, rule), group in list(groups.items())[:shown]:
        more = f" (and {len(group) - 1} more {table} rows)" if len(group) > 1 else ""
        lines.append(f"  - {_printable(group[0]['message'])} [{rule}]{more}")
    if len(groups) > shown:
        lines.append(f"  - {len(groups) - shown} more kinds of assumptions")
    return lines


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _text(value: Any) -> str:
    if isinstance(value, float):
        return "" if math.isnan(value) else f"{value:.6g}"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def write(table: Table, fmt: str, out: TextIO) -> None:
    """Write a table as ``table`` (aligned), ``csv`` or ``json`` (records; NaN as null)."""
    names, rows = _records(table)
    if fmt == "csv":
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(names)
        for row in rows:
            writer.writerow(["" if isinstance(v, float) and math.isnan(v) else v for v in row])
    elif fmt == "json":
        out.write("[")
        for i, row in enumerate(rows):
            record = {
                n: None if isinstance(v, float) and math.isnan(v) else v
                for n, v in zip(names, row, strict=True)
            }
            out.write((",\n" if i else "\n") + json.dumps(record))
        out.write("]\n")
    else:
        cells = [names] + [[_printable(_text(v)) for v in row] for row in rows]
        widths = [max(len(r[i]) for r in cells) for i in range(len(names))]
        numeric = [all(_numeric(r[i]) for r in cells[1:]) for i in range(len(names))]
        for r in cells:
            out.write(
                "  ".join(
                    c.rjust(w) if num else c.ljust(w)
                    for c, w, num in zip(r, widths, numeric, strict=True)
                ).rstrip()
                + "\n"
            )


def _numeric(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return text == ""
    return True


def _earthing(text: str) -> complex | None:
    """An earthing impedance in ohms (``10``, ``10+2j``), or ``none``."""
    if text.strip().lower() == "none":
        return None
    try:
        return complex(text.replace(" ", ""))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an impedance in ohms or none: {text!r}") from None


def _ids(text: str) -> list[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma-separated list of ids: {text!r}") from None


def _matrix(s: Sensitivities, name: str) -> Table:
    """A sensitivity matrix in wide form: the row labels, then one column per site (``3``, or
    ``3:a`` on one phase) or per transformer with a tap."""
    if name.endswith("dtap"):
        labels = [str(t) for t in s.taps["transformer"]]
    else:
        sites = zip(s.sites["node"], s.sites["phase"], strict=True)
        labels = [f"{node}:{phase}" if phase else str(node) for node, phase in sites]
    rows = s.voltages if name.startswith("du") else s.branches
    return Table({**rows, **dict(zip(labels, getattr(s, name).T, strict=True))})


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gridflow",
        description="Power flow, state estimation, short circuit, hosting capacity, "
        "contingencies, operating envelopes and sensitivities for distribution grids. "
        "GRID is a file of gridflow, Power Grid Model or pandapower JSON, a MATPOWER case file, "
        "a CGMES model (folder, zip or XML) or a folder of SimBench CSV tables (detected).",
    )
    p.add_argument("--version", action="version", version=f"gridflow {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def grid(c: argparse.ArgumentParser) -> argparse.ArgumentParser:
        c.add_argument(
            "grid", metavar="GRID", help="grid file, CGMES folder or zip, or SimBench folder"
        )
        c.add_argument("-q", "--quiet", action="store_true", help="no notes on what was assumed")
        c.add_argument(
            "--four-wire",
            metavar="OHMS",
            type=_earthing,
            default=False,
            help="build the low-voltage part four-wire, the neutral earthed through OHMS at each "
            "customer (none: at the substation only)",
        )
        return c

    def command(name: str, help: str) -> argparse.ArgumentParser:
        c = grid(sub.add_parser(name, help=help, description=help))
        c.add_argument(
            "-f",
            "--format",
            choices=("table", "csv", "json"),
            help="output format (default: table on a terminal, csv otherwise)",
        )
        c.add_argument("-o", "--output", metavar="FILE", help="write to FILE instead of stdout")
        return c

    def solver(c: argparse.ArgumentParser, method: bool = True, taps: bool = True) -> None:
        c.add_argument("--symmetry", choices=("auto", "symmetric", "asymmetric"), default="auto")
        if method:
            c.add_argument("--method", choices=("auto", "fixed_point", "newton"), default="auto")
        if taps:
            c.add_argument("--taps", choices=("band", "lowest", "highest", "hold"), default="band")
        c.add_argument("--tolerance", type=float, default=1e-8, help="per unit (default 1e-8)")

    demo = sub.add_parser("example", help="print a built-in grid as JSON")
    demo.add_argument(
        "name", choices=get_args(_ExampleName), nargs="?", default="feeder", help="default: feeder"
    )

    c = command(
        "check",
        "validate a grid and report every problem; with --voltages, check voltages computed "
        "elsewhere against it (Kirchhoff's current law per island)",
    )
    c.add_argument(
        "--voltages",
        metavar="CSV",
        help=(
            "phase-to-earth voltages to check, one row per conductor: node, terminal and "
            "voltage_re, voltage_im (as solve --table nodes writes them) or u, angle_deg"
        ),
    )
    c.add_argument("--table", choices=_SOLUTION_TABLES, default="islands")
    c.add_argument("--symmetry", choices=("auto", "symmetric", "asymmetric"), default="auto")

    c = command("solve", "solve the power flow and print a result table")
    c.add_argument("--table", choices=(*_SOLUTION_TABLES, "voltages", "loadings"), default="nodes")
    inputs = c.add_mutually_exclusive_group()
    inputs.add_argument(
        "--batch",
        metavar="UPDATE",
        help="Power Grid Model batch update JSON: solve every scenario (long form, "
        "with a scenario column)",
    )
    inputs.add_argument(
        "--profiles",
        metavar="JSON",
        help="native profile arrays by component, one row per scenario (null keeps the grid value)",
    )
    c.add_argument("--threads", type=int, help="worker threads for batch solves (default: all)")
    solver(c)

    c = command("estimate", "estimate the state from the grid's measurements")
    c.add_argument(
        "--table",
        choices=("measurements", "taps", "held-out", "steps", *_SOLUTION_TABLES),
        default="measurements",
    )
    c.add_argument("--pseudo-sigma", type=float, default=0.5, help="relative (default 0.5)")
    c.add_argument(
        "--taps",
        nargs="?",
        const="all",
        metavar="IDS",
        help="estimate tap positions too: of every transformer that qualifies, or these ids",
    )
    c.add_argument(
        "--held-out",
        type=_ids,
        default=[],
        metavar="IDS",
        help="measurement ids kept out of the fit and compared with the estimate",
    )
    c.add_argument(
        "--profiles",
        metavar="JSON",
        help="a recorded series: native profile arrays by component, measurements included "
        "(NaN a missing reading); --taps then estimates each tap once from every step "
        "(tables taps, held-out and steps)",
    )
    solver(c, method=False, taps=False)

    c = command("observability", "sources and taps the measurements do not determine")
    c.add_argument("--taps", type=_ids, metavar="IDS", help="transformer ids (default: all)")
    c.add_argument(
        "--held-out", type=_ids, default=[], metavar="IDS", help="measurement ids that do not count"
    )
    c.add_argument("--pseudo-sigma", type=float, default=0.5, help="relative (default 0.5)")
    c.add_argument("--symmetry", choices=("auto", "symmetric", "asymmetric"), default="auto")

    c = command("short-circuit", "IEC 60909 short-circuit currents at every node")
    c.add_argument("--case", choices=("max", "min"), default="max")
    c.add_argument(
        "--lv-tolerance",
        type=int,
        choices=(6, 10),
        default=10,
        help="voltage tolerance up to 1 kV in percent, for the voltage factor (default 10)",
    )
    c.add_argument("--nodes", type=_ids, help="comma-separated node ids (default: all)")

    c = command("hosting-capacity", "largest generation or load per node within limits")
    c.add_argument("--direction", choices=("generation", "load"), default="generation")
    c.add_argument("--phase", choices=("a", "b", "c"), help="single-phase unit on this phase")
    c.add_argument("--cos-phi", type=float, default=1.0)
    c.add_argument("--u-min", type=float, default=0.9, help="per unit (default 0.9)")
    c.add_argument("--u-max", type=float, default=1.1, help="per unit (default 1.1)")
    c.add_argument("--max-change", type=float, help="largest voltage change, per unit")
    c.add_argument("--max-loading", type=float, default=1.0)
    c.add_argument("--nodes", type=_ids, help="comma-separated node ids (default: all)")
    c.add_argument("--together", action="store_true", help="the same power at every node at once")
    c.add_argument("--taps", choices=("band", "lowest", "highest", "hold"), default="band")

    c = command("contingencies", "N-1: the grid with each branch out of service in turn")
    c.add_argument(
        "--branches", type=_ids, help="comma-separated branch ids (default: lines, transformers)"
    )
    c.add_argument("--u-min", type=float, default=0.9, help="per unit (default 0.9)")
    c.add_argument("--u-max", type=float, default=1.1, help="per unit (default 1.1)")
    c.add_argument("--max-loading", type=float, default=1.0)
    c.add_argument("--violated", action="store_true", help="only rows that break a limit")
    c.add_argument("--symmetry", choices=("auto", "symmetric", "asymmetric"), default="auto")
    c.add_argument("--taps", choices=("band", "lowest", "highest", "hold"), default="band")

    c = command("envelopes", "import and export envelopes per forecast step")
    c.add_argument(
        "--batch", metavar="UPDATE", help="Power Grid Model batch update JSON: the forecast steps"
    )
    c.add_argument(
        "--nodes",
        type=_ids,
        help="comma-separated connection nodes (default: loads and generators)",
    )
    c.add_argument("--cos-phi", type=float, default=1.0)
    c.add_argument("--u-min", type=float, default=0.9, help="per unit (default 0.9)")
    c.add_argument("--u-max", type=float, default=1.1, help="per unit (default 1.1)")
    c.add_argument("--max-loading", type=float, default=1.0)
    c.add_argument("--threads", type=int, help="worker threads (default: all)")
    c.add_argument("--symmetry", choices=("auto", "symmetric", "asymmetric"), default="auto")
    c.add_argument("--taps", choices=("band", "lowest", "highest", "hold"), default="band")

    c = command("sensitivities", "voltage or loading derivatives per watt, var or tap position")
    c.add_argument(
        "--of",
        choices=("du_dp", "du_dq", "du_dtap", "dloading_dp", "dloading_dq", "dloading_dtap"),
        default="du_dp",
        help="the matrix: one column per site or tap (default du_dp, V/W)",
    )
    c.add_argument("--nodes", type=_ids, help="comma-separated site ids (default: all)")
    c.add_argument(
        "--transformers", type=_ids, help="comma-separated ids for a tap matrix (default: all)"
    )
    c.add_argument(
        "--phase",
        choices=("a", "b", "c", "each"),
        help="power on this phase, or on each in turn (default: spread over the phases)",
    )
    c.add_argument("--symmetry", choices=("auto", "symmetric", "asymmetric"), default="auto")
    c.add_argument("--taps", choices=("band", "lowest", "highest", "hold"), default="band")
    return p


def _run(args: argparse.Namespace) -> Table | None:
    grid: Grid = load(args.grid)
    if args.four_wire is not False:
        grid = grid.four_wire(args.four_wire)
    if grid.assumptions and not args.quiet:
        print("gridflow: assumed:", *notes(grid.assumptions), sep="\n", file=sys.stderr)
    if args.command == "check" and args.voltages:
        checked = grid.check(_voltages(read_text(args.voltages)), symmetry=args.symmetry)
        return getattr(checked, args.table)  # type: ignore[no-any-return]
    if args.command == "check":
        model = json.loads(grid.to_json())
        counts = ", ".join(f"{len(v)} {k}" for k, v in model.items() if isinstance(v, list) and v)
        print(f"{args.grid}: valid ({counts})")
        return None
    table = _compute(args, grid)
    names = grid.names
    key = next((k for k in ("id", "node") if k in table and table[k].ndim == 1), None)
    if not names or key is None:
        return table
    columns: dict[str, Any] = {}
    for k in table:
        columns[k] = table[k]
        if k == key:
            columns["name"] = np.array([names.get(int(i), "") for i in table[k]], dtype=object)
    return Table(columns)


def _voltages(text: str) -> dict[str, Any]:
    """Phase-to-earth voltages from CSV: ``node,terminal`` and either ``voltage_re,voltage_im``
    in volts, as ``solve --table nodes`` writes them, or ``u,angle_deg``, magnitude in volts and
    angle in degrees, as other tools export them. Other columns are ignored."""
    reader = csv.DictReader(text.splitlines())
    columns = reader.fieldnames or []
    if "voltage_re" in columns and "voltage_im" in columns:
        wanted, polar = ("node", "terminal", "voltage_re", "voltage_im"), False
    else:
        wanted, polar = ("node", "terminal", "u", "angle_deg"), True
    missing = [c for c in wanted if c not in columns]
    if missing:
        raise Error(
            "voltages CSV needs the columns node, terminal and either voltage_re, voltage_im or "
            f"u, angle_deg; missing {', '.join(missing)}"
        )
    nodes: list[int] = []
    terminals: list[str] = []
    values: list[complex] = []
    for line, row in enumerate(reader, start=2):
        try:
            nodes.append(int(row["node"]))
            x, y = float(row[wanted[2]]), float(row[wanted[3]])
        except (TypeError, ValueError):
            fields = ",".join(_printable(str(row.get(c))) for c in wanted)
            raise Error(
                f"voltages CSV line {line}: not a node id and two numbers: {fields}"
            ) from None
        terminal = str(row["terminal"]).strip().lower()
        if terminal not in ("a", "b", "c", "n"):
            raise Error(
                f"voltages CSV line {line}: terminal must be a, b, c or n, "
                f"not {_printable(terminal)!r}"
            )
        terminals.append(terminal)
        if polar:
            angle = math.radians(y)
            values.append(complex(x * math.cos(angle), x * math.sin(angle)))
        else:
            values.append(complex(x, y))
    return {"node": nodes, "terminal": terminals, "voltage": np.asarray(values, dtype=complex)}


def _profiles(text: str) -> dict[str, dict[str, Any]]:
    """Read native profile columns without silently overwriting a field or truncating an id."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate component or profile field")
        return obj

    updates = json.loads(text, object_pairs_hook=unique)
    if not isinstance(updates, dict) or not updates:
        raise ValueError("expected an object with profile components")
    for component, spec in updates.items():
        if not isinstance(spec, dict) or "id" not in spec or len(spec) < 2:
            raise ValueError(f"{component} needs id and at least one profile field")
        ids = spec["id"]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{component}.id must be a nonempty array of integers")
    return updates


def _compute(args: argparse.Namespace, grid: Grid) -> Table:
    if args.command == "solve":
        options: dict[str, Any] = {
            "symmetry": args.symmetry,
            "method": args.method,
            "tolerance": args.tolerance,
            "taps": args.taps,
        }
        if args.batch or args.profiles:
            if args.profiles:
                try:
                    updates = _profiles(read_text(args.profiles))
                    batch = grid.solve_batch(updates, threads=args.threads, **options)
                except (ValueError, TypeError, OverflowError, RecursionError) as exc:
                    raise Error(f"invalid profiles: {str(exc)!r}") from exc
            else:
                batch = grid.solve_batch(read_text(args.batch), threads=args.threads, **options)
            if not batch.ok.all():
                failed = np.flatnonzero(~batch.ok)
                print(
                    f"warning: {len(failed)} scenarios failed, first {int(failed[0])}: "
                    f"{batch.error(int(failed[0]))}",
                    file=sys.stderr,
                )
            table: Table
            if args.table == "voltages":
                table = batch.voltages()
            elif args.table == "loadings":
                table = batch.loadings()
            else:
                table = getattr(batch, args.table)
            ok = np.broadcast_to(batch.ok[:, None], (len(batch.ok), table.rows))
            return Table({**table, "ok": ok})
        return getattr(grid.solve(**options), args.table)  # type: ignore[no-any-return]
    if args.command == "estimate":
        taps: bool | list[int] = False
        if args.taps is not None:
            taps = True if args.taps == "all" else _ids(args.taps)
        if args.profiles:
            try:
                updates = _profiles(read_text(args.profiles))
            except ValueError as exc:
                raise Error(f"invalid profiles: {str(exc)!r}") from exc
            series = grid.estimate_batch(
                updates,
                symmetry=args.symmetry,
                tolerance=args.tolerance,
                pseudo_sigma=args.pseudo_sigma,
                taps=taps,
                held_out=args.held_out,
            )
            scenario = np.arange(len(series))
            if args.table == "taps":
                return series.estimated_taps
            if args.table == "held-out":
                return Table({"scenario": scenario, **series.held_out, "ok": series.ok})
            if args.table == "steps":
                return Table({"scenario": scenario, "ok": series.ok, "objective": series.objective})
            raise Error("with --profiles, --table is taps, held-out or steps")
        if args.table == "steps":
            raise Error("--table steps needs --profiles")
        est = grid.estimate(
            symmetry=args.symmetry,
            tolerance=args.tolerance,
            pseudo_sigma=args.pseudo_sigma,
            taps=taps,
            held_out=args.held_out,
        )
        if args.table == "measurements":
            return est.measurements
        if args.table == "taps":
            return est.taps
        if args.table == "held-out":
            errors = est.held_out
            return Table({k: np.array([v]) for k, v in errors.items()})
        return getattr(est.solution, args.table)  # type: ignore[no-any-return]
    if args.command == "observability":
        obs = grid.observability(
            taps=True if args.taps is None else args.taps,
            symmetry=args.symmetry,
            pseudo_sigma=args.pseudo_sigma,
            held_out=args.held_out,
        )
        kinds = ["source"] * len(obs["sources"]) + ["transformer"] * len(obs["taps"])
        ids = obs["sources"] + obs["taps"]
        return Table({"kind": np.array(kinds, dtype=object), "id": np.array(ids, dtype=np.int64)})
    if args.command == "short-circuit":
        return grid.short_circuit(
            case=args.case, nodes=args.nodes, lv_tolerance_percent=args.lv_tolerance
        )
    if args.command == "hosting-capacity":
        return grid.hosting_capacity(
            direction=args.direction,
            phase=args.phase,
            cos_phi=args.cos_phi,
            u_min_pu=args.u_min,
            u_max_pu=args.u_max,
            max_change_pu=args.max_change,
            max_loading=args.max_loading,
            nodes=args.nodes,
            together=args.together,
            taps=args.taps,
        )
    if args.command == "contingencies":
        n1 = grid.contingencies(
            branches=args.branches,
            u_min_pu=args.u_min,
            u_max_pu=args.u_max,
            max_loading=args.max_loading,
            symmetry=args.symmetry,
            taps=args.taps,
        )
        if not args.violated:
            return n1
        keep = n1["violated"]
        return Table({name: n1[name][keep] for name in n1})
    if args.command == "envelopes":
        return grid.envelopes(
            read_text(args.batch) if args.batch else None,
            nodes=args.nodes,
            cos_phi=args.cos_phi,
            u_min_pu=args.u_min,
            u_max_pu=args.u_max,
            max_loading=args.max_loading,
            symmetry=args.symmetry,
            taps=args.taps,
            threads=args.threads,
        )
    of_taps = args.of.endswith("dtap")  # only the columns that are printed
    s = grid.sensitivities(
        nodes=[] if of_taps else args.nodes,
        phase=args.phase,
        transformers=args.transformers if of_taps else [],
        symmetry=args.symmetry,
        taps=args.taps,
    )
    return _matrix(s, args.of)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit status (0 ok, 1 failed, 2 usage)."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "solve":
        batch = args.batch or args.profiles
        if not batch and args.table not in _SOLUTION_TABLES:
            single = "branches" if args.table == "loadings" else "nodes"
            parser.error(
                f"--table {args.table} requires --batch or --profiles. "
                f"Use --table {single} for a single solve."
            )
        if batch and args.table not in _BATCH_TABLES:
            parser.error(
                f"--table {args.table} is unavailable for batches. "
                f"Choose from {', '.join(_BATCH_TABLES)}."
            )
    try:
        if args.command == "example":
            # A Windows checkout may already contain CRLF. Let stdout translate once.
            sys.stdout.write(_native.example_json(args.name).replace("\r\n", "\n"))
            return 0
        table = _run(args)
        if table is None:
            return 0
        if args.output:
            with open(args.output, "w", encoding="utf-8", newline="") as out:
                write(table, args.format or "csv", out)
        else:
            fmt = args.format or ("table" if sys.stdout.isatty() else "csv")
            write(table, fmt, sys.stdout)
    except (Error, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def main_exit() -> None:
    """Entry point of the ``gridflow`` script."""
    sys.exit(main())
