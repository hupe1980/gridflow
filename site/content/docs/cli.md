+++
title = "Command line"
description = "Power flow, state estimation, short circuit, hosting capacity and N-1 from the command line: give a grid, get voltages, currents or loading as CSV or JSON."
weight = 15

[extra]
head_title = "Power flow from the command line"
+++

The Python package installs the `gridflow` command. It reads a grid file and
prints results as a table, CSV or JSON.

```bash
pip install gridflow           # or: uvx gridflow solve grid.json
gridflow example > grid.json   # save in a new directory
gridflow solve grid.json       # node voltages
```

```text
node  terminal  voltage_re  voltage_im        u      u_pu  u_neutral_pu         angle    base  energized
   1  a            5773.48  -0.0526741  5773.48  0.999997      0.999997  -9.12346e-06  5773.5  true
   2  a           -199.998    -113.239  229.831  0.995196      0.995196       -2.6264  230.94  true
   3  a           -192.593    -107.506  220.567  0.955083      0.955083      -2.63247  230.94  true
```

The grid is a file of gridflow JSON, [Power Grid Model](@/docs/power-grid-model.md) input JSON or
[pandapower](@/docs/pandapower.md#without-pandapower) JSON, a [MATPOWER](@/docs/matpower.md) case
file, a [CGMES](@/docs/cgmes.md) model (a folder, a zip archive or an XML file), or a folder of
[SimBench](@/docs/simbench.md) tables; the format is detected.
`python -m gridflow` runs the same command.

## Commands

| Command | Prints | Main options |
|---|---|---|
| `example [NAME]` | built-in grid as JSON | `feeder` (default), `measured` or `substation` |
| `check GRID` | whether the grid is valid, or every problem with its fix; with `--voltages`, how well voltages computed elsewhere meet the grid's equations | `--voltages CSV`, `--table islands\|nodes\|branches\|…`, `--symmetry` |
| `solve GRID` | a result table of the power flow | `--table nodes\|voltages\|loadings\|branches\|conductors\|appliances\|connections\|regulators\|islands`, `--batch UPDATE` or `--profiles JSON`, `--symmetry`, `--method`, `--taps`, `--tolerance`, `--threads` |
| `estimate GRID` | the measurements with their residuals, the estimated taps, the held-out errors, or a table of the estimated state; with `--profiles`, a recorded series: its taps estimated once from every step, the held-out errors or the objective per step | `--table measurements\|taps\|held-out\|steps\|nodes\|…`, `--taps [IDS]`, `--held-out IDS`, `--profiles JSON`, `--pseudo-sigma`, `--symmetry`, `--tolerance` |
| `observability GRID` | the sources and transformer taps the measurements do not determine | `--taps IDS`, `--held-out IDS`, `--pseudo-sigma`, `--symmetry` |
| `short-circuit GRID` | `I_k''`, `i_p`, `I_th` and the limiting impedance per node and fault type | `--case max\|min`, `--lv-tolerance 10\|6`, `--nodes` |
| `hosting-capacity GRID` | the capacity per node and what limits it | `--direction`, `--phase`, `--cos-phi`, `--u-min`, `--u-max`, `--max-change`, `--max-loading`, `--nodes`, `--together`, `--taps` |
| `envelopes GRID` | import and export envelope per forecast step and what limits each | `--batch UPDATE`, `--nodes`, `--cos-phi`, `--u-min`, `--u-max`, `--max-loading`, `--symmetry`, `--taps`, `--threads` |
| `contingencies GRID` | one row per outage: voltages, loading, lost nodes and load, violated | `--branches`, `--u-min`, `--u-max`, `--max-loading`, `--violated`, `--symmetry`, `--taps` |
| `sensitivities GRID` | one matrix: the row labels, then a column per site (`3`, or `3:a` for one phase) or per transformer with a tap | `--of du_dp\|du_dq\|du_dtap\|dloading_dp\|dloading_dq\|dloading_dtap`, `--nodes`, `--transformers`, `--phase a\|b\|c\|each`, `--symmetry`, `--taps` |

`gridflow COMMAND --help` lists every option with its default; the options mean the same as
in the [hosting capacity](@/docs/hosting-capacity.md), [operating envelopes](@/docs/envelopes.md), [contingencies](@/docs/contingencies.md),
[short circuit](@/docs/short-circuit.md) and [sensitivities](@/docs/sensitivities.md)
guides. Lists of ids are comma-separated: `--nodes 3,4,7`.

## Check voltages from another tool

`check GRID --voltages CSV` evaluates phase-to-earth voltages computed elsewhere on the grid's
model. The CSV has a row per conductor with `node`, `terminal` and either `voltage_re` and
`voltage_im` in volts, as `solve --table nodes` writes them, or `u` in volts and `angle_deg`.
It prints the island table: per supplied island the largest current mismatch, where it is and
its [relative size](@/docs/methods.md#convergence); `--table` prints any other result table
recomputed from those voltages instead. `unchecked` counts the conductors without an equation
of their own: where a source feeds the island or a generator holds the voltage, their power is
what the solve finds.

```text
$ gridflow solve feeder.json --table nodes -o nodes.csv
$ gridflow check feeder.json --voltages nodes.csv
island  nodes  sources  unchecked     mismatch  kind  id  terminal     relative
     1      3        1          1  6.85409e-08  node   3  a         1.00193e-11
```

## Batches

`solve --profiles profiles.json` reads [native batch profiles](@/docs/batches.md#vary-inverter-ratings).
Each component has an `id` array and fields with one row per scenario and one
column per id. Use `null` to keep a grid value. For example,
`{"generators":{"id":[50],"sn_va":[[4000],[null],[10000]]}}` sets three inverter ratings.

`solve --batch` takes a [Power Grid Model batch update](@/docs/power-grid-model.md) and
solves every scenario. Each batch row has an `ok` column. A false value means the
scenario failed. On successful node rows, `energized` shows whether the switched
network supplies that terminal. The table is in long form, one row per scenario and element, with a
`scenario` column first:

```bash
gridflow solve grid.json --batch year.json --table voltages -o voltages.csv
gridflow solve grid.json --batch year.json --table loadings -o loading.csv
```

The batch-only `voltages` table contains node, terminal, `u_neutral_pu` and
`energized` alongside `scenario` and `ok`. Use `nodes` for phasors and voltages
against earth. The batch-only `loadings` table gives `id`, `kind` and `loading`
alongside `scenario` and `ok`. A loading of 1 means 100% of rating. Links and
unrated lines have no loading even when the solve succeeds. Use `branches` for
currents and powers.

CSV and JSON write records one scenario at a time from the solved
table. Aligned text needs the formatted rows to calculate column widths. To keep memory bounded on long studies, use the
[Python or Rust chunk iterator](@/docs/batches.md#read-a-year-in-chunks).

A scenario that fails keeps its rows with empty values (NaN), and a warning on stderr names
the first failed scenario and why.

## Output

| `--format` | |
|---|---|
| `table` | aligned columns, six significant digits; the default on a terminal |
| `csv` | full precision, empty cells for NaN; the default when the output is a pipe or a file |
| `json` | an array of records, NaN as `null` |

`-o FILE` writes to a file. Complex columns (voltages, conductor currents) become two
columns, `_re` and `_im`. An imported grid adds a `name` column after `id` (or `node`)
with the element's name in the file; the aligned table escapes control characters in it.

`--four-wire OHMS` first builds the grid's low-voltage part [four-wire](@/docs/model.md#four-wire-low-voltage-grids),
the neutral earthed through `OHMS` at each customer (`10`, `10+2j`, or `none` for the substation only):
`gridflow solve 1-LV-rural2--0-sw --four-wire 10`.

An imported grid notes on stderr what its import [assumed](@/docs/simbench.md#what-is-assumed)
where the file is silent, and the four-wire build each neutral it took as large as a phase, one line per
kind; `-q` (`--quiet`) leaves the notes out. The table on stdout is the same either way.

## Errors

A grid that cannot be loaded or solved prints every problem to stderr, each with the
element, the field and the fix, and exits with status 1; a wrong option exits with
status 2.

```text
$ gridflow check bad.json
error: the grid has 2 problems:
  - grid, sources: the grid has no source, so no node has a defined voltage [no_source]; fix: add a source (the feeding grid or transformer secondary) at the slack node
  - node 1, u_rated_v: -5 must be greater than zero [not_positive]; fix: give a positive value
```
