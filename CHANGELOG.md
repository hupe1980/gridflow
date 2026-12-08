# Changelog

## 0.1.0 (2026-12-08)

The power-flow core.

- `Grid`: load a grid from gridflow JSON (`Grid::from_json`, written back by `to_json`), the
  Power Grid Model input format (`Grid::from_pgm_json`) or a `Model` built in code. It is
  validated once, with every problem reported at once by element, field, rule and fix.
- Conductor model: nodes with terminals a, b, c, n, earthing per terminal (solid or an
  impedance), refusal of floating conductors.
- Elements: sequence and matrix lines (pi model), links, two-winding transformers (every
  vector group, taps), sources, loads and generators (wye, delta, single-phase, ZIP), shunts.
- `Grid::solve`: fixed point with Anderson acceleration and Newton-Raphson (current
  injection), `Method::Auto` falling back from one to the other; `Symmetry::Auto` choosing
  symmetric or asymmetric. The result converges within the tolerance or is
  `Error::NotConverged` listing every attempt.
- Results: node, branch, conductor, appliance and per-phase connection tables, losses,
  convergence history.
- `Grid::solve_batch`: a `Batch` of dense load, generator and source profiles (`Profile`,
  `SourceProfile`; NaN keeps the grid's value), solved in lockstep blocks over all cores,
  bitwise identical for any thread count; Power Grid Model batch updates
  (`Grid::batch_from_pgm_json`). `BatchSolution::nodes` gives the node voltages and
  `BatchSolution::flows` the branch flows and loading, appliance powers and losses of every
  scenario, keyed by element; failed scenarios are NaN.
- Isolated three-wire networks (fed only through `d` or `y` windings) are referenced to
  earth by a negligible symmetric capacitance; a floating neutral is refused. A grid
  without a source is refused (`no_source`), as is earthing on a winding that cannot use
  it (`unused`). Transformer loading is the worst phase current over the rated current.
  The fixed point stops on divergence, and `Method::Auto` moves on to Newton at once.
- Sparse LU in the style of KLU: approximate minimum degree ordering on `A + Aᵀ` and
  left-looking LU with partial pivoting (faer), computed once per grid and symmetry.
- Input limits (`Limits`) refuse oversized input before parsing.
- The crate builds for `wasm32-unknown-unknown` (batches run single-threaded there).
- Python package `gridflow`: `load`, `Grid`, `Solution` and `BatchSolution` with NumPy
  tables, pandas and polars export, batches from NumPy arrays or Power Grid Model updates.
  Built with PyO3 and maturin, abi3 wheels for CPython 3.11 and later; the release workflow
  publishes it to PyPI with trusted publishing.
- Verification against Power Grid Model and OpenDSS (`oracle/`, `just oracle`) and a
  benchmark against Power Grid Model (`just bench`).
- Documentation site (Zola): landing page, guides with an on-page table of contents,
  structured data, `llms.txt`.

## 0.0.1 (2026-12-08)

Reserves the name. No API yet.
