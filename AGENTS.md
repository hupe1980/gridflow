# AGENTS.md — gridflow

Power flow for distribution grids in pure Rust. `README.md` describes the product and
`site/content/docs/` the guides; this file holds the standing rules for an agent.

## Ground rules

- **Breaking changes are fine** until 1.0: hard cuts, a note in `CHANGELOG.md`.
- **Some working directories are gitignored** (design notes, specifications, feedback
  files). Nothing published may point into them.
- **Docs and comments state current truth only.** History goes in `CHANGELOG.md`.
- **Clean room.** No code from Power Grid Model (MPL-2.0), gridoxide (its default build
  includes LGPL-derived code) or any other GPL, LGPL or MPL project is copied or
  translated. Methods come from the literature, cited; other tools are test oracles only,
  run outside the published crate.
- **Cite the source** of every method and every equation in doc comments (author, year,
  section).

## Invariants

- `unsafe_code` forbidden, MSRV 1.85, MIT OR Apache-2.0 for every dependency.
- A result is either converged within the stated tolerance or an error that says why;
  never a silent best effort.

## Build and test

```bash
just ci     # test, lint, deny: the gate
just site   # the documentation site
```
