+++
title = "Sensitivities"
description = "How every phase voltage and branch loading responds to active and reactive power at each node, from one factorization of the power-flow Jacobian."
weight = 50

[extra]
head_title = "Voltage sensitivities from the power-flow Jacobian"
+++

**Sensitivities** describe how a grid responds to a little more power at one node: how much
each phase voltage and each branch loading changes per watt or var consumed there. They are
the linear model of the grid around today's operating point. Uses include:
- estimating a connection request at a glance;
- sharing a voltage band among controllable devices (§ 14a EnWG);
- the constraints of an optimization;
- ranking nodes by their influence on a weak point.

gridflow computes them exactly at the solved operating point, for every node at once.

```rust
use gridflow::{SensitivityOptions, Terminal};

let s = grid.sensitivities(&SensitivityOptions::default())?;
let (c, r) = (s.column(5).unwrap(), s.row(5, Terminal::A).unwrap());
let per_kw = 1e3 * s.du_dp[c * s.rows() + r]; // V per kW consumed at node 5
```

```python
s = grid.sensitivities()
s.du_dp          # (voltage rows, sites), V per W
s.dloading_dp    # (branches, sites), loading per W
s.voltages.to_pandas()  # node, terminal, u: the rows
s.branches.to_pandas()  # id, loading: the branch rows
```

## What it gives

Each site is a column; the rows are the phase voltages of every energized node and the
loadings of every branch.

| Field | Unit | |
|---|---|---|
| `u` | V | phase voltage at the operating point, to the neutral where the node has one |
| `du_dp`, `du_dq` | V/W, V/var | change of each phase voltage per watt and var consumed at the site |
| `loading` | | loading at the operating point (NaN for links and branches without a rating) |
| `dloading_dp`, `dloading_dq` | 1/W, 1/var | change of each loading |
| `solution` | | the power flow at the operating point |

Generation is negative consumption: a kilowatt of PV at the site moves a voltage by
`−1000·du_dp`. In Rust the matrices are stored column by column (`c·rows + r`); in Python
they are NumPy arrays with one column per site.

A branch's loading is its largest conductor current over its rating. Where conductors carry
the same current (a balanced line under a single-phase site), the derivative is that of the
conductor that rises fastest, the one-sided derivative under added consumption.

## Options

| Option | Default | |
|---|---|---|
| `nodes` | all | the sites; by default every energized node that has the phase |
| `phase` | none | a single-phase site on `a`, `b` or `c`; none spreads the power over the node's phases |
| `solve` | defaults | power-flow options of the operating point (Python: `symmetry`, `taps`, `threads`) |

The added power is a constant-power load, wye to the node's neutral (to earth without one),
as in [hosting capacity](@/docs/hosting-capacity.md). A single-phase site needs the
asymmetric model; `auto` then chooses it.

## How it is computed

At the converged state the current balance holds. A small change of a load's power moves
the state along the power-flow Jacobian, by the implicit function theorem (Peschon, Piercy,
Tinney and Tveit 1968). gridflow factorizes the Jacobian of its Newton solver once at the
solution and solves it for a watt and a var at every site. Phase voltages and branch
currents then follow from the change of the state, as Christakou and coauthors (2013)
derive for unbalanced networks.

- Neutral and earthing are part of the state, so the voltages are true phase-to-neutral
  voltages.
- Inverter controls of the grid's generators (Q(U), cos φ(P), P(U)) respond through their
  derivatives in the Jacobian.
- Generators that hold a voltage keep holding it, with the reactive power that takes; one at
  a reactive limit keeps its reactive power.
- Tap positions are held: a tap does not move for a small change.

The result is a derivative, exact at the operating point and accurate for changes that are
small against the grid's loading. For the largest power a node takes before a limit binds,
use the nonlinear [hosting capacity](@/docs/hosting-capacity.md). If the Jacobian at the
operating point is singular (at the voltage-collapse point), the call returns an error.

The matrices are dense, rows times sites. Above 10⁸ entries (voltage and branch rows times
sites, about 3 GB) the call returns a limit error before allocating them; choose the sites
with `nodes` for grids of many thousand nodes.
