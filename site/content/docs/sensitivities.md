+++
title = "Sensitivities"
description = "How every phase voltage and branch loading responds to active and reactive power at each node and to each transformer tap: the linear model of a grid."
weight = 50

[extra]
head_title = "Voltage sensitivities to power and tap position"
+++

**Sensitivities** describe how a grid responds to a little more power at one node or to a
tap changer's next position: how much each phase voltage and each branch loading changes.
They are the linear model of the grid around its operating point. Uses include:
- estimating a connection request at a glance;
- sharing a voltage band among controllable devices (§ 14a EnWG);
- the constraints of an optimization;
- ranking nodes by their influence on a weak point.

gridflow computes them exactly at the solved operating point, for every node and tap at once.

```rust
use gridflow::{SensitivityOptions, Terminal};

let s = grid.sensitivities(&SensitivityOptions::default())?;
let (c, r) = (s.column(5, None).unwrap(), s.row(5, Terminal::A).unwrap());
let per_kw = 1e3 * s.du_dp[c * s.rows() + r]; // V per kW consumed at node 5
```

```python
s = grid.sensitivities()
s.du_dp          # (voltage rows, sites), V per W
s.dloading_dp    # (branches, sites), loading per W
s.du_dtap        # (voltage rows, taps), V per tap position
s.voltages.to_pandas()  # node, terminal, u: the rows
s.branches.to_pandas()  # id, loading: the branch rows
s.sites.to_pandas()     # node, phase: the columns
s.taps.to_pandas()      # transformer, position: the tap columns
```

## What it gives

Each site is a column, and so is each transformer with a tap; the rows are the phase voltages
of every energized node and the loadings of every branch.

| Field | Unit | |
|---|---|---|
| `u` | V | phase voltage at the operating point, to the neutral where the node has one |
| `du_dp`, `du_dq` | V/W, V/var | change of each phase voltage per watt and var consumed at the site |
| `loading` | | loading at the operating point (NaN for links and branches without a rating) |
| `dloading_dp`, `dloading_dq` | 1/W, 1/var | change of each loading |
| `du_dtap`, `dloading_dtap` | V, – | change of each phase voltage and loading per tap position |
| `site`, `site_phase` | | node and phase of each site column (Python: `sites`) |
| `transformer`, `position` | | transformer of each tap column, its position at the operating point (Python: `taps`) |
| `solution` | | the power flow at the operating point |

Generation is negative consumption: a kilowatt of PV at the site moves a voltage by
`−1000·du_dp`. In Rust the matrices are stored column by column (`c·rows + r`); in Python
they are NumPy arrays with one column per site or tap.

A branch's loading is its largest conductor current over its rating. Where conductors carry
the same current (a balanced line under a single-phase site), the derivative is that of the
conductor that rises fastest, the one-sided derivative under added consumption.

## Options

| Option | Default | |
|---|---|---|
| `nodes` | all | the sites; by default every energized node that has the phase |
| `phase` | spread | the power spread over the node's phases, on one phase (`SitePhase::One`, Python `"b"`), or on each phase in turn (`SitePhase::Each`, Python `"each"`): a column per node and phase |
| `transformers` | all | the tap columns; by default every transformer with a tap |
| `solve` | defaults | power-flow options of the operating point (Python: `symmetry`, `taps`, `threads`) |

The added power is a constant-power load, wye to the node's neutral (to earth without one),
as in [hosting capacity](@/docs/hosting-capacity.md). A single-phase site needs the
asymmetric model; `auto` then chooses it.

## Taps

A tap column gives the change per position, at the position of the operating point: the one
given, or the one a [regulator](@/docs/regulation.md) chose. Phase shifters have one too. It is
zero where the transformer is open or has no supply.

The columns for power hold every tap in place. To see the response with a regulator that
keeps its voltage exactly, let the tap cancel the change at the controlled node:

```python
t = 0                                  # the regulator's transformer, a column of s.taps
c = 4                                  # the voltage row it controls
ratio = s.du_dp[c] / s.du_dtap[c, t]   # positions per watt, per site
regulated = s.du_dp - np.outer(s.du_dtap[:, t], ratio)
```

A real tap moves in whole positions and only outside its band, so this is the average response
to larger changes.

## How it is computed

At the converged state the current balance holds. A small change of a load's power moves
the state along the power-flow Jacobian, by the implicit function theorem (Peschon, Piercy,
Tinney and Tveit 1968). gridflow factorizes the Jacobian of its Newton solver once at the
solution and solves it for a watt and a var at every site. Phase voltages and branch
currents then follow from the change of the state, as Christakou and coauthors (2013)
derive for unbalanced networks. A tap position changes the transformer's admittance instead of a
current; its derivative enters the same equations.

- Neutral and earthing are part of the state, so the voltages are true phase-to-neutral
  voltages.
- Inverter controls of the grid's generators (Q(U), cos φ(P), P(U)) respond through their
  derivatives in the Jacobian.
- Generators that hold a voltage keep holding it, with the reactive power that takes; one at
  a reactive limit keeps its reactive power.
- Tap positions are held in the columns for power; [their own columns](#taps) give their effect.

The result is a derivative, exact at the operating point and accurate for changes that are
small against the grid's loading. For the largest power a node takes before a limit binds,
use the nonlinear [hosting capacity](@/docs/hosting-capacity.md). If the Jacobian at the
operating point is singular (at the voltage-collapse point), the call returns an error.

The matrices are dense. Above 10⁸ entries (voltage and branch rows times site and tap columns,
about 3 GB) the call returns a limit error before allocating them; for grids of many thousand
nodes choose the columns with `nodes` and `transformers`.
