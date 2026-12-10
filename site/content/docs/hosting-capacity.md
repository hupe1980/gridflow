+++
title = "Hosting capacity"
description = "The largest PV system, heat pump or charging point each node can take within voltage, voltage-rise and loading limits, from exact power flows."
weight = 47

[extra]
head_title = "Hosting capacity of distribution grids"
+++

The **hosting capacity** of a node is the largest generation (a PV system) or load (a heat
pump, a charging point) that can be connected there before a limit is violated. gridflow
finds it for every node of a grid from exact power flows:
- voltages within a band, for example ±10 % in EN 50160;
- optionally, the voltage change against today's grid, for example 3 % for low-voltage
  generation in VDE-AR-N 4105;
- every line and transformer within its rating.

Each node is studied on its own, on top of the grid's loads and generators, or every node
at once for the capacity of a whole feeder.

## Every node

```rust
use gridflow::{Direction, HostingOptions};

let pv = grid.hosting_capacity(&HostingOptions::default())?;
let heat_pumps = grid.hosting_capacity(&HostingOptions { direction: Direction::Load, ..Default::default() })?;
for r in 0..pv.len() {
    println!("{}: {:.0} kW, {} at {:?}", pv.node[r], pv.p_w[r] / 1e3, pv.limit[r].as_str(), pv.element[r]);
}
```

```python
pv = grid.hosting_capacity()
pv.to_pandas()  # node, p_w, limit, element, terminal
grid.hosting_capacity(direction="load", phase="b", max_change_pu=0.03)
```

Each row is one node: the capacity `p_w` in W and what stops it.

| `limit` | `element` | |
|---|---|---|
| `voltage_high` | node | a phase voltage reaches `u_max_pu` |
| `voltage_low` | node | a phase voltage reaches `u_min_pu` |
| `voltage_change` | node | the change against the base case reaches `max_change_pu` |
| `loading` | line or transformer | a loading reaches `max_loading` |
| `not_converged` | | no power flow beyond: voltage collapse |
| `max_power` | | nothing binds up to `max_power_w` |
| `base_case` | node, line or transformer | the grid violates a limit already; `p_w` is 0 |

`terminal` names the phase of a voltage limit. Voltages are phase to neutral where the
node has a neutral conductor, so a single-phase unit is limited by its phase voltage
including the neutral shift.

## A whole feeder

With `together`, every candidate node gets the same power at the same time: the uniform
penetration a feeder takes, for example the PV per household of a rollout. Every row then
carries the same `p_w` and the limit that binds first; the feeder total is `p_w` times the
number of rows.

```rust
let rollout = grid.hosting_capacity(&HostingOptions { nodes: Some(households), together: true, ..Default::default() })?;
```

```python
grid.hosting_capacity(nodes=households, together=True)
```

On a radial feeder this is at most the smallest nodal capacity, often far below the sum of
them. It takes one power flow per search step.

## Options

| Option | Default | |
|---|---|---|
| `direction` | `generation` | `generation` or `load` |
| `phase` | none | a single-phase unit on `a`, `b` or `c`; none connects every phase of the node |
| `cos_phi` | 1 | power factor; below 1, generation absorbs and load draws reactive power |
| `u_min_pu`, `u_max_pu` | 0.9, 1.1 | voltage band, per unit of `U_n/√3` |
| `max_change_pu` | none | largest rise (generation) or drop (load) against the base case |
| `max_loading` | 1 | largest loading of lines and transformers |
| `nodes` | all | nodes to study; with `phase`, all nodes that have it |
| `tolerance` | 1e-3 | relative accuracy of `p_w` |
| `max_power_w` | 1e8 | largest power searched, W (per node) |
| `together` | false | every candidate node at once, the same power each |
| `solve` | defaults | power-flow options (Python: `taps`, `threads`), as for [batches](@/docs/batches.md) |

Grid codes set the change limit: VDE-AR-N 4105 allows 3 % for generation in low-voltage
grids, VDE-AR-N 4110 2 % in medium-voltage grids. Controls of the grid's generators
(Q(U), cos φ(P), P(U)) and tap regulation act in every power flow; the studied unit
itself runs at a fixed `cos_phi`.

## How it is found

The method is the hosting-capacity approach of Bollen and Hassan (2011): added power is
acceptable while every performance index stays within its limit. Per node, gridflow keeps
a bracket of a feasible and an infeasible power and narrows it with the smallest margin of
all limits. It first extrapolates until a limit is crossed, then uses the Illinois variant
of regula falsi, and bisects where a power flow failed. All nodes still searching are
solved as one batch per round ([timings](@/docs/verification.md)).

The result is exact to the tolerance:
- `p_w` is a power at which the power flow converged and every limit holds;
- a power at most `tolerance` above it (relative, or 1 W) violates the reported limit.

A search that does not close is an error, never an estimate. The
[methods](@/docs/methods.md#hosting-capacity) page has the details.

Per step of a forecast, in both directions at once: [operating
envelopes](@/docs/envelopes.md). Not covered: unequal shares per node, and thermal
limits of the unit itself.
