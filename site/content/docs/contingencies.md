+++
title = "Contingencies"
description = "N-1 contingency analysis of distribution grids: every line and transformer out of service in turn, each an exact power flow on its own topology, with voltage, loading and lost load per outage, in Rust, Python and the command line."
weight = 49
+++

A **contingency analysis** (N-1) checks that the grid stays within its limits when any one
branch fails. gridflow takes every line and transformer out of service in turn, solves an
exact power flow on the remaining topology and reports one row per outage:
- the lowest and highest phase voltage of an energized node, and where;
- the highest branch loading, and on which branch;
- the nodes that lose their supply and the load connected there;
- whether a limit is broken.

Outages are solved in parallel as one [batch](@/docs/batches.md#switching). Islanded
nodes are reported as lost, not as an error, and an outage whose power flow does not
converge is a row marked `converged: false` and `violated`.

## Every branch

```rust
use gridflow::ContingencyOptions;

let n1 = grid.contingencies(&ContingencyOptions::default())?;
for r in n1.violations() {
    println!("{:?}: {:.3}..{:.3} pu, loading {:.2}, {} nodes and {:.0} kW lost",
        n1.outage[r], n1.u_min_pu[r], n1.u_max_pu[r], n1.loading_max[r], n1.nodes_lost[r], n1.load_lost_w[r] / 1e3);
}
```

```python
n1 = grid.contingencies(u_min_pu=0.92)
df = n1.to_pandas()          # outage, kind, converged, u_min_pu, u_min_node, …, violated
df[df.violated]
```

```sh
gridflow contingencies grid.json --violated     # only the outages that break a limit
```

The first row is the grid as given (`outage` `None`, -1 in Python), so a limit that is
already broken shows there.

| Column | |
|---|---|
| `outage`, `kind` | the branch taken out: line, link or transformer |
| `converged` | the power flow converged |
| `u_min_pu`, `u_min_node` | lowest phase voltage of an energized node, to the neutral where the node has one |
| `u_max_pu`, `u_max_node` | highest phase voltage |
| `loading_max`, `loading_branch` | highest loading of a rated branch |
| `nodes_lost`, `load_lost_w` | nodes energized in the grid as given and not after the outage; the scheduled load there (W) |
| `violated` | a voltage outside `u_min_pu`..`u_max_pu`, a loading above `max_loading`, or not converged |

## Options

| Option | Default | |
|---|---|---|
| `branches` | every line and transformer closed on both sides | the branches to take out; links (couplers, switches) when named |
| `u_min_pu`, `u_max_pu` | 0.90, 1.10 | voltage band, per unit of nominal |
| `max_loading` | 1.0 | loading limit of rated branches |
| `solve` | `Options::default()` | symmetry, tap strategy, threads |

Tap regulators and inverter controls act in every outage as in a single solve.

## Method

Each outage is solved exactly on the network rebuilt without the branch, rather than
estimated from distribution factors or compensation. Distribution grids are radial or
weakly meshed: an outage often islands nodes, and voltages matter as much as flows (see
[methods](@/docs/methods.md#contingencies)).
