//! Contingency analysis: the grid with each branch out of service in turn (N-1), every
//! outage a full power flow on its own topology.
//!
//! The (n−1) security criterion: the system stays within its operating limits after the
//! loss of any single element (Wood, Wollenberg & Sheblé 2014, *Power Generation, Operation,
//! and Control*, 3rd ed., ch. 7). Each outage is solved exactly, on the network rebuilt
//! without the branch, rather than approximated by distribution factors or compensation
//! (Alsac, Stott & Tinney 1983, IEEE Trans. PAS 102(5)): distribution grids are radial or
//! weakly meshed, so an outage often islands nodes, and the voltages matter as much as the
//! flows. The outages are one batch: grouped by network, solved in parallel.

use crate::error::{Error, Problem};
use crate::math;
use crate::model::{ElementKind, Id, Terminal};
use crate::network::Topology;
use crate::results::BatchNodes;
use crate::solve::Options;
use crate::solve::batch::{Batch, BranchRef, NetState, Plan, branch_index, switched};
use crate::{Complex64, Grid, Limits};
use std::collections::HashMap;
use std::sync::Arc;

/// Options of a contingency analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct ContingencyOptions {
    /// The branches taken out, one at a time (default `None`: every line and transformer
    /// closed on both sides). Links (couplers, switches) are taken out when named here.
    pub branches: Option<Vec<Id>>,
    /// Lowest phase voltage, per unit of nominal (default 0.90).
    pub u_min_pu: f64,
    /// Highest phase voltage, per unit of nominal (default 1.10).
    pub u_max_pu: f64,
    /// Largest branch loading (default 1.0), for branches with a rating.
    pub max_loading: f64,
    /// Options of every power flow, including threads and tap strategy.
    pub solve: Options,
}

impl Default for ContingencyOptions {
    fn default() -> Self {
        ContingencyOptions {
            branches: None,
            u_min_pu: 0.90,
            u_max_pu: 1.10,
            max_loading: 1.0,
            solve: Options::default(),
        }
    }
}

/// One row per study: the grid as given first, then each outage.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ContingencyTable {
    /// The branch taken out; `None` for the grid as given.
    pub outage: Vec<Option<Id>>,
    /// Its kind: line, link or transformer.
    pub kind: Vec<Option<ElementKind>>,
    /// Whether the power flow converged.
    pub converged: Vec<bool>,
    /// Lowest phase voltage of an energized node, per unit (to the neutral where the node
    /// has one); NaN when not converged.
    pub u_min_pu: Vec<f64>,
    /// Its node.
    pub u_min_node: Vec<Option<Id>>,
    /// Highest phase voltage of an energized node, per unit; NaN when not converged.
    pub u_max_pu: Vec<f64>,
    /// Its node.
    pub u_max_node: Vec<Option<Id>>,
    /// Highest loading of a rated branch; NaN when not converged or no branch is rated.
    pub loading_max: Vec<f64>,
    /// Its branch.
    pub loading_branch: Vec<Option<Id>>,
    /// Nodes energized in the grid as given and not after the outage.
    pub nodes_lost: Vec<usize>,
    /// Scheduled active power of the loads at those nodes (W).
    pub load_lost_w: Vec<f64>,
    /// A voltage outside `[u_min_pu, u_max_pu]`, a loading above `max_loading`, or not
    /// converged.
    pub violated: Vec<bool>,
}

impl ContingencyTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.outage.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.outage.is_empty()
    }
    /// The row of an outage (`None`: the grid as given).
    #[must_use]
    pub fn row(&self, outage: Option<Id>) -> Option<usize> {
        self.outage.iter().position(|&o| o == outage)
    }
    /// Rows that violate a limit, the grid as given included.
    pub fn violations(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.len()).filter(|&r| self.violated[r])
    }
}

/// The summary of one converged state.
#[derive(Clone, Debug)]
struct Summary {
    u_min: (f64, Option<Id>),
    u_max: (f64, Option<Id>),
    loading: (f64, Option<Id>),
    /// Per node of the layout: energized.
    energized: Vec<bool>,
}

pub(crate) fn contingencies(grid: &Grid, options: &ContingencyOptions) -> Result<ContingencyTable, Error> {
    contingencies_within(grid, options, &Limits::default())
}

/// As [`contingencies`], with at most `limits.scenarios` studies.
fn contingencies_within(
    grid: &Grid,
    options: &ContingencyOptions,
    limits: &Limits,
) -> Result<ContingencyTable, Error> {
    let model = grid.model();
    let index = branch_index(model);
    let problems = problems(&index, options);
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }
    let outages: Vec<BranchRef> = match &options.branches {
        Some(ids) => ids.iter().filter_map(|id| index.get(id).copied()).collect(),
        None => (0..model.lines.len())
            .map(BranchRef::Line)
            .chain((0..model.transformers.len()).map(BranchRef::Transformer))
            .filter(|b| b.status(model) == Some((true, true)))
            .collect(),
    };
    let n = outages.len() + 1;
    Limits::check("scenarios", limits.scenarios, n)?;
    options.solve.check()?;

    // One switching state per outage; state 0 is the grid as given.
    let symmetry = options.solve.symmetry.resolve(model);
    let prep = grid.prepared(symmetry)?;
    let mut plan = Plan::new(&prep, model, Arc::new(Batch::new(n)))?;
    let mut states = vec![NetState::default()];
    states.extend(outages.iter().map(|&b| NetState::from(vec![(b, false, false)])));
    plan.set_states(states, (0..u32::try_from(n).unwrap_or(u32::MAX)).collect());

    // Row layout: node rows, phase rows with their neutral, branch rows.
    let layout = BatchNodes {
        node: prep.network.rows.iter().map(|r| r.node).collect(),
        terminal: prep.network.rows.iter().map(|r| r.terminal).collect(),
        base: prep.network.rows.iter().map(|r| r.base).collect(),
        voltage: Vec::new(),
    };
    let mut nodes: Vec<Id> = Vec::new();
    let mut node_of_row = Vec::with_capacity(layout.rows());
    for &id in &layout.node {
        if nodes.last() != Some(&id) {
            nodes.push(id);
        }
        node_of_row.push(nodes.len() - 1);
    }
    let neutral: HashMap<Id, usize> = (0..layout.rows())
        .filter(|&r| layout.terminal[r] == Terminal::N)
        .map(|r| (layout.node[r], r))
        .collect();
    let phases: Vec<(usize, Option<usize>)> = (0..layout.rows())
        .filter(|&r| layout.terminal[r] != Terminal::N)
        .map(|r| (r, neutral.get(&layout.node[r]).copied()))
        .collect();
    let branch_ids: Vec<Id> = model
        .lines
        .iter()
        .map(|l| l.id)
        .chain(model.links.iter().map(|l| l.id))
        .chain(model.transformers.iter().map(|t| t.id))
        .collect();

    let summarize = |voltage: &[Complex64], loading: &[f64]| {
        let mut s = Summary {
            u_min: (f64::INFINITY, None),
            u_max: (f64::NEG_INFINITY, None),
            loading: (f64::NAN, None),
            energized: vec![false; nodes.len()],
        };
        for &(row, n) in &phases {
            // De-energized rows are exactly zero.
            if voltage[row] == Complex64::new(0.0, 0.0) {
                continue;
            }
            let node = node_of_row[row];
            s.energized[node] = true;
            let u = math::abs(voltage[row] - n.map_or(Complex64::new(0.0, 0.0), |n| voltage[n]))
                / layout.base[row];
            if u < s.u_min.0 {
                s.u_min = (u, Some(nodes[node]));
            }
            if u > s.u_max.0 {
                s.u_max = (u, Some(nodes[node]));
            }
        }
        for (&id, &l) in branch_ids.iter().zip(loading) {
            if !l.is_nan() && (s.loading.1.is_none() || l > s.loading.0) {
                s.loading = (l, Some(id));
            }
        }
        s
    };
    let (_, summaries) = grid.solve_plan_reading(plan, prep, symmetry, &options.solve, Some(&summarize));

    // Energized nodes of the grid as given, and of outages that did not converge.
    let energized_of = |state: &[(BranchRef, bool, bool)]| -> Vec<bool> {
        let m = switched(model, state);
        let t = Topology::new(&m);
        nodes.iter().map(|&id| t.node_energized(id)).collect()
    };
    let base_energized = match summaries.first() {
        Some(Some(s)) => s.energized.clone(),
        _ => energized_of(&[]),
    };
    let mut load_at: HashMap<Id, f64> = HashMap::new();
    for l in model.loads.iter().filter(|l| l.status) {
        *load_at.entry(l.node).or_default() += l.p.total();
    }

    let mut table = ContingencyTable::default();
    for (k, summary) in summaries.iter().enumerate() {
        let outage = k.checked_sub(1).and_then(|j| outages.get(j)).and_then(|b| b.id(model));
        table.outage.push(outage.map(|(id, _)| id));
        table.kind.push(outage.map(|(_, kind)| kind));
        let energized = match summary {
            Some(s) => s.energized.clone(),
            None => energized_of(
                k.checked_sub(1)
                    .and_then(|j| outages.get(j))
                    .map(|&b| vec![(b, false, false)])
                    .as_deref()
                    .unwrap_or(&[]),
            ),
        };
        let lost: Vec<Id> =
            (0..nodes.len()).filter(|&i| base_energized[i] && !energized[i]).map(|i| nodes[i]).collect();
        table.nodes_lost.push(lost.len());
        table.load_lost_w.push(lost.iter().filter_map(|id| load_at.get(id)).sum());
        let converged = summary.is_some();
        table.converged.push(converged);
        let (u_min, u_max, loading) = match summary {
            Some(s) => (s.u_min, s.u_max, s.loading),
            None => ((f64::NAN, None), (f64::NAN, None), (f64::NAN, None)),
        };
        let u_min = if u_min.1.is_some() { u_min } else { (f64::NAN, None) };
        let u_max = if u_max.1.is_some() { u_max } else { (f64::NAN, None) };
        table.u_min_pu.push(u_min.0);
        table.u_min_node.push(u_min.1);
        table.u_max_pu.push(u_max.0);
        table.u_max_node.push(u_max.1);
        table.loading_max.push(loading.0);
        table.loading_branch.push(loading.1);
        table.violated.push(
            !converged
                || u_min.0 < options.u_min_pu
                || u_max.0 > options.u_max_pu
                || loading.0 > options.max_loading,
        );
    }
    Ok(table)
}

/// Every problem of the options, for a grid.
fn problems(index: &crate::network::IdMap<Id, BranchRef>, o: &ContingencyOptions) -> Vec<Problem> {
    let mut problems = Vec::new();
    let mut field = |name: &'static str, ok: bool, message: String, fix: &str| {
        if !ok {
            problems.push(Problem::new(ElementKind::Grid, None, Some(name), "out_of_range", message, fix));
        }
    };
    field(
        "u_min_pu",
        o.u_min_pu.is_finite() && o.u_min_pu > 0.0 && o.u_min_pu < 1.0,
        format!("lower voltage limit {} pu is not in (0, 1)", o.u_min_pu),
        "give the lowest phase voltage in per unit, e.g. 0.90",
    );
    field(
        "u_max_pu",
        o.u_max_pu.is_finite() && o.u_max_pu > 1.0,
        format!("upper voltage limit {} pu is not above 1", o.u_max_pu),
        "give the highest phase voltage in per unit, e.g. 1.10",
    );
    field(
        "max_loading",
        o.max_loading.is_finite() && o.max_loading > 0.0,
        format!("loading limit {} is not positive", o.max_loading),
        "give the largest loading as a fraction of the rating, e.g. 1.0",
    );
    let mut seen = std::collections::HashSet::new();
    for &id in o.branches.iter().flatten() {
        if !index.contains_key(&id) {
            problems.push(Problem::new(
                ElementKind::Grid,
                Some(id),
                Some("branches"),
                "unknown_element",
                format!("there is no line, link or transformer {id}"),
                "name branches of the grid",
            ));
        } else if !seen.insert(id) {
            problems.push(Problem::new(
                ElementKind::Grid,
                Some(id),
                Some("branches"),
                "duplicate",
                format!("branch {id} is named twice"),
                "name each branch once",
            ));
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::{ContingencyOptions, contingencies_within};
    use crate::{Error, Grid, Limits};

    /// The studies (the grid as given and every outage) are bounded by the scenario limit.
    #[test]
    fn more_outages_than_the_scenario_limit_are_refused() {
        let text = include_str!("../tests/data/oracle/mv_mesh.input.json");
        let grid = Grid::from_pgm_json(text).unwrap_or_else(|e| panic!("{e}"));
        let limits = Limits { scenarios: 3, ..Limits::default() };
        match contingencies_within(&grid, &ContingencyOptions::default(), &limits) {
            Err(e @ Error::Limit { .. }) => assert!(e.to_string().contains("scenarios"), "{e}"),
            other => panic!("expected a scenario limit error, got {other:?}"),
        }
        let two = ContingencyOptions {
            branches: Some(vec![grid.model().lines[0].id, grid.model().lines[1].id]),
            ..Default::default()
        };
        assert!(contingencies_within(&grid, &two, &limits).is_ok(), "three studies fit");
    }
}
