//! Dynamic operating envelopes: per scenario of a forecast, the largest power every chosen
//! connection can draw (import) or feed in (export) at once, on top of the forecast, found
//! with exact power flows.
//!
//! The envelope is a flexible power per node added to a known base load, bounded by the
//! voltage band and thermal ratings and recomputed for every period (de Carvalho,
//! Capitanescu, Rasic, Toubeau & Vallée 2026, *Allocation of Dynamic Operating Envelopes in
//! Radial Distribution Networks*, CIRED 2026, Sec. II; Liu, Ochoa, Wong & Theunissen 2022,
//! *Using OPF-Based Operating Envelopes to Facilitate Residential DER Services*, IEEE Trans.
//! Smart Grid 13(6)). Here the allocation is equal: the same power at every connection,
//! balanced over its phases.
//!
//! Each scenario and direction is one search of hosting capacity's together mode (see
//! [`crate::hosting`]), its base the scenario instead of the grid as given. Scenarios run in
//! parts of [`PART`]; a round solves the active searches of a part as one lockstep batch.

use crate::Grid;
use crate::error::{Error, Problem};
use crate::hosting::{self, Binding, Direction, HostingOptions, Limit, Search};
use crate::math;
use crate::model::{ElementKind, Id, Terminal};
use crate::solve::Options;
use crate::solve::batch::Batch;
use std::collections::HashMap;

/// Scenarios per part: probe profiles exist for one part at a time.
const PART: usize = 512;

/// Options of [`Grid::envelopes`].
#[derive(Clone, Debug, PartialEq)]
pub struct EnvelopeOptions {
    /// The connections: nodes that take the envelope (default `None`: every node with a load
    /// or generator).
    pub nodes: Option<Vec<Id>>,
    /// Power factor in (0, 1] (default 1): import draws and export absorbs `P·tan φ` reactive
    /// power.
    pub cos_phi: f64,
    /// Lowest phase voltage, per unit of nominal (default 0.90).
    pub u_min_pu: f64,
    /// Highest phase voltage, per unit of nominal (default 1.10).
    pub u_max_pu: f64,
    /// Largest branch loading (default 1.0), for branches with a rating.
    pub max_loading: f64,
    /// Relative bracket width (default 1e-3), with a 1 W absolute floor.
    pub tolerance: f64,
    /// Largest power searched per connection, W (default 1e8).
    pub max_power_w: f64,
    /// Options of every power flow, including threads and tap strategy.
    pub solve: Options,
}

impl Default for EnvelopeOptions {
    fn default() -> Self {
        EnvelopeOptions {
            nodes: None,
            cos_phi: 1.0,
            u_min_pu: 0.90,
            u_max_pu: 1.10,
            max_loading: 1.0,
            tolerance: 1e-3,
            max_power_w: 1e8,
            solve: Options::default(),
        }
    }
}

/// Operating envelopes: one row per scenario.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EnvelopeTable {
    /// Import envelope per connection (W): the largest added load verified feasible.
    pub import_w: Vec<f64>,
    /// The binding limit of the import envelope.
    pub import_limit: Vec<Limit>,
    /// The node or branch of that limit.
    pub import_element: Vec<Option<Id>>,
    /// The phase of a binding voltage limit.
    pub import_terminal: Vec<Option<Terminal>>,
    /// Export envelope per connection (W): the largest added generation verified feasible.
    pub export_w: Vec<f64>,
    /// The binding limit of the export envelope.
    pub export_limit: Vec<Limit>,
    /// The node or branch of that limit.
    pub export_element: Vec<Option<Id>>,
    /// The phase of a binding voltage limit.
    pub export_terminal: Vec<Option<Terminal>>,
}

impl EnvelopeTable {
    /// Number of rows (scenarios).
    #[must_use]
    pub fn len(&self) -> usize {
        self.import_w.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.import_w.is_empty()
    }

    fn push_import(&mut self, p: f64, b: &Binding) {
        self.import_w.push(p);
        self.import_limit.push(b.limit);
        self.import_element.push(b.element);
        self.import_terminal.push(b.terminal);
    }

    fn push_export(&mut self, p: f64, b: &Binding) {
        self.export_w.push(p);
        self.export_limit.push(b.limit);
        self.export_element.push(b.element);
        self.export_terminal.push(b.terminal);
    }
}

/// The envelopes of every scenario of `batch` (`None`: the grid as given).
pub(crate) fn envelopes(
    grid: &Grid,
    batch: Option<&Batch>,
    options: &EnvelopeOptions,
) -> Result<EnvelopeTable, Error> {
    let model = grid.model();
    let ho = HostingOptions {
        direction: Direction::Generation,
        phase: None,
        cos_phi: options.cos_phi,
        u_min_pu: options.u_min_pu,
        u_max_pu: options.u_max_pu,
        max_change_pu: None,
        max_loading: options.max_loading,
        nodes: options.nodes.clone(),
        tolerance: options.tolerance,
        max_power_w: options.max_power_w,
        together: true,
        solve: options.solve,
    };
    let mut problems = hosting::problems(model, &ho);
    let connections: Vec<Id> = if let Some(list) = &options.nodes {
        list.clone()
    } else {
        let attached: std::collections::HashSet<Id> =
            model.loads.iter().map(|l| l.node).chain(model.generators.iter().map(|g| g.node)).collect();
        model.nodes.iter().map(|n| n.id).filter(|id| attached.contains(id)).collect()
    };
    if connections.is_empty() {
        problems.push(Problem::new(
            ElementKind::Grid,
            None,
            Some("nodes"),
            "empty",
            "there is no connection to give an envelope",
            "give the connection nodes, or add the loads and generators of the grid",
        ));
    }
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }

    let given = Batch::new(1);
    let forecast = batch.unwrap_or(&given);
    grid.resolve_batch(forecast, &options.solve)?;
    let selected: std::collections::HashSet<_> = connections.iter().copied().collect();
    let (probe_model, first_id) = hosting::probe_model(model, &connections, None)?;
    let probe_grid = Grid::new(probe_model)?;
    let probes: Vec<Id> = (0..connections.len()).map(|k| first_id + k as Id).collect();
    let rated: HashMap<Id, f64> = model.nodes.iter().map(|n| (n.id, n.u_rated.0)).collect();
    // First trial: 10 kW at 400 V scaled with the level, shared by the connections.
    let first = connections
        .iter()
        .map(|id| 1e4 * math::powi(rated.get(id).copied().unwrap_or(400.0) / 400.0, 2))
        .fold(f64::INFINITY, f64::min)
        / connections.len() as f64;

    let branches: Vec<Id> = model
        .lines
        .iter()
        .map(|l| l.id)
        .chain(model.links.iter().map(|l| l.id))
        .chain(model.transformers.iter().map(|t| t.id))
        .collect();
    let mut table = EnvelopeTable::default();
    for start in (0..forecast.len()).step_by(PART) {
        let part: Vec<_> = (start..(start + PART).min(forecast.len())).collect();
        let base = forecast.select(&part);
        let solved = probe_grid.solve_batch(base.clone(), &options.solve)?;
        let layout = solved.layout();
        let neutral: HashMap<Id, usize> = (0..layout.rows())
            .filter(|&r| layout.terminal[r] == Terminal::N)
            .map(|r| (layout.node[r], r))
            .collect();
        let limits = hosting::Limits {
            options: &ho,
            phases: (0..layout.rows())
                .filter(|&r| layout.terminal[r] != Terminal::N)
                .map(|r| (layout.node[r], layout.terminal[r], r, neutral.get(&layout.node[r]).copied()))
                .collect(),
            row_base: layout.base.clone(),
            branches: branches.clone(),
            base: Vec::new(),
        };
        let b0 = solved.map_states(|voltage, loading, rows| {
            let missing = rows
                .iter()
                .filter(|r| !r.energized && r.terminal != Terminal::N && selected.contains(&r.node))
                .map(|r| r.node)
                .min();
            if let Some(node) = missing {
                return Binding::new(f64::NEG_INFINITY, Limit::Unsupplied, Some(node), None);
            }
            limits.bind(voltage, loading, |r| rows[r].energized)
        });
        let mut searches: Vec<Search> = Vec::with_capacity(2 * part.len());
        for (k, binding) in b0.into_iter().enumerate() {
            let b = binding.unwrap_or_else(Binding::failed);
            for sign in [1.0, -1.0] {
                let mut s =
                    Search::new(connections.clone(), probes.clone(), b.kinds, first, options.max_power_w);
                s.scenario = k;
                s.sign = sign;
                if !b.feasible() {
                    let limit = if matches!(b.limit, Limit::NotConverged | Limit::Unsupplied) {
                        b.limit
                    } else {
                        Limit::BaseCase
                    };
                    s.done = Some((0.0, Binding { limit, ..b }));
                }
                searches.push(s);
            }
        }
        hosting::run(&probe_grid, &base, &mut searches, &limits)?;
        for pair in searches.chunks(2) {
            let (Some((pi, bi)), Some((pe, be))) = (pair[0].done, pair[1].done) else {
                return Err(Error::Unsupported { what: "an envelope search that did not close".into() });
            };
            table.push_import(pi, &bi);
            table.push_export(pe, &be);
        }
    }
    Ok(table)
}
