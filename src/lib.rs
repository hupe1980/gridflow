//! Power flow for distribution grids in pure Rust: symmetric and unbalanced, radial and
//! meshed, three- and four-wire, from medium to low voltage.
//!
//! ```
//! use gridflow::{Grid, Options, Terminal};
//!
//! let grid = Grid::from_json(&std::fs::read_to_string("examples/feeder.json")?)?;
//! let solution = grid.solve(&Options::default())?;
//! println!("{:.4} pu", solution.u_pu(3, Terminal::A).unwrap_or_default()); // 0.9551 pu
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A [`Grid`] is built from a [`Model`] (gridflow's own JSON, or the Power Grid Model input
//! format), validated once — every problem reported at once — and solved as often as needed:
//! symmetric or asymmetric, one scenario or a [`Batch`]. Every node is a set of conductor
//! terminals (a, b, c, n); neutral and earthing are modelled, never assumed. Generators can
//! follow a grid-code [`Control`](model::Control) (cos φ, cos φ(P), Q(U), P(U)). A result either
//! converged within the tolerance or is an [`Error`] that says why.
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod dense;
mod error;
mod limits;
mod linalg;
pub mod model;
mod network;
mod pgm;
mod results;
mod solve;
pub mod units;
mod validate;

pub use error::{Attempt, Error, NotConverged, Problem, SolveMethod, StopReason};
pub use limits::Limits;
pub use model::{ElementKind, Id, Model, Side, Terminal};
pub use num_complex::Complex64;
pub use results::{
    ApplianceTable, BatchFlows, BatchNodes, BranchTable, ConductorTable, ConnectionTable, NodeTable, Solution,
};
pub use solve::batch::{Batch, Profile, SourceProfile};
pub use solve::{Method, Options, Symmetry};

use network::{Mode, Topology};
use solve::{Case, Prepared};
use std::sync::{Arc, OnceLock};

/// A validated grid, ready to solve.
///
/// Cloning is cheap; the assembled network and its factorisation are built on first use per
/// symmetry and shared by every solve.
#[derive(Clone)]
pub struct Grid {
    inner: Arc<Inner>,
}

struct Inner {
    model: Model,
    topology: Topology,
    symmetric: OnceLock<Result<Arc<Prepared>, Error>>,
    asymmetric: OnceLock<Result<Arc<Prepared>, Error>>,
}

impl core::fmt::Debug for Grid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Grid").field("elements", &self.inner.model.element_count()).finish_non_exhaustive()
    }
}

impl Grid {
    /// Validate a model.
    ///
    /// # Errors
    /// [`Error::Limit`] above the default element limit; [`Error::Invalid`] with every
    /// problem found.
    pub fn new(model: Model) -> Result<Grid, Error> {
        Grid::with_limits(model, &Limits::default())
    }

    /// Validate a model under the given limits.
    ///
    /// # Errors
    /// As [`Grid::new`].
    pub fn with_limits(model: Model, limits: &Limits) -> Result<Grid, Error> {
        Limits::check("elements", limits.elements, model.element_count())?;
        let problems = validate::validate(&model);
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        let topology = Topology::new(&model);
        Ok(Grid {
            inner: Arc::new(Inner {
                model,
                topology,
                symmetric: OnceLock::new(),
                asymmetric: OnceLock::new(),
            }),
        })
    }

    /// Read gridflow JSON.
    ///
    /// # Errors
    /// [`Error::Limit`], [`Error::Parse`] or the errors of [`Grid::new`].
    pub fn from_json(text: &str) -> Result<Grid, Error> {
        Grid::from_json_with(text, &Limits::default())
    }

    /// Read gridflow JSON under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_json`].
    pub fn from_json_with(text: &str, limits: &Limits) -> Result<Grid, Error> {
        limits.check_bytes(text)?;
        if !text.trim_start().starts_with('{') {
            return Err(Error::Parse {
                format: "gridflow",
                message: "a gridflow document is a JSON object".into(),
            });
        }
        let model: Model = serde_json::from_str(text)
            .map_err(|e| Error::Parse { format: "gridflow", message: e.to_string() })?;
        Grid::with_limits(model, limits)
    }

    /// Read Power Grid Model input JSON (format version 1.0).
    ///
    /// # Errors
    /// [`Error::Limit`], [`Error::Parse`], [`Error::Unsupported`] for components or
    /// attributes gridflow does not model, or the errors of [`Grid::new`].
    pub fn from_pgm_json(text: &str) -> Result<Grid, Error> {
        Grid::from_pgm_json_with(text, &Limits::default())
    }

    /// Read Power Grid Model input JSON under the given limits.
    ///
    /// # Errors
    /// As [`Grid::from_pgm_json`].
    pub fn from_pgm_json_with(text: &str, limits: &Limits) -> Result<Grid, Error> {
        let model = pgm::input(text, limits)?;
        Grid::with_limits(model, limits)
    }

    /// Read a Power Grid Model batch update dataset for this grid.
    ///
    /// # Errors
    /// [`Error::Limit`], [`Error::Parse`], or [`Error::Unsupported`] for updates gridflow
    /// cannot batch (branch switching, source status).
    pub fn batch_from_pgm_json(&self, text: &str) -> Result<Batch, Error> {
        pgm::update(text, &self.inner.model, &Limits::default())
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.inner.model
    }

    /// The model as gridflow JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.inner.model).unwrap_or_default()
    }

    fn prepared(&self, symmetry: Symmetry) -> Result<Arc<Prepared>, Error> {
        let (cell, mode) = match symmetry.resolve(&self.inner.model) {
            Symmetry::Asymmetric => (&self.inner.asymmetric, Mode::Asymmetric),
            _ => (&self.inner.symmetric, Mode::Symmetric),
        };
        cell.get_or_init(|| {
            network::build(&self.inner.model, &self.inner.topology, mode).map(|n| Arc::new(Prepared::new(n)))
        })
        .clone()
    }

    /// Solve the power flow.
    ///
    /// # Errors
    /// [`Error::Invalid`] when the network is not solvable as modelled (a floating
    /// conductor, a sequence line without zero-sequence data in an asymmetric solve);
    /// [`Error::Unsupported`] for a matrix line with fewer than three phases or an earthed phase
    /// terminal in a symmetric solve; [`Error::NotConverged`] with every attempt when no method converged.
    pub fn solve(&self, options: &Options) -> Result<Solution, Error> {
        options.check()?;
        let symmetry = options.symmetry.resolve(&self.inner.model);
        let prep = self.prepared(symmetry)?;
        let case = Case::base(&prep.network, &self.inner.model);
        let converged = solve::run(&prep, &case, options)?;
        Ok(self.solution(&prep, &case, symmetry, options.tolerance, converged))
    }

    fn solution(
        &self,
        prep: &Prepared,
        case: &Case,
        symmetry: Symmetry,
        tolerance: f64,
        c: solve::Converged,
    ) -> Solution {
        let t = results::tables(&prep.network, &self.inner.model, &self.inner.topology, case, &c.v);
        Solution {
            symmetry,
            method: c.method,
            iterations: c.iterations,
            residuals: c.residuals,
            tolerance,
            nodes: t.nodes,
            branches: t.branches,
            conductors: t.conductors,
            appliances: t.appliances,
            connections: t.connections,
            losses: t.losses,
        }
    }

    /// Solve every scenario of a batch. A scenario that fails does not fail the batch.
    ///
    /// # Errors
    /// [`Error::Invalid`] when an update refers to an unknown element or has invalid values;
    /// the errors of [`Grid::solve`] that concern the network itself.
    pub fn solve_batch(
        &self,
        batch: impl Into<Arc<Batch>>,
        options: &Options,
    ) -> Result<BatchSolution, Error> {
        let batch = batch.into();
        options.check()?;
        Limits::check("scenarios", Limits::default().scenarios, batch.len())?;
        let symmetry = options.symmetry.resolve(&self.inner.model);
        let prep = self.prepared(symmetry)?;
        let plan = solve::batch::Plan::new(&prep, &self.inner.model, batch)?;
        let mut results = solve::batch::solve(&prep, &plan, options);
        while results.len() < plan.len() {
            results.push(Err(Error::Unsupported { what: "a worker thread stopped".into() }));
        }
        Ok(BatchSolution {
            grid: self.clone(),
            prep,
            plan,
            symmetry,
            tolerance: options.tolerance,
            threads: options.threads,
            results,
            flows: OnceLock::new(),
        })
    }
}

/// The results of a batch: per scenario a converged state or the error that says why.
pub struct BatchSolution {
    grid: Grid,
    prep: Arc<Prepared>,
    plan: solve::batch::Plan,
    symmetry: Symmetry,
    tolerance: f64,
    threads: Option<usize>,
    results: Vec<Result<solve::Converged, Error>>,
    flows: OnceLock<BatchFlows>,
}

impl core::fmt::Debug for BatchSolution {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BatchSolution")
            .field("scenarios", &self.results.len())
            .field("failed", &self.failed())
            .finish_non_exhaustive()
    }
}

impl BatchSolution {
    /// The number of scenarios.
    #[must_use]
    pub fn len(&self) -> usize {
        self.results.len()
    }

    /// Whether there are no scenarios.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Symmetric or asymmetric.
    #[must_use]
    pub fn symmetry(&self) -> Symmetry {
        self.symmetry
    }

    /// Whether scenario `k` converged.
    #[must_use]
    pub fn ok(&self, k: usize) -> bool {
        self.results.get(k).is_some_and(Result::is_ok)
    }

    /// The error of scenario `k`, if it failed.
    #[must_use]
    pub fn error(&self, k: usize) -> Option<&Error> {
        self.results.get(k).and_then(|r| r.as_ref().err())
    }

    /// The number of scenarios that failed.
    #[must_use]
    pub fn failed(&self) -> usize {
        self.results.iter().filter(|r| r.is_err()).count()
    }

    /// Method and iterations of scenario `k`, if it converged.
    #[must_use]
    pub fn iterations(&self, k: usize) -> Option<(SolveMethod, u32)> {
        self.results.get(k)?.as_ref().ok().map(|c| (c.method, c.iterations))
    }

    /// The full solution of scenario `k`.
    ///
    /// # Errors
    /// The scenario's own error when it failed; [`Error::Unsupported`] for `k` out of range.
    pub fn solution(&self, k: usize) -> Result<Solution, Error> {
        let Some(result) = self.results.get(k) else {
            return Err(Error::Unsupported { what: format!("scenario {k} of {}", self.results.len()) });
        };
        let converged = result.clone()?;
        let case = self.plan.case(&self.prep, k);
        Ok(self.grid.solution(&self.prep, &case, self.symmetry, self.tolerance, converged))
    }

    /// Branch flows, appliance powers and losses of every scenario, computed on first use on
    /// the batch's threads and kept.
    pub fn flows(&self) -> &BatchFlows {
        self.flows.get_or_init(|| {
            let model = &self.grid.inner.model;
            let net = &self.prep.network;
            let mut keys = BatchFlows::default();
            for (kind, ids) in [
                (ElementKind::Line, model.lines.iter().map(|l| l.id).collect::<Vec<_>>()),
                (ElementKind::Link, model.links.iter().map(|l| l.id).collect()),
                (ElementKind::Transformer, model.transformers.iter().map(|t| t.id).collect()),
            ] {
                keys.branch_kind.extend(std::iter::repeat_n(kind, ids.len()));
                keys.branch_id.extend(ids);
            }
            keys.appliance_id = net.appliances.iter().map(|a| a.id).collect();
            keys.appliance_kind = net.appliances.iter().map(|a| a.kind).collect();
            let parts = solve::batch::par_blocks(self.results.len(), self.threads, |range| {
                let mut part = BatchFlows {
                    branch_id: keys.branch_id.clone(),
                    appliance_id: keys.appliance_id.clone(),
                    ..BatchFlows::default()
                };
                let cases = self.plan.cases(&self.prep, range.clone());
                for (k, case) in range.zip(&cases) {
                    let tables = self.results[k]
                        .as_ref()
                        .ok()
                        .map(|c| results::tables(net, model, &self.grid.inner.topology, case, &c.v));
                    part.push(tables.as_ref());
                }
                vec![part]
            });
            let mut all = keys;
            for part in parts {
                all.append(part);
            }
            // A worker that stopped leaves its scenarios out: mark them failed.
            while all.scenarios() < self.results.len() {
                all.push(None);
            }
            all
        })
    }

    /// Node voltages of every scenario, keyed like [`Solution::nodes`]; NaN for scenarios that
    /// failed (see [`BatchSolution::ok`]).
    #[must_use]
    pub fn nodes(&self) -> BatchNodes {
        let net = &self.prep.network;
        let mut out = BatchNodes {
            node: net.rows.iter().map(|r| r.node).collect(),
            terminal: net.rows.iter().map(|r| r.terminal).collect(),
            base: net.rows.iter().map(|r| r.base).collect(),
            voltage: Vec::with_capacity(net.rows.len() * self.results.len()),
        };
        let base = self.plan.fixed(usize::MAX);
        for (k, r) in self.results.iter().enumerate() {
            let Ok(c) = r else {
                out.voltage.extend(std::iter::repeat_n(Complex64::new(f64::NAN, f64::NAN), net.rows.len()));
                continue;
            };
            let own = self.plan.changes_sources().then(|| self.plan.fixed(k));
            let fixed = own.as_ref().unwrap_or(&base);
            out.voltage.extend(
                net.rows.iter().map(|row| solve::pin_voltage(row.pin, &c.v, fixed) * row.base * row.rotation),
            );
        }
        out
    }
}
