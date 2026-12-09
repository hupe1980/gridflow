//! Power flow, state estimation, short-circuit currents and hosting capacity for
//! distribution grids in pure Rust: symmetric and unbalanced, radial and meshed, three- and four-wire, from medium to
//! low voltage.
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
//! follow a grid-code [`Control`](model::Control) (cos φ, cos φ(P), Q(U), P(U)); a
//! [`Regulator`] moves a transformer's tap to hold a voltage band ([`Taps`]).
//! [`Grid::estimate`] finds the state that best fits the grid's measurements;
//! [`Grid::short_circuit`] and [`Grid::fault`] give IEC 60909 short-circuit currents;
//! [`Grid::hosting_capacity`] the largest generation or load per node within voltage and
//! loading limits; [`Grid::sensitivities`] how voltages and loadings respond to power at each
//! node. A result either converged within the tolerance or is an [`Error`] that
//! says why.
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod dense;
mod error;
mod estimate;
mod hosting;
mod limits;
mod linalg;
pub mod model;
mod network;
mod pgm;
mod regulate;
mod results;
mod sensitivity;
mod short_circuit;
mod solve;
pub mod units;
mod validate;

pub use error::{Attempt, Error, NotConverged, Problem, SolveMethod, StopReason};
pub use estimate::{Estimate, MeasurementTable, Quantity};
pub use hosting::{Direction, HostingOptions, HostingTable, Limit};
pub use limits::Limits;
pub use model::{ElementKind, Id, Model, Regulator, Side, Terminal};
pub use num_complex::Complex64;
pub use regulate::{RegulatorState, RegulatorTable};
pub use results::{
    ApplianceTable, BatchFlows, BatchNodes, BranchTable, ConductorTable, ConnectionTable, NodeTable, Solution,
};
pub use sensitivity::{Sensitivities, SensitivityOptions};
pub use short_circuit::{
    Fault, FaultCase, FaultKind, FaultSolution, ShortCircuitOptions, ShortCircuitTable, TerminalSet,
};
pub use solve::batch::{Batch, MeasurementProfile, Profile, SourceProfile};
pub use solve::{Method, Options, Symmetry, Taps};

use network::{Mode, Topology};
use solve::{Case, Prepared};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// A converged state with the network (at the final tap positions) and case it belongs to.
pub(crate) struct State {
    pub(crate) prep: Arc<Prepared>,
    pub(crate) case: Case,
    symmetry: Symmetry,
    pub(crate) converged: solve::Converged,
    regulators: RegulatorTable,
}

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
    estimators: [OnceLock<Result<Arc<estimate::Estimator>, Error>>; 2],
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
                estimators: [OnceLock::new(), OnceLock::new()],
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

    /// The symmetry of an estimate: `Auto` is asymmetric when the grid needs it or a
    /// measurement names a phase.
    fn estimation_symmetry(&self, symmetry: Symmetry) -> Symmetry {
        let model = &self.inner.model;
        let phased = model.measurements.iter().any(|m| match m {
            model::Measurement::Voltage { terminal, .. }
            | model::Measurement::Power { terminal, .. }
            | model::Measurement::Current { terminal, .. } => terminal.is_some(),
        });
        if symmetry == Symmetry::Auto && phased { Symmetry::Asymmetric } else { symmetry.resolve(model) }
    }

    fn estimator(&self, symmetry: Symmetry) -> Result<Arc<estimate::Estimator>, Error> {
        let (cell, mode) = match symmetry {
            Symmetry::Asymmetric => (&self.inner.estimators[1], Mode::Asymmetric),
            _ => (&self.inner.estimators[0], Mode::Symmetric),
        };
        cell.get_or_init(|| {
            estimate::Estimator::new(&self.inner.model, &self.inner.topology, mode).map(Arc::new)
        })
        .clone()
    }

    /// Estimate the state from the grid's measurements by weighted least squares, with the
    /// scheduled powers of unmeasured loads and generators as pseudo-measurements
    /// ([`Options::pseudo_sigma`]). Generator controls do not apply: an estimate takes powers
    /// as measured or scheduled. A source's voltage magnitude is estimated; its angle is the
    /// reference.
    ///
    /// # Errors
    /// [`Error::NotObservable`] when the measurements do not determine the state (no voltage
    /// measurement); [`Error::NotConverged`] with method `wls`; the network errors of
    /// [`Grid::solve`].
    pub fn estimate(&self, options: &Options) -> Result<Estimate, Error> {
        options.check()?;
        let symmetry = self.estimation_symmetry(options.symmetry);
        let est = self.estimator(symmetry)?;
        let model = &self.inner.model;
        let case = Case::base(&est.prep.network, model);
        let values = est.values(model, &case, options.pseudo_sigma, &|_| (f64::NAN, f64::NAN));
        let out = est.run(model, &case, &values, options)?;
        let solution = self.solution(
            &est.prep,
            &out.case,
            symmetry,
            options.tolerance,
            out.converged,
            RegulatorTable::default(),
        );
        Ok(Estimate {
            solution,
            table: out.table,
            gain: Some(Arc::new(estimate::Gain { estimator: est.clone(), x: out.x, values })),
            measurements: OnceLock::new(),
            objective: out.objective,
            degrees_of_freedom: out.degrees_of_freedom,
        })
    }

    /// Short-circuit currents by the equivalent voltage source method of IEC 60909-0: at every
    /// energized node (or [`ShortCircuitOptions::nodes`]) and for every fault type, the
    /// initial current `I_k''`, the peak current `i_p` and the thermal equivalent current
    /// `I_th` of the worst faulted phase, maximum or minimum ([`FaultCase`]). Faults are
    /// solved in the conductors as modelled, neutral and earthing included.
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options (every problem at once), an unknown node, or a
    /// node whose fault has no current path; the network errors of [`Grid::solve`] in an
    /// asymmetric solve.
    pub fn short_circuit(&self, options: &ShortCircuitOptions) -> Result<ShortCircuitTable, Error> {
        short_circuit::ShortCircuit::new(&self.inner.model, options)?.table()
    }

    /// One fault in detail: the currents into the fault and the grid's tables during it.
    /// [`ShortCircuitOptions::case`] sets the voltage factor and corrections; the nodes and
    /// kinds of the options are not used.
    ///
    /// # Errors
    /// As [`Grid::short_circuit`], and for a node that does not exist, is not energized or
    /// lacks a faulted terminal.
    pub fn fault(&self, fault: &Fault, options: &ShortCircuitOptions) -> Result<FaultSolution, Error> {
        short_circuit::ShortCircuit::new(&self.inner.model, options)?.fault(fault)
    }

    /// Hosting capacity: per node, the largest added generation or load such that every
    /// phase voltage stays within its band (and its allowed change) and every rated branch
    /// within its loading limit, each capacity a converged power flow (see
    /// [`HostingOptions`]). Inverter controls and tap regulators act as in [`Grid::solve`].
    ///
    /// # Errors
    /// [`Error::Invalid`] for invalid options (every problem at once); the errors of
    /// [`Grid::solve`] when the base case does not solve; [`Error::Unsupported`] naming the
    /// nodes whose search did not close within its round limit (bounded by construction).
    ///
    /// ```
    /// use gridflow::{Grid, HostingOptions};
    ///
    /// let grid = Grid::from_json(&std::fs::read_to_string("examples/feeder.json")?)?;
    /// let pv = grid.hosting_capacity(&HostingOptions::default())?;
    /// let r = pv.row(3).unwrap();
    /// println!("{:.0} kW, {}", pv.p_w[r] / 1e3, pv.limit[r].as_str());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn hosting_capacity(&self, options: &HostingOptions) -> Result<HostingTable, Error> {
        hosting::hosting_capacity(self, options)
    }

    /// Solve the power flow, with every tap [`Regulator`] choosing its position
    /// ([`Options::taps`]): each round is a converged power flow at given positions, and the
    /// result is the power flow at the positions reported in [`Solution::regulators`].
    ///
    /// # Errors
    /// [`Error::Invalid`] when the network is not solvable as modelled (a floating
    /// conductor, a sequence line without zero-sequence data in an asymmetric solve);
    /// [`Error::Unsupported`] for a matrix line with fewer than three phases or an earthed phase
    /// terminal in a symmetric solve; [`Error::NotConverged`] with every attempt when no method
    /// converged (at any tried tap position); [`Error::Regulation`] when regulators do not
    /// settle within their bound.
    pub fn solve(&self, options: &Options) -> Result<Solution, Error> {
        let s = self.solve_state(options)?;
        Ok(self.solution_of(&s, options.tolerance))
    }

    pub(crate) fn solution_of(&self, s: &State, tolerance: f64) -> Solution {
        self.solution(&s.prep, &s.case, s.symmetry, tolerance, s.converged.clone(), s.regulators.clone())
    }

    /// Sensitivities at the operating point of [`Grid::solve`]: per site node, the derivative
    /// of every phase voltage and every branch loading with respect to the active and reactive
    /// power consumed there (see [`SensitivityOptions`]). One factorization of the power-flow
    /// Jacobian serves all sites; inverter controls respond, tap positions are held.
    ///
    /// # Errors
    /// [`Error::Invalid`] for an unknown node, a node without the phase, or a single phase
    /// with a symmetric solve; the errors of [`Grid::solve`]; [`Error::Limit`] when the
    /// matrices would exceed 10⁸ entries (choose fewer sites); [`Error::Unsupported`] when
    /// the Jacobian at the operating point is singular (the voltage-collapse point).
    ///
    /// ```
    /// use gridflow::{Grid, SensitivityOptions, Terminal};
    ///
    /// let grid = Grid::from_json(&std::fs::read_to_string("examples/feeder.json")?)?;
    /// let s = grid.sensitivities(&SensitivityOptions::default())?;
    /// let (c, r) = (s.column(3).unwrap(), s.row(3, Terminal::A).unwrap());
    /// println!("{:.2} V per kW", -1e3 * s.du_dp[c * s.rows() + r]); // feed-in raises the voltage
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sensitivities(&self, options: &SensitivityOptions) -> Result<Sensitivities, Error> {
        sensitivity::sensitivities(self, options)
    }

    /// The converged state of [`Grid::solve`] with the network and case it belongs to.
    pub(crate) fn solve_state(&self, options: &Options) -> Result<State, Error> {
        options.check()?;
        let model = &self.inner.model;
        let symmetry = options.symmetry.resolve(model);
        let mut prep = self.prepared(symmetry)?;
        let mut case = Case::base(&prep.network, model);
        let Some(search) = regulate::Search::new(model, options.taps) else {
            let converged = solve::run(&prep, &case, options)?;
            let regulators = if model.regulators.is_empty() {
                RegulatorTable::default()
            } else {
                regulate::Search::held(model, &prep.network, &case.fixed, &converged.v)
            };
            return Ok(State { prep, case, symmetry, converged, regulators });
        };
        let mut state = search.start();
        loop {
            let converged = match state.recall() {
                Some(c) => c.clone(),
                None => solve::run(&prep, &case, options)?,
            };
            let u = search.measure(&prep.network, &case.fixed, &converged.v);
            state.remember(&converged);
            if let regulate::Next::Done = search.advance(&mut state, &u)? {
                let regulators = regulate::Search::table(model, Some(&search), Some(&state), &u);
                return Ok(State { prep, case, symmetry, converged, regulators });
            }
            prep = self.prepared_at(symmetry, &search, &state)?;
            case = Case::base(&prep.network, model);
        }
    }

    /// The network with the taps of `state`.
    fn prepared_at(
        &self,
        symmetry: Symmetry,
        search: &regulate::Search,
        state: &regulate::State,
    ) -> Result<Arc<Prepared>, Error> {
        if search.at_start(state) {
            return self.prepared(symmetry);
        }
        let mut model = self.inner.model.clone();
        for (t, position) in search.positions(state) {
            if let Some(tap) = model.transformers.get_mut(t).and_then(|t| t.tap.as_mut()) {
                tap.pos = position;
            }
        }
        let mode = match symmetry.resolve(&model) {
            Symmetry::Asymmetric => Mode::Asymmetric,
            _ => Mode::Symmetric,
        };
        network::build(&model, &self.inner.topology, mode).map(|n| Arc::new(Prepared::new(n)))
    }

    fn solution(
        &self,
        prep: &Prepared,
        case: &Case,
        symmetry: Symmetry,
        tolerance: f64,
        c: solve::Converged,
        regulators: RegulatorTable,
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
            regulators,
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
        let mut out = BatchSolution {
            grid: self.clone(),
            prep: Arc::clone(&prep),
            tapped: Vec::new(),
            prep_index: Vec::new(),
            regulators: Vec::new(),
            plan,
            symmetry,
            tolerance: options.tolerance,
            threads: options.threads,
            results,
            estimated: Vec::new(),
            flows: OnceLock::new(),
        };
        let model = &self.inner.model;
        match regulate::Search::new(model, options.taps) {
            Some(search) => self.regulate_batch(&mut out, &search, options),
            None if !model.regulators.is_empty() => {
                let base = out.plan.fixed(usize::MAX);
                out.regulators = (0..out.len())
                    .map(|k| match &out.results[k] {
                        Ok(c) => {
                            let fixed =
                                if out.plan.changes_sources() { out.plan.fixed(k) } else { base.clone() };
                            regulate::Search::held(model, &prep.network, &fixed, &c.v)
                        }
                        Err(_) => RegulatorTable::default(),
                    })
                    .collect();
            }
            None => {}
        }
        Ok(out)
    }

    /// Regulate the taps of every scenario of `out`, solved at the given positions: each round
    /// solves the scenarios still moving, grouped by tap positions, on the network of those
    /// positions. Only the networks of final positions are kept.
    fn regulate_batch(&self, out: &mut BatchSolution, search: &regulate::Search, options: &Options) {
        let model = &self.inner.model;
        let n = out.len();
        let base = out.plan.fixed(usize::MAX);
        let fixed = |plan: &solve::batch::Plan, k: usize| {
            if plan.changes_sources() { plan.fixed(k) } else { base.clone() }
        };
        let mut states: Vec<regulate::State> = (0..n).map(|_| search.start()).collect();
        out.regulators = vec![RegulatorTable::default(); n];
        out.prep_index = vec![0; n];
        let mut finals: HashMap<Vec<i32>, u32> = HashMap::new();
        finals.insert(regulate::Search::key(&states[0]), 0);
        let mut round: HashMap<Vec<i32>, Arc<Prepared>> = HashMap::new();
        round.insert(regulate::Search::key(&states[0]), Arc::clone(&out.prep));
        let mut pending: Vec<usize> = (0..n).filter(|&k| out.results[k].is_ok()).collect();
        while !pending.is_empty() {
            let mut moving = Vec::new();
            for k in pending {
                let state = &mut states[k];
                let key = regulate::Search::key(state);
                let (Some(prep), Ok(converged)) = (round.get(&key), &out.results[k]) else { continue };
                let u = search.measure(&prep.network, &fixed(&out.plan, k), &converged.v);
                state.remember(converged);
                match search.advance(state, &u) {
                    Err(e) => out.results[k] = Err(e),
                    Ok(regulate::Next::Done) => {
                        out.regulators[k] = regulate::Search::table(model, Some(search), Some(state), &u);
                        let next = u32::try_from(out.tapped.len() + 1).unwrap_or(u32::MAX);
                        let index = *finals.entry(key).or_insert_with(|| {
                            out.tapped.push(Arc::clone(prep));
                            next
                        });
                        out.prep_index[k] = index;
                        state.forget();
                    }
                    Ok(regulate::Next::Solve) => moving.push(k),
                }
            }
            // The next round: networks of the new positions, solves grouped by positions.
            let mut groups: HashMap<Vec<i32>, Vec<usize>> = HashMap::new();
            let mut next_round: HashMap<Vec<i32>, Arc<Prepared>> = HashMap::new();
            for &k in &moving {
                let key = regulate::Search::key(&states[k]);
                if !next_round.contains_key(&key) {
                    match self.prepared_at(out.symmetry, search, &states[k]) {
                        Ok(prep) => {
                            next_round.insert(key.clone(), prep);
                        }
                        Err(e) => {
                            out.results[k] = Err(e);
                            continue;
                        }
                    }
                }
                if let Some(c) = states[k].recall() {
                    out.results[k] = Ok(c.clone());
                } else {
                    groups.entry(key).or_default().push(k);
                }
            }
            let mut keys: Vec<&Vec<i32>> = groups.keys().collect();
            keys.sort_unstable();
            for key in keys {
                let (Some(prep), Some(scenarios)) = (next_round.get(key), groups.get(key)) else { continue };
                let solved = solve::batch::solve_subset(prep, &out.plan, scenarios, options);
                for (&k, r) in scenarios.iter().zip(solved) {
                    out.results[k] = r;
                }
            }
            round = next_round;
            pending = moving.into_iter().filter(|&k| out.results[k].is_ok()).collect();
        }
    }

    /// Estimate the state of every scenario of a batch: measurement profiles change the
    /// measured values, load and generator profiles the pseudo-measurements. The estimator is
    /// built once; a scenario that fails does not fail the batch. Normalized residuals are
    /// left to [`Grid::estimate`]; [`BatchSolution::objective`] flags scenarios with bad data.
    ///
    /// # Errors
    /// [`Error::Invalid`] for profiles that refer to unknown elements or measurements or have
    /// invalid values; [`Error::Unsupported`] for source profiles (the source voltage is
    /// estimated); the errors of [`Grid::estimate`] that concern the network itself.
    pub fn estimate_batch(
        &self,
        batch: impl Into<Arc<Batch>>,
        options: &Options,
    ) -> Result<BatchSolution, Error> {
        let batch = batch.into();
        options.check()?;
        Limits::check("scenarios", Limits::default().scenarios, batch.len())?;
        if !batch.sources().is_empty() {
            return Err(Error::Unsupported {
                what: "source profiles in an estimate: the source voltage is estimated from the measurements"
                    .into(),
            });
        }
        let symmetry = self.estimation_symmetry(options.symmetry);
        let est = self.estimator(symmetry)?;
        let model = &self.inner.model;
        let plan = solve::batch::Plan::new(&est.prep, model, batch)?;
        let parts = solve::batch::par_blocks(plan.len(), options.threads, |range| {
            let cases = plan.cases(&est.prep, range.clone());
            range
                .zip(&cases)
                .map(|(k, case)| {
                    let values = est.values(model, case, options.pseudo_sigma, &|i| plan.measured(k, i));
                    est.run(model, case, &values, options)
                })
                .collect()
        });
        let mut results = Vec::with_capacity(plan.len());
        let mut estimated = Vec::with_capacity(plan.len());
        for part in parts {
            match part {
                Ok(out) => {
                    results.push(Ok(out.converged));
                    estimated.push(Some((out.case, out.objective)));
                }
                Err(e) => {
                    results.push(Err(e));
                    estimated.push(None);
                }
            }
        }
        while results.len() < plan.len() {
            results.push(Err(Error::Unsupported { what: "a worker thread stopped".into() }));
            estimated.push(None);
        }
        Ok(BatchSolution {
            grid: self.clone(),
            prep: Arc::clone(&est.prep),
            tapped: Vec::new(),
            prep_index: Vec::new(),
            regulators: Vec::new(),
            plan,
            symmetry,
            tolerance: options.tolerance,
            threads: options.threads,
            results,
            estimated,
            flows: OnceLock::new(),
        })
    }
}

/// The results of a batch: per scenario a converged state or the error that says why.
pub struct BatchSolution {
    grid: Grid,
    /// The grid's network.
    prep: Arc<Prepared>,
    /// The networks of other final tap positions.
    tapped: Vec<Arc<Prepared>>,
    /// Per scenario: 0 for `prep`, `i` for `tapped[i − 1]` (empty: all `prep`).
    prep_index: Vec<u32>,
    /// Per scenario: its regulators (empty without regulators).
    regulators: Vec<RegulatorTable>,
    plan: solve::batch::Plan,
    symmetry: Symmetry,
    tolerance: f64,
    threads: Option<usize>,
    results: Vec<Result<solve::Converged, Error>>,
    /// Per scenario of an estimate: the estimated case and the objective.
    estimated: Vec<Option<(Case, f64)>>,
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
        let prep = self.prep(k);
        let case = self.case(k).unwrap_or_else(|| self.plan.case(prep, k));
        let regulators = self.regulators.get(k).cloned().unwrap_or_default();
        Ok(self.grid.solution(prep, &case, self.symmetry, self.tolerance, converged, regulators))
    }

    /// The network of scenario `k`.
    fn prep(&self, k: usize) -> &Prepared {
        match self.prep_index.get(k).copied().unwrap_or(0) {
            0 => &self.prep,
            i => self.tapped.get(i as usize - 1).unwrap_or(&self.prep),
        }
    }

    /// Tap positions of scenario `k`, one per regulator in model order; `None` when it failed.
    #[must_use]
    pub fn taps(&self, k: usize) -> Option<&[i32]> {
        self.regulators(k).map(|r| r.tap.as_slice())
    }

    /// The regulators of scenario `k`; `None` when it failed or for an estimate.
    #[must_use]
    pub fn regulators(&self, k: usize) -> Option<&RegulatorTable> {
        if !self.ok(k) {
            return None;
        }
        self.regulators.get(k)
    }

    /// The grid the batch was solved on.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// The estimated case of scenario `k` of an estimate.
    fn case(&self, k: usize) -> Option<Case> {
        self.estimated.get(k).and_then(|e| e.as_ref()).map(|e| e.0.clone())
    }

    /// The objective `J` of scenario `k` of [`Grid::estimate_batch`] (see
    /// [`Estimate::objective`]); `None` for a power flow or a failed scenario.
    #[must_use]
    pub fn objective(&self, k: usize) -> Option<f64> {
        self.estimated.get(k).and_then(|e| e.as_ref()).map(|e| e.1)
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
                let mut cases = self.plan.cases(&self.prep, range.clone());
                for (k, case) in range.clone().zip(cases.iter_mut()) {
                    if let Some(own) = self.case(k) {
                        *case = own;
                    }
                }
                for (k, case) in range.zip(&cases) {
                    let tables = self.results[k].as_ref().ok().map(|c| {
                        results::tables(&self.prep(k).network, model, &self.grid.inner.topology, case, &c.v)
                    });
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

    /// `f` of every converged scenario's node voltages (V, in the rows of
    /// [`BatchSolution::nodes`]) and branch loadings (in the rows of [`BatchFlows`]), on the
    /// batch's threads; `None` where the scenario failed. No other table is built.
    pub(crate) fn map_states<T: Send>(&self, f: impl Fn(&[Complex64], &[f64]) -> T + Sync) -> Vec<Option<T>> {
        let model = &self.grid.inner.model;
        let base = self.plan.fixed(usize::MAX);
        let mut out = solve::batch::par_blocks(self.results.len(), self.threads, |range| {
            let (mut voltage, mut loading) = (Vec::new(), Vec::new());
            range
                .map(|k| {
                    let c = self.results[k].as_ref().ok()?;
                    let own = match self.estimated.get(k).and_then(|e| e.as_ref()) {
                        Some((case, _)) => Some(case.fixed.clone()),
                        None => self.plan.changes_sources().then(|| self.plan.fixed(k)),
                    };
                    let fixed = own.as_ref().unwrap_or(&base);
                    let net = &self.prep(k).network;
                    voltage.clear();
                    voltage.extend(
                        net.rows
                            .iter()
                            .map(|row| solve::pin_voltage(row.pin, &c.v, fixed) * row.base * row.rotation),
                    );
                    loading.clear();
                    results::loadings(net, model, fixed, &c.v, &mut loading);
                    Some(f(&voltage, &loading))
                })
                .collect()
        });
        // A worker that stopped leaves its scenarios out: mark them failed.
        out.resize_with(self.results.len(), || None);
        out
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
            let own = match self.estimated.get(k).and_then(|e| e.as_ref()) {
                Some((case, _)) => Some(case.fixed.clone()),
                None => self.plan.changes_sources().then(|| self.plan.fixed(k)),
            };
            let fixed = own.as_ref().unwrap_or(&base);
            out.voltage.extend(
                net.rows.iter().map(|row| solve::pin_voltage(row.pin, &c.v, fixed) * row.base * row.rotation),
            );
        }
        out
    }
}
