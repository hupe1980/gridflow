//! Batches: many scenarios of one grid, solved and read.
//!
//! Scenarios are grouped by the network they are solved on: the grid's, the grid at other tap
//! positions, or a state with other branch statuses or line parameters. A state is the grid's
//! model with these, its topology and its network; it is built when its scenarios are solved or
//! read and dropped after, so a study of thousands of states holds a few networks at a time.

use crate::estimate::Estimator;
use crate::model::Model;
use crate::network::{self, Mode, Topology};
use crate::regulate::{self, RegulatorTable};
use crate::results::{self, BatchFlows, BatchLoadings, BatchNodes, BatchVoltages};
use crate::solve::batch::{BLOCK, Plan, Profiles, par_blocks, solve_subset};
use crate::solve::{self, Case, Prepared};
use crate::{
    Batch, ElementKind, Error, Estimation, Grid, HeldOutErrors, Limits, Options, Solution, SolveMethod,
    Symmetry, TapSelection,
};
use num_complex::Complex64;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

/// Reads a state's node voltages (V) and branch loadings; see [`BatchSolution::map_states`].
pub(crate) type Reader<'a, R> = dyn Fn(&[Complex64], &[f64], &[network::NodeRow]) -> R + Sync + 'a;

/// A network some scenarios are solved on, with the model and topology it was built from and
/// its base case.
pub(crate) struct Net<'a> {
    pub model: Cow<'a, Model>,
    pub topology: Cow<'a, Topology>,
    pub prep: Arc<Prepared>,
    pub base: Cow<'a, Case>,
}

impl Net<'_> {
    /// The same network, independent of the grid it came from.
    pub fn into_owned(self) -> Net<'static> {
        Net {
            model: Cow::Owned(self.model.into_owned()),
            topology: Cow::Owned(self.topology.into_owned()),
            prep: self.prep,
            base: Cow::Owned(self.base.into_owned()),
        }
    }
}

/// Which network a scenario ends on: a state of the plan and tap positions
/// (transformer index, position) other than the grid's.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct NetKey {
    state: u32,
    taps: Vec<(usize, i32)>,
}

/// One solved scenario.
struct Solved {
    result: Result<solve::Converged, Error>,
    regulators: RegulatorTable,
    /// Final tap positions when they differ from the grid's.
    taps: Vec<(usize, i32)>,
    /// The network of those positions, kept for the unswitched grid.
    kept: Option<Arc<Prepared>>,
}

impl Solved {
    fn failed(e: Error) -> Solved {
        Solved { result: Err(e), regulators: RegulatorTable::default(), taps: Vec::new(), kept: None }
    }
}

fn mode_of(symmetry: Symmetry, model: &Model) -> Mode {
    match symmetry.resolve(model) {
        Symmetry::Asymmetric => Mode::Asymmetric,
        _ => Mode::Symmetric,
    }
}

/// `f(i)` for every `i < count` on up to `threads` workers, results in order.
fn par_items<T: Send>(count: usize, threads: Option<usize>, f: impl Fn(usize) -> Vec<T> + Sync) -> Vec<T> {
    par_blocks(count * BLOCK, threads, |range| f(range.start / BLOCK))
}

fn check_chunk_size(chunk_size: usize) -> Result<(), Error> {
    if chunk_size == 0 {
        return Err(Error::Invalid(vec![crate::error::Problem::new(
            ElementKind::Scenario,
            None,
            Some("chunk_size"),
            "not_positive",
            "chunk_size is zero",
            "give at least one scenario per chunk",
        )]));
    }
    Ok(())
}

enum Engine {
    PowerFlow(Arc<Prepared>),
    /// The estimator and the held-out mask of the settings.
    Estimate(Arc<Estimator>, Arc<[bool]>),
}

/// An on-demand batch from [`Grid::solve_batch_chunks`] or [`Grid::estimate_batch_chunks`].
/// Each item owns its results and starts at the given zero-based scenario index.
pub struct BatchChunks {
    grid: Grid,
    batch: Arc<Batch>,
    profiles: Arc<Profiles>,
    engine: Engine,
    options: Options,
    symmetry: Symmetry,
    start: usize,
    size: usize,
}

impl Iterator for BatchChunks {
    type Item = (usize, BatchSolution);

    fn next(&mut self) -> Option<Self::Item> {
        let start = self.start;
        if start == self.batch.len() {
            return None;
        }
        let end = start + self.size.min(self.batch.len() - start);
        let part = if start == 0 && end == self.batch.len() {
            Arc::clone(&self.batch)
        } else {
            Arc::new(self.batch.select(&(start..end).collect::<Vec<_>>()))
        };
        let prep = match &self.engine {
            Engine::PowerFlow(prep) => prep,
            Engine::Estimate(est, _) => &est.prep,
        };
        let plan = Plan::resolved(prep, self.grid.model(), part, Arc::clone(&self.profiles));
        self.start = end;
        let result = match &self.engine {
            Engine::PowerFlow(prep) => {
                self.grid.solve_plan(plan, Arc::clone(prep), self.symmetry, &self.options)
            }
            Engine::Estimate(est, held) => {
                self.grid.estimate_plan(plan, est, held, self.symmetry, &self.options)
            }
        };
        Some((start, result))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = (self.batch.len() - self.start).div_ceil(self.size);
        (left, Some(left))
    }
}

impl ExactSizeIterator for BatchChunks {}
impl std::iter::FusedIterator for BatchChunks {}

impl Grid {
    /// The network of state `state` of `plan` (0: the grid's).
    pub(crate) fn net<'a>(
        &'a self,
        symmetry: Symmetry,
        plan: &'a Plan,
        state: u32,
    ) -> Result<Net<'a>, Error> {
        if state == 0 {
            return Ok(Net {
                model: Cow::Borrowed(&self.inner.model),
                topology: Cow::Borrowed(&self.inner.topology),
                prep: self.prepared(symmetry)?,
                base: Cow::Borrowed(plan.base()),
            });
        }
        let Some(s) = plan.states().get(state as usize) else {
            return Err(Error::Unsupported { what: format!("state {state}") });
        };
        let model = plan.model(&self.inner.model, s);
        let topology = if s.switching.is_empty() {
            Cow::Borrowed(&self.inner.topology)
        } else {
            Cow::Owned(Topology::new(&model))
        };
        if s.switching.is_empty() && !plan.changes_impedances() {
            let (prep, base) = (self.prepared(symmetry)?, Cow::Borrowed(plan.base()));
            return Ok(Net { model: Cow::Owned(model), topology, prep, base });
        }
        let network = network::build(&model, &topology, mode_of(symmetry, &model))?;
        let prep = Arc::new(Prepared::like(network, &*self.prepared(symmetry)?));
        let base = Case::base(&prep.network, &model);
        Ok(Net { model: Cow::Owned(model), topology, prep, base: Cow::Owned(base) })
    }

    /// `net` with the given tap positions.
    pub(crate) fn tapped<'a>(
        net: &Net<'a>,
        symmetry: Symmetry,
        positions: impl Iterator<Item = (usize, i32)>,
    ) -> Result<Net<'a>, Error> {
        let mut model = net.model.clone().into_owned();
        for (t, position) in positions {
            if let Some(tap) = model.transformers.get_mut(t).and_then(|t| t.tap.as_mut()) {
                tap.pos = position;
            }
        }
        let network = network::build(&model, &net.topology, mode_of(symmetry, &model))?;
        let prep = Arc::new(Prepared::like(network, &net.prep));
        let base = Case::base(&prep.network, &model);
        Ok(Net { model: Cow::Owned(model), topology: net.topology.clone(), prep, base: Cow::Owned(base) })
    }

    /// Solve every scenario of a batch. A scenario that fails does not fail the batch.
    ///
    /// Scenarios that switch branches ([`crate::BranchProfile`]) or change line parameters
    /// ([`crate::LineProfile`]) are solved on their own network, with taps regulated on it; one
    /// network is built per distinct state.
    ///
    /// # Errors
    /// [`Error::Invalid`] when an update refers to an unknown element or has invalid values;
    /// the errors of [`Grid::solve`] that concern the grid's own network. A state
    /// whose network cannot be built fails its scenarios only.
    pub fn solve_batch(
        &self,
        batch: impl Into<Arc<Batch>>,
        options: &Options,
    ) -> Result<BatchSolution, Error> {
        let batch = batch.into();
        let (prep, symmetry, profiles) = self.resolve_batch(&batch, options)?;
        let plan = Plan::resolved(&prep, &self.inner.model, batch, Arc::new(profiles));
        Ok(self.solve_plan(plan, prep, symmetry, options))
    }

    /// Solve an independent batch on demand, in input order. Each pull returns
    /// `(start, result)` for up to `chunk_size` scenarios. Local index `k` belongs to
    /// scenario `start + k`. Dropping the iterator skips all remaining solves.
    ///
    /// The iterator owns the input profiles but keeps no previous results. Failures
    /// belong to individual scenarios, just as in [`Self::solve_batch`].
    ///
    /// # Errors
    /// Rejects a zero chunk size and all errors of [`Self::solve_batch`] before iteration.
    ///
    /// ```
    /// use gridflow::{Batch, Grid, Options};
    /// let grid = Grid::from_json(gridflow::examples::FEEDER)?;
    /// let mut chunks = grid.solve_batch_chunks(Batch::new(65), &Options::default(), 32)?;
    /// assert_eq!(chunks.by_ref().map(|(start, part)| (start, part.len())).collect::<Vec<_>>(),
    ///            [(0, 32), (32, 32), (64, 1)]);
    /// # Ok::<(), gridflow::Error>(())
    /// ```
    pub fn solve_batch_chunks(
        &self,
        batch: impl Into<Arc<Batch>>,
        options: &Options,
        chunk_size: usize,
    ) -> Result<BatchChunks, Error> {
        check_chunk_size(chunk_size)?;
        let batch = batch.into();
        let (prep, symmetry, profiles) = self.resolve_batch(&batch, options)?;
        Ok(BatchChunks {
            grid: self.clone(),
            batch,
            profiles: Arc::new(profiles),
            engine: Engine::PowerFlow(prep),
            options: *options,
            symmetry,
            start: 0,
            size: chunk_size,
        })
    }

    /// Check the entire input before any partitioning or synthetic elements.
    pub(crate) fn resolve_batch(
        &self,
        batch: &Batch,
        options: &Options,
    ) -> Result<(Arc<Prepared>, Symmetry, Profiles), Error> {
        options.check()?;
        Limits::check("scenarios", Limits::default().scenarios, batch.len())?;
        let symmetry = options.symmetry.resolve(&self.inner.model);
        let prep = self.prepared(symmetry)?;
        let profiles = Profiles::resolve(&prep, &self.inner.model, batch)?;
        Ok((prep, symmetry, profiles))
    }

    /// Solve every scenario of a checked plan.
    pub(crate) fn solve_plan(
        &self,
        plan: Plan,
        prep: Arc<Prepared>,
        symmetry: Symmetry,
        options: &Options,
    ) -> BatchSolution {
        self.solve_plan_reading::<()>(plan, prep, symmetry, options, None).0
    }

    /// As [`Grid::solve_plan`], and `read` of every converged scenario's node voltages and
    /// branch loadings (as [`BatchSolution::map_states`]) while its network is built, so a
    /// study of many switching states builds each network once.
    pub(crate) fn solve_plan_reading<R: Send>(
        &self,
        plan: Plan,
        prep: Arc<Prepared>,
        symmetry: Symmetry,
        options: &Options,
        read: Option<&Reader<'_, R>>,
    ) -> (BatchSolution, Vec<Option<R>>) {
        let n = plan.len();
        let mut groups: Vec<Vec<usize>> = vec![Vec::new(); plan.states().len()];
        for k in 0..n {
            if let Some(g) = groups.get_mut(plan.state_of(k) as usize) {
                g.push(k);
            }
        }
        // States with many scenarios one after another, each over all threads; the others in
        // parallel, one thread each. Either way a scenario's blocks do not depend on the
        // thread count.
        let (large, small): (Vec<usize>, Vec<usize>) =
            (0..groups.len()).filter(|&s| !groups[s].is_empty()).partition(|&s| groups[s].len() >= 2 * BLOCK);
        let solve_state = |s: usize, options: &Options| -> Vec<(usize, Solved, Option<R>)> {
            let scenarios = &groups[s];
            match self.net(symmetry, &plan, u32::try_from(s).unwrap_or(u32::MAX)) {
                Ok(net) => {
                    let solved = Self::solve_group(&net, &plan, scenarios, symmetry, options);
                    let mut rows = Rows::default();
                    scenarios
                        .iter()
                        .copied()
                        .zip(solved)
                        .map(|(k, x)| {
                            let r = read.zip(x.result.as_ref().ok()).map(|(read, c)| {
                                let prep = x.kept.as_deref().unwrap_or(&net.prep);
                                let fixed = if plan.changes_sources() {
                                    plan.fixed(k)
                                } else {
                                    net.base.fixed.clone()
                                };
                                rows.fill(&prep.network, &net.model, &fixed, &c.v, true);
                                read(&rows.voltage, &rows.loading, &prep.network.rows)
                            });
                            (k, x, r)
                        })
                        .collect()
                }
                Err(e) => scenarios.iter().map(|&k| (k, Solved::failed(e.clone()), None)).collect(),
            }
        };
        let mut solved: Vec<Option<Solved>> = (0..n).map(|_| None).collect();
        let mut reads: Vec<Option<R>> = (0..n).map(|_| None).collect();
        for &s in &large {
            for (k, x, r) in solve_state(s, options) {
                (solved[k], reads[k]) = (Some(x), r);
            }
        }
        let one = Options { threads: Some(1), ..*options };
        for (k, x, r) in par_items(small.len(), options.threads, |i| solve_state(small[i], &one)) {
            (solved[k], reads[k]) = (Some(x), r);
        }

        let mut out = BatchSolution {
            grid: self.clone(),
            prep,
            nets: Vec::new(),
            net_of: Vec::new(),
            regulators: Vec::new(),
            plan,
            symmetry,
            tolerance: options.tolerance,
            threads: options.threads,
            results: Vec::with_capacity(n),
            estimated: Vec::new(),
            taps: crate::TapTable::default(),
            estimator: None,
            flows: OnceLock::new(),
        };
        let with_regulators = !self.inner.model.regulators.is_empty();
        let mut index: HashMap<NetKey, u32> = HashMap::new();
        let mut net_of = vec![0u32; n];
        for (k, x) in solved.into_iter().enumerate() {
            let x = x.unwrap_or_else(|| {
                Solved::failed(Error::Unsupported { what: "a worker thread stopped".into() })
            });
            let state = out.plan.state_of(k);
            if state != 0 || !x.taps.is_empty() {
                let key = NetKey { state, taps: x.taps };
                let next = u32::try_from(out.nets.len() + 1).unwrap_or(u32::MAX);
                net_of[k] = *index.entry(key.clone()).or_insert_with(|| {
                    out.nets.push((key, if state == 0 { x.kept } else { None }));
                    next
                });
            }
            out.results.push(x.result);
            if with_regulators {
                out.regulators.push(x.regulators);
            }
        }
        if !out.nets.is_empty() {
            out.net_of = net_of;
        }
        (out, reads)
    }

    /// Solve `scenarios` of `plan` on `net`, with taps regulated or held as the options say.
    fn solve_group(
        net: &Net<'_>,
        plan: &Plan,
        scenarios: &[usize],
        symmetry: Symmetry,
        options: &Options,
    ) -> Vec<Solved> {
        let results = solve_subset(&net.prep, &net.base, plan, scenarios, options);
        let model = &*net.model;
        match regulate::Search::new(model, options.taps) {
            Some(search) => Self::regulate_group(net, plan, scenarios, results, &search, symmetry, options),
            None => results
                .into_iter()
                .zip(scenarios)
                .map(|(result, &k)| {
                    let regulators = match &result {
                        Ok(c) if !model.regulators.is_empty() => {
                            let fixed =
                                if plan.changes_sources() { plan.fixed(k) } else { net.base.fixed.clone() };
                            regulate::Search::held(model, &net.prep.network, &fixed, &c.v)
                        }
                        _ => RegulatorTable::default(),
                    };
                    Solved { result, regulators, taps: Vec::new(), kept: None }
                })
                .collect(),
        }
    }

    /// Regulate the taps of `scenarios`, solved on `net` at the grid's positions: each round
    /// solves the scenarios still moving, grouped by positions, on the network of those
    /// positions.
    #[allow(clippy::too_many_arguments)]
    fn regulate_group(
        net: &Net<'_>,
        plan: &Plan,
        scenarios: &[usize],
        mut results: Vec<Result<solve::Converged, Error>>,
        search: &regulate::Search,
        symmetry: Symmetry,
        options: &Options,
    ) -> Vec<Solved> {
        let model = &*net.model;
        let n = scenarios.len();
        let fixed = |k: usize| if plan.changes_sources() { plan.fixed(k) } else { net.base.fixed.clone() };
        let mut states: Vec<regulate::State> = (0..n).map(|_| search.start()).collect();
        let mut regulators = vec![RegulatorTable::default(); n];
        let mut taps = vec![Vec::new(); n];
        let mut kept: Vec<Option<Arc<Prepared>>> = vec![None; n];
        let mut round: HashMap<Vec<i32>, (Arc<Prepared>, Case)> = HashMap::new();
        if let Some(first) = states.first() {
            round
                .insert(regulate::Search::key(first), (Arc::clone(&net.prep), net.base.clone().into_owned()));
        }
        let mut pending: Vec<usize> = (0..n).filter(|&i| results[i].is_ok()).collect();
        while !pending.is_empty() {
            let mut moving = Vec::new();
            for i in pending {
                let state = &mut states[i];
                let key = regulate::Search::key(state);
                let (Some((prep, _)), Ok(converged)) = (round.get(&key), &results[i]) else { continue };
                let u = search.measure(&prep.network, &fixed(scenarios[i]), &converged.v);
                state.remember(converged);
                match search.advance(state, &u) {
                    Err(e) => results[i] = Err(e),
                    Ok(regulate::Next::Done) => {
                        regulators[i] = regulate::Search::table(model, Some(search), Some(state), &u);
                        if !search.at_start(state) {
                            taps[i] = search.positions(state).collect();
                            kept[i] = Some(Arc::clone(prep));
                        }
                        state.forget();
                    }
                    Ok(regulate::Next::Solve) => moving.push(i),
                }
            }
            // The next round: networks of the new positions, solves grouped by positions.
            let mut groups: HashMap<Vec<i32>, Vec<usize>> = HashMap::new();
            let mut next_round: HashMap<Vec<i32>, (Arc<Prepared>, Case)> = HashMap::new();
            for &i in &moving {
                let key = regulate::Search::key(&states[i]);
                if !next_round.contains_key(&key) {
                    match Self::tapped(net, symmetry, search.positions(&states[i])) {
                        Ok(t) => {
                            next_round.insert(key.clone(), (t.prep, t.base.into_owned()));
                        }
                        Err(e) => {
                            results[i] = Err(e);
                            continue;
                        }
                    }
                }
                if let Some(c) = states[i].recall() {
                    results[i] = Ok(c.clone());
                } else {
                    groups.entry(key).or_default().push(i);
                }
            }
            let mut keys: Vec<&Vec<i32>> = groups.keys().collect();
            keys.sort_unstable();
            for key in keys {
                let (Some((prep, base)), Some(members)) = (next_round.get(key), groups.get(key)) else {
                    continue;
                };
                let ks: Vec<usize> = members.iter().map(|&i| scenarios[i]).collect();
                for (&i, r) in members.iter().zip(solve_subset(prep, base, plan, &ks, options)) {
                    results[i] = r;
                }
            }
            round = next_round;
            pending = moving.into_iter().filter(|&i| results[i].is_ok()).collect();
        }
        results
            .into_iter()
            .zip(regulators)
            .zip(taps.into_iter().zip(kept))
            .map(|((result, regulators), (taps, kept))| Solved { result, regulators, taps, kept })
            .collect()
    }

    /// Estimate the state of every scenario of a batch: measurement profiles change the
    /// measured values (NaN: a reading missing in that scenario, which drops out of its fit),
    /// load and generator profiles the pseudo-measurements. The estimator is built once; a
    /// scenario that fails does not fail the batch (a scenario left without any voltage
    /// reading fails alone as not observable). Normalized residuals are left to
    /// [`Grid::estimate`]; [`BatchSolution::objective`] flags scenarios with bad data. The
    /// same as [`Grid::estimate_batch_with`] with default [`Estimation`] settings.
    ///
    /// # Errors
    /// [`Error::Invalid`] for profiles that refer to unknown elements or measurements or have
    /// invalid values; [`Error::Unsupported`] for source, branch and line profiles (the source
    /// voltage is estimated; the estimator is built for the grid's own network); the errors of
    /// [`Grid::estimate`] that concern the network itself.
    pub fn estimate_batch(
        &self,
        batch: impl Into<Arc<Batch>>,
        options: &Options,
    ) -> Result<BatchSolution, Error> {
        self.estimate_batch_with(batch, &Estimation::default(), options)
    }

    /// [`Grid::estimate_batch`] with `settings`: held-out measurements are reported per
    /// scenario ([`BatchSolution::held_out`]) and never fitted. Taps are estimated once from
    /// every step, shared by all ([`BatchSolution::estimated_taps`]), and every step is
    /// estimated at their positions.
    ///
    /// # Errors
    /// As [`Grid::estimate_batch`]; [`Error::Invalid`] for held-out ids that are no
    /// measurement, and with taps, naming every step that cannot be estimated with its cause
    /// (no tap table from a subset of the steps); [`Error::NotConverged`] when the taps do
    /// not settle within the iteration limit.
    pub fn estimate_batch_with(
        &self,
        batch: impl Into<Arc<Batch>>,
        settings: &Estimation,
        options: &Options,
    ) -> Result<BatchSolution, Error> {
        let batch = batch.into();
        let (est, held, symmetry, profiles) = self.resolve_estimate(&batch, settings, options)?;
        let plan = Plan::resolved(&est.prep, self.model(), Arc::clone(&batch), Arc::new(profiles));
        if settings.taps == TapSelection::None {
            return Ok(self.estimate_plan(plan, &est, &held, symmetry, options));
        }
        let taps = self.series_taps(&est, &plan, &held, options)?;
        let grid = self.at_taps(&taps)?;
        let mut result =
            grid.estimate_batch_with(batch, &settings.clone().taps(TapSelection::None), options)?;
        result.taps = taps;
        Ok(result)
    }

    /// The taps shared by every step of `plan`, by projected Gauss–Newton on the taps alone
    /// (each step's state eliminated, see `estimate::series`): the step solves
    /// `(Σₛ Hₛ + P⁻¹)·Δ = −(Σₛ gₛ + P⁻¹(p − p₀))` over the taps not held at an end of their
    /// range by the gradient, then projects onto the range (Bertsekas 1982, *SIAM J. Control
    /// Optim.* 20(2), §2). The standard deviations are those of `(Σₛ Hₛ + P⁻¹)⁻¹`.
    fn series_taps(
        &self,
        est: &Estimator,
        plan: &Plan,
        held: &[bool],
        options: &Options,
    ) -> Result<crate::TapTable, Error> {
        /// Converged when no tap moves by more than this (positions).
        const STEP: f64 = 1e-5;
        let model = self.model();
        let taps = est.taps();
        let k = taps.len();
        let given: Vec<f64> = taps.iter().map(|t| t.given).collect();
        let weight: Vec<f64> = taps.iter().map(|t| 1.0 / (t.prior * t.prior)).collect();
        let mut p = given.clone();
        // Each step's state, to start its next estimate from: the taps move little between
        // iterations. As much memory as the per-step results.
        let mut states: Vec<Vec<f64>> = vec![Vec::new(); plan.len()];
        for _ in 0..options.limit(SolveMethod::Wls) {
            let parts = par_blocks(plan.len(), options.threads, |range| {
                let cases = plan.cases(&est.prep, range.clone());
                let mut sum = (vec![0.0; k], vec![0.0; k * k]);
                let mut failed = Vec::new();
                let mut next = Vec::with_capacity(range.len());
                for (step, case) in range.zip(&cases) {
                    let mut values =
                        est.values(model, case, options.pseudo_sigma, &|i| plan.measured(step, i), held);
                    let from = Some(states[step].as_slice()).filter(|x| !x.is_empty());
                    match est.tap_information(model, case, &mut values, &p, options, from) {
                        Ok((g, h, x)) => {
                            sum.0.iter_mut().zip(&g).for_each(|(a, b)| *a += b);
                            sum.1.iter_mut().zip(&h).for_each(|(a, b)| *a += b);
                            next.push((step, x));
                        }
                        Err(e) => failed.push((step, e)),
                    }
                }
                vec![(sum, failed, next)]
            });
            let (mut gradient, mut info) = (vec![0.0; k], vec![0.0; k * k]);
            let mut failed = Vec::new();
            for ((g, h), f, next) in parts {
                gradient.iter_mut().zip(&g).for_each(|(a, b)| *a += b);
                info.iter_mut().zip(&h).for_each(|(a, b)| *a += b);
                failed.extend(f);
                for (step, x) in next {
                    states[step] = x;
                }
            }
            if !failed.is_empty() {
                return Err(failing_steps(failed));
            }
            for t in 0..k {
                info[t * k + t] += weight[t];
            }
            for t in 0..k {
                gradient[t] += weight[t] * (p[t] - given[t]);
            }
            // Taps at an end of their range that the gradient pushes further stay there.
            let free: Vec<usize> = (0..k)
                .filter(|&t| {
                    let (low, high) = (taps[t].low, taps[t].high);
                    !((p[t] <= low && gradient[t] > 0.0) || (p[t] >= high && gradient[t] < 0.0))
                })
                .collect();
            let n = free.len();
            let info_ref = &info;
            let reduced: Vec<f64> =
                free.iter().flat_map(|&a| free.iter().map(move |&b| info_ref[a * k + b])).collect();
            let mut step: Vec<f64> = free.iter().map(|&a| -gradient[a]).collect();
            let factor = crate::estimate::cholesky(reduced, n).ok_or_else(|| Error::NotObservable {
                message: "the series does not determine the taps' information matrix".into(),
            })?;
            crate::estimate::cholesky_solve(&factor, n, &mut step);
            let mut largest = 0.0f64;
            for (&t, d) in free.iter().zip(step) {
                let next = (p[t] + d).clamp(taps[t].low, taps[t].high);
                largest = largest.max((next - p[t]).abs());
                p[t] = next;
            }
            if largest <= STEP {
                let covariance = crate::estimate::inverse(info, k).ok_or_else(|| Error::NotObservable {
                    message: "the series does not determine the taps' information matrix".into(),
                })?;
                let sigma: Vec<f64> = (0..k).map(|t| covariance[t * k + t].max(0.0).sqrt()).collect();
                return Ok(crate::TapTable::of(taps, &p, &sigma));
            }
        }
        Err(Error::NotConverged(Box::new(crate::error::NotConverged {
            tolerance: STEP,
            attempts: vec![crate::error::Attempt {
                method: SolveMethod::Wls,
                reason: crate::error::StopReason::IterationLimit,
                iterations: options.limit(SolveMethod::Wls),
                residual: f64::NAN,
                worst: None,
                controls: Vec::new(),
                mismatch: None,
                at_limit: Vec::new(),
            }],
        })))
    }

    /// Validate all measurement and schedule profiles now, then estimate independent
    /// scenarios on demand. Each pull yields the first global index and up to
    /// `chunk_size` results. Inputs and estimator preparation stay shared across pulls.
    /// Drop each result after reading it to bound the number of retained estimates.
    ///
    /// # Errors
    /// Rejects zero chunk size and all input errors of [`Self::estimate_batch`].
    /// Individual failures stay in their original position within the chunk.
    pub fn estimate_batch_chunks(
        &self,
        batch: impl Into<Arc<Batch>>,
        options: &Options,
        chunk_size: usize,
    ) -> Result<BatchChunks, Error> {
        self.estimate_batch_chunks_with(batch, &Estimation::default(), options, chunk_size)
    }

    /// [`Grid::estimate_batch_chunks`] with `settings`, as [`Grid::estimate_batch_with`].
    ///
    /// # Errors
    /// As [`Grid::estimate_batch_chunks`] and [`Grid::estimate_batch_with`].
    pub fn estimate_batch_chunks_with(
        &self,
        batch: impl Into<Arc<Batch>>,
        settings: &Estimation,
        options: &Options,
        chunk_size: usize,
    ) -> Result<BatchChunks, Error> {
        check_chunk_size(chunk_size)?;
        if settings.taps != TapSelection::None {
            return Err(Error::Unsupported {
                what: "taps in chunks: a chunk does not hold the series; estimate the taps with estimate_batch_with, then stream Grid::at_taps".into(),
            });
        }
        let batch = batch.into();
        let (est, held, symmetry, profiles) = self.resolve_estimate(&batch, settings, options)?;
        Ok(BatchChunks {
            grid: self.clone(),
            batch,
            profiles: Arc::new(profiles),
            engine: Engine::Estimate(est, held),
            options: *options,
            symmetry,
            start: 0,
            size: chunk_size,
        })
    }

    #[allow(clippy::type_complexity)]
    fn resolve_estimate(
        &self,
        batch: &Batch,
        settings: &Estimation,
        options: &Options,
    ) -> Result<(Arc<Estimator>, Arc<[bool]>, Symmetry, Profiles), Error> {
        options.check()?;
        let held: Arc<[bool]> = settings.held_out_mask(self.model())?.into();
        Limits::check("scenarios", Limits::default().scenarios, batch.len())?;
        if batch.generators().iter().any(|p| p.sn_va.is_some() || p.q_max_var.is_some()) {
            return Err(Error::Unsupported {
                what: "sn_va or q_max_var profiles in an estimate: generator controls are inactive".into(),
            });
        }
        if !batch.sources().is_empty() {
            return Err(Error::Unsupported {
                what: "source profiles in an estimate: the source voltage is estimated from the measurements"
                    .into(),
            });
        }
        if !batch.branches().is_empty() {
            return Err(Error::Unsupported {
                what: "branch profiles in an estimate: the estimator is built for the grid's topology".into(),
            });
        }
        if !batch.lines().is_empty() {
            return Err(Error::Unsupported {
                what: "line profiles in an estimate: the estimator is built for the grid's lines".into(),
            });
        }
        let symmetry = self.estimation_symmetry(options.symmetry);
        let est = match settings.taps.ids() {
            Some([]) => self.estimator(symmetry)?,
            ids => Arc::new(Estimator::with_taps(
                self.model(),
                &self.inner.topology,
                Grid::estimation_mode(symmetry),
                ids,
            )?),
        };
        let profiles = Profiles::resolve(&est.prep, self.model(), batch)?;
        Ok((est, held, symmetry, profiles))
    }

    fn estimate_plan(
        &self,
        plan: Plan,
        est: &Arc<Estimator>,
        held: &Arc<[bool]>,
        symmetry: Symmetry,
        options: &Options,
    ) -> BatchSolution {
        let model = self.model();
        let parts = par_blocks(plan.len(), options.threads, |range| {
            let cases = plan.cases(&est.prep, range.clone());
            range
                .zip(&cases)
                .map(|(k, case)| {
                    let values =
                        est.values(model, case, options.pseudo_sigma, &|i| plan.measured(k, i), held);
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
                    estimated.push(Some((out.case, out.objective, HeldOutErrors::of(&out.table))));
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
        BatchSolution {
            grid: self.clone(),
            prep: Arc::clone(&est.prep),
            nets: Vec::new(),
            net_of: Vec::new(),
            regulators: Vec::new(),
            plan,
            symmetry,
            tolerance: options.tolerance,
            threads: options.threads,
            results,
            estimated,
            taps: crate::TapTable::default(),
            estimator: Some((Arc::clone(est), Arc::clone(held), *options)),
            flows: OnceLock::new(),
        }
    }
}

/// The refusal of a series tap estimate with failing steps: one problem per step, its rule
/// the step's error kind.
fn failing_steps(mut failed: Vec<(usize, Error)>) -> Error {
    failed.sort_by_key(|f| f.0);
    Error::Invalid(
        failed
            .into_iter()
            .map(|(step, e)| {
                crate::error::Problem::new(
                    ElementKind::Scenario,
                    Some(step as crate::Id),
                    None,
                    e.kind(),
                    format!("step {step} cannot be estimated: {e}"),
                    "taps are estimated from every step: drop or repair this step",
                )
            })
            .collect(),
    )
}

/// Node voltages (V, in the rows of [`BatchSolution::nodes`]) and branch loadings (in the
/// rows of [`BatchFlows`]) of one state, buffers reused between states.
#[derive(Default)]
struct Rows {
    voltage: Vec<Complex64>,
    loading: Vec<f64>,
}

impl Rows {
    fn fill(
        &mut self,
        network: &network::Network,
        model: &Model,
        fixed: &[Complex64],
        v: &[Complex64],
        with_loading: bool,
    ) {
        self.voltage.clear();
        self.voltage.extend(
            network.rows.iter().map(|row| solve::pin_voltage(row.pin, v, fixed) * row.base * row.rotation),
        );
        self.loading.clear();
        if with_loading {
            results::loadings(network, model, fixed, v, &mut self.loading);
        }
    }
}

/// The results of a batch: per scenario a converged state or the error that says why.
pub struct BatchSolution {
    grid: Grid,
    /// The grid's network.
    prep: Arc<Prepared>,
    /// Networks other than the grid's: a state or other tap positions, with the network kept for
    /// the grid as given at other positions (those of states are rebuilt).
    nets: Vec<(NetKey, Option<Arc<Prepared>>)>,
    /// Per scenario: 0 for the grid's network, `i` for `nets[i − 1]` (empty: all the grid's).
    net_of: Vec<u32>,
    /// Per scenario: its regulators (empty without regulators).
    regulators: Vec<RegulatorTable>,
    plan: Plan,
    symmetry: Symmetry,
    tolerance: f64,
    threads: Option<usize>,
    results: Vec<Result<solve::Converged, Error>>,
    /// Per scenario of an estimate: the estimated case, the objective and the held-out errors.
    estimated: Vec<Option<(Case, f64, HeldOutErrors)>>,
    /// Of an estimate with taps: the taps shared by every scenario.
    taps: crate::TapTable,
    /// Of an estimate: what re-estimates one scenario in full ([`Self::estimate`]).
    estimator: Option<(Arc<Estimator>, Arc<[bool]>, Options)>,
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

    /// The full solution of scenario `k`, on its own topology.
    ///
    /// # Errors
    /// The scenario's own error when it failed; [`Error::Unsupported`] for `k` out of range.
    pub fn solution(&self, k: usize) -> Result<Solution, Error> {
        let Some(result) = self.results.get(k) else {
            return Err(Error::Unsupported { what: format!("scenario {k} of {}", self.results.len()) });
        };
        let converged = result.clone()?;
        let net = self.network(self.net_index(k))?;
        let case = self.case(k).unwrap_or_else(|| self.plan.cases_of(&net.prep, &net.base, &[k]).remove(0));
        let regulators = self.regulators.get(k).cloned().unwrap_or_default();
        Ok(Grid::solution_on(
            &net.model,
            &net.topology,
            &net.prep,
            &case,
            self.symmetry,
            self.tolerance,
            converged,
            regulators,
            &[],
        ))
    }

    fn net_index(&self, k: usize) -> u32 {
        self.net_of.get(k).copied().unwrap_or(0)
    }

    /// Network `i`: 0 the grid's, else `nets[i − 1]`, rebuilt unless kept.
    fn network(&self, i: u32) -> Result<Net<'_>, Error> {
        let grid = &self.grid.inner;
        let borrowed = |prep: &Arc<Prepared>| Net {
            model: Cow::Borrowed(&grid.model),
            topology: Cow::Borrowed(&grid.topology),
            prep: Arc::clone(prep),
            base: Cow::Borrowed(self.plan.base()),
        };
        let Some((key, kept)) = i.checked_sub(1).and_then(|j| self.nets.get(j as usize)) else {
            return Ok(borrowed(&self.prep));
        };
        if let Some(prep) = kept {
            return Ok(borrowed(prep));
        }
        let net = self.grid.net(self.symmetry, &self.plan, key.state)?;
        if key.taps.is_empty() {
            Ok(net)
        } else {
            Grid::tapped(&net, self.symmetry, key.taps.iter().copied())
        }
    }

    /// `f` of each network and its scenarios (at most [`BLOCK`] at a time), on the batch's
    /// threads; per scenario in order, `None` where its network could not be built.
    /// With `rows_only`, `f` needs the rows of the voltages alone, which line parameters leave
    /// as they are.
    fn per_network<T: Send>(
        &self,
        rows_only: bool,
        f: impl Fn(&Net<'_>, &[usize]) -> Vec<T> + Sync,
    ) -> Vec<Option<T>> {
        let n = self.results.len();
        let mut by_net: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        let given = |i: u32| {
            let key = i.checked_sub(1).and_then(|j| self.nets.get(j as usize)).map(|(key, _)| key);
            key.filter(|key| key.taps.is_empty())
                .and_then(|key| self.plan.states().get(key.state as usize))
                .is_some_and(|s| s.switching.is_empty())
        };
        for k in 0..n {
            let i = self.net_index(k);
            by_net.entry(if rows_only && given(i) { 0 } else { i }).or_default().push(k);
        }
        let items: Vec<(u32, &[usize])> =
            by_net.iter().flat_map(|(&i, ks)| ks.chunks(BLOCK).map(move |c| (i, c))).collect();
        let parts = par_items(items.len(), self.threads, |j| {
            let Some(&(i, ks)) = items.get(j) else { return Vec::new() };
            match self.network(i) {
                Ok(net) => ks.iter().copied().zip(f(&net, ks).into_iter().map(Some)).collect(),
                Err(_) => ks.iter().map(|&k| (k, None)).collect(),
            }
        });
        let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
        for (k, t) in parts {
            if let Some(slot) = out.get_mut(k) {
                *slot = t;
            }
        }
        out
    }

    /// The fixed pin voltages of scenario `k` on `net`.
    fn fixed(&self, net: &Net<'_>, k: usize) -> Vec<Complex64> {
        match self.estimated.get(k).and_then(|e| e.as_ref()) {
            Some((case, ..)) => case.fixed.clone(),
            None if self.plan.changes_sources() => self.plan.fixed(k),
            None => net.base.fixed.clone(),
        }
    }

    /// The cases of `ks` on `net`: an estimate's own, else the plan's.
    fn cases(&self, net: &Net<'_>, ks: &[usize]) -> Vec<Case> {
        let mut cases = self.plan.cases_of(&net.prep, &net.base, ks);
        for (&k, case) in ks.iter().zip(cases.iter_mut()) {
            if let Some(own) = self.case(k) {
                *case = own;
            }
        }
        cases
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
    /// [`crate::Estimate::objective`]); `None` for a power flow or a failed scenario.
    #[must_use]
    pub fn objective(&self, k: usize) -> Option<f64> {
        self.estimated.get(k).and_then(|e| e.as_ref()).map(|e| e.1)
    }

    /// Scenario `k` of [`Grid::estimate_batch`] as the full estimate of that step alone: its
    /// measurement table (a reading missing in the step has measured value NaN), degrees of
    /// freedom, bad-data test and covariance. Estimated again on each call, at the cost of one
    /// [`Grid::estimate`]; the batch keeps no per-step tables.
    ///
    /// # Errors
    /// The scenario's own error when it failed; [`Error::Unsupported`] for `k` out of range or
    /// a power flow.
    pub fn estimate(&self, k: usize) -> Result<crate::Estimate, Error> {
        let Some((est, held, options)) = &self.estimator else {
            return Err(Error::Unsupported { what: "the estimate of a power flow scenario".into() });
        };
        let Some(result) = self.results.get(k) else {
            return Err(Error::Unsupported { what: format!("scenario {k} of {}", self.results.len()) });
        };
        result.clone()?;
        let model = self.grid.model();
        let case = self.plan.cases(&est.prep, k..k + 1).swap_remove(0);
        let values = est.values(model, &case, options.pseudo_sigma, &|i| self.plan.measured(k, i), held);
        self.grid.estimate_case(model, est, self.symmetry, options, &case, values)
    }

    /// The taps estimated once from every scenario of [`Grid::estimate_batch_with`] asked for
    /// taps; the scenarios are estimated at their positions ([`Self::grid`] has them set).
    /// Empty otherwise.
    #[must_use]
    pub fn estimated_taps(&self) -> &crate::TapTable {
        &self.taps
    }

    /// The errors at the held-out voltage readings of scenario `k` of
    /// [`Grid::estimate_batch_with`], in volts (see [`crate::HeldOutErrors`]); `None` for a
    /// power flow or a failed scenario.
    #[must_use]
    pub fn held_out(&self, k: usize) -> Option<HeldOutErrors> {
        self.estimated.get(k).and_then(|e| e.as_ref()).map(|e| e.2)
    }

    fn branch_keys(&self) -> (Vec<crate::Id>, Vec<ElementKind>) {
        let model = &self.grid.inner.model;
        model
            .lines
            .iter()
            .map(|l| (l.id, ElementKind::Line))
            .chain(model.links.iter().map(|l| (l.id, ElementKind::Link)))
            .chain(model.transformers.iter().map(|t| (t.id, ElementKind::Transformer)))
            .unzip()
    }

    /// Read only branch loading fractions on each scenario's network. Avoids building
    /// the complete [`Self::flows`] tables. Keep the returned table for repeated reads.
    /// A link, unrated line or failed scenario has NaN loading. Check [`Self::ok`] first.
    #[must_use]
    pub fn loadings(&self) -> BatchLoadings {
        if let Some(f) = self.flows.get() {
            return BatchLoadings {
                id: f.branch_id.clone(),
                kind: f.branch_kind.clone(),
                loading: f.loading.clone(),
            };
        }
        let (id, kind) = self.branch_keys();
        let rows = id.len();
        let mut loading = Vec::with_capacity(rows * self.len());
        // Even a rating-only update needs its own model, though the voltage layout is unchanged.
        let parts = self.per_network(false, |net, ks| {
            ks.iter()
                .map(|&k| {
                    let mut row = Vec::with_capacity(rows);
                    if let Ok(c) = &self.results[k] {
                        results::loadings(&net.prep.network, &net.model, &self.fixed(net, k), &c.v, &mut row);
                    }
                    row
                })
                .collect()
        });
        for part in parts {
            match part {
                Some(row) if row.len() == rows => loading.extend(row),
                _ => loading.extend(std::iter::repeat_n(f64::NAN, rows)),
            }
        }
        BatchLoadings { id, kind, loading }
    }

    /// Branch flows, appliance powers and losses of every scenario, each on its own
    /// topology, computed on first use on the batch's threads and kept.
    pub fn flows(&self) -> &BatchFlows {
        self.flows.get_or_init(|| {
            let net = &self.prep.network;
            let (branch_id, branch_kind) = self.branch_keys();
            let mut all = BatchFlows { branch_id, branch_kind, ..BatchFlows::default() };
            all.appliance_id = net.appliances.iter().map(|a| a.id).collect();
            all.appliance_kind = net.appliances.iter().map(|a| a.kind).collect();
            // Per converged scenario its rows (the row keys are `all`'s).
            let rows = self.per_network(false, |net, ks| {
                let cases = self.cases(net, ks);
                ks.iter()
                    .zip(&cases)
                    .map(|(&k, case)| {
                        let c = self.results[k].as_ref().ok()?;
                        let tables =
                            results::tables(&net.prep.network, &net.model, &net.topology, case, &c.v);
                        let mut part = BatchFlows::default();
                        part.push(Some(&tables));
                        Some(part)
                    })
                    .collect()
            });
            for part in rows {
                match part.flatten() {
                    Some(part) => all.append(part),
                    None => all.push(None),
                }
            }
            all
        })
    }

    /// `f` of every converged scenario's node voltages (V, in the rows of
    /// [`BatchSolution::nodes`]) and branch loadings (in the rows of [`BatchFlows`]), each on
    /// its own topology, on the batch's threads; `None` where the scenario failed. No other
    /// table is built.
    pub(crate) fn map_states<T: Send>(
        &self,
        f: impl Fn(&[Complex64], &[f64], &[network::NodeRow]) -> T + Sync,
    ) -> Vec<Option<T>> {
        self.map_rows(true, f)
    }

    /// As [`BatchSolution::map_states`]; loadings empty unless `with_loading`.
    fn map_rows<T: Send>(
        &self,
        with_loading: bool,
        f: impl Fn(&[Complex64], &[f64], &[network::NodeRow]) -> T + Sync,
    ) -> Vec<Option<T>> {
        self.per_network(!with_loading, |net, ks| {
            let mut rows = Rows::default();
            ks.iter()
                .map(|&k| {
                    let c = self.results[k].as_ref().ok()?;
                    rows.fill(&net.prep.network, &net.model, &self.fixed(net, k), &c.v, with_loading);
                    Some(f(&rows.voltage, &rows.loading, &net.prep.network.rows))
                })
                .collect()
        })
        .into_iter()
        .map(Option::flatten)
        .collect()
    }

    /// The rows of [`BatchSolution::nodes`] without voltages.
    pub(crate) fn layout(&self) -> BatchNodes {
        let net = &self.prep.network;
        BatchNodes {
            node: net.rows.iter().map(|r| r.node).collect(),
            terminal: net.rows.iter().map(|r| r.terminal).collect(),
            base: net.rows.iter().map(|r| r.base).collect(),
            voltage: Vec::new(),
            energized: Vec::new(),
        }
    }

    /// Node voltages of every scenario, each on its own topology, keyed like
    /// [`Solution::nodes`]; NaN for scenarios that failed (see [`BatchSolution::ok`]) and 0 at
    /// de-energized nodes.
    #[must_use]
    pub fn nodes(&self) -> BatchNodes {
        let mut out = self.layout();
        (out.voltage, out.energized) =
            self.node_columns(Complex64::new(f64::NAN, f64::NAN), <[Complex64]>::to_vec);
        out
    }

    /// Phase-to-neutral magnitudes and supply flags without materializing a batch of
    /// phasors or flows. Same references and missing values as [`BatchNodes::u_neutral_pu`].
    /// Check [`Self::ok`] before interpreting an unenergized row.
    #[must_use]
    pub fn voltages(&self) -> BatchVoltages {
        let keys = self.layout();
        let neutral = results::neutral_rows(&keys.node, &keys.terminal);
        let (u_neutral_pu, energized) =
            self.node_columns(f64::NAN, |v| results::neutral_pu(&neutral, &keys.base, v).collect());
        BatchVoltages { node: keys.node, terminal: keys.terminal, u_neutral_pu, energized }
    }

    /// Project while each worker has the phasors of one scenario in its scratch buffer.
    fn node_columns<T: Copy + Send>(
        &self,
        missing: T,
        project: impl Fn(&[Complex64]) -> Vec<T> + Sync,
    ) -> (Vec<T>, Vec<bool>) {
        let rows = self.prep.network.rows.len();
        let mut values = Vec::with_capacity(rows * self.len());
        let mut energized = Vec::with_capacity(values.capacity());
        let parts = self.map_rows(false, |voltage, _, keys| {
            (project(voltage), keys.iter().map(|r| r.energized).collect::<Vec<_>>())
        });
        for part in parts {
            match part {
                Some((v, flags)) if v.len() == rows && flags.len() == rows => {
                    values.extend(v);
                    energized.extend(flags);
                }
                _ => {
                    values.extend(std::iter::repeat_n(missing, rows));
                    energized.extend(std::iter::repeat_n(false, rows));
                }
            }
        }
        (values, energized)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Batch, BranchProfile, Grid, Options};

    #[test]
    fn rating_storage_only_covers_generators_and_supplied_fields() {
        let grid = Grid::from_json(
            r#"{"nodes":[{"id":1,"u_rated_v":400}],
            "sources":[{"id":2,"node":1}],"loads":[{"id":3,"node":1}],
            "generators":[{"id":4,"node":1,"sn_va":6000,
            "control":{"mode":"vde_4105_2026_q_u","q_max_var":1800}}]}"#,
        )
        .unwrap();
        let input = Batch::new(3).generator(
            crate::Profile::new(4).sn_va(vec![4000., f64::NAN, f64::NAN]).q_max_var(vec![
                f64::NAN,
                900.,
                f64::NAN,
            ]),
        );
        let (prep, _, profiles) = grid.resolve_batch(&input, &Options::default()).unwrap();
        let plan = super::Plan::resolved(&prep, grid.model(), input.into(), profiles.into());
        let cases = plan.cases(&prep, 0..3);
        assert_eq!(cases[0].sn_va, [4000.]);
        assert_eq!(cases[1].q_max_var, [900.]);
        assert_eq!(
            cases[0].q_max_var.capacity()
                + cases[1].sn_va.capacity()
                + cases[2].sn_va.capacity()
                + cases[2].q_max_var.capacity(),
            0
        );
    }

    #[test]
    fn loading_projection_leaves_flows_lazy() {
        let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
        for n in [0, 1, 33] {
            let batch = grid.solve_batch(Batch::new(n), &Options::default()).unwrap();
            let table = batch.loadings();
            assert_eq!(table.loading.len(), n * table.rows());
            assert!(batch.flows.get().is_none());
        }
    }

    #[test]
    fn voltage_projection_leaves_flows_lazy() {
        let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
        for n in [0, 1, 33] {
            let batch = grid.solve_batch(Batch::new(n), &Options::default()).unwrap();
            let v = batch.voltages();
            assert_eq!(v.u_neutral_pu.len(), n * v.rows());
            assert_eq!(v.energized.len(), n * v.rows());
            assert!(batch.flows.get().is_none());
        }
    }

    #[test]
    fn estimate_cursor_releases_processed_chunks() {
        use std::sync::Arc;
        let grid = Grid::from_json(include_str!("../examples/measured.json")).unwrap();
        let input = Arc::new(Batch::new(35_040));
        let snapshot = Arc::downgrade(&input);
        let mut chunks = grid.estimate_batch_chunks(input, &Options::default(), 3).unwrap();
        let profiles = Arc::downgrade(&chunks.profiles);
        for k in 0..2 {
            let (start, part) = chunks.next().unwrap();
            assert_eq!(start, k * 3);
            assert_eq!(part.results.len(), 3);
            assert_eq!(part.estimated.len(), 3);
            assert_eq!(chunks.start, start + 3);
            assert_eq!(profiles.strong_count(), 2);
            drop(part);
            assert_eq!(profiles.strong_count(), 1);
        }
        let (_, kept) = chunks.next().unwrap();
        drop(chunks);
        assert!(snapshot.upgrade().is_none());
        assert!(kept.objective(0).is_some());
        drop(kept);
        assert!(profiles.upgrade().is_none());
    }

    #[test]
    fn cursor_keeps_no_result_slots_between_pulls() {
        let grid = Grid::from_json(include_str!("../examples/feeder.json")).unwrap();
        for n in [17_520, 35_040] {
            let mut chunks = grid
                .solve_batch_chunks(Batch::new(n), &Options { threads: Some(1), ..Options::default() }, 512)
                .unwrap();
            assert_eq!(chunks.start, 0);
            let mut seen = 0;
            while let Some((start, part)) = chunks.next() {
                assert_eq!(seen, start);
                assert!(part.results.len() <= 512);
                seen += part.results.len();
                assert_eq!(chunks.start, seen);
                let weak = std::sync::Arc::downgrade(&chunks.profiles);
                drop(part);
                assert_eq!(weak.strong_count(), 1);
            }
            assert_eq!(seen, n);
        }
    }

    /// A batch of a switching state per scenario keeps no network of a switching state: its
    /// results rebuild one when read, and equal those of a batch of one scenario.
    #[test]
    fn switched_networks_are_not_kept() {
        let text = include_str!("../tests/data/oracle/mv_mesh.input.json");
        let grid = Grid::from_pgm_json(text).unwrap_or_else(|e| panic!("{e}"));
        let lines: Vec<i64> = grid.model().lines.iter().take(6).map(|l| l.id).collect();
        let n = lines.len();
        let mut batch = Batch::new(n);
        for (j, &id) in lines.iter().enumerate() {
            batch = batch.branch(BranchProfile::new(id).status((0..n).map(|k| k != j).collect()));
        }
        let solved = grid.solve_batch(batch, &Options::default()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(solved.nets.len(), n, "one network key per switching state");
        assert!(solved.nets.iter().all(|(_, kept)| kept.is_none()), "no switched network is kept");
        let nodes = solved.nodes();
        let rows = nodes.rows();
        for (k, &id) in lines.iter().enumerate() {
            let one = Batch::new(1).branch(BranchProfile::new(id).status(vec![false]));
            let alone = grid.solve_batch(one, &Options::default()).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(nodes.voltage.get(k * rows..(k + 1) * rows), Some(&alone.nodes().voltage[..]));
        }
    }
}
