//! Batches: many scenarios of one grid, solved and read.
//!
//! Scenarios are grouped by the network they are solved on: the grid's, the grid at other tap
//! positions, or a state with other branch statuses or line parameters. A state is the grid's
//! model with these, its topology and its network; it is built when its scenarios are solved or
//! read and dropped after, so a study of thousands of states holds a few networks at a time.

use crate::model::Model;
use crate::network::{self, Mode, Topology};
use crate::regulate::{self, RegulatorTable};
use crate::results::{self, BatchFlows, BatchNodes};
use crate::solve::batch::{BLOCK, Plan, par_blocks, solve_subset};
use crate::solve::{self, Case, Prepared};
use crate::{Batch, ElementKind, Error, Grid, Limits, Options, Solution, SolveMethod, Symmetry};
use num_complex::Complex64;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

/// Reads a state's node voltages (V) and branch loadings; see [`BatchSolution::map_states`].
pub(crate) type Reader<'a, R> = dyn Fn(&[Complex64], &[f64]) -> R + Sync + 'a;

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
        options.check()?;
        Limits::check("scenarios", Limits::default().scenarios, batch.len())?;
        let symmetry = options.symmetry.resolve(&self.inner.model);
        let prep = self.prepared(symmetry)?;
        let plan = Plan::new(&prep, &self.inner.model, batch)?;
        Ok(self.solve_plan(plan, prep, symmetry, options))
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
                                read(&rows.voltage, &rows.loading)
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
    /// measured values, load and generator profiles the pseudo-measurements. The estimator is
    /// built once; a scenario that fails does not fail the batch. Normalized residuals are
    /// left to [`Grid::estimate`]; [`BatchSolution::objective`] flags scenarios with bad data.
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
        let batch = batch.into();
        options.check()?;
        Limits::check("scenarios", Limits::default().scenarios, batch.len())?;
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
        let est = self.estimator(symmetry)?;
        let model = &self.inner.model;
        let plan = Plan::new(&est.prep, model, batch)?;
        let parts = par_blocks(plan.len(), options.threads, |range| {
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
            nets: Vec::new(),
            net_of: Vec::new(),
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
            Some((case, _)) => case.fixed.clone(),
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

    /// Branch flows, appliance powers and losses of every scenario, each on its own
    /// topology, computed on first use on the batch's threads and kept.
    pub fn flows(&self) -> &BatchFlows {
        self.flows.get_or_init(|| {
            let model = &self.grid.inner.model;
            let net = &self.prep.network;
            let mut all = BatchFlows::default();
            for (kind, ids) in [
                (ElementKind::Line, model.lines.iter().map(|l| l.id).collect::<Vec<_>>()),
                (ElementKind::Link, model.links.iter().map(|l| l.id).collect()),
                (ElementKind::Transformer, model.transformers.iter().map(|t| t.id).collect()),
            ] {
                all.branch_kind.extend(std::iter::repeat_n(kind, ids.len()));
                all.branch_id.extend(ids);
            }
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
    pub(crate) fn map_states<T: Send>(&self, f: impl Fn(&[Complex64], &[f64]) -> T + Sync) -> Vec<Option<T>> {
        self.map_rows(true, f)
    }

    /// As [`BatchSolution::map_states`]; loadings empty unless `with_loading`.
    fn map_rows<T: Send>(
        &self,
        with_loading: bool,
        f: impl Fn(&[Complex64], &[f64]) -> T + Sync,
    ) -> Vec<Option<T>> {
        self.per_network(!with_loading, |net, ks| {
            let mut rows = Rows::default();
            ks.iter()
                .map(|&k| {
                    let c = self.results[k].as_ref().ok()?;
                    rows.fill(&net.prep.network, &net.model, &self.fixed(net, k), &c.v, with_loading);
                    Some(f(&rows.voltage, &rows.loading))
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
        }
    }

    /// Node voltages of every scenario, each on its own topology, keyed like
    /// [`Solution::nodes`]; NaN for scenarios that failed (see [`BatchSolution::ok`]) and 0 at
    /// de-energized nodes.
    #[must_use]
    pub fn nodes(&self) -> BatchNodes {
        let mut out = self.layout();
        let rows = out.rows();
        out.voltage.reserve(rows * self.results.len());
        let nan = Complex64::new(f64::NAN, f64::NAN);
        let voltages = self.map_rows(false, |voltage, _| voltage.to_vec());
        for v in voltages {
            match v {
                Some(v) if v.len() == rows => out.voltage.extend(v),
                _ => out.voltage.extend(std::iter::repeat_n(nan, rows)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use crate::{Batch, BranchProfile, Grid, Options};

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
