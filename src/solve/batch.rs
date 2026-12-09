//! Batches: many scenarios of one grid, solved in lockstep.
//!
//! Scenarios change load and generator powers and statuses and source voltages, so the
//! admittance matrix and its factorisation are shared. A batch holds one dense profile per
//! changed element: a value per scenario for each field it changes. Scenarios run in fixed
//! blocks of [`BLOCK`] columns: each fixed-point iteration solves all active columns of a
//! block with one multi-right-hand-side triangular solve, converged columns drop out, and
//! columns that fail are retried with Newton (scenario-batched fixed point: Salazar Duque,
//! Giraldo, Vergara & Nguyen 2024, IJEPES 162, 110275). Blocks are spread over threads; a
//! block's columns never depend on the thread count, so results are bitwise identical for any
//! number of threads.

use super::fixed_point::{Column, State};
use super::{Case, Converged, Method, Options, Prepared, inject, newton_attempt};
use crate::error::{Error, NotConverged, Problem, SolveMethod};
use crate::model::{Control, ElementKind, Id, Load, Model, Terminal};
use crate::network::{IdMap, S_BASE, appliance};
use faer::MatMut;
use num_complex::Complex64 as C;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Scenarios per lockstep block.
pub(crate) const BLOCK: usize = 32;

/// How a load or generator changes over the scenarios of a [`Batch`]. A field left `None`
/// keeps the grid's value in every scenario; a NaN keeps it in that scenario.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Profile {
    /// The load or generator.
    pub id: Id,
    /// Switched on or off: one value per scenario.
    pub status: Option<Vec<bool>>,
    /// Active power (W): one total per scenario, or one value per phase connection per
    /// scenario (scenario-major).
    pub p_w: Option<Vec<f64>>,
    /// Reactive power (var), shaped like `p_w`.
    pub q_var: Option<Vec<f64>>,
}

impl Profile {
    /// A profile of the element `id` that changes nothing yet.
    #[must_use]
    pub fn new(id: Id) -> Profile {
        Profile { id, ..Profile::default() }
    }

    /// Set the status per scenario.
    #[must_use]
    pub fn status(mut self, values: Vec<bool>) -> Profile {
        self.status = Some(values);
        self
    }

    /// Set the active power (W) per scenario: totals, or per phase connection.
    #[must_use]
    pub fn p_w(mut self, values: Vec<f64>) -> Profile {
        self.p_w = Some(values);
        self
    }

    /// Set the reactive power (var) per scenario: totals, or per phase connection.
    #[must_use]
    pub fn q_var(mut self, values: Vec<f64>) -> Profile {
        self.q_var = Some(values);
        self
    }
}

/// How a source changes over the scenarios of a [`Batch`]; `None` and NaN keep the grid's
/// value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SourceProfile {
    /// The source.
    pub id: Id,
    /// Voltage magnitude (per unit): one value per scenario.
    pub u_ref_pu: Option<Vec<f64>>,
    /// Voltage angle of phase a (rad): one value per scenario.
    pub angle_rad: Option<Vec<f64>>,
}

impl SourceProfile {
    /// A profile of the source `id` that changes nothing yet.
    #[must_use]
    pub fn new(id: Id) -> SourceProfile {
        SourceProfile { id, ..SourceProfile::default() }
    }

    /// Set the voltage magnitude (per unit) per scenario.
    #[must_use]
    pub fn u_ref_pu(mut self, values: Vec<f64>) -> SourceProfile {
        self.u_ref_pu = Some(values);
        self
    }

    /// Set the voltage angle (rad) per scenario.
    #[must_use]
    pub fn angle_rad(mut self, values: Vec<f64>) -> SourceProfile {
        self.angle_rad = Some(values);
        self
    }
}

/// How a measurement changes over the scenarios of a [`Batch`] (for
/// [`crate::Grid::estimate_batch`]); a NaN keeps the grid's value in that scenario.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeasurementProfile {
    /// The measurement.
    pub id: Id,
    /// The phase of a phase-resolved sensor (one id over several terminals); `None` for every
    /// measurement with this id.
    pub terminal: Option<Terminal>,
    /// The measured value per scenario: `u_v`, `p_w` or `i_a` by the measurement's kind.
    pub value: Vec<f64>,
    /// The measured reactive power (var) per scenario, for a power measurement with `q_var`.
    pub q_var: Option<Vec<f64>>,
}

impl MeasurementProfile {
    /// A profile of the measurement `id` with one value per scenario.
    #[must_use]
    pub fn new(id: Id, value: Vec<f64>) -> MeasurementProfile {
        MeasurementProfile { id, terminal: None, value, q_var: None }
    }

    /// Only the measurement of this id on `terminal`.
    #[must_use]
    pub fn terminal(mut self, terminal: Terminal) -> MeasurementProfile {
        self.terminal = Some(terminal);
        self
    }

    /// Set the reactive power (var) per scenario.
    #[must_use]
    pub fn q_var(mut self, values: Vec<f64>) -> MeasurementProfile {
        self.q_var = Some(values);
        self
    }
}

/// Scenarios for [`crate::Grid::solve_batch`] and [`crate::Grid::estimate_batch`]: a count and
/// one profile per changed element or measurement.
///
/// ```
/// use gridflow::{Batch, Profile};
/// let batch = Batch::new(3).load(Profile::new(40).p_w(vec![60e3, 90e3, 120e3]));
/// assert_eq!(batch.len(), 3);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Batch {
    scenarios: usize,
    loads: Vec<Profile>,
    generators: Vec<Profile>,
    sources: Vec<SourceProfile>,
    measurements: Vec<MeasurementProfile>,
}

impl Batch {
    /// A batch of `scenarios` scenarios that change nothing yet.
    #[must_use]
    pub fn new(scenarios: usize) -> Batch {
        Batch { scenarios, ..Batch::default() }
    }

    /// Add a load profile.
    #[must_use]
    pub fn load(mut self, profile: Profile) -> Batch {
        self.loads.push(profile);
        self
    }

    /// Add a generator profile.
    #[must_use]
    pub fn generator(mut self, profile: Profile) -> Batch {
        self.generators.push(profile);
        self
    }

    /// Add a source profile.
    #[must_use]
    pub fn source(mut self, profile: SourceProfile) -> Batch {
        self.sources.push(profile);
        self
    }

    /// Add a measurement profile.
    #[must_use]
    pub fn measurement(mut self, profile: MeasurementProfile) -> Batch {
        self.measurements.push(profile);
        self
    }

    /// The number of scenarios.
    #[must_use]
    pub fn len(&self) -> usize {
        self.scenarios
    }

    /// Whether there are no scenarios.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scenarios == 0
    }

    /// The measurement profiles.
    #[must_use]
    pub fn measurements(&self) -> &[MeasurementProfile] {
        &self.measurements
    }

    /// The load profiles.
    #[must_use]
    pub fn loads(&self) -> &[Profile] {
        &self.loads
    }

    /// The generator profiles.
    #[must_use]
    pub fn generators(&self) -> &[Profile] {
        &self.generators
    }

    /// The source profiles.
    #[must_use]
    pub fn sources(&self) -> &[SourceProfile] {
        &self.sources
    }
}

/// A load or generator profile resolved against the network.
struct Slot {
    generator: bool,
    /// Position in the batch's loads or generators.
    profile: usize,
    appliance: usize,
    injections: core::ops::Range<usize>,
    /// The grid's power per phase connection (W, var) and status.
    p: Vec<f64>,
    q: Vec<f64>,
    status: bool,
}

/// A source profile resolved against the network.
struct SourceSlot {
    profile: usize,
    fixed: core::ops::Range<usize>,
    u_ref_pu: f64,
    angle_rad: f64,
}

/// A batch checked and resolved against a prepared network: builds the case of any scenario.
pub(crate) struct Plan {
    batch: Arc<Batch>,
    slots: Vec<Slot>,
    sources: Vec<SourceSlot>,
    /// Measurement index → its profile.
    measured: IdMap<usize, usize>,
    base: Case,
    symmetric: bool,
}

/// The phase connections of a load in the model (its per-phase value count).
fn phase_count(l: &Load, model: &Model, nodes: &IdMap<Id, usize>) -> usize {
    let node_phases: Vec<Terminal> = nodes
        .get(&l.node)
        .and_then(|&i| model.nodes.get(i))
        .map(|n| n.terminals.iter().copied().filter(|t| t.phase_index().is_some()).collect())
        .unwrap_or_default();
    appliance::connections(l, &node_phases).len()
}

impl Plan {
    /// Check every profile (all problems at once, at most 100 listed) and resolve it.
    pub fn new(prep: &Prepared, model: &Model, batch: Arc<Batch>) -> Result<Plan, Error> {
        let net = &prep.network;
        let n = batch.scenarios;
        let mut where_: [IdMap<Id, usize>; 3] = Default::default();
        for (a, app) in net.appliances.iter().enumerate() {
            let k = match app.kind {
                ElementKind::Load => 0,
                ElementKind::Generator => 1,
                ElementKind::Source => 2,
                _ => continue,
            };
            where_[k].insert(app.id, a);
        }
        let nodes: IdMap<Id, usize> = model.nodes.iter().enumerate().map(|(i, x)| (x.id, i)).collect();
        let mut problems = Vec::new();
        let mut slots = Vec::new();
        for (generator, profiles, list) in
            [(false, &batch.loads, &model.loads), (true, &batch.generators, &model.generators)]
        {
            let kind = if generator { ElementKind::Generator } else { ElementKind::Load };
            let by_id: IdMap<Id, usize> = list.iter().enumerate().map(|(i, l)| (l.id, i)).collect();
            let mut seen = std::collections::HashSet::new();
            for (j, profile) in profiles.iter().enumerate() {
                let id = profile.id;
                let problem = |field: &'static str, rule: &'static str, message: String, fix: &str| {
                    Problem::new(kind, Some(id), Some(field), rule, message, fix)
                };
                let (Some(l), Some(&a)) =
                    (by_id.get(&id).and_then(|&i| list.get(i)), where_[usize::from(generator)].get(&id))
                else {
                    problems.push(problem(
                        "id",
                        "unknown_element",
                        format!("there is no {kind} {id}"),
                        &format!("profile only {kind}s of the grid"),
                    ));
                    continue;
                };
                if !seen.insert(id) {
                    problems.push(problem(
                        "id",
                        "duplicate_profile",
                        format!("{kind} {id} has two profiles"),
                        "give one profile per element",
                    ));
                }
                let phases = phase_count(l, model, &nodes);
                let sets_q = matches!(
                    l.control,
                    Some(Control::CosPhi { .. } | Control::CosPhiP { .. } | Control::QU { .. })
                );
                if sets_q && profile.q_var.is_some() {
                    problems.push(problem(
                        "q_var",
                        "q_with_control",
                        format!("{kind} {id} sets its reactive power by its control"),
                        "drop q_var from this profile",
                    ));
                }
                if profile.status.as_ref().is_some_and(|s| s.len() != n) {
                    problems.push(problem(
                        "status",
                        "wrong_length",
                        format!("{} values for {n} scenarios", profile.status.as_ref().map_or(0, Vec::len)),
                        "give one status per scenario",
                    ));
                }
                for (field, values) in [("p_w", &profile.p_w), ("q_var", &profile.q_var)] {
                    let Some(values) = values else { continue };
                    if values.len() != n && values.len() != n * phases {
                        problems.push(problem(
                            field,
                            "wrong_length",
                            format!(
                                "{} for {} and {}",
                                crate::validate::plural(values.len(), "value"),
                                crate::validate::plural(n, "scenario"),
                                crate::validate::plural(phases, "phase connection"),
                            ),
                            "give one total per scenario, or one value per phase connection per scenario",
                        ));
                    } else if values.iter().any(|v| v.is_infinite()) {
                        problems.push(problem(
                            field,
                            "not_finite",
                            "a value is infinite".into(),
                            "give finite values; NaN keeps the grid's value",
                        ));
                    }
                }
                let Some(app) = net.appliances.get(a) else { continue };
                slots.push(Slot {
                    generator,
                    profile: j,
                    appliance: a,
                    injections: app.injections.clone(),
                    p: appliance::split(&l.p, phases),
                    q: appliance::split(&l.q, phases),
                    status: l.status,
                });
            }
        }
        let mut sources = Vec::new();
        let by_id: IdMap<Id, usize> = model.sources.iter().enumerate().map(|(i, s)| (s.id, i)).collect();
        let mut seen = std::collections::HashSet::new();
        for (j, profile) in batch.sources.iter().enumerate() {
            let id = profile.id;
            let problem = |field: &'static str, rule: &'static str, message: String, fix: &str| {
                Problem::new(ElementKind::Source, Some(id), Some(field), rule, message, fix)
            };
            let (Some(src), Some(app)) = (
                by_id.get(&id).and_then(|&i| model.sources.get(i)),
                where_[2].get(&id).and_then(|&a| net.appliances.get(a)),
            ) else {
                problems.push(problem(
                    "id",
                    "unknown_element",
                    format!("there is no source {id}"),
                    "profile only sources of the grid",
                ));
                continue;
            };
            if !seen.insert(id) {
                problems.push(problem(
                    "id",
                    "duplicate_profile",
                    format!("source {id} has two profiles"),
                    "give one profile per element",
                ));
            }
            for (field, values) in [("u_ref_pu", &profile.u_ref_pu), ("angle_rad", &profile.angle_rad)] {
                let Some(values) = values else { continue };
                if values.len() != n {
                    problems.push(problem(
                        field,
                        "wrong_length",
                        format!("{} values for {n} scenarios", values.len()),
                        "give one value per scenario",
                    ));
                }
            }
            if profile.u_ref_pu.as_ref().is_some_and(|v| v.iter().any(|&u| u <= 0.0 || u.is_infinite())) {
                problems.push(problem(
                    "u_ref_pu",
                    "not_positive",
                    "u_ref_pu must be a positive number".into(),
                    "give the voltage in per unit, e.g. 1.0; NaN keeps the grid's value",
                ));
            }
            if profile.angle_rad.as_ref().is_some_and(|v| v.iter().any(|a| a.is_infinite())) {
                problems.push(problem(
                    "angle_rad",
                    "not_finite",
                    "an angle is infinite".into(),
                    "give finite angles; NaN keeps the grid's value",
                ));
            }
            sources.push(SourceSlot {
                profile: j,
                fixed: app.fixed.clone(),
                u_ref_pu: src.u_ref_pu,
                angle_rad: src.angle_rad,
            });
        }
        let mut measured = IdMap::default();
        let mut index: IdMap<Id, Vec<usize>> = IdMap::default();
        for (i, m) in model.measurements.iter().enumerate() {
            index.entry(m.id()).or_default().push(i);
        }
        for (j, profile) in batch.measurements.iter().enumerate() {
            let id = profile.id;
            let problem = |field: &'static str, rule: &'static str, message: String, fix: &str| {
                Problem::new(ElementKind::Measurement, Some(id), Some(field), rule, message, fix)
            };
            let own: Vec<usize> = index
                .get(&id)
                .map(|all| {
                    all.iter()
                        .copied()
                        .filter(|&i| {
                            profile.terminal.is_none()
                                || model.measurements[i].terminal_of() == profile.terminal
                        })
                        .collect()
                })
                .unwrap_or_default();
            let Some(&i) = own.first() else {
                problems.push(problem(
                    "id",
                    "unknown_element",
                    match profile.terminal {
                        Some(t) => format!("there is no measurement {id} on terminal {t}"),
                        None => format!("there is no measurement {id}"),
                    },
                    "profile only measurements of the grid",
                ));
                continue;
            };
            let mut twice = false;
            for &x in &own {
                twice |= measured.insert(x, j).is_some();
            }
            if twice {
                problems.push(problem(
                    "id",
                    "duplicate_profile",
                    format!("measurement {id} has two profiles"),
                    "give one profile per measurement and terminal",
                ));
            }
            let has_q = matches!(
                model.measurements.get(i),
                Some(crate::model::Measurement::Power { q: Some(_), .. })
            );
            if profile.q_var.is_some() && !has_q {
                problems.push(problem(
                    "q_var",
                    "unused",
                    format!("measurement {id} does not measure reactive power"),
                    "give q_var in the grid's measurement, or drop it from the profile",
                ));
            }
            for (field, values) in [("value", Some(&profile.value)), ("q_var", profile.q_var.as_ref())] {
                let Some(values) = values else { continue };
                if values.len() != n {
                    problems.push(problem(
                        field,
                        "wrong_length",
                        format!(
                            "{} for {}",
                            crate::validate::plural(values.len(), "value"),
                            crate::validate::plural(n, "scenario")
                        ),
                        "give one value per scenario",
                    ));
                } else if values.iter().any(|v| v.is_infinite()) {
                    problems.push(problem(
                        field,
                        "not_finite",
                        "a value is infinite".into(),
                        "give finite values; NaN keeps the grid's value",
                    ));
                }
            }
        }
        if problems.len() > 100 {
            problems.truncate(100);
            problems.push(Problem::new(
                ElementKind::Scenario,
                None,
                None,
                "too_many_problems",
                "more problems not listed",
                "fix the ones listed and load again",
            ));
        }
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        Ok(Plan { batch, slots, sources, measured, base: Case::base(net, model), symmetric: net.symmetric })
    }

    /// The number of scenarios.
    pub fn len(&self) -> usize {
        self.batch.scenarios
    }

    /// Whether any scenario changes a source voltage.
    pub fn changes_sources(&self) -> bool {
        !self.sources.is_empty()
    }

    /// The case of scenario `k`.
    pub fn case(&self, prep: &Prepared, k: usize) -> Case {
        self.cases(prep, k..k + 1).pop().unwrap_or_else(|| self.base.clone())
    }

    /// The cases of the scenarios in `range`, filled profile by profile so each profile is
    /// read contiguously.
    pub fn cases(&self, prep: &Prepared, range: core::ops::Range<usize>) -> Vec<Case> {
        let mut cases: Vec<Case> = range.clone().map(|_| self.base.clone()).collect();
        for slot in &self.slots {
            for (k, case) in range.clone().zip(cases.iter_mut()) {
                self.apply_slot(slot, k, case);
            }
        }
        for (k, case) in range.zip(cases.iter_mut()) {
            if !self.slots.is_empty() {
                crate::network::control::apply_p_controls(&prep.network, &mut case.s);
            }
            if self.apply_sources(k, &mut case.fixed) {
                case.update_b(&prep.network);
            }
        }
        cases
    }

    /// The measured value and reactive power of measurement `index` in scenario `k`; NaN
    /// keeps the grid's.
    pub fn measured(&self, k: usize, index: usize) -> (f64, f64) {
        let Some(p) = self.measured.get(&index).and_then(|&j| self.batch.measurements.get(j)) else {
            return (f64::NAN, f64::NAN);
        };
        let q = p.q_var.as_ref().and_then(|q| q.get(k)).copied().unwrap_or(f64::NAN);
        (p.value.get(k).copied().unwrap_or(f64::NAN), q)
    }

    /// Fixed pin voltages of scenario `k`.
    pub fn fixed(&self, k: usize) -> Vec<C> {
        let mut fixed = self.base.fixed.clone();
        self.apply_sources(k, &mut fixed);
        fixed
    }

    fn apply_sources(&self, k: usize, fixed: &mut [C]) -> bool {
        let pick = |values: &Option<Vec<f64>>, grid: f64| {
            values.as_ref().and_then(|v| v.get(k)).copied().filter(|x| !x.is_nan()).unwrap_or(grid)
        };
        let mut changed = false;
        for slot in &self.sources {
            let Some(profile) = self.batch.sources.get(slot.profile) else { continue };
            let values = appliance::source_voltages(
                pick(&profile.u_ref_pu, slot.u_ref_pu),
                pick(&profile.angle_rad, slot.angle_rad),
                self.symmetric,
            );
            for (dst, src) in fixed[slot.fixed.clone()].iter_mut().zip(values) {
                *dst = src;
                changed = true;
            }
        }
        changed
    }

    /// Apply one load or generator profile to the case of scenario `k`.
    fn apply_slot(&self, slot: &Slot, k: usize, case: &mut Case) {
        let n = self.batch.scenarios;
        let list = if slot.generator { &self.batch.generators } else { &self.batch.loads };
        let Some(profile) = list.get(slot.profile) else { return };
        let on = profile.status.as_ref().and_then(|s| s.get(k)).copied().unwrap_or(slot.status);
        if let Some(x) = case.status.get_mut(slot.appliance) {
            *x = on;
        }
        let s = &mut case.s[slot.injections.clone()];
        if !on {
            s.fill(C::new(0.0, 0.0));
            return;
        }
        let phases = slot.p.len();
        // The value per phase connection `j`: a total spread evenly, a per-phase value, or
        // the grid's where NaN.
        let value = |values: &Option<Vec<f64>>, grid: &[f64], j: usize| {
            let grid = grid.get(j).copied().unwrap_or(0.0);
            let v = match values {
                None => return grid,
                Some(v) if v.len() == n => v.get(k).map(|t| t / phases.max(1) as f64),
                Some(v) => v.get(k * phases + j).copied(),
            };
            v.filter(|x| !x.is_nan()).unwrap_or(grid)
        };
        let sign = if slot.generator { -1.0 } else { 1.0 };
        if self.symmetric {
            let (mut p, mut q) = (0.0, 0.0);
            for j in 0..phases {
                p += value(&profile.p_w, &slot.p, j);
                q += value(&profile.q_var, &slot.q, j);
            }
            s.fill(C::new(p, q) * sign / 3.0 / S_BASE);
        } else {
            for (j, dst) in s.iter_mut().enumerate() {
                *dst = C::new(value(&profile.p_w, &slot.p, j), value(&profile.q_var, &slot.q, j)) * sign
                    / S_BASE;
            }
        }
    }
}

/// Solve one block of cases in lockstep.
fn block(prep: &Prepared, cases: &[Case], options: &Options) -> Vec<Result<Converged, Error>> {
    let n = prep.size();
    if n == 0 {
        return cases
            .iter()
            .map(|_| {
                Ok(Converged {
                    v: Vec::new(),
                    method: SolveMethod::FixedPoint,
                    iterations: 0,
                    residuals: Vec::new(),
                })
            })
            .collect();
    }
    if options.method == Method::Newton {
        return cases.iter().map(|c| newton_attempt(prep, c, options, Vec::new())).collect();
    }
    let Some(factor) = prep.factor() else {
        return cases.iter().map(|c| super::run(prep, c, options)).collect();
    };
    // No-load starts, all columns in one solve.
    let k = cases.len();
    let mut rhs: Vec<C> = Vec::with_capacity(n * k);
    for c in cases {
        rhs.extend_from_slice(&c.b);
    }
    factor.solve(MatMut::from_column_major_slice_mut(&mut rhs, n, k));
    let mut columns: Vec<Column> =
        rhs.chunks(n).map(|x0| Column::new(x0.to_vec(), options.acceleration)).collect();
    let limit = options.limit(SolveMethod::FixedPoint);
    let mut active: Vec<usize> = (0..k).collect();
    let mut g = vec![C::new(0.0, 0.0); n * k];
    while !active.is_empty() {
        for (slot, &c) in active.iter().enumerate() {
            let out = &mut g[slot * n..(slot + 1) * n];
            inject(&prep.network, &cases[c], &columns[c].x, out);
            for (o, b) in out.iter_mut().zip(&cases[c].b) {
                *o += *b;
            }
        }
        factor.solve(MatMut::from_column_major_slice_mut(&mut g[..n * active.len()], n, active.len()));
        for (slot, &c) in active.iter().enumerate() {
            columns[c].advance(&g[slot * n..(slot + 1) * n], options.tolerance, limit);
        }
        active.retain(|&c| columns[c].state == State::Running);
    }
    columns
        .into_iter()
        .zip(cases)
        .map(|(col, case)| {
            if col.state == State::Converged {
                return Ok(Converged {
                    v: col.x,
                    method: SolveMethod::FixedPoint,
                    iterations: col.iterations,
                    residuals: col.residuals,
                });
            }
            let failed = super::attempt(
                &prep.network,
                SolveMethod::FixedPoint,
                col.state,
                col.iterations,
                col.last_residual(),
                col.worst,
            );
            if options.method == Method::Auto {
                newton_attempt(prep, case, options, vec![failed])
            } else {
                Err(Error::NotConverged(Box::new(NotConverged {
                    tolerance: options.tolerance,
                    attempts: vec![failed],
                })))
            }
        })
        .collect()
}

/// Solve every scenario; results in scenario order, identical for any thread count.
pub(crate) fn solve(prep: &Prepared, plan: &Plan, options: &Options) -> Vec<Result<Converged, Error>> {
    par_blocks(plan.len(), options.threads, |range| block(prep, &plan.cases(prep, range), options))
}

/// Solve the given scenarios of `plan` on `prep` (another tap setting of the same network),
/// results in the order given.
pub(crate) fn solve_subset(
    prep: &Prepared,
    plan: &Plan,
    scenarios: &[usize],
    options: &Options,
) -> Vec<Result<Converged, Error>> {
    par_blocks(scenarios.len(), options.threads, |range| {
        let cases: Vec<Case> =
            scenarios.get(range).unwrap_or_default().iter().map(|&k| plan.case(prep, k)).collect();
        block(prep, &cases, options)
    })
}

/// `run` over blocks of [`BLOCK`] scenarios on up to `threads` workers (default: all cores),
/// results concatenated in scenario order. Blocks are handed out dynamically, so the order of
/// work varies between runs but each block's result does not.
pub(crate) fn par_blocks<T: Send>(
    scenarios: usize,
    threads: Option<usize>,
    run: impl Fn(core::ops::Range<usize>) -> Vec<T> + Sync,
) -> Vec<T> {
    let blocks = scenarios.div_ceil(BLOCK);
    let threads = threads
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, std::num::NonZero::get))
        .clamp(1, blocks.max(1));
    // wasm32 without the atomics feature cannot spawn threads.
    let threads =
        if cfg!(all(target_family = "wasm", not(target_feature = "atomics"))) { 1 } else { threads };
    let range = |b: usize| b * BLOCK..((b + 1) * BLOCK).min(scenarios);
    if threads == 1 {
        return (0..blocks).flat_map(|b| run(range(b))).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<Vec<T>>>> = (0..blocks).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let b = next.fetch_add(1, Ordering::Relaxed);
                    if b >= blocks {
                        break;
                    }
                    let result = run(range(b));
                    if let Ok(mut slot) = slots[b].lock() {
                        *slot = Some(result);
                    }
                }
            });
        }
    });
    slots.into_iter().flat_map(|m| m.into_inner().ok().flatten().unwrap_or_default()).collect()
}
