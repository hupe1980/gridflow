//! Batches: many scenarios of one grid, solved in lockstep.
//!
//! Scenarios change power, status, inverter ratings, reactive limits and source voltages. The
//! admittance matrix and its factorisation are shared; scenarios that switch branches or
//! change line parameters are grouped by state, one network per state. A batch holds one dense profile per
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
use crate::model::{Control, ElementKind, Id, Line, Load, Model, Terminal};
use crate::network::{IdMap, S_BASE, appliance};
use crate::units::{Amperes, Farads, Ohms};
use num_complex::Complex64 as C;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Scenarios per lockstep block.
pub(crate) const BLOCK: usize = 32;

/// How a load or generator changes over the scenarios of a [`Batch`]. A field left `None`
/// uses the grid default. NaN uses the default in that scenario, including
/// proportional scaling for the VDE reactive limit.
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
    /// Voltage set point (per unit) of a generator that holds a voltage: one value per
    /// scenario.
    pub u_pu: Option<Vec<f64>>,
    /// Total inverter rating (VA) per scenario for Q(U) or cos φ(P).
    pub sn_va: Option<Vec<f64>>,
    /// Absolute VDE Q(U) reactive limit (var) per scenario. NaN uses proportional scaling.
    pub q_max_var: Option<Vec<f64>>,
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

    /// Set the whole generator rating in VA per scenario. NaN keeps the grid rating.
    /// Q(U) retains its normalized curve, including the VDE reactive limit as a
    /// fraction of the grid rating. Available active power is independent.
    #[must_use]
    pub fn sn_va(mut self, values: Vec<f64>) -> Profile {
        self.sn_va = Some(values);
        self
    }

    /// Override the whole VDE Q(U) generator's reactive limit in var per scenario.
    /// Each limit must be positive and at most the scenario rating. NaN keeps
    /// the grid's reactive limit as a fraction of that rating.
    #[must_use]
    pub fn q_max_var(mut self, values: Vec<f64>) -> Profile {
        self.q_max_var = Some(values);
        self
    }

    /// Set the voltage set point (per unit) per scenario of a generator that holds a voltage.
    #[must_use]
    pub fn u_pu(mut self, values: Vec<f64>) -> Profile {
        self.u_pu = Some(values);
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

/// How a line, link or transformer is switched over the scenarios of a [`Batch`]; `None`
/// keeps the grid's status of that side.
///
/// ```
/// use gridflow::{Batch, BranchProfile};
/// // Line 12 out in the second of three scenarios.
/// let batch = Batch::new(3).branch(BranchProfile::new(12).status(vec![true, false, true]));
/// assert_eq!(batch.branches().len(), 1);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BranchProfile {
    /// The line, link or transformer.
    pub id: Id,
    /// Whether the from side is closed: one value per scenario.
    pub from_status: Option<Vec<bool>>,
    /// Whether the to side is closed: one value per scenario.
    pub to_status: Option<Vec<bool>>,
}

impl BranchProfile {
    /// A profile of the branch `id` that changes nothing yet.
    #[must_use]
    pub fn new(id: Id) -> BranchProfile {
        BranchProfile { id, ..BranchProfile::default() }
    }

    /// Set both sides per scenario: closed (`true`) or open.
    #[must_use]
    pub fn status(self, values: Vec<bool>) -> BranchProfile {
        BranchProfile { from_status: Some(values.clone()), to_status: Some(values), ..self }
    }

    /// Set the from side per scenario.
    #[must_use]
    pub fn from_status(mut self, values: Vec<bool>) -> BranchProfile {
        self.from_status = Some(values);
        self
    }

    /// Set the to side per scenario.
    #[must_use]
    pub fn to_status(mut self, values: Vec<bool>) -> BranchProfile {
        self.to_status = Some(values);
        self
    }
}

/// The parameters of a line over the scenarios of a [`Batch`]: one value per scenario for each
/// field given. A field left `None` keeps the grid's value in every scenario; a NaN keeps it
/// in that scenario. For a line given by sequence parameters; on one with a [`Neutral`](crate::model::Neutral)
/// the positive-sequence values re-derive its conductors, and zero-sequence values are refused.
///
/// ```
/// use gridflow::{Batch, LineProfile};
/// // Line 12 as it is, and as a thicker cable.
/// let cable = LineProfile::new(12)
///     .r1_ohm(vec![f64::NAN, 0.125])
///     .x1_ohm(vec![f64::NAN, 0.08])
///     .i_rated_a(vec![f64::NAN, 357.0]);
/// let batch = Batch::new(2).line(cable);
/// assert_eq!(batch.lines().len(), 1);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineProfile {
    /// The line.
    pub id: Id,
    /// Positive-sequence resistance (Ω) of the whole line.
    pub r1_ohm: Option<Vec<f64>>,
    /// Positive-sequence reactance (Ω).
    pub x1_ohm: Option<Vec<f64>>,
    /// Positive-sequence capacitance (F).
    pub c1_f: Option<Vec<f64>>,
    /// Zero-sequence resistance (Ω).
    pub r0_ohm: Option<Vec<f64>>,
    /// Zero-sequence reactance (Ω).
    pub x0_ohm: Option<Vec<f64>>,
    /// Zero-sequence capacitance (F).
    pub c0_f: Option<Vec<f64>>,
    /// Rated current (A).
    pub i_rated_a: Option<Vec<f64>>,
}

impl LineProfile {
    /// A profile of the line `id` that changes nothing yet.
    #[must_use]
    pub fn new(id: Id) -> LineProfile {
        LineProfile { id, ..LineProfile::default() }
    }

    /// Set the positive-sequence resistance (Ω) per scenario.
    #[must_use]
    pub fn r1_ohm(mut self, values: Vec<f64>) -> LineProfile {
        self.r1_ohm = Some(values);
        self
    }

    /// Set the positive-sequence reactance (Ω) per scenario.
    #[must_use]
    pub fn x1_ohm(mut self, values: Vec<f64>) -> LineProfile {
        self.x1_ohm = Some(values);
        self
    }

    /// Set the positive-sequence capacitance (F) per scenario.
    #[must_use]
    pub fn c1_f(mut self, values: Vec<f64>) -> LineProfile {
        self.c1_f = Some(values);
        self
    }

    /// Set the zero-sequence resistance (Ω) per scenario.
    #[must_use]
    pub fn r0_ohm(mut self, values: Vec<f64>) -> LineProfile {
        self.r0_ohm = Some(values);
        self
    }

    /// Set the zero-sequence reactance (Ω) per scenario.
    #[must_use]
    pub fn x0_ohm(mut self, values: Vec<f64>) -> LineProfile {
        self.x0_ohm = Some(values);
        self
    }

    /// Set the zero-sequence capacitance (F) per scenario.
    #[must_use]
    pub fn c0_f(mut self, values: Vec<f64>) -> LineProfile {
        self.c0_f = Some(values);
        self
    }

    /// Set the rated current (A) per scenario.
    #[must_use]
    pub fn i_rated_a(mut self, values: Vec<f64>) -> LineProfile {
        self.i_rated_a = Some(values);
        self
    }

    /// Every field by name, the rated current last.
    fn fields(&self) -> [(&'static str, Option<&Vec<f64>>); 7] {
        [
            ("r1_ohm", self.r1_ohm.as_ref()),
            ("x1_ohm", self.x1_ohm.as_ref()),
            ("c1_f", self.c1_f.as_ref()),
            ("r0_ohm", self.r0_ohm.as_ref()),
            ("x0_ohm", self.x0_ohm.as_ref()),
            ("c0_f", self.c0_f.as_ref()),
            ("i_rated_a", self.i_rated_a.as_ref()),
        ]
    }

    /// Set the values of scenario `k` in `line`.
    fn apply(&self, line: &mut Line, k: usize) {
        let [r1, x1, c1, r0, x0, c0, i_rated] =
            self.fields().map(|(_, v)| v.and_then(|v| v.get(k)).copied().filter(|v| !v.is_nan()));
        if let Some(s) = &mut line.sequence {
            (s.r1, s.x1) = (r1.map_or(s.r1, Ohms), x1.map_or(s.x1, Ohms));
            (s.c1, s.c0) = (c1.map_or(s.c1, Farads), c0.map_or(s.c0, Farads));
            (s.r0, s.x0) = (r0.map(Ohms).or(s.r0), x0.map(Ohms).or(s.x0));
        }
        line.i_rated = i_rated.map(Amperes).or(line.i_rated);
    }
}

/// How a measurement changes over the scenarios of a [`Batch`] (for
/// [`crate::Grid::estimate_batch`]); a NaN is a reading missing in that scenario: it drops out
/// of that scenario's fit (a missing `q_var` drops only the reactive power).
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
    branches: Vec<BranchProfile>,
    lines: Vec<LineProfile>,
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

    /// Add a branch profile: switch a line, link or transformer per scenario.
    #[must_use]
    pub fn branch(mut self, profile: BranchProfile) -> Batch {
        self.branches.push(profile);
        self
    }

    /// Add a line profile: the parameters of a line per scenario.
    #[must_use]
    pub fn line(mut self, profile: LineProfile) -> Batch {
        self.lines.push(profile);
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

    /// The branch profiles.
    #[must_use]
    pub fn branches(&self) -> &[BranchProfile] {
        &self.branches
    }

    /// The line profiles.
    #[must_use]
    pub fn lines(&self) -> &[LineProfile] {
        &self.lines
    }

    /// Scenario `k` alone, including measurement profiles. Past the end it is
    /// an empty batch. Invalid profile lengths are checked when the result is used.
    #[must_use]
    pub fn scenario(&self, k: usize) -> Batch {
        if k < self.scenarios { self.select(&[k]) } else { Batch::new(0) }
    }

    /// The same batch with the active power (W) per phase connection of one generator
    /// replaced, for a batch of one scenario.
    pub(crate) fn with_power(mut self, generator: Id, p: Vec<f64>) -> Batch {
        match self.generators.iter_mut().find(|g| g.id == generator) {
            Some(profile) => profile.p_w = Some(p),
            None => self.generators.push(Profile::new(generator).p_w(p)),
        }
        self
    }

    /// A batch of the given scenarios of this one, in that order (repeats allowed).
    /// Values whose number does not fit the scenario count become none,
    /// which validation refuses: kept, they could fit the new count by chance.
    pub(crate) fn select(&self, scenarios: &[usize]) -> Batch {
        let n = self.scenarios;
        let pick = |v: &[f64]| -> Vec<f64> {
            match v.len().checked_div(n) {
                Some(w) if w > 0 && w * n == v.len() => {
                    scenarios.iter().flat_map(|&k| v[k * w..(k + 1) * w].iter().copied()).collect()
                }
                _ => Vec::new(),
            }
        };
        let flags = |v: &[bool]| -> Vec<bool> {
            if v.len() == n { scenarios.iter().map(|&k| v[k]).collect() } else { Vec::new() }
        };
        let profile = |p: &Profile| Profile {
            id: p.id,
            status: p.status.as_deref().map(flags),
            p_w: p.p_w.as_deref().map(pick),
            q_var: p.q_var.as_deref().map(pick),
            u_pu: p.u_pu.as_deref().map(pick),
            sn_va: p.sn_va.as_deref().map(pick),
            q_max_var: p.q_max_var.as_deref().map(pick),
        };
        Batch {
            scenarios: scenarios.len(),
            loads: self.loads.iter().map(profile).collect(),
            generators: self.generators.iter().map(profile).collect(),
            sources: self
                .sources
                .iter()
                .map(|p| SourceProfile {
                    id: p.id,
                    u_ref_pu: p.u_ref_pu.as_deref().map(pick),
                    angle_rad: p.angle_rad.as_deref().map(pick),
                })
                .collect(),
            branches: self
                .branches
                .iter()
                .map(|p| BranchProfile {
                    id: p.id,
                    from_status: p.from_status.as_deref().map(flags),
                    to_status: p.to_status.as_deref().map(flags),
                })
                .collect(),
            lines: self
                .lines
                .iter()
                .map(|p| LineProfile {
                    id: p.id,
                    r1_ohm: p.r1_ohm.as_deref().map(pick),
                    x1_ohm: p.x1_ohm.as_deref().map(pick),
                    c1_f: p.c1_f.as_deref().map(pick),
                    r0_ohm: p.r0_ohm.as_deref().map(pick),
                    x0_ohm: p.x0_ohm.as_deref().map(pick),
                    c0_f: p.c0_f.as_deref().map(pick),
                    i_rated_a: p.i_rated_a.as_deref().map(pick),
                })
                .collect(),
            measurements: self
                .measurements
                .iter()
                .map(|p| MeasurementProfile {
                    id: p.id,
                    terminal: p.terminal,
                    value: pick(&p.value),
                    q_var: p.q_var.as_deref().map(pick),
                })
                .collect(),
        }
    }
}

/// A branch of the model: its list and position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum BranchRef {
    Line(usize),
    Link(usize),
    Transformer(usize),
}

impl BranchRef {
    /// The statuses of both sides in `model`.
    pub fn status(self, model: &Model) -> Option<(bool, bool)> {
        match self {
            BranchRef::Line(i) => model.lines.get(i).map(|l| (l.from_status, l.to_status)),
            BranchRef::Link(i) => model.links.get(i).map(|l| (l.from_status, l.to_status)),
            BranchRef::Transformer(i) => model.transformers.get(i).map(|t| (t.from_status, t.to_status)),
        }
    }

    fn set(self, model: &mut Model, from: bool, to: bool) {
        let sides = match self {
            BranchRef::Line(i) => model.lines.get_mut(i).map(|l| (&mut l.from_status, &mut l.to_status)),
            BranchRef::Link(i) => model.links.get_mut(i).map(|l| (&mut l.from_status, &mut l.to_status)),
            BranchRef::Transformer(i) => {
                model.transformers.get_mut(i).map(|t| (&mut t.from_status, &mut t.to_status))
            }
        };
        if let Some((f, t)) = sides {
            (*f, *t) = (from, to);
        }
    }

    /// The branch's id and kind.
    pub fn id(self, model: &Model) -> Option<(Id, ElementKind)> {
        match self {
            BranchRef::Line(i) => model.lines.get(i).map(|l| (l.id, ElementKind::Line)),
            BranchRef::Link(i) => model.links.get(i).map(|l| (l.id, ElementKind::Link)),
            BranchRef::Transformer(i) => model.transformers.get(i).map(|t| (t.id, ElementKind::Transformer)),
        }
    }
}

/// Every branch of `model` by id.
pub(crate) fn branch_index(model: &Model) -> IdMap<Id, BranchRef> {
    let lines = model.lines.iter().enumerate().map(|(i, l)| (l.id, BranchRef::Line(i)));
    let links = model.links.iter().enumerate().map(|(i, l)| (l.id, BranchRef::Link(i)));
    let transformers = model.transformers.iter().enumerate().map(|(i, t)| (t.id, BranchRef::Transformer(i)));
    lines.chain(links).chain(transformers).collect()
}

/// A switching state: the branches whose statuses differ from the grid's, with the statuses
/// of their from and to sides. The empty state is the grid as given.
pub(crate) type Switching = Vec<(BranchRef, bool, bool)>;

/// What distinguishes the network of some scenarios from the grid's. The default is the grid
/// as given.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct NetState {
    pub switching: Switching,
    /// The first scenario with these line parameters, when they differ from the grid's.
    pub lines: Option<usize>,
}

impl From<Switching> for NetState {
    fn from(switching: Switching) -> NetState {
        NetState { switching, lines: None }
    }
}

/// `model` with the switching state applied.
pub(crate) fn switched(model: &Model, state: &[(BranchRef, bool, bool)]) -> Model {
    let mut out = model.clone();
    for &(branch, from, to) in state {
        branch.set(&mut out, from, to);
    }
    out
}

/// A load or generator profile resolved against the network.
struct Slot {
    generator: bool,
    /// Position in the model's loads or generators, stable across switching.
    element: usize,
    /// Position in the batch's loads or generators.
    profile: usize,
    /// Position in the network's appliances, the same in every topology.
    appliance: usize,
    /// The grid's power per phase connection (W, var) and status.
    p: Vec<f64>,
    q: Vec<f64>,
    status: bool,
    /// Its set point in the grid, when it holds a voltage.
    set: Option<f64>,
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
    profiles: Arc<Profiles>,
    base: Case,
    symmetric: bool,
    /// Distinct states, the grid as given first.
    states: Vec<NetState>,
    /// Per scenario: its state (empty: all the grid's).
    state_of: Vec<u32>,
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

/// Profile indices and defaults are shared by all contiguous parts of a batch.
pub(crate) struct Profiles {
    generators: usize,
    slots: Vec<Slot>,
    sources: Vec<SourceSlot>,
    /// Measurement index → its profile.
    measured: IdMap<usize, usize>,
    /// Per line profile of the batch: the index of its line.
    lines: Vec<usize>,
    branches: Vec<(BranchRef, (bool, bool))>,
}

impl Profiles {
    pub(crate) fn resolve(prep: &Prepared, model: &Model, batch: &Batch) -> Result<Self, Error> {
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
                let (Some((element, l)), Some(&a)) = (
                    by_id.get(&id).and_then(|&i| list.get(i).map(|l| (i, l))),
                    where_[usize::from(generator)].get(&id),
                ) else {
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
                    Some(
                        Control::CosPhi { .. }
                            | Control::CosPhiP { .. }
                            | Control::QU { .. }
                            | Control::Vde4105Qu { .. }
                            | Control::Voltage { .. }
                    )
                );
                if sets_q && profile.q_var.as_ref().is_some_and(|v| v.iter().any(|q| !q.is_nan())) {
                    problems.push(problem(
                        "q_var",
                        "q_with_control",
                        format!("{kind} {id} sets its reactive power by its control"),
                        "drop q_var from this profile",
                    ));
                }
                if let Some(ratings) = &profile.sn_va {
                    if ratings.len() != n {
                        problems.push(problem(
                            "sn_va",
                            "wrong_length",
                            format!("{} ratings for {n} scenarios", ratings.len()),
                            "give one total rating in VA per scenario",
                        ));
                    } else if let Some((k, x)) =
                        ratings.iter().enumerate().find(|&(_, &x)| x <= 0.0 || x.is_infinite())
                    {
                        problems.push(problem(
                            "sn_va",
                            "not_positive",
                            format!("invalid generator rating {x} VA in scenario {k}"),
                            "use positive finite VA or NaN for the grid rating; switch absent generators off",
                        ));
                    } else if !generator
                        || !matches!(
                            l.control,
                            Some(Control::CosPhiP { .. } | Control::QU { .. } | Control::Vde4105Qu { .. })
                        )
                    {
                        problems.push(problem(
                            "sn_va",
                            "unused",
                            format!("{kind} {id} has no rating-dependent control"),
                            "use a generator with Q(U) or cos φ(P), or drop sn_va",
                        ));
                    }
                }
                if let Some(limits) = &profile.q_max_var {
                    if limits.len() != n {
                        problems.push(problem(
                            "q_max_var",
                            "wrong_length",
                            format!("{} limits for {n} scenarios", limits.len()),
                            "give one reactive limit in var per scenario",
                        ));
                    } else if !generator || !matches!(l.control, Some(Control::Vde4105Qu { .. })) {
                        problems.push(problem(
                            "q_max_var",
                            "unused",
                            format!("{kind} {id} has no VDE Q(U) control"),
                            "use vde_4105_2026_q_u or drop q_max_var",
                        ));
                    } else if let Some(sn) = l.sn {
                        for (k, &q) in limits.iter().enumerate() {
                            if q.is_nan() {
                                continue;
                            }
                            let rating = profile
                                .sn_va
                                .as_ref()
                                .and_then(|v| v.get(k))
                                .copied()
                                .filter(|r| !r.is_nan())
                                .unwrap_or(sn.0);
                            if !q.is_finite() || q <= 0.0 || q > rating {
                                problems.push(problem(
                                    "q_max_var",
                                    "out_of_range",
                                    format!("limit {q} var outside (0, {rating}] in scenario {k}"),
                                    "use a positive finite limit up to sn_va or NaN for proportional scaling",
                                ));
                                break;
                            }
                        }
                    }
                }
                if let Some(u) = &profile.u_pu {
                    if !generator || l.held_voltage().is_none() {
                        problems.push(problem(
                            "u_pu",
                            "unused",
                            format!("{kind} {id} does not hold a voltage"),
                            "give the generator a voltage control in the grid, or drop u_pu",
                        ));
                    } else if u.len() != n {
                        problems.push(problem(
                            "u_pu",
                            "wrong_length",
                            format!("{} values for {n} scenarios", u.len()),
                            "give one set point per scenario",
                        ));
                    } else if u.iter().any(|&u| u <= 0.0 || u.is_infinite()) {
                        problems.push(problem(
                            "u_pu",
                            "not_positive",
                            "a set point is not a positive number".into(),
                            "give set points in per unit, e.g. 1.0; NaN keeps the grid's value",
                        ));
                    }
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
                if net.appliances.get(a).is_none() {
                    continue;
                }
                slots.push(Slot {
                    generator,
                    element,
                    profile: j,
                    appliance: a,
                    p: appliance::split(&l.p, phases),
                    q: appliance::split(&l.q, phases),
                    status: l.status,
                    set: l.held_voltage(),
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
            if !matches!(model.measurements[i], crate::model::Measurement::Power { .. })
                && profile.value.iter().any(|&v| v < 0.0 && v.is_finite())
            {
                problems.push(problem(
                    "value",
                    "negative",
                    "a measured magnitude is negative".into(),
                    "give non-negative voltage or current magnitudes; NaN marks a missing reading",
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
                        "give finite values; NaN marks a missing reading",
                    ));
                }
            }
        }
        let branches = resolved_branches(model, batch, &mut problems);
        let lines = resolved_lines(model, batch, &mut problems);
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
        Ok(Self { generators: model.generators.len(), slots, sources, measured, lines, branches })
    }
}

impl Plan {
    /// Resolve every profile before grouping switching states.
    pub fn new(prep: &Prepared, model: &Model, batch: Arc<Batch>) -> Result<Self, Error> {
        let profiles = Arc::new(Profiles::resolve(prep, model, &batch)?);
        Ok(Self::resolved(prep, model, batch, profiles))
    }

    pub(crate) fn resolved(
        prep: &Prepared,
        model: &Model,
        batch: Arc<Batch>,
        profiles: Arc<Profiles>,
    ) -> Self {
        let net = &prep.network;
        let (states, state_of) = states(model, &batch, &profiles.branches, &profiles.lines);
        Self { batch, profiles, base: Case::base(net, model), symmetric: net.symmetric, states, state_of }
    }

    /// Replace the states: `state_of[k]` indexes `states`, whose first entry is the
    /// grid as given.
    pub fn set_states(&mut self, states: Vec<NetState>, state_of: Vec<u32>) {
        self.states = states;
        self.state_of = state_of;
    }

    /// The active power (W) `generator` is asked for per phase connection in scenario `k`;
    /// zeros when it is switched off.
    pub fn requested(&self, generator: &Load, model: &Model, k: usize) -> Vec<f64> {
        let profile = self.batch.generators.iter().find(|p| p.id == generator.id);
        let nodes = model.nodes.iter().position(|n| n.id == generator.node);
        let phases = phase_count(generator, model, &nodes.map(|i| (generator.node, i)).into_iter().collect());
        let status = profile.and_then(|p| p.status.as_ref()?.get(k).copied()).unwrap_or(generator.status);
        if !status {
            return vec![0.0; phases];
        }
        let grid = appliance::split(&generator.p, phases);
        let p = profile.and_then(|p| p.p_w.as_ref());
        (0..phases).map(|j| per_phase(p, &grid, j, k, self.batch.scenarios, phases)).collect()
    }

    /// The case of the grid as given.
    pub fn base(&self) -> &Case {
        &self.base
    }

    /// The distinct states, the grid as given first.
    pub fn states(&self) -> &[NetState] {
        &self.states
    }

    /// `model` in `state`.
    pub fn model(&self, model: &Model, state: &NetState) -> Model {
        let mut out = switched(model, &state.switching);
        if let Some(k) = state.lines {
            for (profile, &i) in self.batch.lines.iter().zip(&self.profiles.lines) {
                if let Some(line) = out.lines.get_mut(i) {
                    profile.apply(line, k);
                }
            }
        }
        out
    }

    /// Whether line profiles change impedances or capacitances, not ratings alone.
    pub fn changes_impedances(&self) -> bool {
        self.batch.lines.iter().any(|p| p.fields()[..6].iter().any(|(_, v)| v.is_some()))
    }

    /// The state of scenario `k`.
    pub fn state_of(&self, k: usize) -> u32 {
        self.state_of.get(k).copied().unwrap_or(0)
    }

    /// The number of scenarios.
    pub fn len(&self) -> usize {
        self.batch.scenarios
    }

    /// Whether any scenario changes a source voltage.
    pub fn changes_sources(&self) -> bool {
        !self.profiles.sources.is_empty()
    }

    /// The cases of the scenarios in `range` on the grid's network (or one at other tap
    /// positions).
    pub fn cases(&self, prep: &Prepared, range: core::ops::Range<usize>) -> Vec<Case> {
        self.cases_on(prep, &self.base, range)
    }

    /// The cases of `scenarios` on `prep`, whose base case is `base`: profiles resolve through
    /// the appliances of `prep`, so a switched network takes the same plan.
    pub fn cases_of(&self, prep: &Prepared, base: &Case, scenarios: &[usize]) -> Vec<Case> {
        // Runs of consecutive scenarios at once, so each profile is read contiguously.
        let mut out = Vec::with_capacity(scenarios.len());
        let mut rest = scenarios;
        while let Some(&first) = rest.first() {
            let run = rest.iter().zip(first..).take_while(|(k, j)| **k == *j).count();
            let mut cases = self.cases_on(prep, base, first..first + run);
            cases.resize_with(run, || base.clone());
            out.extend(cases);
            rest = rest.get(run..).unwrap_or_default();
        }
        out
    }

    /// The cases of the scenarios in `range`, filled profile by profile so each profile is
    /// read contiguously.
    fn cases_on(&self, prep: &Prepared, base: &Case, range: core::ops::Range<usize>) -> Vec<Case> {
        let mut cases: Vec<Case> = range.clone().map(|_| base.clone()).collect();
        for slot in &self.profiles.slots {
            let injections =
                prep.network.appliances.get(slot.appliance).map_or(0..0, |a| a.injections.clone());
            for (k, case) in range.clone().zip(cases.iter_mut()) {
                self.apply_slot(slot, injections.clone(), k, case);
            }
            self.apply_set_points(slot, prep, range.clone(), &mut cases);
        }
        for (k, case) in range.zip(cases.iter_mut()) {
            if !self.profiles.slots.is_empty() {
                crate::network::control::apply_p_controls(&prep.network, case);
            }
            if self.apply_sources(k, &mut case.fixed) {
                case.update_b(&prep.network);
            }
        }
        cases
    }

    /// The measured value and reactive power of measurement `index` in scenario `k`: `None`
    /// keeps the grid's, NaN is missing.
    pub fn measured(&self, k: usize, index: usize) -> (Option<f64>, Option<f64>) {
        let Some(p) = self.profiles.measured.get(&index).and_then(|&j| self.batch.measurements.get(j)) else {
            return (None, None);
        };
        let q = p.q_var.as_ref().and_then(|q| q.get(k)).copied();
        (p.value.get(k).copied(), q)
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
        for slot in &self.profiles.sources {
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

    /// Apply the voltage set points of one generator profile to the cases of `range`.
    fn apply_set_points(
        &self,
        slot: &Slot,
        prep: &Prepared,
        range: core::ops::Range<usize>,
        cases: &mut [Case],
    ) {
        let profile = self.batch.generators.get(slot.profile).filter(|_| slot.generator);
        let (Some(grid), Some(values)) = (slot.set, profile.and_then(|p| p.u_pu.as_ref())) else { return };
        let member =
            prep.network.holds.iter().flat_map(|h| &h.members).find(|m| m.appliance == slot.appliance);
        let Some(member) = member else { return };
        for (k, case) in range.zip(cases) {
            if let Some(x) = case.set.get_mut(member.slot) {
                *x = values.get(k).copied().filter(|u| !u.is_nan()).unwrap_or(grid);
            }
        }
    }

    /// Apply one load or generator profile to the case of scenario `k`.
    fn apply_slot(&self, slot: &Slot, injections: core::ops::Range<usize>, k: usize, case: &mut Case) {
        let n = self.batch.scenarios;
        let list = if slot.generator { &self.batch.generators } else { &self.batch.loads };
        let Some(profile) = list.get(slot.profile) else { return };
        let on = profile.status.as_ref().and_then(|s| s.get(k)).copied().unwrap_or(slot.status);
        if let Some(x) = case.status.get_mut(slot.appliance) {
            *x = on;
        }
        let Some(s) = case.s.get_mut(injections) else { return };
        if !on {
            s.fill(C::new(0.0, 0.0));
            return;
        }
        if slot.generator {
            for (column, overrides) in
                [(&profile.sn_va, &mut case.sn_va), (&profile.q_max_var, &mut case.q_max_var)]
            {
                let Some(&value) = column.as_ref().and_then(|v| v.get(k)).filter(|x| !x.is_nan()) else {
                    continue;
                };
                if overrides.is_empty() {
                    overrides.resize(self.profiles.generators, 0.0);
                }
                if let Some(dst) = overrides.get_mut(slot.element) {
                    *dst = value;
                }
            }
        }
        let phases = slot.p.len();
        let value = |values: &Option<Vec<f64>>, grid: &[f64], j: usize| {
            per_phase(values.as_ref(), grid, j, k, n, phases)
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

/// The value per phase connection `j` of scenario `k` of `n`: a total spread evenly, a
/// per-phase value, or the grid's where `None` or NaN.
fn per_phase(values: Option<&Vec<f64>>, grid: &[f64], j: usize, k: usize, n: usize, phases: usize) -> f64 {
    let grid = grid.get(j).copied().unwrap_or(0.0);
    let v = match values {
        None => return grid,
        Some(v) if v.len() == n => v.get(k).map(|t| t / phases.max(1) as f64),
        Some(v) => v.get(k * phases + j).copied(),
    };
    v.filter(|x| !x.is_nan()).unwrap_or(grid)
}

/// Check the branch profiles of `batch` (problems into `problems`) and find their branches,
/// with the grid's statuses.
fn resolved_branches(
    model: &Model,
    batch: &Batch,
    problems: &mut Vec<Problem>,
) -> Vec<(BranchRef, (bool, bool))> {
    let n = batch.scenarios;
    if batch.branches.is_empty() {
        return Vec::new();
    }
    let index = branch_index(model);
    let mut seen = std::collections::HashSet::new();
    let mut resolved = Vec::new();
    for profile in &batch.branches {
        let id = profile.id;
        let kind = index.get(&id).and_then(|b| b.id(model)).map_or(ElementKind::Scenario, |(_, kind)| kind);
        let problem = |field: &'static str, rule: &'static str, message: String, fix: &str| {
            Problem::new(kind, Some(id), Some(field), rule, message, fix)
        };
        let Some((branch, grid)) = index.get(&id).and_then(|&b| Some((b, b.status(model)?))) else {
            problems.push(problem(
                "id",
                "unknown_element",
                format!("there is no line, link or transformer {id}"),
                "profile only branches of the grid",
            ));
            continue;
        };
        if !seen.insert(id) {
            problems.push(problem(
                "id",
                "duplicate_profile",
                format!("branch {id} has two profiles"),
                "give one profile per branch",
            ));
        }
        for (field, values) in [("from_status", &profile.from_status), ("to_status", &profile.to_status)] {
            if values.as_ref().is_some_and(|v| v.len() != n) {
                problems.push(problem(
                    field,
                    "wrong_length",
                    format!(
                        "{} for {}",
                        crate::validate::plural(values.as_ref().map_or(0, Vec::len), "value"),
                        crate::validate::plural(n, "scenario")
                    ),
                    "give one status per scenario",
                ));
            }
        }
        resolved.push((branch, grid));
    }
    resolved
}

/// Check the line profiles of `batch` (problems into `problems`, the rules of the line's own
/// fields per scenario) and find their lines.
fn resolved_lines(model: &Model, batch: &Batch, problems: &mut Vec<Problem>) -> Vec<usize> {
    let n = batch.scenarios;
    if batch.lines.is_empty() {
        return Vec::new();
    }
    let index: IdMap<Id, usize> = model.lines.iter().enumerate().map(|(i, l)| (l.id, i)).collect();
    let mut seen = std::collections::HashSet::new();
    let mut resolved = Vec::new();
    for profile in &batch.lines {
        let id = profile.id;
        let mut problem = |field: &'static str, rule: &'static str, message: String, fix: &str| {
            problems.push(Problem::new(ElementKind::Line, Some(id), Some(field), rule, message, fix));
        };
        let Some((i, line)) = index.get(&id).and_then(|&i| Some((i, model.lines.get(i)?))) else {
            problem(
                "id",
                "unknown_element",
                format!("there is no line {id}"),
                "give parameters of lines of the grid; transformers and links are compared by switching",
            );
            continue;
        };
        if line.sequence.is_none() {
            problem(
                "id",
                "matrix_line",
                format!("line {id} is given by matrices"),
                "give parameters of lines with sequence parameters",
            );
            continue;
        }
        if line.sequence.as_ref().is_some_and(|s| s.neutral.is_some())
            && (profile.r0_ohm.is_some() || profile.x0_ohm.is_some() || profile.c0_f.is_some())
        {
            problem(
                "r0_ohm",
                "neutral_line",
                format!("line {id} has a neutral, which takes the place of the zero sequence"),
                "give r1, x1, c1 and the rating of a line with a neutral",
            );
            continue;
        }
        if !seen.insert(id) {
            problem(
                "id",
                "duplicate_profile",
                format!("line {id} has two profiles"),
                "give one profile per line",
            );
        }
        let mut fits = true;
        for (field, values) in profile.fields() {
            let given = values.map_or(n, Vec::len);
            if given != n {
                fits = false;
                problem(
                    field,
                    "wrong_length",
                    format!(
                        "{} for {}",
                        crate::validate::plural(given, "value"),
                        crate::validate::plural(n, "scenario")
                    ),
                    "give one value per scenario; NaN keeps the grid's value",
                );
            }
        }
        resolved.push(i);
        for k in (0..n).take_while(|_| fits) {
            // Enough to report; the list is cut to 100 problems.
            if problems.len() > 100 {
                return resolved;
            }
            let mut line = line.clone();
            profile.apply(&mut line, k);
            for mut p in crate::validate::line_parameters(&line) {
                p.field = p.field.map(|f| f.strip_prefix("sequence.").unwrap_or(f));
                p.message = format!("scenario {k}: {}", p.message);
                problems.push(p);
            }
        }
    }
    resolved
}

/// Reduce the scenarios to distinct states, the grid as given first, with the state of each
/// scenario. Line parameters are compared by value, found by their hash, so nothing is kept
/// but the first scenario of each set.
fn states(
    model: &Model,
    batch: &Batch,
    branches: &[(BranchRef, (bool, bool))],
    lines: &[usize],
) -> (Vec<NetState>, Vec<u32>) {
    let mut states = vec![NetState::default()];
    if branches.is_empty() && lines.is_empty() {
        return (states, Vec::new());
    }
    // Per field given: the grid's value and the values per scenario.
    let mut fields: Vec<(f64, &[f64])> = Vec::new();
    for (profile, line) in batch.lines.iter().zip(lines.iter().filter_map(|&i| model.lines.get(i))) {
        let own = line.sequence.as_ref().map_or([f64::NAN; 6], |s| {
            let z = |z: Option<Ohms>| z.map_or(f64::NAN, |z| z.0);
            [s.r1.0, s.x1.0, s.c1.0, z(s.r0), z(s.x0), s.c0.0]
        });
        let own = own.into_iter().chain([line.i_rated.map_or(f64::NAN, |i| i.0)]);
        fields.extend(own.zip(profile.fields()).filter_map(|(own, (_, v))| Some((own, v?.as_slice()))));
    }
    let value = |(own, values): (f64, &[f64]), k: usize| {
        values.get(k).copied().filter(|v| !v.is_nan()).unwrap_or(own).to_bits()
    };
    let given = |k: usize| fields.iter().all(|&f| value(f, k) == f.0.to_bits());
    let same = |a: usize, b: usize| fields.iter().all(|&f| value(f, a) == value(f, b));
    let hash = |k: usize| {
        let mut h = std::hash::DefaultHasher::new();
        for &f in &fields {
            h.write_u64(value(f, k));
        }
        h.finish()
    };
    // By switching and hash of the line parameters; several entries only where hashes meet.
    let mut known: std::collections::HashMap<(Switching, u64), Vec<u32>> = std::collections::HashMap::new();
    let mut state_of = Vec::with_capacity(batch.scenarios);
    for k in 0..batch.scenarios {
        let pick =
            |v: &Option<Vec<bool>>, grid: bool| v.as_ref().and_then(|v| v.get(k)).copied().unwrap_or(grid);
        let switching: Switching = branches
            .iter()
            .zip(&batch.branches)
            .filter_map(|(&(branch, (gf, gt)), p)| {
                let (f, t) = (pick(&p.from_status, gf), pick(&p.to_status, gt));
                (f != gf || t != gt).then_some((branch, f, t))
            })
            .collect();
        let lines = (!given(k)).then_some(k);
        if lines.is_none() && switching.is_empty() {
            state_of.push(0);
            continue;
        }
        let found = known.entry((switching.clone(), lines.map_or(0, hash))).or_default();
        let at =
            found.iter().copied().find(|&s| match (states.get(s as usize).and_then(|s| s.lines), lines) {
                (None, None) => true,
                (Some(a), Some(b)) => same(a, b),
                _ => false,
            });
        state_of.push(at.unwrap_or_else(|| {
            let next = u32::try_from(states.len()).unwrap_or(u32::MAX);
            found.push(next);
            next
        }));
        if at.is_none() {
            states.push(NetState { switching, lines });
        }
    }
    (states, state_of)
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
    match super::newton_only(&prep.network, options) {
        Err(e) => return cases.iter().map(|_| Err(e.clone())).collect(),
        Ok(true) => return cases.iter().map(|c| newton_attempt(prep, c, options, Vec::new())).collect(),
        Ok(false) => {}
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
    factor.solve(&mut rhs);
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
        factor.solve(&mut g[..n * active.len()]);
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
                None,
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

/// Solve the given scenarios of `plan` on `prep`, whose base case is `base` (another tap
/// setting or switching state), results in the order given.
pub(crate) fn solve_subset(
    prep: &Prepared,
    base: &Case,
    plan: &Plan,
    scenarios: &[usize],
    options: &Options,
) -> Vec<Result<Converged, Error>> {
    par_blocks(scenarios.len(), options.threads, |range| {
        block(prep, &plan.cases_of(prep, base, scenarios.get(range).unwrap_or_default()), options)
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
