//! Hosting capacity: per node, the largest added generation or load before a limit is
//! violated, found with exact power flows.
//!
//! The hosting-capacity approach (Bollen & Hassan 2011, *Integration of Distributed
//! Generation in the Power System*): an added power is acceptable while every performance
//! index stays within its limit. Here the indices are the phase voltages (EN 50160:2010:
//! ±10 % of nominal), optionally their change against the case without the addition
//! (VDE-AR-N 4105:2018-11: 3 % for low-voltage generation; VDE-AR-N 4110:2023: 2 % for medium
//! voltage), and branch loading.
//!
//! Each candidate node gets a probe load in a copy of the model. A round solves one lockstep
//! batch with a scenario per node still searching, its probe at that node's trial power.
//! Each node keeps a bracket: a converged, feasible power and an infeasible one. The next
//! trial comes from the margins, the smallest slack of each kind of limit (voltage high,
//! voltage low, voltage change, loading), interpolated per kind to their earliest zero:
//! - by linear extrapolation until a limit is crossed;
//! - then by the Illinois variant of regula falsi (Dowell & Jarratt 1971, BIT 11);
//! - by bisection where a trial did not converge.
//!
//! The reported capacity is the feasible end of the bracket.

use crate::error::{Error, Problem};
use crate::math;
use crate::model::{ElementKind, Id, Load, LoadModel, Model, PowerSpec, Terminal};
use crate::results::NodeTable;
use crate::solve::Options;
use crate::solve::batch::{Batch, Profile};
use crate::{BatchSolution, Complex64, Grid};
use std::collections::HashMap;

/// Added generation or added load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Added generation (feed-in), e.g. photovoltaics.
    #[default]
    Generation,
    /// Added load, e.g. heat pumps or charging points.
    Load,
}

impl Direction {
    /// `generation` or `load`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Direction::Generation => "generation",
            Direction::Load => "load",
        }
    }
}

/// The limit that bounds a node's hosting capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Limit {
    /// A phase voltage reaches the upper limit.
    VoltageHigh,
    /// A phase voltage reaches the lower limit.
    VoltageLow,
    /// A phase voltage changes by the allowed amount against the base case.
    VoltageChange,
    /// A branch reaches its loading limit.
    Loading,
    /// The power flow did not converge. This does not establish a physical limit.
    NotConverged,
    /// No limit binds up to [`HostingOptions::max_power_w`].
    MaxPower,
    /// The base case already violates this limit; the capacity is zero.
    BaseCase,
    /// A selected envelope connection lacks supply.
    Unsupplied,
}

impl Limit {
    /// `voltage_high`, `voltage_low`, `voltage_change`, `loading`, `not_converged`,
    /// `max_power`, `base_case` or `unsupplied`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Limit::VoltageHigh => "voltage_high",
            Limit::VoltageLow => "voltage_low",
            Limit::VoltageChange => "voltage_change",
            Limit::Loading => "loading",
            Limit::NotConverged => "not_converged",
            Limit::MaxPower => "max_power",
            Limit::BaseCase => "base_case",
            Limit::Unsupplied => "unsupplied",
        }
    }
}

/// Options of a hosting-capacity calculation.
#[derive(Clone, Debug, PartialEq)]
pub struct HostingOptions {
    /// Added generation (default) or load.
    pub direction: Direction,
    /// A single phase (a, b or c) for a single-phase connection; `None` (default) connects
    /// every phase of the node, balanced (three-phase at a three-phase node).
    pub phase: Option<Terminal>,
    /// Power factor of the added power in (0, 1] (default 1): generation absorbs and load
    /// draws `P·tan φ` reactive power.
    pub cos_phi: f64,
    /// Lowest phase voltage, per unit of nominal (default 0.90).
    pub u_min_pu: f64,
    /// Highest phase voltage, per unit of nominal (default 1.10).
    pub u_max_pu: f64,
    /// Largest change of any phase voltage against the base case, per unit of nominal: a rise
    /// for generation, a drop for load (default `None`: no limit). Set the limit appropriate to the study.
    pub max_change_pu: Option<f64>,
    /// Largest branch loading (default 1.0), for branches with a rating.
    pub max_loading: f64,
    /// Candidate nodes (default `None`: every energized node).
    pub nodes: Option<Vec<Id>>,
    /// Relative bracket width (default 1e-3), with a 1 W absolute floor.
    pub tolerance: f64,
    /// Largest power searched, W (default 1e8).
    pub max_power_w: f64,
    /// Every candidate node at once, the same power at each (default `false`: each node on
    /// its own). The result is the uniform penetration a feeder takes, the same on every row.
    pub together: bool,
    /// Options of every power flow, including threads and tap strategy.
    pub solve: Options,
}

impl Default for HostingOptions {
    fn default() -> Self {
        HostingOptions {
            direction: Direction::Generation,
            phase: None,
            cos_phi: 1.0,
            u_min_pu: 0.90,
            u_max_pu: 1.10,
            max_change_pu: None,
            max_loading: 1.0,
            nodes: None,
            tolerance: 1e-3,
            max_power_w: 1e8,
            together: false,
            solve: Options::default(),
        }
    }
}

/// Hosting capacity: one row per node.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HostingTable {
    /// Node id.
    pub node: Vec<Id>,
    /// Capacity in W: the largest added active power verified feasible.
    pub p_w: Vec<f64>,
    /// The binding limit.
    pub limit: Vec<Limit>,
    /// The node or branch of the binding limit (`None` for `not_converged` and
    /// `max_power`).
    pub element: Vec<Option<Id>>,
    /// The terminal of a binding voltage limit.
    pub terminal: Vec<Option<Terminal>>,
}

impl HostingTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.node.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.node.is_empty()
    }
    /// The row of a node.
    #[must_use]
    pub fn row(&self, node: Id) -> Option<usize> {
        self.node.iter().position(|&n| n == node)
    }
}

/// Trials that grow the power before a node jumps to the search cap.
const GROWTH_TRIALS: u32 = 8;
/// Trials inside the bracket before a node only bisects.
const SECANT_TRIALS: u32 = 12;
/// Rounds of the whole search. The phases above bound every node's search well below it:
/// growth, the cap, secant trials, then halving (in the logarithm while the bracket spans
/// more than a factor 4) down to the tolerance.
const MAX_ROUNDS: usize = 256;

/// The smallest margin per kind of limit: voltage high, voltage low, voltage change,
/// loading (infinite where a kind has no constraint).
pub(crate) type Margins = [f64; 4];

/// The binding constraint of a state: its margin and what it is, and the smallest margin of
/// each kind of limit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Binding {
    pub(crate) margin: f64,
    pub(crate) limit: Limit,
    pub(crate) element: Option<Id>,
    pub(crate) terminal: Option<Terminal>,
    pub(crate) kinds: Margins,
}

impl Binding {
    pub(crate) fn new(margin: f64, limit: Limit, element: Option<Id>, terminal: Option<Terminal>) -> Binding {
        Binding { margin, limit, element, terminal, kinds: [f64::INFINITY; 4] }
    }
    pub(crate) fn failed() -> Binding {
        Binding { kinds: [f64::NAN; 4], ..Binding::new(f64::NAN, Limit::NotConverged, None, None) }
    }
    pub(crate) fn feasible(&self) -> bool {
        self.margin >= 0.0
    }
}

/// The limits of a calculation, evaluated on states.
pub(crate) struct Limits<'a> {
    pub(crate) options: &'a HostingOptions,
    /// Per phase row of the nodes table: node, terminal, row and the node's neutral row.
    pub(crate) phases: Vec<(Id, Terminal, usize, Option<usize>)>,
    /// Base voltage `U_n/√3` per row of the nodes table (V).
    pub(crate) row_base: Vec<f64>,
    /// Branch ids in the rows of the loadings.
    pub(crate) branches: Vec<Id>,
    /// Base-case phase voltages (pu), in the order of `phases`.
    pub(crate) base: Vec<f64>,
}

impl Limits<'_> {
    /// Phase voltage per unit of row `row`: to the neutral where the node has one.
    fn voltage(&self, voltage: &[Complex64], row: usize, neutral: Option<usize>) -> f64 {
        let v = voltage[row] - neutral.map_or(Complex64::new(0.0, 0.0), |n| voltage[n]);
        math::abs(v) / self.row_base[row]
    }

    /// The binding constraint of one state: node voltages (V, in the rows of the nodes table)
    /// and branch loadings (in the rows of `branches`).
    pub(crate) fn bind(
        &self,
        voltage: &[Complex64],
        loading: &[f64],
        energized: impl Fn(usize) -> bool,
    ) -> Binding {
        let o = self.options;
        let mut best = Binding::new(f64::INFINITY, Limit::MaxPower, None, None);
        let mut kinds = [f64::INFINITY; 4];
        let mut take = |margin: f64, limit: Limit, element: Id, terminal: Option<Terminal>| {
            let kind = match limit {
                Limit::VoltageHigh => 0,
                Limit::VoltageLow => 1,
                Limit::VoltageChange => 2,
                _ => 3,
            };
            if margin < kinds[kind] || margin.is_nan() {
                kinds[kind] = margin;
            }
            if margin < best.margin || margin.is_nan() {
                best = Binding::new(margin, limit, Some(element), terminal);
            }
        };
        for (k, &(node, t, row, neutral)) in self.phases.iter().enumerate() {
            if !energized(row) {
                continue;
            }
            let u = self.voltage(voltage, row, neutral);
            take(o.u_max_pu - u, Limit::VoltageHigh, node, Some(t));
            take(u - o.u_min_pu, Limit::VoltageLow, node, Some(t));
            if let (Some(max), Some(&u0)) = (o.max_change_pu, self.base.get(k)) {
                let change = if o.direction == Direction::Generation { u - u0 } else { u0 - u };
                take(max - change, Limit::VoltageChange, node, Some(t));
            }
        }
        for (&id, &loading) in self.branches.iter().zip(loading) {
            if !loading.is_nan() {
                take(o.max_loading - loading, Limit::Loading, id, None);
            }
        }
        if best.margin.is_nan() {
            return Binding::failed();
        }
        Binding { kinds, ..best }
    }
}

/// One search: a node, or every candidate node together.
#[derive(Clone, Debug)]
pub(crate) struct Search {
    /// The scenario of the base batch the search adds to.
    pub(crate) scenario: usize,
    /// -1 for generation (export), 1 for load (import).
    pub(crate) sign: f64,
    nodes: Vec<Id>,
    /// The probe loads, one per node, all at the trial power.
    probes: Vec<Id>,
    lo: f64,
    /// Margins per kind at the feasible end.
    m_lo: Margins,
    /// The infeasible end: power, margins per kind (`None` when it did not converge) and
    /// binding.
    hi: Option<(f64, Option<Margins>, Binding)>,
    /// The previous feasible point, for extrapolation before a bracket exists.
    prev: Option<(f64, Margins)>,
    /// Which end the last trial replaced (`true`: lo), for the Illinois weighting.
    last_lo: Option<bool>,
    /// Trials so far, before and inside the bracket.
    trials: u32,
    trial: f64,
    pub(crate) done: Option<(f64, Binding)>,
}

/// The earliest zero of the margins, each kind linear through `(p0, m0)` and `(p1, m1)`,
/// over the kinds that fall; infinite when none does. Per kind, because the smallest margin
/// overall has a kink where another kind takes over, which stalls interpolation.
fn crossing(p0: f64, m0: &Margins, p1: f64, m1: &Margins) -> f64 {
    m0.iter()
        .zip(m1)
        .filter(|(a, b)| a.is_finite() && b.is_finite() && b < a)
        .map(|(a, b)| p1 + (p1 - p0) * b / (a - b))
        .fold(f64::INFINITY, f64::min)
}

impl Search {
    pub(crate) fn new(nodes: Vec<Id>, probes: Vec<Id>, m0: Margins, first: f64, cap: f64) -> Search {
        Search {
            scenario: 0,
            sign: -1.0,
            nodes,
            probes,
            lo: 0.0,
            m_lo: m0,
            hi: None,
            prev: None,
            last_lo: None,
            trials: 0,
            trial: first.min(cap),
            done: None,
        }
    }

    /// Take the result of a trial and choose the next one.
    fn update(&mut self, b: Binding, tolerance: f64, cap: f64) {
        let p = self.trial;
        self.trials += 1;
        if b.feasible() {
            if self.hi.is_none() {
                self.prev = Some((self.lo, self.m_lo));
            } else if self.last_lo == Some(true) {
                if let Some((_, Some(m), _)) = &mut self.hi {
                    for x in m.iter_mut() {
                        *x *= 0.5;
                    }
                }
            }
            self.lo = p;
            self.m_lo = b.kinds;
            self.last_lo = Some(true);
            if self.hi.is_none() && p >= cap {
                let binding =
                    Binding { kinds: b.kinds, ..Binding::new(b.margin, Limit::MaxPower, None, None) };
                self.done = Some((p, binding));
                return;
            }
        } else {
            if self.last_lo == Some(false) {
                for x in &mut self.m_lo {
                    *x *= 0.5;
                }
            }
            let m = b.margin.is_finite().then_some(b.kinds);
            self.hi = Some((p, m, b));
            self.last_lo = Some(false);
        }
        match self.hi {
            None => {
                // Extrapolate the margins linearly to zero, growing at least 1.5× and at most 8×.
                let (p0, m0) = self.prev.unwrap_or((0.0, self.m_lo));
                let root = crossing(p0, &m0, self.lo, &self.m_lo);
                self.trial = if self.trials >= GROWTH_TRIALS {
                    cap
                } else {
                    (1.05 * root).clamp(1.5 * self.lo, 8.0 * self.lo).min(cap)
                };
            }
            Some((hi, m_hi, binding)) => {
                let width = hi - self.lo;
                if width <= (tolerance * hi).max(1.0) {
                    self.done = Some((self.lo, binding));
                    return;
                }
                self.trial = match m_hi {
                    _ if self.trials >= GROWTH_TRIALS + SECANT_TRIALS => {
                        if self.lo > 0.0 && hi > 4.0 * self.lo {
                            (self.lo * hi).sqrt()
                        } else {
                            self.lo + 0.5 * width
                        }
                    }
                    Some(m_hi) => {
                        let x = crossing(self.lo, &self.m_lo, hi, &m_hi);
                        if x.is_finite() {
                            x.clamp(self.lo + 0.01 * width, hi - 0.01 * width)
                        } else {
                            self.lo + 0.5 * width
                        }
                    }
                    _ => self.lo + 0.5 * width,
                };
            }
        }
    }
}

/// The hosting capacity of a grid.
pub(crate) fn hosting_capacity(grid: &Grid, options: &HostingOptions) -> Result<HostingTable, Error> {
    let model = grid.model();
    let problems = problems(model, options);
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }
    // The candidates: given nodes, or every node that carries the probe's phase.
    let has_phase = |id: Id| {
        model
            .nodes
            .iter()
            .find(|n| n.id == id)
            .is_some_and(|n| options.phase.is_none_or(|p| n.terminals.contains(&p)))
    };
    let candidates: Vec<Id> = match &options.nodes {
        Some(list) => list.clone(),
        None => model.nodes.iter().map(|n| n.id).filter(|&id| has_phase(id)).collect(),
    };
    let (probe_model, first_id) = probe_model(model, &candidates, options.phase)?;
    let probe_grid = Grid::new(probe_model)?;
    let base = probe_grid.solve(&options.solve)?;
    let nodes = base.nodes();
    let branches = base.branches();
    let mut limits = Limits {
        options,
        phases: phase_rows(nodes),
        row_base: nodes.base.clone(),
        branches: branches.id.clone(),
        base: Vec::new(),
    };
    limits.base = limits.phases.iter().map(|&(_, _, r, n)| limits.voltage(&nodes.voltage, r, n)).collect();
    let loading: Vec<f64> = branches.loading.iter().map(|l| l.unwrap_or(f64::NAN)).collect();
    let b0 = limits.bind(&nodes.voltage, &loading, |r| nodes.energized[r]);

    let energized: HashMap<Id, bool> =
        nodes.node.iter().zip(&nodes.energized).fold(HashMap::new(), |mut m, (&n, &e)| {
            *m.entry(n).or_default() |= e;
            m
        });
    // Per energized candidate: node, probe and first trial, 10 kW at 400 V scaled with the
    // short-circuit power of the level (a third for one phase).
    let live: Vec<(Id, Id, f64)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, node)| energized.get(node).copied().unwrap_or(false))
        .map(|(k, &node)| {
            let u_n = model.nodes.iter().find(|n| n.id == node).map_or(400.0, |n| n.u_rated.0);
            let first =
                1e4 * math::powi(u_n / 400.0, 2) * if options.phase.is_some() { 1.0 / 3.0 } else { 1.0 };
            (node, first_id + k as Id, first)
        })
        .collect();
    let cap = options.max_power_w;
    let mut searches: Vec<Search> = if options.together {
        let first = live.iter().map(|l| l.2).fold(f64::INFINITY, f64::min) / live.len().max(1) as f64;
        let (nodes, probes) = live.iter().map(|l| (l.0, l.1)).unzip();
        if live.is_empty() { Vec::new() } else { vec![Search::new(nodes, probes, b0.kinds, first, cap)] }
    } else {
        live.iter()
            .map(|&(node, probe, first)| Search::new(vec![node], vec![probe], b0.kinds, first, cap))
            .collect()
    };
    let mut table = HostingTable::default();
    if !b0.feasible() {
        let binding = Binding { limit: Limit::BaseCase, ..b0 };
        for s in &mut searches {
            s.done = Some((0.0, binding));
        }
    }

    let sign = if options.direction == Direction::Generation { -1.0 } else { 1.0 };
    for s in &mut searches {
        s.sign = sign;
    }
    run(&probe_grid, &Batch::new(1), &mut searches, &limits)?;
    for s in &searches {
        let Some((p, b)) = s.done else { continue };
        for &node in &s.nodes {
            table.node.push(node);
            table.p_w.push(p);
            table.limit.push(b.limit);
            table.element.push(b.element);
            table.terminal.push(b.terminal);
        }
    }
    Ok(table)
}

/// Run searches to their end. A round solves one lockstep batch: per active search its
/// scenario of `base` with every probe of the search at the trial power, signed, drawing
/// `p·tan φ` reactive power.
pub(crate) fn run(
    grid: &Grid,
    base: &Batch,
    searches: &mut [Search],
    limits: &Limits<'_>,
) -> Result<(), Error> {
    let options = limits.options;
    let tan_phi = (1.0 - options.cos_phi * options.cos_phi).max(0.0).sqrt() / options.cos_phi;
    for _ in 0..MAX_ROUNDS {
        let active: Vec<usize> = (0..searches.len()).filter(|&i| searches[i].done.is_none()).collect();
        if active.is_empty() {
            return Ok(());
        }
        let n = active.len();
        let scenarios: Vec<usize> = active.iter().map(|&i| searches[i].scenario).collect();
        let mut batch = base.select(&scenarios);
        // One profile per probe id, set in the scenarios of the searches that hold it.
        let mut profiles: HashMap<Id, (Vec<f64>, Vec<f64>)> = HashMap::new();
        for (k, &i) in active.iter().enumerate() {
            let s = &searches[i];
            for &probe in &s.probes {
                let (p, q) = profiles.entry(probe).or_insert_with(|| (vec![0.0; n], vec![0.0; n]));
                p[k] = s.sign * s.trial;
                q[k] = s.trial * tan_phi;
            }
        }
        let mut ids: Vec<Id> = profiles.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            if let Some((p, q)) = profiles.remove(&id) {
                batch = batch.load(Profile::new(id).p_w(p).q_var(q));
            }
        }
        let solved = grid.solve_batch(batch, &options.solve)?;
        let bindings = bindings(&solved, limits);
        for (k, &i) in active.iter().enumerate() {
            searches[i].update(bindings[k], options.tolerance, options.max_power_w);
        }
    }
    let open: Vec<String> = searches
        .iter()
        .filter(|s| s.done.is_none())
        .flat_map(|s| s.nodes.iter().map(ToString::to_string))
        .collect();
    if open.is_empty() {
        return Ok(());
    }
    Err(Error::Unsupported {
        what: format!(
            "a hosting-capacity search that does not close within {MAX_ROUNDS} rounds (nodes {})",
            open.join(", ")
        ),
    })
}

/// A copy of `model` without measurements and with a zero constant-power probe load per
/// node, wye on `phase` or on every phase; the probes' ids count up from the returned one.
pub(crate) fn probe_model(
    model: &Model,
    nodes: &[Id],
    phase: Option<Terminal>,
) -> Result<(Model, Id), Error> {
    let overflow =
        || Error::Unsupported { what: "no ID range for capacity probes above the largest grid ID".into() };
    let last = max_id(model);
    last.checked_add(Id::try_from(nodes.len().max(1)).map_err(|_| overflow())?).ok_or_else(overflow)?;
    let first_id = last + 1;
    let mut out = model.clone();
    out.measurements.clear();
    for (k, &node) in nodes.iter().enumerate() {
        out.loads.push(Load {
            id: first_id + k as Id,
            node,
            status: true,
            connection: crate::model::Connection::Wye,
            phases: phase.map(|p| vec![p]),
            p: PowerSpec::Total(0.0),
            q: PowerSpec::Total(0.0),
            model: LoadModel::Power,
            sn: None,
            control: None,
            short_circuit: None,
            storage: None,
        });
    }
    Ok((out, first_id))
}

/// The binding constraint of every scenario of a batch; a failed scenario is infeasible.
pub(crate) fn bindings(solved: &BatchSolution, limits: &Limits<'_>) -> Vec<Binding> {
    let states =
        solved.map_states(|voltage, loading, rows| limits.bind(voltage, loading, |r| rows[r].energized));
    states.into_iter().map(|b| b.unwrap_or_else(Binding::failed)).collect()
}

/// Per phase row of the nodes table: node, terminal, row and the node's neutral row.
pub(crate) fn phase_rows(nodes: &NodeTable) -> Vec<(Id, Terminal, usize, Option<usize>)> {
    let neutral: HashMap<Id, usize> = nodes
        .node
        .iter()
        .zip(&nodes.terminal)
        .enumerate()
        .filter(|(_, (_, t))| **t == Terminal::N)
        .map(|(r, (&n, _))| (n, r))
        .collect();
    (0..nodes.len())
        .filter(|&r| nodes.energized[r] && nodes.terminal[r] != Terminal::N)
        .map(|r| (nodes.node[r], nodes.terminal[r], r, neutral.get(&nodes.node[r]).copied()))
        .collect()
}

/// The largest element id of a model (measurements excluded).
pub(crate) fn max_id(m: &Model) -> Id {
    m.nodes
        .iter()
        .map(|e| e.id)
        .chain(m.lines.iter().map(|e| e.id))
        .chain(m.links.iter().map(|e| e.id))
        .chain(m.transformers.iter().map(|e| e.id))
        .chain(m.sources.iter().map(|e| e.id))
        .chain(m.loads.iter().map(|e| e.id))
        .chain(m.generators.iter().map(|e| e.id))
        .chain(m.shunts.iter().map(|e| e.id))
        .chain(m.regulators.iter().map(|e| e.id))
        .max()
        .unwrap_or(0)
}

/// Every problem of the options, for a grid.
pub(crate) fn problems(model: &Model, o: &HostingOptions) -> Vec<Problem> {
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
    if let Some(c) = o.max_change_pu {
        field(
            "max_change_pu",
            c.is_finite() && c > 0.0,
            format!("voltage change limit {c} pu is not positive"),
            "give the allowed change in per unit of nominal, e.g. 0.03",
        );
    }
    field(
        "max_loading",
        o.max_loading.is_finite() && o.max_loading > 0.0,
        format!("loading limit {} is not positive", o.max_loading),
        "give the largest loading as a fraction of the rating, e.g. 1.0",
    );
    field(
        "cos_phi",
        o.cos_phi.is_finite() && o.cos_phi > 0.0 && o.cos_phi <= 1.0,
        format!("power factor {} is not in (0, 1]", o.cos_phi),
        "give cos φ of the added power, e.g. 1.0 or 0.95",
    );
    field(
        "tolerance",
        o.tolerance.is_finite() && o.tolerance > 0.0 && o.tolerance < 0.1,
        format!("tolerance {} is not in (0, 0.1)", o.tolerance),
        "give the relative width of the result, e.g. 1e-3",
    );
    field(
        "max_power_w",
        o.max_power_w.is_finite() && o.max_power_w > 0.0,
        format!("search cap {} W is not positive", o.max_power_w),
        "give the largest power to search in W, e.g. 1e8",
    );
    problems.extend(site_problems(model, o.nodes.as_deref(), o.phase));
    problems
}

/// Problems of candidate nodes and a phase: unknown nodes, the neutral as a phase, a node
/// without the phase.
pub(crate) fn site_problems(model: &Model, nodes: Option<&[Id]>, phase: Option<Terminal>) -> Vec<Problem> {
    let mut problems = Vec::new();
    if phase == Some(Terminal::N) {
        problems.push(Problem::new(
            ElementKind::Grid,
            None,
            Some("phase"),
            "out_of_range",
            "the neutral is not a phase",
            "give a, b or c, or no phase for a three-phase connection",
        ));
    }
    let mut seen = std::collections::HashSet::new();
    for &id in nodes.into_iter().flatten() {
        if !seen.insert(id) {
            problems.push(Problem::new(
                ElementKind::Node,
                Some(id),
                None,
                "duplicate",
                format!("node {id} is given twice"),
                "give each node once",
            ));
            continue;
        }
        match model.nodes.iter().find(|n| n.id == id) {
            None => problems.push(Problem::new(
                ElementKind::Node,
                Some(id),
                None,
                "unknown_node",
                format!("node {id} does not exist"),
                "give the id of a node of the grid",
            )),
            Some(n) => {
                if let Some(p) = phase.filter(|p| *p != Terminal::N && !n.terminals.contains(p)) {
                    problems.push(Problem::new(
                        ElementKind::Node,
                        Some(id),
                        Some("phase"),
                        "missing_terminal",
                        format!("node {id} has no phase {p} to connect to"),
                        "choose a phase the node has, or a three-phase connection",
                    ));
                }
            }
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use super::{Binding, Limit, MAX_ROUNDS, Margins, Search};
    use crate::math;
    use crate::{Batch, Grid, Options, Profile};

    #[test]
    fn failed_upper_trial_keeps_the_feasible_lower_endpoint() {
        let mut search = Search::new(vec![1], vec![2], [1.0; 4], 0.5, 1.0);
        search.update(Binding::new(0.1, Limit::Loading, Some(3), None), 1e-6, 1.0);
        search.update(Binding::failed(), 1e-6, 1.0);
        let (p, b) = search.done.unwrap();
        assert_eq!(p, 0.5);
        assert_eq!(b.limit, Limit::NotConverged);
        assert_eq!(b.element, None);
    }

    /// The search closes at the tolerance around the root within the round limit, also on
    /// margins that defeat interpolation: flat then a cliff, a kink where another kind of
    /// limit takes over, a root near the cap.
    #[test]
    fn the_search_closes_on_hard_margins() {
        type Shape = fn(f64, f64) -> Margins;
        let shapes: [(&str, Shape); 5] = [
            ("linear", |p, r| [0.05 * (1.0 - p / r), f64::INFINITY, f64::INFINITY, f64::INFINITY]),
            ("cliff", |p, r| [if p <= r { 0.05 } else { -1.0 }, f64::INFINITY, f64::INFINITY, f64::INFINITY]),
            ("kink", |p, r| [0.05 * (1.0 - p / (3.0 * r)), f64::INFINITY, f64::INFINITY, 1.0 - p / r]),
            ("flat_elsewhere", |p, r| [f64::INFINITY, 0.02, f64::INFINITY, 1.0 - math::powi(p / r, 2)]),
            ("quadratic", |p, r| [1.0 - math::powi(p / r, 2), f64::INFINITY, f64::INFINITY, f64::INFINITY]),
        ];
        for (name, m) in shapes {
            for (root, cap, tol) in
                [(3.0, 1e8, 1e-3), (7.3e4, 1e8, 1e-6), (2e5, 1e15, 1e-9), (9.99e7, 1e8, 1e-3)]
            {
                let mut s = Search::new(vec![1], vec![2], m(0.0, root), 1e4, cap);
                let mut rounds = 0;
                while s.done.is_none() {
                    rounds += 1;
                    assert!(rounds <= MAX_ROUNDS, "{name} root {root}: no close");
                    let kinds = m(s.trial, root);
                    let margin = kinds.iter().copied().fold(f64::INFINITY, f64::min);
                    let limit = if margin < 0.0 { Limit::VoltageHigh } else { Limit::MaxPower };
                    s.update(Binding { kinds, ..Binding::new(margin, limit, None, None) }, tol, cap);
                }
                let (p, _) = s.done.unwrap();
                assert!(
                    p <= root && root - p <= (tol * root).max(1.0) * 1.0001,
                    "{name} root {root}: {p} after {rounds}"
                );
            }
        }
    }

    /// The lean states of a batch agree with its full tables: voltages, and loadings of lines,
    /// links and transformers.
    #[test]
    fn lean_states_agree_with_the_tables() {
        for name in ["mv_lv_unbalanced", "mv_mesh"] {
            let text = std::fs::read_to_string(format!("tests/data/oracle/{name}.input.json")).unwrap();
            let grid = Grid::from_pgm_json(&text).unwrap();
            let load = grid.model().loads[0].id;
            let batch = Batch::new(3).load(Profile::new(load).p_w(vec![0.0, 2e5, -3e5]));
            let solved = grid.solve_batch(batch, &Options::default()).unwrap();
            let nodes = solved.nodes();
            let flows = solved.flows();
            let (rows, branches) = (nodes.rows(), flows.branch_id.len());
            let states = solved.map_states(|v, l, _| (v.to_vec(), l.to_vec()));
            for (k, state) in states.iter().enumerate() {
                let (v, l) = state.as_ref().unwrap();
                assert_eq!(v.as_slice(), &nodes.voltage[k * rows..(k + 1) * rows], "{name}");
                for (a, b) in l.iter().zip(&flows.loading[k * branches..(k + 1) * branches]) {
                    assert!(
                        a.is_nan() && b.is_nan() || (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                        "{name}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
