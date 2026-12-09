//! Short-circuit currents by the equivalent voltage source method of IEC 60909-0:2016, in the
//! phase frame.
//!
//! The grid becomes its short-circuit model: loads, generators, shunts, line capacitances
//! and magnetising branches are neglected, network feeders act through `Z_Q = c·U_n²/S''_kQ`,
//! network transformers carry the correction factor `K_T = 0.95·c_max/(1 + 0.6·x_T)` for
//! maximum currents, and line resistances are taken at the conductor temperature for minimum
//! currents, `R = [1 + 0.004/K·(θ − 20 °C)]·R₂₀` (IEC 60909-0:2016). The only driving voltage
//! is `c·U_n/√3` at the fault location. Instead of sequence networks the faulted node's
//! Thevenin matrix over its conductors (phases, neutral) is taken from the factorised
//! admittance matrix and the fault conditions are solved directly in the conductors
//! (Kersting 2017, *Distribution System Modeling and Analysis*, short-circuit studies in the
//! phase frame): on a transposed three-wire grid this gives the standard's sequence formulas,
//! on a four-wire feeder the return path through the neutral and the earthing as modelled.
//!
//! The peak factor `κ = 1.02 + 0.98·e^(−3R/X)` takes the fault loop's R/X by the standard's
//! equivalent-frequency method (method C): `R/X = (R_c/X_c)·(f_c/f)` with `Z_c` at
//! `f_c = 0.4·f`. The thermal equivalent current is `I_th = I_k''·√(m + n)` with `n = 1` (far
//! from generator) and `m = [e^(4·f·T_k·ln(κ−1)) − 1]/(2·f·T_k·ln(κ−1))`.

use crate::dense::Dense;
use crate::error::{Error, Problem, SolveMethod};
use crate::linalg::{SparseInverse, SparseScratch};
use crate::model::{ElementKind, Id, Model, Terminal};
use crate::network::{self, Mode, Network, Pin, S_BASE, Topology};
use crate::results::Solution;
use crate::solve::{Case, Prepared, Symmetry};
use num_complex::Complex64 as C;

/// Maximum or minimum short-circuit currents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FaultCase {
    /// Maximum currents: `c_max`, `K_T` on network transformers, conductors at 20 °C.
    #[default]
    Max,
    /// Minimum currents: `c_min`, conductors at [`ShortCircuitOptions::temperature_c`].
    Min,
}

impl FaultCase {
    /// `max` or `min`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            FaultCase::Max => "max",
            FaultCase::Min => "min",
        }
    }
}

/// A type of fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaultKind {
    /// The three phases shorted together.
    ThreePhase,
    /// Two phases shorted together.
    TwoPhase,
    /// Two phases shorted together and to earth.
    TwoPhaseEarth,
    /// One phase to earth.
    PhaseEarth,
    /// One phase to the neutral conductor (nodes with a neutral).
    PhaseNeutral,
}

impl FaultKind {
    /// Every kind.
    pub const ALL: [FaultKind; 5] = [
        FaultKind::ThreePhase,
        FaultKind::TwoPhase,
        FaultKind::TwoPhaseEarth,
        FaultKind::PhaseEarth,
        FaultKind::PhaseNeutral,
    ];

    /// `three_phase`, `two_phase`, `two_phase_earth`, `phase_earth` or `phase_neutral`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            FaultKind::ThreePhase => "three_phase",
            FaultKind::TwoPhase => "two_phase",
            FaultKind::TwoPhaseEarth => "two_phase_earth",
            FaultKind::PhaseEarth => "phase_earth",
            FaultKind::PhaseNeutral => "phase_neutral",
        }
    }

    /// The kind of a name given by [`FaultKind::as_str`].
    #[must_use]
    pub fn parse(name: &str) -> Option<FaultKind> {
        FaultKind::ALL.into_iter().find(|k| k.as_str() == name)
    }

    /// Whether the fault connects to earth.
    #[must_use]
    pub const fn earthed(self) -> bool {
        matches!(self, FaultKind::TwoPhaseEarth | FaultKind::PhaseEarth)
    }

    /// The conductor sets the kind can fault, the first being its default.
    fn choices(self) -> Vec<TerminalSet> {
        use Terminal::{A, B, C as Cc, N};
        let sets: &[&[Terminal]] = match self {
            FaultKind::ThreePhase => &[&[A, B, Cc]],
            FaultKind::TwoPhase | FaultKind::TwoPhaseEarth => &[&[B, Cc], &[Cc, A], &[A, B]],
            FaultKind::PhaseEarth => &[&[A], &[B], &[Cc]],
            FaultKind::PhaseNeutral => &[&[A, N], &[B, N], &[Cc, N]],
        };
        sets.iter().map(|s| TerminalSet::of(s)).collect()
    }
}

impl core::fmt::Display for FaultKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A set of conductor terminals, shown as their names in order (`bc`, `an`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TerminalSet(u8);

impl TerminalSet {
    const ORDER: [Terminal; 4] = [Terminal::A, Terminal::B, Terminal::C, Terminal::N];

    /// The set of the given terminals.
    #[must_use]
    pub fn of(terminals: &[Terminal]) -> TerminalSet {
        TerminalSet(terminals.iter().fold(0, |m, &t| m | TerminalSet::bit(t)))
    }

    const fn bit(t: Terminal) -> u8 {
        match t {
            Terminal::A => 1,
            Terminal::B => 2,
            Terminal::C => 4,
            Terminal::N => 8,
        }
    }

    /// The terminals, in the order a, b, c, n.
    pub fn iter(self) -> impl Iterator<Item = Terminal> {
        TerminalSet::ORDER.into_iter().filter(move |&t| self.contains(t))
    }

    /// Whether `t` is in the set.
    #[must_use]
    pub const fn contains(self, t: Terminal) -> bool {
        self.0 & TerminalSet::bit(t) != 0
    }

    /// Number of terminals.
    #[must_use]
    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Whether the set is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl core::fmt::Display for TerminalSet {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.iter().try_for_each(|t| f.write_str(t.as_str()))
    }
}

/// Options of a short-circuit calculation.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortCircuitOptions {
    /// Maximum (default) or minimum currents.
    pub case: FaultCase,
    /// Fault types (default: all).
    pub kinds: Vec<FaultKind>,
    /// Faulted nodes (default `None`: every energized node).
    pub nodes: Option<Vec<Id>>,
    /// Voltage factor `c` for every node and feeder; `None` (default) takes it from the
    /// standard's table by nominal voltage: up to 1 kV 1.10 (max) and 0.95 (min), above 1.10
    /// and 1.00. A low-voltage system with a +6 % tolerance passes 1.05 for the maximum.
    pub voltage_factor: Option<f64>,
    /// Apply the network-transformer correction factor `K_T` to maximum currents (default
    /// true).
    pub transformer_correction: bool,
    /// Conductor temperature for minimum currents, °C (default 20: no correction).
    pub temperature_c: f64,
    /// Fault duration for the thermal equivalent current, s (default 1).
    pub duration_s: f64,
    /// Fault resistance, Ω (default 0): from the joined conductors to earth in an earth
    /// fault, between the conductors of a two-conductor fault, from each phase to the star
    /// point of a three-phase fault.
    pub fault_r_ohm: f64,
    /// Fault reactance, Ω (default 0).
    pub fault_x_ohm: f64,
    /// Worker threads (`None`: all cores). Results do not depend on it.
    pub threads: Option<usize>,
}

impl Default for ShortCircuitOptions {
    fn default() -> Self {
        ShortCircuitOptions {
            case: FaultCase::Max,
            kinds: FaultKind::ALL.to_vec(),
            nodes: None,
            voltage_factor: None,
            transformer_correction: true,
            temperature_c: 20.0,
            duration_s: 1.0,
            fault_r_ohm: 0.0,
            fault_x_ohm: 0.0,
            threads: None,
        }
    }
}

/// Short-circuit currents: one row per node and fault type, the worst case over the
/// possible faulted phases (largest for maximum, smallest for minimum currents).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShortCircuitTable {
    /// Node id.
    pub node: Vec<Id>,
    /// Fault type.
    pub kind: Vec<FaultKind>,
    /// The faulted conductors of the reported case.
    pub terminals: Vec<TerminalSet>,
    /// Initial symmetrical short-circuit current `I_k''` (A), of the faulted phase that is
    /// largest (maximum) or smallest (minimum).
    pub ik: Vec<f64>,
    /// Peak short-circuit current `i_p` (A).
    pub ip: Vec<f64>,
    /// Thermal equivalent short-circuit current `I_th` (A) for the fault duration.
    pub ith: Vec<f64>,
}

impl ShortCircuitTable {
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
    /// The row of a node and fault type.
    #[must_use]
    pub fn row(&self, node: Id, kind: FaultKind) -> Option<usize> {
        (0..self.len()).find(|&k| self.node[k] == node && self.kind[k] == kind)
    }
}

/// One fault: conductors of a node shorted together, and to earth if `earth`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// The faulted node.
    pub node: Id,
    /// The faulted conductors.
    pub terminals: TerminalSet,
    /// Whether the fault point is earthed.
    pub earth: bool,
}

impl Fault {
    /// A fault of the given kind at its default conductors: `abc`, `bc`, `bc` with earth,
    /// `a` to earth, `a` to `n`.
    #[must_use]
    pub fn new(node: Id, kind: FaultKind) -> Fault {
        let terminals = kind.choices().first().copied().unwrap_or_default();
        Fault { node, terminals, earth: kind.earthed() }
    }

    /// A fault between the given conductors.
    #[must_use]
    pub fn between(node: Id, terminals: &[Terminal], earth: bool) -> Fault {
        Fault { node, terminals: TerminalSet::of(terminals), earth }
    }
}

/// One fault solved: the currents into the fault and the grid during it.
#[derive(Clone, Debug)]
pub struct FaultSolution {
    pub(crate) solution: Solution,
    pub(crate) currents: Vec<(Terminal, C)>,
    pub(crate) ik: f64,
    pub(crate) ip: f64,
    pub(crate) ith: f64,
}

impl FaultSolution {
    /// The node, branch, conductor and appliance tables during the fault (method
    /// `short_circuit`). Loads and generators are not part of the short-circuit model; the
    /// appliance table lists the sources.
    #[must_use]
    pub fn solution(&self) -> &Solution {
        &self.solution
    }
    /// Per faulted conductor, the complex current from the grid into the fault (A).
    #[must_use]
    pub fn currents(&self) -> &[(Terminal, C)] {
        &self.currents
    }
    /// `I_k''` (A): the largest faulted phase current.
    #[must_use]
    pub fn ik(&self) -> f64 {
        self.ik
    }
    /// `i_p` (A).
    #[must_use]
    pub fn ip(&self) -> f64 {
        self.ip
    }
    /// `I_th` (A).
    #[must_use]
    pub fn ith(&self) -> f64 {
        self.ith
    }
}

/// The equivalent frequency over the system frequency for the peak factor (method C).
const EQUIVALENT_FREQUENCY: f64 = 0.4;

/// The voltage factor of the standard's table by nominal voltage.
fn table_c(u_rated: f64, case: FaultCase) -> f64 {
    match (case, u_rated <= 1000.0) {
        (FaultCase::Max, _) => 1.10,
        (FaultCase::Min, true) => 0.95,
        (FaultCase::Min, false) => 1.00,
    }
}

impl ShortCircuitOptions {
    fn c(&self, u_rated: f64) -> f64 {
        self.voltage_factor.unwrap_or_else(|| table_c(u_rated, self.case))
    }

    /// Every problem of the options, for a grid.
    fn problems(&self, model: &Model) -> Vec<Problem> {
        let mut problems = Vec::new();
        let mut field = |name: &'static str, ok: bool, message: String, fix: &str| {
            if !ok {
                problems.push(Problem::new(
                    ElementKind::Grid,
                    None,
                    Some(name),
                    "out_of_range",
                    message,
                    fix,
                ));
            }
        };
        field(
            "kinds",
            !self.kinds.is_empty(),
            "no fault type given".into(),
            "give at least one fault type, or the default (all)",
        );
        if let Some(c) = self.voltage_factor {
            field(
                "voltage_factor",
                c.is_finite() && (0.8..=1.2).contains(&c),
                format!("voltage factor {c} is outside 0.8 to 1.2"),
                "give c from the voltage-factor table of IEC 60909-0, e.g. 1.05 or 1.10 for maximum, 0.95 or 1.00 for minimum",
            );
        }
        field(
            "temperature_c",
            self.temperature_c.is_finite() && self.temperature_c >= -273.15,
            format!("conductor temperature {} °C is not a temperature", self.temperature_c),
            "give the conductor temperature at the end of the fault in °C, e.g. 80",
        );
        field(
            "duration_s",
            self.duration_s.is_finite() && self.duration_s > 0.0,
            format!("fault duration {} s is not positive", self.duration_s),
            "give the fault duration in seconds, e.g. 1",
        );
        for (name, v) in [("fault_r_ohm", self.fault_r_ohm), ("fault_x_ohm", self.fault_x_ohm)] {
            field(
                name,
                v.is_finite() && v >= 0.0,
                format!("fault impedance {v} Ω is negative or not a number"),
                "give a fault impedance of zero or more, in Ω",
            );
        }
        for &id in self.nodes.iter().flatten() {
            if !model.nodes.iter().any(|n| n.id == id) {
                problems.push(Problem::new(
                    ElementKind::Node,
                    Some(id),
                    None,
                    "unknown_node",
                    format!("node {id} does not exist"),
                    "give the id of a node of the grid",
                ));
            }
        }
        problems
    }

    /// The short-circuit model of a grid, with every reactance scaled by `scale` (1, or the
    /// equivalent frequency ratio).
    fn model(&self, model: &Model, scale: f64) -> Model {
        let mut m = model.clone();
        m.loads.clear();
        m.generators.clear();
        m.shunts.clear();
        m.measurements.clear();
        m.regulators.clear();
        let max = self.case == FaultCase::Max;
        let warm = if max { 1.0 } else { 1.0 + 0.004 * (self.temperature_c - 20.0) };
        let u_of = |id: Id| model.nodes.iter().find(|n| n.id == id).map_or(400.0, |n| n.u_rated.0);
        for l in &mut m.lines {
            if let Some(s) = l.sequence.as_mut() {
                s.r1.0 *= warm;
                s.x1.0 *= scale;
                if let Some(r0) = s.r0.as_mut() {
                    r0.0 *= warm;
                }
                if let Some(x0) = s.x0.as_mut() {
                    x0.0 *= scale;
                }
                s.c1.0 = 0.0;
                s.c0.0 = 0.0;
            }
            if let Some(p) = l.matrix.as_mut() {
                p.r_ohm.iter_mut().flatten().for_each(|r| *r *= warm);
                p.x_ohm.iter_mut().flatten().for_each(|x| *x *= scale);
                p.c_f = None;
            }
        }
        let c_max = self.voltage_factor.unwrap_or(1.10);
        for t in &mut m.transformers {
            t.i0 = 0.0;
            t.p0.0 = 0.0;
            let r = t.pk.0 / t.sn.0;
            let mut x = (t.uk * t.uk - r * r).max(0.0).sqrt();
            if max && self.transformer_correction {
                let k = 0.95 * c_max / (1.0 + 0.6 * x);
                t.pk.0 *= k;
                x *= k;
            }
            let r = t.pk.0 / t.sn.0;
            t.uk = (r * r + (x * scale) * (x * scale)).sqrt();
            t.earthing_from.x.0 *= scale;
            t.earthing_to.x.0 *= scale;
        }
        for n in &mut m.nodes {
            for z in n.earthing.values_mut() {
                z.x.0 *= scale;
            }
        }
        for s in &mut m.sources {
            let u = u_of(s.node);
            // Z_Q = c·U²/S''_kQ, then the reactance scaled.
            let z = self.c(u) * u * u / s.sk.0;
            let x = z / (1.0 + s.rx_ratio * s.rx_ratio).sqrt();
            let r = s.rx_ratio * x;
            let x = x * scale;
            s.sk.0 = u * u / (r * r + x * x).sqrt();
            s.rx_ratio = r / x;
            s.u_ref_pu = 1.0;
        }
        m
    }
}

/// A short-circuit model assembled and factorised, with its no-load state.
struct Engine {
    model: Model,
    topology: Topology,
    prep: Prepared,
    case: Case,
    v0: Vec<C>,
    inverse: SparseInverse,
}

impl Engine {
    fn new(model: Model) -> Result<Engine, Error> {
        let topology = Topology::new(&model);
        let net = network::build(&model, &topology, Mode::Asymmetric)?;
        let prep = Prepared::new(net);
        let case = Case::base(&prep.network, &model);
        let mut v0 = case.b.clone();
        let factor = prep.factor().ok_or_else(|| {
            Error::invalid(Problem::new(
                ElementKind::Grid,
                None,
                None,
                "no_fault_path",
                "the short-circuit model of the grid is singular",
                "connect every energized part of the grid to a source through closed branches",
            ))
        })?;
        factor.solve_vec(&mut v0);
        let inverse = factor.sparse_inverse();
        Ok(Engine { model, topology, prep, case, v0, inverse })
    }

    fn net(&self) -> &Network {
        &self.prep.network
    }

    /// Solve for one column of `Y⁻¹` into `x`.
    fn column(&self, pin: usize, x: &mut Vec<C>) {
        x.clear();
        x.resize(self.prep.size(), C::new(0.0, 0.0));
        x[pin] = C::new(1.0, 0.0);
        if let Some(f) = self.prep.factor() {
            f.solve_vec(x);
        }
    }
}

/// The conductors of a node as the network sees them.
struct Site {
    node: Id,
    base: f64,
    terminals: Vec<(Terminal, Pin)>,
}

fn site(net: &Network, node: Id) -> Option<Site> {
    let rows: Vec<_> = net.rows.iter().filter(|r| r.node == node).collect();
    let first = rows.first()?;
    if !first.energized {
        return None;
    }
    Some(Site { node, base: first.base, terminals: rows.iter().map(|r| (r.terminal, r.pin)).collect() })
}

/// The Thevenin matrix of a site's conductors (per unit): their entries of `Y⁻¹`, zero for
/// a conductor held at a fixed voltage.
fn thevenin(engine: &Engine, site: &Site, scratch: &mut SparseScratch) -> Dense {
    let m = site.terminals.len();
    let free: Vec<(usize, usize)> = site
        .terminals
        .iter()
        .enumerate()
        .filter_map(|(k, &(_, pin))| if let Pin::Free(p) = pin { Some((k, p)) } else { None })
        .collect();
    let pins: Vec<usize> = free.iter().map(|&(_, p)| p).collect();
    let block = engine.inverse.block(&pins, scratch);
    let mut z = Dense::zeros(m, m);
    for (a, &(i, _)) in free.iter().enumerate() {
        for (b, &(j, _)) in free.iter().enumerate() {
            z.set(i, j, block[a * free.len() + b]);
        }
    }
    z
}

/// The full columns of `Y⁻¹` of a site's conductors (empty for a fixed conductor).
fn columns(engine: &Engine, site: &Site) -> Vec<Vec<C>> {
    let mut x = Vec::new();
    site.terminals
        .iter()
        .map(|&(_, pin)| match pin {
            Pin::Free(p) => {
                engine.column(p, &mut x);
                x.clone()
            }
            _ => Vec::new(),
        })
        .collect()
}

/// The pre-fault voltages of a site's conductors: the no-load state scaled to `c` (per unit).
fn prefault(engine: &Engine, site: &Site, c: f64) -> Option<Vec<C>> {
    let volt = |pin: Pin| match pin {
        Pin::Free(i) => engine.v0.get(i).copied().unwrap_or_default(),
        Pin::Fixed(i) => engine.case.fixed.get(i).copied().unwrap_or_default(),
        _ => C::new(0.0, 0.0),
    };
    let phases: Vec<f64> = site
        .terminals
        .iter()
        .filter(|(t, _)| t.phase_index().is_some())
        .map(|&(_, p)| volt(p).norm())
        .collect();
    let mean = phases.iter().sum::<f64>() / phases.len().max(1) as f64;
    (mean.is_finite() && mean > 1e-9)
        .then(|| site.terminals.iter().map(|&(_, p)| volt(p) * (c / mean)).collect())
}

/// Currents into the fault (per unit) of the conductors `idx` of a Thevenin matrix `z`:
/// `(Z_TT + Z_c)·I + V_s = E_T`, with `V_s = Z_e·ΣI` when earthed, else `ΣI = 0`. The fault
/// impedance `Z_f` lies where the textbook fault models put it (Grainger & Stevenson 1994,
/// *Power System Analysis*, unsymmetrical faults): an earth fault joins its conductors and
/// earths them through `Z_e = Z_f`; two conductors meet through `Z_f` (`Z_c = Z_f/2` each);
/// three or more meet at a star point through `Z_c = Z_f` each.
fn fault_currents(z: &Dense, e: &[C], idx: &[usize], zf: C, earth: bool) -> Option<Vec<C>> {
    let m = idx.len();
    let (zc, ze) = match (earth, m) {
        (true, _) => (C::new(0.0, 0.0), zf),
        (false, 2) => (zf * 0.5, C::new(0.0, 0.0)),
        (false, _) => (zf, C::new(0.0, 0.0)),
    };
    let one = C::new(1.0, 0.0);
    let mut a = Dense::zeros(m + 1, m + 1);
    for (r, &i) in idx.iter().enumerate() {
        for (s, &j) in idx.iter().enumerate() {
            a.set(r, s, z.get(i, j));
        }
        a.add(r, r, zc);
        a.set(r, m, one);
        a.set(m, r, if earth { -ze } else { one });
    }
    a.set(m, m, if earth { one } else { C::new(0.0, 0.0) });
    let inv = a.inverse()?;
    let currents: Vec<C> =
        (0..m).map(|r| idx.iter().enumerate().map(|(s, &i)| inv.get(r, s) * e[i]).sum()).collect();
    currents.iter().all(|c| c.re.is_finite() && c.im.is_finite()).then_some(currents)
}

/// `κ` from the fault loop impedance at the equivalent frequency (method C).
fn kappa(e_loop: C, i_c: C) -> f64 {
    let z = e_loop / i_c;
    let rx = if z.im > 0.0 { z.re / z.im * EQUIVALENT_FREQUENCY } else { f64::INFINITY };
    1.02 + 0.98 * (-3.0 * rx).exp()
}

/// `I_th/I_k'' = √(m + n)` with `n = 1`.
fn thermal(kappa: f64, frequency: f64, duration: f64) -> f64 {
    let l = (kappa - 1.0).ln();
    let a = frequency * duration * l;
    let m = if a.abs() < 1e-12 { 2.0 } else { ((4.0 * a).exp() - 1.0) / (2.0 * a) };
    (m + 1.0).sqrt()
}

/// One evaluated fault at a site.
struct Evaluated {
    terminals: TerminalSet,
    /// Index into the site's conductors per faulted conductor.
    idx: Vec<usize>,
    currents: Vec<C>,
    /// The reported conductor (position in `idx`) and its current magnitude (A).
    reported: usize,
    ik: f64,
}

fn evaluate(
    z: &Dense,
    e: &[C],
    site: &Site,
    set: TerminalSet,
    earth: bool,
    zf: C,
    case: FaultCase,
) -> Result<Option<Evaluated>, Error> {
    let idx: Vec<usize> =
        set.iter().filter_map(|t| site.terminals.iter().position(|&(x, _)| x == t)).collect();
    if idx.len() != set.len() {
        return Ok(None);
    }
    let currents = fault_currents(z, e, &idx, zf, earth).ok_or_else(|| no_path(site.node))?;
    let unit = S_BASE / site.base;
    let phase = |k: usize| site.terminals[idx[k]].0.phase_index().is_some();
    let mut best: Option<(usize, f64)> = None;
    for (k, i) in currents.iter().enumerate() {
        if !phase(k) {
            continue;
        }
        let a = i.norm() * unit;
        let better = best.is_none_or(|(_, b)| beats(a, b, case));
        if better {
            best = Some((k, a));
        }
    }
    let Some((reported, ik)) = best else { return Ok(None) };
    if !(ik.is_finite() && ik > 0.0) {
        return Err(no_path(site.node));
    }
    Ok(Some(Evaluated { terminals: set, idx, currents, reported, ik }))
}

/// Whether current `a` is worse than `b` for the case; currents within rounding (1e-9
/// relative) tie, and a tie keeps the earlier choice.
fn beats(a: f64, b: f64, case: FaultCase) -> bool {
    match case {
        FaultCase::Max => a > b * (1.0 + 1e-9),
        FaultCase::Min => a < b * (1.0 - 1e-9),
    }
}

fn no_path(node: Id) -> Error {
    Error::invalid(Problem::new(
        ElementKind::Node,
        Some(node),
        None,
        "no_fault_path",
        format!("a fault at node {node} has no current path in the short-circuit model"),
        "connect the node to a source through closed branches, and earth a neutral that should carry fault current",
    ))
}

/// The two engines of a calculation: at the system frequency and at the equivalent one.
pub(crate) struct ShortCircuit<'a> {
    options: &'a ShortCircuitOptions,
    main: Engine,
    equivalent: Engine,
    frequency: f64,
}

impl<'a> ShortCircuit<'a> {
    pub(crate) fn new(model: &Model, options: &'a ShortCircuitOptions) -> Result<ShortCircuit<'a>, Error> {
        let problems = options.problems(model);
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        Ok(ShortCircuit {
            options,
            main: Engine::new(options.model(model, 1.0))?,
            equivalent: Engine::new(options.model(model, EQUIVALENT_FREQUENCY))?,
            frequency: model.frequency_hz,
        })
    }

    fn zf(&self, base: f64) -> C {
        C::new(self.options.fault_r_ohm, self.options.fault_x_ohm) * S_BASE / (base * base)
    }

    /// `i_p` and `I_th` of an evaluated fault.
    fn peak(
        &self,
        site: &Site,
        z_c: &Dense,
        e: &[C],
        fault: &Evaluated,
        earth: bool,
    ) -> Result<(f64, f64), Error> {
        let zf = self.zf(site.base);
        let zf = C::new(zf.re, zf.im * EQUIVALENT_FREQUENCY);
        let i_c = fault_currents(z_c, e, &fault.idx, zf, earth).ok_or_else(|| no_path(site.node))?;
        let star = if earth {
            C::new(0.0, 0.0)
        } else {
            fault.idx.iter().map(|&i| e[i]).sum::<C>() / fault.idx.len() as f64
        };
        let k = fault.reported;
        let kappa = kappa(e[fault.idx[k]] - star, i_c[k]);
        let ip = kappa * 2f64.sqrt() * fault.ik;
        let ith = fault.ik * thermal(kappa, self.frequency, self.options.duration_s);
        Ok((ip, ith))
    }

    /// The table over the requested nodes.
    pub(crate) fn table(&self) -> Result<ShortCircuitTable, Error> {
        let net = self.main.net();
        let nodes: Vec<Id> = match &self.options.nodes {
            Some(list) => list.clone(),
            None => self.main.model.nodes.iter().map(|n| n.id).collect(),
        };
        let rows = crate::solve::batch::par_blocks(nodes.len(), self.options.threads, |range| {
            let mut scratch = SparseScratch::default();
            nodes[range].iter().map(|&id| self.node_rows(net, id, &mut scratch)).collect()
        });
        let mut table = ShortCircuitTable::default();
        for rows in rows {
            for (node, kind, terminals, ik, ip, ith) in rows? {
                table.node.push(node);
                table.kind.push(kind);
                table.terminals.push(terminals);
                table.ik.push(ik);
                table.ip.push(ip);
                table.ith.push(ith);
            }
        }
        Ok(table)
    }

    #[allow(clippy::type_complexity)]
    fn node_rows(
        &self,
        net: &Network,
        node: Id,
        scratch: &mut SparseScratch,
    ) -> Result<Vec<(Id, FaultKind, TerminalSet, f64, f64, f64)>, Error> {
        let Some(site) = site(net, node) else { return Ok(Vec::new()) };
        let c = self.options.c(site.base * 3f64.sqrt());
        let e = prefault(&self.main, &site, c).ok_or_else(|| no_path(node))?;
        let z = thevenin(&self.main, &site, scratch);
        let z_c = thevenin(&self.equivalent, &site, scratch);
        let zf = self.zf(site.base);
        let mut rows = Vec::new();
        for &kind in &self.options.kinds {
            let mut best: Option<Evaluated> = None;
            for set in kind.choices() {
                let Some(f) = evaluate(&z, &e, &site, set, kind.earthed(), zf, self.options.case)? else {
                    continue;
                };
                let better = best.as_ref().is_none_or(|b| beats(f.ik, b.ik, self.options.case));
                if better {
                    best = Some(f);
                }
            }
            if let Some(f) = best {
                let (ip, ith) = self.peak(&site, &z_c, &e, &f, kind.earthed())?;
                rows.push((node, kind, f.terminals, f.ik, ip, ith));
            }
        }
        Ok(rows)
    }

    /// One fault in detail.
    pub(crate) fn fault(&self, fault: &Fault) -> Result<FaultSolution, Error> {
        let model = &self.main.model;
        let net = self.main.net();
        let mut problems = Vec::new();
        let node = model.nodes.iter().find(|n| n.id == fault.node);
        match node {
            None => problems.push(Problem::new(
                ElementKind::Node,
                Some(fault.node),
                None,
                "unknown_node",
                format!("node {} does not exist", fault.node),
                "give the id of a node of the grid",
            )),
            Some(n) => {
                for t in fault.terminals.iter() {
                    if !n.terminals.contains(&t) {
                        problems.push(Problem::new(
                            ElementKind::Node,
                            Some(n.id),
                            Some("terminals"),
                            "missing_terminal",
                            format!("node {} has no terminal {t} to fault", n.id),
                            "fault a terminal the node has",
                        ));
                    }
                }
                if fault.terminals.is_empty() || (!fault.earth && fault.terminals.len() < 2) {
                    problems.push(Problem::new(
                        ElementKind::Node,
                        Some(n.id),
                        Some("terminals"),
                        "no_fault_loop",
                        format!("a fault of '{}' without earth closes no loop", fault.terminals),
                        "fault two or more conductors, or one or more to earth",
                    ));
                }
            }
        }
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        let site = site(net, fault.node).ok_or_else(|| {
            Error::invalid(Problem::new(
                ElementKind::Node,
                Some(fault.node),
                None,
                "not_energized",
                format!("node {} is not connected to a source", fault.node),
                "fault an energized node",
            ))
        })?;
        let c = self.options.c(site.base * 3f64.sqrt());
        let e = prefault(&self.main, &site, c).ok_or_else(|| no_path(fault.node))?;
        let mut scratch = SparseScratch::default();
        let z = thevenin(&self.main, &site, &mut scratch);
        let z_c = thevenin(&self.equivalent, &site, &mut scratch);
        let columns = columns(&self.main, &site);
        let evaluated =
            evaluate(&z, &e, &site, fault.terminals, fault.earth, self.zf(site.base), FaultCase::Max)?
                .ok_or_else(|| no_path(fault.node))?;
        let (ip, ith) = self.peak(&site, &z_c, &e, &evaluated, fault.earth)?;

        // The state: the scaled no-load voltages plus the change the fault currents cause.
        let scale = e
            .iter()
            .zip(&site.terminals)
            .find_map(|(&ev, &(_, p))| match p {
                Pin::Free(i) if self.main.v0[i].norm() > 0.0 => Some((ev / self.main.v0[i]).norm()),
                _ => None,
            })
            .unwrap_or(1.0);
        let mut v: Vec<C> = self.main.v0.iter().map(|&v| v * scale).collect();
        for (&i, current) in evaluated.idx.iter().zip(&evaluated.currents) {
            if let Some(col) = columns.get(i).filter(|c| !c.is_empty()) {
                for (vk, zk) in v.iter_mut().zip(col) {
                    *vk -= zk * current;
                }
            }
        }
        let mut case = self.main.case.clone();
        case.fixed.iter_mut().for_each(|f| *f *= scale);
        let t = crate::results::tables(net, model, &self.main.topology, &case, &v);
        let unit = S_BASE / site.base;
        Ok(FaultSolution {
            solution: Solution {
                symmetry: Symmetry::Asymmetric,
                method: SolveMethod::ShortCircuit,
                iterations: 0,
                residuals: Vec::new(),
                tolerance: 0.0,
                nodes: t.nodes,
                branches: t.branches,
                conductors: t.conductors,
                appliances: t.appliances,
                connections: t.connections,
                regulators: crate::regulate::RegulatorTable::default(),
                losses: t.losses,
            },
            currents: evaluated
                .idx
                .iter()
                .zip(&evaluated.currents)
                .map(|(&i, &current)| (site.terminals[i].0, current * unit))
                .collect(),
            ik: evaluated.ik,
            ip,
            ith,
        })
    }
}
