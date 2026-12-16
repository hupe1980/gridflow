//! Short-circuit currents by the equivalent voltage source method of IEC 60909-0:2016, in the
//! phase frame.
//!
//! The grid becomes its short-circuit model: loads, generators (but for the units below),
//! shunts, line capacitances and magnetising branches are neglected, network feeders act through `Z_Q = c·U_n²/S''_kQ`,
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
//!
//! Loads and generators with a [`ShortCircuitModel`] contribute:
//! - A converter is a current source `k·I_r` of the positive-sequence system without internal
//!   impedance (IEC 60909-0:2016, 3.25 to 3.27). It adds `Σ_j (Z_ij/Z_ii)·k·I_r,j` to the
//!   fault current (Thurner & Braun 2018, arXiv:1802.01502, eq. 12 and 13), here through the
//!   conductors' fault equations. Magnitudes are added: a fault current is linear in each
//!   source current, so the sum is the largest current any angles of the converters give.
//! - A synchronous machine acts through `K_G·(R_G + jX_d'')` with
//!   `K_G = (U_n/U_rG)·c_max/(1 + x_d''·sin φ_rG)`, an asynchronous one through
//!   `Z_M = U_rM²/(S_rM·I_LR/I_rM)` (IEC 60909-0:2016, 6.6 and 6.10). The star point is not
//!   earthed: the impedance is that of the positive and negative sequence, and no
//!   zero-sequence current flows. The peak factor takes the fictitious resistance
//!   `R_Gf = 0.05`, `0.07` or `0.15·X_d''` of a synchronous machine (8.1).
//! - Minimum currents leave converters and asynchronous machines out and take `K_G = 1`
//!   (7.1).
//!
//! The peak current is `i_p = √2·(κ·I_source + I_converters)`: a converter limits its current
//! to its amplitude (Gomes Guerreiro et al. 2023, IEEE Access 11, eq. 2).

use crate::dense::Dense;
use crate::error::{Error, Problem, SolveMethod};
use crate::lu::{SparseInverse, SparseScratch};
use crate::math;
use crate::model::{Connection, ElementKind, Id, Model, PowerSpec, ShortCircuitModel, Shunt, Terminal};
use crate::network::{self, IdMap, Mode, Network, Pin, S_BASE, Topology};
use crate::results::Solution;
use crate::solve::{Case, Prepared, Symmetry};
use crate::units::Siemens;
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

    /// Whether the fault can carry zero-sequence current: through earth or the neutral.
    pub(crate) const fn zero_sequence(self) -> bool {
        self.earthed() || matches!(self, FaultKind::PhaseNeutral)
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
    /// standard's table by nominal voltage: up to 1 kV by
    /// [`ShortCircuitOptions::lv_tolerance_percent`], above 1.10 (max) and 1.00 (min).
    pub voltage_factor: Option<f64>,
    /// Voltage tolerance of the low-voltage system in percent: 10 (default) for `c` = 1.10
    /// (max) and 0.90 (min), or 6 for 1.05 and 0.95.
    pub lv_tolerance_percent: u8,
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
            lv_tolerance_percent: 10,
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
    /// Resistance `R_k` (Ω) of the fault impedance ([`FaultSolution::zk`]).
    pub rk: Vec<f64>,
    /// Reactance `X_k` (Ω) of the fault impedance.
    pub xk: Vec<f64>,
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
    pub(crate) zk: C,
}

impl FaultSolution {
    /// The node, branch, conductor and appliance tables during the fault (method
    /// `short_circuit`). The appliance table lists the sources and the loads and generators
    /// that contribute, converters at the angles that give the reported current.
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
    /// The impedance `Z_k` (Ω) that limits the reported current, the fault impedance
    /// included and converters left out: `c·U_n/√3` over the current of an earth, three-phase
    /// or phase-to-neutral fault, half the voltage between the conductors over the current of
    /// a two-phase one. On a transposed grid this is `Z_1` (three-phase, two-phase) and
    /// `(2·Z_1 + Z_0)/3` (phase to earth).
    #[must_use]
    pub fn zk(&self) -> C {
        self.zk
    }
}

/// The equivalent frequency over the system frequency for the peak factor (method C).
const EQUIVALENT_FREQUENCY: f64 = 0.4;

/// The voltage factor of the standard's table by nominal voltage and low-voltage tolerance
/// (IEC 60909-0:2016, table 1).
fn table_c(u_rated: f64, case: FaultCase, lv_tolerance_percent: u8) -> f64 {
    match (case, u_rated <= 1000.0, lv_tolerance_percent) {
        (FaultCase::Max, true, 6) => 1.05,
        (FaultCase::Max, _, _) => 1.10,
        (FaultCase::Min, true, 6) => 0.95,
        (FaultCase::Min, true, _) => 0.90,
        (FaultCase::Min, false, _) => 1.00,
    }
}

impl ShortCircuitOptions {
    fn c(&self, u_rated: f64) -> f64 {
        self.c_of(u_rated, self.case)
    }

    fn c_of(&self, u_rated: f64, case: FaultCase) -> f64 {
        self.voltage_factor.unwrap_or_else(|| table_c(u_rated, case, self.lv_tolerance_percent))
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
                "give c from the voltage-factor table of IEC 60909-0, e.g. 1.05 or 1.10 for maximum, 0.90 or 1.00 for minimum",
            );
        }
        field(
            "lv_tolerance_percent",
            matches!(self.lv_tolerance_percent, 6 | 10),
            format!("low-voltage tolerance {} % is neither 6 nor 10", self.lv_tolerance_percent),
            "give 10 for a tolerance of ±10 %, 6 for ±6 %",
        );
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
    /// equivalent frequency ratio). The units that contribute stay as elements without power.
    /// Without `zero`, for faults that carry no zero-sequence current, a line without
    /// zero-sequence impedance takes its positive-sequence one, which no result depends on.
    fn model(&self, model: &Model, scale: f64, zero: bool) -> Model {
        let mut m = model.clone();
        for l in m.loads.iter_mut().chain(&mut m.generators) {
            l.p = PowerSpec::Total(0.0);
            l.q = PowerSpec::Total(0.0);
            l.control = None;
            if !matches!(l.short_circuit, Some(ShortCircuitModel::Converter { .. })) {
                l.connection = Connection::Wye;
            }
        }
        let min = self.case == FaultCase::Min;
        let feeds = |l: &crate::model::Load| {
            l.status
                && l.short_circuit.is_some_and(|s| !min || matches!(s, ShortCircuitModel::Synchronous { .. }))
        };
        m.loads.retain(feeds);
        m.generators.retain(feeds);
        m.shunts.clear();
        m.measurements.clear();
        m.regulators.clear();
        let max = self.case == FaultCase::Max;
        let warm = if max { 1.0 } else { 1.0 + 0.004 * (self.temperature_c - 20.0) };
        let u_of = |id: Id| model.nodes.iter().find(|n| n.id == id).map_or(400.0, |n| n.u_rated.0);
        for l in &mut m.lines {
            if let Some(s) = l.sequence.as_mut() {
                if !zero && (s.r0.is_none() || s.x0.is_none()) {
                    (s.r0, s.x0) = (Some(s.r1), Some(s.x1));
                }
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
        for t in &mut m.transformers {
            t.i0 = 0.0;
            t.p0.0 = 0.0;
            let r = t.pk.0 / t.sn.0;
            let mut x = (t.uk * t.uk - r * r).max(0.0).sqrt();
            if max && self.transformer_correction {
                let k = 0.95 * self.c(t.u1.0.min(t.u2.0)) / (1.0 + 0.6 * x);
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

/// A unit that contributes to the fault current.
struct Unit {
    /// Its injections (one per phase connection) in the network.
    connections: core::ops::Range<usize>,
    /// Its current source per connection (per unit), or its admittance (per unit).
    feed: Feed,
}

enum Feed {
    Source(Vec<C>),
    Machine(C),
}

/// The machines of a short-circuit model as positive- and negative-sequence admittances to
/// the no-load voltage, every reactance scaled by `scale`.
fn machines(options: &ShortCircuitOptions, m: &Model, scale: f64) -> Vec<Shunt> {
    let rated: IdMap<Id, f64> = m.nodes.iter().map(|n| (n.id, n.u_rated.0)).collect();
    let units = m.loads.iter().chain(&m.generators);
    units
        .filter_map(|l| {
            let u_n = *rated.get(&l.node)?;
            let s = l.sn?.0;
            let (r, x) = match l.short_circuit? {
                ShortCircuitModel::Converter { .. } => return None,
                ShortCircuitModel::Synchronous { xdss_pu, rx, cos_phi, u_rated } => {
                    let u = u_rated.map_or(u_n, |u| u.0);
                    let k = if options.case == FaultCase::Max {
                        let sin_phi = (1.0 - cos_phi * cos_phi).max(0.0).sqrt();
                        u_n / u * options.c(u_n) / (1.0 + xdss_pu * sin_phi)
                    } else {
                        1.0
                    };
                    // The peak factor's model (scaled reactances) takes the fictitious R_Gf.
                    let rx = match (scale < 1.0, u <= 1000.0, s < 100e6) {
                        (false, _, _) => rx,
                        (true, true, _) => 0.15,
                        (true, false, true) => 0.07,
                        (true, false, false) => 0.05,
                    };
                    let x = k * xdss_pu * u * u / s;
                    (rx * x, x)
                }
                ShortCircuitModel::Asynchronous { lrc_pu, rx, u_rated } => {
                    let u = u_rated.map_or(u_n, |u| u.0);
                    let x = u * u / (s * lrc_pu) / (1.0 + rx * rx).sqrt();
                    (rx * x, x)
                }
            };
            let y = C::new(r, x * scale).inv();
            Some(Shunt {
                id: l.id,
                node: l.node,
                status: true,
                g1: Siemens(y.re),
                b1: Siemens(y.im),
                g0: Some(Siemens(0.0)),
                b0: Some(Siemens(0.0)),
            })
        })
        .collect()
}

/// A short-circuit model assembled and factorised, with its no-load state.
struct Engine {
    model: Model,
    topology: Topology,
    /// The grid without machines: its state without a fault is the no-load state.
    prep: Prepared,
    /// The grid with its machines' admittances, where it has any.
    loaded: Option<Prepared>,
    case: Case,
    v0: Vec<C>,
    inverse: SparseInverse,
    units: Vec<Unit>,
}

impl Engine {
    fn new(model: Model, shunts: Vec<Shunt>) -> Result<Engine, Error> {
        let topology = Topology::new(&model);
        let net = network::build(&model, &topology, Mode::Asymmetric)?;
        let prep = Prepared::new(net);
        let case = Case::base(&prep.network, &model);
        let mut v0 = case.b.clone();
        let singular = || {
            Error::invalid(Problem::new(
                ElementKind::Grid,
                None,
                None,
                "no_fault_path",
                "the short-circuit model of the grid is singular",
                "connect every energized part of the grid to a source through closed branches",
            ))
        };
        prep.factor().ok_or_else(singular)?.solve(&mut v0);
        let units = units(&model, &prep.network, &case, &v0, &shunts);
        let loaded = if shunts.is_empty() {
            None
        } else {
            let model = Model { shunts, ..model.clone() };
            Some(Prepared::new(network::build(&model, &topology, Mode::Asymmetric)?))
        };
        let inverse = loaded.as_ref().unwrap_or(&prep).factor().ok_or_else(singular)?.sparse_inverse();
        Ok(Engine { model, topology, prep, loaded, case, v0, inverse, units })
    }

    fn net(&self) -> &Network {
        &self.prep.network
    }

    /// Voltages of free pins from the currents into them, with every source and machine EMF
    /// shorted: `x ← Y⁻¹·x`.
    fn solve(&self, x: &mut [C]) {
        if let Some(f) = self.loaded.as_ref().unwrap_or(&self.prep).factor() {
            f.solve(x);
        }
    }

    /// The converters and their currents per connection (per unit).
    fn converters(&self) -> impl Iterator<Item = (&Unit, &[C])> {
        self.units.iter().filter_map(|u| match &u.feed {
            Feed::Source(i) => Some((u, i.as_slice())),
            Feed::Machine(_) => None,
        })
    }
}

/// The contributing units of a network. A converter's currents are the positive-sequence set
/// in phase with its no-load voltage; a unit on fewer than three phases takes the direction of
/// each connection's own voltage.
fn units(model: &Model, net: &Network, case: &Case, v0: &[C], shunts: &[Shunt]) -> Vec<Unit> {
    let a = math::polar(1.0, 2.0 * core::f64::consts::FRAC_PI_3);
    let data: std::collections::HashMap<Id, &crate::model::Load> =
        model.loads.iter().chain(&model.generators).map(|l| (l.id, l)).collect();
    let machines: std::collections::HashMap<Id, &Shunt> = shunts.iter().map(|s| (s.id, s)).collect();
    let volt = |p| crate::solve::pin_voltage(p, v0, &case.fixed);
    let mut out = Vec::new();
    for unit in net.appliances.iter().filter(|u| u.energized && !u.injections.is_empty()) {
        let Some((l, sn)) = data.get(&unit.id).and_then(|l| Some((l, l.sn?.0))) else { continue };
        let Some(injections) = net.injections.get(unit.injections.clone()) else { continue };
        let feed = match l.short_circuit {
            Some(ShortCircuitModel::Converter { k }) => {
                let turn = |at: Terminal| a.powu(at.phase_index().unwrap_or(0) as u32);
                let across: Vec<C> = injections.iter().map(|j| volt(j.from) - volt(j.to)).collect();
                let set: C = injections.iter().zip(&across).map(|(j, u)| u * turn(j.at.0)).sum();
                let direction = |u: C| if math::abs(u) > 0.0 { u / math::abs(u) } else { C::new(0.0, 0.0) };
                let n = injections.len() as f64;
                Feed::Source(
                    injections
                        .iter()
                        .zip(&across)
                        .map(|(j, &u)| {
                            let u = if injections.len() == 3 { set * turn(j.at.0).conj() } else { u };
                            direction(u) * (k * sn / (n * S_BASE * j.vn))
                        })
                        .collect(),
                )
            }
            Some(_) => {
                let Some(shunt) = machines.get(&unit.id) else { continue };
                let base = model.nodes.iter().find(|n| n.id == unit.node).map_or(1.0, |n| n.u_rated.0);
                Feed::Machine(C::new(shunt.g1.0, shunt.b1.0) * (base * base / 3.0 / S_BASE))
            }
            None => continue,
        };
        out.push(Unit { connections: unit.injections.clone(), feed });
    }
    out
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

/// Per converter, the voltages (per unit) its currents cause at a site's conductors with the
/// sources shorted. `Y` is symmetric in the phase frame, so one solve per conductor serves
/// every converter.
fn raised(engine: &Engine, site: &Site) -> Vec<Vec<C>> {
    let mut out: Vec<Vec<C>> =
        engine.converters().map(|_| vec![C::new(0.0, 0.0); site.terminals.len()]).collect();
    if out.is_empty() {
        return out;
    }
    let net = engine.net();
    let mut x = Vec::new();
    for (k, &(_, pin)) in site.terminals.iter().enumerate() {
        let Pin::Free(p) = pin else { continue };
        x.clear();
        x.resize(engine.prep.size(), C::new(0.0, 0.0));
        x[p] = C::new(1.0, 0.0);
        engine.solve(&mut x);
        let z = |pin: Pin| if let Pin::Free(i) = pin { x[i] } else { C::new(0.0, 0.0) };
        for (w, (unit, currents)) in out.iter_mut().zip(engine.converters()) {
            let connections = net.injections.get(unit.connections.clone()).unwrap_or_default();
            w[k] = connections.iter().zip(currents).map(|(c, i)| (z(c.from) - z(c.to)) * i).sum();
        }
    }
    out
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
        .map(|&(_, p)| math::abs(volt(p)))
        .collect();
    let mean = phases.iter().sum::<f64>() / phases.len().max(1) as f64;
    (mean.is_finite() && mean > 1e-9)
        .then(|| site.terminals.iter().map(|&(_, p)| volt(p) * (c / mean)).collect())
}

/// The matrix `G` of a fault at the conductors `idx` of a Thevenin matrix `z`, whose currents
/// into the fault are `I = G·E_T` (per unit): `(Z_TT + Z_c)·I + V_s = E_T`, with `V_s = Z_e·ΣI` when earthed, else `ΣI = 0`. The fault
/// impedance `Z_f` lies where the textbook fault models put it (Grainger & Stevenson 1994,
/// *Power System Analysis*, unsymmetrical faults): an earth fault joins its conductors and
/// earths them through `Z_e = Z_f`; two conductors meet through `Z_f` (`Z_c = Z_f/2` each);
/// three or more meet at a star point through `Z_c = Z_f` each.
fn fault_matrix(z: &Dense, idx: &[usize], zf: C, earth: bool) -> Option<Dense> {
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
    a.inverse()
}

/// `I = G·E_T`.
fn fault_currents(g: &Dense, e: &[C], idx: &[usize]) -> Option<Vec<C>> {
    let currents: Vec<C> =
        (0..idx.len()).map(|r| idx.iter().enumerate().map(|(s, &i)| g.get(r, s) * e[i]).sum()).collect();
    currents.iter().all(|c| c.re.is_finite() && c.im.is_finite()).then_some(currents)
}

/// The voltage that drives faulted conductor `k`: to earth in an earth fault, to the other
/// conductor in a phase-to-neutral one, else to the star point of the faulted conductors.
fn driving(site: &Site, e: &[C], fault: &Evaluated, earth: bool) -> C {
    let at = e[fault.idx[fault.reported]];
    let neutral = fault.idx.iter().find(|&&i| site.terminals[i].0 == Terminal::N);
    let mean = || fault.idx.iter().map(|&i| e[i]).sum::<C>() / fault.idx.len() as f64;
    match (earth, neutral) {
        (true, _) => at,
        (false, Some(&n)) if fault.idx.len() == 2 => at - e[n],
        (false, _) => at - mean(),
    }
}

/// `κ` from the fault impedance at the equivalent frequency (method C). The magnitude of the
/// reactance counts, so a capacitive impedance (an equivalent branch with negative reactance)
/// does not lower the peak.
fn kappa(z: C) -> f64 {
    let x = z.im.abs();
    let rx = if x > 0.0 { z.re / x * EQUIVALENT_FREQUENCY } else { f64::INFINITY };
    1.02 + 0.98 * math::exp(-3.0 * rx)
}

/// `I_th/I_k'' = √(m + n)` with `n = 1`.
fn thermal(kappa: f64, frequency: f64, duration: f64) -> f64 {
    let l = math::ln(kappa - 1.0);
    let a = frequency * duration * l;
    let m = if a.abs() < 1e-12 { 2.0 } else { (math::exp(4.0 * a) - 1.0) / (2.0 * a) };
    (m + 1.0).sqrt()
}

/// One evaluated fault at a site.
struct Evaluated {
    terminals: TerminalSet,
    /// Index into the site's conductors per faulted conductor.
    idx: Vec<usize>,
    matrix: Dense,
    /// Currents that the voltage sources and machines drive (per unit).
    currents: Vec<C>,
    /// The reported conductor (position in `idx`) and its current magnitude (A).
    reported: usize,
    ik: f64,
    /// The part of `ik` that converters add.
    converters: f64,
}

/// What is reported of an evaluated fault (A, Ω).
struct Reported {
    terminals: TerminalSet,
    ik: f64,
    ip: f64,
    ith: f64,
    zk: C,
}

/// What feeds a fault at a site: its Thevenin matrix, the pre-fault voltages and what each
/// converter adds to them ([`raised`]).
struct Infeed {
    z: Dense,
    e: Vec<C>,
    raised: Vec<Vec<C>>,
}

fn evaluate(
    infeed: &Infeed,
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
    let Infeed { z, e, raised } = infeed;
    let matrix = fault_matrix(z, &idx, zf, earth).ok_or_else(|| no_path(site.node))?;
    let currents = fault_currents(&matrix, e, &idx).ok_or_else(|| no_path(site.node))?;
    let unit = S_BASE / site.base;
    let phase = |k: usize| site.terminals[idx[k]].0.phase_index().is_some();
    let mut best: Option<(usize, f64, f64)> = None;
    for (k, i) in currents.iter().enumerate() {
        if !phase(k) {
            continue;
        }
        let added = raised.iter().map(|w| math::abs(transferred(&matrix, k, w, &idx))).sum::<f64>() * unit;
        let a = math::abs(*i) * unit + added;
        let better = best.is_none_or(|(_, b, _)| beats(a, b, case));
        if better {
            best = Some((k, a, added));
        }
    }
    let Some((reported, ik, converters)) = best else { return Ok(None) };
    if !(ik.is_finite() && ik > 0.0) {
        return Err(no_path(site.node));
    }
    Ok(Some(Evaluated { terminals: set, idx, matrix, currents, reported, ik, converters }))
}

/// The current of faulted conductor `k` that the voltages `w` at the site drive: a row of
/// `G·w`.
fn transferred(g: &Dense, k: usize, w: &[C], idx: &[usize]) -> C {
    idx.iter().enumerate().map(|(s, &i)| g.get(k, s) * w[i]).sum()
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
    /// `zero`: whether a fault can carry zero-sequence current.
    pub(crate) fn new(
        model: &Model,
        options: &'a ShortCircuitOptions,
        zero: bool,
    ) -> Result<ShortCircuit<'a>, Error> {
        let problems = options.problems(model);
        if !problems.is_empty() {
            return Err(Error::Invalid(problems));
        }
        let engine = |scale| {
            let m = options.model(model, scale, zero);
            let shunts = machines(options, &m, scale);
            Engine::new(m, shunts)
        };
        Ok(ShortCircuit {
            options,
            main: engine(1.0)?,
            equivalent: engine(EQUIVALENT_FREQUENCY)?,
            frequency: model.frequency_hz,
        })
    }

    fn zf(&self, base: f64) -> C {
        C::new(self.options.fault_r_ohm, self.options.fault_x_ohm) * S_BASE / (base * base)
    }

    /// The reported quantities of an evaluated fault.
    fn reported(
        &self,
        site: &Site,
        z_c: &Dense,
        e: &[C],
        fault: &Evaluated,
        earth: bool,
    ) -> Result<Reported, Error> {
        let zf = self.zf(site.base);
        let zf = C::new(zf.re, zf.im * EQUIVALENT_FREQUENCY);
        let i_c = fault_matrix(z_c, &fault.idx, zf, earth)
            .and_then(|g| fault_currents(&g, e, &fault.idx))
            .ok_or_else(|| no_path(site.node))?;
        let (k, u) = (fault.reported, driving(site, e, fault, earth));
        let kappa = kappa(u / i_c[k]);
        let ip = 2f64.sqrt() * (kappa * (fault.ik - fault.converters) + fault.converters);
        let ith = fault.ik * thermal(kappa, self.frequency, self.options.duration_s);
        let zk = u / fault.currents[k] * (site.base * site.base / S_BASE);
        Ok(Reported { terminals: fault.terminals, ik: fault.ik, ip, ith, zk })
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
            for (node, kind, r) in rows? {
                table.node.push(node);
                table.kind.push(kind);
                table.terminals.push(r.terminals);
                table.ik.push(r.ik);
                table.ip.push(r.ip);
                table.ith.push(r.ith);
                table.rk.push(r.zk.re);
                table.xk.push(r.zk.im);
            }
        }
        Ok(table)
    }

    fn node_rows(
        &self,
        net: &Network,
        node: Id,
        scratch: &mut SparseScratch,
    ) -> Result<Vec<(Id, FaultKind, Reported)>, Error> {
        let Some(site) = site(net, node) else { return Ok(Vec::new()) };
        let c = self.options.c(site.base * 3f64.sqrt());
        let e = prefault(&self.main, &site, c).ok_or_else(|| no_path(node))?;
        let z_c = thevenin(&self.equivalent, &site, scratch);
        let infeed = Infeed { z: thevenin(&self.main, &site, scratch), raised: raised(&self.main, &site), e };
        let zf = self.zf(site.base);
        let mut rows = Vec::new();
        for &kind in &self.options.kinds {
            let mut best: Option<Evaluated> = None;
            for set in kind.choices() {
                let Some(f) = evaluate(&infeed, &site, set, kind.earthed(), zf, self.options.case)? else {
                    continue;
                };
                let better = best.as_ref().is_none_or(|b| beats(f.ik, b.ik, self.options.case));
                if better {
                    best = Some(f);
                }
            }
            if let Some(f) = best {
                rows.push((node, kind, self.reported(&site, &z_c, &infeed.e, &f, kind.earthed())?));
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
        let z_c = thevenin(&self.equivalent, &site, &mut scratch);
        let infeed =
            Infeed { z: thevenin(&self.main, &site, &mut scratch), raised: raised(&self.main, &site), e };
        let (set, zf) = (fault.terminals, self.zf(site.base));
        let evaluated = evaluate(&infeed, &site, set, fault.earth, zf, FaultCase::Max)?
            .ok_or_else(|| no_path(fault.node))?;
        let reported = self.reported(&site, &z_c, &infeed.e, &evaluated, fault.earth)?;

        // Every converter at the angle that adds its full share to the reported current.
        let unit_vector = |c: C| if math::abs(c) > 0.0 { c / math::abs(c) } else { C::new(1.0, 0.0) };
        let towards = unit_vector(evaluated.currents[evaluated.reported]);
        let mut e_total = infeed.e.clone();
        let mut into = vec![C::new(0.0, 0.0); self.main.prep.size()];
        let mut inject = |pin: Pin, i: C| {
            if let Pin::Free(p) = pin {
                into[p] += i;
            }
        };
        let mut drawn = vec![C::new(0.0, 0.0); net.injections.len()];
        for (w, (unit, currents)) in infeed.raised.iter().zip(self.main.converters()) {
            let share = transferred(&evaluated.matrix, evaluated.reported, w, &evaluated.idx);
            let turn = towards / unit_vector(share);
            e_total.iter_mut().zip(w).for_each(|(e, w)| *e += w * turn);
            for (k, i) in unit.connections.clone().zip(currents) {
                let Some(c) = net.injections.get(k) else { continue };
                inject(c.from, i * turn);
                inject(c.to, -i * turn);
                drawn[k] = -i * turn;
            }
        }
        let currents =
            fault_currents(&evaluated.matrix, &e_total, &evaluated.idx).ok_or_else(|| no_path(fault.node))?;
        for (&i, &current) in evaluated.idx.iter().zip(&currents) {
            inject(site.terminals[i].1, -current);
        }

        // The state: the scaled no-load voltages plus the change these currents cause.
        let scale = infeed
            .e
            .iter()
            .zip(&site.terminals)
            .find_map(|(&ev, &(_, p))| match p {
                Pin::Free(i) if math::abs(self.main.v0[i]) > 0.0 => Some(math::abs(ev / self.main.v0[i])),
                _ => None,
            })
            .unwrap_or(1.0);
        self.main.solve(&mut into);
        let change = into;
        let v: Vec<C> = self.main.v0.iter().zip(&change).map(|(&v, d)| v * scale + d).collect();
        let shift = |pin: Pin| if let Pin::Free(i) = pin { change[i] } else { C::new(0.0, 0.0) };
        // A machine draws `y·(V − E)`, with its star point free.
        for unit in &self.main.units {
            let Feed::Machine(y) = unit.feed else { continue };
            let Some(connections) = net.injections.get(unit.connections.clone()) else { continue };
            let star = connections.iter().map(|c| shift(c.from)).sum::<C>() / connections.len() as f64;
            for (k, c) in unit.connections.clone().zip(connections) {
                drawn[k] = y * (shift(c.from) - star);
            }
        }
        let mut case = self.main.case.clone();
        case.drawn = Some(drawn);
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
                islands: crate::results::IslandTable::default(),
                losses: t.losses,
                lookup: crate::results::Lookup::default(),
            },
            currents: evaluated
                .idx
                .iter()
                .zip(&currents)
                .map(|(&i, &current)| (site.terminals[i].0, current * unit))
                .collect(),
            ik: reported.ik,
            ip: reported.ip,
            ith: reported.ith,
            zk: reported.zk,
        })
    }
}
