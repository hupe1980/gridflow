//! The grid model: nodes with terminals, branches, appliances.
//!
//! These types are also gridflow's JSON format: field names carry their unit (`u_rated_v`,
//! `p_w`), unknown fields are refused, and optional fields have the defaults documented on
//! each field. A [`Model`] is plain data; [`crate::Grid::new`] validates it.
#![deny(clippy::indexing_slicing)]

use crate::units::{Amperes, Farads, Ohms, Vars, VoltAmperes, Volts, Watts};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Element id. Unique across all element kinds of a grid.
pub type Id = i64;

/// A conductor terminal of a node: phases a, b, c and the neutral n.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Terminal {
    /// Phase a (L1).
    A,
    /// Phase b (L2).
    B,
    /// Phase c (L3).
    C,
    /// Neutral.
    N,
}

impl Terminal {
    /// The three phases in order.
    pub const PHASES: [Terminal; 3] = [Terminal::A, Terminal::B, Terminal::C];

    /// Lower-case name: `a`, `b`, `c`, `n`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Terminal::A => "a",
            Terminal::B => "b",
            Terminal::C => "c",
            Terminal::N => "n",
        }
    }

    /// Phase index 0, 1, 2 for a, b, c; `None` for the neutral.
    #[must_use]
    pub const fn phase_index(self) -> Option<usize> {
        match self {
            Terminal::A => Some(0),
            Terminal::B => Some(1),
            Terminal::C => Some(2),
            Terminal::N => None,
        }
    }
}

impl core::fmt::Display for Terminal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An impedance in ohms; zero means a solid connection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Impedance {
    /// Resistance.
    #[serde(rename = "r_ohm", default)]
    pub r: Ohms,
    /// Reactance.
    #[serde(rename = "x_ohm", default)]
    pub x: Ohms,
}

impl Impedance {
    /// A solid (zero-impedance) connection.
    pub const SOLID: Impedance = Impedance { r: Ohms(0.0), x: Ohms(0.0) };

    /// Whether both parts are zero.
    #[must_use]
    pub fn is_solid(self) -> bool {
        self.r.0 == 0.0 && self.x.0 == 0.0
    }
}

fn default_frequency() -> f64 {
    50.0
}
fn default_true() -> bool {
    true
}
fn default_terminals() -> Vec<Terminal> {
    Terminal::PHASES.to_vec()
}
fn default_one() -> f64 {
    1.0
}
fn default_sk() -> VoltAmperes {
    VoltAmperes(1e10)
}
fn default_rx() -> f64 {
    0.1
}

/// A grid: the input of [`crate::Grid::new`] and the gridflow JSON document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// System frequency in hertz (default 50).
    #[serde(default = "default_frequency")]
    pub frequency_hz: f64,
    /// Nodes (busbars, joints, cable cabinets).
    #[serde(default)]
    pub nodes: Vec<Node>,
    /// Lines and cables.
    #[serde(default)]
    pub lines: Vec<Line>,
    /// Zero-impedance connections (busbar couplers, switches).
    #[serde(default)]
    pub links: Vec<Link>,
    /// Two-winding transformers.
    #[serde(default)]
    pub transformers: Vec<Transformer>,
    /// External grids: an ideal voltage behind an impedance.
    #[serde(default)]
    pub sources: Vec<Source>,
    /// Loads (positive power is consumed).
    #[serde(default)]
    pub loads: Vec<Load>,
    /// Generators (positive power is produced).
    #[serde(default)]
    pub generators: Vec<Load>,
    /// Shunt admittances.
    #[serde(default)]
    pub shunts: Vec<Shunt>,
    /// Measurements for state estimation (ignored by the power flow).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurements: Vec<Measurement>,
    /// Tap regulators of transformers (ignored by state estimation).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regulators: Vec<Regulator>,
}

impl Default for Model {
    fn default() -> Self {
        Model {
            frequency_hz: default_frequency(),
            nodes: Vec::new(),
            lines: Vec::new(),
            links: Vec::new(),
            transformers: Vec::new(),
            sources: Vec::new(),
            loads: Vec::new(),
            generators: Vec::new(),
            shunts: Vec::new(),
            measurements: Vec::new(),
            regulators: Vec::new(),
        }
    }
}

impl Model {
    /// The number of elements of all kinds.
    #[must_use]
    pub fn element_count(&self) -> usize {
        self.nodes.len()
            + self.lines.len()
            + self.links.len()
            + self.transformers.len()
            + self.sources.len()
            + self.loads.len()
            + self.generators.len()
            + self.shunts.len()
            + self.measurements.len()
            + self.regulators.len()
    }
}

/// A measured quantity for state estimation, with the standard deviation of its error.
///
/// A voltage at a node with a neutral is phase to neutral, otherwise phase to earth. Without
/// a terminal a voltage or current is balanced (the same value on every phase) and a power is
/// the total over the phases. Powers have the sign of the result tables: consumed by loads
/// and shunts, produced by generators and sources, into a branch at its side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Measurement {
    /// Voltage magnitude, optionally with its angle (a phasor measurement).
    Voltage {
        /// Unique id.
        id: Id,
        /// The node.
        node: Id,
        /// A phase, or none for every phase.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        terminal: Option<Terminal>,
        /// Measured magnitude.
        #[serde(rename = "u_v")]
        u: Volts,
        /// Standard deviation.
        #[serde(rename = "sigma_v")]
        sigma: Volts,
        /// Measured angle in radians (a phasor measurement unit).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        angle_rad: Option<f64>,
    },
    /// Active and, optionally, reactive power.
    Power {
        /// Unique id.
        id: Id,
        /// A load, generator, source, shunt, line or transformer.
        element: Id,
        /// The side of a branch.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        side: Option<Side>,
        /// A phase, or none for the total.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        terminal: Option<Terminal>,
        /// Measured active power.
        #[serde(rename = "p_w")]
        p: Watts,
        /// Measured reactive power, if measured.
        #[serde(rename = "q_var", default, skip_serializing_if = "Option::is_none")]
        q: Option<Vars>,
        /// Standard deviation of P.
        #[serde(rename = "sigma_w")]
        sigma_p: Watts,
        /// Standard deviation of Q (default: that of P).
        #[serde(rename = "sigma_var", default, skip_serializing_if = "Option::is_none")]
        sigma_q: Option<Vars>,
    },
    /// Current magnitude.
    Current {
        /// Unique id.
        id: Id,
        /// A load, generator, line or transformer.
        element: Id,
        /// The side of a branch.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        side: Option<Side>,
        /// A phase or the neutral, or none for every phase.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        terminal: Option<Terminal>,
        /// Measured magnitude.
        #[serde(rename = "i_a")]
        i: Amperes,
        /// Standard deviation.
        #[serde(rename = "sigma_a")]
        sigma: Amperes,
    },
}

impl Measurement {
    /// A balanced voltage magnitude at a node.
    #[must_use]
    pub fn voltage(id: Id, node: Id, u: Volts, sigma: Volts) -> Measurement {
        Measurement::Voltage { id, node, terminal: None, u, sigma, angle_rad: None }
    }

    /// The total active power of an element (add `.q(..)`, `.side(..)`, `.terminal(..)`).
    #[must_use]
    pub fn power(id: Id, element: Id, p: Watts, sigma: Watts) -> Measurement {
        Measurement::Power {
            id,
            element,
            side: None,
            terminal: None,
            p,
            q: None,
            sigma_p: sigma,
            sigma_q: None,
        }
    }

    /// A balanced current magnitude of an element.
    #[must_use]
    pub fn current(id: Id, element: Id, i: Amperes, sigma: Amperes) -> Measurement {
        Measurement::Current { id, element, side: None, terminal: None, i, sigma }
    }

    /// The phase it measures; `None` for a balanced or total value.
    #[must_use]
    pub fn terminal_of(&self) -> Option<Terminal> {
        match *self {
            Measurement::Voltage { terminal, .. }
            | Measurement::Power { terminal, .. }
            | Measurement::Current { terminal, .. } => terminal,
        }
    }

    /// The same measurement on one terminal.
    #[must_use]
    pub fn terminal(mut self, t: Terminal) -> Measurement {
        match &mut self {
            Measurement::Voltage { terminal, .. }
            | Measurement::Power { terminal, .. }
            | Measurement::Current { terminal, .. } => *terminal = Some(t),
        }
        self
    }

    /// The same measurement at a branch side (no effect on a voltage).
    #[must_use]
    pub fn side(mut self, s: Side) -> Measurement {
        if let Measurement::Power { side, .. } | Measurement::Current { side, .. } = &mut self {
            *side = Some(s);
        }
        self
    }

    /// A power measurement with its reactive power (no effect on other kinds).
    #[must_use]
    pub fn q(mut self, value: Vars) -> Measurement {
        if let Measurement::Power { q, .. } = &mut self {
            *q = Some(value);
        }
        self
    }

    /// Its id.
    #[must_use]
    pub fn id(&self) -> Id {
        match self {
            Measurement::Voltage { id, .. }
            | Measurement::Power { id, .. }
            | Measurement::Current { id, .. } => *id,
        }
    }
}

/// A node: a point with a nominal voltage and the conductors present there.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    /// Unique id.
    pub id: Id,
    /// Nominal line-to-line voltage.
    #[serde(rename = "u_rated_v")]
    pub u_rated: Volts,
    /// Conductors present (default a, b, c: three-wire, phases referred to earth).
    #[serde(default = "default_terminals")]
    pub terminals: Vec<Terminal>,
    /// Earthing per terminal: solid (zero impedance) or through an impedance.
    #[serde(default)]
    pub earthing: BTreeMap<Terminal, Impedance>,
}

impl Node {
    /// A three-wire node (phases a, b, c referred to earth).
    #[must_use]
    pub fn new(id: Id, u_rated: Volts) -> Node {
        Node { id, u_rated, terminals: default_terminals(), earthing: BTreeMap::new() }
    }

    /// A four-wire node (phases and neutral); the neutral is not earthed here.
    #[must_use]
    pub fn four_wire(id: Id, u_rated: Volts) -> Node {
        Node {
            id,
            u_rated,
            terminals: vec![Terminal::A, Terminal::B, Terminal::C, Terminal::N],
            earthing: BTreeMap::new(),
        }
    }

    /// The same node with `terminal` earthed through `impedance`.
    #[must_use]
    pub fn earthed(mut self, terminal: Terminal, impedance: Impedance) -> Node {
        self.earthing.insert(terminal, impedance);
        self
    }

    /// Whether the node has a neutral terminal.
    #[must_use]
    pub fn has_neutral(&self) -> bool {
        self.terminals.contains(&Terminal::N)
    }
}

/// Sequence parameters of a line, totals for its length.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceParameters {
    /// Positive-sequence series resistance.
    #[serde(rename = "r1_ohm")]
    pub r1: Ohms,
    /// Positive-sequence series reactance.
    #[serde(rename = "x1_ohm")]
    pub x1: Ohms,
    /// Positive-sequence shunt capacitance (default 0).
    #[serde(rename = "c1_f", default)]
    pub c1: Farads,
    /// Positive-sequence loss factor tan δ (default 0).
    #[serde(default)]
    pub tan1: f64,
    /// Zero-sequence series resistance; required for asymmetric calculations.
    #[serde(rename = "r0_ohm", default)]
    pub r0: Option<Ohms>,
    /// Zero-sequence series reactance; required for asymmetric calculations.
    #[serde(rename = "x0_ohm", default)]
    pub x0: Option<Ohms>,
    /// Zero-sequence shunt capacitance (default 0).
    #[serde(rename = "c0_f", default)]
    pub c0: Farads,
    /// Zero-sequence loss factor tan δ (default 0).
    #[serde(default)]
    pub tan0: f64,
}

/// Full conductor matrices of a line, totals for its length.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatrixParameters {
    /// The conductors, in matrix order (present at both nodes).
    pub conductors: Vec<Terminal>,
    /// Series resistance matrix in ohms.
    pub r_ohm: Vec<Vec<f64>>,
    /// Series reactance matrix in ohms.
    pub x_ohm: Vec<Vec<f64>>,
    /// Nodal shunt capacitance matrix in farads (default none).
    #[serde(default)]
    pub c_f: Option<Vec<Vec<f64>>>,
}

/// A line or cable (pi model).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Line {
    /// Unique id.
    pub id: Id,
    /// From node.
    pub from: Id,
    /// To node.
    pub to: Id,
    /// Whether the from side is connected (default true).
    #[serde(default = "default_true")]
    pub from_status: bool,
    /// Whether the to side is connected (default true).
    #[serde(default = "default_true")]
    pub to_status: bool,
    /// Sequence parameters (phases a, b, c); exactly one of `sequence` and `matrix`.
    #[serde(default)]
    pub sequence: Option<SequenceParameters>,
    /// Conductor matrices; exactly one of `sequence` and `matrix`.
    #[serde(default)]
    pub matrix: Option<MatrixParameters>,
    /// Rated current per conductor (for loading).
    #[serde(rename = "i_rated_a", default)]
    pub i_rated: Option<Amperes>,
}

impl Line {
    /// A line given by sequence parameters, both sides closed.
    #[must_use]
    pub fn with_sequence(id: Id, from: Id, to: Id, parameters: SequenceParameters) -> Line {
        Line {
            id,
            from,
            to,
            from_status: true,
            to_status: true,
            sequence: Some(parameters),
            matrix: None,
            i_rated: None,
        }
    }

    /// A line given by conductor matrices, both sides closed.
    #[must_use]
    pub fn with_matrix(id: Id, from: Id, to: Id, parameters: MatrixParameters) -> Line {
        Line {
            id,
            from,
            to,
            from_status: true,
            to_status: true,
            sequence: None,
            matrix: Some(parameters),
            i_rated: None,
        }
    }
}

/// A zero-impedance connection between two nodes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    /// Unique id.
    pub id: Id,
    /// From node.
    pub from: Id,
    /// To node.
    pub to: Id,
    /// Whether the from side is connected (default true).
    #[serde(default = "default_true")]
    pub from_status: bool,
    /// Whether the to side is connected (default true).
    #[serde(default = "default_true")]
    pub to_status: bool,
}

impl Link {
    /// A closed link.
    #[must_use]
    pub fn new(id: Id, from: Id, to: Id) -> Link {
        Link { id, from, to, from_status: true, to_status: true }
    }
}

/// Winding connection of a transformer side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Winding {
    /// Star, star point not earthed.
    Y,
    /// Star, star point earthed (or connected to the node's neutral).
    Yn,
    /// Delta.
    D,
    /// Zigzag, star point not earthed.
    Z,
    /// Zigzag, star point earthed (or connected to the node's neutral).
    Zn,
}

impl Winding {
    /// Whether the star point is earthed or connected to the node's neutral.
    pub(crate) const fn earthed(self) -> bool {
        matches!(self, Winding::Yn | Winding::Zn)
    }

    /// Whether this is a zigzag winding.
    pub(crate) const fn zigzag(self) -> bool {
        matches!(self, Winding::Z | Winding::Zn)
    }

    /// The winding as a vector group writes it.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Winding::Y => "y",
            Winding::Yn => "yn",
            Winding::D => "d",
            Winding::Z => "z",
            Winding::Zn => "zn",
        }
    }
}

/// A branch side.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    /// The from side.
    From,
    /// The to side.
    To,
}

impl Side {
    /// `from` or `to`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Side::From => "from",
            Side::To => "to",
        }
    }
}

/// A tap changer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tap {
    /// The side whose winding voltage the tap changes.
    pub side: Side,
    /// Current position.
    pub pos: i32,
    /// Position at minimum voltage.
    pub min: i32,
    /// Position at maximum voltage.
    pub max: i32,
    /// Nominal position (default 0).
    #[serde(default)]
    pub nom: i32,
    /// Voltage change per position.
    #[serde(rename = "size_v")]
    pub size: Volts,
}

impl Tap {
    /// The change of the tapped winding's rated voltage at the current position: it rises
    /// from the position at minimum voltage towards the one at maximum voltage, so a range
    /// given from `min > max` counts positions downwards.
    #[must_use]
    pub fn shift(&self) -> f64 {
        self.shift_at(self.pos)
    }

    /// [`Tap::shift`] at position `pos`.
    #[must_use]
    pub fn shift_at(&self, pos: i32) -> f64 {
        let direction = if self.max < self.min { -1.0 } else { 1.0 };
        direction * f64::from(pos - self.nom) * self.size.0
    }
}

/// An on-load tap changer's regulator: it moves the transformer's tap so that the voltage at
/// the controlled side, or at a virtual point behind the line-drop compensation `r + jx`,
/// lies in the band `u_set ± u_band/2`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Regulator {
    /// Unique id.
    pub id: Id,
    /// The regulated transformer (it needs a tap).
    pub transformer: Id,
    /// Whether it regulates (default true).
    #[serde(default = "default_true")]
    pub status: bool,
    /// The controlled side (default `to`).
    #[serde(default = "default_to")]
    pub side: Side,
    /// Voltage set point, line to line: the centre of the band.
    #[serde(rename = "u_set_v")]
    pub u_set: Volts,
    /// Width of the band.
    #[serde(rename = "u_band_v")]
    pub u_band: Volts,
    /// Line-drop compensation resistance (default 0).
    #[serde(rename = "r_ohm", default)]
    pub r: Ohms,
    /// Line-drop compensation reactance (default 0).
    #[serde(rename = "x_ohm", default)]
    pub x: Ohms,
}

const fn default_to() -> Side {
    Side::To
}

impl Regulator {
    /// A regulator of `transformer` holding its to side in `u_set ± u_band/2`.
    #[must_use]
    pub fn new(id: Id, transformer: Id, u_set: Volts, u_band: Volts) -> Regulator {
        Regulator { id, transformer, status: true, side: Side::To, u_set, u_band, r: Ohms(0.0), x: Ohms(0.0) }
    }

    /// The same regulator controlling the given side.
    #[must_use]
    pub fn side(mut self, side: Side) -> Regulator {
        self.side = side;
        self
    }

    /// The same regulator with line-drop compensation `r + jx`.
    #[must_use]
    pub fn compensation(mut self, r: Ohms, x: Ohms) -> Regulator {
        self.r = r;
        self.x = x;
        self
    }
}

/// A two-winding three-phase transformer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transformer {
    /// Unique id.
    pub id: Id,
    /// From node (side 1).
    pub from: Id,
    /// To node (side 2).
    pub to: Id,
    /// Whether the from side is connected (default true).
    #[serde(default = "default_true")]
    pub from_status: bool,
    /// Whether the to side is connected (default true).
    #[serde(default = "default_true")]
    pub to_status: bool,
    /// Rated line-to-line voltage of side 1.
    #[serde(rename = "u1_v")]
    pub u1: Volts,
    /// Rated line-to-line voltage of side 2.
    #[serde(rename = "u2_v")]
    pub u2: Volts,
    /// Rated power.
    #[serde(rename = "sn_va")]
    pub sn: VoltAmperes,
    /// Relative short-circuit voltage (0.04 = 4 %).
    pub uk: f64,
    /// Short-circuit (copper) losses.
    #[serde(rename = "pk_w", default)]
    pub pk: crate::units::Watts,
    /// Relative no-load current (default 0).
    #[serde(default)]
    pub i0: f64,
    /// No-load (iron) losses (default 0).
    #[serde(rename = "p0_w", default)]
    pub p0: crate::units::Watts,
    /// Winding of side 1.
    pub winding_from: Winding,
    /// Winding of side 2.
    pub winding_to: Winding,
    /// Clock number: side 2 lags side 1 by 30° × clock.
    pub clock: i8,
    /// Tap changer (default none).
    #[serde(default)]
    pub tap: Option<Tap>,
    /// Star-point earthing of side 1 when it is `yn` or `zn` and its node has no neutral (default solid).
    #[serde(default)]
    pub earthing_from: Impedance,
    /// Star-point earthing of side 2 when it is `yn` or `zn` and its node has no neutral (default solid).
    #[serde(default)]
    pub earthing_to: Impedance,
}

/// An external grid: an ideal voltage source behind its short-circuit impedance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    /// Unique id.
    pub id: Id,
    /// The node it feeds.
    pub node: Id,
    /// Whether it is connected (default true).
    #[serde(default = "default_true")]
    pub status: bool,
    /// Voltage magnitude relative to the node's rated voltage (default 1.0).
    #[serde(default = "default_one")]
    pub u_ref_pu: f64,
    /// Voltage angle of phase a (default 0).
    #[serde(default)]
    pub angle_rad: f64,
    /// Short-circuit power (default 1e10 VA).
    #[serde(rename = "sk_va", default = "default_sk")]
    pub sk: VoltAmperes,
    /// R/X ratio of the source impedance (default 0.1).
    #[serde(default = "default_rx")]
    pub rx_ratio: f64,
    /// Zero- to positive-sequence impedance ratio (default 1.0).
    #[serde(default = "default_one")]
    pub z01_ratio: f64,
}

impl Source {
    /// A source at 1.0 pu with the default short-circuit power.
    #[must_use]
    pub fn new(id: Id, node: Id) -> Source {
        Source {
            id,
            node,
            status: true,
            u_ref_pu: 1.0,
            angle_rad: 0.0,
            sk: default_sk(),
            rx_ratio: default_rx(),
            z01_ratio: 1.0,
        }
    }
}

/// How a load or generator connects its phases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Connection {
    /// Each phase to the neutral (or to earth when the node has no neutral).
    #[default]
    Wye,
    /// Between phases.
    Delta,
}

/// Voltage dependence of a load or generator (ZIP).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoadModel {
    /// Constant power.
    #[default]
    Power,
    /// Constant current: power proportional to voltage.
    Current,
    /// Constant impedance: power proportional to voltage squared.
    Impedance,
}

/// Power of a load or generator: a total split evenly over its phases, or one value per phase.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged, expecting = "p_w and q_var take a number (the total) or a list of numbers (one per phase)")]
pub enum PowerSpec {
    /// Total over all phases.
    Total(f64),
    /// One value per phase (or per phase pair for delta), in order.
    PerPhase(Vec<f64>),
}

impl Default for PowerSpec {
    fn default() -> Self {
        PowerSpec::Total(0.0)
    }
}

impl PowerSpec {
    /// The total over all phases.
    #[must_use]
    pub fn total(&self) -> f64 {
        match self {
            PowerSpec::Total(v) => *v,
            PowerSpec::PerPhase(values) => values.iter().sum(),
        }
    }
}

/// A load or a generator (in [`Model::loads`] or [`Model::generators`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Load {
    /// Unique id.
    pub id: Id,
    /// The node it connects to.
    pub node: Id,
    /// Whether it is connected (default true).
    #[serde(default = "default_true")]
    pub status: bool,
    /// Wye or delta (default wye).
    #[serde(default)]
    pub connection: Connection,
    /// Phases it connects to (default all phases of its node); `["a"]` is single-phase.
    #[serde(default)]
    pub phases: Option<Vec<Terminal>>,
    /// Active power in watts: a total or one value per phase.
    #[serde(rename = "p_w", default)]
    pub p: PowerSpec,
    /// Reactive power in var: a total or one value per phase.
    #[serde(rename = "q_var", default)]
    pub q: PowerSpec,
    /// Voltage dependence (default constant power).
    #[serde(default)]
    pub model: LoadModel,
    /// Rated apparent power, the reference of a generator's control characteristic.
    #[serde(rename = "sn_va", default, skip_serializing_if = "Option::is_none")]
    pub sn: Option<crate::units::VoltAmperes>,
    /// Control of a generator's reactive or active power (generators only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<Control>,
    /// What the element feeds into a short circuit, relative to its rated power (default
    /// nothing). Power flow does not use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_circuit: Option<ShortCircuitModel>,
}

/// How a load or generator acts during a short circuit (IEC 60909-0:2016, clause 6).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShortCircuitModel {
    /// A full-size converter (photovoltaics, batteries, wind turbines with full converter):
    /// a current source `k·I_r`, in maximum currents only.
    Converter {
        /// Short-circuit current over rated current, from the manufacturer (often 1.0 to 1.2).
        k: f64,
    },
    /// A synchronous machine behind its subtransient impedance. Three phases.
    Synchronous {
        /// Subtransient reactance `x_d''` in per unit of the machine's ratings.
        xdss_pu: f64,
        /// Stator resistance over subtransient reactance (default 0).
        #[serde(default)]
        rx: f64,
        /// Rated power factor.
        cos_phi: f64,
        /// Rated voltage of the machine (default: its node's).
        #[serde(rename = "u_rated_v", default, skip_serializing_if = "Option::is_none")]
        u_rated: Option<Volts>,
    },
    /// An asynchronous motor or generator behind its locked-rotor impedance, in maximum
    /// currents only. Three phases.
    Asynchronous {
        /// Locked-rotor current over rated current.
        lrc_pu: f64,
        /// Resistance over reactance of the locked-rotor impedance.
        rx: f64,
        /// Rated voltage of the machine (default: its node's).
        #[serde(rename = "u_rated_v", default, skip_serializing_if = "Option::is_none")]
        u_rated: Option<Volts>,
    },
}

/// Whether a generator absorbs reactive power (under-excited, inductive) or produces it
/// (over-excited, capacitive).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Excitation {
    /// Absorbs reactive power: lowers the voltage.
    #[default]
    Under,
    /// Produces reactive power: raises the voltage.
    Over,
}

/// A generator's steady-state control: a voltage held at its node, or a grid code's: the
/// reactive power modes of EN 50549-1:2019, §4.7.2, and its voltage-related active power
/// reduction, §4.7.3; the cos φ(P) standard characteristic of VDE-AR-N 4105:2018-11 (reactive
/// power for static voltage support).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum Control {
    /// Fixed power factor: `Q = ∓P·tan(arccos cos φ)`.
    CosPhi {
        /// Power factor in (0, 1].
        cos_phi: f64,
        /// Under-excited (default) or over-excited.
        #[serde(default)]
        excitation: Excitation,
    },
    /// Power factor from the active power: points `[P/sn, cos φ]`, linear in between.
    /// Without points, the VDE-AR-N 4105 standard characteristic: cos φ = 1 up to half the
    /// rated power, then linear to 0.95 (sn ≤ 4.6 kVA) or 0.90 at the rated power.
    CosPhiP {
        /// Characteristic points `[P/sn, cos φ]`, P increasing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        points: Option<Vec<[f64; 2]>>,
        /// Under-excited (default) or over-excited.
        #[serde(default)]
        excitation: Excitation,
    },
    /// Reactive power from the voltage: points `[U in pu, Q/sn]`, Q > 0 produced, linear in
    /// between and constant beyond the end points.
    QU {
        /// Characteristic points `[U/U_n, Q/sn]`, U increasing.
        points: Vec<[f64; 2]>,
    },
    /// Active power reduced linearly from the available power at `start_pu` to zero at
    /// `end_pu`.
    PU {
        /// Voltage in pu where the reduction starts.
        start_pu: f64,
        /// Voltage in pu where the active power reaches zero.
        end_pu: f64,
    },
    /// Voltage held at `u_pu` by the reactive power (a PV node), within the limits; at a
    /// limit the voltage departs from the set point. `u_pu` is the mean over the generator's
    /// connections. Generators at one node share the reactive power equally, each within its
    /// own limits.
    Voltage {
        /// Set point `U/U_n`.
        u_pu: f64,
        /// Least reactive power produced, in var (default: no limit).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        q_min_var: Option<f64>,
        /// Most reactive power produced, in var (default: no limit).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        q_max_var: Option<f64>,
    },
}

impl Load {
    /// A balanced constant-power element on all phases of its node.
    #[must_use]
    pub fn new(id: Id, node: Id, p: crate::units::Watts, q: crate::units::Vars) -> Load {
        Load {
            id,
            node,
            status: true,
            connection: Connection::Wye,
            phases: None,
            p: PowerSpec::Total(p.0),
            q: PowerSpec::Total(q.0),
            model: LoadModel::Power,
            sn: None,
            control: None,
            short_circuit: None,
        }
    }

    /// The same element with a rated power and a contribution to short circuits.
    #[must_use]
    pub fn feeding_faults(mut self, sn: crate::units::VoltAmperes, model: ShortCircuitModel) -> Load {
        self.sn = Some(sn);
        self.short_circuit = Some(model);
        self
    }

    /// The same generator with a rated power and a control.
    #[must_use]
    pub fn controlled(mut self, sn: crate::units::VoltAmperes, control: Control) -> Load {
        self.sn = Some(sn);
        self.control = Some(control);
        self
    }

    /// The same generator holding the voltage at its node at `u_pu`, without reactive limits.
    #[must_use]
    pub fn holding(mut self, u_pu: f64) -> Load {
        self.q = PowerSpec::default();
        self.control = Some(Control::Voltage { u_pu, q_min_var: None, q_max_var: None });
        self
    }

    /// The set point, when the generator holds a voltage.
    pub(crate) fn held_voltage(&self) -> Option<f64> {
        match self.control {
            Some(Control::Voltage { u_pu, .. }) => Some(u_pu),
            _ => None,
        }
    }

    /// The same element connected to the given phases only.
    #[must_use]
    pub fn on(mut self, phases: &[Terminal]) -> Load {
        self.phases = Some(phases.to_vec());
        self
    }
}

/// A shunt admittance to earth.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shunt {
    /// Unique id.
    pub id: Id,
    /// The node it connects to.
    pub node: Id,
    /// Whether it is connected (default true).
    #[serde(default = "default_true")]
    pub status: bool,
    /// Positive-sequence conductance.
    #[serde(rename = "g1_s", default)]
    pub g1: crate::units::Siemens,
    /// Positive-sequence susceptance.
    #[serde(rename = "b1_s", default)]
    pub b1: crate::units::Siemens,
    /// Zero-sequence conductance (default: positive sequence).
    #[serde(rename = "g0_s", default)]
    pub g0: Option<crate::units::Siemens>,
    /// Zero-sequence susceptance (default: positive sequence).
    #[serde(rename = "b0_s", default)]
    pub b0: Option<crate::units::Siemens>,
}

/// Kinds of elements, as named in errors and result tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElementKind {
    /// The grid as a whole.
    Grid,
    /// A node.
    Node,
    /// A line.
    Line,
    /// A link.
    Link,
    /// A transformer.
    Transformer,
    /// A source.
    Source,
    /// A load.
    Load,
    /// A generator.
    Generator,
    /// A shunt.
    Shunt,
    /// A batch scenario.
    Scenario,
    /// A measurement.
    Measurement,
    /// A tap regulator.
    Regulator,
}

impl ElementKind {
    /// Lower-case name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            ElementKind::Grid => "grid",
            ElementKind::Node => "node",
            ElementKind::Line => "line",
            ElementKind::Link => "link",
            ElementKind::Transformer => "transformer",
            ElementKind::Source => "source",
            ElementKind::Load => "load",
            ElementKind::Generator => "generator",
            ElementKind::Shunt => "shunt",
            ElementKind::Scenario => "scenario",
            ElementKind::Measurement => "measurement",
            ElementKind::Regulator => "regulator",
        }
    }
}

impl core::fmt::Display for ElementKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}
