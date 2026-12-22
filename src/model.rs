//! The grid model: nodes with terminals, branches, appliances.
//!
//! These types are also gridflow's JSON format: field names carry their unit (`u_rated_v`,
//! `p_w`), unknown fields are refused, and optional fields have the defaults documented on
//! each field. A [`Model`] is plain data; [`crate::Grid::new`] validates it.
#![deny(clippy::indexing_slicing)]

use crate::math;
use crate::units::{Amperes, Farads, Meters, Ohms, Vars, VoltAmperes, Volts, Watts};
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

    /// The phase after this one: a, b, c, a; `None` for the neutral.
    pub(crate) const fn next_phase(self) -> Option<Terminal> {
        match self {
            Terminal::A => Some(Terminal::B),
            Terminal::B => Some(Terminal::C),
            Terminal::C => Some(Terminal::A),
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

    /// An impedance of resistance `r` and reactance `x`.
    #[must_use]
    pub const fn new(r: Ohms, x: Ohms) -> Impedance {
        Impedance { r, x }
    }

    /// A resistance of `r` ohms.
    #[must_use]
    pub const fn ohm(r: f64) -> Impedance {
        Impedance { r: Ohms(r), x: Ohms(0.0) }
    }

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

    /// The ids of every element but measurements.
    pub(crate) fn element_ids(&self) -> impl Iterator<Item = Id> + '_ {
        let nodes = self.nodes.iter().map(|e| e.id);
        nodes
            .chain(self.lines.iter().map(|e| e.id))
            .chain(self.links.iter().map(|e| e.id))
            .chain(self.transformers.iter().map(|e| e.id))
            .chain(self.sources.iter().map(|e| e.id))
            .chain(self.loads.iter().map(|e| e.id))
            .chain(self.generators.iter().map(|e| e.id))
            .chain(self.shunts.iter().map(|e| e.id))
            .chain(self.regulators.iter().map(|e| e.id))
    }
}

/// A measured quantity for state estimation, with the standard deviation of its error.
///
/// A voltage is phase to neutral at a node with a neutral, otherwise phase to earth, or with
/// [`Connection::Delta`] line to line. Without a terminal a voltage or current is balanced (the
/// same value on every phase) and a power is the total over the phases. Powers have the sign of
/// the result tables: consumed by loads and shunts, produced by generators and sources, into a
/// branch at its side.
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
        /// Wye (default): the phase to neutral, or to earth without one. Delta: line to line,
        /// from the phase to the next one (a–b, b–c, c–a), as a voltage transformer between
        /// two phases or a rated voltage gives it.
        #[serde(default, skip_serializing_if = "Connection::is_wye")]
        connection: Connection,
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
        Measurement::Voltage {
            id,
            node,
            terminal: None,
            connection: Connection::Wye,
            u,
            sigma,
            angle_rad: None,
        }
    }

    /// A line-to-line voltage magnitude at a node, the same between every two phases; with
    /// `.terminal(t)` the one from phase `t` to the next (a–b, b–c, c–a).
    #[must_use]
    pub fn line_voltage(id: Id, node: Id, u: Volts, sigma: Volts) -> Measurement {
        Measurement::Voltage {
            id,
            node,
            terminal: None,
            connection: Connection::Delta,
            u,
            sigma,
            angle_rad: None,
        }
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
    /// A neutral conductor alongside the phases (default none: the zero sequence describes the
    /// return). With one the line has conductors a, b, c and n, derived from `r1_ohm`, `x1_ohm`
    /// and the line's length (see [`Neutral`]), and no zero-sequence values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub neutral: Option<Neutral>,
}

/// The neutral of a line given by sequence parameters: a four-core cable whose phases have the
/// line's positive-sequence impedance, by Carson's equations with earth return (Carson 1926;
/// Kersting 2017, *Distribution System Modeling and Analysis*, 4th ed., §4.1.4). The cores sit
/// at the corners of a square sized so that the phases' positive-sequence impedance is exactly
/// `r1_ohm + j·x1_ohm`; the conductor size follows from `r1_ohm` for aluminium.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Neutral {
    /// Cross-section of the neutral over a phase conductor's (default 1, a four-core cable of
    /// equal cores such as NAYY 4×150 SE; 95/150 for a 3×150/95 cable).
    pub ratio: f64,
    /// Resistivity of the earth in Ω·m (default 100).
    pub earth_resistivity_ohm_m: f64,
}

impl Default for Neutral {
    fn default() -> Self {
        Neutral { ratio: 1.0, earth_resistivity_ohm_m: 100.0 }
    }
}

/// A conductor of a line's cross-section, for [`MatrixParameters::from_geometry`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conductor {
    /// The terminal it connects at both ends.
    pub terminal: Terminal,
    /// Horizontal position.
    pub x: Meters,
    /// Vertical position.
    pub y: Meters,
    /// Geometric mean radius (`0.7788·radius` for a solid round conductor).
    pub gmr: Meters,
    /// Resistance per metre in ohms.
    pub r_ohm_per_m: f64,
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

impl MatrixParameters {
    /// The series impedance of conductors of the given geometry over `length`, with earth of
    /// `earth_resistivity_ohm_m` as the return, at `frequency_hz`: Carson's equations truncated to
    /// their first terms (Carson 1926, *Wave propagation in overhead wires with ground return*,
    /// Bell System Technical Journal 5(4); Kersting 2017, *Distribution System Modeling and
    /// Analysis*, 4th ed., §4.1.4), within 0.03 % of the full series for cables and 0.3 % for
    /// overhead lines at 8 m. Conductors in the given order; no shunt capacitance.
    ///
    /// ```
    /// use gridflow::model::{Conductor, MatrixParameters, Terminal};
    /// use gridflow::units::Meters;
    ///
    /// // Four 150 mm² cores at the corners of a 17 mm square.
    /// let core = |terminal, x, y| Conductor { terminal, x: Meters(x), y: Meters(y), gmr: Meters(0.0054), r_ohm_per_m: 0.206e-3 };
    /// let cable = [core(Terminal::A, 0.0, 0.0), core(Terminal::B, 0.017, 0.0), core(Terminal::C, 0.017, 0.017), core(Terminal::N, 0.0, 0.017)];
    /// let m = MatrixParameters::from_geometry(&cable, Meters(100.0), 100.0, 50.0)?;
    /// println!("{:.4} + j{:.4} Ω", m.r_ohm[0][0], m.x_ohm[0][0]);
    /// # Ok::<(), gridflow::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`crate::Error::Invalid`] for a repeated terminal, two conductors at one place, a
    /// non-positive radius, length, resistivity or frequency, or a non-finite value.
    pub fn from_geometry(
        conductors: &[Conductor],
        length: Meters,
        earth_resistivity_ohm_m: f64,
        frequency_hz: f64,
    ) -> Result<MatrixParameters, crate::Error> {
        use crate::error::Problem;
        let mut problems = Vec::new();
        let check =
            |problems: &mut Vec<Problem>, ok: bool, field: &'static str, message: String, fix: &str| {
                if !ok {
                    problems.push(Problem::new(
                        ElementKind::Line,
                        None,
                        Some(field),
                        "out_of_range",
                        message,
                        fix,
                    ));
                }
            };
        check(
            &mut problems,
            length.0.is_finite() && length.0 > 0.0,
            "length_m",
            format!("length {} m", length.0),
            "give a positive length",
        );
        check(
            &mut problems,
            earth_resistivity_ohm_m.is_finite() && earth_resistivity_ohm_m > 0.0,
            "earth_resistivity_ohm_m",
            format!("earth resistivity {earth_resistivity_ohm_m} Ω·m"),
            "give a positive resistivity, 100 Ω·m where it is not known",
        );
        check(
            &mut problems,
            frequency_hz.is_finite() && frequency_hz > 0.0,
            "frequency_hz",
            format!("frequency {frequency_hz} Hz"),
            "give 50 or 60",
        );
        for (k, c) in conductors.iter().enumerate() {
            check(
                &mut problems,
                c.gmr.0.is_finite()
                    && c.gmr.0 > 0.0
                    && c.r_ohm_per_m.is_finite()
                    && c.r_ohm_per_m >= 0.0
                    && c.x.0.is_finite()
                    && c.y.0.is_finite(),
                "conductors",
                format!(
                    "conductor {} needs a positive radius, a non-negative resistance and a finite place",
                    c.terminal
                ),
                "give positions and radii in metres, resistance in ohms per metre",
            );
            check(
                &mut problems,
                !conductors.iter().take(k).any(|o| o.terminal == c.terminal),
                "conductors",
                format!("terminal {} is given twice", c.terminal),
                "give each terminal once",
            );
        }
        if problems.is_empty() {
            let wires: Vec<crate::carson::Wire> = conductors
                .iter()
                .map(|c| crate::carson::Wire { x: c.x.0, y: c.y.0, gmr: c.gmr.0, r: c.r_ohm_per_m })
                .collect();
            if let Some(z) = crate::carson::matrix(&wires, earth_resistivity_ohm_m, frequency_hz) {
                let n = conductors.len();
                let part = |f: fn(&crate::Complex64) -> f64| -> Vec<Vec<f64>> {
                    z.chunks(n.max(1)).map(|row| row.iter().map(|v| f(v) * length.0).collect()).collect()
                };
                return Ok(MatrixParameters {
                    conductors: conductors.iter().map(|c| c.terminal).collect(),
                    r_ohm: part(|v| v.re),
                    x_ohm: part(|v| v.im),
                    c_f: None,
                });
            }
            check(
                &mut problems,
                false,
                "conductors",
                "two conductors share a place or a value is not finite".into(),
                "give distinct positions",
            );
        }
        Err(crate::Error::Invalid(problems))
    }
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
    /// Length, for [`crate::Grid::distances`]. The parameters above are totals, so it changes
    /// no calculation.
    #[serde(rename = "length_m", default, skip_serializing_if = "Option::is_none")]
    pub length: Option<Meters>,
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
            length: None,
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
            length: None,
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
    /// Voltage added per position.
    #[serde(rename = "size_v")]
    pub size: Volts,
    /// Angle of the added voltage, ahead of the winding's own, in degrees (default 0: in
    /// phase; 90 is a quadrature booster). Other angles turn the winding's voltage too.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub angle_deg: f64,
}

#[allow(clippy::trivially_copy_pass_by_ref)] // serde passes a reference
fn is_zero(x: &f64) -> bool {
    *x == 0.0
}

impl Tap {
    /// The voltage added to the tapped winding's rated voltage at the current position: it rises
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

    /// Voltage of the tapped winding over its rated voltage `u`, `1 + shift/u·e^{jα}` (Grainger &
    /// Stevenson 1994, §2.9, regulating transformers).
    pub(crate) fn ratio(&self, u: f64) -> num_complex::Complex64 {
        // Exact without an angle.
        let turn =
            if self.angle_deg == 0.0 { (0.0, 1.0) } else { math::sin_cos(self.angle_deg.to_radians()) };
        let k = self.shift() / u;
        num_complex::Complex64::new(1.0 + k * turn.1, k * turn.0)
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
    /// In a [`crate::Simulation`]: how long the voltage is outside the band before the first
    /// movement, in seconds (default 15, as in `OpenDSS`).
    #[serde(default = "default_delay")]
    pub delay_s: f64,
    /// In a [`crate::Simulation`]: the time from one movement to the next, in seconds
    /// (default 2, as in `OpenDSS`).
    #[serde(default = "default_step_delay")]
    pub step_delay_s: f64,
}

pub(crate) const fn default_delay() -> f64 {
    15.0
}

pub(crate) const fn default_step_delay() -> f64 {
    2.0
}

const fn default_to() -> Side {
    Side::To
}

impl Regulator {
    /// A regulator of `transformer` holding its to side in `u_set ± u_band/2`.
    #[must_use]
    pub fn new(id: Id, transformer: Id, u_set: Volts, u_band: Volts) -> Regulator {
        Regulator {
            id,
            transformer,
            status: true,
            side: Side::To,
            u_set,
            u_band,
            r: Ohms(0.0),
            x: Ohms(0.0),
            delay_s: default_delay(),
            step_delay_s: default_step_delay(),
        }
    }

    /// The same regulator with other delays in a [`crate::Simulation`]: before the first
    /// movement, and from one movement to the next (s).
    #[must_use]
    pub fn delays(mut self, first_s: f64, next_s: f64) -> Regulator {
        self.delay_s = first_s;
        self.step_delay_s = next_s;
        self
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
    /// Phase shift on top of the clock number, in degrees (default 0): side 2 lags side 1 by
    /// `30°·clock + shift_deg`, for the negative sequence the other way round.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub shift_deg: f64,
    /// Tap changer (default none).
    #[serde(default)]
    pub tap: Option<Tap>,
    /// Star-point earthing of side 1 when it is `yn` or `zn` and its node has no neutral (default solid).
    #[serde(default)]
    pub earthing_from: Impedance,
    /// Star-point earthing of side 2 when it is `yn` or `zn` and its node has no neutral (default solid).
    #[serde(default)]
    pub earthing_to: Impedance,
    /// How an oil-immersed transformer heats up, for a [`crate::Simulation`] (default not
    /// known). Power flow does not use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<Thermal>,
}

impl Transformer {
    /// The lag of side 2 behind side 1 on top of the clock number, in radians: the phase shift,
    /// and the angle of the tapped winding's voltage, which adds to it on side 1.
    pub(crate) fn turn(&self) -> f64 {
        let tap = self.tap.map_or(0.0, |tap| match tap.side {
            Side::From => math::arg(tap.ratio(self.u1.0)),
            Side::To => -math::arg(tap.ratio(self.u2.0)),
        });
        self.shift_deg.to_radians() + tap
    }
}

/// The cooling of an oil-immersed transformer, which selects the constants of IEC 60076-7:2005,
/// Tables 5 and E.1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Cooling {
    /// A distribution transformer with natural oil and air flow.
    #[default]
    Distribution,
    /// A medium or large power transformer, natural oil and air flow (ONAN).
    Onan,
    /// Natural oil flow, fans (ONAF).
    Onaf,
    /// Pumped oil (OF).
    Of,
    /// Pumped oil directed into the windings (OD).
    Od,
}

impl Cooling {
    /// `distribution`, `onan`, `onaf`, `of` or `od`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Cooling::Distribution => "distribution",
            Cooling::Onan => "onan",
            Cooling::Onaf => "onaf",
            Cooling::Of => "of",
            Cooling::Od => "od",
        }
    }
}

/// How an oil-immersed transformer heats up (IEC 60076-7:2005, 8.2). What is left out comes
/// from the standard's tables for its [`Cooling`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Thermal {
    /// The kind of cooling (default distribution transformer).
    pub cooling: Cooling,
    /// Load losses over no-load losses at rated current `R` (default `pk_w/p0_w` of the
    /// transformer).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss_ratio: Option<f64>,
    /// Top-oil temperature rise at rated losses `Δθ_or` (K).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_oil_rise_k: Option<f64>,
    /// Hot-spot to top-oil gradient at rated current `Δθ_hr` (K).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hot_spot_rise_k: Option<f64>,
    /// Oil time constant `τ_o` (min).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oil_minutes: Option<f64>,
    /// Winding time constant `τ_w` (min).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winding_minutes: Option<f64>,
    /// Oil exponent `x`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oil_exponent: Option<f64>,
    /// Winding exponent `y`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub winding_exponent: Option<f64>,
    /// Constant `k_11`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k11: Option<f64>,
    /// Constant `k_21`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k21: Option<f64>,
    /// Constant `k_22`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k22: Option<f64>,
    /// Whether the winding insulation is thermally upgraded paper, which ages at the normal
    /// rate at 110 °C instead of 98 °C (default false).
    pub upgraded_paper: bool,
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

impl Connection {
    /// Whether it is wye, the default.
    #[must_use]
    pub const fn is_wye(&self) -> bool {
        matches!(self, Connection::Wye)
    }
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

/// Power of a load or generator: a total split evenly over its phases, or one value per phase
/// connection, in the order of [`Load::phases`].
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
    /// Phases it connects to (default all phases of its node); `["a"]` is single-phase. The
    /// order is the wiring: value k of a per-phase power, here and in batch profiles, belongs
    /// to entry k (wye: that phase to neutral; delta: that phase to the next entry). So
    /// `["b", "c", "a"]` is the same connection turned one phase on.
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
    /// What makes a generator a battery in a [`crate::Simulation`] (generators only). Power
    /// flow does not use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<Storage>,
}

/// The energy store behind a generator: positive power discharges it, negative power charges
/// it. Powers are those at the grid connection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Storage {
    /// Usable energy between a state of charge of 0 and 1 (Wh).
    pub energy_wh: f64,
    /// State of charge at the start (default 0.5).
    #[serde(default = "default_half")]
    pub soc: f64,
    /// Lowest state of charge (default 0).
    #[serde(default)]
    pub soc_min: f64,
    /// Highest state of charge (default 1).
    #[serde(default = "default_one")]
    pub soc_max: f64,
    /// Stored over drawn energy when charging (default 0.95).
    #[serde(default = "default_efficiency")]
    pub efficiency_charge: f64,
    /// Fed-in over taken energy when discharging (default 0.95).
    #[serde(default = "default_efficiency")]
    pub efficiency_discharge: f64,
    /// Largest charging power (W; default no limit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge_max_w: Option<f64>,
    /// Largest discharging power (W; default no limit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discharge_max_w: Option<f64>,
}

const fn default_half() -> f64 {
    0.5
}

const fn default_efficiency() -> f64 {
    0.95
}

impl Storage {
    /// A half-charged store of `energy_wh` with efficiencies of 0.95 and without power limits.
    #[must_use]
    pub fn new(energy_wh: f64) -> Storage {
        Storage {
            energy_wh,
            soc: default_half(),
            soc_min: 0.0,
            soc_max: 1.0,
            efficiency_charge: default_efficiency(),
            efficiency_discharge: default_efficiency(),
            charge_max_w: None,
            discharge_max_w: None,
        }
    }

    /// The same store at another state of charge.
    #[must_use]
    pub fn soc(mut self, soc: f64) -> Storage {
        self.soc = soc;
        self
    }

    /// The same store with power limits for charging and discharging (W).
    #[must_use]
    pub fn limits(mut self, charge_max_w: f64, discharge_max_w: f64) -> Storage {
        self.charge_max_w = Some(charge_max_w);
        self.discharge_max_w = Some(discharge_max_w);
        self
    }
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
/// reduction, §4.7.3; the Q(U) characteristic of VDE-AR-N 4105:2026-03, §5.7.2.4, Fig. 7.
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
    /// Without points, a simplified curve based on VDE-AR-N 4105:2018-11, §5.7.2.
    /// It uses P/sn as a proxy for relative active power. Unity through 0.5, then linear
    /// to 0.95 (sn ≤ 4.6 kVA) or 0.90 at 1.0. No equipment class is inferred.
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
        /// Enforce equal VA shares with active power priority (default false).
        /// Preserve the active phase proportions and back off Q equally on all connections.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        watt_priority: bool,
    },
    /// Static Q(U) shape from VDE-AR-N 4105:2026-03, §5.7.2.4, Fig. 7.
    /// The caller sets reactive capability and any VA limit. No response time is imposed.
    #[serde(rename = "vde_4105_2026_q_u")]
    Vde4105Qu {
        /// Positive magnitude at either end of the curve, in var for the whole generator.
        q_max_var: f64,
        /// Enforce equal VA shares with active power priority (default false).
        /// Preserve the active phase proportions and back off Q equally on all connections.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        watt_priority: bool,
    },
    /// Active power reduced linearly from the available power at `start_pu` to zero at
    /// `end_pu`. It limits feed-in only: a generator that draws power is left alone.
    PU {
        /// Voltage in pu where the reduction starts.
        start_pu: f64,
        /// Voltage in pu where the active power reaches zero.
        end_pu: f64,
    },
    /// Voltage held at `u_pu` by the reactive power (a PV node), within the limits; at a
    /// limit the voltage departs from the set point. `u_pu` is the mean over the generator's
    /// connections, or over the same connections at `node`. Generators at one node share the
    /// reactive power equally, each within its own limits.
    Voltage {
        /// Set point `U/U_n`.
        u_pu: f64,
        /// The node whose voltage it holds, in its island (default: its own). No other
        /// generator may hold that node.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        node: Option<Id>,
        /// Voltage drop per reactive power produced, in volts (line to line) per var (all
        /// connections): the held voltage is `u_pu − slope·Q/U_n`, a static var compensator's
        /// slope (IEC 61970-301 `StaticVarCompensator.slope`; Kundur 1994, §11.2.2). Default 0.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        slope_v_per_var: Option<f64>,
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
            storage: None,
        }
    }

    /// The same generator as a battery.
    #[must_use]
    pub fn storing(mut self, storage: Storage) -> Load {
        self.storage = Some(storage);
        self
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
        self.control = Some(Control::Voltage {
            u_pu,
            node: None,
            slope_v_per_var: None,
            q_min_var: None,
            q_max_var: None,
        });
        self
    }

    /// The set point, when the generator holds a voltage.
    pub(crate) fn held_voltage(&self) -> Option<f64> {
        match self.control {
            Some(Control::Voltage { u_pu, .. }) => Some(u_pu),
            _ => None,
        }
    }

    /// The same element connected to the given phases, in this order (see [`Load::phases`]):
    /// one phase for a single-phase element, b, c, a for a connection turned one phase on.
    ///
    /// ```
    /// use gridflow::model::{Load, PowerSpec, Terminal::{A, B, C}};
    /// use gridflow::units::{Vars, Watts};
    ///
    /// let mut house = Load::new(40, 3, Watts(0.0), Vars(0.0));
    /// house.p = PowerSpec::PerPhase(vec![3000.0, 500.0, 200.0]);
    /// let turned = house.on(&[B, C, A]); // the 3 kW now load phase b
    /// # assert_eq!(turned.phases, Some(vec![B, C, A]));
    /// ```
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
