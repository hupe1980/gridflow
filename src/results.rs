//! Results as column tables, one per element type.

use crate::dense::Dense;
use crate::error::SolveMethod;
use crate::math;
use crate::model::{ElementKind, Id, Model, Side, Terminal};
use crate::network::{IdMap, Network, Pin, Port, S_BASE, Topology, control};
use crate::solve::{Case, Symmetry, load_current, pin_voltage};
use core::ops::Range;
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// Node voltages: one row per node terminal (asymmetric) or per node (symmetric, phase a).
///
/// Every voltage is against earth. The row of a node's neutral is therefore how far the
/// neutral has risen; [`NodeTable::u_neutral_pu`] gives the phases against the neutral.
///
/// ```
/// use gridflow::{FourWire, Grid, Options, Terminal, model::Impedance};
///
/// let grid = Grid::from_json(gridflow::examples::FEEDER)?
///     .four_wire(&FourWire::new(Some(Impedance::ohm(10.0))))?;
/// let solution = grid.solve(&Options::default())?;
/// let nodes = solution.nodes();
/// let rise = (0..nodes.len()).filter(|&r| nodes.terminal[r] == Terminal::N).map(|r| nodes.u()[r]).fold(0.0, f64::max);
/// println!("the neutral rises to {rise:.2} V");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeTable {
    /// Node id.
    pub node: Vec<Id>,
    /// Terminal.
    pub terminal: Vec<Terminal>,
    /// Complex phase-to-earth voltage in volts.
    pub voltage: Vec<Complex64>,
    /// Base voltage `U_n/√3` in volts.
    pub base: Vec<f64>,
    /// Whether the node is connected to a source.
    pub energized: Vec<bool>,
}

impl NodeTable {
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
    /// Voltage magnitudes in volts.
    #[must_use]
    pub fn u(&self) -> Vec<f64> {
        self.voltage.iter().map(|&v| math::abs(v)).collect()
    }
    /// Voltage magnitudes relative to `U_n/√3`.
    #[must_use]
    pub fn u_pu(&self) -> Vec<f64> {
        self.voltage.iter().zip(&self.base).map(|(v, b)| math::abs(*v) / b).collect()
    }
    /// Voltage magnitudes against the node's neutral relative to `U_n/√3`: phase to neutral, as
    /// EN 50160:2010 (§4.2, low voltage) judges four-wire grids. Against earth at a node without
    /// a neutral terminal, NaN on the neutral's own row.
    #[must_use]
    pub fn u_neutral_pu(&self) -> Vec<f64> {
        against_neutral(&self.node, &self.terminal, &self.base, &self.voltage)
    }
    /// Voltage angles in radians.
    #[must_use]
    pub fn angle(&self) -> Vec<f64> {
        self.voltage.iter().map(|&v| math::arg(v)).collect()
    }
    /// `(node, terminal, voltage)` per row, as [`crate::Grid::check`] takes them.
    pub fn voltages(&self) -> impl Iterator<Item = (Id, Terminal, Complex64)> + '_ {
        self.node.iter().zip(&self.terminal).zip(&self.voltage).map(|((&n, &t), &v)| (n, t, v))
    }
}

/// Kirchhoff's current law per supplied island: one row per island, in ascending island id.
///
/// The mismatch is the residual of the network equations at the reported voltages,
/// `F(V) = Y·V − b − i(V)` per conductor and star point (the current-injection mismatch of
/// Garcia, Pereira, Carneiro, da Costa & Martins 2000, IEEE TPWRS 15(2)), evaluated element by
/// element: branches, shunts and earthing by their admittance, loads and generators by their
/// voltage-dependent currents and controls, sources by their own impedance. It does not use the
/// solver's convergence test (the largest voltage step), so it shows how well the equations hold.
/// A node held by an ideal source (no impedance) is the island's slack and has no equation.
///
/// The relative mismatch is componentwise: at each conductor the mismatch over the sum of the
/// magnitudes of the terms that meet there (`Σ|y|·|v|` per element, `|i|` per load or generator),
/// the backward error of Oettli & Prager (1964, Numer. Math. 6, Theorem 1). Rounding alone keeps
/// it near 1e-16 even beside a stiff source, whose large terms cancel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IslandTable {
    /// The island: its lowest node id.
    pub island: Vec<Id>,
    /// Nodes in it.
    pub nodes: Vec<u32>,
    /// Switched-on sources in it.
    pub sources: Vec<u32>,
    /// Conductors whose equation was not evaluated: those of a node where a generator holds the
    /// voltage, when the voltages are given ([`crate::Grid::check`]), because that generator's
    /// reactive power is an unknown of the solve.
    pub unchecked: Vec<u32>,
    /// The current mismatch (A) at the conductor with the largest relative mismatch.
    pub mismatch: Vec<f64>,
    /// Where it is: [`ElementKind::Node`], or [`ElementKind::Transformer`] for the internal star
    /// point of a winding without earthing or neutral.
    pub kind: Vec<ElementKind>,
    /// That node or transformer.
    pub id: Vec<Id>,
    /// The node's terminal; `None` for a star point.
    pub terminal: Vec<Option<Terminal>>,
    /// The largest relative mismatch of a conductor of the island: its mismatch over the sum of
    /// the magnitudes of the currents that meet there (at least 1 mA).
    pub relative: Vec<f64>,
}

impl IslandTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.island.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.island.is_empty()
    }
    /// The largest relative mismatch of any island; 0 without islands.
    #[must_use]
    pub fn worst(&self) -> f64 {
        self.relative.iter().copied().fold(0.0, f64::max)
    }
}

/// Branch flows: one row per line, link and transformer.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BranchTable {
    /// Branch id.
    pub id: Vec<Id>,
    /// `line`, `link` or `transformer`.
    pub kind: Vec<ElementKind>,
    /// From node.
    pub from: Vec<Id>,
    /// To node.
    pub to: Vec<Id>,
    /// Active power into the branch at the from side (W).
    pub p_from: Vec<f64>,
    /// Reactive power into the branch at the from side (var).
    pub q_from: Vec<f64>,
    /// Active power into the branch at the to side (W).
    pub p_to: Vec<f64>,
    /// Reactive power into the branch at the to side (var).
    pub q_to: Vec<f64>,
    /// Largest conductor current at the from side (A).
    pub i_from: Vec<f64>,
    /// Largest conductor current at the to side (A).
    pub i_to: Vec<f64>,
    /// Lines: largest current over `i_rated_a`; transformers: largest phase current over the
    /// rated current `sn_va/(√3·u_v)` of its side; `None` without a rating.
    pub loading: Vec<Option<f64>>,
    /// Whether a side is connected to an energized node.
    pub energized: Vec<bool>,
}

impl BranchTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }
    /// Losses per branch (W): `p_from + p_to`.
    #[must_use]
    pub fn losses(&self) -> Vec<f64> {
        self.p_from.iter().zip(&self.p_to).map(|(a, b)| a + b).collect()
    }
}

/// Conductor currents and loading: one row per branch, side and conductor.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConductorTable {
    /// Branch id.
    pub id: Vec<Id>,
    /// Side.
    pub side: Vec<Side>,
    /// Conductor.
    pub terminal: Vec<Terminal>,
    /// Complex current into the branch (A).
    pub current: Vec<Complex64>,
    /// Current magnitude over the conductor's rating: `i_rated_a` for every conductor of a line,
    /// the rated current `sn_va/(√3·u_v)` of its side for a transformer phase; `None` for a
    /// transformer neutral, a link or an unrated line. A branch's
    /// [`loading`](BranchTable::loading) is the largest of its rows'.
    pub loading: Vec<Option<f64>>,
}

impl ConductorTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }
}

/// Appliance powers per connection: one row per phase connection of a load or generator
/// (`a`–`n`, `a`–`b`, …) and per conductor of a source or shunt. A symmetric solution has
/// one row per phase, each a third of the total. Rows sum to [`ApplianceTable`]'s.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConnectionTable {
    /// Appliance id.
    pub id: Vec<Id>,
    /// `source`, `load`, `generator` or `shunt`.
    pub kind: Vec<ElementKind>,
    /// Node.
    pub node: Vec<Id>,
    /// The terminal the connection starts at.
    pub terminal: Vec<Terminal>,
    /// The terminal it ends at; `None` for earth.
    pub to: Vec<Option<Terminal>>,
    /// Active power (W), same sign convention as [`ApplianceTable::p`].
    pub p: Vec<f64>,
    /// Reactive power (var), same sign convention as `p`.
    pub q: Vec<f64>,
}

impl ConnectionTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }
}

/// Appliance powers: one row per source, load, generator and shunt.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ApplianceTable {
    /// Appliance id.
    pub id: Vec<Id>,
    /// `source`, `load`, `generator` or `shunt`.
    pub kind: Vec<ElementKind>,
    /// Node.
    pub node: Vec<Id>,
    /// Active power (W): fed in by sources and generators, drawn by loads and shunts.
    pub p: Vec<f64>,
    /// Reactive power (var), same sign convention as `p`.
    pub q: Vec<f64>,
    /// Whether it is switched on and its node is energized.
    pub energized: Vec<bool>,
    /// Active magnitude withheld by P(U) or Q(U) watt priority (W), summed across connections.
    /// A reduction in charging power also counts positively.
    pub curtailed: Vec<f64>,
    /// Whether a control reaches a characteristic endpoint or capability limit, or reduces P.
    pub limited: Vec<bool>,
}

impl ApplianceTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }
    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }
}

/// A converged power flow.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    pub(crate) symmetry: Symmetry,
    pub(crate) method: SolveMethod,
    pub(crate) iterations: u32,
    pub(crate) residuals: Vec<f64>,
    pub(crate) tolerance: f64,
    pub(crate) nodes: NodeTable,
    pub(crate) branches: BranchTable,
    pub(crate) conductors: ConductorTable,
    pub(crate) appliances: ApplianceTable,
    pub(crate) connections: ConnectionTable,
    pub(crate) regulators: crate::regulate::RegulatorTable,
    pub(crate) islands: IslandTable,
    pub(crate) losses: f64,
    pub(crate) lookup: Lookup,
}

/// Where each node's and branch's rows are, built on the first lookup so that a solution nobody
/// looks up pays nothing. A cache of the tables: always equal, cloned empty.
#[derive(Default)]
pub(crate) struct Lookup {
    nodes: OnceLock<IdMap<Id, Range<usize>>>,
    /// Branch id → (row of the branch table, rows of the conductor table).
    branches: OnceLock<IdMap<Id, (usize, Range<usize>)>>,
}

impl Clone for Lookup {
    fn clone(&self) -> Lookup {
        Lookup::default()
    }
}

impl PartialEq for Lookup {
    fn eq(&self, _: &Lookup) -> bool {
        true
    }
}

impl core::fmt::Debug for Lookup {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Lookup")
    }
}

/// The rows of each id in `ids`, from its first row to its last (tables write an element's
/// rows together; a lookup still checks the id of every row it reads).
fn ranges(ids: &[Id]) -> IdMap<Id, Range<usize>> {
    let mut map: IdMap<Id, Range<usize>> = IdMap::default();
    map.reserve(ids.len());
    for (k, &id) in ids.iter().enumerate() {
        map.entry(id).and_modify(|r| r.end = k + 1).or_insert(k..k + 1);
    }
    map
}

/// Rotation of phase `terminal` against phase a in a symmetric solution; `None` for the neutral.
fn rotation(terminal: Terminal) -> Option<Complex64> {
    match terminal {
        Terminal::A => Some(Complex64::new(1.0, 0.0)),
        Terminal::B => Some(math::polar(1.0, -2.0 * core::f64::consts::PI / 3.0)),
        Terminal::C => Some(math::polar(1.0, 2.0 * core::f64::consts::PI / 3.0)),
        Terminal::N => None,
    }
}

impl Solution {
    /// Symmetric or asymmetric.
    #[must_use]
    pub fn symmetry(&self) -> Symmetry {
        self.symmetry
    }
    /// Kirchhoff's current law per supplied island at these voltages; empty for a fault.
    #[must_use]
    pub fn islands(&self) -> &IslandTable {
        &self.islands
    }
    /// The method that converged.
    #[must_use]
    pub fn method(&self) -> SolveMethod {
        self.method
    }
    /// Iterations of that method.
    #[must_use]
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    /// Residual per iteration: largest voltage change in per unit.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }
    /// The tolerance reached.
    #[must_use]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }
    /// The gridflow version that computed this solution.
    #[must_use]
    pub fn version(&self) -> &'static str {
        crate::VERSION
    }
    /// Node voltages.
    #[must_use]
    pub fn nodes(&self) -> &NodeTable {
        &self.nodes
    }
    /// Branch flows.
    #[must_use]
    pub fn branches(&self) -> &BranchTable {
        &self.branches
    }
    /// Conductor currents and loading.
    #[must_use]
    pub fn conductors(&self) -> &ConductorTable {
        &self.conductors
    }
    /// Appliance powers.
    #[must_use]
    pub fn appliances(&self) -> &ApplianceTable {
        &self.appliances
    }

    /// Appliance powers per phase connection.
    #[must_use]
    pub fn connections(&self) -> &ConnectionTable {
        &self.connections
    }

    /// Tap regulators: position, controlled voltage and state.
    #[must_use]
    pub fn regulators(&self) -> &crate::regulate::RegulatorTable {
        &self.regulators
    }
    /// Total losses (W): branches and earthing impedances.
    #[must_use]
    pub fn losses(&self) -> f64 {
        self.losses
    }

    /// The row of a node terminal in the node table; in a symmetric solution the node's one row.
    fn node_row(&self, node: Id, terminal: Terminal) -> Option<usize> {
        let t = &self.nodes;
        let mut rows = self.lookup.nodes.get_or_init(|| ranges(&t.node)).get(&node)?.clone();
        let symmetric = self.symmetry == Symmetry::Symmetric;
        rows.find(|&r| t.node[r] == node && (symmetric || t.terminal[r] == terminal))
    }

    /// The row of a branch side and conductor in the conductor table, with the branch's row in
    /// the branch table; in a symmetric solution the side's one row.
    fn conductor_row(&self, branch: Id, side: Side, terminal: Terminal) -> Option<(usize, usize)> {
        let t = &self.conductors;
        let (b, mut rows) = self
            .lookup
            .branches
            .get_or_init(|| {
                let mut rows = ranges(&t.id);
                let mut map: IdMap<Id, (usize, Range<usize>)> = IdMap::default();
                map.reserve(self.branches.len());
                for (b, &id) in self.branches.id.iter().enumerate() {
                    map.insert(id, (b, rows.remove(&id).unwrap_or(0..0)));
                }
                map
            })
            .get(&branch)?
            .clone();
        let symmetric = self.symmetry == Symmetry::Symmetric;
        let r = rows
            .find(|&r| t.id[r] == branch && t.side[r] == side && (symmetric || t.terminal[r] == terminal))?;
        Some((b, r))
    }

    /// The complex phase-to-earth voltage of a node terminal (V). In symmetric solutions
    /// phases b and c are phase a rotated by −120° and +120°, and the neutral is at earth.
    #[must_use]
    pub fn voltage(&self, node: Id, terminal: Terminal) -> Option<Complex64> {
        let v = self.nodes.voltage[self.node_row(node, terminal)?];
        if self.symmetry == Symmetry::Symmetric {
            return Some(rotation(terminal).map_or(Complex64::new(0.0, 0.0), |r| v * r));
        }
        Some(v)
    }

    /// The phase-to-earth voltage magnitude of a node terminal relative to `U_n/√3`.
    #[must_use]
    pub fn u_pu(&self, node: Id, terminal: Terminal) -> Option<f64> {
        let r = self.node_row(node, terminal)?;
        Some(math::abs(self.voltage(node, terminal)?) / self.nodes.base[r])
    }

    /// The phase-to-neutral voltage magnitude of a node terminal relative to `U_n/√3`, as
    /// EN 50160:2010 (§4.2, low voltage) judges four-wire grids: the value of
    /// [`NodeTable::u_neutral_pu`]. Against earth at a node without a neutral terminal (and in a
    /// symmetric solution), NaN for the neutral itself.
    #[must_use]
    pub fn u_neutral_pu(&self, node: Id, terminal: Terminal) -> Option<f64> {
        let r = self.node_row(node, terminal)?;
        if terminal == Terminal::N {
            return Some(f64::NAN);
        }
        let t = &self.nodes;
        let v = self.voltage(node, terminal)?;
        Some(match self.node_row(node, Terminal::N) {
            Some(n) if self.symmetry == Symmetry::Asymmetric => math::abs(v - t.voltage[n]) / t.base[r],
            _ => math::abs(v) / t.base[r],
        })
    }

    /// The complex current into a branch at one side and conductor (A): a row of
    /// [`ConductorTable`]. In symmetric solutions phases b and c are phase a rotated by −120°
    /// and +120°, and the neutral carries none.
    #[must_use]
    pub fn current(&self, branch: Id, side: Side, terminal: Terminal) -> Option<Complex64> {
        let (_, r) = self.conductor_row(branch, side, terminal)?;
        let i = self.conductors.current[r];
        if self.symmetry == Symmetry::Symmetric {
            return Some(rotation(terminal).map_or(Complex64::new(0.0, 0.0), |rot| i * rot));
        }
        Some(i)
    }

    /// The loading of one conductor of a branch side, as [`ConductorTable::loading`] defines it;
    /// `None` without a rating. In symmetric solutions phases b and c are loaded as phase a, and
    /// the neutral of a rated line carries none.
    #[must_use]
    pub fn loading(&self, branch: Id, side: Side, terminal: Terminal) -> Option<f64> {
        let (b, r) = self.conductor_row(branch, side, terminal)?;
        let loading = self.conductors.loading[r];
        if self.symmetry == Symmetry::Symmetric && terminal == Terminal::N {
            return loading.filter(|_| self.branches.kind[b] == ElementKind::Line).map(|_| 0.0);
        }
        loading
    }
}

/// Node voltages of every scenario of a batch.
///
/// The keys hold one entry per row of [`NodeTable`], in its order. `voltage` is
/// scenario-major: entry `k * rows + r` belongs to scenario `k` and row `r`. A scenario that
/// failed is NaN throughout. As in [`NodeTable`], a neutral's row is its voltage to earth.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchNodes {
    /// Supply per scenario and row. False for failed scenarios, which must be
    /// distinguished from outages with [`crate::BatchSolution::ok`].
    pub energized: Vec<bool>,
    /// Node id, one per row.
    pub node: Vec<Id>,
    /// Terminal, one per row.
    pub terminal: Vec<Terminal>,
    /// Base voltage `U_n/√3` in volts, one per row.
    pub base: Vec<f64>,
    /// Complex phase-to-earth voltage in volts, scenario-major.
    pub voltage: Vec<Complex64>,
}

impl BatchNodes {
    /// Number of rows (node terminals) per scenario.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.node.len()
    }
    /// Voltage magnitudes in per unit of `base`, scenario-major.
    #[must_use]
    pub fn u_pu(&self) -> Vec<f64> {
        let n = self.rows().max(1);
        self.voltage.iter().enumerate().map(|(i, v)| math::abs(*v) / self.base[i % n]).collect()
    }
    /// Voltage magnitudes against the node's neutral in per unit of `base`, scenario-major: phase
    /// to neutral, as EN 50160:2010 (§4.2, low voltage) judges four-wire grids. Against earth at a
    /// node without a neutral terminal, NaN on the neutral's own row.
    #[must_use]
    pub fn u_neutral_pu(&self) -> Vec<f64> {
        against_neutral(&self.node, &self.terminal, &self.base, &self.voltage)
    }
}

/// `|U − U_N| / base` per row of scenario-major voltages whose rows are keyed by `node` and
/// `terminal`; see [`BatchNodes::u_neutral_pu`].
fn against_neutral(node: &[Id], terminal: &[Terminal], base: &[f64], voltage: &[Complex64]) -> Vec<f64> {
    let rows = node.len();
    if rows == 0 {
        return Vec::new();
    }
    let neutral = neutral_rows(node, terminal);
    voltage.chunks_exact(rows).flat_map(|v| neutral_pu(&neutral, base, v)).collect()
}

/// Map each terminal to the neutral of its own node, independently of terminal order.
pub(crate) fn neutral_rows(node: &[Id], terminal: &[Terminal]) -> Vec<Option<usize>> {
    let neutrals: BTreeMap<Id, usize> = node
        .iter()
        .zip(terminal)
        .enumerate()
        .filter_map(|(r, (&id, &t))| (t == Terminal::N).then_some((id, r)))
        .collect();
    node.iter().map(|id| neutrals.get(id).copied()).collect()
}

/// One scenario of phase voltages, EN 50160:2010 §4.2, see [`BatchNodes::u_neutral_pu`].
pub(crate) fn neutral_pu<'a>(
    neutral: &'a [Option<usize>],
    base: &'a [f64],
    v: &'a [Complex64],
) -> impl Iterator<Item = f64> + 'a {
    neutral.iter().enumerate().map(|(r, &n)| match n {
        Some(n) if n == r => f64::NAN,
        Some(n) => math::abs(v[r] - v[n]) / base[r],
        None => math::abs(v[r]) / base[r],
    })
}

/// Phase voltage magnitudes and supply flags from [`crate::BatchSolution::voltages`].
/// Keys have the same order as [`BatchNodes`]. Values are scenario-major.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchVoltages {
    /// Node id, one per row.
    pub node: Vec<Id>,
    /// Terminal, one per row.
    pub terminal: Vec<Terminal>,
    /// As in [`BatchNodes::u_neutral_pu`]. NaN on neutral rows and failed scenarios.
    pub u_neutral_pu: Vec<f64>,
    /// Supply per row and scenario. Check [`crate::BatchSolution::ok`] before interpreting false.
    pub energized: Vec<bool>,
}

impl BatchVoltages {
    /// Number of terminal rows per scenario.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.node.len()
    }
}

/// Branch loadings from [`crate::BatchSolution::loadings`], in [`BranchTable`] order.
/// Keys appear once. Entry `k * rows + r` belongs to scenario `k` and row `r`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchLoadings {
    /// Branch id per row.
    pub id: Vec<Id>,
    /// Line, link or transformer per row.
    pub kind: Vec<ElementKind>,
    /// Fraction of rating. NaN for links, unrated lines and failed scenarios.
    /// Check [`crate::BatchSolution::ok`] to distinguish failures.
    pub loading: Vec<f64>,
}

impl BatchLoadings {
    /// Number of branches per scenario.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.id.len()
    }
}

/// Branch and appliance results of every scenario of a batch, from
/// [`BatchSolution::flows`](crate::BatchSolution::flows).
///
/// Value columns are scenario-major: entry `k * rows + r` belongs to scenario `k` and row `r`,
/// with rows in the order of the single-solution tables ([`BranchTable`], [`ApplianceTable`]).
/// A scenario that failed is NaN throughout.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchFlows {
    /// Branch ids, one per branch row.
    pub branch_id: Vec<Id>,
    /// Branch kinds, one per branch row.
    pub branch_kind: Vec<ElementKind>,
    /// Active power into the branch at its from side (W).
    pub p_from: Vec<f64>,
    /// Reactive power into the branch at its from side (var).
    pub q_from: Vec<f64>,
    /// Active power into the branch at its to side (W).
    pub p_to: Vec<f64>,
    /// Reactive power into the branch at its to side (var).
    pub q_to: Vec<f64>,
    /// Largest conductor current at the from side (A).
    pub i_from: Vec<f64>,
    /// Largest conductor current at the to side (A).
    pub i_to: Vec<f64>,
    /// Loading (see [`BranchTable::loading`]); NaN where no rating is given.
    pub loading: Vec<f64>,
    /// Appliance ids, one per appliance row.
    pub appliance_id: Vec<Id>,
    /// Appliance kinds, one per appliance row.
    pub appliance_kind: Vec<ElementKind>,
    /// Appliance active power (W), signs as in [`ApplianceTable::p`].
    pub p: Vec<f64>,
    /// Appliance reactive power (var).
    pub q: Vec<f64>,
    /// Curtailed active power (W), see [`ApplianceTable::curtailed`].
    pub curtailed: Vec<f64>,
    /// Control limited, see [`ApplianceTable::limited`]; false where a scenario failed.
    pub limited: Vec<bool>,
    /// Total losses per scenario (W).
    pub losses: Vec<f64>,
}

impl BatchFlows {
    /// Append one scenario's tables, or NaN rows for a failed scenario.
    pub(crate) fn push(&mut self, tables: Option<&Tables>) {
        let (nb, na) = (self.branch_id.len(), self.appliance_id.len());
        let nan = |n| std::iter::repeat_n(f64::NAN, n);
        let Some(t) = tables else {
            for c in [&mut self.p_from, &mut self.q_from, &mut self.p_to, &mut self.q_to] {
                c.extend(nan(nb));
            }
            for c in [&mut self.i_from, &mut self.i_to, &mut self.loading] {
                c.extend(nan(nb));
            }
            self.p.extend(nan(na));
            self.q.extend(nan(na));
            self.curtailed.extend(nan(na));
            self.limited.extend(std::iter::repeat_n(false, na));
            self.losses.push(f64::NAN);
            return;
        };
        let b = &t.branches;
        self.p_from.extend(&b.p_from);
        self.q_from.extend(&b.q_from);
        self.p_to.extend(&b.p_to);
        self.q_to.extend(&b.q_to);
        self.i_from.extend(&b.i_from);
        self.i_to.extend(&b.i_to);
        self.loading.extend(b.loading.iter().map(|l| l.unwrap_or(f64::NAN)));
        self.p.extend(&t.appliances.p);
        self.q.extend(&t.appliances.q);
        self.curtailed.extend(&t.appliances.curtailed);
        self.limited.extend(&t.appliances.limited);
        self.losses.push(t.losses);
    }

    /// Append another part (later scenarios with the same rows).
    pub(crate) fn append(&mut self, mut other: BatchFlows) {
        for (a, b) in [
            (&mut self.p_from, &mut other.p_from),
            (&mut self.q_from, &mut other.q_from),
            (&mut self.p_to, &mut other.p_to),
            (&mut self.q_to, &mut other.q_to),
            (&mut self.i_from, &mut other.i_from),
            (&mut self.i_to, &mut other.i_to),
            (&mut self.loading, &mut other.loading),
            (&mut self.p, &mut other.p),
            (&mut self.q, &mut other.q),
            (&mut self.curtailed, &mut other.curtailed),
            (&mut self.losses, &mut other.losses),
        ] {
            a.append(b);
        }
        self.limited.append(&mut other.limited);
    }

    /// Number of scenarios.
    #[must_use]
    pub fn scenarios(&self) -> usize {
        self.losses.len()
    }
}

/// Everything computed from a converged state.
pub(crate) struct Tables {
    pub nodes: NodeTable,
    pub branches: BranchTable,
    pub conductors: ConductorTable,
    pub appliances: ApplianceTable,
    pub connections: ConnectionTable,
    pub losses: f64,
    /// Per free pin: the current balance of every element at it, and the sum of the magnitudes
    /// of the terms that meet there (A).
    pub balance: Vec<(f64, f64)>,
}

struct Flow {
    p: [f64; 2],
    q: [f64; 2],
    i: [f64; 2],
    /// Largest phase-conductor current (a, b, c; not the neutral) per side (A).
    phase: [f64; 2],
}

/// Fill the loading of the conductor rows from `start` on: current magnitude over `rating(side,
/// terminal)`, none without a rating.
fn rate(c: &mut ConductorTable, start: usize, rating: impl Fn(Side, Terminal) -> Option<f64>) {
    for k in start..c.len() {
        let r = rating(c.side[k], c.terminal[k]);
        c.loading.push(r.map(|r| math::abs(c.current[k]) / r));
    }
}

/// Compute all tables from the free pin voltages `v` (per unit).
pub(crate) fn tables(
    net: &Network,
    model: &Model,
    topology: &Topology,
    case: &Case,
    v: &[Complex64],
) -> Tables {
    let scale = if net.symmetric { 3.0 } else { 1.0 };
    let volt = |pin: Pin| pin_voltage(pin, v, &case.fixed);
    // Injection powers with the voltage-dependent controls at the solved state.
    let mut powers = Vec::new();
    control::effective(net, case, v, &mut powers);
    let control_state = control::state(net, case, v, scale);
    let mut nodes = NodeTable::default();
    for r in &net.rows {
        nodes.node.push(r.node);
        nodes.terminal.push(r.terminal);
        nodes.voltage.push(volt(r.pin) * r.base * r.rotation);
        nodes.base.push(r.base);
        nodes.energized.push(r.energized);
    }

    // Currents of every stamp, and the current leaving each free pin into non-source elements.
    let mut leaving = vec![Complex64::new(0.0, 0.0); net.free_base.len()];
    // Currents into sources' own stamps, and per pin the sum of the magnitudes of the terms
    // that meet there, `Σ|y|·|v|` per stamp row and `|i|` per load or generator (per unit).
    let mut into_sources = vec![Complex64::new(0.0, 0.0); net.free_base.len()];
    let mut scale_of = vec![0.0f64; net.free_base.len()];
    let mut at_node: IdMap<(Id, Terminal), Complex64> = IdMap::default();
    let track_nodes = !model.links.is_empty();
    // Stamp currents, flat: stamp `k` owns `currents[offsets[k]..offsets[k + 1]]`.
    let mut offsets = Vec::with_capacity(net.stamps.len() + 1);
    let mut currents: Vec<Complex64> = Vec::with_capacity(net.stamps.iter().map(|s| s.pins.len()).sum());
    for s in &net.stamps {
        offsets.push(currents.len());
        let m = s.pins.len();
        for (row, &p) in s.y.data.chunks(m.max(1)).zip(&s.pins) {
            let i: Complex64 = row.iter().zip(&s.pins).map(|(y, &q)| y * volt(q)).sum();
            currents.push(i);
            if let Pin::Free(f) = p {
                if s.kind == ElementKind::Source {
                    into_sources[f] += i;
                } else {
                    leaving[f] += i;
                }
                scale_of[f] +=
                    row.iter().zip(&s.pins).map(|(y, &q)| math::abs(*y) * math::abs(volt(q))).sum::<f64>();
            }
        }
        if track_nodes && s.kind != ElementKind::Source {
            let i = &currents[currents.len() - m..];
            for (k, port) in s.ports.iter().enumerate() {
                if let Port::Conductor { node, terminal, .. } = *port {
                    *at_node.entry((node, terminal)).or_default() += i[k] * S_BASE / s.bases[k];
                }
            }
        }
    }
    offsets.push(currents.len());
    let current_of = |k: usize| currents.get(offsets[k]..offsets[k + 1]).unwrap_or_default();

    // Appliances (loads first, because sources balance them).
    let mut appliances = ApplianceTable::default();
    let mut rows: Vec<(f64, f64)> = vec![(0.0, 0.0); net.appliances.len()];
    // Per connection: appliance, terminal, other terminal (None: earth), power (W, var).
    let mut parts: Vec<(usize, Terminal, Option<Terminal>, Complex64)> =
        Vec::with_capacity(net.injections.len() + 4 * net.stamps.len().saturating_sub(net.branch_stamps));
    for (k, a) in net.appliances.iter().enumerate() {
        if !matches!(a.kind, ElementKind::Load | ElementKind::Generator) {
            continue;
        }
        let mut s_total = Complex64::new(0.0, 0.0);
        let base = model_base(model, topology, a.node);
        for idx in a.injections.clone() {
            let (Some(inj), Some(&s)) = (net.injections.get(idx), powers.get(idx)) else { continue };
            let u = volt(inj.from) - volt(inj.to);
            let i = match &case.drawn {
                Some(drawn) => drawn.get(idx).copied().unwrap_or_default(),
                None => load_current(inj.k, inj.vn, s, u),
            };
            let part = u * i.conj() * S_BASE * scale;
            s_total += part;
            let sign = if a.kind == ElementKind::Generator { -1.0 } else { 1.0 };
            parts.push((k, inj.at.0, inj.at.1, part * sign));
            if let Pin::Free(f) = inj.from {
                leaving[f] += i;
                scale_of[f] += math::abs(i);
            }
            if let Pin::Free(f) = inj.to {
                leaving[f] -= i;
                scale_of[f] += math::abs(i);
            }
            if track_nodes {
                *at_node.entry((a.node, inj.at.0)).or_default() += i * S_BASE / base;
                if let Some(t) = inj.at.1 {
                    *at_node.entry((a.node, t)).or_default() -= i * S_BASE / base;
                }
            }
        }
        let sign = if a.kind == ElementKind::Generator { -1.0 } else { 1.0 };
        rows[k] = (sign * s_total.re, sign * s_total.im);
    }
    // Sources: by current balance at their node when alone there (exact even for a stiff
    // source); by their own stamp when several share a node.
    let mut per_topo: IdMap<usize, usize> = IdMap::default();
    for a in net.appliances.iter().filter(|a| a.kind == ElementKind::Source && a.stamp.is_some()) {
        if let Some(&i) = topology.index.get(&a.node) {
            *per_topo.entry(topology.topo[i]).or_default() += 1;
        }
    }
    for (k, a) in net.appliances.iter().enumerate() {
        let Some(si) = a.stamp else { continue };
        let Some(stamp) = net.stamps.get(si) else { continue };
        let i = current_of(si);
        let mut s_total = Complex64::new(0.0, 0.0);
        let alone = topology.index.get(&a.node).is_some_and(|&i| per_topo.get(&topology.topo[i]) == Some(&1));
        for (j, port) in stamp.ports.iter().enumerate() {
            if !matches!(port, Port::Conductor { .. }) {
                continue;
            }
            let pin = stamp.pins[j];
            let current = if a.kind == ElementKind::Source {
                match (alone, pin) {
                    (true, Pin::Free(f)) => leaving[f],
                    _ => -i[j],
                }
            } else {
                i[j]
            };
            let part = volt(pin) * current.conj() * S_BASE * scale;
            s_total += part;
            if let Port::Conductor { terminal, .. } = *port {
                parts.push((k, terminal, None, part));
            }
            if track_nodes
                && a.kind == ElementKind::Source
                && let Port::Conductor { node, terminal, .. } = *port
            {
                *at_node.entry((node, terminal)).or_default() -= current * S_BASE / stamp.bases[j];
            }
        }
        rows[k] = (s_total.re, s_total.im);
    }
    for (k, a) in net.appliances.iter().enumerate() {
        appliances.id.push(a.id);
        appliances.kind.push(a.kind);
        appliances.node.push(a.node);
        appliances.p.push(rows[k].0);
        appliances.q.push(rows[k].1);
        appliances.energized.push(a.energized && case.status.get(k).copied().unwrap_or(false));
        let (curtailed, limited) = control_state.get(k).copied().unwrap_or((0.0, false));
        appliances.curtailed.push(curtailed);
        appliances.limited.push(limited);
    }
    parts.sort_by_key(|part| part.0);
    let rows_out = if net.symmetric { 3 * parts.len() } else { parts.len() };
    let mut connections = ConnectionTable {
        id: Vec::with_capacity(rows_out),
        kind: Vec::with_capacity(rows_out),
        node: Vec::with_capacity(rows_out),
        terminal: Vec::with_capacity(rows_out),
        to: Vec::with_capacity(rows_out),
        p: Vec::with_capacity(rows_out),
        q: Vec::with_capacity(rows_out),
    };
    let mut push = |a: &crate::network::Appliance, terminal, to, s: Complex64| {
        connections.id.push(a.id);
        connections.kind.push(a.kind);
        connections.node.push(a.node);
        connections.terminal.push(terminal);
        connections.to.push(to);
        connections.p.push(s.re);
        connections.q.push(s.im);
    };
    for (k, terminal, to, s) in parts {
        let Some(a) = net.appliances.get(k) else { continue };
        if net.symmetric {
            // Balanced by construction: a third per phase.
            for t in Terminal::PHASES {
                push(a, t, to, s / 3.0);
            }
        } else {
            push(a, terminal, to, s);
        }
    }

    // Branches in model order: lines, links, transformers.
    let mut branches = BranchTable::default();
    let mut conductors = ConductorTable::default();
    let mut losses = 0.0;
    let stamp_flow = |k: usize, conductors: &mut ConductorTable| -> Flow {
        let s = &net.stamps[k];
        let i = current_of(k);
        let mut f = Flow { p: [0.0; 2], q: [0.0; 2], i: [0.0; 2], phase: [0.0; 2] };
        let mut power = [Complex64::new(0.0, 0.0); 2];
        for (j, port) in s.ports.iter().enumerate() {
            let Port::Conductor { side, terminal, .. } = *port else { continue };
            let side_index = usize::from(side == Side::To);
            let current = i[j] * S_BASE / s.bases[j];
            power[side_index] += volt(s.pins[j]) * i[j].conj() * S_BASE * scale;
            f.i[side_index] = f.i[side_index].max(math::abs(current));
            if terminal != Terminal::N {
                f.phase[side_index] = f.phase[side_index].max(math::abs(current));
            }
            conductors.id.push(s.id);
            conductors.side.push(side);
            conductors.terminal.push(terminal);
            conductors.current.push(current);
        }
        for k in 0..2 {
            f.p[k] = power[k].re;
            f.q[k] = power[k].im;
        }
        f
    };
    let push = |branches: &mut BranchTable, id, kind, from, to, f: Flow, loading, energized| {
        branches.id.push(id);
        branches.kind.push(kind);
        branches.from.push(from);
        branches.to.push(to);
        branches.p_from.push(f.p[0]);
        branches.q_from.push(f.q[0]);
        branches.p_to.push(f.p[1]);
        branches.q_to.push(f.q[1]);
        branches.i_from.push(f.i[0]);
        branches.i_to.push(f.i[1]);
        branches.loading.push(loading);
        branches.energized.push(energized);
    };
    let zero = || Flow { p: [0.0; 2], q: [0.0; 2], i: [0.0; 2], phase: [0.0; 2] };
    for (l, stamp) in model.lines.iter().zip(&net.line_stamps) {
        let energized = (l.from_status && topology.node_energized(l.from))
            || (l.to_status && topology.node_energized(l.to));
        let start = conductors.len();
        let f = stamp.map_or_else(zero, |k| stamp_flow(k, &mut conductors));
        rate(&mut conductors, start, |_, _| l.i_rated.map(|r| r.0));
        losses += f.p[0] + f.p[1];
        let loading = l.i_rated.map(|r| f.i[0].max(f.i[1]) / r.0);
        push(&mut branches, l.id, ElementKind::Line, l.from, l.to, f, loading, energized);
    }
    let link_flows = if track_nodes { links(net, model, topology, &at_node) } else { Vec::new() };
    // The first row of each node; its terminals follow.
    let mut first_row: IdMap<Id, usize> = IdMap::default();
    if track_nodes {
        for (k, r) in net.rows.iter().enumerate() {
            first_row.entry(r.node).or_insert(k);
        }
    }
    for (l, flow) in model.links.iter().zip(&link_flows) {
        let energized = topology.node_energized(l.from) || topology.node_energized(l.to);
        let mut f = zero();
        if let Some(currents) = flow {
            let mut power = Complex64::new(0.0, 0.0);
            let first = first_row.get(&l.from).copied().unwrap_or(net.rows.len());
            let rows = net.rows.iter().zip(&nodes.voltage).skip(first).take_while(|(r, _)| r.node == l.from);
            for (r, v) in rows {
                let current = currents[r.terminal as usize];
                power += v * current.conj() * scale;
                f.i[0] = f.i[0].max(math::abs(current));
                f.i[1] = f.i[0];
                for side in [Side::From, Side::To] {
                    conductors.id.push(l.id);
                    conductors.side.push(side);
                    conductors.terminal.push(r.terminal);
                    conductors.current.push(if side == Side::From { current } else { -current });
                    conductors.loading.push(None);
                }
            }
            f.p = [power.re, -power.re];
            f.q = [power.im, -power.im];
        }
        push(&mut branches, l.id, ElementKind::Link, l.from, l.to, f, None, energized);
    }
    for (t, stamp) in model.transformers.iter().zip(&net.transformer_stamps) {
        let energized = (t.from_status && topology.node_energized(t.from))
            || (t.to_status && topology.node_energized(t.to));
        let start = conductors.len();
        let f = stamp.map_or_else(zero, |k| stamp_flow(k, &mut conductors));
        losses += f.p[0] + f.p[1];
        // Rated line current per side, `S_r/(√3·U_r)` (IEC 60076-1:2011, §3.4, rated quantities); the worst
        // phase counts, so unbalance is not averaged away. The neutral has no rating.
        let rated = |u: f64| t.sn.0 / (3f64.sqrt() * u);
        rate(&mut conductors, start, |side, terminal| {
            (terminal != Terminal::N).then(|| rated(if side == Side::From { t.u1.0 } else { t.u2.0 }))
        });
        let loading = Some((f.phase[0] / rated(t.u1.0)).max(f.phase[1] / rated(t.u2.0)));
        push(&mut branches, t.id, ElementKind::Transformer, t.from, t.to, f, loading, energized);
    }
    // Earthing impedances at nodes.
    for (k, s) in net.stamps.iter().enumerate().take(net.branch_stamps) {
        if s.kind == ElementKind::Node {
            let i = current_of(k);
            for (j, &p) in s.pins.iter().enumerate() {
                losses += (volt(p) * i[j].conj()).re * S_BASE * scale;
            }
        }
    }
    let balance = leaving
        .iter()
        .zip(&into_sources)
        .zip(&scale_of)
        .zip(&net.free_base)
        .map(|(((l, s), m), base)| (math::abs(l + s) * S_BASE / base, m * S_BASE / base))
        .collect();
    Tables { nodes, branches, conductors, appliances, connections, losses, balance }
}

/// Branch loadings alone, in the rows of [`BranchTable`] (lines, links, transformers), on the
/// terms of [`tables`]: NaN for links and lines without a rating. The part of the tables a
/// limit check needs, without appliances, conductors or controls.
pub(crate) fn loadings(
    net: &Network,
    model: &Model,
    fixed: &[Complex64],
    v: &[Complex64],
    out: &mut Vec<f64>,
) {
    loading_terms(net, model, fixed, v, None, |l, _| out.push(l));
}

/// The derivatives of [`loadings`] along a change `dv` of the free pin voltages (fixed pins
/// held) and of the `admittance` of one stamp: the derivative of the conductor that carries the
/// largest loading, `d|i| = Re(ī·di)/|i|`; among conductors that carry it equally, the largest
/// derivative (the one-sided derivative of the maximum). NaN where the loading is.
pub(crate) fn loading_slopes(
    net: &Network,
    model: &Model,
    fixed: &[Complex64],
    v: &[Complex64],
    dv: &[Complex64],
    admittance: Option<(usize, &Dense)>,
    out: &mut Vec<f64>,
) {
    loading_terms(net, model, fixed, v, Some((dv, admittance)), |l, d| {
        out.push(if l.is_nan() { f64::NAN } else { d });
    });
}

/// A current or loading and its derivative.
type Pair = (f64, f64);

/// Keep the exact maximum. Near a balanced tie only the directional slope uses
/// a tolerance, selecting the conductor that rises faster (see [`loading_slopes`]).
fn larger(a: Pair, b: Pair) -> Pair {
    let peak = a.0.max(b.0);
    let slope = if (b.0 - a.0).abs() <= 1e-9 * peak {
        a.1.max(b.1)
    } else if b.0 > a.0 {
        b.1
    } else {
        a.1
    };
    (peak, slope)
}

#[test]
fn near_ties_keep_the_exact_loading() {
    let higher = (1.0 + 5e-10, 0.0);
    let lower = (1.0, 1.0);
    assert_eq!(larger(lower, higher), (higher.0, 1.0));
    assert_eq!(larger(higher, lower), (higher.0, 1.0));
    assert_eq!(larger((1.0, 0.0), higher), higher);
}

/// A change of the free pin voltages and of the admittance of one stamp.
type Change<'a> = (&'a [Complex64], Option<(usize, &'a Dense)>);

/// Per branch row: the loading and its derivative along `change` (zero without one).
fn loading_terms(
    net: &Network,
    model: &Model,
    fixed: &[Complex64],
    v: &[Complex64],
    change: Option<Change<'_>>,
    mut emit: impl FnMut(f64, f64),
) {
    let zero = Complex64::new(0.0, 0.0);
    let volt = |pin: Pin| pin_voltage(pin, v, fixed);
    let dvolt = |pin: Pin| match (pin, change) {
        (Pin::Free(i), Some((dv, _))) => dv.get(i).copied().unwrap_or(zero),
        _ => zero,
    };
    // Largest conductor current and largest phase-conductor current per side (A), each with
    // its derivative.
    let currents = |k: usize| -> ([Pair; 2], [Pair; 2]) {
        let (mut all, mut phase) = ([(0.0, 0.0); 2], [(0.0, 0.0); 2]);
        let Some(s) = net.stamps.get(k) else { return (all, phase) };
        let m = s.pins.len();
        for (j, (row, port)) in s.y.data.chunks(m.max(1)).zip(&s.ports).enumerate() {
            let Port::Conductor { side, terminal, .. } = *port else { continue };
            let i: Complex64 = row.iter().zip(&s.pins).map(|(y, &q)| y * volt(q)).sum();
            // Match the order of operations in the conductor table, including rounding.
            let a = math::abs(i * S_BASE / s.bases[j]);
            let da = if change.is_some() && a > 0.0 {
                let mut di: Complex64 = row.iter().zip(&s.pins).map(|(y, &q)| y * dvolt(q)).sum();
                if let Some((_, Some((changed, dy)))) = change
                    && changed == k
                {
                    di += (0..m).map(|c| dy.get(j, c) * volt(s.pins[c])).sum::<Complex64>();
                }
                (i.conj() * di).re / math::abs(i) * (S_BASE / s.bases[j])
            } else {
                0.0
            };
            let side = usize::from(side == Side::To);
            all[side] = larger(all[side], (a, da));
            if terminal != Terminal::N {
                phase[side] = larger(phase[side], (a, da));
            }
        }
        (all, phase)
    };
    let none = [(0.0, 0.0); 2];
    for (l, stamp) in model.lines.iter().zip(&net.line_stamps) {
        let (i, _) = stamp.map_or((none, none), currents);
        let (a, da) = larger(i[0], i[1]);
        match l.i_rated {
            Some(r) => emit(a / r.0, da / r.0),
            None => emit(f64::NAN, f64::NAN),
        }
    }
    for _ in &model.links {
        emit(f64::NAN, f64::NAN);
    }
    for (t, stamp) in model.transformers.iter().zip(&net.transformer_stamps) {
        let (_, phase) = stamp.map_or((none, none), currents);
        let rated = |u: f64| t.sn.0 / (3f64.sqrt() * u);
        let (r1, r2) = (rated(t.u1.0), rated(t.u2.0));
        let (a, da) = larger((phase[0].0 / r1, phase[0].1 / r1), (phase[1].0 / r2, phase[1].1 / r2));
        emit(a, da);
    }
}

fn model_base(model: &Model, topology: &Topology, node: Id) -> f64 {
    topology.index.get(&node).and_then(|&i| model.nodes.get(i)).map_or(1.0, |n| n.u_rated.0 / 3f64.sqrt())
}

/// Currents (A) per terminal (a, b, c, n) of each link, from the current every node of a merged
/// cluster must pass on; `None` for a link that is open or without supply.
///
/// A link that is the last one of its node carries what the node draws, which settles every
/// tree from its leaves inward. What remains are loops of zero impedance: there the
/// equal-admittance Laplacian `L·φ = −d`, `f_uv = φ_u − φ_v`, the minimum-norm split (Power
/// Grid Model docs, link: "topological nodes"; Dörfler, Simpson-Porco & Bullo 2018, Proc. IEEE
/// 106(5), §II.B).
fn links(
    net: &Network,
    model: &Model,
    topology: &Topology,
    at_node: &IdMap<(Id, Terminal), Complex64>,
) -> Vec<Option<[Complex64; 4]>> {
    let mut flows = vec![None; model.links.len()];
    let mut ends: Vec<Option<(usize, usize)>> = model
        .links
        .iter()
        .map(|l| {
            let &a = topology.index.get(&l.from).filter(|_| l.from_status && l.to_status)?;
            let &b = topology.index.get(&l.to)?;
            topology.energized.get(*topology.topo.get(a)?)?.then_some((a, b))
        })
        .collect();
    // Per node the number of its links, the exclusive or of their indices, which is the index
    // of the last one left, and the current it draws.
    let n = topology.topo.len();
    let (mut degree, mut last) = (vec![0_usize; n], vec![0_usize; n]);
    for (k, &(a, b)) in ends.iter().enumerate().filter_map(|(k, e)| Some((k, e.as_ref()?))) {
        for i in [a, b] {
            degree[i] += 1;
            last[i] ^= k;
        }
    }
    let mut draws = vec![[Complex64::default(); 4]; n];
    for (node, draws) in
        model.nodes.iter().zip(&mut draws).zip(&degree).filter(|(_, d)| **d > 0).map(|(x, _)| x)
    {
        for (terminal, d) in [Terminal::A, Terminal::B, Terminal::C, Terminal::N].into_iter().zip(draws) {
            *d = at_node.get(&(node.id, terminal)).copied().unwrap_or_default();
        }
    }
    for start in 0..n {
        let mut leaf = start;
        while degree[leaf] == 1 {
            let k = last[leaf];
            let Some((a, b)) = ends[k].take() else { break };
            let d = draws[leaf];
            let other = if a == leaf { b } else { a };
            flows[k] = Some(if a == leaf { d.map(|d| -d) } else { d });
            degree[leaf] = 0;
            degree[other] -= 1;
            last[other] ^= k;
            for (sum, d) in draws[other].iter_mut().zip(d) {
                *sum += d;
            }
            leaf = other;
        }
    }
    let mut loops: BTreeMap<usize, Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (k, e) in ends.iter().enumerate() {
        if let &Some((a, b)) = e {
            loops.entry(topology.topo[a]).or_default().push((k, a, b));
        }
    }
    let columns = if net.symmetric { 1 } else { 4 };
    for edges in loops.into_values() {
        // A node's place in the Laplacian, grounded at the first one.
        let mut place: BTreeMap<usize, usize> = BTreeMap::new();
        for &(_, a, b) in &edges {
            for i in [a, b] {
                let next = place.len();
                place.entry(i).or_insert(next);
            }
        }
        let size = place.len() - 1;
        let (mut entries, mut values) = (Vec::new(), Vec::new());
        for &(_, a, b) in &edges {
            let (a, b) = (place[&a], place[&b]);
            for (x, y, v) in [(a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)] {
                if x > 0 && y > 0 {
                    entries.push((x - 1, y - 1));
                    values.push(v);
                }
            }
        }
        let Ok(pattern) = crate::lu::Pattern::new(size, &entries) else { continue };
        let Ok(factor) = pattern.factor::<f64>(&values) else { continue };
        let mut phi = vec![0.0; 2 * columns * size];
        for (&i, &at) in place.iter().filter(|(_, at)| **at > 0) {
            for (c, d) in draws[i].iter().enumerate().take(columns) {
                phi[2 * c * size + at - 1] = -d.re;
                phi[(2 * c + 1) * size + at - 1] = -d.im;
            }
        }
        factor.solve(&mut phi);
        let at = |i: usize, c: usize| match place[&i] {
            0 => Complex64::default(),
            at => Complex64::new(phi[2 * c * size + at - 1], phi[(2 * c + 1) * size + at - 1]),
        };
        for (k, a, b) in edges {
            let mut flow = [Complex64::default(); 4];
            for (c, f) in flow.iter_mut().enumerate().take(columns) {
                *f = at(a, c) - at(b, c);
            }
            flows[k] = Some(flow);
        }
    }
    flows
}
