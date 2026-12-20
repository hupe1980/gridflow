//! CGMES import: the CIM/XML documents of a grid model as ENTSO-E's Common Grid Model
//! Exchange Standard exchanges them (CGMES 2.4.15 and 3.0, IEC TS 61970-600-1/-2), read and
//! merged by mRID with [cim-kit](https://docs.rs/cim-kit) and mapped onto pandapower tables,
//! whose element models the pandapower import verifies ([`crate::pandapower`]).
//!
//! - **Nodes** are connectivity nodes where a terminal names one (node-breaker), else
//!   topological nodes (bus-branch); a model may mix both, a topological node then being one of
//!   the connectivity nodes it contains. Nodes are at the nominal voltage of their base voltage,
//!   a node in a bay at its voltage level's (IEC 61970-301, `Bay.VoltageLevel`). Switches of
//!   every kind are links in their steady-state position.
//! - **Lines**, series compensators and symmetric equivalent branches are pi branches of their
//!   series impedance and charging; a branch without impedance is a closed link.
//! - **Transformers** follow the equivalent circuit of the CGMES technical specification
//!   (ENTSO-E, *CGMES 2.5 Technical Specification*, IEC 61970-600-1 Ed. 2, MSPEC12): per end an
//!   ideal ratio at its terminal, then the magnetizing admittance g + jb and the series
//!   impedance r + jx at the end's rated voltage. A two-winding transformer is a `trafo` of rated
//!   voltages `ratedU·ρ` (ρ the end's tap ratio) with the impedances of both ends on end 1's
//!   base; the magnetizing admittance, behind end 1's ratio, is a shunt `y/ρ₁²` at end 1's bus.
//!   Tap ratios follow IEC 61970-301 (`RatioTapChanger.stepVoltageIncrement` in per cent of
//!   the end's `ratedU` per step, which CGMES requires to equal `TapChanger.neutralU`, MSPEC2;
//!   a table point's `ratio`, and `r`, `x`, `g`, `b` as
//!   per-cent corrections of the transformer's values). Phase shifters take angle, ratio and
//!   reactance at their step from Annex D of the specification: linear and symmetrical (D.4.2,
//!   D.4.3), asymmetrical (D.6.2, D.6.3), tabular from the table. A positive angle turns the
//!   other end ahead of the tap's end (D.2).
//! - **Loads** take their steady-state P and Q with their load response, constant power,
//!   current or impedance (exponents 0, 1, 2); a mixed one is one load per share.
//! - **Machines and injections** whose control is enabled hold the voltage of their regulating
//!   control's node, their own or another, within their reactive capability curve at their P
//!   (else `minQ`, `maxQ`); a static var compensator with a slope holds `U − slope·Q`. Others
//!   inject their steady-state P and Q (the documents use the load sign).
//!   The slack of an island is the regulating unit of lowest positive reference priority, else
//!   the one at the island's angle reference node (SV), else the one of largest rating.
//! - Tap changers and shunt sections stay at their steady-state steps.
//! - **Equipment only**: when the documents' headers declare profiles and none a steady-state
//!   hypothesis, switches take `normalOpen`, tap changers `normalStep`, shunts
//!   `normalSections`, equipment `normallyInService`; injections are zero and controls off,
//!   and each island's slack is its first unit by class (`SOURCES`) and rating at the nominal
//!   voltage. Each filled value is an assumption under its rule.
//!
//! Elements are named by mRID in a table named after their CIM class:
//! `grid.id("ACLineSegment", "17086487-56ba-4979-b8de-064025a6b4da")`.
#![deny(clippy::indexing_slicing)]

use crate::Limits;
use crate::error::{Error, ImportProblem};
use crate::import::{Assumption, Imported, Name};
use crate::math;
use crate::pandapower::{Network, Options, Purpose, Table, WindingSide, element_id};
use crate::units::VoltAmperes;
use cim_kit::{AttrId, ClassId, Dataset, InverseIndex, Mrid, Object, ReadOptions, Schema, Value};
use num_complex::Complex64;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};

const FORMAT: &str = "CGMES";

/// The short-circuit power of a slack, in VA: high enough that it holds its voltage to rounding.
const IDEAL_SK_VA: f64 = 1e30;

/// CGMES carries admittances in siemens; the frequency only converts them to capacitances and
/// back.
const FREQUENCY_HZ: f64 = 50.0;

/// Rated power taken for a transformer without one; only loadings depend on it.
const RATED_MVA: f64 = 100.0;

/// Units that may hold an island's voltage without a steady-state hypothesis, in order.
const SOURCES: &[&str] =
    &["ExternalNetworkInjection", "EquivalentInjection", "SynchronousMachine", "PowerElectronicsConnection"];

/// Classes of equipment without effect on a balanced power flow. A wave trap and a surge
/// arrester are auxiliary equipment on another's terminal (IEC 61970-301, `AuxiliaryEquipment`).
const IGNORED: &[&str] = &[
    "WaveTrap",
    "BusbarSection",
    "Junction",
    "Connector",
    "PetersenCoil",
    "GroundingImpedance",
    "EarthFaultCompensator",
    "SurgeArrester",
];

fn parse_error(message: impl Into<String>) -> Error {
    Error::Parse { format: FORMAT, message: message.into() }
}

/// Read the documents into one dataset, the vintage detected from the first.
fn read(documents: &[&str], limits: &Limits) -> Result<Dataset, Error> {
    Limits::check("bytes", limits.bytes, documents.iter().map(|d| d.len()).sum())?;
    let mut schema: Option<&'static Schema> = None;
    for (k, text) in documents.iter().enumerate() {
        let n = k + 1;
        let found =
            cim_kit::reader::sniff(text.as_bytes()).map_err(|e| parse_error(format!("document {n}: {e}")))?;
        let Some(found) = found else {
            return Err(parse_error(format!("document {n} is no CIM/XML of CGMES 2.4.15 or 3.0")));
        };
        match schema {
            Some(first) if !std::ptr::eq(first, found) => {
                return Err(parse_error(format!("document {n} is of another CGMES version than document 1")));
            }
            _ => schema = Some(found),
        }
    }
    let schema = schema.ok_or_else(|| parse_error("no documents"))?;
    let mut dataset = Dataset::new(schema);
    let options = ReadOptions::lenient().with_max_input_bytes(limits.bytes as u64);
    for (k, text) in documents.iter().enumerate() {
        let source = format!("document {}", k + 1);
        cim_kit::reader::read_into(&mut dataset, text.as_bytes(), Some(&source), &options)
            .map_err(|e| parse_error(format!("{source}: {e}")))?;
    }
    Ok(dataset)
}

/// Columns of a pandapower table, filled row by row; a column a row leaves out is blank.
#[derive(Default)]
struct Rows {
    len: usize,
    numbers: BTreeMap<&'static str, Vec<f64>>,
    texts: BTreeMap<&'static str, Vec<Option<String>>>,
}

impl Rows {
    fn push(&mut self, numbers: &[(&'static str, f64)], texts: &[(&'static str, Option<String>)]) -> i64 {
        let row = self.len;
        for &(name, value) in numbers {
            self.numbers.entry(name).or_insert_with(|| vec![f64::NAN; row]).push(value);
        }
        for (name, value) in texts {
            self.texts.entry(name).or_insert_with(|| vec![None; row]).push(value.clone());
        }
        self.len += 1;
        for column in self.numbers.values_mut() {
            column.resize(self.len, f64::NAN);
        }
        for column in self.texts.values_mut() {
            column.resize(self.len, None);
        }
        row as i64
    }

    fn table(self) -> Option<Table> {
        (self.len > 0).then(|| {
            let mut table = Table::new((0..self.len).map(|i| i as f64).collect());
            for (name, column) in self.numbers {
                table = table.numbers(name, column);
            }
            for (name, column) in self.texts {
                table = table.texts(name, column);
            }
            table
        })
    }
}

/// Attribute access by class and label, so one mapping reads both vintages.
struct Cim<'a> {
    data: &'a Dataset,
    schema: &'static Schema,
    inverse: InverseIndex,
    attrs: RefCell<HashMap<(ClassId, &'static str), Option<AttrId>>>,
    /// The documents' headers declare profiles, none of them a steady-state hypothesis.
    equipment_only: bool,
}

impl<'a> Cim<'a> {
    fn new(data: &'a Dataset) -> Cim<'a> {
        let headers = data.headers();
        let declared = headers.iter().flat_map(|h| &h.profiles);
        let equipment_only = declared.clone().next().is_some()
            && !declared.clone().any(|p| p.contains("SteadyStateHypothesis"));
        Cim {
            data,
            schema: data.schema(),
            inverse: InverseIndex::build(data),
            attrs: RefCell::default(),
            equipment_only,
        }
    }

    fn attr(&self, class: ClassId, label: &'static str) -> Option<AttrId> {
        *self
            .attrs
            .borrow_mut()
            .entry((class, label))
            .or_insert_with(|| self.schema.attr_by_label(class, label))
    }

    fn value(&self, o: &'a Object, label: &'static str) -> Option<&'a Value> {
        o.get(self.attr(o.class(), label)?)
    }

    fn number(&self, o: &'a Object, label: &'static str) -> Option<f64> {
        match self.value(o, label)? {
            Value::Float(r) => Some(r.get()),
            Value::Integer(i) => Some(*i as f64),
            _ => None,
        }
    }

    fn flag(&self, o: &'a Object, label: &'static str) -> Option<bool> {
        match self.value(o, label)? {
            Value::Boolean(b) => Some(*b),
            _ => None,
        }
    }

    fn reference(&self, o: &'a Object, label: &'static str) -> Option<&'a Mrid> {
        match self.value(o, label)? {
            Value::Reference(m) => Some(m),
            _ => None,
        }
    }

    fn target(&self, o: &'a Object, label: &'static str) -> Option<&'a Object> {
        self.data.by_mrid(self.reference(o, label)?)
    }

    /// The literal of an enumeration value, e.g. `voltage`.
    fn literal(&self, o: &'a Object, label: &'static str) -> Option<&'static str> {
        match self.value(o, label)? {
            Value::Enum(id) => Some(self.schema.enum_value(*id).label),
            _ => None,
        }
    }

    fn class_name(&self, o: &Object) -> &'static str {
        self.schema.class(o.class()).name
    }

    fn is_a(&self, o: &Object, class: &str) -> bool {
        self.schema.class_by_name(class).is_some_and(|c| self.schema.is_a(o.class(), c))
    }

    /// The objects of a class and its subclasses.
    fn objects(&self, class: &str) -> Vec<&'a Object> {
        match self.schema.class_by_name(class) {
            Some(c) => self.data.iter_class(c).map(|(_, o)| o).collect(),
            None => Vec::new(),
        }
    }

    /// The objects of `class` whose `label` points at `target`.
    fn referrers(&self, target: &Object, class: &str, label: &'static str) -> Vec<&'a Object> {
        let Some(attr) = self.schema.class_by_name(class).and_then(|c| self.attr(c, label)) else {
            return Vec::new();
        };
        self.inverse.referrers(attr, target.mrid()).iter().filter_map(|&id| self.data.get(id)).collect()
    }

    /// `Class name (mRID)`, or `Class mRID` without a name.
    fn describe(&self, o: &'a Object) -> String {
        let class = self.class_name(o);
        match self.value(o, "name") {
            Some(Value::Text(name)) if !name.trim().is_empty() => format!("{class} {name} ({})", o.mrid()),
            _ => format!("{class} {}", o.mrid()),
        }
    }

    /// In service by the steady-state hypothesis; without one, by the equipment's normal state.
    fn in_service(&self, o: &'a Object) -> bool {
        let normal = || self.flag(o, "normallyInService").filter(|_| self.equipment_only);
        self.flag(o, "inService").or_else(normal).unwrap_or(true)
    }
}

/// A terminal: its node (when the documents define it) and whether it is connected.
struct Terminal {
    sequence: f64,
    node: Option<Mrid>,
    connected: bool,
    topological: Option<Mrid>,
}

/// One end of an element at a bus.
#[derive(Clone, Copy)]
struct End {
    bus: i64,
    connected: bool,
}

/// What a pandapower row stands for.
struct Origin {
    class: &'static str,
    mrid: String,
    label: String,
    /// Added to the mRID in the element's name; `None` for a row without a name.
    suffix: Option<&'static str>,
}

/// A machine or injection, before the slack of its island is chosen.
struct Unit<'a> {
    o: &'a Object,
    bus: i64,
    on: bool,
    p: f64,
    q: f64,
    regulation: Option<Regulation>,
    priority: f64,
    rating: f64,
    reference: bool,
}

#[derive(Clone, Copy)]
struct Regulation {
    vm: f64,
    q_min: f64,
    q_max: f64,
    /// The bus it regulates, when not its own.
    remote: Option<i64>,
    /// Voltage drop per reactive power produced, V per var (a static var compensator's slope).
    slope: f64,
}

/// The tap of one transformer end at its step.
#[derive(Clone, Copy)]
struct Tap {
    ratio: f64,
    angle: f64,
    /// Per-cent corrections of r, x, g and b, as factors.
    r: f64,
    x: f64,
    g: f64,
    b: f64,
    /// The phase shifter's reactance at its angle in ohms, where its data varies it.
    reactance: Option<f64>,
}

impl Default for Tap {
    fn default() -> Tap {
        Tap { ratio: 1.0, angle: 0.0, r: 1.0, x: 1.0, g: 1.0, b: 1.0, reactance: None }
    }
}

/// The factor from a regulating control's target value to kV.
fn kilo(cim: &Cim<'_>, rc: &Object) -> f64 {
    match cim.literal(rc, "targetValueUnitMultiplier") {
        Some("none") => 1e-3,
        Some("M") => 1e3,
        _ => 1.0,
    }
}

/// Whether a unit injects fixed power or holds a voltage.
enum Control {
    Fixed,
    Holds(Regulation),
}

/// How a phase tap changer turns its step into an angle (CGMES 2.5 TS, Annex D).
#[derive(Clone, Copy)]
enum Shift {
    /// A fixed angle per step, in radians (D.4.2).
    Linear(f64),
    /// The step voltage in per unit, in quadrature on both sides (D.4.3).
    Symmetrical(f64),
    /// The step voltage in per unit and the winding connection angle in radians (D.6.2): the
    /// tapped winding's voltage is `1 + n·δu·e^{jθ}` times its rated voltage, in angle and
    /// magnitude (the magnitude as `MicroGrid`'s published flows confirm).
    Asymmetrical(f64, f64),
}

impl Shift {
    /// The angle in radians and the ratio factor at `n` steps from neutral.
    fn at(self, n: f64) -> (f64, f64) {
        match self {
            Self::Linear(increment) => (n * increment, 1.0),
            Self::Symmetrical(u) => (2.0 * math::atan(n * u / 2.0), 1.0),
            Self::Asymmetrical(u, theta) => {
                let (sin, cos) = math::sin_cos(theta);
                let (s, c) = (n * u * sin, 1.0 + n * u * cos);
                (math::atan2(s, c), (s * s + c * c).sqrt())
            }
        }
    }

    /// The share of the way from `xMin` to `xMax` at angle `alpha`, with `max` the angle at the
    /// end step (D.4.3 for linear and symmetrical changers, D.6.3 for asymmetrical ones).
    fn share(self, alpha: f64, max: f64) -> f64 {
        if alpha.abs() < f64::MIN_POSITIVE || max.abs() < f64::MIN_POSITIVE {
            return 0.0;
        }
        if let Self::Asymmetrical(_, theta) = self {
            let (sin, cos) = math::sin_cos(theta);
            let (ta, tm) = (math::tan(alpha), math::tan(max));
            let part = ta * (sin - tm * cos) / (tm * (sin - ta * cos));
            part * part
        } else {
            let part = math::sin(alpha / 2.0) / math::sin(max / 2.0);
            part * part
        }
    }
}

/// A transformer end with its values.
struct Winding {
    end: End,
    u: f64,
    s: f64,
    z: Complex64,
    y: Complex64,
    kind: Option<&'static str>,
    clock: i64,
    tap: Tap,
}

struct Mapper<'a> {
    cim: Cim<'a>,
    terminals: HashMap<Mrid, Terminal>,
    by_equipment: HashMap<Mrid, Vec<Mrid>>,
    buses: HashMap<Mrid, i64>,
    /// Nominal voltage of each bus, kV.
    vn: Vec<f64>,
    /// Nodes refused already; elements at them are not listed again.
    bad: HashSet<Mrid>,
    rows: BTreeMap<&'static str, Rows>,
    origin: HashMap<(&'static str, i64), Origin>,
    problems: Vec<ImportProblem>,
    assumptions: Vec<Assumption>,
    /// Bus pairs joined without impedance (closed switches, links) and by branches.
    links: Vec<(i64, i64)>,
    branches: Vec<(i64, i64)>,
    units: Vec<Unit<'a>>,
    /// Buses joined by closed switches: one electrical node.
    merged: Islands,
    /// Generator rows that regulate another bus or with a slope: the bus, the slope (V/var).
    regulated: Vec<(i64, Option<i64>, f64)>,
}

impl<'a> Mapper<'a> {
    fn problem(&mut self, o: &'a Object, rule: &'static str, message: &str, fix: &str) {
        let table = self.cim.class_name(o);
        let message = format!("{}: {message}", self.cim.describe(o));
        self.problems.push(ImportProblem {
            table,
            index: None,
            field: None,
            rule,
            message,
            fix: fix.to_owned(),
        });
    }

    fn assume(&mut self, o: &'a Object, rule: &'static str, value: String, message: &str) {
        let table = self.cim.class_name(o);
        let message = format!("{}: {message}", self.cim.describe(o));
        self.assumptions.push(Assumption { table, index: None, field: None, rule, value, message });
    }

    fn push(
        &mut self,
        table: &'static str,
        o: &'a Object,
        suffix: Option<&'static str>,
        numbers: &[(&'static str, f64)],
        texts: &[(&'static str, Option<String>)],
    ) -> i64 {
        let row = self.rows.entry(table).or_default().push(numbers, texts);
        let origin = Origin {
            class: self.cim.class_name(o),
            mrid: o.mrid().to_string(),
            label: self.cim.describe(o),
            suffix,
        };
        self.origin.insert((table, row), origin);
        row
    }

    fn vn_of(&self, bus: i64) -> f64 {
        usize::try_from(bus).ok().and_then(|b| self.vn.get(b)).copied().unwrap_or(f64::NAN)
    }

    /// The nominal voltage of a node's base voltage, kV.
    fn nominal(&self, o: &'a Object) -> Option<f64> {
        let cim = &self.cim;
        let base = |o: &'a Object| cim.target(o, "BaseVoltage").and_then(|b| cim.number(b, "nominalVoltage"));
        // A node in a bay is at the bay's voltage level (IEC 61970-301, `Bay.VoltageLevel`).
        let level = |o: &'a Object| {
            let container = cim.target(o, "ConnectivityNodeContainer")?;
            let container =
                if cim.is_a(container, "Bay") { cim.target(container, "VoltageLevel")? } else { container };
            Some(container).filter(|c| cim.is_a(c, "VoltageLevel")).and_then(base)
        };
        let from_node =
            level(o).or_else(|| base(o)).or_else(|| cim.target(o, "TopologicalNode").and_then(base));
        from_node.filter(|v| v.is_finite() && *v > 0.0)
    }

    /// Terminals, nodes and buses.
    fn topology(&mut self) {
        let terminals = self.cim.objects("Terminal");
        // A model may mix node-breaker parts (terminals at connectivity nodes) with bus-branch
        // parts (terminals at topological nodes only): a topological node that contains
        // connectivity nodes terminals name is the one of lowest mRID, which closed switches
        // join to the rest.
        let named: HashSet<&Mrid> =
            terminals.iter().filter_map(|t| self.cim.reference(t, "ConnectivityNode")).collect();
        let mut inside: HashMap<Mrid, Mrid> = HashMap::new();
        for cn in self.cim.objects("ConnectivityNode").into_iter().filter(|cn| named.contains(cn.mrid())) {
            if let Some(tn) = self.cim.reference(cn, "TopologicalNode") {
                let entry = inside.entry(tn.clone()).or_insert_with(|| cn.mrid().clone());
                if cn.mrid() < entry {
                    *entry = cn.mrid().clone();
                }
            }
        }
        let mut at_node: HashMap<Mrid, Vec<&'a Object>> = HashMap::new();
        for (k, t) in terminals.into_iter().enumerate() {
            let Some(equipment) = self.cim.reference(t, "ConductingEquipment") else { continue };
            let cn = self.cim.reference(t, "ConnectivityNode");
            let tn = self.cim.reference(t, "TopologicalNode").cloned().or_else(|| {
                cn.and_then(|m| self.cim.data.by_mrid(m))
                    .and_then(|n| self.cim.reference(n, "TopologicalNode"))
                    .cloned()
            });
            let node = cn.cloned().or_else(|| tn.as_ref().map(|m| inside.get(m).unwrap_or(m).clone()));
            if let Some(node) = &node {
                at_node.entry(node.clone()).or_default().push(t);
            }
            let sequence = self.cim.number(t, "sequenceNumber").unwrap_or(k as f64);
            let connected = self.cim.flag(t, "connected").unwrap_or(true);
            self.terminals.insert(t.mrid().clone(), Terminal { sequence, node, connected, topological: tn });
            self.by_equipment.entry(equipment.clone()).or_default().push(t.mrid().clone());
        }
        for list in self.by_equipment.values_mut() {
            let order = |m: &Mrid| self.terminals.get(m).map_or(0.0, |t| t.sequence);
            list.sort_by(|a, b| order(a).total_cmp(&order(b)));
        }
        let mut nodes: Vec<(&Mrid, &Vec<&'a Object>)> = at_node.iter().collect();
        nodes.sort_by_key(|a| a.0.to_string());
        for (mrid, terminals) in nodes {
            let Some(node) = self.cim.data.by_mrid(mrid) else { continue };
            let equipment_voltage = || {
                terminals.iter().find_map(|t| {
                    let e = self.cim.target(t, "ConductingEquipment")?;
                    let nominal = |o: &'a Object| {
                        self.cim.target(o, "BaseVoltage").and_then(|b| self.cim.number(b, "nominalVoltage"))
                    };
                    let level = || {
                        self.cim
                            .target(e, "EquipmentContainer")
                            .filter(|c| self.cim.is_a(c, "VoltageLevel"))
                            .and_then(nominal)
                    };
                    nominal(e).or_else(level).or_else(|| {
                        let end =
                            self.cim.referrers(t, "PowerTransformerEnd", "Terminal").into_iter().next()?;
                        self.cim.number(end, "ratedU")
                    })
                })
            };
            let Some(vn) =
                self.nominal(node).or_else(equipment_voltage).filter(|v| v.is_finite() && *v > 0.0)
            else {
                self.bad.insert(mrid.clone());
                self.problem(
                    node,
                    "no_base_voltage",
                    "has no base voltage, and none of its equipment has one",
                    "give its voltage level or topological node a BaseVoltage",
                );
                continue;
            };
            let bus = self.push("bus", node, Some(""), &[("vn_kv", vn), ("in_service", 1.0)], &[]);
            self.buses.insert(mrid.clone(), bus);
            self.vn.push(vn);
        }
    }

    /// The ends of an element in terminal order; `None` after listing why there are none.
    fn ends(&mut self, o: &'a Object, count: usize) -> Option<Vec<End>> {
        let terminals = self.by_equipment.get(o.mrid()).cloned().unwrap_or_default();
        if terminals.len() < count {
            let message = format!("has {} terminals, the model needs {count}", terminals.len());
            self.problem(o, "terminals", &message, "give each end a Terminal");
            return None;
        }
        let mut ends = Vec::new();
        for (k, m) in terminals.iter().take(count).enumerate() {
            let t = self.terminals.get(m)?;
            let connected = t.connected;
            let Some(node) = t.node.clone() else {
                let message = format!("terminal {} names no node", k + 1);
                let fix = "give Terminal.ConnectivityNode, or load the topology (TP) document";
                self.problem(o, "no_node", &message, fix);
                return None;
            };
            if self.bad.contains(&node) {
                return None;
            }
            let Some(&bus) = self.buses.get(&node) else {
                let message = format!("terminal {} is at node {node}, which no document defines", k + 1);
                let fix = "load every document of the model, the boundary set included";
                self.problem(o, "unknown_node", &message, fix);
                return None;
            };
            ends.push(End { bus, connected });
        }
        Some(ends)
    }

    /// A number the element needs, finite.
    fn needed(&mut self, o: &'a Object, label: &'static str, document: &str) -> Option<f64> {
        let value = self.cim.number(o, label);
        match value {
            Some(v) if v.is_finite() => Some(v),
            Some(v) => {
                self.problem(o, "not_finite", &format!("{label} is {v}"), "give a finite value");
                None
            }
            None => {
                let fix = format!("give {label}, or load the {document} document");
                self.problem(o, "missing_value", &format!("has no {label}"), &fix);
                None
            }
        }
    }

    /// A number the element may leave out, finite.
    fn optional(&mut self, o: &'a Object, label: &'static str, default: f64) -> Option<f64> {
        match self.cim.number(o, label) {
            None => Some(default),
            Some(v) if v.is_finite() => Some(v),
            Some(v) => {
                self.problem(o, "not_finite", &format!("{label} is {v}"), "give a finite value");
                None
            }
        }
    }

    /// Without a steady-state hypothesis, whether the element lacks every one of `labels`, its
    /// operating values; listed as injecting nothing.
    fn unset(&mut self, o: &'a Object, labels: &[&'static str]) -> bool {
        let unset = self.cim.equipment_only && labels.iter().all(|l| self.cim.value(o, l).is_none());
        if unset {
            let message = "no steady-state hypothesis: injects nothing until a profile gives its power";
            self.assume(o, "no_injection", "0".to_owned(), message);
        }
        unset
    }

    fn open_end(&mut self, o: &'a Object, table: &'static str, kind: &str, row: i64, ends: &[End]) {
        for end in ends.iter().filter(|e| !e.connected) {
            let values = [("bus", end.bus as f64), ("element", row as f64), ("closed", 0.0)];
            self.push("switch", o, None, &values, &[("et", Some(kind.to_owned()))]);
        }
        let _ = table;
    }

    fn link(&mut self, o: &'a Object, a: End, b: End, closed: bool) {
        let closed = closed && a.connected && b.connected && self.cim.in_service(o);
        let values =
            [("bus", a.bus as f64), ("element", b.bus as f64), ("closed", f64::from(u8::from(closed)))];
        self.push("switch", o, Some(""), &values, &[("et", Some("b".to_owned()))]);
        if closed {
            self.links.push((a.bus, b.bus));
        }
    }

    fn switches(&mut self) {
        for o in self.cim.objects("Switch") {
            let terminals = self.by_equipment.get(o.mrid()).map_or(0, Vec::len);
            let open = self.cim.flag(o, "open").unwrap_or_else(|| {
                let open = self.cim.flag(o, "normalOpen").unwrap_or(false);
                let state = if open { "open" } else { "closed" };
                let message = format!("no position in the steady-state hypothesis; taken as normal, {state}");
                self.assume(o, "switch_normal", state.to_owned(), &message);
                open
            });
            if terminals == 1 {
                if !open && self.cim.in_service(o) {
                    let fix = "open it, or remove the grounded node from the model";
                    self.problem(o, "grounded", "is closed with one terminal, which grounds its node", fix);
                }
                continue;
            }
            let Some(ends) = self.ends(o, 2) else { continue };
            if let [a, b] = ends[..] {
                self.link(o, a, b, !open);
            }
        }
    }

    fn lines(&mut self) {
        let omega = 2.0 * std::f64::consts::PI * FREQUENCY_HZ;
        for class in ["ACLineSegment", "SeriesCompensator", "EquivalentBranch"] {
            for o in self.cim.objects(class) {
                let Some(ends) = self.ends(o, 2) else { continue };
                let [a, b] = ends[..] else { continue };
                let Some(r) = self.needed(o, "r", "equipment (EQ)") else { continue };
                let Some(x) = self.needed(o, "x", "equipment (EQ)") else { continue };
                let (Some(bch), Some(gch)) = (self.optional(o, "bch", 0.0), self.optional(o, "gch", 0.0))
                else {
                    continue;
                };
                if class == "EquivalentBranch" {
                    let reverse = [self.cim.number(o, "r21"), self.cim.number(o, "x21")];
                    if reverse
                        .iter()
                        .zip([r, x])
                        .any(|(back, forth)| back.is_some_and(|v| (v - forth).abs() > 1e-9))
                    {
                        let fix = "give r21 and x21 equal to r and x, or leave them out";
                        self.problem(
                            o,
                            "asymmetric_branch",
                            "is asymmetric (r21, x21 differ from r, x)",
                            fix,
                        );
                        continue;
                    }
                }
                if r == 0.0 && x == 0.0 && bch == 0.0 && gch == 0.0 {
                    self.link(o, a, b, true);
                    continue;
                }
                let on = self.cim.in_service(o) && (a.connected || b.connected);
                let c = if bch < 0.0 { 0.0 } else { bch / omega * 1e9 };
                let values = [
                    ("from_bus", a.bus as f64),
                    ("to_bus", b.bus as f64),
                    ("length_km", 1.0),
                    ("r_ohm_per_km", r),
                    ("x_ohm_per_km", x),
                    ("c_nf_per_km", c),
                    ("g_us_per_km", gch * 1e6),
                    ("in_service", f64::from(u8::from(on))),
                ];
                let row = self.push("line", o, Some(""), &values, &[]);
                self.open_end(o, "line", "l", row, &ends);
                if bch < 0.0 {
                    for end in [a, b] {
                        let vn = self.vn_of(end.bus);
                        let on = on && end.connected;
                        let values = [
                            ("bus", end.bus as f64),
                            ("vn_kv", vn),
                            ("p_mw", 0.0),
                            ("q_mvar", -0.5 * bch * vn * vn),
                        ];
                        self.push(
                            "shunt",
                            o,
                            None,
                            &[&values[..], &[("in_service", f64::from(u8::from(on)))]].concat(),
                            &[],
                        );
                    }
                    let message = format!(
                        "bch is negative ({bch} S), a network equivalent; taken as shunts of bch/2 at both ends, so \
                         the line's flows leave it out"
                    );
                    self.assume(o, "negative_charging", "shunts".to_owned(), &message);
                }
                if on && a.connected && b.connected {
                    self.branches.push((a.bus, b.bus));
                }
            }
        }
    }

    /// The step of a tap changer: steady-state, else normal (an assumption).
    fn step(&mut self, tc: &'a Object) -> Option<f64> {
        if self.cim.flag(tc, "controlEnabled") == Some(true) {
            let step = self.cim.number(tc, "step").unwrap_or(f64::NAN);
            let message = format!("control is enabled; the tap stays at step {step} during the power flow");
            self.assume(tc, "tap_held", step.to_string(), &message);
        }
        if let Some(step) = self.cim.number(tc, "step") {
            return Some(step);
        }
        let normal = self.needed(tc, "normalStep", "equipment (EQ)")?;
        let message = format!("no step in the steady-state hypothesis; taken as the normal step, {normal}");
        self.assume(tc, "tap_step", normal.to_string(), &message);
        Some(normal)
    }

    /// The table point of a tap changer at its step.
    fn point(&mut self, tc: &'a Object, table: &'static str, class: &str, step: f64) -> Option<&'a Object> {
        let Some(t) = self.cim.target(tc, table) else {
            self.problem(tc, "no_table", &format!("has no {table}"), "give the table of its steps");
            return None;
        };
        let found = self
            .cim
            .referrers(t, class, table)
            .into_iter()
            .find(|p| self.cim.number(p, "step").is_some_and(|s| (s - step.round()).abs() < 0.5));
        if found.is_none() {
            let message = format!("its table has no point for step {step}");
            self.problem(tc, "no_table_point", &message, "add the step to the table");
        }
        found
    }

    fn corrected(&self, point: &'a Object, tap: &mut Tap) {
        let factor = |label| 1.0 + self.cim.number(point, label).unwrap_or(0.0) / 100.0;
        (tap.r, tap.x, tap.g, tap.b) =
            (tap.r * factor("r"), tap.x * factor("x"), tap.g * factor("g"), tap.b * factor("b"));
    }

    /// The tap of a transformer end at its step: in-phase ratio, phase shift and corrections.
    fn tap(&mut self, end: &'a Object, rated: f64, three: bool) -> Option<Tap> {
        let mut tap = Tap::default();
        if let Some(tc) = self.cim.referrers(end, "RatioTapChanger", "TransformerEnd").into_iter().next() {
            let step = self.step(tc)?;
            if let Some(table) = self.cim.target(tc, "RatioTapChangerTable") {
                let _ = table;
                let point = self.point(tc, "RatioTapChangerTable", "RatioTapChangerTablePoint", step)?;
                tap.ratio = self.cim.number(point, "ratio").unwrap_or(1.0);
                self.corrected(point, &mut tap);
            } else {
                let neutral = self.needed(tc, "neutralStep", "equipment (EQ)")?;
                let increment = self.needed(tc, "stepVoltageIncrement", "equipment (EQ)")?;
                if let Some(u) = self.cim.number(tc, "neutralU").filter(|u| (u - rated).abs() > 1e-9 * rated)
                {
                    let message = "CGMES requires neutralU to equal the end's ratedU (MSPEC2); the steps \
                                   count from ratedU";
                    self.assume(tc, "neutral_voltage", format!("{u} kV"), message);
                }
                tap.ratio = 1.0 + (step - neutral) * increment / 100.0;
            }
        }
        let Some(tc) = self.cim.referrers(end, "PhaseTapChanger", "TransformerEnd").into_iter().next() else {
            return Some(tap);
        };
        if three {
            let fix = "model the phase shifter as a two-winding transformer";
            self.problem(tc, "phase_shifter_3w", "is at a three-winding transformer", fix);
            return None;
        }
        let step = self.step(tc)?;
        let class = self.cim.class_name(tc);
        if class == "PhaseTapChangerTabular" {
            let point = self.point(tc, "PhaseTapChangerTable", "PhaseTapChangerTablePoint", step)?;
            tap.ratio *= self.cim.number(point, "ratio").unwrap_or(1.0);
            tap.angle = self.cim.number(point, "angle").unwrap_or(0.0);
            self.corrected(point, &mut tap);
            return Some(tap);
        }
        let neutral = self.needed(tc, "neutralStep", "equipment (EQ)")?;
        let shift = match class {
            "PhaseTapChangerLinear" => {
                Shift::Linear(self.needed(tc, "stepPhaseShiftIncrement", "equipment (EQ)")?.to_radians())
            }
            "PhaseTapChangerSymmetrical" => {
                Shift::Symmetrical(self.needed(tc, "voltageStepIncrement", "equipment (EQ)")? / 100.0)
            }
            "PhaseTapChangerAsymmetrical" => {
                let u = self.needed(tc, "voltageStepIncrement", "equipment (EQ)")? / 100.0;
                let theta = self.needed(tc, "windingConnectionAngle", "equipment (EQ)")?.to_radians();
                Shift::Asymmetrical(u, theta)
            }
            other => {
                let message = format!("{other} is not supported");
                self.problem(
                    tc,
                    "unsupported_tap_changer",
                    &message,
                    "give the phase shifter as PhaseTapChangerTabular",
                );
                return None;
            }
        };
        let n = step - neutral;
        let (alpha, ratio) = shift.at(n);
        tap.ratio *= ratio;
        tap.angle = alpha.to_degrees();
        let (x0, x1) = (self.cim.number(tc, "xMin"), self.cim.number(tc, "xMax"));
        if let (Some(x0), Some(x1)) = (x0, x1)
            && (x1 - x0).abs() > 1e-12 * x0.abs().max(x1.abs())
        {
            let limit =
                if n >= 0.0 { self.cim.number(tc, "highStep") } else { self.cim.number(tc, "lowStep") };
            let max = shift.at(limit.unwrap_or(step) - neutral).0;
            tap.reactance = Some(x0 + (x1 - x0) * shift.share(alpha, max));
        }
        Some(tap)
    }

    fn windings(&mut self, pt: &'a Object) -> Option<Vec<Winding>> {
        let mut ends = self.cim.referrers(pt, "PowerTransformerEnd", "PowerTransformer");
        ends.sort_by(|a, b| {
            let n = |e: &&'a Object| self.cim.number(e, "endNumber").unwrap_or(0.0);
            n(a).total_cmp(&n(b))
        });
        if !(ends.len() == 2 || ends.len() == 3) {
            let message = format!("has {} ends", ends.len());
            self.problem(pt, "transformer_ends", &message, "give two or three PowerTransformerEnds");
            return None;
        }
        let three = ends.len() == 3;
        let mut windings = Vec::new();
        for e in ends {
            let Some(terminal) = self.cim.reference(e, "Terminal") else {
                self.problem(e, "no_terminal", "names no terminal", "give TransformerEnd.Terminal");
                return None;
            };
            let Some(t) = self.terminals.get(terminal) else {
                self.problem(
                    e,
                    "unknown_terminal",
                    "names a terminal no document defines",
                    "load every document",
                );
                return None;
            };
            let connected = t.connected;
            let Some(node) = t.node.clone() else {
                self.problem(e, "no_node", "its terminal names no node", "load the topology (TP) document");
                return None;
            };
            if self.bad.contains(&node) {
                return None;
            }
            let Some(&bus) = self.buses.get(&node) else {
                let message = format!("its terminal is at node {node}, which no document defines");
                self.problem(e, "unknown_node", &message, "load every document of the model");
                return None;
            };
            let u = self.needed(e, "ratedU", "equipment (EQ)")?;
            if u <= 0.0 {
                self.problem(e, "not_positive", &format!("ratedU is {u}"), "give the rated voltage in kV");
                return None;
            }
            let s = self.cim.number(e, "ratedS").filter(|s| s.is_finite() && *s > 0.0).unwrap_or(f64::NAN);
            let [r, x, g, b] = [
                self.optional(e, "r", 0.0)?,
                self.optional(e, "x", 0.0)?,
                self.optional(e, "g", 0.0)?,
                self.optional(e, "b", 0.0)?,
            ];
            let tap = self.tap(e, u, three)?;
            let kind = self.cim.literal(e, "connectionKind");
            let clock = self.cim.number(e, "phaseAngleClock").unwrap_or(0.0) as i64;
            windings.push(Winding {
                end: End { bus, connected },
                u,
                s,
                z: Complex64::new(r, x),
                y: Complex64::new(g, b),
                kind,
                clock,
                tap,
            });
        }
        Some(windings)
    }

    /// A magnetizing admittance behind an end's ratio, as a shunt at its bus.
    fn magnetizing(&mut self, pt: &'a Object, w: &Winding, y: Complex64, on: bool) {
        if y.norm_sqr() == 0.0 {
            return;
        }
        let y = y / (w.tap.ratio * w.tap.ratio);
        let vn = self.vn_of(w.end.bus);
        let on = on && w.end.connected;
        let values = [
            ("bus", w.end.bus as f64),
            ("vn_kv", vn),
            ("p_mw", y.re * vn * vn),
            ("q_mvar", -y.im * vn * vn),
            ("in_service", f64::from(u8::from(on))),
        ];
        self.push("shunt", pt, None, &values, &[]);
    }

    fn transformers(&mut self) {
        for pt in self.cim.objects("PowerTransformer") {
            let Some(w) = self.windings(pt) else { continue };
            let on = self.cim.in_service(pt) && w.iter().any(|w| w.end.connected);
            match &w[..] {
                [a, b] => self.two_winding(pt, a, b, on),
                [a, b, c] => self.three_winding(pt, [a, b, c], on),
                _ => {}
            }
            if on {
                let connected: Vec<i64> = w.iter().filter(|w| w.end.connected).map(|w| w.end.bus).collect();
                for pair in connected.windows(2) {
                    if let [x, y] = pair {
                        self.branches.push((*x, *y));
                    }
                }
            }
        }
    }

    fn rated(&mut self, pt: &'a Object, s: f64) -> f64 {
        if s.is_finite() {
            return s;
        }
        let message = format!("no ratedS; taken as {RATED_MVA} MVA, which only loadings depend on");
        self.assume(pt, "rated_power", format!("{RATED_MVA} MVA"), &message);
        RATED_MVA
    }

    fn two_winding(&mut self, pt: &'a Object, a: &Winding, b: &Winding, on: bool) {
        let refer = (a.u / b.u) * (a.u / b.u);
        let mut z = a.z + b.z * refer;
        let mut y = a.y + b.y / refer;
        for tap in [a.tap, b.tap] {
            z = Complex64::new(z.re * tap.r, z.im * tap.x);
            y = Complex64::new(y.re * tap.g, y.im * tap.b);
        }
        if let Some(x) = a.tap.reactance {
            z.im = x;
        }
        if let Some(x) = b.tap.reactance {
            z.im = x * refer;
        }
        if z.re < 0.0 || z.im <= 0.0 {
            let message = format!("has a series impedance of {} + j{} ohm on end 1", z.re, z.im);
            let fix = "give a positive reactance and a resistance of at least 0";
            self.problem(pt, "transformer_impedance", &message, fix);
            return;
        }
        let s = self.rated(pt, if a.s.is_finite() { a.s } else { b.s });
        let base = a.u * a.u / s;
        let shift = a.tap.angle - b.tap.angle + 30.0 * (b.clock - a.clock) as f64;
        let phase_shifter = a.tap.angle != 0.0 || b.tap.angle != 0.0;
        let group = if phase_shifter { None } else { vector_group(a, &[b]) };
        let values = [
            ("hv_bus", a.end.bus as f64),
            ("lv_bus", b.end.bus as f64),
            ("sn_mva", s),
            ("vn_hv_kv", a.u * a.tap.ratio),
            ("vn_lv_kv", b.u * b.tap.ratio),
            ("vk_percent", 100.0 * math::abs(z) / base),
            ("vkr_percent", 100.0 * z.re / base),
            ("pfe_kw", 0.0),
            ("i0_percent", 0.0),
            ("shift_degree", shift),
            ("in_service", f64::from(u8::from(on))),
        ];
        let row = self.push("trafo", pt, Some(""), &values, &[("vector_group", group)]);
        self.open_end(pt, "trafo", "t", row, &[a.end, b.end]);
        // The pi model's shunt, half at each side behind the side's ratio (MSPEC12).
        self.magnetizing(pt, a, y * 0.5, on);
        self.magnetizing(pt, b, y * 0.5 * refer, on);
    }

    fn three_winding(&mut self, pt: &'a Object, w: [&Winding; 3], on: bool) {
        let [h, m, l] = w;
        // Arms in per unit of 1 MVA on their own rated voltage.
        let arm = |w: &Winding| Complex64::new(w.z.re * w.tap.r, w.z.im * w.tap.x) / (w.u * w.u);
        let (ah, am, al) = (arm(h), arm(m), arm(l));
        let mut ratings = [h.s, m.s, l.s];
        for s in &mut ratings {
            *s = self.rated(pt, *s);
        }
        let [sh, sm, sl] = ratings;
        let pair = |z: Complex64, s: f64| (100.0 * math::abs(z) * s, 100.0 * z.re * s);
        let (vk_hv, vkr_hv) = pair(ah + am, sh.min(sm));
        let (vk_mv, vkr_mv) = pair(am + al, sm.min(sl));
        let (vk_lv, vkr_lv) = pair(ah + al, sh.min(sl));
        let group = vector_group(h, &[m, l]);
        let values = [
            ("hv_bus", h.end.bus as f64),
            ("mv_bus", m.end.bus as f64),
            ("lv_bus", l.end.bus as f64),
            ("sn_hv_mva", sh),
            ("sn_mv_mva", sm),
            ("sn_lv_mva", sl),
            ("vn_hv_kv", h.u * h.tap.ratio),
            ("vn_mv_kv", m.u * m.tap.ratio),
            ("vn_lv_kv", l.u * l.tap.ratio),
            ("vk_hv_percent", vk_hv),
            ("vk_mv_percent", vk_mv),
            ("vk_lv_percent", vk_lv),
            ("vkr_hv_percent", vkr_hv),
            ("vkr_mv_percent", vkr_mv),
            ("vkr_lv_percent", vkr_lv),
            ("pfe_kw", 0.0),
            ("i0_percent", 0.0),
            ("shift_mv_degree", 30.0 * (m.clock - h.clock) as f64),
            ("shift_lv_degree", 30.0 * (l.clock - h.clock) as f64),
            ("in_service", f64::from(u8::from(on))),
        ];
        let row = self.push("trafo3w", pt, Some(""), &values, &[("vector_group", group)]);
        self.open_end(pt, "trafo3w", "t3", row, &[h.end, m.end, l.end]);
        for w in [h, m, l] {
            let y = Complex64::new(w.y.re * w.tap.g, w.y.im * w.tap.b);
            self.magnetizing(pt, w, y, on);
        }
    }

    fn loads(&mut self) {
        let consumers = self.cim.objects("EnergyConsumer");
        let machines = self.cim.objects("AsynchronousMachine");
        for o in consumers.into_iter().chain(machines) {
            let Some(ends) = self.ends(o, 1) else { continue };
            let Some(&end) = ends.first() else { continue };
            let (p, q) = if self.unset(o, &["p", "q"]) {
                (0.0, 0.0)
            } else {
                let Some(p) = self.needed(o, "p", "steady-state hypothesis (SSH)") else { continue };
                let Some(q) = self.needed(o, "q", "steady-state hypothesis (SSH)") else { continue };
                (p, q)
            };
            let Some(shares) = self.response(o) else { continue };
            let on = self.cim.in_service(o) && end.connected;
            let mut first = true;
            for (k, [sp, sq]) in shares.iter().enumerate() {
                let last = k == 2;
                if *sp == 0.0 && *sq == 0.0 && !(first && last) {
                    continue;
                }
                let (z, i) = match k {
                    2 => (100.0, 0.0),
                    1 => (0.0, 100.0),
                    _ => (0.0, 0.0),
                };
                let values = [
                    ("bus", end.bus as f64),
                    ("p_mw", p * sp),
                    ("q_mvar", q * sq),
                    ("const_z_p_percent", z),
                    ("const_i_p_percent", i),
                    ("const_z_q_percent", z),
                    ("const_i_q_percent", i),
                    ("in_service", f64::from(u8::from(on))),
                ];
                let suffix = match (first, k) {
                    (true, _) => "",
                    (false, 1) => "/current",
                    _ => "/impedance",
                };
                self.push("load", o, Some(suffix), &values, &[]);
                first = false;
            }
        }
    }

    /// Shares of constant power, current and impedance, of P and Q.
    fn response(&mut self, o: &'a Object) -> Option<[[f64; 2]; 3]> {
        let Some(lrc) = self.cim.target(o, "LoadResponse") else {
            return Some([[1.0, 1.0], [0.0; 2], [0.0; 2]]);
        };
        let mut shares = [[0.0; 2]; 3];
        if self.cim.flag(lrc, "exponentModel") == Some(true) {
            for (side, label) in [(0, "pVoltageExponent"), (1, "qVoltageExponent")] {
                let e = self.cim.number(lrc, label).unwrap_or(0.0);
                let Some(k) = [0.0, 1.0, 2.0].iter().position(|x| (e - x).abs() < 1e-12) else {
                    let message = format!("its load response has {label} {e}");
                    self.problem(o, "load_exponent", &message, "use exponents 0, 1 or 2, or the ZIP shares");
                    return None;
                };
                if let Some(s) = shares.get_mut(k).and_then(|s| s.get_mut(side)) {
                    *s = 1.0;
                }
            }
            return Some(shares);
        }
        let labels = [
            ["pConstantPower", "qConstantPower"],
            ["pConstantCurrent", "qConstantCurrent"],
            ["pConstantImpedance", "qConstantImpedance"],
        ];
        for (share, names) in shares.iter_mut().zip(labels) {
            for (s, name) in share.iter_mut().zip(names) {
                *s = self.cim.number(lrc, name).unwrap_or(0.0);
            }
        }
        for side in 0..2 {
            let sum: f64 = shares.iter().filter_map(|s| s.get(side)).sum();
            if sum == 0.0 {
                if let Some(s) = shares.first_mut().and_then(|s| s.get_mut(side)) {
                    *s = 1.0;
                }
            } else if (sum - 1.0).abs() > 1e-6
                || shares.iter().filter_map(|s| s.get(side)).any(|s| !s.is_finite())
            {
                let message = format!("its load response shares add up to {sum}, not 1");
                self.problem(o, "response_shares", &message, "give shares that add up to 1");
                return None;
            }
        }
        Some(shares)
    }

    fn injections(&mut self) {
        let angle_references: HashSet<Mrid> = self
            .cim
            .objects("TopologicalIsland")
            .into_iter()
            .filter_map(|i| self.cim.reference(i, "AngleRefTopologicalNode").cloned())
            .collect();
        for class in [
            "SynchronousMachine",
            "ExternalNetworkInjection",
            "EquivalentInjection",
            "PowerElectronicsConnection",
            "StaticVarCompensator",
        ] {
            for o in self.cim.objects(class) {
                let Some(ends) = self.ends(o, 1) else { continue };
                let Some(&end) = ends.first() else { continue };
                let on = self.cim.in_service(o) && end.connected;
                let (p, q) = if self.unset(o, &["p", "q"]) {
                    (0.0, 0.0)
                } else if class == "StaticVarCompensator" {
                    let Some(q) = self.optional(o, "q", 0.0) else { continue };
                    (0.0, -q)
                } else {
                    let Some(p) = self.needed(o, "p", "steady-state hypothesis (SSH)") else { continue };
                    let Some(q) = self.optional(o, "q", 0.0) else { continue };
                    (-p, -q)
                };
                let regulation = match self.regulation(o, class, end.bus) {
                    Some(Control::Fixed) => None,
                    Some(Control::Holds(r)) => Some(r),
                    None => continue,
                };
                let terminal = self.by_equipment.get(o.mrid()).and_then(|t| t.first());
                let reference = terminal
                    .and_then(|t| self.terminals.get(t))
                    .and_then(|t| t.topological.as_ref())
                    .is_some_and(|tn| angle_references.contains(tn));
                let priority = self.cim.number(o, "referencePriority").unwrap_or(0.0);
                let rating = match class {
                    "ExternalNetworkInjection" => self.cim.number(o, "maxP").map(f64::abs),
                    _ => self.cim.number(o, "ratedS"),
                }
                .filter(|r| r.is_finite())
                .unwrap_or(0.0);
                self.units.push(Unit { o, bus: end.bus, on, p, q, regulation, priority, rating, reference });
            }
        }
    }

    /// The regulation of a unit, `Fixed` for a fixed injection, `None` after a problem.
    fn regulation(&mut self, o: &'a Object, class: &str, bus: i64) -> Option<Control> {
        let vn = self.vn_of(bus);
        if self.cim.equipment_only {
            let capable = self.cim.target(o, "RegulatingControl").is_some()
                || self.cim.flag(o, "regulationCapability") == Some(true);
            if capable {
                let message = "no steady-state hypothesis, so no voltage target: its control is off and it \
                               injects its power";
                self.assume(o, "control_off", "off".to_owned(), message);
            }
            return Some(Control::Fixed);
        }
        let limits = |cim: &Cim<'a>| {
            capability(cim, o).unwrap_or_else(|| {
                [cim.number(o, "minQ").unwrap_or(f64::NAN), cim.number(o, "maxQ").unwrap_or(f64::NAN)]
            })
        };
        if class == "EquivalentInjection" {
            let regulating = self.cim.flag(o, "regulationStatus") == Some(true)
                && self.cim.flag(o, "regulationCapability") != Some(false);
            if !regulating {
                return Some(Control::Fixed);
            }
            let target = self.needed(o, "regulationTarget", "steady-state hypothesis (SSH)")?;
            let [q_min, q_max] = limits(&self.cim);
            return Some(Control::Holds(Regulation {
                vm: target / vn,
                q_min,
                q_max,
                remote: None,
                slope: 0.0,
            }));
        }
        if self.cim.flag(o, "controlEnabled") != Some(true) {
            return Some(Control::Fixed);
        }
        let Some(rc) = self.cim.target(o, "RegulatingControl") else { return Some(Control::Fixed) };
        if self.cim.flag(rc, "enabled") == Some(false) || self.cim.literal(rc, "mode") != Some("voltage") {
            return Some(Control::Fixed);
        }
        let target = self.needed(rc, "targetValue", "steady-state hypothesis (SSH)")? * kilo(&self.cim, rc);
        let regulated = self
            .cim
            .reference(rc, "Terminal")
            .and_then(|t| self.terminals.get(t))
            .and_then(|t| t.node.as_ref())
            .and_then(|n| self.buses.get(n))
            .copied()
            .unwrap_or(bus);
        let [mut q_min, mut q_max] = limits(&self.cim);
        let mut slope = 0.0;
        if class == "StaticVarCompensator" {
            // kV per Mvar, as the conformity models give it; validation refuses a negative one.
            slope = self.cim.number(o, "slope").filter(|s| *s != 0.0).map_or(0.0, |s| s * 1e-3);
            let rating = |label| self.cim.number(o, label).filter(|x| x.is_finite() && *x != 0.0);
            q_max = rating("capacitiveRating").map_or(f64::NAN, |x| vn * vn / x);
            q_min = rating("inductiveRating").map_or(f64::NAN, |x| vn * vn / x);
        }
        let remote = (self.merged.root(regulated) != self.merged.root(bus)).then_some(regulated);
        Some(Control::Holds(Regulation { vm: target / self.vn_of(regulated), q_min, q_max, remote, slope }))
    }

    /// The slack of each island; regulating units hold their voltage, the rest inject.
    fn units(&mut self) {
        let mut islands = Islands::new(self.vn.len());
        for &(a, b) in self.links.iter().chain(&self.branches) {
            islands.join(a, b);
        }
        let mut slack: HashMap<usize, usize> = HashMap::new();
        for (k, u) in self.units.iter().enumerate() {
            if !u.on || u.regulation.is_none() {
                continue;
            }
            let root = islands.root(u.bus);
            let better = |old: &Unit<'_>| {
                let rank = |u: &Unit<'_>| (u.priority > 0.0, u.reference);
                match (rank(u), rank(old)) {
                    ((true, _), (true, _)) => u.priority < old.priority,
                    ((a, b), (c, d)) if (a, b) != (c, d) => (a, b) > (c, d),
                    _ => u.rating > old.rating,
                }
            };
            match slack.get(&root).and_then(|&j| self.units.get(j)) {
                Some(old) if !better(old) => {}
                _ => {
                    slack.insert(root, k);
                }
            }
        }
        // An island without a regulating unit: its unit of highest reference priority holds
        // the target of its control, disabled as it is, or the nominal voltage. Without a
        // steady-state hypothesis (no priorities, no targets): the first of its units by class
        // (`SOURCES`), then largest rating, then lowest mRID, at the nominal voltage.
        let source = |u: &Unit<'a>| {
            let class = self.cim.class_name(u.o);
            let rank = SOURCES.iter().position(|c| *c == class);
            (u.priority > 0.0, u.priority, rank.filter(|_| self.cim.equipment_only), u.rating, u.o.mrid())
        };
        let better = |u: &Unit<'a>, old: &Unit<'a>| {
            let ((p, pu, r, s, m), (po, puo, ro, so, mo)) = (source(u), source(old));
            match (p, po) {
                (true, true) => pu < puo,
                (true, false) | (false, true) => p,
                (false, false) => {
                    let (r, ro) = (r.unwrap_or(usize::MAX), ro.unwrap_or(usize::MAX));
                    r.cmp(&ro).then(so.total_cmp(&s)).then(m.cmp(mo)).is_lt()
                }
            }
        };
        let mut fallback: HashMap<usize, usize> = HashMap::new();
        for (k, u) in self.units.iter().enumerate() {
            let root = islands.root(u.bus);
            let (priority, _, rank, _, _) = source(u);
            if !u.on || !(priority || rank.is_some()) || slack.contains_key(&root) {
                continue;
            }
            match fallback.get(&root).and_then(|&j| self.units.get(j)) {
                Some(old) if !better(u, old) => {}
                _ => {
                    fallback.insert(root, k);
                }
            }
        }
        for &k in fallback.values() {
            let Some(u) = self.units.get(k) else { continue };
            let (o, bus, by_priority) = (u.o, u.bus, u.priority > 0.0);
            let target = self
                .cim
                .target(o, "RegulatingControl")
                .and_then(|rc| Some(self.cim.number(rc, "targetValue")? * kilo(&self.cim, rc)))
                .filter(|v| by_priority && v.is_finite() && *v > 0.0);
            let vm = target.map_or(1.0, |kv| kv / self.vn_of(bus));
            let message = match target {
                None if !by_priority => {
                    "no steady-state hypothesis: taken as the island's slack, the first unit \
                                      by class and rating, holding the nominal voltage"
                        .to_owned()
                }
                Some(kv) => format!(
                    "no unit of its island regulates a voltage; taken as the island's slack by its reference \
                     priority, holding its control's target of {kv} kV"
                ),
                None => "no unit of its island regulates a voltage; taken as the island's slack by its \
                         reference priority, holding the nominal voltage"
                    .to_owned(),
            };
            self.assume(o, "slack", format!("{vm} pu"), &message);
            if let Some(u) = self.units.get_mut(k) {
                u.regulation =
                    Some(Regulation { vm, q_min: f64::NAN, q_max: f64::NAN, remote: None, slope: 0.0 });
            }
            slack.insert(islands.root(bus), k);
        }
        if slack.is_empty() && !self.units.is_empty() {
            self.problems.push(ImportProblem {
                table: "RegulatingControl",
                index: None,
                field: None,
                rule: "no_slack",
                message: "no unit regulates a voltage or has a reference priority: no island has a slack"
                    .to_owned(),
                fix: "enable the voltage control of a synchronous machine or external network injection \
                      (controlEnabled in the steady-state hypothesis), or give one a referencePriority"
                    .to_owned(),
            });
        }
        let chosen: HashSet<usize> = slack.values().copied().collect();
        let listed: HashSet<usize> = fallback.values().copied().collect();
        let units = std::mem::take(&mut self.units);
        for (k, u) in units.iter().enumerate() {
            let on = f64::from(u8::from(u.on));
            match u.regulation {
                Some(r) if chosen.contains(&k) => {
                    if u.priority <= 0.0 && !u.reference && !listed.contains(&k) {
                        let message = "no unit of its island has a reference priority or is at its angle \
                                       reference node; taken as the island's slack, the regulating unit of \
                                       largest rating";
                        self.assume(u.o, "slack", "slack".to_owned(), message);
                    }
                    if r.remote.is_some() {
                        let message = "the island's slack regulates another node; it holds the target at its \
                                       own node";
                        self.assume(u.o, "remote_slack", format!("{} pu", r.vm), message);
                    }
                    let values =
                        [("bus", u.bus as f64), ("vm_pu", r.vm), ("va_degree", 0.0), ("in_service", on)];
                    self.push("ext_grid", u.o, Some(""), &values, &[]);
                }
                Some(r) if u.on => {
                    let values = [
                        ("bus", u.bus as f64),
                        ("p_mw", u.p),
                        ("vm_pu", r.vm),
                        ("min_q_mvar", r.q_min),
                        ("max_q_mvar", r.q_max),
                        ("in_service", on),
                    ];
                    let row = self.push("gen", u.o, Some(""), &values, &[]);
                    if r.remote.is_some() || r.slope != 0.0 {
                        self.regulated.push((row, r.remote, r.slope));
                    }
                }
                _ => {
                    let values = [("bus", u.bus as f64), ("p_mw", u.p), ("q_mvar", u.q), ("in_service", on)];
                    self.push("sgen", u.o, Some(""), &values, &[]);
                }
            }
        }
    }

    fn shunts(&mut self) {
        for class in ["LinearShuntCompensator", "NonlinearShuntCompensator", "EquivalentShunt"] {
            for o in self.cim.objects(class) {
                let Some(ends) = self.ends(o, 1) else { continue };
                let Some(&end) = ends.first() else { continue };
                let y = if class == "EquivalentShunt" {
                    let (Some(g), Some(b)) = (self.optional(o, "g", 0.0), self.optional(o, "b", 0.0)) else {
                        continue;
                    };
                    Complex64::new(g, b)
                } else {
                    let sections = if let Some(n) = self.cim.number(o, "sections") {
                        n
                    } else {
                        let Some(n) = self.needed(o, "normalSections", "equipment (EQ)") else { continue };
                        let message =
                            format!("no sections in the steady-state hypothesis; taken as normal, {n}");
                        self.assume(o, "shunt_sections", n.to_string(), &message);
                        n
                    };
                    if self.cim.flag(o, "controlEnabled") == Some(true) {
                        let message = format!(
                            "control is enabled; it stays at {sections} sections during the power flow"
                        );
                        self.assume(o, "shunt_held", sections.to_string(), &message);
                    }
                    if class == "LinearShuntCompensator" {
                        let (Some(g), Some(b)) =
                            (self.optional(o, "gPerSection", 0.0), self.optional(o, "bPerSection", 0.0))
                        else {
                            continue;
                        };
                        Complex64::new(g, b) * sections
                    } else {
                        let points = self.cim.referrers(
                            o,
                            "NonlinearShuntCompensatorPoint",
                            "NonlinearShuntCompensator",
                        );
                        points
                            .into_iter()
                            .filter(|p| {
                                self.cim.number(p, "sectionNumber").is_some_and(|n| n <= sections + 0.5)
                            })
                            .map(|p| {
                                Complex64::new(
                                    self.cim.number(p, "g").unwrap_or(0.0),
                                    self.cim.number(p, "b").unwrap_or(0.0),
                                )
                            })
                            .sum()
                    }
                };
                if !(y.re.is_finite() && y.im.is_finite()) {
                    self.problem(
                        o,
                        "not_finite",
                        "has an admittance that is not finite",
                        "give finite values",
                    );
                    continue;
                }
                let vn = self.vn_of(end.bus);
                let on = f64::from(u8::from(self.cim.in_service(o) && end.connected));
                let values = [
                    ("bus", end.bus as f64),
                    ("vn_kv", vn),
                    ("p_mw", y.re * vn * vn),
                    ("q_mvar", -y.im * vn * vn),
                    ("in_service", on),
                ];
                self.push("shunt", o, Some(""), &values, &[]);
            }
        }
    }

    /// Conducting equipment the import does not map, in service: refused.
    fn unsupported(&mut self) {
        const MAPPED: &[&str] = &[
            "ACLineSegment",
            "SeriesCompensator",
            "EquivalentBranch",
            "Switch",
            "PowerTransformer",
            "EnergyConsumer",
            "AsynchronousMachine",
            "SynchronousMachine",
            "ExternalNetworkInjection",
            "EquivalentInjection",
            "PowerElectronicsConnection",
            "StaticVarCompensator",
            "LinearShuntCompensator",
            "NonlinearShuntCompensator",
            "EquivalentShunt",
        ];
        let equipment = self
            .cim
            .objects("ConductingEquipment")
            .into_iter()
            .chain(self.cim.objects("DCConductingEquipment"));
        for o in equipment {
            if MAPPED.iter().chain(IGNORED).any(|c| self.cim.is_a(o, c)) || !self.cim.in_service(o) {
                continue;
            }
            let connected = self
                .by_equipment
                .get(o.mrid())
                .is_none_or(|ts| ts.iter().any(|t| self.terminals.get(t).is_none_or(|t| t.connected)));
            if !connected {
                continue;
            }
            let class = self.cim.class_name(o);
            let hvdc = class.starts_with("DC") || self.cim.is_a(o, "ACDCConverter");
            let fix = if hvdc {
                "take the HVDC link out of service, or replace each converter with an equivalent injection"
            } else {
                "take it out of service, or replace it with supported equipment"
            };
            self.problem(o, "unsupported_class", &format!("{class} is not supported"), fix);
        }
    }
}

/// Union-find over bus indices (Tarjan 1975, path halving).
struct Islands {
    parent: Vec<usize>,
}

impl Islands {
    fn new(n: usize) -> Islands {
        Islands { parent: (0..n).collect() }
    }

    fn root(&mut self, bus: i64) -> usize {
        let Ok(mut k) = usize::try_from(bus) else { return usize::MAX };
        while let Some(&p) = self.parent.get(k) {
            if p == k {
                return k;
            }
            let grand = self.parent.get(p).copied().unwrap_or(p);
            if let Some(slot) = self.parent.get_mut(k) {
                *slot = grand;
            }
            k = grand;
        }
        k
    }

    fn join(&mut self, a: i64, b: i64) {
        let (ra, rb) = (self.root(a), self.root(b));
        if let Some(slot) = self.parent.get_mut(ra) {
            *slot = rb;
        }
    }
}

/// The vector group of a transformer from its ends' connection kinds and clock numbers, when
/// they are complete and consistent; else `None` (the conversion then states its choice).
fn vector_group(hv: &Winding, others: &[&Winding]) -> Option<String> {
    let letters = |kind: Option<&str>, upper: bool| {
        let name = match kind? {
            "D" => "D",
            "Y" => "Y",
            "Yn" => "YN",
            "Z" => "Z",
            "Zn" => "ZN",
            _ => return None,
        };
        Some(if upper { name.to_owned() } else { name.to_lowercase() })
    };
    let odd = |kind: Option<&str>| matches!(kind, Some("D" | "Z" | "Zn"));
    let mut group = letters(hv.kind, true)?;
    if others.len() == 2 {
        group.push('0');
    }
    for w in others {
        let clock = (w.clock - hv.clock).rem_euclid(12);
        if (odd(hv.kind) != odd(w.kind)) != (clock % 2 == 1) {
            return None;
        }
        group.push_str(&letters(w.kind, false)?);
        group.push_str(&clock.to_string());
    }
    Some(group)
}

/// `message` with the pandapower row's name replaced by the element's.
fn renamed(message: &str, table: &str, index: Option<i64>, label: &str) -> String {
    match index {
        Some(i) => message.replacen(&format!("{table} {i}"), label, 1),
        None => message.to_owned(),
    }
}

/// Read and convert a CGMES model.
/// CGMES carries no transformer zero-sequence data in its power-flow profiles: one assumption
/// for all transformers instead of one each.
fn summarize_zero_sequence(assumptions: &mut Vec<Assumption>) {
    let count = assumptions.iter().filter(|a| a.rule == "zero_sequence").count();
    if count == 0 {
        return;
    }
    assumptions.retain(|a| a.rule != "zero_sequence");
    let plural = if count == 1 { "" } else { "s" };
    assumptions.push(Assumption {
        table: "PowerTransformer",
        index: None,
        field: None,
        rule: "zero_sequence",
        value: "positive sequence".to_owned(),
        message: format!(
            "{count} transformer{plural}: zero-sequence impedance taken as the positive sequence's; \
             only unbalanced faults depend on it"
        ),
    });
}

pub(crate) fn imported(documents: &[&str], options: Options, limits: &Limits) -> Result<Imported, Error> {
    let data = read(documents, limits)?;
    let mut m = Mapper {
        cim: Cim::new(&data),
        terminals: HashMap::new(),
        by_equipment: HashMap::new(),
        buses: HashMap::new(),
        vn: Vec::new(),
        bad: HashSet::new(),
        rows: BTreeMap::new(),
        origin: HashMap::new(),
        problems: Vec::new(),
        assumptions: Vec::new(),
        links: Vec::new(),
        branches: Vec::new(),
        units: Vec::new(),
        merged: Islands::new(0),
        regulated: Vec::new(),
    };
    m.topology();
    m.switches();
    m.lines();
    m.merged = Islands::new(m.vn.len());
    for (a, b) in m.links.clone() {
        m.merged.join(a, b);
    }
    m.transformers();
    m.loads();
    m.injections();
    m.units();
    m.shunts();
    m.unsupported();
    let rows: usize = m.rows.values().map(|r| r.len).sum();
    Limits::check("elements", limits.elements, rows)?;
    if !m.problems.is_empty() {
        return Err(Error::Import { format: FORMAT, problems: m.problems });
    }
    let equipment_only = m.cim.equipment_only;
    let Mapper { rows, origin, assumptions, regulated, .. } = m;
    let mut net = Network::new(FREQUENCY_HZ);
    net.continuous_lines = true;
    for (name, table) in rows {
        if let Some(table) = table.table() {
            net = net.table(name, table);
        }
    }
    // The documents' model: slacks hold their voltage, loads follow their response.
    let purpose = Purpose::PowerFlow { constant_power: false, losses: WindingSide::Hv };
    let options = &Options { purpose, ..options };
    let source = |table: &'static str, index: Option<i64>| index.and_then(|i| origin.get(&(table, i)));
    let mut imported = net.to_model(options).map_err(|e| match e {
        Error::Import { problems, .. } => Error::Import {
            format: FORMAT,
            problems: problems
                .into_iter()
                .map(|p| match source(p.table, p.index) {
                    Some(o) => {
                        let message = renamed(&p.message, p.table, p.index, &o.label);
                        ImportProblem { table: o.class, index: None, field: None, message, ..p }
                    }
                    None => p,
                })
                .collect(),
        },
        other => other,
    })?;
    imported.assumptions.retain(|a| a.table != "ext_grid");
    let regulated: HashMap<_, _> = regulated
        .iter()
        .filter_map(|&(row, bus, slope)| Some((element_id("gen", row)?, (bus, slope))))
        .collect();
    for g in &mut imported.model.generators {
        if let (Some(&(bus, slope)), Some(crate::model::Control::Voltage { node, slope_v_per_var, .. })) =
            (regulated.get(&g.id), g.control.as_mut())
        {
            *node = bus;
            *slope_v_per_var = (slope != 0.0).then_some(slope);
        }
    }
    for s in &mut imported.model.sources {
        s.sk = VoltAmperes(IDEAL_SK_VA);
    }
    for a in &mut imported.assumptions {
        if let Some(o) = source(a.table, a.index) {
            a.message = renamed(&a.message, a.table, a.index, &o.label);
            (a.table, a.index, a.field) = (o.class, None, None);
        }
    }
    summarize_zero_sequence(&mut imported.assumptions);
    if equipment_only {
        imported.assumptions.push(Assumption {
            table: "FullModel",
            index: None,
            field: None,
            rule: "equipment_only",
            value: "no SSH".to_owned(),
            message:
                "no document holds a steady-state hypothesis: every terminal is connected, equipment is in \
                      service unless normallyInService says otherwise, and the operating values listed are \
                      filled; give operating points as profiles"
                    .to_owned(),
        });
    }
    imported.assumptions.extend(assumptions);
    let mut names = Vec::new();
    for ((table, row), o) in &origin {
        let Some(suffix) = o.suffix else { continue };
        let id = if *table == "bus" { Some(*row) } else { element_id(table, *row) };
        let Some(id) = id else { continue };
        names.push(Name { table: o.class, index: *row, name: format!("{}{suffix}", o.mrid), id });
    }
    imported.names = names;
    Ok(imported.keep_names())
}

/// A machine's reactive limits from its reactive capability curve at its active power,
/// Mvar: the curve's minimum and maximum (`y1value`, `y2value`) interpolated linearly in the
/// active power (`xvalue`, MW generated), held at the curve's ends beyond them. `minQ` and
/// `maxQ` hold only where there is no curve (IEC 61970-301, `SynchronousMachine.minQ`).
fn capability<'a>(cim: &Cim<'a>, o: &'a Object) -> Option<[f64; 2]> {
    let curve = cim.target(o, "InitialReactiveCapabilityCurve")?;
    let mut points: Vec<[f64; 3]> = cim
        .referrers(curve, "CurveData", "Curve")
        .into_iter()
        .filter_map(|d| {
            Some([cim.number(d, "xvalue")?, cim.number(d, "y1value")?, cim.number(d, "y2value")?])
        })
        .filter(|p| p.iter().all(|v| v.is_finite()))
        .collect();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (first, last) = (*points.first()?, *points.last()?);
    // The documents give P in the load sign; the curve in MW generated.
    let p = -cim.number(o, "p").unwrap_or(0.0);
    if p <= first[0] {
        return Some([first[1], first[2]]);
    }
    if p >= last[0] {
        return Some([last[1], last[2]]);
    }
    let [a, b] = points.windows(2).find(|w| w.iter().any(|q| q[0] >= p))?.try_into().ok()?;
    let t = (p - a[0]) / (b[0] - a[0]);
    Some([a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])])
}
