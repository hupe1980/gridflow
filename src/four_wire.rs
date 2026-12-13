//! A grid's low-voltage part as a four-wire TN-C-S network: a neutral at every node and in every
//! line, the feeding transformer's star point on it, the neutral earthed at the substation and at
//! each customer.

use crate::error::{Error, Problem};
use crate::import::Assumption;
use crate::model::{ElementKind as K, Id, Impedance, Model, Neutral, Terminal, Winding};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Highest rated voltage of a low-voltage node: 1000 V a.c. (IEC 60038:2009, low voltage).
const LOW_VOLTAGE: f64 = 1000.0;

/// How [`Grid::four_wire`](crate::Grid::four_wire) builds a grid four-wire (TN-C-S): every node
/// at or below 1 kV gets a neutral, every line between two of them given by sequence parameters a
/// [`Neutral`], every transformer winding at such a node its star point on the neutral.
///
/// The neutral is earthed at each substation (a low-voltage node at a transformer or a source)
/// through [`substation`](FourWire::substation), or the transformer's own star-point earthing
/// where that is not solid, and at each customer (another low-voltage node with a load or a
/// generator) through [`customer`](FourWire::customer). A node's given earthing of its neutral is
/// kept.
///
/// ```
/// use gridflow::{FourWire, Grid, model::Impedance};
///
/// let grid = Grid::from_json(&std::fs::read_to_string("examples/feeder.json")?)?;
/// // Earthed solidly at the transformer, through 10 Ω at every customer.
/// let four = grid.four_wire(&FourWire::new(Some(Impedance::ohm(10.0))))?;
/// for a in four.assumptions() {
///     println!("{a}"); // lines 7: neutral taken as large as a phase (ratio 1) [neutral_conductor]
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FourWire {
    /// Earthing of the neutral at each customer; `None` earths it at the substation only (TN-C).
    /// The operator's value: there is no default.
    pub customer: Option<Impedance>,
    /// Earthing of the neutral at each substation (default solid).
    pub substation: Impedance,
    /// Resistivity of the earth for every line's neutral, in Ω·m (default 100).
    pub earth_resistivity_ohm_m: f64,
    /// The neutral's cross-section over a phase's, by line id (default 1 for every line, which
    /// the build lists as an assumption).
    pub neutral_ratio: BTreeMap<Id, f64>,
}

impl FourWire {
    /// A build with the given customer earthing, solid at the substation, earth of 100 Ω·m.
    #[must_use]
    pub fn new(customer: Option<Impedance>) -> FourWire {
        FourWire {
            customer,
            substation: Impedance::SOLID,
            earth_resistivity_ohm_m: Neutral::default().earth_resistivity_ohm_m,
            neutral_ratio: BTreeMap::new(),
        }
    }

    /// The same build with the substation earthed through `z`.
    #[must_use]
    pub fn substation(mut self, z: Impedance) -> FourWire {
        self.substation = z;
        self
    }

    /// The same build with earth of `ohm_m` Ω·m.
    #[must_use]
    pub fn earth_resistivity(mut self, ohm_m: f64) -> FourWire {
        self.earth_resistivity_ohm_m = ohm_m;
        self
    }

    /// The same build with the neutral of `line` `ratio` times a phase's cross-section (95/150
    /// for a 3×150/95 cable).
    #[must_use]
    pub fn neutral(mut self, line: Id, ratio: f64) -> FourWire {
        self.neutral_ratio.insert(line, ratio);
        self
    }
}

fn option_problems(o: &FourWire) -> Vec<Problem> {
    let mut problems = Vec::new();
    let mut check = |ok: bool, field: &'static str, message: String, fix: &str| {
        if !ok {
            problems.push(Problem::new(K::Grid, None, Some(field), "out_of_range", message, fix));
        }
    };
    let passive = |z: Impedance| z.r.0.is_finite() && z.x.0.is_finite() && z.r.0 >= 0.0 && z.x.0 >= 0.0;
    if let Some(z) = o.customer {
        check(
            passive(z),
            "customer",
            format!("customer earthing {} + j{} Ω", z.r.0, z.x.0),
            "give a finite, non-negative earthing impedance, or none",
        );
    }
    check(
        passive(o.substation),
        "substation",
        format!("substation earthing {} + j{} Ω", o.substation.r.0, o.substation.x.0),
        "give a finite, non-negative earthing impedance (0 for solid)",
    );
    check(
        o.earth_resistivity_ohm_m.is_finite() && o.earth_resistivity_ohm_m > 0.0,
        "earth_resistivity_ohm_m",
        format!("earth resistivity {} Ω·m", o.earth_resistivity_ohm_m),
        "give a positive resistivity, 100 Ω·m where it is not known",
    );
    for (&line, &ratio) in &o.neutral_ratio {
        if !(ratio.is_finite() && ratio > 0.0) {
            problems.push(Problem::new(
                K::Line,
                Some(line),
                Some("neutral_ratio"),
                "out_of_range",
                format!("neutral ratio {ratio}"),
                "give the neutral's cross-section over a phase's, e.g. 1 or 95/150",
            ));
        }
    }
    problems
}

/// The four-wire model and the ratios it took by default.
pub(crate) fn build(model: &Model, o: &FourWire) -> Result<(Model, Vec<Assumption>), Error> {
    let problems = option_problems(o);
    if !problems.is_empty() {
        return Err(Error::Invalid(problems));
    }
    let mut problems = Vec::new();
    let low: HashSet<Id> = model
        .nodes
        .iter()
        .filter(|n| n.u_rated.0 > 0.0 && n.u_rated.0 <= LOW_VOLTAGE)
        .map(|n| n.id)
        .collect();
    if low.is_empty() {
        return Err(Error::invalid(Problem::new(
            K::Grid,
            None,
            Some("nodes"),
            "no_low_voltage",
            "no node is at or below 1 kV, so there is nothing to build four-wire",
            "build a grid with a low-voltage part",
        )));
    }
    let mut out = model.clone();
    // Substations: their earthing, the first stated one of a transformer side, else the option.
    let mut substation: HashMap<Id, Impedance> = HashMap::new();
    for t in &model.transformers {
        for (node, winding, earthing, field) in [
            (t.from, t.winding_from, t.earthing_from, "winding_from"),
            (t.to, t.winding_to, t.earthing_to, "winding_to"),
        ] {
            if !low.contains(&node) {
                continue;
            }
            if !matches!(winding, Winding::Yn | Winding::Zn) {
                problems.push(Problem::new(
                    K::Transformer,
                    Some(t.id),
                    Some(field),
                    "four_wire_winding",
                    format!(
                        "the {} winding at low-voltage node {node} has no earthed star point for the neutral",
                        winding.as_str()
                    ),
                    "give the low-voltage winding as yn or zn (Dyn5 for a distribution transformer)",
                ));
            }
            let z = if earthing.is_solid() { o.substation } else { earthing };
            substation
                .entry(node)
                .and_modify(|e| {
                    if e.is_solid() {
                        *e = z;
                    }
                })
                .or_insert(z);
        }
    }
    for s in &model.sources {
        if low.contains(&s.node) {
            substation.entry(s.node).or_insert(o.substation);
        }
    }
    let customers: HashSet<Id> = model.loads.iter().chain(&model.generators).map(|l| l.node).collect();
    for node in out.nodes.iter_mut().filter(|n| low.contains(&n.id)) {
        if !node.terminals.contains(&Terminal::N) {
            node.terminals.push(Terminal::N);
        }
        let earthing = substation.get(&node.id).copied().or(if customers.contains(&node.id) {
            o.customer
        } else {
            None
        });
        if let Some(z) = earthing {
            node.earthing.entry(Terminal::N).or_insert(z);
        }
    }
    let mut assumptions = Vec::new();
    let mut stated: HashSet<Id> = HashSet::new();
    for line in &mut out.lines {
        let (Some(seq), true) = (&mut line.sequence, low.contains(&line.from) && low.contains(&line.to))
        else {
            continue;
        };
        let given = o.neutral_ratio.get(&line.id).copied();
        if given.is_some() {
            stated.insert(line.id);
        }
        if seq.neutral.is_some() && given.is_none() {
            continue;
        }
        if seq.neutral.is_none() && given.is_none() {
            let replaced = if seq.r0.is_some() {
                "; its zero-sequence impedance gives way to the neutral and the earth"
            } else {
                ""
            };
            assumptions.push(Assumption {
                table: "lines",
                index: Some(line.id),
                field: Some("sequence.neutral.ratio"),
                rule: "neutral_conductor",
                value: "1".into(),
                message: format!("line {}: neutral taken as large as a phase (ratio 1){replaced}", line.id),
            });
        }
        seq.neutral =
            Some(Neutral { ratio: given.unwrap_or(1.0), earth_resistivity_ohm_m: o.earth_resistivity_ohm_m });
        seq.r0 = None;
        seq.x0 = None;
        seq.c0.0 = 0.0;
        seq.tan0 = 0.0;
    }
    for &line in o.neutral_ratio.keys().filter(|id| !stated.contains(id)) {
        problems.push(Problem::new(
            K::Line,
            Some(line),
            Some("neutral_ratio"),
            "not_converted",
            format!("line {line} is no low-voltage line given by sequence parameters"),
            "give neutral ratios of low-voltage lines only; a matrix line states its neutral itself",
        ));
    }
    if problems.is_empty() { Ok((out, assumptions)) } else { Err(Error::Invalid(problems)) }
}
