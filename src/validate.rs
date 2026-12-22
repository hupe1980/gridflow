//! Validation: every problem of a grid, found before solving and reported at once.
#![deny(clippy::indexing_slicing)]

use crate::error::Problem;
use crate::model::{
    Connection, Control, ElementKind as K, Id, Impedance, Line, Load, Measurement, Model, Neutral, Node,
    PowerSpec, SequenceParameters, ShortCircuitModel, Side, Terminal,
};
use std::collections::{HashMap, HashSet};

struct Check {
    problems: Vec<Problem>,
}

impl Check {
    fn push(
        &mut self,
        kind: K,
        id: Option<Id>,
        field: Option<&'static str>,
        rule: &'static str,
        message: impl Into<String>,
        fix: impl Into<String>,
    ) {
        self.problems.push(Problem::new(kind, id, field, rule, message, fix));
    }

    fn finite(&mut self, kind: K, id: Id, field: &'static str, value: f64) -> bool {
        if value.is_finite() {
            true
        } else {
            self.push(
                kind,
                Some(id),
                Some(field),
                "not_finite",
                format!("{value} is not a finite number"),
                "give a finite value",
            );
            false
        }
    }

    fn positive(&mut self, kind: K, id: Id, field: &'static str, value: f64) {
        if self.finite(kind, id, field, value) && value <= 0.0 {
            self.push(
                kind,
                Some(id),
                Some(field),
                "not_positive",
                format!("{value} must be greater than zero"),
                "give a positive value",
            );
        }
    }

    fn non_negative(&mut self, kind: K, id: Id, field: &'static str, value: f64) {
        if self.finite(kind, id, field, value) && value < 0.0 {
            self.push(
                kind,
                Some(id),
                Some(field),
                "negative",
                format!("{value} must not be negative"),
                "give zero or a positive value",
            );
        }
    }

    /// An angle of a transformer in degrees.
    fn angle(&mut self, kind: K, id: Id, field: &'static str, value: f64) {
        if self.finite(kind, id, field, value) && value.abs() > 180.0 {
            self.push(
                kind,
                Some(id),
                Some(field),
                "out_of_range",
                format!("{value}° is outside −180…180"),
                "give the angle in degrees, between −180 and 180",
            );
        }
    }

    fn impedance(&mut self, kind: K, id: Id, field: &'static str, z: Impedance) {
        if !(z.r.0.is_finite() && z.x.0.is_finite()) {
            self.push(
                kind,
                Some(id),
                Some(field),
                "not_finite",
                "the impedance is not finite",
                "give finite r_ohm and x_ohm",
            );
        } else if z.r.0 < 0.0 {
            self.push(
                kind,
                Some(id),
                Some(field),
                "negative",
                "the resistance is negative",
                "give r_ohm ≥ 0",
            );
        }
    }

    fn node<'a>(
        &mut self,
        nodes: &HashMap<Id, &'a Node>,
        kind: K,
        id: Id,
        field: &'static str,
        node: Id,
    ) -> Option<&'a Node> {
        let found = nodes.get(&node).copied();
        if found.is_none() {
            self.push(
                kind,
                Some(id),
                Some(field),
                "unknown_node",
                format!("node {node} does not exist"),
                "refer to the id of a node in the grid",
            );
        }
        found
    }
}

fn has_phases(node: &Node) -> bool {
    Terminal::PHASES.iter().all(|t| node.terminals.contains(t))
}

/// Every problem of `model`; empty when it is valid.
pub(crate) fn validate(model: &Model) -> Vec<Problem> {
    let mut c = Check { problems: Vec::new() };
    if !(model.frequency_hz.is_finite() && model.frequency_hz > 0.0) {
        c.push(
            K::Grid,
            None,
            Some("frequency_hz"),
            "not_positive",
            format!("frequency {} Hz is not a positive number", model.frequency_hz),
            "give the system frequency, e.g. 50",
        );
    }

    if model.sources.is_empty() && !model.nodes.is_empty() {
        c.push(
            K::Grid,
            None,
            Some("sources"),
            "no_source",
            "the grid has no source, so no node has a defined voltage",
            "add a source (the feeding grid or transformer secondary) at the slack node",
        );
    }

    // Ids unique across all kinds.
    let mut seen: HashMap<Id, K> = HashMap::new();
    let all = model
        .nodes
        .iter()
        .map(|e| (K::Node, e.id))
        .chain(model.lines.iter().map(|e| (K::Line, e.id)))
        .chain(model.links.iter().map(|e| (K::Link, e.id)))
        .chain(model.transformers.iter().map(|e| (K::Transformer, e.id)))
        .chain(model.sources.iter().map(|e| (K::Source, e.id)))
        .chain(model.loads.iter().map(|e| (K::Load, e.id)))
        .chain(model.generators.iter().map(|e| (K::Generator, e.id)))
        .chain(model.shunts.iter().map(|e| (K::Shunt, e.id)))
        .chain(model.regulators.iter().map(|e| (K::Regulator, e.id)))
        .chain(sensors(model));
    for (kind, id) in all {
        if let Some(first) = seen.insert(id, kind) {
            c.push(
                kind,
                Some(id),
                Some("id"),
                "duplicate_id",
                format!("id {id} is also used by a {first}"),
                "give every element its own id",
            );
        }
    }

    let mut nodes: HashMap<Id, &Node> = HashMap::new();
    for n in &model.nodes {
        nodes.entry(n.id).or_insert(n);
        c.positive(K::Node, n.id, "u_rated_v", n.u_rated.0);
        let unique: HashSet<_> = n.terminals.iter().collect();
        if n.terminals.is_empty() || !n.terminals.iter().any(|t| t.phase_index().is_some()) {
            c.push(
                K::Node,
                Some(n.id),
                Some("terminals"),
                "no_phase",
                "the node has no phase terminal",
                "list at least one of a, b, c",
            );
        }
        if unique.len() != n.terminals.len() {
            c.push(
                K::Node,
                Some(n.id),
                Some("terminals"),
                "duplicate_terminal",
                "a terminal is listed twice",
                "list each terminal once",
            );
        }
        for (t, z) in &n.earthing {
            if !n.terminals.contains(t) {
                c.push(
                    K::Node,
                    Some(n.id),
                    Some("earthing"),
                    "unknown_terminal",
                    format!("terminal {t} is earthed but not present"),
                    "earth only terminals listed in terminals",
                );
            }
            c.impedance(K::Node, n.id, "earthing", *z);
        }
    }

    for l in &model.lines {
        line(&mut c, &nodes, l);
    }

    for l in &model.links {
        let a = c.node(&nodes, K::Link, l.id, "from", l.from);
        let b = c.node(&nodes, K::Link, l.id, "to", l.to);
        if l.from == l.to {
            c.push(
                K::Link,
                Some(l.id),
                Some("to"),
                "same_node",
                "both sides connect to the same node",
                "connect two different nodes",
            );
        }
        if let (Some(a), Some(b)) = (a, b) {
            if !same_voltage(a, b) {
                c.push(
                    K::Link,
                    Some(l.id),
                    None,
                    "voltage_mismatch",
                    format!("nodes {} and {} have different rated voltages", a.id, b.id),
                    "links connect nodes of equal rated voltage; use a transformer between voltage levels",
                );
            }
            let (ta, tb): (HashSet<_>, HashSet<_>) =
                (a.terminals.iter().collect(), b.terminals.iter().collect());
            if ta != tb {
                c.push(
                    K::Link,
                    Some(l.id),
                    None,
                    "terminal_mismatch",
                    format!("nodes {} and {} have different terminals", a.id, b.id),
                    "give both nodes the same terminals",
                );
            }
        }
    }

    for t in &model.transformers {
        let k = K::Transformer;
        let a = c.node(&nodes, k, t.id, "from", t.from);
        let b = c.node(&nodes, k, t.id, "to", t.to);
        if t.from == t.to {
            c.push(
                k,
                Some(t.id),
                Some("to"),
                "same_node",
                "both sides connect to the same node",
                "connect two different nodes",
            );
        }
        for node in [a, b].into_iter().flatten() {
            if !has_phases(node) {
                c.push(
                    k,
                    Some(t.id),
                    None,
                    "missing_phase",
                    format!("node {} lacks a phase terminal", node.id),
                    "connect three-phase transformers to nodes with terminals a, b, c",
                );
            }
        }
        c.positive(k, t.id, "u1_v", t.u1.0);
        c.positive(k, t.id, "u2_v", t.u2.0);
        c.positive(k, t.id, "sn_va", t.sn.0);
        if c.finite(k, t.id, "uk", t.uk) && !(t.uk > 0.0 && t.uk < 1.0) {
            c.push(
                k,
                Some(t.id),
                Some("uk"),
                "out_of_range",
                format!("uk = {} is outside (0, 1)", t.uk),
                "give the relative short-circuit voltage, e.g. 0.04 for 4 %",
            );
        }
        c.non_negative(k, t.id, "pk_w", t.pk.0);
        if t.sn.0 > 0.0 && t.pk.0 / t.sn.0 > t.uk {
            c.push(
                k,
                Some(t.id),
                Some("pk_w"),
                "out_of_range",
                "pk_w / sn_va exceeds uk",
                "copper losses cannot exceed uk · sn_va; check the units (W, VA)",
            );
        }
        if c.finite(k, t.id, "i0", t.i0) && !(0.0..1.0).contains(&t.i0) {
            c.push(
                k,
                Some(t.id),
                Some("i0"),
                "out_of_range",
                format!("i0 = {} is outside [0, 1)", t.i0),
                "give the relative no-load current, e.g. 0.005",
            );
        }
        if let Some(thermal) = &t.thermal {
            c.problems.extend(crate::thermal::problems(thermal, Some(t.id), crate::thermal::loss_ratio(t)));
        }
        c.non_negative(k, t.id, "p0_w", t.p0.0);
        if t.sn.0 > 0.0 && t.p0.0 / t.sn.0 > t.i0 {
            c.push(
                k,
                Some(t.id),
                Some("p0_w"),
                "out_of_range",
                "p0_w / sn_va exceeds i0",
                "iron losses cannot exceed i0 · sn_va; give i0 or check the units",
            );
        }
        if (-12..=12).contains(&t.clock) {
            // Delta and zigzag windings each turn the voltage by an odd multiple of 30°.
            let odd = |w: crate::model::Winding| w == crate::model::Winding::D || w.zigzag();
            if t.winding_from.zigzag() && t.winding_to.zigzag() {
                c.push(
                    k,
                    Some(t.id),
                    Some("winding_to"),
                    "two_zigzags",
                    "both windings are zigzag",
                    "make one side star or delta (Yzn5, Dzn0)",
                );
            } else if (odd(t.winding_from) != odd(t.winding_to)) != (t.clock.rem_euclid(2) == 1) {
                c.push(
                    k,
                    Some(t.id),
                    Some("clock"),
                    "clock_parity",
                    format!("clock {} does not fit the windings", t.clock),
                    "use an odd clock when exactly one side is delta or zigzag (Dyn5, Yd11, Yzn5) and an even one otherwise (Yy0, Dd0, Dzn0)",
                );
            }
        } else {
            c.push(
                k,
                Some(t.id),
                Some("clock"),
                "out_of_range",
                format!("clock {} is outside −12…12", t.clock),
                "give the vector group's clock number, e.g. 5 for Dyn5",
            );
        }
        c.angle(k, t.id, "shift_deg", t.shift_deg);
        if let Some(tap) = t.tap {
            c.angle(k, t.id, "tap", tap.angle_deg);
            let (lo, hi) = (tap.min.min(tap.max), tap.min.max(tap.max));
            if !(lo..=hi).contains(&tap.pos) {
                c.push(
                    k,
                    Some(t.id),
                    Some("tap"),
                    "out_of_range",
                    format!("tap position {} is outside {}…{}", tap.pos, tap.min, tap.max),
                    "give a position between min and max",
                );
            }
            if !(lo..=hi).contains(&tap.nom) {
                c.push(
                    k,
                    Some(t.id),
                    Some("tap"),
                    "out_of_range",
                    format!("nominal tap {} is outside {}…{}", tap.nom, tap.min, tap.max),
                    "give a nominal position between min and max",
                );
            }
            c.non_negative(k, t.id, "tap", tap.size.0);
            let side_u = match tap.side {
                crate::model::Side::From => t.u1.0,
                crate::model::Side::To => t.u2.0,
            };
            if tap.ratio(side_u).re <= 0.0 {
                c.push(
                    k,
                    Some(t.id),
                    Some("tap"),
                    "out_of_range",
                    "the tapped winding has no positive voltage in phase with its rated one",
                    "check tap size_v (volts per step), angle_deg and the positions",
                );
            }
        }
        c.impedance(k, t.id, "earthing_from", t.earthing_from);
        c.impedance(k, t.id, "earthing_to", t.earthing_to);
        for (field, winding, earthing, node) in [
            ("earthing_from", t.winding_from, t.earthing_from, a),
            ("earthing_to", t.winding_to, t.earthing_to, b),
        ] {
            if earthing == crate::model::Impedance::default() {
                continue;
            }
            let neutral = node.is_some_and(|n| n.terminals.contains(&Terminal::N));
            if !winding.earthed() || neutral {
                c.push(
                    k,
                    Some(t.id),
                    Some(field),
                    "unused",
                    if neutral {
                        "the star point connects to the node's neutral, so this earthing is not used"
                            .to_string()
                    } else {
                        format!("a winding {} has no star point to earth", winding.as_str())
                    },
                    if neutral {
                        "earth the neutral at the node (node earthing) instead"
                    } else {
                        "remove the earthing, or make the winding yn or zn"
                    },
                );
            }
        }
    }

    for s in &model.sources {
        let k = K::Source;
        if let Some(node) = c.node(&nodes, k, s.id, "node", s.node)
            && !has_phases(node)
        {
            c.push(
                k,
                Some(s.id),
                Some("node"),
                "missing_phase",
                format!("node {} lacks a phase terminal", node.id),
                "connect sources to nodes with terminals a, b, c",
            );
        }
        c.positive(k, s.id, "u_ref_pu", s.u_ref_pu);
        c.finite(k, s.id, "angle_rad", s.angle_rad);
        c.positive(k, s.id, "sk_va", s.sk.0);
        c.non_negative(k, s.id, "rx_ratio", s.rx_ratio);
        c.positive(k, s.id, "z01_ratio", s.z01_ratio);
    }

    set_points(&mut c, model);
    for (kind, list) in [(K::Load, &model.loads), (K::Generator, &model.generators)] {
        for l in list {
            appliance(&mut c, &nodes, kind, l);
        }
    }

    for s in &model.shunts {
        c.node(&nodes, K::Shunt, s.id, "node", s.node);
        for (field, v) in [
            ("g1_s", Some(s.g1.0)),
            ("b1_s", Some(s.b1.0)),
            ("g0_s", s.g0.map(|x| x.0)),
            ("b0_s", s.b0.map(|x| x.0)),
        ] {
            if let Some(v) = v {
                c.finite(K::Shunt, s.id, field, v);
            }
        }
    }

    regulators(&mut c, model);

    if !model.measurements.is_empty() {
        let mut ends: HashMap<Id, (K, Id, Id)> = HashMap::new();
        for l in &model.lines {
            ends.entry(l.id).or_insert((K::Line, l.from, l.to));
        }
        for l in &model.links {
            ends.entry(l.id).or_insert((K::Link, l.from, l.to));
        }
        for t in &model.transformers {
            ends.entry(t.id).or_insert((K::Transformer, t.from, t.to));
        }
        for s in &model.sources {
            ends.entry(s.id).or_insert((K::Source, s.node, s.node));
        }
        for (kind, list) in [(K::Load, &model.loads), (K::Generator, &model.generators)] {
            for l in list {
                ends.entry(l.id).or_insert((kind, l.node, l.node));
            }
        }
        for s in &model.shunts {
            ends.entry(s.id).or_insert((K::Shunt, s.node, s.node));
        }
        for m in &model.measurements {
            measurement(&mut c, &nodes, &ends, m);
        }
    }
    c.problems
}

/// Most positions a regulated tap changer may have: the search runs a power flow per step,
/// so the range bounds its work (Power Grid Model stores positions in 8 bits).
pub(crate) const MAX_TAPS: i64 = 255;

/// Regulators: a known transformer with a tap, at most one each, finite positive set point
/// and band, non-negative compensation, a bounded range whose every position is valid.
fn regulators(c: &mut Check, model: &Model) {
    let k = K::Regulator;
    let transformers: HashMap<Id, &crate::model::Transformer> =
        model.transformers.iter().map(|t| (t.id, t)).collect();
    let mut regulated: HashSet<Id> = HashSet::new();
    for r in &model.regulators {
        c.positive(k, r.id, "u_set_v", r.u_set.0);
        c.positive(k, r.id, "u_band_v", r.u_band.0);
        c.non_negative(k, r.id, "r_ohm", r.r.0);
        c.non_negative(k, r.id, "x_ohm", r.x.0);
        for (field, value) in [("delay_s", r.delay_s), ("step_delay_s", r.step_delay_s)] {
            if c.finite(k, r.id, field, value) && value < 1.0 {
                c.push(
                    k,
                    Some(r.id),
                    Some(field),
                    "out_of_range",
                    format!("{value} s is less than one second"),
                    "give the regulator's delay in seconds, at least 1",
                );
            }
        }
        let Some(t) = transformers.get(&r.transformer) else {
            c.push(
                k,
                Some(r.id),
                Some("transformer"),
                "unknown_transformer",
                format!("transformer {} does not exist", r.transformer),
                "refer to the id of a transformer in the grid",
            );
            continue;
        };
        if !regulated.insert(r.transformer) {
            c.push(
                k,
                Some(r.id),
                Some("transformer"),
                "already_regulated",
                format!("transformer {} has another regulator", r.transformer),
                "give each transformer at most one regulator",
            );
        }
        let Some(tap) = t.tap else {
            c.push(
                k,
                Some(r.id),
                Some("transformer"),
                "no_tap",
                format!("transformer {} has no tap changer", r.transformer),
                "give the transformer a tap (side, pos, min, max, size_v)",
            );
            continue;
        };
        if tap.angle_deg != 0.0 {
            c.push(
                k,
                Some(r.id),
                Some("transformer"),
                "tap_angle",
                format!("the tap of transformer {} adds voltage at {}°", r.transformer, tap.angle_deg),
                "regulate a tap with angle_deg 0, or choose the position yourself",
            );
            continue;
        }
        let range = (i64::from(tap.max) - i64::from(tap.min)).abs() + 1;
        if range > MAX_TAPS {
            c.push(
                k,
                Some(r.id),
                Some("transformer"),
                "too_many_taps",
                format!("transformer {} has {range} tap positions, more than {MAX_TAPS}", r.transformer),
                "give the tap changer's real range",
            );
            continue;
        }
        let side_u = match tap.side {
            crate::model::Side::From => t.u1.0,
            crate::model::Side::To => t.u2.0,
        };
        if [tap.min, tap.max].iter().any(|&p| side_u + tap.shift_at(p) <= 0.0) {
            c.push(
                k,
                Some(r.id),
                Some("transformer"),
                "out_of_range",
                format!(
                    "a position of transformer {} gives a winding voltage that is not positive",
                    r.transformer
                ),
                "check the tap's size_v (volts per step) and range",
            );
        }
    }
}

/// A measurement: what it refers to exists and can be measured that way, and its values are
/// finite with a positive standard deviation.
fn measurement(c: &mut Check, nodes: &HashMap<Id, &Node>, ends: &HashMap<Id, (K, Id, Id)>, m: &Measurement) {
    let k = K::Measurement;
    let id = m.id();
    let terminal_on = |c: &mut Check, node: Option<&Node>, t: Option<Terminal>, neutral: bool| {
        let (Some(node), Some(t)) = (node, t) else { return };
        if !node.terminals.contains(&t) || (t == Terminal::N && !neutral) {
            c.push(
                k,
                Some(id),
                Some("terminal"),
                "unknown_terminal",
                format!("node {} has no {} terminal to measure", node.id, t),
                if neutral { "give a terminal of the node" } else { "give a phase of the node: a, b or c" },
            );
        }
    };
    match *m {
        Measurement::Voltage { node, terminal, connection, u, sigma, angle_rad, .. } => {
            let found = c.node(nodes, k, id, "node", node);
            terminal_on(c, found, terminal, false);
            if let (Connection::Delta, Some(n)) = (connection, found) {
                let missing = Terminal::PHASES.into_iter().find(|&t| {
                    let wanted = terminal.is_none_or(|from| from.next_phase() == Some(t));
                    wanted && !n.terminals.contains(&t)
                });
                if let Some(t) = missing {
                    c.push(
                        k,
                        Some(id),
                        Some("connection"),
                        "unknown_terminal",
                        format!("node {} has no phase {t} for this line-to-line voltage", n.id),
                        "measure between two phases of the node: terminal a is a-b, b is b-c, c is c-a",
                    );
                }
            }
            c.non_negative(k, id, "u_v", u.0);
            c.positive(k, id, "sigma_v", sigma.0);
            if let Some(a) = angle_rad {
                c.finite(k, id, "angle_rad", a);
            }
        }
        Measurement::Power { element, side, terminal, p, q, sigma_p, sigma_q, .. } => {
            let allowed = [K::Load, K::Generator, K::Source, K::Shunt, K::Line, K::Transformer];
            if let Some(node) = target(c, id, ends, element, side, &allowed) {
                terminal_on(c, nodes.get(&node).copied(), terminal, false);
            }
            c.finite(k, id, "p_w", p.0);
            if let Some(q) = q {
                c.finite(k, id, "q_var", q.0);
            }
            c.positive(k, id, "sigma_w", sigma_p.0);
            if let Some(s) = sigma_q {
                c.positive(k, id, "sigma_var", s.0);
            }
        }
        Measurement::Current { element, side, terminal, i, sigma, .. } => {
            let allowed = [K::Load, K::Generator, K::Line, K::Transformer];
            if let Some(node) = target(c, id, ends, element, side, &allowed) {
                terminal_on(c, nodes.get(&node).copied(), terminal, true);
            }
            c.non_negative(k, id, "i_a", i.0);
            c.positive(k, id, "sigma_a", sigma.0);
        }
    }
}

/// The node a measurement on `element` (at `side` of a branch) sits at, after checking that
/// the element exists, is of an allowed kind, and has a side exactly when it is a branch.
fn target(
    c: &mut Check,
    id: Id,
    ends: &HashMap<Id, (K, Id, Id)>,
    element: Id,
    side: Option<Side>,
    allowed: &[K],
) -> Option<Id> {
    let k = K::Measurement;
    let Some(&(kind, from, to)) = ends.get(&element) else {
        c.push(
            k,
            Some(id),
            Some("element"),
            "unknown_element",
            format!("element {element} does not exist"),
            "refer to the id of an element in the grid",
        );
        return None;
    };
    if !allowed.contains(&kind) {
        let names: Vec<&str> = allowed.iter().map(|x| x.as_str()).collect();
        c.push(
            k,
            Some(id),
            Some("element"),
            "not_measurable",
            format!("element {element} is a {kind}, which this measurement cannot refer to"),
            format!("measure a {}", names.join(", ")),
        );
        return None;
    }
    let branch = matches!(kind, K::Line | K::Transformer);
    match (branch, side) {
        (true, None) => {
            c.push(
                k,
                Some(id),
                Some("side"),
                "missing_side",
                format!("{kind} {element} is a branch, so the side must be given"),
                "give side: from or to",
            );
            None
        }
        (false, Some(_)) => {
            c.push(
                k,
                Some(id),
                Some("side"),
                "unused",
                format!("{kind} {element} is not a branch and has no sides"),
                "remove side",
            );
            None
        }
        (_, Some(Side::To)) => Some(to),
        _ => Some(from),
    }
}

/// Measurement ids for the uniqueness check: a phase-resolved sensor repeats its id once
/// per phase (same kind and target, distinct terminals) and counts once; any other repeat is
/// listed again and so reported.
/// What a measurement measures: kind, node or element, side.
type Target = (u8, Id, Option<Side>);

fn sensors(model: &Model) -> Vec<(K, Id)> {
    let target = |m: &Measurement| match *m {
        Measurement::Voltage { node, .. } => (0, node, None),
        Measurement::Power { element, side, .. } => (1, element, side),
        Measurement::Current { element, side, .. } => (2, element, side),
    };
    let mut first: HashMap<Id, (Target, Vec<Option<Terminal>>)> = HashMap::new();
    let mut out = Vec::with_capacity(model.measurements.len());
    for m in &model.measurements {
        let t = m.terminal_of();
        match first.get_mut(&m.id()) {
            None => {
                first.insert(m.id(), (target(m), vec![t]));
                out.push((K::Measurement, m.id()));
            }
            Some((tg, seen)) => {
                if *tg == target(m) && t.is_some() && seen.iter().all(|s| s.is_some() && *s != t) {
                    seen.push(t);
                } else {
                    out.push((K::Measurement, m.id()));
                }
            }
        }
    }
    out
}

/// How far apart the rated voltages at the ends of a line may be, relative to the larger.
const LINE_CLASS: f64 = 0.1;

fn same_voltage(a: &Node, b: &Node) -> bool {
    (a.u_rated.0 - b.u_rated.0).abs() <= 1e-9 * a.u_rated.0.abs().max(b.u_rated.0.abs())
}

/// The problems of a line's rating and sequence parameters.
pub(crate) fn line_parameters(l: &Line) -> Vec<Problem> {
    let (mut c, k) = (Check { problems: Vec::new() }, K::Line);
    if let Some(i) = l.i_rated {
        c.positive(k, l.id, "i_rated_a", i.0);
    }
    if let Some(s) = &l.sequence {
        for (field, v) in [("sequence.r1_ohm", s.r1.0), ("sequence.c1_f", s.c1.0), ("sequence.c0_f", s.c0.0)]
        {
            c.non_negative(k, l.id, field, v);
        }
        for (field, v) in [("sequence.x1_ohm", s.x1.0), ("sequence.tan1", s.tan1), ("sequence.tan0", s.tan0)]
        {
            c.finite(k, l.id, field, v);
        }
        if s.r1.0 == 0.0 && s.x1.0 == 0.0 {
            c.push(
                k,
                Some(l.id),
                Some("sequence.r1_ohm"),
                "zero_impedance",
                "r1 and x1 are both zero",
                "give the line impedance, or use a link for a zero-impedance connection",
            );
        }
        if let Some(neutral) = s.neutral {
            line_neutral(&mut c, l, s, neutral);
        }
        match (s.r0, s.x0) {
            (Some(r0), Some(x0)) => {
                c.non_negative(k, l.id, "sequence.r0_ohm", r0.0);
                c.finite(k, l.id, "sequence.x0_ohm", x0.0);
                if r0.0 == 0.0 && x0.0 == 0.0 {
                    c.push(
                        k,
                        Some(l.id),
                        Some("sequence.r0_ohm"),
                        "zero_impedance",
                        "r0 and x0 are both zero",
                        "give the zero-sequence impedance",
                    );
                }
            }
            (None, None) => {}
            _ => c.push(
                k,
                Some(l.id),
                Some("sequence.r0_ohm"),
                "incomplete",
                "only one of r0_ohm and x0_ohm is given",
                "give both zero-sequence values or neither",
            ),
        }
    }
    c.problems
}

/// The problems of a line with a neutral: what its derivation needs, and no zero sequence.
fn line_neutral(c: &mut Check, l: &Line, s: &SequenceParameters, neutral: Neutral) {
    let k = K::Line;
    c.positive(k, l.id, "sequence.neutral.ratio", neutral.ratio);
    c.positive(k, l.id, "sequence.neutral.earth_resistivity_ohm_m", neutral.earth_resistivity_ohm_m);
    if s.r1.0.is_nan() || s.r1.0 <= 0.0 {
        c.push(
            k,
            Some(l.id),
            Some("sequence.r1_ohm"),
            "out_of_range",
            "a line with a neutral needs a positive r1_ohm (its conductor size follows from it)",
            "give the positive-sequence resistance",
        );
    }
    match l.length {
        Some(m) if m.0 > 0.0 && m.0.is_finite() => {}
        _ => c.push(
            k,
            Some(l.id),
            Some("length_m"),
            "missing_length",
            "a line with a neutral needs its length (its matrix is derived per metre)",
            "give length_m",
        ),
    }
    if s.r0.is_some() || s.x0.is_some() || s.c0.0 != 0.0 || s.tan0 != 0.0 {
        c.push(
            k,
            Some(l.id),
            Some("sequence.r0_ohm"),
            "zero_sequence_with_neutral",
            "a line with a neutral has no zero-sequence values: the neutral and the earth are the return",
            "remove r0_ohm, x0_ohm, c0_f and tan0, or the neutral",
        );
    }
}

fn line(c: &mut Check, nodes: &HashMap<Id, &Node>, l: &Line) {
    let k = K::Line;
    let a = c.node(nodes, k, l.id, "from", l.from);
    let b = c.node(nodes, k, l.id, "to", l.to);
    if l.from == l.to {
        c.push(
            k,
            Some(l.id),
            Some("to"),
            "same_node",
            "both sides connect to the same node",
            "connect two different nodes",
        );
    }
    // Within one voltage class (IEC 60038 lists 220 and 225 kV, 380 and 400 kV) a line joins
    // nodes continuous in volts; further apart a transformer is missing.
    if let (Some(a), Some(b)) = (a, b)
        && (a.u_rated.0 - b.u_rated.0).abs() > LINE_CLASS * a.u_rated.0.max(b.u_rated.0)
    {
        c.push(
            k,
            Some(l.id),
            None,
            "voltage_mismatch",
            format!(
                "nodes {} and {} have rated voltages {} V and {} V, more than 10 % apart",
                a.id, b.id, a.u_rated.0, b.u_rated.0
            ),
            "lines connect nodes of one voltage class; use a transformer between voltage levels",
        );
    }
    if let Some(length) = l.length {
        c.non_negative(k, l.id, "length_m", length.0);
    }
    c.problems.extend(line_parameters(l));
    match (&l.sequence, &l.matrix) {
        (Some(seq), None) => {
            for node in [a, b].into_iter().flatten() {
                if seq.neutral.is_some() && !node.has_neutral() {
                    c.push(
                        k,
                        Some(l.id),
                        Some("sequence.neutral"),
                        "neutral_terminal",
                        format!("node {} has no neutral terminal for the line's neutral", node.id),
                        "give the node terminal n, or remove the line's neutral",
                    );
                }
                if !has_phases(node) {
                    c.push(
                        k,
                        Some(l.id),
                        Some("sequence"),
                        "missing_phase",
                        format!("node {} lacks a phase terminal", node.id),
                        "sequence lines connect phases a, b, c; use matrix parameters for fewer conductors",
                    );
                }
            }
        }
        (None, Some(m)) => {
            let n = m.conductors.len();
            let unique: HashSet<_> = m.conductors.iter().collect();
            if n == 0 || n > 4 || unique.len() != n {
                c.push(
                    k,
                    Some(l.id),
                    Some("matrix.conductors"),
                    "bad_conductors",
                    "conductors must be 1 to 4 distinct terminals",
                    "list the conductors in matrix order, e.g. [\"a\", \"b\", \"c\", \"n\"]",
                );
            }
            for node in [a, b].into_iter().flatten() {
                if let Some(t) = m.conductors.iter().find(|t| !node.terminals.contains(t)) {
                    c.push(
                        k,
                        Some(l.id),
                        Some("matrix.conductors"),
                        "unknown_terminal",
                        format!("node {} has no terminal {t}", node.id),
                        "give the node that terminal or drop the conductor",
                    );
                }
            }
            let square = |mat: &Vec<Vec<f64>>| mat.len() == n && mat.iter().all(|r| r.len() == n);
            let symmetric = |mat: &Vec<Vec<f64>>| {
                (0..n).all(|i| {
                    (0..n).all(|j| {
                        let x = mat.get(i).and_then(|r| r.get(j)).copied().unwrap_or(0.0);
                        let y = mat.get(j).and_then(|r| r.get(i)).copied().unwrap_or(0.0);
                        (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1e-300)
                    })
                })
            };
            let mut mats = vec![("matrix.r_ohm", &m.r_ohm), ("matrix.x_ohm", &m.x_ohm)];
            if let Some(cf) = &m.c_f {
                mats.push(("matrix.c_f", cf));
            }
            for (field, mat) in mats {
                if !square(mat) {
                    c.push(
                        k,
                        Some(l.id),
                        Some(field),
                        "not_square",
                        format!("the matrix is not {n} × {n}"),
                        "give one row and one column per conductor",
                    );
                } else if mat.iter().flatten().any(|v| !v.is_finite()) {
                    c.push(
                        k,
                        Some(l.id),
                        Some(field),
                        "not_finite",
                        "the matrix has a non-finite entry",
                        "give finite values",
                    );
                } else if !symmetric(mat) {
                    c.push(
                        k,
                        Some(l.id),
                        Some(field),
                        "not_symmetric",
                        "the matrix is not symmetric",
                        "give a symmetric matrix",
                    );
                }
            }
            if square(&m.r_ohm) && square(&m.x_ohm) {
                for i in 0..n {
                    let r = m.r_ohm.get(i).and_then(|row| row.get(i)).copied().unwrap_or(0.0);
                    let x = m.x_ohm.get(i).and_then(|row| row.get(i)).copied().unwrap_or(0.0);
                    let name = m.conductors.get(i).map_or_else(|| format!("{}", i + 1), ToString::to_string);
                    if r < 0.0 {
                        c.push(
                            k,
                            Some(l.id),
                            Some("matrix.r_ohm"),
                            "negative",
                            format!("conductor {name} has a negative self resistance {r} Ω"),
                            "give a non-negative self resistance per conductor",
                        );
                    } else if r == 0.0 && x == 0.0 {
                        c.push(
                            k,
                            Some(l.id),
                            Some("matrix.r_ohm"),
                            "zero_impedance",
                            format!("conductor {name} has no self impedance"),
                            "give a positive self impedance per conductor",
                        );
                    }
                }
            }
        }
        _ => c.push(
            k,
            Some(l.id),
            None,
            "parameters",
            "a line needs exactly one of sequence and matrix",
            "give sequence parameters (r1_ohm, x1_ohm, …) or a matrix",
        ),
    }
}

fn appliance(c: &mut Check, nodes: &HashMap<Id, &Node>, kind: K, l: &Load) {
    let node = c.node(nodes, kind, l.id, "node", l.node);
    let phases: Vec<Terminal> = match (&l.phases, node) {
        (Some(p), _) => p.clone(),
        (None, Some(n)) => n.terminals.iter().copied().filter(|t| t.phase_index().is_some()).collect(),
        (None, None) => Terminal::PHASES.to_vec(),
    };
    let unique: HashSet<_> = phases.iter().collect();
    if phases.is_empty() || unique.len() != phases.len() || phases.contains(&Terminal::N) {
        c.push(
            kind,
            Some(l.id),
            Some("phases"),
            "bad_phases",
            "phases must be distinct phase terminals",
            "list some of a, b, c once each",
        );
    }
    if let Some(n) = node
        && let Some(t) = phases.iter().find(|t| !n.terminals.contains(t))
    {
        c.push(
            kind,
            Some(l.id),
            Some("phases"),
            "unknown_terminal",
            format!("node {} has no terminal {t}", n.id),
            "connect to phases the node has",
        );
    }
    let count = match l.connection {
        Connection::Wye => phases.len(),
        Connection::Delta => match phases.len() {
            2 => 1,
            3 => 3,
            _ => {
                c.push(
                    kind,
                    Some(l.id),
                    Some("connection"),
                    "bad_phases",
                    "a delta connection needs two or three phases",
                    "connect delta elements between two or three phases",
                );
                0
            }
        },
    };
    for (field, spec) in [("p_w", &l.p), ("q_var", &l.q)] {
        match spec {
            PowerSpec::Total(v) => {
                c.finite(kind, l.id, field, *v);
            }
            PowerSpec::PerPhase(values) => {
                if values.iter().any(|v| !v.is_finite()) {
                    c.push(
                        kind,
                        Some(l.id),
                        Some(field),
                        "not_finite",
                        "a value is not finite",
                        "give finite values",
                    );
                }
                if count > 0 && values.len() != count {
                    c.push(kind, Some(l.id), Some(field), "wrong_length", format!("{} for {}", plural(values.len(), "value"), plural(count, "phase connection")), "give one value per phase (wye) or per phase pair ab, bc, ca (delta), or a single total");
                }
            }
        }
    }
    control(c, kind, l);
    if let Some(Control::Voltage { node: Some(held), .. }) = l.control
        && let Some(n) = c.node(nodes, kind, l.id, "control", held)
        && !phases.iter().all(|t| n.terminals.contains(t))
    {
        c.push(
            kind,
            Some(l.id),
            Some("control"),
            "missing_terminal",
            format!("holds node {held}, which lacks a terminal it is connected to at its own node"),
            "hold a node with the generator's phases, or connect it to fewer phases",
        );
    }
    short_circuit(c, kind, l, &phases);
    storage(c, kind, l);
}

/// The storage data of a generator.
fn storage(c: &mut Check, kind: K, l: &Load) {
    let Some(s) = &l.storage else { return };
    let mut bad = |rule: &'static str, message: String, fix: &str| {
        c.push(kind, Some(l.id), Some("storage"), rule, message, fix);
    };
    if kind != K::Generator {
        bad(
            "storage_on_load",
            "only generators carry storage".to_string(),
            "move the element to generators (negative p_w charges it), or remove the storage",
        );
        return;
    }
    if l.model != crate::model::LoadModel::Power {
        bad(
            "storage_needs_constant_power",
            "a battery delivers the power it is asked for, not one that follows the voltage".to_string(),
            "remove `model`, or remove the storage",
        );
    }
    let mut field = |name: &str, value: f64, ok: bool, fix: &str| {
        if !(value.is_finite() && ok) {
            bad("out_of_range", format!("{name} {value} is out of range"), fix);
        }
    };
    field("energy_wh", s.energy_wh, s.energy_wh > 0.0, "give the usable energy in Wh");
    field("soc_min", s.soc_min, s.soc_min >= 0.0 && s.soc_min < s.soc_max, "give 0 ≤ soc_min < soc_max ≤ 1");
    field("soc_max", s.soc_max, s.soc_max <= 1.0, "give 0 ≤ soc_min < soc_max ≤ 1");
    field(
        "soc",
        s.soc,
        s.soc >= s.soc_min && s.soc <= s.soc_max,
        "give a state of charge from soc_min to soc_max",
    );
    for (name, value) in
        [("efficiency_charge", s.efficiency_charge), ("efficiency_discharge", s.efficiency_discharge)]
    {
        field(name, value, value > 0.0 && value <= 1.0, "give an efficiency in (0, 1], e.g. 0.95");
    }
    for (name, value) in [("charge_max_w", s.charge_max_w), ("discharge_max_w", s.discharge_max_w)] {
        if let Some(value) = value {
            field(name, value, value >= 0.0, "give the limit in W as zero or more, or leave it out");
        }
    }
}

/// The short-circuit data of a load or generator.
fn short_circuit(c: &mut Check, kind: K, l: &Load, phases: &[Terminal]) {
    let Some(model) = &l.short_circuit else { return };
    if l.sn.is_none() {
        c.push(
            kind,
            Some(l.id),
            Some("sn_va"),
            "missing",
            "short-circuit data is relative to the rated power, which is not given",
            "give sn_va",
        );
    }
    let mut field = |name: &'static str, value: f64, ok: bool, rule: &str| {
        if !(value.is_finite() && ok) {
            c.push(
                kind,
                Some(l.id),
                Some("short_circuit"),
                "out_of_range",
                format!("{name} {value} is out of range"),
                rule,
            );
        }
    };
    let machine = match *model {
        ShortCircuitModel::Converter { k } => {
            field("k", k, k > 0.0, "give the short-circuit current over the rated current, e.g. 1.1");
            None
        }
        ShortCircuitModel::Synchronous { xdss_pu, rx, cos_phi, u_rated } => {
            field(
                "xdss_pu",
                xdss_pu,
                xdss_pu > 0.0,
                "give the subtransient reactance in per unit, e.g. 0.15",
            );
            field("rx", rx, rx >= 0.0, "give R/X as zero or more");
            field(
                "cos_phi",
                cos_phi,
                cos_phi > 0.0 && cos_phi <= 1.0,
                "give the rated power factor in (0, 1]",
            );
            Some(u_rated)
        }
        ShortCircuitModel::Asynchronous { lrc_pu, rx, u_rated } => {
            field("lrc_pu", lrc_pu, lrc_pu >= 1.0, "give the locked-rotor over the rated current, e.g. 5");
            field("rx", rx, rx >= 0.0, "give R/X as zero or more, e.g. 0.42 for low-voltage motors");
            Some(u_rated)
        }
    };
    let Some(u_rated) = machine else { return };
    if let Some(u) = u_rated {
        field("u_rated_v", u.0, u.0 > 0.0, "give the machine's rated voltage in V, or leave it out");
    }
    if phases.len() != 3 {
        c.push(
            kind,
            Some(l.id),
            Some("phases"),
            "bad_phases",
            "a rotating machine's short-circuit data needs the three phases",
            "connect the machine to a, b and c, or remove its short-circuit data",
        );
    }
}

/// Most points a control characteristic may have.
pub(crate) const MAX_POINTS: usize = 64;

/// Energized generators that hold different voltages at the same connection point.
fn set_points(c: &mut Check, model: &Model) {
    type Point<'a> = (Id, Connection, Option<&'a [Terminal]>);
    let mut first: HashMap<Point<'_>, (Id, f64)> = HashMap::new();
    for l in model.generators.iter().filter(|l| l.status) {
        let Some(u) = l.held_voltage() else { continue };
        let (id, set) = *first.entry((l.node, l.connection, l.phases.as_deref())).or_insert((l.id, u));
        if set.total_cmp(&u).is_ne() && set.is_finite() && u.is_finite() {
            c.problems.push(conflict(l.id, u, id, set));
        }
    }
}

/// Two generators at one connection point with different set points.
/// Two generators that hold one node's voltage from different connection points: the node
/// would have two equations for one voltage.
pub(crate) fn shared_hold(id: Id, node: Id, other: Id) -> Problem {
    Problem::new(
        K::Generator,
        Some(id),
        Some("control"),
        "shared_hold",
        format!("holds node {node}, which generator {other} holds from another connection point"),
        "let one generator hold the node, or connect both at the same node and hold it from there",
    )
}

/// A generator that holds a node outside its own island.
pub(crate) fn held_elsewhere(id: Id, node: Id) -> Problem {
    Problem::new(
        K::Generator,
        Some(id),
        Some("control"),
        "held_elsewhere",
        format!("holds node {node}, which is not energized in its island"),
        "hold a node its own grid reaches, or turn the control off",
    )
}

/// Generators at one connection point that hold its voltage with different slopes.
pub(crate) fn conflicting_slopes(id: Id, other: Id) -> Problem {
    Problem::new(
        K::Generator,
        Some(id),
        Some("control"),
        "conflicting_slopes",
        format!("holds the voltage with another slope than generator {other} at the same connection"),
        "give generators at one node the same slope_v_per_var",
    )
}

pub(crate) fn conflict(id: Id, u: f64, other: Id, other_u: f64) -> Problem {
    Problem::new(
        K::Generator,
        Some(id),
        Some("control"),
        "conflicting_set_points",
        format!("holds {u} pu where generator {other} holds {other_u} pu"),
        "give generators at one node the same u_pu",
    )
}

/// A generator's control and rated power (EN 50549-1:2019, §4.7.2 and §4.7.3).
fn control(c: &mut Check, kind: K, l: &Load) {
    if let Some(sn) = l.sn
        && c.finite(kind, l.id, "sn_va", sn.0)
        && sn.0 <= 0.0
    {
        c.push(
            kind,
            Some(l.id),
            Some("sn_va"),
            "not_positive",
            format!("sn_va {} is not positive", sn.0),
            "give the inverter's rated apparent power in VA",
        );
    }
    let Some(control) = &l.control else { return };
    let mut bad = |rule: &'static str, message: String, fix: &str| {
        c.push(kind, Some(l.id), Some("control"), rule, message, fix);
    };
    if kind != K::Generator {
        bad(
            "control_on_load",
            "only generators carry a control".to_string(),
            "move the element to generators, or remove the control",
        );
        return;
    }
    if l.model != crate::model::LoadModel::Power {
        bad(
            "control_needs_constant_power",
            "a controlled generator sets its own power; a voltage-dependent model does not apply".to_string(),
            "remove `model`, or remove the control",
        );
    }
    let sets_q = !matches!(control, Control::PU { .. });
    if sets_q && l.q.total() != 0.0 {
        bad(
            "q_with_control",
            "the control sets the reactive power, so q_var is not used".to_string(),
            "remove q_var",
        );
    }
    let needs_rating = !matches!(control, Control::CosPhi { .. } | Control::Voltage { .. });
    if needs_rating && l.sn.is_none() {
        bad(
            "missing_rating",
            "this control is relative to the rated power, which is not given".to_string(),
            "give sn_va, the inverter's rated apparent power",
        );
    }
    let cos_ok = |x: f64| x > 0.0 && x <= 1.0;
    match control {
        Control::CosPhi { cos_phi, .. } => {
            if !cos_phi.is_finite() {
                bad(
                    "not_finite",
                    format!("cos_phi {cos_phi} is not finite"),
                    "give a power factor in (0, 1]",
                );
            } else if !cos_ok(*cos_phi) {
                bad(
                    "out_of_range",
                    format!("cos_phi {cos_phi} is outside (0, 1]"),
                    "give a power factor in (0, 1], e.g. 0.95",
                );
            }
        }
        Control::CosPhiP { points: Some(points), .. } => {
            if check_points(&mut bad, points, "P/sn") && points.iter().any(|p| !cos_ok(p[1])) {
                bad("out_of_range", "a cos φ is outside (0, 1]".to_string(), "give power factors in (0, 1]");
            }
        }
        Control::CosPhiP { points: None, .. } => {}
        Control::Vde4105Qu { q_max_var, .. } => {
            if !q_max_var.is_finite() {
                bad(
                    "not_finite",
                    "q_max_var is not finite".to_string(),
                    "give a finite reactive limit in var",
                );
            } else if *q_max_var <= 0.0 || l.sn.is_some_and(|sn| *q_max_var > sn.0) {
                bad(
                    "out_of_range",
                    format!("q_max_var {q_max_var} is outside (0, sn_va]"),
                    "give a positive reactive limit at most sn_va",
                );
            }
        }
        Control::QU { points, .. } => {
            if check_points(&mut bad, points, "U") {
                if points.first().is_some_and(|p| p[0] <= 0.0) {
                    bad(
                        "out_of_range",
                        "a voltage is not positive".to_string(),
                        "give voltages in pu, e.g. 0.93 … 1.07",
                    );
                }
                if points.iter().any(|p| p[1].abs() > 1.0) {
                    bad(
                        "out_of_range",
                        "a Q/sn is outside −1 … 1".to_string(),
                        "give Q relative to sn_va, e.g. 0.3 for 1200 var on 4000 VA",
                    );
                }
            }
        }
        Control::Voltage { u_pu, q_min_var, q_max_var, slope_v_per_var, .. } => {
            if !(u_pu.is_finite() && *u_pu > 0.0) {
                bad(
                    "not_positive",
                    format!("u_pu {u_pu} is not a positive number"),
                    "give the set point in per unit, e.g. 1.0",
                );
            }
            if slope_v_per_var.is_some_and(|s| !(s.is_finite() && s >= 0.0)) {
                bad(
                    "out_of_range",
                    "slope_v_per_var is not a finite non-negative number".to_string(),
                    "give the voltage drop per var produced, e.g. 1.6e-5 for 0.016 kV/Mvar",
                );
            }
            if q_min_var.iter().chain(q_max_var).any(|q| !q.is_finite()) {
                bad(
                    "not_finite",
                    "a reactive limit is not finite".to_string(),
                    "give limits in var; leave one out for no limit",
                );
            } else if matches!((q_min_var, q_max_var), (Some(lo), Some(hi)) if lo > hi) {
                bad(
                    "out_of_range",
                    "q_min_var is above q_max_var".to_string(),
                    "swap the limits: absorbing is negative, producing positive",
                );
            }
        }
        Control::PU { start_pu, end_pu } => {
            if !(start_pu.is_finite() && end_pu.is_finite()) {
                bad("not_finite", "start_pu or end_pu is not finite".to_string(), "give voltages in pu");
            } else if !(*start_pu > 0.0 && start_pu < end_pu) {
                bad(
                    "out_of_range",
                    format!("start_pu {start_pu} and end_pu {end_pu} are not 0 < start < end"),
                    "give a start below the end, e.g. 1.06 and 1.10",
                );
            }
        }
    }
}

/// Points of a characteristic: 2 to [`MAX_POINTS`], finite, x strictly increasing. Reports
/// what is wrong and returns whether the points are usable.
fn check_points(bad: &mut impl FnMut(&'static str, String, &str), points: &[[f64; 2]], x: &str) -> bool {
    if points.len() < 2 {
        bad(
            "bad_points",
            format!("{} given, at least 2 needed", plural(points.len(), "point")),
            "give the characteristic as at least two [x, y] points",
        );
        return false;
    }
    if points.len() > MAX_POINTS {
        bad(
            "too_many_points",
            format!("{} points, at most {MAX_POINTS}", points.len()),
            "simplify the characteristic",
        );
        return false;
    }
    if points.iter().flatten().any(|v| !v.is_finite()) {
        bad("not_finite", "a point is not finite".to_string(), "give finite values");
        return false;
    }
    if points.iter().zip(points.iter().skip(1)).any(|(a, b)| a[0] >= b[0]) {
        bad(
            "bad_points",
            format!("{x} does not increase strictly from point to point"),
            "order the points by increasing x, each x once",
        );
        return false;
    }
    true
}

/// `n thing` or `n things`.
pub(crate) fn plural(n: usize, thing: &str) -> String {
    if n == 1 { format!("1 {thing}") } else { format!("{n} {thing}s") }
}
