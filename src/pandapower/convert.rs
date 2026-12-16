//! The tables of a network as a [`Model`]: everything except transformers, which are in
//! [`super::transformers`].

use super::{Network, Options, Purpose, STRIDE, TABLES, Table};
use crate::FaultCase;
use crate::error::{Error, ImportProblem};
use crate::import::{Assumption, Imported, Name, with_name};
use crate::model::{
    Connection, Control, Id, Line, Link, Load, LoadModel, Model, Node, PowerSpec, Regulator,
    SequenceParameters, ShortCircuitModel, Shunt, Side, Source, Storage, Terminal,
};
use crate::units::{Amperes, Farads, Meters, Ohms, Siemens, Vars, VoltAmperes, Volts, Watts};
use core::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Tables whose rows in service cannot be represented.
const UNSUPPORTED: &[&str] = &[
    "asymmetric_sgen",
    "svc",
    "tcsc",
    "ssc",
    "vsc",
    "shunt_dc",
    "line_dc",
    "load_dc",
    "source_dc",
    "b2b_vsc",
];
/// Those that cannot in a short circuit either.
const UNSUPPORTED_SC: &[&str] = &["ward", "xward", "dcline"];
/// Short-circuit power of a source that holds its voltage: stiff and well conditioned.
const STIFF_SK_VA: f64 = 1e13;

/// The id of row `i` of a table in [`TABLES`].
pub(super) fn id(table: &str, i: i64) -> Id {
    TABLES.iter().zip(0..).find(|(name, _)| **name == table).map_or(0, |(_, k)| k * STRIDE) + i
}

/// A column of numbers, the default where the table lacks the column.
#[derive(Clone, Copy)]
pub(super) struct Numbers<'a> {
    values: Option<&'a [f64]>,
    default: f64,
}

impl Numbers<'_> {
    pub(super) fn at(self, k: usize) -> f64 {
        self.values.map_or(self.default, |v| v.get(k).copied().unwrap_or(f64::NAN))
    }

    /// The value, or `other` for a blank one.
    pub(super) fn or(self, k: usize, other: f64) -> f64 {
        let v = self.at(k);
        if v.is_finite() { v } else { other }
    }

    /// As a flag: blank is false.
    pub(super) fn on(self, k: usize) -> bool {
        let v = self.at(k);
        v != 0.0 && !v.is_nan()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Texts<'a>(Option<&'a [Option<String>]>);

impl<'a> Texts<'a> {
    /// The trimmed text; `None` for a blank one, for which pandapower also writes `nan`.
    pub(super) fn at(self, k: usize) -> Option<&'a str> {
        let text = self.0?.get(k)?.as_deref()?.trim();
        (!matches!(text, "" | "nan" | "NaN" | "None")).then_some(text)
    }
}

/// A table that has rows.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    name: &'static str,
    table: &'a Table,
    odd: &'a Odd,
}

/// The table and column of every column read that holds text in place of a number.
type Odd = RefCell<BTreeSet<(&'static str, &'static str)>>;

impl<'a> Rows<'a> {
    pub(super) fn has(self, column: &str) -> bool {
        self.table.numbers.contains_key(column) || self.table.texts.contains_key(column)
    }

    pub(super) fn numbers(self, column: &str, default: f64) -> Numbers<'a> {
        debug_assert!(super::NUMBERS.contains(&column), "{column} is not in NUMBERS");
        if self.table.odd.contains_key(column) {
            let column = super::NUMBERS.iter().find(|n| **n == column);
            self.odd.borrow_mut().extend(column.map(|column| (self.name, *column)));
        }
        Numbers { values: self.table.numbers.get(column).map(Vec::as_slice), default }
    }

    pub(super) fn flags(self, column: &str, missing: bool) -> Numbers<'a> {
        self.numbers(column, f64::from(u8::from(missing)))
    }

    pub(super) fn texts(self, column: &str) -> Texts<'a> {
        debug_assert!(super::TEXTS.contains(&column), "{column} is not in TEXTS");
        Texts(self.table.texts.get(column).map(Vec::as_slice))
    }

    pub(super) fn len(self) -> usize {
        self.table.index.len()
    }

    /// Each row and its index where that is an integer below [`STRIDE`].
    pub(super) fn indices(self) -> impl Iterator<Item = (usize, Option<i64>)> + 'a {
        self.table.index.iter().map(|&x| index(x)).enumerate()
    }
}

fn index(x: f64) -> Option<i64> {
    (x.fract() == 0.0 && x >= 0.0 && x < STRIDE as f64).then_some(x as i64)
}

/// The conditions of a short-circuit calculation.
#[derive(Clone, Copy)]
pub(super) struct Fault {
    case: FaultCase,
    tolerance: u8,
}

impl Fault {
    /// The correction factor of a network transformer of per-unit reactance `x` for maximum
    /// currents, 1 for minimum ones (IEC 60909-0:2016, 6.3.3).
    pub(super) fn k_t(self, u_low_kv: f64, x: f64) -> f64 {
        if self.case == FaultCase::Min {
            return 1.0;
        }
        let c_max = if self.tolerance == 6 && u_low_kv <= 1.0 { 1.05 } else { 1.10 };
        0.95 * c_max / (1.0 + 0.6 * x)
    }
}

/// A row that holds a bus voltage.
struct Plant {
    table: &'static str,
    /// Its name in [`TABLES`].
    key: &'static str,
    row: i64,
    bus: i64,
    p_w: f64,
    vm_pu: f64,
    on: bool,
    limits_mvar: (f64, f64),
}

/// A machine or converter that feeds faults.
struct Unit {
    id: Id,
    bus: i64,
    sn_va: f64,
    model: ShortCircuitModel,
}

/// A value of the file in a message: `is blank`, or `is 0, not positive`.
pub(super) fn given(value: f64) -> String {
    if value.is_finite() { format!("is {value}, not positive") } else { "is blank".into() }
}

/// A value of the file the model cannot hold in a message: `is blank` or `is 0.3`.
pub(super) fn stated(value: f64) -> String {
    if value.is_finite() { format!("is {value}") } else { "is blank".into() }
}

/// Rated voltage in kV and service of a bus.
#[derive(Clone, Copy)]
struct Bus {
    vn_kv: f64,
    on: bool,
}

pub(super) struct Converter<'a> {
    net: &'a Network,
    odd: &'a Odd,
    options: Options,
    pub(super) fault: Option<Fault>,
    pub(super) model: Model,
    problems: Vec<ImportProblem>,
    assumptions: Vec<Assumption>,
    buses: HashMap<i64, Bus>,
    /// Ends of branches that a switch opens: table, index, bus.
    open: HashSet<(&'static str, i64, i64)>,
}

pub(super) fn convert(net: &Network, options: Options) -> Result<Imported, Error> {
    let fault = match options.purpose {
        Purpose::ShortCircuit { case, lv_tolerance_percent: tolerance } => Some(Fault { case, tolerance }),
        _ => None,
    };
    let frequency_hz = if net.frequency_hz == 0.0 { 50.0 } else { net.frequency_hz };
    let odd = Odd::default();
    let mut c = Converter {
        net,
        odd: &odd,
        options,
        fault,
        model: Model { frequency_hz, ..Model::default() },
        problems: Vec::new(),
        assumptions: Vec::new(),
        buses: HashMap::new(),
        open: HashSet::new(),
    };
    c.unsupported();
    c.buses();
    c.switches();
    c.lines();
    c.trafos();
    c.trafo3ws();
    c.impedances();
    c.ext_grids();
    if fault.is_some() {
        c.model.shunts.clear();
        for u in c.units() {
            let mut g = Load::new(u.id, u.bus, Watts(0.0), Vars(0.0));
            g.status = c.live(u.bus as f64);
            c.model.generators.push(g.feeding_faults(VoltAmperes(u.sn_va), u.model));
        }
    } else {
        c.appliances();
    }
    c.odd_texts();
    let names = c.names();
    // Built only for messages: most imports have none to name.
    let named: HashMap<(&str, i64), &str> = if c.problems.is_empty() && c.assumptions.is_empty() {
        HashMap::new()
    } else {
        names.iter().map(|n| ((n.table, n.index), n.name.as_str())).collect()
    };
    let name = |table: &str, index: Option<i64>, message: &mut String| {
        if let Some(name) = index.and_then(|i| named.get(&(table, i))) {
            *message = with_name(message, table, index.unwrap_or_default(), name);
        }
    };
    if !c.problems.is_empty() {
        for p in &mut c.problems {
            name(p.table, p.index, &mut p.message);
        }
        return Err(Error::Import { format: super::FORMAT, problems: c.problems });
    }
    for a in &mut c.assumptions {
        name(a.table, a.index, &mut a.message);
    }
    Ok(Imported { model: c.model, assumptions: c.assumptions, names }.keep_names())
}

impl<'a> Converter<'a> {
    /// The named rows of the tables with ids, each by its table's own id, the name as written.
    fn names(&self) -> Vec<Name> {
        let mut names = Vec::new();
        for &table in &TABLES {
            let Some(rows) = self.rows(table) else { continue };
            let texts = rows.table.texts.get("name").map_or(&[][..], Vec::as_slice);
            for ((_, i), name) in rows.indices().zip(texts) {
                let blank = |n: &str| matches!(n.trim(), "" | "nan" | "NaN" | "None");
                if let (Some(i), Some(name)) = (i, name.as_deref().filter(|n| !blank(n))) {
                    names.push(Name { table, index: i, name: name.to_owned(), id: id(table, i) });
                }
            }
        }
        names
    }

    /// A stiff source holds its bus voltage, as pandapower's external grids do.
    fn ideal(&self) -> bool {
        matches!(self.options.purpose, Purpose::PowerFlow { .. })
    }

    pub(super) fn losses(&self) -> super::WindingSide {
        match self.options.purpose {
            Purpose::PowerFlow { losses, .. } => losses,
            _ => super::WindingSide::Hv,
        }
    }

    pub(super) fn rows(&self, name: &'static str) -> Option<Rows<'a>> {
        let table = self.net.tables.get(name)?;
        (!table.index.is_empty()).then_some(Rows { name, table, odd: self.odd })
    }

    /// A problem for each text in a column that was read as numbers, in place of those the
    /// missing number caused.
    fn odd_texts(&mut self) {
        for &(name, column) in self.odd.borrow().iter() {
            let Some(table) = self.net.tables.get(name) else { continue };
            for (row, text) in table.odd.get(column).into_iter().flatten() {
                let i = table.index.get(*row).copied().and_then(index);
                self.problems.retain(|p| (p.table, p.index, p.field) != (name, i, Some(column)));
                let which = i.map_or_else(|| format!("row {row} of {name}"), |i| format!("{name} {i}"));
                let message = format!("{which}: {column} is {text:?}");
                self.problem((name, i), column, "not_a_number", message, format!("give {column} a number"));
            }
        }
    }

    pub(super) fn problem(
        &mut self,
        (table, index): (&'static str, impl Into<Option<i64>>),
        field: impl Into<Option<&'static str>>,
        rule: &'static str,
        message: String,
        fix: impl Into<String>,
    ) {
        let (index, field, fix) = (index.into(), field.into(), fix.into());
        self.problems.push(ImportProblem { table, index, field, rule, message, fix });
    }

    /// A value filled in where the file leaves it open.
    pub(super) fn assume(
        &mut self,
        (table, index): (&'static str, i64),
        field: &'static str,
        rule: &'static str,
        value: String,
        message: String,
    ) {
        let (index, field) = (Some(index), Some(field));
        self.assumptions.push(Assumption { table, index, field, rule, value, message });
    }

    /// The rows with an index; a problem for the others.
    pub(super) fn indices(&mut self, rows: Rows<'a>) -> Vec<(usize, i64)> {
        let mut out = Vec::with_capacity(rows.len());
        for (k, i) in rows.indices() {
            match i {
                Some(i) => out.push((k, i)),
                None => self.problem(
                    (rows.name, None),
                    None,
                    "index_range",
                    format!("the index of row {k} of {} is not an integer in [0, 10^9)", rows.name),
                    "renumber the table with integers below 10^9",
                ),
            }
        }
        out
    }

    /// Whether all values are finite; a problem for each that is not.
    pub(super) fn finite(&mut self, table: &'static str, i: i64, values: &[(&'static str, f64)]) -> bool {
        for &(name, v) in values {
            if !v.is_finite() {
                self.problem(
                    (table, i),
                    name,
                    "not_finite",
                    format!("{table} {i}: {name} is not finite"),
                    format!("give {name} a finite value or take the element out of service"),
                );
            }
        }
        values.iter().all(|(_, v)| v.is_finite())
    }

    /// Convert a row, whose problems count only in service: a row out of service that cannot
    /// be represented is left out, not refused.
    pub(super) fn row<T>(&mut self, service: bool, f: impl FnOnce(&mut Self) -> Option<T>) -> Option<T> {
        let (before, assumed) = (self.problems.len(), self.assumptions.len());
        let out = f(self);
        let failed = self.problems.len() > before;
        if !service {
            self.problems.truncate(before);
            self.assumptions.truncate(assumed);
        }
        out.filter(|_| !failed)
    }

    /// Whether a bus is in service.
    pub(super) fn live(&self, bus: f64) -> bool {
        index(bus).and_then(|b| self.buses.get(&b)).is_some_and(|b| b.on)
    }

    /// The rated voltage of a bus in kV.
    pub(super) fn vn_kv(&self, bus: i64) -> Option<f64> {
        self.buses.get(&bus).map(|b| b.vn_kv)
    }

    /// Whether the end of a branch at a bus is closed: the branch and the bus in service, no
    /// switch open.
    pub(super) fn closed(&self, table: &'static str, i: i64, bus: i64, service: bool) -> bool {
        service && self.live(bus as f64) && !self.open.contains(&(table, i, bus))
    }

    /// The rated voltage of a bus in kV, or a problem.
    pub(super) fn known_bus(
        &mut self,
        table: &'static str,
        i: i64,
        field: &'static str,
        bus: i64,
    ) -> Option<f64> {
        let found = self.vn_kv(bus);
        if found.is_none() {
            self.problem(
                (table, i),
                field,
                "unknown_bus",
                format!("{table} {i}: {field} {bus} is not in the bus table"),
                "connect it to an existing bus",
            );
        }
        found
    }

    fn unsupported(&mut self) {
        let more = if self.fault.is_some() { UNSUPPORTED_SC } else { &[] };
        for &name in UNSUPPORTED.iter().chain(more) {
            let Some(rows) = self.rows(name) else { continue };
            let service = rows.flags("in_service", true);
            for (k, i) in rows.indices().filter(|(k, _)| service.on(*k)) {
                let which = i.map_or_else(|| format!("row {k} of {name}"), |i| format!("{name} {i}"));
                self.problem(
                    (name, i),
                    None,
                    "unsupported_element",
                    format!("{which} cannot be represented in gridflow"),
                    "take it out of service or replace it by supported elements",
                );
            }
        }
    }

    fn buses(&mut self) {
        let Some(rows) = self.rows("bus") else {
            return self.problem(
                ("bus", None),
                None,
                "empty",
                "the network has no buses".into(),
                "add buses",
            );
        };
        let (vn, service) = (rows.numbers("vn_kv", f64::NAN), rows.flags("in_service", true));
        for (k, i) in self.indices(rows) {
            let vn_kv = vn.at(k);
            if self.finite("bus", i, &[("vn_kv", vn_kv)]) {
                self.buses.insert(i, Bus { vn_kv, on: service.on(k) });
                self.model.nodes.push(Node::new(i, Volts(vn_kv * 1e3)));
            }
        }
    }

    /// Switches at branches open an end, those between buses are links.
    fn switches(&mut self) {
        let Some(rows) = self.rows("switch") else { return };
        let (bus, element) = (rows.numbers("bus", f64::NAN), rows.numbers("element", f64::NAN));
        let (closed, z) = (rows.flags("closed", true), rows.numbers("z_ohm", 0.0));
        let kinds = rows.texts("et");
        for (k, i) in self.indices(rows) {
            if !self.finite("switch", i, &[("bus", bus.at(k)), ("element", element.at(k))]) {
                continue;
            }
            let (b, e, closed) = (bus.at(k) as i64, element.at(k) as i64, closed.on(k));
            let kind = if rows.has("et") { kinds.at(k).unwrap_or("blank") } else { "b" };
            let branch = match kind {
                "l" => "line",
                "t" => "trafo",
                "t3" => "trafo3w",
                "b" if closed && z.at(k).is_finite() && z.at(k) > 0.0 => {
                    self.problem(
                        ("switch", i),
                        "z_ohm",
                        "switch_impedance",
                        format!("switch {i} is a closed bus-bus switch with an impedance of {} ohm", z.at(k)),
                        "model the impedance as a line, or set z_ohm to 0",
                    );
                    continue;
                }
                "b" => {
                    let mut link = Link::new(id("switch", i), b, e);
                    link.from_status = closed && self.live(b as f64);
                    link.to_status = closed && self.live(e as f64);
                    self.model.links.push(link);
                    continue;
                }
                other => {
                    self.problem(
                        ("switch", i),
                        "et",
                        "unsupported_element",
                        format!("switch {i} at a '{other}' element"),
                        "only b, l, t and t3 switches are supported",
                    );
                    continue;
                }
            };
            if !closed {
                self.open.insert((branch, e, b));
            }
        }
    }

    fn lines(&mut self) {
        const NEEDED: [&str; 6] =
            ["from_bus", "to_bus", "length_km", "r_ohm_per_km", "x_ohm_per_km", "c_nf_per_km"];
        let Some(rows) = self.rows("line") else { return };
        let needed = NEEDED.map(|n| (n, rows.numbers(n, f64::NAN)));
        let zero = ["r0_ohm_per_km", "x0_ohm_per_km", "c0_nf_per_km"].map(|n| rows.numbers(n, f64::NAN));
        let (i_max, conductance) = (rows.numbers("max_i_ka", f64::NAN), rows.numbers("g_us_per_km", 0.0));
        let (derating, parallel) = (rows.numbers("df", 1.0), rows.numbers("parallel", 1.0));
        let end_temperature = rows.numbers("endtemp_degree", f64::NAN);
        let minimum = self.fault.is_some_and(|f| f.case == FaultCase::Min);
        let service = rows.flags("in_service", true);
        let omega = 2.0 * core::f64::consts::PI * self.model.frequency_hz;
        for (k, i) in self.indices(rows) {
            let values = needed.map(|(n, v)| (n, v.at(k)));
            let on = service.on(k);
            if !on && !values.iter().all(|(_, v)| v.is_finite()) {
                continue;
            }
            if !self.finite("line", i, &values) {
                continue;
            }
            let [from, to, length, r, x, c] = values.map(|(_, v)| v);
            let n = if parallel.or(k, 1.0) > 0.0 { parallel.or(k, 1.0) } else { 1.0 };
            let mut seq = SequenceParameters {
                r1: Ohms(r * length / n),
                x1: Ohms(x * length / n),
                c1: Farads(c * 1e-9 * length * n),
                ..SequenceParameters::default()
            };
            if minimum && on {
                let hot = end_temperature.at(k);
                if !self.finite("line", i, &[("endtemp_degree", hot)]) {
                    continue;
                }
                // R at the end temperature (IEC 60909-0:2016, 7.1).
                seq.r1.0 *= 1.0 + 0.004 * (hot - 20.0);
            }
            let g = if self.fault.is_some() { 0.0 } else { conductance.or(k, 0.0) };
            if g > 0.0 {
                if c <= 0.0 {
                    self.problem(
                        ("line", i),
                        "g_us_per_km",
                        "conductance",
                        format!("line {i} has a conductance but no capacitance"),
                        "give c_nf_per_km, or set g_us_per_km to 0",
                    );
                    continue;
                }
                seq.tan1 = g * 1e-6 / (omega * c * 1e-9);
            }
            let [r0, x0, c0] = zero.map(|v| v.at(k));
            if r0.is_finite() && x0.is_finite() && c0.is_finite() {
                seq.r0 = Some(Ohms(r0 * length / n));
                seq.x0 = Some(Ohms(x0 * length / n));
                seq.c0 = Farads(c0 * 1e-9 * length * n);
            }
            let (from, to) = (from as i64, to as i64);
            if !self.net.continuous_lines
                && let (Some(a), Some(b)) = (self.vn_kv(from), self.vn_kv(to))
                && a != b
            {
                // pandapower's per unit joins the two base voltages: an ideal ratio a/b.
                self.problem(
                    ("line", i),
                    None,
                    "voltage_mismatch",
                    format!(
                        "line {i} joins buses of {a} kV and {b} kV, which pandapower treats as an ideal ratio"
                    ),
                    "give both buses the same vn_kv, or model the ratio as a transformer",
                );
                continue;
            }
            let mut line = Line::with_sequence(id("line", i), from, to, seq);
            line.length = Some(Meters(length * 1e3));
            line.from_status = self.closed("line", i, from, on);
            line.to_status = self.closed("line", i, to, on);
            let i_max = i_max.at(k);
            if i_max.is_finite() && i_max > 0.0 {
                line.i_rated = Some(Amperes(i_max * 1e3 * derating.or(k, 1.0) * n));
            }
            self.model.lines.push(line);
        }
    }

    /// Per-unit branches (on their own rating and the buses' voltage) as lines.
    fn impedances(&mut self) {
        const NEEDED: [&str; 7] = ["from_bus", "to_bus", "sn_mva", "rft_pu", "xft_pu", "rtf_pu", "xtf_pu"];
        let Some(rows) = self.rows("impedance") else { return };
        let needed = NEEDED.map(|n| (n, rows.numbers(n, f64::NAN)));
        let shunt = ["gf_pu", "bf_pu", "gt_pu", "bt_pu"].map(|n| (n, rows.numbers(n, 0.0)));
        let zero = ["rft0_pu", "xft0_pu", "rtf0_pu", "xtf0_pu"].map(|n| rows.numbers(n, f64::NAN));
        let zero_shunt = ["bf0_pu", "bt0_pu"].map(|n| rows.numbers(n, 0.0));
        let service = rows.flags("in_service", true);
        let omega = 2.0 * core::f64::consts::PI * self.model.frequency_hz;
        for (k, i) in self.indices(rows) {
            let on = service.on(k);
            let line = self.row(on, |c| {
                let (z, y) = (needed.map(|(n, v)| (n, v.at(k))), shunt.map(|(n, v)| (n, v.at(k))));
                if !(c.finite("impedance", i, &z) & c.finite("impedance", i, &y)) {
                    return None;
                }
                let [from, to, sn, rft, xft, rtf, xtf] = z.map(|(_, v)| v);
                let [gf, bf, gt, bt] = y.map(|(_, v)| v);
                let (from, to) = (from as i64, to as i64);
                let refused = if rft != rtf || xft != xtf {
                    Some(("differs between its two directions", "give both directions the same values"))
                } else if gf != gt || bf != bt {
                    Some(("has different shunts at its ends", "give both ends the same shunt"))
                } else if bf < 0.0 || gf < 0.0 || (gf > 0.0 && bf == 0.0) {
                    Some(("has a shunt a line cannot have", "model the shunt in the shunt table"))
                } else if c.vn_kv(from) != c.vn_kv(to) {
                    Some(("joins buses of different rated voltage", "use a transformer"))
                } else if sn <= 0.0 || rft < 0.0 || (rft == 0.0 && xft == 0.0) {
                    Some(("is zero or negative", "give sn_mva and the impedance positive values"))
                } else {
                    None
                };
                if let Some((why, fix)) = refused {
                    c.problem(("impedance", i), None, "impedance", format!("impedance {i} {why}"), fix);
                    return None;
                }
                let vn = c.known_bus("impedance", i, "from_bus", from)?;
                let base = vn * vn / sn;
                let mut seq = SequenceParameters {
                    r1: Ohms(rft * base),
                    x1: Ohms(xft * base),
                    c1: Farads(2.0 * bf / base / omega),
                    ..SequenceParameters::default()
                };
                if bf > 0.0 {
                    seq.tan1 = gf / bf;
                }
                let [rft0, xft0, rtf0, xtf0] = zero.map(|v| v.at(k));
                let [bf0, bt0] = zero_shunt.map(|v| if v.at(k).is_nan() { 0.0 } else { v.at(k) });
                let given = [rft0, xft0, rtf0, xtf0, bf0, bt0].iter().all(|v| v.is_finite());
                if given && rft0 == rtf0 && xft0 == xtf0 && bf0 == bt0 {
                    seq.r0 = Some(Ohms(rft0 * base));
                    seq.x0 = Some(Ohms(xft0 * base));
                    seq.c0 = Farads(2.0 * bf0 / base / omega);
                }
                let mut line = Line::with_sequence(id("impedance", i), from, to, seq);
                line.from_status = on && c.live(from as f64);
                line.to_status = on && c.live(to as f64);
                Some(line)
            });
            self.model.lines.extend(line);
        }
    }

    fn ext_grids(&mut self) {
        let Some(rows) = self.rows("ext_grid") else { return };
        let (power, ratio, zero) = match self.fault.map(|f| f.case) {
            Some(FaultCase::Min) => ("s_sc_min_mva", "rx_min", ["x0x_min", "r0x0_min"]),
            _ => ("s_sc_max_mva", "rx_max", ["x0x_max", "r0x0_max"]),
        };
        let (bus, vm) = (rows.numbers("bus", f64::NAN), rows.numbers("vm_pu", 1.0));
        let va = rows.numbers("va_degree", 0.0);
        let (sk, rx) = (rows.numbers(power, f64::NAN), rows.numbers(ratio, f64::NAN));
        let [x0x, r0x0] = zero.map(|n| rows.numbers(n, f64::NAN));
        let service = rows.flags("in_service", true);
        for (k, i) in self.indices(rows) {
            let values = [("bus", bus.at(k)), ("vm_pu", vm.at(k)), ("va_degree", va.at(k))];
            if !self.finite("ext_grid", i, &values) {
                continue;
            }
            let (sk, rx, on) = (sk.at(k), rx.at(k), service.on(k));
            let mut source = Source::new(id("ext_grid", i), bus.at(k) as i64);
            source.status = on && self.live(bus.at(k));
            if self.fault.is_some() {
                if on {
                    if !self.finite("ext_grid", i, &[(power, sk), (ratio, rx)]) {
                        continue;
                    }
                    (source.sk, source.rx_ratio) = (VoltAmperes(sk * 1e6), rx);
                }
            } else {
                (source.u_ref_pu, source.angle_rad) = (vm.at(k), va.at(k).to_radians());
                if self.ideal() {
                    source.sk = VoltAmperes(STIFF_SK_VA);
                } else if sk.is_finite() && sk > 0.0 {
                    source.sk = VoltAmperes(sk * 1e6);
                    if rx.is_finite() && rx > 0.0 {
                        source.rx_ratio = rx;
                    } else if on {
                        let taken = source.rx_ratio;
                        let message = format!("ext_grid {i}: R/X {}; taken as {taken}", given(rx));
                        self.assume(
                            ("ext_grid", i),
                            ratio,
                            "short_circuit_power",
                            taken.to_string(),
                            message,
                        );
                    }
                } else if on {
                    let (gva, rx) = (source.sk.0 / 1e9, source.rx_ratio);
                    let message = format!(
                        "ext_grid {i}: short-circuit power {}; taken as {gva} GVA with R/X {rx}",
                        given(sk)
                    );
                    self.assume(("ext_grid", i), power, "short_circuit_power", format!("{gva} GVA"), message);
                }
            }
            self.zero_sequence(&mut source, (i, on), zero, [x0x.at(k), r0x0.at(k)]);
            self.model.sources.push(source);
        }
    }

    /// The zero sequence of an external grid. pandapower gives it as `x0x = X0/X1` and
    /// `r0x0 = R0/X0` (Thurner et al. 2018, IEEE Trans. Power Systems 33(6), §III-B; pandapower
    /// documentation, External Grid), so `|Z0/Z1| = x0x·√(1 + r0x0²)/√(1 + (R/X)²)`. A source's
    /// zero-sequence impedance has the angle of its positive sequence's: another `r0x0` is
    /// assumed away, a missing `x0x` is 1.
    fn zero_sequence(
        &mut self,
        source: &mut Source,
        (i, on): (i64, bool),
        names: [&'static str; 2],
        [x0x, r0x0]: [f64; 2],
    ) {
        let rx = source.rx_ratio;
        if !(x0x.is_finite() && x0x > 0.0) {
            if on {
                let message = format!("ext_grid {i}: X0/X1 {}; taken as 1, Z0 = Z1", given(x0x));
                self.assume(("ext_grid", i), names[0], "zero_sequence", "1".into(), message);
            }
            return;
        }
        let known = r0x0.is_finite() && r0x0 >= 0.0;
        let angle = |r_x: f64| crate::math::hypot(1.0, r_x);
        source.z01_ratio = if known { x0x * angle(r0x0) / angle(rx) } else { x0x };
        if on && !(known && r0x0 == rx) {
            let message = format!("ext_grid {i}: R0/X0 {}; taken as R/X {rx}", stated(r0x0));
            self.assume(("ext_grid", i), names[1], "zero_sequence", rx.to_string(), message);
        }
    }

    /// Loads, generators and shunts.
    fn appliances(&mut self) {
        let mut plants = self.plants();
        self.loads();
        self.storages();
        self.static_generators();
        self.asymmetric_loads();
        self.shunts();
        self.wards(&mut plants);
        self.motors();
        self.hold(&plants);
        if self.options.purpose == Purpose::Grid {
            self.batteries();
            let units: HashMap<Id, Unit> = self.units().into_iter().map(|u| (u.id, u)).collect();
            for e in self.model.loads.iter_mut().chain(&mut self.model.generators) {
                if let Some(u) = units.get(&e.id) {
                    (e.sn, e.short_circuit) = (Some(VoltAmperes(u.sn_va)), Some(u.model));
                }
            }
        }
        if self.options.tap_control {
            self.tap_control();
        }
    }

    /// The common part of `load`, `sgen` and `storage`: constant power at a bus.
    fn powers(&mut self, rows: Rows<'a>, reactive: impl Fn(usize, f64) -> f64) -> Vec<(usize, i64, Load)> {
        let (bus, p) = (rows.numbers("bus", f64::NAN), rows.numbers("p_mw", f64::NAN));
        let (q, scaling) = (rows.numbers("q_mvar", 0.0), rows.numbers("scaling", 1.0));
        let service = rows.flags("in_service", true);
        let mut out = Vec::with_capacity(rows.len());
        for (k, i) in self.indices(rows) {
            let (p, q, s) = (p.at(k), reactive(k, q.at(k)), scaling.at(k));
            let values = [("bus", bus.at(k)), ("p_mw", p), ("q_mvar", q), ("scaling", s)];
            if self.finite(rows.name, i, &values) {
                let (p, q) = (Watts(p * s * 1e6), Vars(q * s * 1e6));
                let mut load = Load::new(id(rows.name, i), bus.at(k) as i64, p, q);
                load.status = service.on(k) && self.live(bus.at(k));
                out.push((k, i, load));
            }
        }
        out
    }

    fn loads(&mut self) {
        let Some(rows) = self.rows("load") else { return };
        // Shares of constant impedance and current in percent, of p and q; one for both in
        // pandapower 2.
        let names = if rows.has("const_z_p_percent") {
            ["const_z_p_percent", "const_i_p_percent", "const_z_q_percent", "const_i_q_percent"]
        } else {
            ["const_z_percent", "const_i_percent", "const_z_percent", "const_i_percent"]
        };
        let shares = names.map(|n| rows.numbers(n, 0.0));
        let constant = matches!(self.options.purpose, Purpose::PowerFlow { constant_power: true, .. });
        let (types, service) = (rows.texts("type"), rows.flags("in_service", true));
        for (k, i, mut load) in self.powers(rows, |_, q| q) {
            let [zp, ip, zq, iq] = shares.map(|s| s.or(k, 0.0));
            if !constant {
                let sum = zp + ip;
                if zp == zq && ip == iq && (sum == 0.0 || sum == 100.0) && (zp == 0.0 || ip == 0.0) {
                    if zp == 100.0 {
                        load.model = LoadModel::Impedance;
                    } else if ip == 100.0 {
                        load.model = LoadModel::Current;
                    }
                } else if service.on(k) {
                    self.problem(
                        ("load", i),
                        "const_z_p_percent",
                        "mixed_zip",
                        format!("load {i} mixes constant power, current and impedance"),
                        "split it into one load per share",
                    );
                    continue;
                }
            }
            if types.at(k) == Some("delta") {
                load.connection = Connection::Delta; // any other type is a description
            }
            self.model.loads.push(load);
        }
    }

    fn storages(&mut self) {
        let Some(rows) = self.rows("storage") else { return };
        for (_, _, mut storage) in self.powers(rows, |_, q| q) {
            // Positive power charges it; a generator's discharges.
            storage.p = PowerSpec::Total(0.0 - storage.p.total());
            storage.q = PowerSpec::Total(0.0 - storage.q.total());
            self.model.generators.push(storage);
        }
    }

    fn static_generators(&mut self) {
        let Some(rows) = self.rows("sgen") else { return };
        let limits = self.options.enforce_q_lims;
        let low = rows.numbers("min_q_mvar", f64::NAN);
        let high = rows.numbers("max_q_mvar", f64::NAN);
        let clipped = |k: usize, q: f64| {
            if !limits || q.is_nan() {
                return q;
            }
            q.max(low.or(k, f64::NEG_INFINITY)).min(high.or(k, f64::INFINITY))
        };
        let generators = self.powers(rows, clipped);
        self.model.generators.extend(generators.into_iter().map(|(_, _, g)| g));
    }

    fn asymmetric_loads(&mut self) {
        let Some(rows) = self.rows("asymmetric_load") else { return };
        let powers = ["p_a_mw", "p_b_mw", "p_c_mw", "q_a_mvar", "q_b_mvar", "q_c_mvar"]
            .map(|n| (n, rows.numbers(n, 0.0)));
        let (bus, scaling) = (rows.numbers("bus", f64::NAN), rows.numbers("scaling", 1.0));
        let (types, service) = (rows.texts("type"), rows.flags("in_service", true));
        for (k, i) in self.indices(rows) {
            let values = powers.map(|(n, v)| (n, v.at(k)));
            let place = [("bus", bus.at(k)), ("scaling", scaling.at(k))];
            if !(self.finite("asymmetric_load", i, &place) & self.finite("asymmetric_load", i, &values)) {
                continue;
            }
            let [pa, pb, pc, qa, qb, qc] = values.map(|(_, v)| v * scaling.at(k) * 1e6);
            let mut load = Load::new(id("asymmetric_load", i), bus.at(k) as i64, Watts(0.0), Vars(0.0))
                .on(&Terminal::PHASES);
            load.p = PowerSpec::PerPhase(vec![pa, pb, pc]);
            load.q = PowerSpec::PerPhase(vec![qa, qb, qc]);
            load.status = service.on(k) && self.live(bus.at(k));
            if types.at(k) == Some("delta") {
                load.connection = Connection::Delta;
            }
            self.model.loads.push(load);
        }
    }

    /// Consumption at rated voltage, per step or, with `step_dependency_table`, at the step of
    /// `shunt_characteristic_table`.
    fn shunts(&mut self) {
        let Some(rows) = self.rows("shunt") else { return };
        let (bus, vn) = (rows.numbers("bus", f64::NAN), rows.numbers("vn_kv", f64::NAN));
        let (p, q) = (rows.numbers("p_mw", 0.0), rows.numbers("q_mvar", 0.0));
        let (step, service) = (rows.numbers("step", 1.0), rows.flags("in_service", true));
        let tabular = rows.flags("step_dependency_table", false);
        let number = rows.numbers("id_characteristic_table", f64::NAN);
        let steps = self.rows("shunt_characteristic_table");
        for (k, i) in self.indices(rows) {
            let rated = index(bus.at(k)).and_then(|b| self.vn_kv(b)).unwrap_or(f64::NAN);
            let v = vn.or(k, rated);
            let (mut p, mut q, mut n) = (p.at(k), q.at(k), step.at(k));
            if tabular.on(k) && service.on(k) {
                let found = steps.and_then(|t| {
                    let (id, at) = (t.numbers("id_characteristic", f64::NAN), t.numbers("step", f64::NAN));
                    let row = (0..t.len()).find(|&j| id.at(j) == number.at(k) && at.at(j) == n)?;
                    let (p, q) = (t.numbers("p_mw", f64::NAN).at(row), t.numbers("q_mvar", f64::NAN).at(row));
                    (p.is_finite() && q.is_finite()).then_some((p, q))
                });
                let Some(found) = found else {
                    self.problem(
                        ("shunt", i),
                        "id_characteristic_table",
                        "step_table",
                        format!("shunt {i}: shunt_characteristic_table has no complete row for step {n}"),
                        "add the step with p_mw and q_mvar, or set step_dependency_table to False",
                    );
                    continue;
                };
                // The table gives the power of all steps together.
                ((p, q), n) = (found, 1.0);
            }
            let values = [("bus", bus.at(k)), ("p_mw", p), ("q_mvar", q), ("vn_kv", v), ("step", n)];
            if !self.finite("shunt", i, &values) {
                continue;
            }
            // Consumption S = p + jq at the rated voltage: y = conj(S) / vn².
            let y = n * 1e6 / ((v * 1e3) * (v * 1e3));
            let status = service.on(k) && self.live(bus.at(k));
            self.model.shunts.push(shunt(id("shunt", i), bus.at(k) as i64, status, p * y, -q * y));
        }
    }

    /// Wards: a constant power and a constant impedance (its power at rated voltage);
    /// extended wards also a generator without active power behind an impedance.
    fn wards(&mut self, plants: &mut Vec<Plant>) {
        const POWERS: [&str; 5] = ["bus", "ps_mw", "qs_mvar", "pz_mw", "qz_mvar"];
        for (table, z_table) in [("ward", "ward_z"), ("xward", "xward_z")] {
            let Some(rows) = self.rows(table) else { continue };
            let extended = table == "xward";
            let powers = POWERS.map(|n| (n, rows.numbers(n, f64::NAN)));
            let behind = ["r_ohm", "x_ohm", "vm_pu"].map(|n| (n, rows.numbers(n, f64::NAN)));
            let service = rows.flags("in_service", true);
            for (k, i) in self.indices(rows) {
                let values = powers.map(|(n, v)| (n, v.at(k)));
                let source = behind.map(|(n, v)| (n, v.at(k)));
                let vn = self.row(service.on(k), |c| {
                    let given = c.finite(table, i, &values) & (!extended || c.finite(table, i, &source));
                    if given { c.known_bus(table, i, "bus", values[0].1 as i64) } else { None }
                });
                let Some(vn) = vn else { continue };
                let [bus, ps, qs, pz, qz] = values.map(|(_, v)| v);
                let status = service.on(k) && self.live(bus);
                let bus = bus as i64;
                let mut load = Load::new(id(table, i), bus, Watts(ps * 1e6), Vars(qs * 1e6));
                load.status = status;
                self.model.loads.push(load);
                let y = 1.0 / (vn * vn);
                self.model.shunts.push(shunt(id(z_table, i), bus, status, pz * y, -qz * y));
                if extended {
                    let [r, x, vm_pu] = source.map(|(_, v)| v);
                    let node = id("xward_node", i);
                    self.model.nodes.push(Node::new(node, Volts(vn * 1e3)));
                    let seq =
                        SequenceParameters { r1: Ohms(r), x1: Ohms(x), ..SequenceParameters::default() };
                    let mut line = Line::with_sequence(id("xward_line", i), bus, node, seq);
                    (line.from_status, line.to_status) = (status, status);
                    self.model.lines.push(line);
                    plants.push(Plant {
                        table,
                        key: "xward_gen",
                        row: i,
                        bus: node,
                        p_w: 0.0,
                        vm_pu,
                        on: status,
                        limits_mvar: (f64::NAN, f64::NAN),
                    });
                }
            }
        }
    }

    /// Motors: their electrical power at the given loading, constant.
    fn motors(&mut self) {
        const NEEDED: [&str; 6] =
            ["bus", "pn_mech_mw", "efficiency_percent", "loading_percent", "cos_phi", "scaling"];
        let Some(rows) = self.rows("motor") else { return };
        let needed = NEEDED.map(|n| (n, rows.numbers(n, if n == "scaling" { 1.0 } else { f64::NAN })));
        let service = rows.flags("in_service", true);
        for (k, i) in self.indices(rows) {
            let values = needed.map(|(n, v)| (n, v.at(k)));
            let [bus, mechanical, efficiency, loading, cos_phi, scaling] = values.map(|(_, v)| v);
            let load = self.row(service.on(k), |c| {
                if !c.finite("motor", i, &values) {
                    return None;
                }
                if !(cos_phi > 0.0 && cos_phi <= 1.0 && efficiency > 0.0) {
                    c.problem(
                        ("motor", i),
                        "cos_phi",
                        "motor",
                        format!("motor {i}: cos_phi {cos_phi}, efficiency {efficiency} %"),
                        "give cos_phi in (0, 1] and a positive efficiency",
                    );
                }
                let p = mechanical / efficiency * loading * scaling * 1e6;
                let q = p.abs() * (1.0 / (cos_phi * cos_phi) - 1.0).sqrt();
                Some(Load::new(id("motor", i), bus as i64, Watts(p), Vars(q)))
            });
            if let Some(mut load) = load {
                load.status = service.on(k) && self.live(bus);
                self.model.loads.push(load);
            }
        }
    }

    /// The rows of `gen` and `dcline` that hold a voltage; slack generators become sources at
    /// angle 0.
    fn plants(&mut self) -> Vec<Plant> {
        let mut plants = Vec::new();
        if let Some(rows) = self.rows("gen") {
            let needed = ["bus", "p_mw", "vm_pu", "scaling"]
                .map(|n| (n, rows.numbers(n, if n == "scaling" { 1.0 } else { f64::NAN })));
            let (low, high) = (rows.numbers("min_q_mvar", f64::NAN), rows.numbers("max_q_mvar", f64::NAN));
            let (service, slack) = (rows.flags("in_service", true), rows.flags("slack", false));
            for (k, i) in self.indices(rows) {
                let values = needed.map(|(n, v)| (n, v.at(k)));
                let given = self.row(service.on(k), |c| c.finite("gen", i, &values).then_some(()));
                if given.is_none() {
                    continue;
                }
                let [bus, p, vm_pu, scaling] = values.map(|(_, v)| v);
                let on = service.on(k) && self.live(bus);
                let bus = bus as i64;
                if slack.on(k) {
                    let mut source = Source::new(id("gen", i), bus);
                    (source.status, source.u_ref_pu) = (on, vm_pu);
                    if self.ideal() {
                        source.sk = VoltAmperes(STIFF_SK_VA);
                    }
                    self.model.sources.push(source);
                    continue;
                }
                plants.push(Plant {
                    table: "gen",
                    key: "gen",
                    row: i,
                    bus,
                    p_w: p * scaling * 1e6,
                    vm_pu,
                    on,
                    limits_mvar: (low.at(k), high.at(k)),
                });
            }
        }
        if let Some(rows) = self.rows("dcline") {
            let needed = ["from_bus", "to_bus", "p_mw", "loss_percent", "loss_mw", "vm_from_pu", "vm_to_pu"]
                .map(|n| (n, rows.numbers(n, if n.starts_with("loss") { 0.0 } else { f64::NAN })));
            let limits = ["min_q_from_mvar", "max_q_from_mvar", "min_q_to_mvar", "max_q_to_mvar"]
                .map(|n| rows.numbers(n, f64::NAN));
            let service = rows.flags("in_service", true);
            for (k, i) in self.indices(rows) {
                let values = needed.map(|(n, v)| (n, v.at(k)));
                let given = self.row(service.on(k), |c| c.finite("dcline", i, &values).then_some(()));
                if given.is_none() {
                    continue;
                }
                let [from, to, p, loss_percent, loss_mw, vm_from, vm_to] = values.map(|(_, v)| v);
                // The sending end takes its power from the grid, the receiving end delivers
                // what the losses leave.
                let sent = p.abs();
                let received = sent * (1.0 - loss_percent / 100.0) - loss_mw;
                let (at_from, at_to) = if p > 0.0 { (-sent, received) } else { (received, -sent) };
                let [from_low, from_high, to_low, to_high] = limits.map(|v| v.at(k));
                for (key, bus, p, vm_pu, limits_mvar) in [
                    ("dcline", from, at_from, vm_from, (from_low, from_high)),
                    ("dcline_to", to, at_to, vm_to, (to_low, to_high)),
                ] {
                    plants.push(Plant {
                        table: "dcline",
                        key,
                        row: i,
                        bus: bus as i64,
                        p_w: p * 1e6,
                        vm_pu,
                        on: service.on(k) && self.live(bus),
                        limits_mvar,
                    });
                }
            }
        }
        if self.options.enforce_q_lims {
            for table in ["gen", "sgen"] {
                let Some(rows) = self.rows(table) else { continue };
                let curved = rows.flags("reactive_capability_curve", false);
                let service = rows.flags("in_service", true);
                for (_, i) in rows.indices().filter(|(k, _)| curved.on(*k) && service.on(*k)) {
                    let Some(i) = i else { continue };
                    self.problem(
                        (table, i),
                        "reactive_capability_curve",
                        "capability_curve",
                        format!("{table} {i} takes its reactive limits from a capability curve"),
                        "give min_q_mvar and max_q_mvar, or leave enforce_q_lims off",
                    );
                }
            }
        }
        plants
    }

    /// Generators for the plants: each holds its bus voltage, within its reactive limits if
    /// asked for; one at the bus of a reference, which holds the voltage, gives its power.
    fn hold(&mut self, plants: &[Plant]) {
        let fused = fused(&self.model.links);
        let at = |bus: i64| fused.get(&bus).copied().unwrap_or(bus);
        let mut references: HashMap<i64, (f64, f64, String)> = HashMap::new();
        for s in self.model.sources.clone().iter().filter(|s| s.status) {
            let table = if s.id >= id("gen", 0) { "gen" } else { "ext_grid" };
            let index = s.id - id(table, 0);
            let (vm, angle, other) = references
                .entry(at(s.node))
                .or_insert_with(|| (s.u_ref_pu, s.angle_rad, format!("{table} {index}")))
                .clone();
            if self.ideal() && (vm, angle) != (s.u_ref_pu, s.angle_rad) {
                self.problem(
                    (table, index),
                    "vm_pu",
                    "conflicting_set_points",
                    format!("{table} {index} and {other} hold different voltages at one bus"),
                    "give every element that holds a bus voltage the same set point",
                );
            }
        }
        let mut held: HashMap<i64, (f64, String)> =
            references.iter().map(|(&bus, (vm, _, name))| (bus, (*vm, name.clone()))).collect();
        for plant in plants {
            let Plant { table, row, vm_pu, .. } = *plant;
            let mut g = Load::new(id(plant.key, row), plant.bus, Watts(plant.p_w), Vars(0.0));
            g.status = plant.on;
            if plant.on {
                let bus = at(plant.bus);
                let (vm, other) =
                    held.entry(bus).or_insert_with(|| (vm_pu, format!("{table} {row}"))).clone();
                if (vm - vm_pu).abs() > 1e-9 {
                    self.problem(
                        (table, row),
                        "vm_pu",
                        "conflicting_set_points",
                        format!("{table} {row} holds {vm_pu} pu where {other} holds {vm} pu"),
                        "give every element that holds a bus voltage the same set point",
                    );
                }
                if !references.contains_key(&bus) {
                    let limits = self.options.enforce_q_lims;
                    let bound = |q: f64| (limits && q.is_finite()).then_some(q * 1e6);
                    let (low, high) = plant.limits_mvar;
                    g.control = Some(Control::Voltage {
                        u_pu: vm,
                        node: None,
                        slope_v_per_var: None,
                        q_min_var: bound(low),
                        q_max_var: bound(high),
                    });
                }
            }
            self.model.generators.push(g);
        }
    }

    /// The energy data of `storage` rows in service: the range `min_e_mwh` to `max_e_mwh`,
    /// `soc_percent`, and the limits of `p_mw` (positive charges), else the rated power.
    fn batteries(&mut self) {
        let Some(rows) = self.rows("storage") else { return };
        let (most, least) = (rows.numbers("max_e_mwh", f64::NAN), rows.numbers("min_e_mwh", 0.0));
        let (soc, sn) = (rows.numbers("soc_percent", f64::NAN), rows.numbers("sn_mva", f64::NAN));
        let (charge, discharge) = (rows.numbers("max_p_mw", f64::NAN), rows.numbers("min_p_mw", f64::NAN));
        let service = rows.flags("in_service", true);
        let positions: HashMap<Id, usize> =
            self.model.generators.iter().enumerate().map(|(n, g)| (g.id, n)).collect();
        for (k, i) in rows.indices() {
            let Some(i) = i else { continue };
            let Some(&n) = positions.get(&id("storage", i)) else { continue };
            let most = most.at(k);
            if !(service.on(k) && most > 0.0 && most < f64::INFINITY) {
                continue;
            }
            let low = least.or(k, 0.0);
            if !(0.0..most).contains(&low) {
                self.problem(
                    ("storage", i),
                    "min_e_mwh",
                    "out_of_range",
                    format!("storage {i}: min_e_mwh {low} is not between 0 and max_e_mwh {most}"),
                    "give the lowest energy content, below max_e_mwh",
                );
                continue;
            }
            let mut store = Storage::new(most * 1e6);
            store.soc_min = low / most;
            let percent = soc.at(k);
            if percent.is_finite() {
                // The bounds are quotients too: equal up to rounding is equal.
                store.soc = (percent / 100.0).max(store.soc_min).min(1.0);
                if (store.soc - percent / 100.0).abs() > 1e-9 {
                    self.problem(
                        ("storage", i),
                        "soc_percent",
                        "out_of_range",
                        format!("storage {i}: soc_percent {percent} is outside its energy range"),
                        "give a state of charge from min_e_mwh / max_e_mwh to 100 percent",
                    );
                    continue;
                }
            } else if store.soc_min > 0.5 {
                self.problem(
                    ("storage", i),
                    "soc_percent",
                    "not_finite",
                    format!("storage {i}: soc_percent is blank"),
                    "give the state of charge in percent of max_e_mwh",
                );
                continue;
            }
            let limit = |given: f64| {
                let limit = if given.is_finite() { given } else { sn.at(k) };
                limit.is_finite().then_some(limit.max(0.0) * 1e6)
            };
            store.charge_max_w = limit(charge.at(k));
            store.discharge_max_w = limit(0.0 - discharge.at(k));
            if let Some(g) = self.model.generators.get_mut(n) {
                g.storage = Some(store);
            }
        }
    }

    /// The generators and motors that feed faults. For a short circuit those of its case, and
    /// what is missing or not modelled is refused; otherwise those whose data is complete.
    fn units(&mut self) -> Vec<Unit> {
        let minimum = self.fault.is_some_and(|f| f.case == FaultCase::Min);
        let mut out = Vec::new();
        if let Some(rows) = self.rows("gen") {
            let needed = ["bus", "sn_mva", "vn_kv", "xdss_pu", "rdss_ohm", "cos_phi"]
                .map(|n| (n, rows.numbers(n, f64::NAN)));
            let station = rows.numbers("power_station_trafo", f64::NAN);
            let raised = rows.numbers("pg_percent", 0.0);
            let service = rows.flags("in_service", true);
            for (k, i) in rows.indices().filter_map(|(k, i)| Some((k, i?))).filter(|(k, _)| service.on(*k)) {
                if station.at(k).is_finite() {
                    let what = "is part of a power station unit";
                    self.no_unit("gen", i, "power_station_trafo", what, "leave power_station_trafo blank");
                }
                if raised.or(k, 0.0) != 0.0 {
                    let what = "runs permanently above its rated voltage";
                    self.no_unit("gen", i, "pg_percent", what, "leave pg_percent blank");
                }
                let Some([bus, sn, vn, xdss_pu, rdss, cos_phi]) =
                    self.unit("gen", i, needed.map(|(n, v)| (n, v.at(k))))
                else {
                    continue;
                };
                let base = vn * vn / sn;
                let model = ShortCircuitModel::Synchronous {
                    xdss_pu,
                    rx: rdss / (xdss_pu * base),
                    cos_phi,
                    u_rated: Some(Volts(vn * 1e3)),
                };
                out.push(Unit { id: id("gen", i), bus: bus as i64, sn_va: sn * 1e6, model });
            }
        }
        if let Some(rows) = self.rows("sgen") {
            let kinds = rows.texts("generator_type");
            let source = rows.flags("current_source", true);
            let converter = ["bus", "sn_mva", "k"].map(|n| (n, rows.numbers(n, f64::NAN)));
            let machine = ["bus", "sn_mva", "lrc_pu", "rx"].map(|n| (n, rows.numbers(n, f64::NAN)));
            let service = rows.flags("in_service", true);
            for (k, i) in rows.indices().filter_map(|(k, i)| Some((k, i?))).filter(|(k, _)| service.on(*k)) {
                let found = match kinds.at(k) {
                    Some("async_doubly_fed") => {
                        let what = "is a doubly fed asynchronous generator";
                        self.no_unit("sgen", i, "generator_type", what, "take it out of service");
                        None
                    }
                    _ if minimum => None,
                    Some("async") => self.unit("sgen", i, machine.map(|(n, v)| (n, v.at(k)))).map(
                        |[bus, sn, lrc_pu, rx]| {
                            (bus, sn, ShortCircuitModel::Asynchronous { lrc_pu, rx, u_rated: None })
                        },
                    ),
                    _ if source.on(k) => self
                        .unit("sgen", i, converter.map(|(n, v)| (n, v.at(k))))
                        .map(|[bus, sn, k]| (bus, sn, ShortCircuitModel::Converter { k })),
                    _ => None,
                };
                if let Some((bus, sn, model)) = found {
                    out.push(Unit { id: id("sgen", i), bus: bus as i64, sn_va: sn * 1e6, model });
                }
            }
        }
        if let Some(rows) = self.rows("motor").filter(|_| !minimum) {
            let needed = ["bus", "pn_mech_mw", "efficiency_n_percent", "cos_phi_n", "lrc_pu", "rx", "vn_kv"]
                .map(|n| (n, rows.numbers(n, f64::NAN)));
            let service = rows.flags("in_service", true);
            for (k, i) in rows.indices().filter_map(|(k, i)| Some((k, i?))).filter(|(k, _)| service.on(*k)) {
                let values = needed.map(|(n, v)| (n, v.at(k)));
                let Some([bus, p, efficiency, cos_phi, lrc_pu, rx, vn]) = self.unit("motor", i, values)
                else {
                    continue;
                };
                let sn = p / (efficiency / 100.0 * cos_phi);
                let model = ShortCircuitModel::Asynchronous { lrc_pu, rx, u_rated: Some(Volts(vn * 1e3)) };
                out.push(Unit { id: id("motor", i), bus: bus as i64, sn_va: sn * 1e6, model });
            }
        }
        out
    }

    /// The short-circuit data of a row, if complete; for a short circuit a problem for each
    /// value without a contribution.
    fn unit<const N: usize>(
        &mut self,
        table: &'static str,
        i: i64,
        values: [(&'static str, f64); N],
    ) -> Option<[f64; N]> {
        // Whether a fault can be computed with the value.
        let feeds = |name: &str, v: f64| {
            v.is_finite() && (v > 0.0 || (v == 0.0 && matches!(name, "bus" | "rx" | "rdss_ohm")))
        };
        if self.fault.is_none() {
            return values.iter().all(|&(name, v)| feeds(name, v)).then(|| values.map(|(_, v)| v));
        }
        self.row(true, |c| {
            for (name, v) in values {
                if !feeds(name, v) {
                    c.problem(
                        (table, i),
                        name,
                        "short_circuit_data",
                        format!("{table} {i}: {name} {v} gives no short-circuit contribution"),
                        format!("give {name}, or take the element out of service"),
                    );
                }
            }
            Some(values.map(|(_, v)| v))
        })
    }

    fn no_unit(&mut self, table: &'static str, i: i64, field: &'static str, what: &str, fix: &str) {
        if self.fault.is_some() {
            self.problem((table, i), field, "unsupported_element", format!("{table} {i} {what}"), fix);
        }
    }

    /// `DiscreteTapControl` as regulators. Left out, as their control does nothing:
    /// transformers that are missing or out of service, and those with an external grid at the
    /// controlled bus. Controllers that do not act on transformers are ignored.
    fn tap_control(&mut self) {
        let working = |c: &Self, name: &'static str| -> HashSet<i64> {
            let Some(rows) = c.rows(name) else { return HashSet::new() };
            let service = rows.flags("in_service", true);
            rows.indices().filter(|(k, _)| service.on(*k)).filter_map(|(_, i)| i).collect()
        };
        let (two, three) = (working(self, "trafo"), working(self, "trafo3w"));
        let fixed = self.static_taps();
        let held: HashSet<i64> = self.rows("ext_grid").map_or_else(HashSet::new, |rows| {
            let (bus, service) = (rows.numbers("bus", f64::NAN), rows.flags("in_service", true));
            (0..rows.len()).filter(|&k| service.on(k)).filter_map(|k| index(bus.at(k))).collect()
        });
        let transformers: HashMap<Id, usize> =
            self.model.transformers.iter().enumerate().map(|(n, t)| (t.id, n)).collect();
        let mut regulated = HashSet::new();
        for control in self.net.controllers.iter().filter(|c| c.in_service) {
            let (index, kind) = (control.index, control.class.as_str());
            let discrete = kind == "DiscreteTapControl";
            if !discrete && !control.moves_taps {
                continue;
            }
            let there = match control.element.as_str() {
                "trafo" => Some(&two),
                "trafo3w" => Some(&three),
                _ => None,
            };
            let ids: Option<Vec<i64>> = control.element_index.as_ref().map(|ids| {
                ids.iter().copied().filter(|i| there.is_some_and(|there| there.contains(i))).collect()
            });
            if ids.as_ref().is_some_and(Vec::is_empty) {
                continue;
            }
            let refuse = |c: &mut Self, rule, message: String, fix: &str| {
                c.problem(
                    ("controller", index),
                    "object",
                    rule,
                    format!("controller {index} {message}"),
                    fix,
                );
            };
            let Some(ids) = ids.filter(|_| discrete) else {
                let fix = "use a DiscreteTapControl, or take it out of service";
                refuse(self, "unsupported_element", format!("is a {kind}"), fix);
                continue;
            };
            if control.element != "trafo" {
                let message = format!("regulates a {}", control.element);
                let fix = "only two-winding transformers can be regulated";
                refuse(self, "unsupported_element", message, fix);
                continue;
            }
            let (low, high) = (control.vm_lower_pu, control.vm_upper_pu);
            if !(0.0 < low && low < high && high < f64::INFINITY) {
                let message = format!("has the band {low} to {high} pu");
                refuse(self, "out_of_range", message, "give vm_lower_pu < vm_upper_pu");
                continue;
            }
            let side = if control.side == "hv" { Side::From } else { Side::To };
            for i in ids {
                let Some(t) = transformers.get(&id("trafo", i)).and_then(|&n| self.model.transformers.get(n))
                else {
                    continue;
                };
                let (transformer, tap) = (t.id, t.tap);
                let bus = if side == Side::From { t.from } else { t.to };
                if held.contains(&bus) {
                    continue;
                }
                if fixed.contains(&i) || tap.is_some_and(|t| t.angle_deg != 0.0) {
                    refuse(
                        self,
                        "phase_shifter",
                        format!("regulates trafo {i}, whose tap shifts the phase or has a tap table"),
                        "regulate ratio taps only, or take the controller out of service",
                    );
                } else if tap.is_none_or(|t| t.min == t.max) {
                    refuse(
                        self,
                        "no_tap_changer",
                        format!("regulates trafo {i}, which has no tap changer with a range"),
                        "give tap_changer_type, tap_pos, tap_min, tap_max and tap_step_percent",
                    );
                } else if !regulated.insert(i) {
                    refuse(
                        self,
                        "conflicting_controllers",
                        format!("regulates trafo {i}, as another controller does"),
                        "leave one controller per transformer in service",
                    );
                } else if let Some(vn) = self.vn_kv(bus) {
                    let vn = vn * 1e3;
                    let (set, band) = (Volts(low.midpoint(high) * vn), Volts((high - low) * vn));
                    let regulator = Regulator::new(id("tap_control", i), transformer, set, band).side(side);
                    self.model.regulators.push(regulator);
                }
            }
        }
    }
}

pub(super) fn shunt(id: Id, node: Id, status: bool, g: f64, b: f64) -> Shunt {
    Shunt { id, node, status, g1: Siemens(g), b1: Siemens(b), g0: None, b0: None }
}

/// One bus for every group of buses that closed links join.
fn fused(links: &[Link]) -> HashMap<i64, i64> {
    fn find(root: &mut HashMap<i64, i64>, mut bus: i64) -> i64 {
        while let Some(&next) = root.get(&bus) {
            if next == bus {
                break;
            }
            let after = root.get(&next).copied().unwrap_or(next);
            root.insert(bus, after);
            bus = after;
        }
        root.entry(bus).or_insert(bus);
        bus
    }
    let mut root = HashMap::new();
    for link in links.iter().filter(|l| l.from_status && l.to_status) {
        let (from, to) = (find(&mut root, link.from), find(&mut root, link.to));
        root.insert(from, to);
    }
    let buses: Vec<i64> = root.keys().copied().collect();
    buses.into_iter().map(|b| (b, find(&mut root, b))).collect()
}
