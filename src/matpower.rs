//! MATPOWER case files: the `mpc` struct of a `.m` file as a [`Model`](crate::model::Model).
//!
//! The columns are those of the MATPOWER User's Manual (Zimmerman & Murillo-Sánchez 2024,
//! version 8.0, Appendix B, Tables B-1 to B-3; the case format of Zimmerman, Murillo-Sánchez &
//! Thomas 2011, IEEE TPWRS 26(1), §III). Read are `baseMVA` and the columns of `bus`, `gen` and
//! `branch` a power flow uses, and `bus_name`; cost data, OPF limits and other fields are
//! ignored. Versions 1 and 2 share these columns.
//!
//! - A bus is a node at `BASE_KV`, out of service when its type is 4; `PD`, `QD` are a
//!   constant-power load and `GS`, `BS` a shunt (MW and Mvar at 1 pu).
//! - At the reference bus, the first generator in service is the source, at `VG` and the bus's
//!   `VA`; other generators there inject `PG`. A generator at a PV bus holds `VG` with `QMIN`
//!   and `QMAX` as its limits (enforced on request, as MATPOWER's `ENFORCE_Q_LIMS`); one at a PQ
//!   bus injects `PG` and `QG`.
//! - A branch is the pi model of MATPOWER (Manual §3.2, eq. 3.2): series admittance
//!   `y_s = 1/(R + jX)`, total charging `B`, and an ideal transformer of ratio
//!   `τ·e^{jθ}` (`TAP`, `SHIFT`) at the from bus. With `TAP` 0, `SHIFT` 0 and equal base
//!   voltages it is a line; otherwise a transformer of rated voltages `τ·BASE_KV(from)` and
//!   `BASE_KV(to)`, its impedance on the to side, and its charging as shunts of `B/2` at the to
//!   bus and `B/(2τ²)` at the from bus, which gives MATPOWER's `Y_ff` and `Y_tt`.
//! - `RATE_A` (MVA) is the rating of lines (as a current at the base voltage) and transformers.
//!
//! Node ids are bus numbers. Branches and generators are named by their row, from 1:
//! `grid.id("branch", "7")`, `grid.id("gen", "2")`; loads and shunts by their bus number,
//! `grid.id("load", "5")`. Element models are pandapower's ([`crate::pandapower`]).
#![deny(clippy::indexing_slicing)]

use crate::Limits;
use crate::error::{Error, ImportProblem};
use crate::import::{Assumption, Imported, Name};
use crate::pandapower::{Network, Options, Purpose, Table, WindingSide, element_id};
use crate::units::VoltAmperes;
use std::collections::HashMap;

const FORMAT: &str = "MATPOWER";
/// Short-circuit power of the reference bus's source: so stiff that the bus holds its voltage
/// to rounding (MATPOWER's slack bus has no impedance), and well within what the island check
/// and the sparse factorisation handle.
const IDEAL_SK_VA: f64 = 1e30;
/// Indices of the shunts that carry a transformer branch's charging, above every bus number
/// the limits allow: `CHARGING + 2·row + side`.
const CHARGING: i64 = 400_000_000;
/// Columns read, and the fewest a row may have.
const BUS: usize = 10;
const GEN: usize = 8;
const BRANCH: usize = 11;

/// The fields of a case that are read.
struct Case {
    base_mva: f64,
    bus: Vec<Vec<f64>>,
    generators: Vec<Vec<f64>>,
    branch: Vec<Vec<f64>>,
    bus_name: Vec<String>,
}

fn parse_error(message: impl Into<String>) -> Error {
    Error::Parse { format: FORMAT, message: message.into() }
}

fn problem(
    table: &'static str,
    row: usize,
    field: &'static str,
    rule: &'static str,
    message: String,
    fix: &str,
) -> ImportProblem {
    ImportProblem { table, index: Some(row as i64), field: Some(field), rule, message, fix: fix.to_owned() }
}

/// The text without `%` comments (outside quoted strings) and with `...` continuations joined.
fn uncommented(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.lines() {
        let mut quoted = false;
        let mut kept = line;
        for (k, ch) in line.char_indices() {
            match ch {
                '\'' => quoted = !quoted,
                '%' if !quoted => {
                    kept = line.get(..k).unwrap_or("");
                    break;
                }
                _ => {}
            }
        }
        if let Some(joined) = kept.trim_end().strip_suffix("...") {
            out.push_str(joined);
            out.push(' ');
        } else {
            out.push_str(kept);
            out.push('\n');
        }
    }
    out
}

/// The value of every `mpc.<name> = …;` assignment, by name: the text between the brackets of
/// a matrix or cell array, or up to the `;` or end of line of a scalar.
fn assignments(text: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let mut rest = text;
    while let Some(at) = rest.find("mpc.") {
        rest = rest.get(at + 4..).unwrap_or("");
        let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).unwrap_or(rest.len());
        let name = rest.get(..end).unwrap_or("").to_owned();
        let after = rest.get(end..).unwrap_or("").trim_start();
        let Some(value) = after.strip_prefix('=').map(str::trim_start) else { continue };
        let (close, open) = match value.chars().next() {
            Some('[') => (']', 1),
            Some('{') => ('}', 1),
            _ => (';', 0),
        };
        let body = value.get(open..).unwrap_or("");
        let stop = if close == ';' { body.find([';', '\n']) } else { body.find(close) };
        let stop = stop.unwrap_or(body.len());
        out.insert(name, body.get(..stop).unwrap_or("").to_owned());
        rest = body.get(stop..).unwrap_or("");
    }
    out
}

/// The rows of a matrix: separated by `;` or line ends, values by spaces, tabs or commas.
fn matrix(name: &str, body: &str, limits: &Limits, count: &mut usize) -> Result<Vec<Vec<f64>>, Error> {
    let mut rows = Vec::new();
    for (k, line) in body.split([';', '\n']).enumerate() {
        let cells: Vec<&str> = line.split([' ', '\t', ',', '\r']).filter(|c| !c.is_empty()).collect();
        if cells.is_empty() {
            continue;
        }
        *count += 1;
        if *count > limits.elements {
            return Err(Error::Limit {
                what: "elements",
                limit: limits.elements as u64,
                actual: *count as u64,
            });
        }
        let row = cells
            .iter()
            .map(|c| match *c {
                "Inf" | "inf" => Ok(f64::INFINITY),
                "-Inf" | "-inf" => Ok(f64::NEG_INFINITY),
                c => c.parse::<f64>().map_err(|_| {
                    parse_error(format!(
                        "mpc.{name}, row {}: {} is not a number",
                        k + 1,
                        crate::error::Escaped(c)
                    ))
                }),
            })
            .collect::<Result<Vec<f64>, Error>>()?;
        rows.push(row);
    }
    Ok(rows)
}

fn read(text: &str, limits: &Limits) -> Result<Case, Error> {
    limits.check_bytes(text)?;
    let fields = assignments(&uncommented(text));
    let expected = "expected a MATPOWER case: assignments to mpc.baseMVA, mpc.bus, mpc.gen and mpc.branch";
    if let Some(version) = fields.get("version") {
        let v = version.trim().trim_matches(['\'', '"']);
        if v != "1" && v != "2" {
            return Err(parse_error(format!(
                "version {} is unknown; versions 1 and 2 are read",
                crate::error::Escaped(v)
            )));
        }
    }
    let base_mva = fields
        .get("baseMVA")
        .and_then(|b| b.trim().parse::<f64>().ok())
        .filter(|b| b.is_finite() && *b > 0.0)
        .ok_or_else(|| parse_error(format!("mpc.baseMVA is missing or not a positive number; {expected}")))?;
    let mut count = 0;
    let mut table = |name: &str| match fields.get(name) {
        Some(body) => matrix(name, body, limits, &mut count),
        None => Err(parse_error(format!("mpc.{name} is missing; {expected}"))),
    };
    let (bus, generators, branch) = (table("bus")?, table("gen")?, table("branch")?);
    let bus_name = fields
        .get("bus_name")
        .map(|body| body.split('\'').skip(1).step_by(2).map(str::to_owned).collect())
        .unwrap_or_default();
    Ok(Case { base_mva, bus, generators, branch, bus_name })
}

/// A column of a row; rows are checked for their width first.
fn at(row: &[f64], column: usize) -> f64 {
    row.get(column).copied().unwrap_or(f64::NAN)
}

/// Columns of a pandapower table, filled row by row.
#[derive(Default)]
struct Columns {
    index: Vec<f64>,
    numbers: Vec<(&'static str, Vec<f64>)>,
}

impl Columns {
    fn push(&mut self, index: i64, values: &[(&'static str, f64)]) {
        self.index.push(index as f64);
        for (k, &(name, value)) in values.iter().enumerate() {
            match self.numbers.get_mut(k) {
                Some((_, column)) => column.push(value),
                None => self.numbers.push((name, vec![value])),
            }
        }
    }
    fn table(self) -> Option<Table> {
        if self.index.is_empty() {
            return None;
        }
        let mut table = Table::new(self.index);
        for (name, column) in self.numbers {
            table = table.numbers(name, column);
        }
        Some(table)
    }
}

/// What a pandapower row stands for in the case: a MATPOWER table and row.
type Origin = HashMap<(&'static str, i64), (&'static str, i64)>;

fn network(case: &Case) -> Result<(Network, Origin, Mapped), Error> {
    let mut problems = Vec::new();
    let mut origin: Origin = HashMap::new();
    let mut kv: HashMap<i64, (f64, i64)> = HashMap::new();
    let mut assumed = Vec::new();
    let mut negative = Vec::new();
    let index_of = |r: usize| r as i64;
    let (mut buses, mut loads, mut shunts) = (Columns::default(), Columns::default(), Columns::default());
    let (mut sources, mut gens, mut sgens) = (Columns::default(), Columns::default(), Columns::default());
    let (mut lines, mut trafos) = (Columns::default(), Columns::default());
    let integer =
        |x: f64| (x.is_finite() && x.fract() == 0.0 && x >= 1.0 && x < CHARGING as f64).then_some(x as i64);
    for (k, row) in case.bus.iter().enumerate() {
        let r = k + 1;
        if row.len() < BUS {
            problems.push(problem(
                "bus",
                r,
                "BASE_KV",
                "short_row",
                format!("row {r} has {} columns, a bus has {BUS}", row.len()),
                "give BUS_I to BASE_KV",
            ));
            continue;
        }
        let Some(number) = integer(at(row, 0)) else {
            problems.push(problem(
                "bus",
                r,
                "BUS_I",
                "not_a_bus_number",
                format!("{} is no bus number", at(row, 0)),
                "number buses with positive integers",
            ));
            continue;
        };
        let (kind, mut base) = (at(row, 1), at(row, 9));
        if base == 0.0 {
            // Per-unit results do not depend on it.
            base = 1.0;
            assumed.push(number);
        } else if !(base.is_finite() && base > 0.0) {
            problems.push(problem(
                "bus",
                r,
                "BASE_KV",
                "not_positive",
                format!("bus {number} has base voltage {base}"),
                "give the base voltage in kV, or 0",
            ));
            continue;
        }
        let values = [at(row, 2), at(row, 3), at(row, 4), at(row, 5), at(row, 8)];
        if values.iter().any(|v| !v.is_finite()) {
            problems.push(problem(
                "bus",
                r,
                "PD",
                "not_finite",
                format!("bus {number} has a value that is not finite"),
                "give finite PD, QD, GS, BS and VA",
            ));
            continue;
        }
        if kv.insert(number, (base, kind as i64)).is_some() {
            problems.push(problem(
                "bus",
                r,
                "BUS_I",
                "duplicate",
                format!("bus {number} is given twice"),
                "number each bus once",
            ));
            continue;
        }
        let on = if kind as i64 == 4 { 0.0 } else { 1.0 };
        buses.push(number, &[("vn_kv", base), ("in_service", on)]);
        origin.insert(("bus", number), ("bus", number));
        let [pd, qd, gs, bs, _] = values;
        if pd != 0.0 || qd != 0.0 {
            loads.push(number, &[("bus", number as f64), ("p_mw", pd), ("q_mvar", qd)]);
            origin.insert(("load", number), ("bus", r as i64));
        }
        if gs != 0.0 || bs != 0.0 {
            shunts.push(number, &[("bus", number as f64), ("p_mw", gs), ("q_mvar", -bs), ("vn_kv", base)]);
            origin.insert(("shunt", number), ("bus", r as i64));
        }
    }
    let angle: HashMap<i64, f64> =
        case.bus.iter().filter_map(|row| integer(at(row, 0)).map(|n| (n, at(row, 8)))).collect();
    let mut slack: HashMap<i64, bool> = HashMap::new();
    for (k, row) in case.generators.iter().enumerate() {
        let r = k + 1;
        if row.len() < GEN {
            problems.push(problem(
                "gen",
                r,
                "GEN_STATUS",
                "short_row",
                format!("row {r} has {} columns, a generator has {GEN}", row.len()),
                "give GEN_BUS to GEN_STATUS",
            ));
            continue;
        }
        let bus = at(row, 0);
        let Some((_, kind)) = integer(bus).and_then(|b| kv.get(&b)).copied() else {
            problems.push(problem(
                "gen",
                r,
                "GEN_BUS",
                "unknown_bus",
                format!("generator {r} is at bus {bus}, which is not in mpc.bus"),
                "connect it to a bus of the case",
            ));
            continue;
        };
        let (pg, qg, qmax, qmin, vg, status) =
            (at(row, 1), at(row, 2), at(row, 3), at(row, 4), at(row, 5), at(row, 7));
        if [pg, qg, vg].iter().any(|v| !v.is_finite()) || qmax.is_nan() || qmin.is_nan() {
            problems.push(problem(
                "gen",
                r,
                "PG",
                "not_finite",
                format!("generator {r} has a value that is not finite"),
                "give finite PG, QG and VG",
            ));
            continue;
        }
        let (bus, on, index) = (bus as i64, status > 0.0, r as i64);
        let first_slack = kind == 3 && on && !slack.get(&bus).copied().unwrap_or(false);
        if first_slack {
            slack.insert(bus, true);
            let va = angle.get(&bus).copied().unwrap_or(0.0);
            sources
                .push(index, &[("bus", bus as f64), ("vm_pu", vg), ("va_degree", va), ("in_service", 1.0)]);
            origin.insert(("ext_grid", index), ("gen", index));
        } else if kind == 2 {
            let values = [
                ("bus", bus as f64),
                ("p_mw", pg),
                ("vm_pu", vg),
                ("min_q_mvar", qmin),
                ("max_q_mvar", qmax),
                ("in_service", f64::from(u8::from(on))),
            ];
            gens.push(index, &values);
            origin.insert(("gen", index), ("gen", index));
        } else {
            // A PQ bus, or the reference bus after its first generator: a fixed injection.
            let q = if kind == 3 { 0.0 } else { qg };
            sgens.push(
                index,
                &[("bus", bus as f64), ("p_mw", pg), ("q_mvar", q), ("in_service", f64::from(u8::from(on)))],
            );
            origin.insert(("sgen", index), ("gen", index));
        }
    }
    for (&bus, &(_, kind)) in &kv {
        if kind == 3 && !slack.contains_key(&bus) {
            problems.push(problem(
                "bus",
                bus as usize,
                "BUS_TYPE",
                "no_slack_generator",
                format!("reference bus {bus} has no generator in service"),
                "put a generator in service at the reference bus",
            ));
        }
    }
    let base_mva = case.base_mva;
    for (k, row) in case.branch.iter().enumerate() {
        let r = k + 1;
        if row.len() < BRANCH {
            problems.push(problem(
                "branch",
                r,
                "BR_STATUS",
                "short_row",
                format!("row {r} has {} columns, a branch has {BRANCH}", row.len()),
                "give F_BUS to BR_STATUS",
            ));
            continue;
        }
        let ends =
            [at(row, 0), at(row, 1)].map(|b| integer(b).and_then(|n| kv.get(&n).map(|&(base, _)| (n, base))));
        let [Some((from, kv_f)), Some((to, kv_t))] = ends else {
            problems.push(problem(
                "branch",
                r,
                "F_BUS",
                "unknown_bus",
                format!("branch {r} connects bus {} and bus {}, not both in mpc.bus", at(row, 0), at(row, 1)),
                "connect it to buses of the case",
            ));
            continue;
        };
        let (rr, x, b, rate, tap, shift, status) =
            (at(row, 2), at(row, 3), at(row, 4), at(row, 5), at(row, 8), at(row, 9), at(row, 10));
        if [rr, x, b, tap, shift].iter().any(|v| !v.is_finite()) {
            problems.push(problem(
                "branch",
                r,
                "BR_X",
                "not_finite",
                format!("branch {r} has a value that is not finite"),
                "give finite BR_R, BR_X, BR_B, TAP and SHIFT",
            ));
            continue;
        }
        // A line may have a negative reactance (series compensation), a transformer may not.
        let line = tap == 0.0 && shift == 0.0 && (kv_f - kv_t).abs() <= 1e-12 * kv_f;
        let reactance = if line { 0.0 } else { x };
        for (field, value, what) in [("BR_R", rr, "resistance"), ("BR_X", reactance, "reactance")] {
            if value < 0.0 {
                problems.push(problem("branch", r, field, "negative", format!("branch {r} has a negative {what} ({value}), a network equivalent gridflow does not model"), "give zero or a positive value"));
            }
        }
        if rr < 0.0 || reactance < 0.0 {
            continue;
        }
        // Negative charging (a network equivalent) cannot be a capacitance: shunts at the ends.
        let charging_shunts = !line || b < 0.0;
        if line && b < 0.0 {
            negative.push(index_of(r));
        }
        let (on, index) = (if status > 0.0 { 1.0 } else { 0.0 }, r as i64);
        if line {
            let z_base = kv_f * kv_f / base_mva;
            let omega = 2.0 * core::f64::consts::PI * 50.0;
            let i_max = if rate > 0.0 && rate.is_finite() { rate / (3f64.sqrt() * kv_f) } else { f64::NAN };
            lines.push(
                index,
                &[
                    ("from_bus", from as f64),
                    ("to_bus", to as f64),
                    ("length_km", 1.0),
                    ("r_ohm_per_km", rr * z_base),
                    ("x_ohm_per_km", x * z_base),
                    ("c_nf_per_km", if b < 0.0 { 0.0 } else { b / (z_base * omega) * 1e9 }),
                    ("max_i_ka", i_max),
                    ("in_service", on),
                ],
            );
            origin.insert(("line", index), ("branch", index));
        } else {
            let ratio = if tap == 0.0 { 1.0 } else { tap };
            // Rated at RATE_A when given: the impedance scales with the rating.
            let sn = if rate > 0.0 && rate.is_finite() { rate } else { base_mva };
            let z = (rr * rr + x * x).sqrt() * sn / base_mva;
            trafos.push(
                index,
                &[
                    ("hv_bus", from as f64),
                    ("lv_bus", to as f64),
                    ("sn_mva", sn),
                    ("vn_hv_kv", ratio * kv_f),
                    ("vn_lv_kv", kv_t),
                    ("vk_percent", 100.0 * z),
                    ("vkr_percent", 100.0 * rr * sn / base_mva),
                    ("shift_degree", shift),
                    ("in_service", on),
                ],
            );
            origin.insert(("trafo", index), ("branch", index));
        }
        if charging_shunts && b != 0.0 && on > 0.0 {
            let ratio = if line || tap == 0.0 { 1.0 } else { tap };
            for (side, bus, base, share) in [(0, from, kv_f, 1.0 / (ratio * ratio)), (1, to, kv_t, 1.0)] {
                let i = CHARGING + 2 * index + side;
                shunts.push(
                    i,
                    &[
                        ("bus", bus as f64),
                        ("p_mw", 0.0),
                        ("q_mvar", -0.5 * b * share * base_mva),
                        ("vn_kv", base),
                    ],
                );
                origin.insert(("shunt", i), ("branch", index));
            }
        }
    }
    if !problems.is_empty() {
        return Err(Error::Import { format: FORMAT, problems });
    }
    let mut net = Network::new(50.0);
    for (name, columns) in [
        ("bus", buses),
        ("load", loads),
        ("shunt", shunts),
        ("ext_grid", sources),
        ("gen", gens),
        ("sgen", sgens),
        ("line", lines),
        ("trafo", trafos),
    ] {
        if let Some(table) = columns.table() {
            net = net.table(name, table);
        }
    }
    Ok((net, origin, Mapped { assumed, negative }))
}

/// Values the mapping filled in or moved: buses without a base voltage, lines whose negative
/// charging became shunts.
struct Mapped {
    assumed: Vec<i64>,
    negative: Vec<i64>,
}

/// A message about pandapower row `table index` as one about the case's row.
fn renamed(message: &str, table: &str, index: Option<i64>, to: &str, row: i64) -> String {
    let prefix = format!("{table} {}:", index.unwrap_or(-1));
    match message.strip_prefix(&prefix) {
        Some(rest) => format!("{to} {row}:{rest}"),
        None => message.to_owned(),
    }
}

/// The grid of a MATPOWER case text.
pub(crate) fn imported(text: &str, options: Options, limits: &Limits) -> Result<Imported, Error> {
    let case = read(text, limits)?;
    let (net, origin, mapped) = network(&case)?;
    // MATPOWER's model: the reference bus holds its voltage, loads take constant power.
    let purpose = Purpose::PowerFlow { constant_power: true, losses: WindingSide::Hv };
    let options = &Options { purpose, ..options };
    let source =
        |table: &'static str, index: Option<i64>| index.and_then(|i| origin.get(&(table, i))).copied();
    let mut imported = net.to_model(options).map_err(|e| match e {
        Error::Import { problems, .. } => Error::Import {
            format: FORMAT,
            problems: problems
                .into_iter()
                .map(|p| match source(p.table, p.index) {
                    Some((table, index)) => {
                        let message = renamed(&p.message, p.table, p.index, table, index);
                        ImportProblem { table, index: Some(index), field: None, message, ..p }
                    }
                    None => p,
                })
                .collect(),
        },
        other => other,
    })?;
    // The reference bus holds its voltage exactly: MATPOWER's slack has no impedance.
    imported.assumptions.retain(|a| a.table != "ext_grid");
    for s in &mut imported.model.sources {
        s.sk = VoltAmperes(IDEAL_SK_VA);
    }
    for a in &mut imported.assumptions {
        if let Some((table, index)) = source(a.table, a.index) {
            a.message = renamed(&a.message, a.table, a.index, table, index);
            (a.table, a.index, a.field) = (table, Some(index), None);
        }
    }
    for &branch in &mapped.negative {
        imported.assumptions.push(Assumption {
            table: "branch",
            index: Some(branch),
            field: Some("BR_B"),
            rule: "negative_charging",
            value: "shunts".to_owned(),
            message: format!(
                "branch {branch}: BR_B is negative, a network equivalent; taken as shunts of BR_B/2 at both \
                 ends, so the branch's flows leave it out"
            ),
        });
    }
    for bus in mapped.assumed {
        imported.assumptions.push(Assumption {
            table: "bus",
            index: Some(bus),
            field: Some("BASE_KV"),
            rule: "base_voltage",
            value: "1 kV".to_owned(),
            message: format!(
                "bus {bus}: BASE_KV is 0; taken as 1 kV, which per-unit results do not depend on"
            ),
        });
    }
    let bus_names: HashMap<i64, &String> =
        case.bus.iter().zip(&case.bus_name).map(|(row, name)| (at(row, 0) as i64, name)).collect();
    let mut names = Vec::new();
    for ((table, index), (named, row)) in &origin {
        let id = if *table == "bus" { Some(*index) } else { element_id(table, *index) };
        let Some(id) = id else { continue };
        let name = match (*table, *named) {
            ("bus", _) => match bus_names.get(index) {
                Some(name) => (*name).clone(),
                None => continue,
            },
            ("load" | "shunt", "bus") => index.to_string(),
            (_, "branch") if *index >= CHARGING => continue,
            _ => row.to_string(),
        };
        let table = match *table {
            "line" | "trafo" | "shunt" if *named == "branch" => "branch",
            "ext_grid" | "gen" | "sgen" => "gen",
            other => other,
        };
        names.push(Name { table, index: *row, name, id });
    }
    imported.names = names;
    Ok(imported.keep_names())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_continuations_and_strings() {
        let text = "mpc.baseMVA = 100; % base\nmpc.bus = [1 3 0 0 0 0 1 1 0 10 ...\n 1 1.1 0.9;\n];\n\
                    mpc.bus_name = { 'A % not a comment'; };\nmpc.gen = [];\nmpc.branch = [];";
        let case = read(text, &Limits::default()).unwrap();
        assert_eq!(case.bus.len(), 1);
        assert_eq!(case.bus.first().map(Vec::len), Some(13));
        assert_eq!(case.bus_name, vec!["A % not a comment".to_owned()]);
    }
}
