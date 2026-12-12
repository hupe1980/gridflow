//! Two- and three-winding transformers: vector groups, tap changers and the star equivalent.

use super::WindingSide;
use super::convert::{Converter, Numbers, Rows, Texts, id, shunt};
use crate::math;
use crate::model::{Line, Node, SequenceParameters, Side, Tap, Transformer, Winding};
use crate::units::{Meters, Ohms, VoltAmperes, Volts, Watts};
use num_complex::Complex64;
use std::collections::HashMap;

/// Reactance of the transformer in a star arm whose own reactance is negative; a line in
/// series carries the rest.
const ARM_X: f64 = 0.1;

/// Windings, clock number and the remaining phase shift in degrees.
type Windings = (Winding, Winding, i8, f64);

/// A winding and its clock number, if given.
type Numbered = (Winding, Option<i64>);

/// The rows of the characteristic table by number and step.
type Steps<'a> = (Rows<'a>, HashMap<(i64, i64), usize>);

/// The columns of one side of a three-winding transformer.
struct Arm {
    side: WindingSide,
    name: &'static str,
    bus: &'static str,
    sn: &'static str,
    vn: &'static str,
    vk: &'static str,
    vkr: &'static str,
    /// The table of its transformer's id.
    key: &'static str,
}

/// The zero-sequence short-circuit voltages of a three-winding transformer's sides.
const ZERO_3W: [&str; 3] = ["vk0_hv_percent", "vk0_mv_percent", "vk0_lv_percent"];

const ARMS: [Arm; 3] = [
    Arm {
        side: WindingSide::Hv,
        name: "hv",
        bus: "hv_bus",
        sn: "sn_hv_mva",
        vn: "vn_hv_kv",
        vk: "vk_hv_percent",
        vkr: "vkr_hv_percent",
        key: "trafo3w",
    },
    Arm {
        side: WindingSide::Mv,
        name: "mv",
        bus: "mv_bus",
        sn: "sn_mv_mva",
        vn: "vn_mv_kv",
        vk: "vk_mv_percent",
        vkr: "vkr_mv_percent",
        key: "trafo3w_mv",
    },
    Arm {
        side: WindingSide::Lv,
        name: "lv",
        bus: "lv_bus",
        sn: "sn_lv_mva",
        vn: "vn_lv_kv",
        vk: "vk_lv_percent",
        vkr: "vkr_lv_percent",
        key: "trafo3w_lv",
    },
];

fn side_named(name: &str) -> Option<WindingSide> {
    ARMS.iter().find(|a| a.name == name).map(|a| a.side)
}

/// An angle between -180 and 180 degrees.
fn turned(degrees: f64) -> f64 {
    (degrees + 180.0).rem_euclid(360.0) - 180.0
}

/// The clock number of a phase shift in degrees; `None` when it is no multiple of 30.
fn clock(shift: f64) -> Option<i64> {
    let c = shift / 30.0;
    (c.is_finite() && (c - c.round_ties_even()).abs() < 1e-9)
        .then(|| (c.round_ties_even() as i64).rem_euclid(12))
}

/// A phase shift in degrees as the nearest clock number, odd or even where the windings ask
/// for one, and the rest.
fn split(shift: f64, odd: Option<bool>) -> (i64, f64) {
    let number = match odd {
        None => (shift / 30.0).round_ties_even(),
        Some(odd) => {
            let odd = f64::from(u8::from(odd));
            2.0 * ((shift / 30.0 - odd) / 2.0).round_ties_even() + odd
        }
    };
    let rest = shift - 30.0 * number;
    ((number as i64).rem_euclid(12), if rest.abs() > 1e-9 { rest } else { 0.0 })
}

/// Whether the windings turn the voltage by an odd multiple of 30 degrees against a star.
fn odd(w: Winding) -> bool {
    matches!(w, Winding::D | Winding::Z | Winding::Zn)
}

/// The winding a text starts with, and the rest; `upper` for the high-voltage side.
fn winding(text: &str, upper: bool) -> Option<(Winding, &str)> {
    let names = if upper { ["YN", "Y", "D", "ZN", "Z"] } else { ["yn", "y", "d", "zn", "z"] };
    let kinds = [Winding::Yn, Winding::Y, Winding::D, Winding::Zn, Winding::Z];
    names.iter().zip(kinds).find_map(|(name, kind)| Some((kind, text.strip_prefix(name)?)))
}

/// A clock number of one or two digits, if the text starts with one, and the rest.
fn digits(text: &str) -> (Option<i64>, &str) {
    let n = text.bytes().take(2).take_while(u8::is_ascii_digit).count();
    let (number, rest) = text.split_at(n);
    (number.parse().ok(), rest)
}

/// `Dyn5`: the windings and the clock number, if given.
fn group(text: &str) -> Option<(Winding, Winding, Option<i64>)> {
    let (hv, rest) = winding(text, true)?;
    let (lv, rest) = winding(rest, false)?;
    let (number, rest) = digits(rest);
    rest.is_empty().then_some((hv, lv, number))
}

/// `YN0yn0d5`: three windings of star or delta, and the clock numbers of the last two.
fn group_3w(text: &str) -> Option<(Winding, [Numbered; 2])> {
    let (hv, rest) = winding(text, true)?;
    let (mv, rest) = winding(rest.strip_prefix('0').unwrap_or(rest), false)?;
    let (mv_number, rest) = digits(rest);
    let (lv, rest) = winding(rest, false)?;
    let (lv_number, rest) = digits(rest);
    let star_or_delta = [hv, mv, lv].iter().all(|w| !w.zigzag());
    (rest.is_empty() && star_or_delta).then_some((hv, [(mv, mv_number), (lv, lv_number)]))
}

/// An acting tap: positions, and the voltage one adds in percent at an angle in degrees; or,
/// of an ideal phase shifter, the angle by which it turns its side ahead.
#[derive(Clone, Copy)]
struct ActingTap {
    side: WindingSide,
    pos: i32,
    nom: i32,
    min: i32,
    max: i32,
    percent: f64,
    degree: f64,
    ideal: f64,
}

impl ActingTap {
    /// The tapped winding's voltage over its rated one.
    fn ratio(&self) -> Complex64 {
        let step = self.percent / 100.0 * f64::from(self.pos - self.nom);
        let angle = self.degree.to_radians();
        Complex64::new(1.0 + step * math::cos(angle), step * math::sin(angle))
    }

    /// Give the transformer the tap at its side `side`, of rated voltage `kv`.
    fn apply(&self, t: &mut Transformer, side: Side, kv: f64) {
        if self.ideal != 0.0 {
            let ahead = if side == Side::From { self.ideal } else { -self.ideal };
            t.shift_deg = turned(t.shift_deg + ahead);
        }
        if self.percent != 0.0 {
            let (min, max) = if self.percent < 0.0 { (self.max, self.min) } else { (self.min, self.max) };
            let size = Volts(self.percent.abs() / 100.0 * kv * 1e3);
            t.tap = Some(Tap { side, pos: self.pos, min, max, nom: self.nom, size, angle_deg: self.degree });
        }
    }
}

/// What the tap table gives at a position: ratio, angle in degrees and impedance columns.
struct TapRow<const N: usize> {
    ratio: f64,
    angle: f64,
    impedance: [f64; N],
}

/// The tap changers of a transformer table. pandapower 3: a tap acts on a named side, by tap
/// changer type; a blank type is no tap changer (tables without the column: any). `Ratio` and
/// `Symmetrical` add `tap_step_percent` at `tap_step_degree`, `Ideal` turns by one or the
/// other, and with `tap_dependency_table` the row of `trafo_characteristic_table` gives ratio,
/// angle and impedance.
struct Taps<'a> {
    table: &'static str,
    /// Position, neutral, lowest and highest.
    pos: [Numbers<'a>; 4],
    step: Numbers<'a>,
    degree: Numbers<'a>,
    side: Texts<'a>,
    typed: bool,
    kind: Texts<'a>,
    by_table: Numbers<'a>,
    characteristic: Numbers<'a>,
    /// pandapower 2: phase shifters by a flag, impedances by spline characteristics.
    shifter: Option<Numbers<'a>>,
    spline: Option<Numbers<'a>>,
    second: [Numbers<'a>; 2],
    second_side: Texts<'a>,
    second_kind: Texts<'a>,
    rows: Option<Steps<'a>>,
}

impl<'a> Taps<'a> {
    fn new(table: &'static str, rows: Rows<'a>, characteristic: Option<Rows<'a>>) -> Taps<'a> {
        let typed = rows.has("tap_changer_type");
        let splines = !rows.has("tap_dependency_table");
        let number = |name| rows.numbers(name, f64::NAN);
        Taps {
            table,
            pos: ["tap_pos", "tap_neutral", "tap_min", "tap_max"].map(number),
            step: number("tap_step_percent"),
            degree: rows.numbers("tap_step_degree", 0.0),
            side: rows.texts("tap_side"),
            typed,
            kind: rows.texts("tap_changer_type"),
            by_table: rows.flags("tap_dependency_table", false),
            characteristic: number("id_characteristic_table"),
            shifter: (!typed).then(|| rows.flags("tap_phase_shifter", false)),
            spline: splines.then(|| rows.flags("tap_dependent_impedance", false)),
            second: ["tap2_pos", "tap2_neutral"].map(number),
            second_side: rows.texts("tap2_side"),
            second_kind: rows.texts("tap2_changer_type"),
            rows: characteristic.map(|t| {
                let key = ["id_characteristic", "step"].map(|n| t.numbers(n, f64::NAN));
                let keys = (0..t.len()).filter_map(|j| Some((Self::key(key[0].at(j), key[1].at(j))?, j)));
                (t, keys.collect())
            }),
        }
    }

    fn key(number: f64, step: f64) -> Option<(i64, i64)> {
        (number.fract() == 0.0 && step.fract() == 0.0).then_some((number as i64, step as i64))
    }

    fn degree(&self, k: usize) -> f64 {
        self.degree.or(k, 0.0)
    }

    fn shifter(&self, k: usize) -> bool {
        self.shifter.is_some_and(|s| s.on(k))
    }

    /// Whether the position fixes a phase shift or a row of the tap table.
    fn fixed(&self, k: usize) -> bool {
        self.by_table.on(k) || self.shifter(k) || self.kind.at(k) == Some("Ideal")
    }
}

impl<'a> Converter<'a> {
    /// The two-winding transformers whose taps cannot be regulated.
    pub(super) fn static_taps(&self) -> std::collections::HashSet<i64> {
        let Some(rows) = self.rows("trafo") else { return std::collections::HashSet::new() };
        let taps = Taps::new("trafo", rows, None);
        rows.indices().filter(|(k, _)| taps.fixed(*k)).filter_map(|(_, i)| i).collect()
    }

    /// The row of the tap table at the position of row `k`; `None` without one, or (with a
    /// problem) when the table does not have it.
    fn tap_row<const N: usize>(
        &mut self,
        taps: &Taps<'a>,
        (k, i): (usize, i64),
        impedance: [&'static str; N],
    ) -> Option<TapRow<N>> {
        let table = taps.table;
        if taps.spline.is_some_and(|s| s.on(k)) {
            self.problem(
                (table, i),
                "tap_dependent_impedance",
                "tap_table",
                format!("{table} {i}: spline characteristics of the impedance are not supported"),
                "use tap_dependency_table and trafo_characteristic_table",
            );
        }
        if !taps.by_table.on(k) {
            return None;
        }
        let [pos, ..] = taps.pos;
        let found = taps.rows.as_ref().and_then(|(t, rows)| {
            let row = *rows.get(&Taps::key(taps.characteristic.at(k), pos.at(k))?)?;
            let value = |name| Some(t.numbers(name, f64::NAN).at(row)).filter(|v| v.is_finite());
            let values = impedance.map(|n| value(n).unwrap_or(f64::NAN));
            let row =
                TapRow { ratio: value("voltage_ratio")?, angle: value("angle_deg")?, impedance: values };
            values.iter().all(|v| v.is_finite()).then_some(row)
        });
        if found.is_none() {
            self.problem(
                (table, i),
                "id_characteristic_table",
                "tap_table",
                format!(
                    "{table} {i}: trafo_characteristic_table has no complete row for tap_pos {}",
                    pos.at(k)
                ),
                format!(
                    "add the position with voltage_ratio, angle_deg, {}, or set tap_dependency_table to False",
                    impedance.join(", ")
                ),
            );
        }
        found
    }

    /// The acting tap of row `k`, whose values of the tap table are `row`; `None` without one,
    /// or (with a problem) when it is not supported.
    fn tap(
        &mut self,
        taps: &Taps<'a>,
        (k, i): (usize, i64),
        two_winding: bool,
        row: Option<(f64, f64)>,
    ) -> Option<ActingTap> {
        let table = taps.table;
        let mut refuse = |field, rule, message: &str, fix| {
            self.problem((table, i), field, rule, format!("{table} {i}: {message}"), fix);
        };
        let known = |side: Texts<'_>| {
            side.at(k).and_then(side_named).filter(|s| !(two_winding && *s == WindingSide::Mv))
        };
        let [second, second_neutral] = taps.second.map(|v| v.at(k));
        let offset = second - second_neutral;
        if offset.is_finite()
            && offset != 0.0
            && known(taps.second_side).is_some()
            && (!taps.typed || taps.second_kind.at(k).is_some())
        {
            refuse(
                "tap2_pos",
                "second_tap",
                "a second tap changer is not supported",
                "set tap2_pos to tap2_neutral and fold its ratio into the rated voltage",
            );
        }
        let side = known(taps.side)?;
        let none = ActingTap { side, pos: 0, nom: 0, min: 0, max: 0, percent: 0.0, degree: 0.0, ideal: 0.0 };
        let [pos, neutral, low, high] = taps.pos.map(|v| v.at(k));
        if !pos.is_finite() {
            return None;
        }
        if taps.by_table.on(k) {
            // One step from the rated voltage to the row's.
            let (ratio, angle) = row?;
            let angle = angle.to_radians();
            let added = Complex64::new(ratio * math::cos(angle) - 1.0, ratio * math::sin(angle));
            let degree = math::atan2(added.im, added.re).to_degrees();
            return Some(ActingTap { pos: 1, max: 1, percent: math::abs(added) * 100.0, degree, ..none });
        }
        let kind = taps.kind.at(k);
        if taps.typed && kind.is_none() {
            return None;
        }
        let given = [neutral, low, high].map(|v| if v.is_finite() { v } else { pos });
        let [neutral, low, high] = given;
        if kind == Some("Ideal") || taps.shifter(k) {
            let (step, degree, off) = (taps.step.or(k, 0.0), taps.degree(k), pos - neutral);
            let half = off * step / 200.0;
            if (step != 0.0 && degree != 0.0) || half.abs() > 1.0 {
                refuse(
                    "tap_step_degree",
                    "phase_shifter",
                    "an ideal phase shifter turns by tap_step_degree or by tap_step_percent",
                    "give one of them, below 200 percent in all",
                );
                return None;
            }
            let ideal = if degree == 0.0 { (2.0 * math::asin(half)).to_degrees() } else { off * degree };
            return Some(ActingTap { ideal, ..none });
        }
        if let Some(kind) = kind.filter(|k| !matches!(*k, "Ratio" | "Symmetrical" | "Tabular")) {
            refuse(
                "tap_changer_type",
                "phase_shifter",
                &format!("tap changer type '{kind}' is not supported"),
                "use 'Ratio', 'Symmetrical' or 'Ideal', or a tap table",
            );
            return None;
        }
        let percent = taps.step.at(k);
        if kind == Some("Tabular") || !percent.is_finite() {
            return None;
        }
        if [pos, neutral, low, high].iter().any(|v| v.fract() != 0.0 || v.abs() > 1e6) {
            refuse(
                "tap_pos",
                "tap_position",
                "tap positions must be whole numbers",
                "round the tap positions",
            );
            return None;
        }
        let [pos, nom, low, high] = [pos, neutral, low, high].map(|v| v as i32);
        // The range matters to a regulator only: it covers the position and the neutral one.
        Some(ActingTap {
            pos,
            nom,
            min: low.min(high).min(nom).min(pos),
            max: low.max(high).max(nom).max(pos),
            percent,
            degree: turned(taps.degree(k)),
            ..none
        })
    }

    /// A phase shift in degrees; a blank one is that of the clock number, and without one a
    /// problem.
    fn given_shift(
        &mut self,
        table: &'static str,
        i: i64,
        field: &'static str,
        shift: f64,
        number: Option<i64>,
    ) -> Option<f64> {
        if shift.is_finite() {
            return Some(shift);
        }
        if number.is_none() {
            self.problem(
                (table, i),
                field,
                "not_finite",
                format!("{table} {i} has neither a phase shift nor a clock number"),
                format!("give {field}, or a vector_group with clock numbers"),
            );
        }
        number.map(|n| 30.0 * n as f64)
    }

    /// A transformer's zero-sequence data, `(column, value, positive-sequence value)`: the model
    /// takes the positive-sequence short-circuit voltage for both, so a blank or other value is
    /// an assumption, by the first column that is.
    fn zero_sequence_voltage(
        &mut self,
        (table, i): (&'static str, i64),
        columns: &[(&'static str, f64, f64)],
    ) {
        let Some(&(column, value, positive)) = columns.iter().find(|(_, v, p)| v != p) else { return };
        let part = if column.starts_with("vkr") { "real part" } else { "short-circuit voltage" };
        let message = format!(
            "{table} {i}: zero-sequence {part} {}; taken as the positive sequence's, {positive} %",
            super::convert::stated(value)
        );
        self.assume((table, i), column, "zero_sequence", positive.to_string(), message);
    }

    /// The windings, the clock number and the remaining phase shift of a two-winding
    /// transformer.
    fn windings(&mut self, i: i64, name: Option<&str>, shift: f64) -> Option<Windings> {
        let Some(name) = name else {
            let shift = self.given_shift("trafo", i, "shift_degree", shift, None)?;
            let (number, rest) = split(shift, None);
            let hv = if number % 2 == 1 { Winding::D } else { Winding::Yn };
            let group = format!("{}yn{number}", if hv == Winding::D { "D" } else { "YN" });
            let message = format!(
                "trafo {i}: no vector group; taken as {group} for a shift of {shift} degrees, as in \
                 distribution grids (D on the high-voltage side for an odd clock number)"
            );
            self.assume(("trafo", i), "vector_group", "vector_group", group, message);
            return Some((hv, Winding::Yn, number as i8, rest));
        };
        let refuse = |c: &mut Self, field, message: String, fix| {
            c.problem(("trafo", i), field, "vector_group", format!("trafo {i}: {message}"), fix);
            None
        };
        let Some((hv, lv, number)) = group(name) else {
            let fix = "use a Y, YN, D, Z or ZN winding on each side (e.g. Dyn5)";
            return refuse(self, "vector_group", format!("vector group '{name}' is not supported"), fix);
        };
        if hv.zigzag() && lv.zigzag() {
            let fix = "make one side star or delta";
            return refuse(self, "vector_group", format!("{name} is zigzag on both sides"), fix);
        }
        let shift = self.given_shift("trafo", i, "shift_degree", shift, number)?;
        let (given, clock) = (number.map(|n| n % 12), clock(shift));
        if given.is_some() && clock.is_some() && given != clock {
            let message = format!("shift_degree {shift} does not match vector group {name}");
            return refuse(self, "shift_degree", message, "make shift_degree 30 times the clock number");
        }
        let odd = odd(hv) != odd(lv);
        let (number, rest) = match (given, clock) {
            (None, clock) => split(shift, if clock.is_some() { None } else { Some(odd) }),
            (Some(given), Some(_)) => (given, 0.0),
            (Some(given), None) => (given, turned(shift - 30.0 * given as f64)),
        };
        if odd != (number % 2 == 1) {
            let fix = "use an odd clock number when exactly one side is delta or zigzag, else an even one";
            return refuse(self, "vector_group", format!("{name} cannot have clock number {number}"), fix);
        }
        Some((hv, lv, number as i8, rest))
    }

    /// The windings, clock numbers and remaining phase shifts of the star equivalent's three
    /// transformers; the star node is at the high-voltage side's phase, 30 degrees behind it
    /// for a delta winding.
    fn windings_3w(&mut self, i: i64, name: Option<&str>, shifts: [f64; 2]) -> Option<[Windings; 3]> {
        let refuse = |c: &mut Self, message: String, fix| {
            let message = format!("trafo3w {i}: {message}");
            c.problem(("trafo3w", i), "vector_group", "vector_group", message, fix);
            None
        };
        let parsed = name.map(group_3w);
        let Some(parsed) = parsed.map_or(Some(None), |p| p.map(Some)) else {
            let message = format!("vector group '{}' is not supported", name.unwrap_or_default());
            return refuse(self, message, "use star and delta windings (e.g. YN0yn0d5)");
        };
        let [mv_number, lv_number] = parsed.map_or([None; 2], |(_, w)| w.map(|(_, n)| n));
        let [mv_shift, lv_shift] = shifts;
        let shifts = [
            self.given_shift("trafo3w", i, "shift_mv_degree", mv_shift, mv_number)?,
            self.given_shift("trafo3w", i, "shift_lv_degree", lv_shift, lv_number)?,
        ];
        let (hv, sides) = parsed.unwrap_or_else(|| {
            let kind = |shift| if split(shift, None).0 % 2 == 1 { Winding::D } else { Winding::Yn };
            let sides = shifts.map(|s| (kind(s), None));
            let side = |(w, s): (Winding, f64)| {
                format!("{}{}", if w == Winding::D { "d" } else { "yn" }, split(s, None).0)
            };
            let group = format!("YN0{}{}", side((sides[0].0, shifts[0])), side((sides[1].0, shifts[1])));
            let message = format!(
                "trafo3w {i}: no vector group; taken as {group} from the shifts of {} and {} degrees",
                shifts[0], shifts[1]
            );
            self.assume(("trafo3w", i), "vector_group", "vector_group", group, message);
            (Winding::Yn, sides)
        });
        let name = name.unwrap_or_default();
        let turn = i64::from(hv == Winding::D);
        let mut arms = [(Winding::Yn, 0, 0.0); 2];
        for (arm, ((kind, number), shift)) in arms.iter_mut().zip(sides.into_iter().zip(shifts)) {
            let odd = (hv == Winding::D) != (kind == Winding::D);
            let (clock, rest) = match (clock(shift), number) {
                (Some(clock), Some(number)) if number % 12 != clock => {
                    let [mv, lv] = shifts;
                    let message = format!("{name} does not match shifts of {mv} and {lv} degrees");
                    return refuse(self, message, "make each shift 30 times the clock number");
                }
                (Some(clock), _) => (clock, 0.0),
                (None, Some(number)) => (number % 12, turned(shift - 30.0 * number as f64)),
                (None, None) => split(shift, Some(odd)),
            };
            if odd != (clock % 2 == 1) {
                let fix = "use an odd clock number between star and delta, else an even one";
                return refuse(self, format!("{name} cannot have clock number {clock}"), fix);
            }
            *arm = (kind, (clock - turn).rem_euclid(12) as i8, rest);
        }
        let [(mv, mv_clock, mv_rest), (lv, lv_clock, lv_rest)] = arms;
        Some([
            (hv, Winding::Yn, turn as i8, 0.0),
            (Winding::Yn, mv, mv_clock, mv_rest),
            (Winding::Yn, lv, lv_clock, lv_rest),
        ])
    }

    pub(super) fn trafos(&mut self) {
        const NEEDED: [&str; 7] =
            ["hv_bus", "lv_bus", "sn_mva", "vn_hv_kv", "vn_lv_kv", "vk_percent", "vkr_percent"];
        let Some(rows) = self.rows("trafo") else { return };
        let needed = NEEDED.map(|n| (n, rows.numbers(n, f64::NAN)));
        let (iron, i0) = (rows.numbers("pfe_kw", 0.0), rows.numbers("i0_percent", 0.0));
        let (shift, groups) = (rows.numbers("shift_degree", 0.0), rows.texts("vector_group"));
        let (parallel, derating) = (rows.numbers("parallel", 1.0), rows.numbers("df", 1.0));
        let zero = [rows.numbers("vk0_percent", f64::NAN), rows.numbers("vkr0_percent", f64::NAN)];
        let station = rows.flags("power_station_unit", false);
        let service = rows.flags("in_service", true);
        let taps = Taps::new("trafo", rows, self.rows("trafo_characteristic_table"));
        for (k, i) in self.indices(rows) {
            let on = service.on(k);
            let transformer = self.row(on, |c| {
                let values = needed.map(|(n, v)| (n, v.at(k)));
                if !c.finite("trafo", i, &values) {
                    return None;
                }
                let [hv, lv, sn, vn_hv, vn_lv, vk_rated, vkr_rated] = values.map(|(_, v)| v);
                let windings = c.windings(i, groups.at(k), shift.at(k));
                let [vk0, vkr0] = zero.each_ref().map(|z| z.at(k));
                c.zero_sequence_voltage(
                    ("trafo", i),
                    &[("vk0_percent", vk0, vk_rated), ("vkr0_percent", vkr0, vkr_rated)],
                );
                let row = c.tap_row(&taps, (k, i), ["vk_percent", "vkr_percent"]);
                let tap = if c.fault.is_some() {
                    None
                } else {
                    c.tap(&taps, (k, i), true, row.as_ref().map(|r| (r.ratio, r.angle)))
                };
                if derating.or(k, 1.0) != 1.0 {
                    c.problem(
                        ("trafo", i),
                        "df",
                        "derating",
                        format!("trafo {i} has a derating factor of {}", derating.at(k)),
                        "fold the derating into sn_mva, or set df to 1",
                    );
                }
                if c.fault.is_some() && station.on(k) {
                    c.problem(
                        ("trafo", i),
                        "power_station_unit",
                        "unsupported_element",
                        format!("trafo {i} is part of a power station unit"),
                        "set power_station_unit to False",
                    );
                }
                let n = if parallel.or(k, 1.0) > 0.0 { parallel.or(k, 1.0) } else { 1.0 };
                let [vk, vkr] = row.map_or([vk_rated, vkr_rated], |r| r.impedance);
                // Networks on a common base have short-circuit voltages of 100 % and more: the
                // rating is taken down, which leaves the impedance vk·U²/S the same.
                let base = if vk >= 100.0 { vk / 99.0 } else { 1.0 };
                let sn = sn * 1e6 * n / base;
                let (mut uk, mut pk) = (vk / 100.0 / base, vkr / 100.0 / base * sn);
                if let Some(fault) = c.fault {
                    // pandapower corrects the impedance at the position by the factor of the
                    // rated one.
                    let (vk, vkr) = (vk_rated / 100.0, vkr_rated / 100.0);
                    let x = (vk * vk - vkr * vkr).max(0.0).sqrt();
                    let k_t = fault.k_t(c.vn_kv(lv as i64).unwrap_or(f64::INFINITY), x);
                    (uk, pk) = (uk * k_t, pk * k_t);
                }
                let (from, to) = (hv as i64, lv as i64);
                let p0 = iron.or(k, 0.0) * 1e3 * n;
                let mut t = blank(id("trafo", i), from, to, windings?);
                (t.u1, t.u2, t.sn) = (Volts(vn_hv * 1e3), Volts(vn_lv * 1e3), VoltAmperes(sn));
                (t.uk, t.pk, t.p0) = (uk, Watts(pk), Watts(p0));
                // Iron losses above i0·sn leave no magnetising reactance; pandapower then takes
                // the magnetising branch as purely resistive, so i0 covers the losses. It takes
                // the magnitude of i0_percent.
                t.i0 = (i0.or(k, 0.0).abs() / 100.0 * base).max(p0 / sn);
                if let Some(tap) = tap {
                    let hv = tap.side == WindingSide::Hv;
                    tap.apply(&mut t, if hv { Side::From } else { Side::To }, if hv { vn_hv } else { vn_lv });
                }
                t.from_status = c.closed("trafo", i, from, on);
                t.to_status = c.closed("trafo", i, to, on);
                Some(t)
            });
            self.model.transformers.extend(transformer);
        }
        self.without_shift();
    }

    /// The equivalent voltage source drives magnitudes only (IEC 60909-0:2016): phase shifts
    /// are left out of a short circuit, as in pandapower.
    fn without_shift(&mut self) {
        if self.fault.is_some() {
            for t in &mut self.model.transformers {
                (t.winding_from, t.winding_to) = (Winding::Yn, Winding::Yn);
                (t.clock, t.shift_deg) = (0, 0.0);
            }
        }
    }

    /// Three-winding transformers as their star equivalent: the pairwise short-circuit
    /// voltages, each on the smaller rating of its pair, give the arms' impedances by half
    /// sums (IEC 60909-0:2016, 6.3.2), each arm a transformer between its bus and the star
    /// node. In a short-circuit model each pair carries its own correction factor (6.3.3).
    pub(super) fn trafo3ws(&mut self) {
        let Some(rows) = self.rows("trafo3w") else { return };
        let needed = ARMS.map(|a| [a.bus, a.sn, a.vn, a.vk, a.vkr].map(|n| (n, rows.numbers(n, f64::NAN))));
        let (iron, i0) = (rows.numbers("pfe_kw", 0.0), rows.numbers("i0_percent", 0.0));
        let shifts = ["shift_mv_degree", "shift_lv_degree"].map(|n| rows.numbers(n, 0.0));
        let (groups, sided) = (rows.texts("vector_group"), rows.texts("loss_side"));
        let at_star = rows.flags("tap_at_star_point", false);
        let service = rows.flags("in_service", true);
        let zero = ZERO_3W.map(|n| rows.numbers(n, f64::NAN));
        let taps = Taps::new("trafo3w", rows, self.rows("trafo_characteristic_table"));
        for (k, i) in self.indices(rows) {
            let on = service.on(k);
            let star = self.row(on, |c| {
                let values = needed.map(|arm| arm.map(|(n, v)| (n, v.at(k))));
                if !c.finite("trafo3w", i, values.as_flattened()) {
                    return None;
                }
                let windings = c.windings_3w(i, groups.at(k), shifts.map(|s| s.at(k)));
                let given: Vec<_> = ZERO_3W
                    .iter()
                    .zip(&zero)
                    .zip(&values)
                    .map(|((n, z), arm)| (*n, z.at(k), arm[3].1))
                    .collect();
                c.zero_sequence_voltage(("trafo3w", i), &given);
                let names = ARMS.map(|a| [a.vk, a.vkr]);
                let [[a, b], [d, e], [f, g]] = names;
                let row = c.tap_row(&taps, (k, i), [a, b, d, e, f, g]);
                let tap = if c.fault.is_some() {
                    None
                } else {
                    c.tap(&taps, (k, i), false, row.as_ref().map(|r| (r.ratio, r.angle)))
                };
                let loss_side = if rows.has("loss_side") { sided.at(k).map(side_named) } else { None };
                if loss_side == Some(None) {
                    c.problem(
                        ("trafo3w", i),
                        "loss_side",
                        "loss_side",
                        format!("trafo3w {i}: iron losses at '{}'", sided.at(k).unwrap_or_default()),
                        "use hv, mv or lv",
                    );
                }
                let mut arms = values.map(|arm| arm.map(|(_, v)| v));
                // pandapower takes the impedance at the position in short circuits too.
                if let Some(row) = &row {
                    for (arm, z) in arms.iter_mut().zip(row.impedance.chunks_exact(2)) {
                        if let ([.., vk, vkr], [z, r]) = (arm, z) {
                            (*vk, *vkr) = (*z, *r);
                        }
                    }
                }
                let impedances = c.star(i, &arms)?;
                let hv_bus = arms[0][0] as i64;
                let vn_bus = c.known_bus("trafo3w", i, "hv_bus", hv_bus)?;
                let losses = loss_side.flatten().unwrap_or_else(|| c.losses());
                Some((windings?, tap, losses, arms, impedances, vn_bus))
            });
            let Some((windings, tap, losses, arms, impedances, vn_bus)) = star else { continue };
            let star = id("trafo3w_star", i);
            self.model.nodes.push(Node::new(star, Volts(vn_bus * 1e3)));
            let vn_hv = arms[0][2];
            for (((arm, values), z), windings) in ARMS.iter().zip(arms).zip(impedances).zip(windings) {
                let [bus, rating, vn, ..] = values;
                let mut tap = tap.filter(|t| t.side == arm.side);
                let mut v_star = vn_hv;
                if let Some(tap) = tap.as_mut().filter(|t| at_star.on(k) && t.percent != 0.0) {
                    // The same ratio and angle by the turns on the star node's side.
                    let ratio = tap.ratio();
                    v_star = vn_hv / math::abs(ratio);
                    (tap.percent, tap.ideal) = (0.0, math::arg(ratio).to_degrees());
                }
                let here = arm.side == losses;
                let p0 = if here { iron.or(k, 0.0) * 1e3 } else { 0.0 };
                let no_load = if here { i0.or(k, 0.0).abs() / 100.0 } else { 0.0 };
                let no_load = no_load.max(p0 / (rating * 1e6));
                let (z, inner) = if z.im > 0.0 {
                    (z, star)
                } else {
                    // At most one arm: the reactances of two arms add up to a pair's.
                    let rest = (z.im - ARM_X / rating) * (v_star * v_star);
                    self.behind_a_line(i, on, vn_bus, rest);
                    if no_load > 0.0 {
                        self.losses_at_star(i, on, p0, no_load * rating, v_star);
                    }
                    (Complex64::new(z.re, ARM_X / rating), id("trafo3w_aux", i))
                };
                let (resistance, reactance) = ((z.re * rating).max(0.0), z.im * rating);
                let hv = arm.side == WindingSide::Hv;
                let bus = bus as i64;
                let end = self.closed("trafo3w", i, bus, on);
                let (from, to) = if hv { (bus, inner) } else { (inner, bus) };
                let mut t = blank(id(arm.key, i), from, to, windings);
                let (u1, u2) = if hv { (vn_hv, v_star) } else { (v_star, vn) };
                (t.u1, t.u2, t.sn) = (Volts(u1 * 1e3), Volts(u2 * 1e3), VoltAmperes(rating * 1e6));
                (t.uk, t.pk) = (math::hypot(resistance, reactance), Watts(resistance * rating * 1e6));
                (t.p0, t.i0) = (Watts(p0), no_load);
                (t.from_status, t.to_status) = if hv { (end, on) } else { (on, end) };
                if let Some(tap) = tap {
                    tap.apply(&mut t, if hv { Side::From } else { Side::To }, vn);
                }
                self.model.transformers.push(t);
            }
        }
        self.without_shift();
    }

    /// The impedances of the arms in per unit of 1 MVA, from the pairs hv-mv, mv-lv and hv-lv.
    fn star(&mut self, i: i64, arms: &[[f64; 5]; 3]) -> Option<[Complex64; 3]> {
        let [[_, hv, ..], [mv_bus, mv, ..], [lv_bus, lv, ..]] = *arms;
        let low = [mv_bus, lv_bus, lv_bus];
        let mut pairs = [Complex64::new(0.0, 0.0); 3];
        let ratings = [hv.min(mv), mv.min(lv), hv.min(lv)];
        for (n, pair) in pairs.iter_mut().enumerate() {
            let [.., vk, vkr] = arms.get(n).copied()?;
            let (rating, low, arm) = (*ratings.get(n)?, *low.get(n)?, ARMS.get(n)?);
            let (vk, vkr) = (vk / 100.0, vkr / 100.0);
            if !(rating > 0.0 && 0.0 <= vkr && vkr < vk) {
                self.problem(
                    ("trafo3w", i),
                    arm.vk,
                    "short_circuit_voltage",
                    format!("trafo3w {i}: {} and {} give no reactance", arm.vk, arm.vkr),
                    "give vk_percent above vkr_percent, vkr_percent of at least 0, ratings above 0",
                );
                return None;
            }
            let mut z = Complex64::new(vkr, (vk * vk - vkr * vkr).sqrt());
            if let Some(fault) = self.fault {
                z *= fault.k_t(self.vn_kv(low as i64).unwrap_or(f64::INFINITY), z.im);
            }
            *pair = z / rating;
        }
        let [hm, ml, hl] = pairs;
        let arms = [(hm + hl - ml) / 2.0, (hm + ml - hl) / 2.0, (ml + hl - hm) / 2.0];
        if arms.iter().any(|z| z.re < -1e-12) {
            self.problem(
                ("trafo3w", i),
                "vkr_hv_percent",
                "negative_resistance",
                format!("trafo3w {i}: the star equivalent has a negative resistance"),
                "check vkr_hv_percent, vkr_mv_percent and vkr_lv_percent",
            );
        }
        Some(arms)
    }

    /// A node beside the star node behind a line of reactance `x` (which may be negative).
    fn behind_a_line(&mut self, i: i64, on: bool, vn_kv: f64, x: f64) {
        let (star, inner) = (id("trafo3w_star", i), id("trafo3w_aux", i));
        self.model.nodes.push(Node::new(inner, Volts(vn_kv * 1e3)));
        let seq = SequenceParameters {
            x1: Ohms(x),
            r0: Some(Ohms(0.0)),
            x0: Some(Ohms(x)),
            ..SequenceParameters::default()
        };
        let mut line = Line::with_sequence(id("trafo3w_line", i), star, inner, seq);
        line.length = Some(Meters(0.0));
        (line.from_status, line.to_status) = (on, on);
        self.model.lines.push(line);
    }

    /// Shunts that move half the magnetising branch of the arm behind the line back to the
    /// star node: `p0` in W and `s0` in MVA at `v` in kV.
    fn losses_at_star(&mut self, i: i64, on: bool, p0: f64, s0: f64, v: f64) {
        let volts = v * 1e3;
        let g = p0 / (volts * volts) / 2.0;
        let y = s0 / (v * v) / 2.0;
        let b = -(y * y - g * g).max(0.0).sqrt();
        for (key, node, sign) in
            [("trafo3w_shunt", "trafo3w_star", 1.0), ("trafo3w_aux_shunt", "trafo3w_aux", -1.0)]
        {
            let mut s = shunt(id(key, i), id(node, i), on, sign * g, sign * b);
            (s.g0, s.b0) = (Some(s.g1), Some(s.b1));
            self.model.shunts.push(s);
        }
    }
}

/// A transformer without data.
fn blank(id: i64, from: i64, to: i64, (hv, lv, clock, shift_deg): Windings) -> Transformer {
    Transformer {
        id,
        from,
        to,
        from_status: true,
        to_status: true,
        u1: Volts(0.0),
        u2: Volts(0.0),
        sn: VoltAmperes(0.0),
        uk: 0.0,
        pk: Watts(0.0),
        i0: 0.0,
        p0: Watts(0.0),
        winding_from: hv,
        winding_to: lv,
        clock,
        shift_deg,
        tap: None,
        earthing_from: crate::model::Impedance::SOLID,
        earthing_to: crate::model::Impedance::SOLID,
        thermal: None,
    }
}
