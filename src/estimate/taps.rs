//! Tap positions as unknowns of the state estimate.
//!
//! One continuous position per transformer, shared by its phases, bounded by its range and
//! rounded to the nearest step afterwards (Stieners, Numair & Vanin 2026, *Scalable
//! Transformer Tap Estimation for Realistic MV/LV Distribution Networks*, arXiv 2612.06052,
//! §2.2.2, eqs. 17, 20 and 21).
//!
//! A two-winding transformer's admittance depends on its in-phase tap only through the tapped
//! winding's voltage `u(p) = u_n + s(p)`, and each entry between pins `l` and `m` scales as
//! `1/(u_l·u_m)`: the impedances are per unit of the winding voltages. So
//! `Y(p) = D(p)·(Y₀ − E)·D(p) + E`, with `Y₀` the stamp at the given position `p₀`, `D` the
//! diagonal of `f(p) = u(p₀)/u(p)` on the tapped side's phase and star pins and 1 elsewhere,
//! and `E` the star point's earthing admittance, which the tap leaves alone. Kirchhoff's law at
//! a pin of the stamp becomes the static law plus `Σ a_lm·(f^k − 1)·v_m`, `k` the number of
//! tapped pins of the entry: bilinear in `f` and the voltages.

use super::forms::Lin;
use crate::error::Problem;
use crate::model::{ElementKind, Id, Measurement, Model, Side};
use crate::network::{Network, Pin, Port};
use num_complex::Complex64 as C;

/// An estimated tap: its transformer's id, its unknown and its prior.
#[derive(Clone, Debug)]
pub(crate) struct TapVar {
    pub id: Id,
    /// The position's unknown.
    pub var: usize,
    /// The given position, the lowest and the highest.
    pub given: f64,
    pub low: f64,
    pub high: f64,
    /// Standard deviation of the prior at the given position (positions).
    pub prior: f64,
    /// `u_n + s(p)` is `base + slope·p`; `u(p₀)` is `at_given`.
    base: f64,
    slope: f64,
    at_given: f64,
}

impl TapVar {
    /// `f(p) = u(p₀)/u(p)` and its derivative.
    pub fn factor(&self, p: f64) -> (f64, f64) {
        let u = self.base + self.slope * p;
        (self.at_given / u, -self.at_given * self.slope / (u * u))
    }
}

/// `f^k` for the number of tapped pins `k` of an entry (1 or 2).
pub(crate) fn power(f: f64, k: i32) -> f64 {
    if k == 2 { f * f } else { f }
}

/// `d(f^k)/df`.
pub(crate) fn power_slope(f: f64, k: i32) -> f64 {
    if k == 2 { 2.0 * f } else { 1.0 }
}

/// A Kirchhoff term of a tap: at free pin `row`, `coef·(f^k − 1)·x[var]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TapTerm {
    pub row: usize,
    pub var: usize,
    pub coef: C,
    pub k: i32,
    pub tap: usize,
}

/// The transformers whose taps are estimated: `None` every transformer that can be, `Some`
/// exactly these, each refused with the reason it cannot be.
pub(crate) fn select(
    model: &Model,
    net: &Network,
    wanted: Option<&[Id]>,
) -> Result<Vec<usize>, Vec<Problem>> {
    let measured: std::collections::HashSet<Id> = model
        .measurements
        .iter()
        .filter_map(|m| match *m {
            Measurement::Power { element, .. } | Measurement::Current { element, .. } => Some(element),
            Measurement::Voltage { .. } => None,
        })
        .collect();
    let why = |k: usize| -> Option<(&'static str, &'static str, &'static str)> {
        let t = &model.transformers[k];
        let Some(tap) = t.tap else {
            return Some(("no_tap", "has no tap changer", "give it a tap, or leave it out"));
        };
        if tap.min == tap.max {
            return Some(("no_tap", "has a tap without range", "give the tap's min and max positions"));
        }
        if tap.angle_deg != 0.0 {
            return Some((
                "phase_shifter",
                "has a phase-shifting tap, which the estimate does not cover",
                "give its position, or leave it out",
            ));
        }
        if t.winding_from.zigzag() || t.winding_to.zigzag() {
            return Some((
                "zigzag",
                "has a zigzag winding, which the estimate does not cover",
                "leave it out",
            ));
        }
        if measured.contains(&t.id) {
            return Some((
                "measured_flow",
                "has a measured power or current, which ties the estimate to its given tap",
                "leave it out (a metered transformer's tap is usually telemetered), or drop the measurement",
            ));
        }
        let stamp = net.transformer_stamps.get(k).copied().flatten().and_then(|s| net.stamps.get(s));
        if stamp.is_none_or(|s| s.pins.contains(&Pin::Open)) {
            return Some((
                "open_side",
                "is not energized on both sides",
                "close both sides, or leave it out",
            ));
        }
        None
    };
    match wanted {
        None => Ok((0..model.transformers.len()).filter(|&k| why(k).is_none()).collect()),
        Some(ids) => {
            let mut out = Vec::new();
            let mut problems = Vec::new();
            for &id in ids {
                let Some(k) = model.transformers.iter().position(|t| t.id == id) else {
                    problems.push(Problem::new(
                        ElementKind::Transformer,
                        Some(id),
                        None,
                        "unknown_transformer",
                        format!("transformer {id} does not exist"),
                        "name a transformer of the grid",
                    ));
                    continue;
                };
                match why(k) {
                    Some((code, what, fix)) => problems.push(Problem::new(
                        ElementKind::Transformer,
                        Some(id),
                        Some("tap"),
                        code,
                        format!("transformer {id} {what}"),
                        fix,
                    )),
                    None if !out.contains(&k) => out.push(k),
                    None => {}
                }
            }
            if problems.is_empty() { Ok(out) } else { Err(problems) }
        }
    }
}

/// The unknown and Kirchhoff terms of transformer `k`'s tap; `pin` gives a pin's linear form
/// over the unknowns.
pub(crate) fn terms(
    model: &Model,
    net: &Network,
    k: usize,
    var: usize,
    tap: usize,
    pin: &dyn Fn(Pin) -> Lin,
) -> (TapVar, Vec<TapTerm>) {
    let t = &model.transformers[k];
    let tp = t.tap.unwrap_or_else(|| unreachable!("selected transformers have a tap"));
    let u_n = match tp.side {
        Side::From => t.u1.0,
        Side::To => t.u2.0,
    };
    let direction = if tp.max < tp.min { -1.0 } else { 1.0 };
    let slope = direction * tp.size.0;
    let base = u_n - slope * f64::from(tp.nom);
    let given = f64::from(tp.pos);
    let (low, high) = (f64::from(tp.min.min(tp.max)), f64::from(tp.min.max(tp.max)));
    let v = TapVar {
        id: t.id,
        var,
        given,
        low,
        high,
        prior: ((high - low) / 2.0).max(1.0),
        base,
        slope,
        at_given: base + slope * given,
    };
    let mut out = Vec::new();
    let Some(s) = net.transformer_stamps.get(k).copied().flatten().and_then(|s| net.stamps.get(s)) else {
        return (v, out);
    };
    // Side of each pin: a conductor's own, an internal pin (star point, earth) that of the
    // conductor before it.
    let mut side = Side::From;
    let tapped: Vec<bool> = s
        .ports
        .iter()
        .map(|p| {
            if let Port::Conductor { side: ps, .. } = *p {
                side = ps;
            }
            side == tp.side
        })
        .collect();
    // The star point's earthing admittance: an internal pin followed by its earth pin.
    let m = s.pins.len();
    let mut earthing = vec![C::new(0.0, 0.0); m];
    for i in 0..m.saturating_sub(1) {
        if s.pins[i + 1] == Pin::Earth && s.ports[i + 1] == Port::Internal && s.pins[i] != Pin::Earth {
            earthing[i] = -s.y.get(i, i + 1);
        }
    }
    for (l, &pl) in s.pins.iter().enumerate() {
        let Pin::Free(row) = pl else { continue };
        for (c, &pc) in s.pins.iter().enumerate() {
            let power = i32::from(tapped[l]) + i32::from(tapped[c]);
            let a = s.y.get(l, c) - if l == c { earthing[l] } else { C::new(0.0, 0.0) };
            if power == 0 || a == C::new(0.0, 0.0) {
                continue;
            }
            out.extend(pin(pc).into_iter().map(|(var, coef)| TapTerm {
                row,
                var,
                coef: a * coef,
                k: power,
                tap,
            }));
        }
    }
    (v, out)
}

/// Estimated taps: one row per transformer whose tap was estimated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TapTable {
    /// Transformer id.
    pub id: Vec<Id>,
    /// The position before the estimate.
    pub given: Vec<i32>,
    /// The continuous estimate of the position.
    pub estimated: Vec<f64>,
    /// Its standard deviation (positions).
    pub sigma: Vec<f64>,
    /// Whether the measurements determine the tap: they shrink its standard deviation below
    /// half the prior's (half its range, at least one position).
    pub observable: Vec<bool>,
    /// Whether the estimate reached the end of the tap's range.
    pub at_limit: Vec<bool>,
    /// The position the estimate's tables use: the nearest one to the estimate if observable,
    /// else the given one.
    pub position: Vec<i32>,
}

impl TapTable {
    /// The table of `taps` estimated at `estimated` with standard deviations `sigma`.
    pub(crate) fn of(taps: &[TapVar], estimated: &[f64], sigma: &[f64]) -> TapTable {
        let mut table = TapTable::default();
        for ((t, &p), &sigma) in taps.iter().zip(estimated).zip(sigma) {
            let observable = sigma < t.prior / 2.0;
            let position = if observable { p.round().clamp(t.low, t.high) } else { t.given };
            table.id.push(t.id);
            table.given.push(t.given as i32);
            table.estimated.push(p);
            table.sigma.push(sigma);
            table.observable.push(observable);
            table.at_limit.push(p <= t.low + 1e-6 || p >= t.high - 1e-6);
            table.position.push(position as i32);
        }
        table
    }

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
    /// The row of transformer `id`.
    #[must_use]
    pub fn row(&self, id: Id) -> Option<usize> {
        self.id.iter().position(|&x| x == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid;
    use crate::network::{self, Mode};

    /// A transformer between two lines' far ends, so all its pins are free.
    fn grid(windings: (&str, &str), side: &str, earthing: &str, pos: i32) -> Grid {
        Grid::from_json(&format!(
            r#"{{"nodes": [{{"id": 1, "u_rated_v": 20000}}, {{"id": 2, "u_rated_v": 20000}},
                {{"id": 3, "u_rated_v": 400}}, {{"id": 4, "u_rated_v": 400}}],
              "sources": [{{"id": 10, "node": 1}}],
              "lines": [{{"id": 30, "from": 1, "to": 2, "sequence": {{"r1_ohm": 0.4, "x1_ohm": 0.3, "r0_ohm": 1.2, "x0_ohm": 0.9}}}},
                {{"id": 31, "from": 3, "to": 4, "sequence": {{"r1_ohm": 0.06, "x1_ohm": 0.02, "r0_ohm": 0.2, "x0_ohm": 0.08}}}}],
              "transformers": [{{"id": 20, "from": 2, "to": 3, "u1_v": 20000, "u2_v": 400, "sn_va": 400000,
                "uk": 0.04, "pk_w": 4600, "i0": 0.003, "p0_w": 600, "winding_from": "{}", "winding_to": "{}",
                "clock": {}, {earthing}
                "tap": {{"side": "{side}", "pos": {pos}, "min": -3, "max": 3, "size_v": {}}}}}],
              "loads": [{{"id": 40, "node": 4, "p_w": 1000}}]}}"#,
            windings.0,
            windings.1,
            if windings.0 == windings.1 || (windings.0 != "d" && windings.1 != "d") { 0 } else { 5 },
            if side == "from" { 500 } else { 10 },
        ))
        .unwrap()
    }

    /// The stamp's currents at the next position, from the terms at the given one, against
    /// the stamp rebuilt there.
    #[test]
    fn terms_match_a_rebuilt_stamp() {
        let cases = [
            (("d", "yn"), "from", "", Mode::Symmetric),
            (("d", "yn"), "from", "", Mode::Asymmetric),
            (("yn", "yn"), "to", r#""earthing_to": {"r_ohm": 3, "x_ohm": 1},"#, Mode::Asymmetric),
            (("y", "yn"), "from", r#""earthing_to": {"r_ohm": 0.5, "x_ohm": 0},"#, Mode::Asymmetric),
        ];
        for (windings, side, earthing, mode) in cases {
            let (g0, g1) = (grid(windings, side, earthing, 1), grid(windings, side, earthing, 2));
            let net0 = network::build(&g0.inner.model, &g0.inner.topology, mode).unwrap();
            let net1 = network::build(&g1.inner.model, &g1.inner.topology, mode).unwrap();
            let pin = |p: Pin| match p {
                Pin::Free(i) => vec![(2 * i, C::new(1.0, 0.0)), (2 * i + 1, C::new(0.0, 1.0))],
                _ => Vec::new(),
            };
            let free = net0.free_base.len();
            let x: Vec<f64> = (0..2 * free).map(|k| ((k * 37 % 11) as f64 - 5.0) / 7.0).collect();
            let (v, terms) = terms(&g0.inner.model, &net0, 0, 2 * free, 0, &pin);
            assert!(!terms.is_empty());
            let (f, _) = v.factor(2.0);
            let (s0, s1) = (
                &net0.stamps[net0.transformer_stamps[0].unwrap()],
                &net1.stamps[net1.transformer_stamps[0].unwrap()],
            );
            let current = |s: &crate::network::Stamp| {
                let mut out = vec![C::new(0.0, 0.0); free];
                for (l, &pl) in s.pins.iter().enumerate() {
                    let Pin::Free(r) = pl else { continue };
                    for (c, &pc) in s.pins.iter().enumerate() {
                        for (var, coef) in pin(pc) {
                            out[r] += s.y.get(l, c) * coef * x[var];
                        }
                    }
                }
                out
            };
            let mut ours = current(s0);
            for t in &terms {
                ours[t.row] += t.coef * ((power(f, t.k) - 1.0) * x[t.var]);
            }
            let theirs = current(s1);
            let scale = theirs.iter().map(|c| c.norm_sqr().sqrt()).fold(0.0, f64::max);
            for (a, b) in ours.iter().zip(&theirs) {
                assert!(
                    (a - b).norm_sqr().sqrt() <= 1e-12 * scale,
                    "{windings:?} {side} {mode:?}: {a} vs {b}"
                );
            }
            // The derivative of f against a difference quotient.
            let (f0, df) = v.factor(1.3);
            let h = 1e-6;
            assert!(((v.factor(1.3 + h).0 - f0) / h - df).abs() < 1e-6);
        }
    }
}
