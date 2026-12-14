//! Grid-code control of generators: fixed cos φ, cos φ(P), Q(U) and P(U).
//!
//! The four steady-state modes of EN 50549-1:2019, §4.7.2 (reactive power) and §4.7.3
//! (voltage-related active power reduction); the simplified cos φ(P) curve uses
//! VDE-AR-N 4105:2018-11, §5.7.2. Q(U) includes VDE-AR-N 4105:2026-03, §5.7.2.4, Fig. 7. Fixed cos φ and cos φ(P) depend on the active
//! power only and are applied once per scenario to the injection powers. Q(U) and P(U) depend
//! on the generator's voltage `U = (1/m)·Σ_k |u_k|/u_n,k`, the mean over its `m` connections:
//! the voltage across each connection (phase to neutral for a wye with neutral), as the inverter
//! measures it at its own terminals. They are evaluated from the iterate inside both solvers, so
//! a converged voltage satisfies them.
//!
//! Powers are per unit and consumed, as everywhere in the network: a generator producing `P`
//! and `Q` has `s = −P − jQ`.

use super::{Injection, Network, Pin, S_BASE, hold};
use crate::math;
use crate::model::{Control as ModelControl, Excitation};
use crate::solve::Case;
use num_complex::Complex64 as C;

/// Threshold in VA for the simplified cos φ(P) curve.
const SMALL_UNIT_VA: f64 = 4600.0;

/// A control in the network, per unit.
#[derive(Clone, Debug)]
pub(crate) enum Kind {
    /// `Q = sign·P·tan φ`.
    CosPhi { tan: f64 },
    /// cos φ from `P/sn`, then `Q = sign·P·tan φ`.
    CosPhiP { points: Option<Vec<[f64; 2]>>, sign: f64 },
    /// `Q/sn` from `U`.
    QU { points: Vec<[f64; 2]>, watt_priority: bool },
    /// `P = P_available·factor(U)` while feeding in.
    PU { start: f64, end: f64 },
}

/// The control of one generator.
#[derive(Clone, Debug)]
pub(crate) struct Control {
    pub kind: Kind,
    /// Its injections.
    pub injections: core::ops::Range<usize>,
    /// Its appliance index.
    pub appliance: usize,
    /// Prepared per-unit rating per connection.
    base_share: f64,
    /// Grid rating in VA.
    sn: f64,
    /// Model generator index, including disconnected generators.
    generator: usize,
    /// Connections sharing the rating (three for a symmetric solve).
    count: f64,
}

/// VDE-AR-N 4105:2026-03 §5.7.2.4, Fig. 7, with the reactive limit relative to VA.
fn vde_points(q: f64) -> [[f64; 2]; 4] {
    [[0.93, q], [0.97, 0.0], [1.03, 0.0], [1.07, -q]]
}

impl Control {
    /// An absolute limit replaces the normalized VDE curve for this scenario only.
    /// The VA limit for watt priority remains independent (IEEE 1459-2010 §3.1.1.4).
    fn reactive(&self, case: &Case, points: &[[f64; 2]], priority: bool, u: f64, own: &[C]) -> Dispatch {
        let custom;
        let points = if let Some(&q) = case.q_max_var.get(self.generator).filter(|q| **q > 0.0) {
            custom = vde_points(q / self.override_va(case).unwrap_or(self.sn));
            &custom[..]
        } else {
            points
        };
        dispatch(points, priority, u, self.share(case), own)
    }

    fn override_va(&self, case: &Case) -> Option<f64> {
        case.sn_va.get(self.generator).copied().filter(|x| *x > 0.0)
    }

    /// Per-unit rating per connection (IEEE 1459-2010 §3.1.1.4).
    fn share(&self, case: &Case) -> f64 {
        self.override_va(case).map_or(self.base_share, |sn| sn / S_BASE / self.count)
    }

    /// Simplified cos φ(P) example from VDE-AR-N 4105:2018-11 §5.7.2.
    fn power_curve<'a>(&self, case: &Case, points: Option<&'a [[f64; 2]]>) -> &'a [[f64; 2]] {
        points.unwrap_or_else(|| {
            if self.override_va(case).unwrap_or(self.sn) <= SMALL_UNIT_VA {
                &[[0.0, 1.0], [0.5, 1.0], [1.0, 0.95]]
            } else {
                &[[0.0, 1.0], [0.5, 1.0], [1.0, 0.90]]
            }
        })
    }

    /// The network form of a model control; `sn` in VA (validated to exist where needed).
    pub fn new(
        control: &ModelControl,
        sn: Option<f64>,
        generator: usize,
        injections: core::ops::Range<usize>,
        appliance: usize,
        per_phase: bool,
    ) -> Option<Control> {
        let sn = sn.unwrap_or(0.0);
        let count = if per_phase { 3 } else { injections.len().max(1) };
        let sign = |e: Excitation| if e == Excitation::Over { 1.0 } else { -1.0 };
        let kind = match control {
            ModelControl::CosPhi { cos_phi, excitation } => {
                Kind::CosPhi { tan: sign(*excitation) * tan(*cos_phi) }
            }
            ModelControl::CosPhiP { points, excitation } => {
                Kind::CosPhiP { points: points.clone(), sign: sign(*excitation) }
            }
            ModelControl::Vde4105Qu { q_max_var, watt_priority } => {
                let q = q_max_var / sn;
                Kind::QU { watt_priority: *watt_priority, points: vde_points(q).to_vec() }
            }
            ModelControl::QU { points, watt_priority } => {
                Kind::QU { points: points.clone(), watt_priority: *watt_priority }
            }
            ModelControl::PU { start_pu, end_pu } => Kind::PU { start: *start_pu, end: *end_pu },
            // Held by the solver, see `network::hold`.
            ModelControl::Voltage { .. } => return None,
        };
        Some(Control {
            kind,
            injections,
            appliance,
            base_share: sn / S_BASE / count as f64,
            sn,
            generator,
            count: count as f64,
        })
    }

    /// Whether the control depends on the voltage.
    pub fn dynamic(&self) -> bool {
        matches!(self.kind, Kind::QU { .. } | Kind::PU { .. })
    }
}

fn tan(cos_phi: f64) -> f64 {
    (1.0 - cos_phi * cos_phi).max(0.0).sqrt() / cos_phi
}

/// A piecewise-linear characteristic at `x`: value, slope and whether `x` lies at or beyond
/// an end point (the value is constant there).
pub(crate) fn curve(points: &[[f64; 2]], x: f64) -> (f64, f64, bool) {
    let (Some(first), Some(last)) = (points.first(), points.last()) else { return (0.0, 0.0, false) };
    if x <= first[0] {
        return (first[1], 0.0, true);
    }
    if x >= last[0] {
        return (last[1], 0.0, true);
    }
    for (a, b) in points.iter().zip(points.iter().skip(1)) {
        if x < b[0] {
            let slope = (b[1] - a[1]) / (b[0] - a[0]);
            return (a[1] + slope * (x - a[0]), slope, false);
        }
    }
    (last[1], 0.0, true)
}

/// P(U): the share of the available power delivered, its slope, and whether it is reduced.
fn reduction(start: f64, end: f64, u: f64) -> (f64, f64, bool) {
    if u <= start {
        (1.0, 0.0, false)
    } else if u >= end {
        (0.0, 0.0, true)
    } else {
        ((end - u) / (end - start), -1.0 / (end - start), true)
    }
}

/// Whether a generator with the injection powers `own` (consumed form) feeds in on balance.
fn feeds_in(own: &[C]) -> bool {
    own.iter().map(|x| x.re).sum::<f64>() < 0.0
}

pub(super) fn across(inj: &Injection, v: &[C], fixed: &[C]) -> C {
    crate::solve::pin_voltage(inj.from, v, fixed) - crate::solve::pin_voltage(inj.to, v, fixed)
}

/// The control voltage: mean of `|u_k|/u_n,k` over the generator's connections.
fn voltage(net: &Network, c: &Control, v: &[C], fixed: &[C]) -> f64 {
    let injections = net.injections.get(c.injections.clone()).unwrap_or_default();
    let sum: f64 = injections.iter().map(|inj| math::abs(across(inj, v, fixed)) / inj.vn).sum();
    sum / injections.len().max(1) as f64
}

/// Set the reactive power of fixed cos φ and cos φ(P) generators from their active power in
/// the scenario.
pub(crate) fn apply_p_controls(net: &Network, case: &mut Case) {
    for c in net.controls.iter().filter(|c| !c.dynamic()) {
        let Some(own) = case.s.get(c.injections.clone()) else { continue };
        let tan = match &c.kind {
            Kind::CosPhi { tan } => *tan,
            Kind::CosPhiP { points, sign } => {
                let points = c.power_curve(case, points.as_deref());
                let produced: f64 = own.iter().map(|x| -x.re).sum();
                let rated = c.share(case) * own.len() as f64;
                let x = if rated > 0.0 { produced / rated } else { 0.0 };
                sign * tan(curve(points, x).0)
            }
            Kind::QU { .. } | Kind::PU { .. } => continue,
        };
        let Some(own) = case.s.get_mut(c.injections.clone()) else { continue };
        for x in own {
            // Produced Q = tan·P; consumed form s = −P − jQ.
            x.im = x.re * tan;
        }
    }
}

/// Whether any generator's power depends on the state.
pub(crate) fn has_dynamic(net: &Network) -> bool {
    !net.holds.is_empty() || net.controls.iter().any(Control::dynamic)
}

/// Per-connection Q(U) operating point. For sinusoidal power IEEE Std 1459-2010
/// §3.1.1.4 gives S² = P² + Q². Watt priority preserves active phase proportions
/// up to the first VA limit. The largest |P| leaves the least room for common Q.
/// On a clipped segment Q is constant in U, so its voltage derivative is zero.
struct Dispatch {
    factor: f64,
    q: f64,
    slope: f64,
    limited: bool,
}

fn dispatch(points: &[[f64; 2]], priority: bool, u: f64, share: f64, own: &[C]) -> Dispatch {
    let (value, slope, endpoint) = curve(points, u);
    let mut op = Dispatch { factor: 1.0, q: value * share, slope: slope * share, limited: endpoint };
    if priority {
        let peak = own.iter().map(|x| x.re.abs()).fold(0.0, f64::max);
        if peak >= share {
            if peak > 0.0 {
                op.factor = share / peak;
            }
            op.q = 0.0;
            op.slope = 0.0;
            op.limited = true;
        } else {
            // Difference of squares in normalized units avoids overflow near large ratings.
            let r = peak / share;
            let cap = share * ((1.0 - r) * (1.0 + r)).sqrt();
            if op.q.abs() >= cap {
                op.q = cap.copysign(op.q);
                op.slope = 0.0;
                op.limited = true;
            }
        }
    }
    op
}

/// The injection powers at the state `v`: the scenario with Q(U), P(U) and the reactive powers of
/// held voltages applied.
pub(crate) fn effective(net: &Network, case: &Case, v: &[C], out: &mut Vec<C>) {
    let (s, on, fixed) = (&case.s, &case.status, &case.fixed);
    out.clear();
    out.extend_from_slice(s);
    hold::apply(net, on, v, out, |_, _| {});
    for c in net.controls.iter().filter(|c| c.dynamic()) {
        if !on.get(c.appliance).copied().unwrap_or(false) {
            continue;
        }
        let u = voltage(net, c, v, fixed);
        let Some(own) = out.get_mut(c.injections.clone()) else { continue };
        match &c.kind {
            Kind::QU { points, watt_priority } => {
                let op = c.reactive(case, points, *watt_priority, u, own);
                for x in own {
                    x.re *= op.factor;
                    x.im = -op.q;
                }
            }
            Kind::PU { start, end } if feeds_in(own) => {
                let r = reduction(*start, *end, u).0;
                for x in own {
                    x.re *= r;
                }
            }
            Kind::PU { .. } | Kind::CosPhi { .. } | Kind::CosPhiP { .. } => {}
        }
    }
}

/// Free pins a connection touches, with the sign of its across-voltage.
pub(super) fn signed_pins(inj: &Injection) -> impl Iterator<Item = (usize, f64)> {
    [(inj.from, 1.0), (inj.to, -1.0)].into_iter().filter_map(|(p, s)| match p {
        Pin::Free(i) => Some((i, s)),
        _ => None,
    })
}

/// The Jacobian blocks the voltage-dependent controls add, in a fixed order: for every
/// controlled pair of connections `(j, k)` of one generator, the free pins of `j` (rows)
/// against those of `k` (columns).
pub(crate) fn pattern(net: &Network, out: &mut Vec<(usize, usize)>) {
    for c in net.controls.iter().filter(|c| c.dynamic()) {
        let own = net.injections.get(c.injections.clone()).unwrap_or_default();
        for j in own {
            for k in own {
                for (r, _) in signed_pins(j) {
                    for (col, _) in signed_pins(k) {
                        out.push((r, col));
                    }
                }
            }
        }
    }
}

/// Real 2×2 blocks of `∂F/∂V` from the controls, in the order of [`pattern`].
///
/// A constant-power connection carries `I_j = conj(S_j(U))/ū_j`; through `U` it depends on
/// every connection `k` of its generator: `∂I_j/∂u_k = conj(S_j'(U))/ū_j·ū_k/(2m·u_n,k·|u_k|)`
/// and `∂I_j/∂ū_k = conj(S_j'(U))/ū_j·u_k/(2m·u_n,k·|u_k|)` (Wirtinger calculus:
/// Kreutz-Delgado 2009, arXiv:0906.4835, §4). The own term with `S_j` held is the ordinary
/// constant-power derivative of the effective power. At a kink the slope of the segment the
/// iterate lies on is used.
pub(crate) fn values(net: &Network, case: &Case, v: &[C], out: &mut Vec<f64>) {
    let (s, on, fixed) = (&case.s, &case.status, &case.fixed);
    for c in net.controls.iter().filter(|c| c.dynamic()) {
        let own = net.injections.get(c.injections.clone()).unwrap_or_default();
        let m = own.len().max(1) as f64;
        let active = on.get(c.appliance).copied().unwrap_or(false);
        let u = voltage(net, c, v, fixed);
        let powers = s.get(c.injections.clone()).unwrap_or_default();
        let feeds = feeds_in(powers);
        let q_slope = match &c.kind {
            Kind::QU { points, watt_priority } if active => {
                c.reactive(case, points, *watt_priority, u, powers).slope
            }
            _ => 0.0,
        };
        for (jdx, j) in own.iter().enumerate() {
            // dS_j/dU (consumed form).
            let ds = if active {
                match &c.kind {
                    Kind::QU { .. } => C::new(0.0, -q_slope),
                    Kind::PU { start, end } if feeds => {
                        let available = s.get(c.injections.start + jdx).map_or(0.0, |x| x.re);
                        C::new(available * reduction(*start, *end, u).1, 0.0)
                    }
                    Kind::PU { .. } | Kind::CosPhi { .. } | Kind::CosPhiP { .. } => C::new(0.0, 0.0),
                }
            } else {
                C::new(0.0, 0.0)
            };
            let uj = across(j, v, fixed);
            for k in own {
                let uk = across(k, v, fixed);
                let r = math::abs(uk);
                let (a, b) = if uj == C::new(0.0, 0.0) || r == 0.0 {
                    (C::new(0.0, 0.0), C::new(0.0, 0.0))
                } else {
                    let g = ds.conj() / uj.conj() / (2.0 * m * k.vn * r);
                    (g * uk.conj(), g * uk)
                };
                let (p, q) = (a + b, a - b);
                let block = [p.re, -q.im, p.im, q.re];
                for (_, rs) in signed_pins(j) {
                    for (_, cs) in signed_pins(k) {
                        out.extend(block.iter().map(|x| rs * cs * x));
                    }
                }
            }
        }
    }
}

/// Per appliance at the solved state: curtailed active power (W) and whether the control is
/// at a reactive limit or an end of its characteristic, or reduces P. `scale` turns per-phase into total power.
pub(crate) fn state(net: &Network, case: &Case, v: &[C], scale: f64) -> Vec<(f64, bool)> {
    let (s, on, fixed) = (&case.s, &case.status, &case.fixed);
    let mut out = vec![(0.0, false); net.appliances.len()];
    if !net.holds.is_empty() {
        hold::apply(net, on, v, &mut s.clone(), |appliance, limited| {
            if let Some(slot) = out.get_mut(appliance) {
                slot.1 = limited;
            }
        });
    }
    for c in &net.controls {
        let active = on.get(c.appliance).copied().unwrap_or(false);
        let Some(slot) = out.get_mut(c.appliance) else { continue };
        if !active {
            continue;
        }
        let own = s.get(c.injections.clone()).unwrap_or_default();
        *slot = match &c.kind {
            Kind::CosPhi { .. } => (0.0, false),
            Kind::PU { .. } if !feeds_in(own) => (0.0, false),
            Kind::CosPhiP { points, .. } => {
                let points = c.power_curve(case, points.as_deref());
                let produced: f64 = own.iter().map(|x| -x.re).sum();
                let rated = c.share(case) * own.len() as f64;
                let x = if rated > 0.0 { produced / rated } else { 0.0 };
                let at_end = points.last().is_some_and(|p| x >= p[0]);
                (0.0, at_end)
            }
            Kind::QU { points, watt_priority } => {
                let op = c.reactive(case, points, *watt_priority, voltage(net, c, v, fixed), own);
                let cut = if op.factor < 1.0 {
                    own.iter().map(|x| x.re.abs() * (1.0 - op.factor)).sum::<f64>() * S_BASE * scale
                } else {
                    0.0
                };
                (cut, op.limited)
            }
            Kind::PU { start, end } => {
                let (r, _, reduced) = reduction(*start, *end, voltage(net, c, v, fixed));
                let available: f64 = own.iter().map(|x| -x.re).sum();
                (available * (1.0 - r) * S_BASE * scale, reduced)
            }
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_is_linear_inside_and_constant_beyond() {
        let p = [[0.93, 0.4], [0.97, 0.0], [1.03, 0.0], [1.07, -0.4]];
        assert_eq!(curve(&p, 0.9), (0.4, 0.0, true));
        assert_eq!(curve(&p, 1.0), (0.0, 0.0, false));
        let (q, slope, end) = curve(&p, 1.05);
        assert!((q + 0.2).abs() < 1e-12 && (slope + 10.0).abs() < 1e-9 && !end);
        assert_eq!(curve(&p, 1.2), (-0.4, 0.0, true));
    }

    #[test]
    fn voltage_slope_tracks_available_headroom() {
        let points = [[0.9, 1.0], [1.1, -1.0]];
        let own = [C::new(-4.0, 0.0)];
        let at = |u| dispatch(&points, true, u, 5.0, &own);
        let free = at(1.02);
        let clipped = at(1.08);
        assert!(!free.limited && (free.q + 1.0).abs() < 1e-12);
        assert!(clipped.limited && (clipped.q + 3.0).abs() < 1e-12);
        for u in [0.92, 0.98, 1.02, 1.08] {
            let slope = (at(u + 1e-6).q - at(u - 1e-6).q) / 2e-6;
            assert!((at(u).slope - slope).abs() < 1e-7);
        }
        let near = dispatch(&points, true, 0.9, 1.0, &[C::new(1.0 - f64::EPSILON, 0.0)]);
        assert!(near.q > 0.0 && near.q < 1e-7 && near.limited);
    }

    #[test]
    fn reduction_is_linear_between_start_and_end() {
        assert_eq!(reduction(1.06, 1.1, 1.0), (1.0, 0.0, false));
        let (r, _, reduced) = reduction(1.06, 1.1, 1.08);
        assert!((r - 0.5).abs() < 1e-12 && reduced);
        assert_eq!(reduction(1.06, 1.1, 1.2).0, 0.0);
    }
}
