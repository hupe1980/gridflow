//! Generators that hold a voltage: the PV nodes of the grid.
//!
//! The generators at one connection point form a [`Hold`]. Its reactive power `Q`, per phase
//! connection, is an unknown of the solver beside the node voltages, as da Costa, Martins &
//! Pereira 1999 (IEEE TPWRS 14(4), 1320–1326) add it to the current-injection Newton. Its
//! equation is
//!
//! `φ = Q − clamp(Q − γ·(U − u_set), Q_min, Q_max) = 0`,
//!
//! with `U = (1/m)·Σ_k |u_k|/u_n,k` the mean over the `m` connections. A root either meets the
//! set point with `Q` inside the limits, or has `Q` at a limit and `U` on the side the limit
//! explains: the reactive limits as a mixed complementarity problem (Sundaresh & Rao 2014,
//! Electr. Power Syst. Res. 109, 45–53), in the clip form of Cheng & Dinavahi 2026
//! (arXiv:2611.39214, §II-B). Newton on this piecewise smooth equation takes the row of the
//! piece the iterate lies on, an active-set method that enters and leaves limits by itself
//! (Hintermüller, Ito & Kunisch 2002, SIAM J. Optim. 13(3), 865–888). Every `γ > 0` has the
//! same roots; the size of the node's admittance, the reactive power one per unit of voltage
//! takes, makes both pieces commensurate.
//!
//! `Q` is positive when produced; injections are consumed powers, `s = −P − jQ`.

use super::control::{across, signed_pins};
use super::{Injection, Network, Owner, Pin, Pins, S_BASE};
use crate::error::Error;
use crate::math;
use crate::model::{Control, Id, Load};
use num_complex::Complex64 as C;
use std::collections::{HashMap, VecDeque};
use std::f64::consts::{FRAC_PI_6, PI};

/// One generator of a [`Hold`].
#[derive(Clone, Debug)]
pub(crate) struct Member {
    pub id: Id,
    pub appliance: usize,
    pub injections: core::ops::Range<usize>,
    /// The grid's set point (per unit).
    pub set: f64,
    /// Reactive limits per phase connection (per unit).
    pub limits: [f64; 2],
    /// Its place in [`crate::solve::Case::set`].
    pub slot: usize,
    /// Voltage drop per reactive power of the hold (per unit of voltage per per-unit power
    /// per connection).
    pub slope: f64,
}

/// The generators that hold the voltage at one connection point.
#[derive(Clone, Debug)]
pub(crate) struct Hold {
    pub members: Vec<Member>,
    /// The same connections at the node whose voltage they hold, when not their own.
    pub sense: Vec<Injection>,
}

/// A hold in one case: the members that are on, as one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Target {
    set: f64,
    /// Voltage drop per reactive power `s`: the voltage held is `set − s·q`.
    slope: f64,
    limits: [f64; 2],
    /// `γ`: reactive power per per-unit voltage.
    gain: f64,
}

impl Target {
    /// The equation `φ` and whether it is the voltage's (not a limit's) at `q` and `u`. With a
    /// slope the voltage piece is `u − set + s·q`, the static characteristic of a static var
    /// compensator (Kundur 1994, §11.2.2, Figure 11.38).
    fn equation(&self, q: f64, u: f64) -> (f64, bool) {
        let [lo, hi] = self.limits;
        let off = u - self.set + self.slope * q;
        let wanted = q - self.gain * off;
        if wanted >= hi {
            (q - hi, false)
        } else if wanted <= lo {
            (q - lo, false)
        } else {
            (self.gain * off, true)
        }
    }
}

/// A hold's connections and the node it holds, if not its own.
type Key = (Vec<(Pin, Pin)>, Option<Id>);

/// Collects the holds of a network.
#[derive(Default)]
pub(crate) struct Collector {
    pub holds: Vec<Hold>,
    /// The hold at a connection point and the node it holds (`None`: its own).
    at: HashMap<Key, usize>,
    /// The first generator that holds each node: its hold, and whether from another node.
    held: HashMap<Id, (usize, Id, bool)>,
    members: usize,
}

impl Collector {
    /// Add the generator `l`, which holds `set`, with its injections `own` and, when it holds
    /// another node, the same connections there (`sense`). A problem when another generator
    /// already holds that node, at another connection point or from another node.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        injections: &[Injection],
        l: &Load,
        set: f64,
        own: core::ops::Range<usize>,
        sense: Vec<Injection>,
        u_rated: f64,
        appliance: usize,
        per_phase: bool,
    ) -> Option<crate::error::Problem> {
        let Some(Control::Voltage { q_min_var, q_max_var, node, slope_v_per_var, .. }) = l.control else {
            return None;
        };
        let count = if per_phase { 3 } else { own.len().max(1) } as f64;
        // `Δu = slope·Q/U_n` with `Q = q·S_BASE·count`.
        let slope = slope_v_per_var.map_or(0.0, |s| s * S_BASE * count / u_rated);
        let limit = |q: Option<f64>, open: f64| q.map_or(open, |q| q / S_BASE / count);
        let limits = [limit(q_min_var, f64::NEG_INFINITY), limit(q_max_var, f64::INFINITY)];
        let pins = injections.get(own.clone()).unwrap_or_default().iter().map(|i| (i.from, i.to)).collect();
        let member = Member { id: l.id, appliance, injections: own, set, limits, slot: self.members, slope };
        self.members += 1;
        let remote = node.filter(|&n| n != l.node);
        let next = self.holds.len();
        let at = *self.at.entry((pins, remote)).or_insert(next);
        let (first, other, from_afar) =
            *self.held.entry(remote.unwrap_or(l.node)).or_insert((at, l.id, remote.is_some()));
        if first != at && (from_afar || remote.is_some()) {
            return Some(crate::validate::shared_hold(l.id, remote.unwrap_or(l.node), other));
        }
        match self.holds.get_mut(at) {
            Some(hold) => hold.members.push(member),
            None => self.holds.push(Hold {
                members: vec![member],
                sense: if remote.is_some() { sense } else { Vec::new() },
            }),
        }
        None
    }
}

impl Hold {
    /// The connections of the hold (every member has the same).
    fn connections<'a>(&self, net: &'a Network) -> &'a [Injection] {
        self.members.first().and_then(|m| net.injections.get(m.injections.clone())).unwrap_or_default()
    }

    fn on<'a>(&'a self, status: &'a [bool]) -> impl Iterator<Item = &'a Member> {
        self.members.iter().filter(|m| status.get(m.appliance).copied().unwrap_or(false))
    }

    /// The connections whose voltage it holds: its own, or the same at another node.
    fn sensed<'a>(&'a self, net: &'a Network) -> &'a [Injection] {
        if self.sense.is_empty() { self.connections(net) } else { &self.sense }
    }

    /// The mean voltage over the connections it holds.
    fn voltage(&self, net: &Network, v: &[C], fixed: &[C]) -> f64 {
        let held = self.sensed(net);
        held.iter().map(|i| math::abs(across(i, v, fixed)) / i.vn).sum::<f64>() / held.len().max(1) as f64
    }
}

/// The set point of every member, in [`Member::slot`] order.
pub(crate) fn set_points(net: &Network) -> Vec<f64> {
    let mut out = vec![0.0; net.holds.iter().map(|h| h.members.len()).sum()];
    for m in net.holds.iter().flat_map(|h| &h.members) {
        if let Some(x) = out.get_mut(m.slot) {
            *x = m.set;
        }
    }
    out
}

/// Every hold with the generators that are on and the set points of a case.
///
/// # Errors
/// [`Error::Invalid`] when generators at one connection point hold different voltages.
pub(crate) fn targets(net: &Network, set: &[f64], on: &[bool]) -> Result<Vec<Target>, Error> {
    if net.holds.is_empty() {
        return Ok(Vec::new());
    }
    let mut diagonal = vec![C::new(0.0, 0.0); net.free_base.len()];
    for (&(r, c), y) in net.y_entries.iter().zip(&net.y_values) {
        if r == c {
            diagonal[r] += y;
        }
    }
    let mut problems = Vec::new();
    let mut out = Vec::with_capacity(net.holds.len());
    for hold in &net.holds {
        let own = hold.connections(net);
        let admittance: f64 = own.iter().flat_map(signed_pins).map(|(p, _)| math::abs(diagonal[p])).sum();
        let gain = (admittance / own.len().max(1) as f64).max(1e-6);
        let mut target = Target { set: 1.0, slope: 0.0, limits: [0.0, 0.0], gain };
        let mut first: Option<(Id, f64, f64)> = None;
        for m in hold.on(on) {
            let u = set.get(m.slot).copied().unwrap_or(m.set);
            let (id, agreed, slope) = *first.get_or_insert((m.id, u, m.slope));
            if u.total_cmp(&agreed).is_ne() {
                problems.push(crate::validate::conflict(m.id, u, id, agreed));
            }
            if m.slope.total_cmp(&slope).is_ne() {
                problems.push(crate::validate::conflicting_slopes(m.id, id));
            }
            (target.set, target.slope) = (agreed, slope);
            target.limits[0] += m.limits[0];
            target.limits[1] += m.limits[1];
        }
        out.push(target);
    }
    if problems.is_empty() { Ok(out) } else { Err(Error::Invalid(problems)) }
}

/// The equations `φ` at the state `x`.
pub(crate) fn equations<'a>(
    net: &'a Network,
    targets: &'a [Target],
    x: &'a [C],
    fixed: &'a [C],
) -> impl Iterator<Item = f64> + 'a {
    let n = net.free_base.len();
    net.holds.iter().zip(targets).enumerate().map(move |(g, (hold, target))| {
        target.equation(x.get(n + g).map_or(0.0, |q| q.re), hold.voltage(net, x, fixed)).0
    })
}

/// The voltages Newton starts from on a grid with holds: 1 pu at every node, turned by the
/// phase shifts on the way from a source (the flat start of Tinney & Hart 1967, IEEE TPAS
/// 86(11), 1449–1460). The state without loads, the start elsewhere, is no guide where the
/// charging of long lines turns it.
pub(crate) fn flat(pins: &Pins<'_>) -> Vec<C> {
    let model = pins.model;
    let topology = pins.topology;
    let of = |id: Id| topology.index.get(&id).and_then(|&i| topology.topo.get(i)).copied();
    let mut next: Vec<Vec<(usize, f64)>> = vec![Vec::new(); topology.count];
    let mut join = |from: Id, to: Id, on: bool, lag: f64| {
        if let (true, Some(a), Some(b)) = (on, of(from), of(to)) {
            next[a].push((b, -lag));
            next[b].push((a, lag));
        }
    };
    for l in &model.lines {
        join(l.from, l.to, l.from_status && l.to_status, 0.0);
    }
    for t in &model.transformers {
        let lag = f64::from(t.clock) * FRAC_PI_6 + t.turn();
        join(t.from, t.to, t.from_status && t.to_status, lag);
    }
    let mut angle: Vec<Option<f64>> = vec![None; topology.count];
    let mut queue = VecDeque::new();
    for s in model.sources.iter().filter(|s| s.status) {
        if let Some(t) = of(s.node)
            && angle[t].is_none()
        {
            angle[t] = Some(s.angle_rad);
            queue.push_back(t);
        }
    }
    while let Some(t) = queue.pop_front() {
        for &(to, shift) in &next[t] {
            if angle[to].is_none() {
                angle[to] = angle[t].map(|a| a + shift);
                queue.push_back(to);
            }
        }
    }
    let voltage = |owner: &Owner| {
        let Owner::Node(id, terminal) = *owner else { return C::new(0.0, 0.0) };
        let Some(phase) = terminal.phase_index() else { return C::new(0.0, 0.0) };
        let angle = of(id).and_then(|t| angle[t]).unwrap_or(0.0);
        math::polar(1.0, angle - 2.0 * PI / 3.0 * phase as f64)
    };
    pins.free_owner.iter().map(voltage).collect()
}

/// The reactive powers of a start: none, or the nearest limit.
pub(crate) fn start(targets: &[Target]) -> impl Iterator<Item = C> + '_ {
    targets.iter().map(|t| C::new(0f64.clamp(t.limits[0], t.limits[1]), 0.0))
}

/// The targets without their limits; None when none has a limit.
pub(crate) fn open(targets: &[Target]) -> Option<Vec<Target>> {
    let limits = [f64::NEG_INFINITY, f64::INFINITY];
    let limited = targets.iter().any(|t| t.limits.iter().any(|q| q.is_finite()));
    limited.then(|| targets.iter().map(|t| Target { limits, ..*t }).collect())
}

/// Whether the reactive powers of the state `x` of `n` pins keep all limits.
pub(crate) fn within(targets: &[Target], x: &[C], n: usize) -> bool {
    x.iter().skip(n).zip(targets).all(|(q, t)| (t.limits[0]..=t.limits[1]).contains(&q.re))
}

/// Bring the reactive powers of the state `x` of `n` pins within their limits: the last
/// Newton step may leave them outside by a rounding error.
pub(crate) fn clamp(targets: &[Target], x: &mut [C], n: usize) {
    for (q, t) in x.iter_mut().skip(n).zip(targets) {
        q.re = q.re.clamp(t.limits[0], t.limits[1]);
    }
}

/// The generators that are on in holds on the limit piece of their equation at the state `x`.
pub(crate) fn at_limit(net: &Network, targets: &[Target], on: &[bool], x: &[C], fixed: &[C]) -> Vec<Id> {
    let n = net.free_base.len();
    let mut out = Vec::new();
    for (g, (hold, target)) in net.holds.iter().zip(targets).enumerate() {
        let q = x.get(n + g).map_or(0.0, |q| q.re);
        if !target.equation(q, hold.voltage(net, x, fixed)).1 {
            out.extend(hold.on(on).map(|m| m.id));
        }
    }
    out
}

/// `value` of hold `g` in per unit of voltage.
pub(crate) fn as_voltage(targets: &[Target], g: usize, value: f64) -> f64 {
    targets.get(g).map_or(0.0, |t| value.abs() / t.gain)
}

/// Equal shares of `q`, each held within its own limits and the rest on the others.
fn shares(q: f64, limits: &[[f64; 2]]) -> Vec<f64> {
    // The shares are clamp(λ, limits) for the λ whose shares add up to `q`; the sum grows
    // linearly between limits.
    let sum = |level: f64| limits.iter().map(|l| level.clamp(l[0], l[1])).sum::<f64>();
    let mut ends: Vec<f64> = limits.iter().flatten().copied().filter(|x| x.is_finite()).collect();
    ends.sort_by(f64::total_cmp);
    let below = ends.iter().rev().copied().find(|&e| sum(e) <= q);
    let (from, moving) = match (below, ends.first()) {
        (Some(e), _) => (e, limits.iter().filter(|l| l[0] <= e && e < l[1]).count()),
        (None, Some(&e)) => (e, limits.iter().filter(|l| l[0] < e && e <= l[1]).count()),
        (None, None) => (0.0, limits.len()),
    };
    let level = if moving == 0 { from } else { from + (q - sum(from)) / moving as f64 };
    let mut out: Vec<f64> = limits.iter().map(|l| level.clamp(l[0], l[1])).collect();
    // Beyond every limit, as in a solve without limits: the rest in equal parts, so the
    // shares always add up to `q`.
    let [low, high] = [0, 1].map(|k| limits.iter().map(|l| l[k]).sum::<f64>());
    if !limits.is_empty() && !(low..=high).contains(&q) {
        let rest = (q - out.iter().sum::<f64>()) / limits.len() as f64;
        for x in &mut out {
            *x += rest;
        }
    }
    out
}

/// Write the reactive powers of the state `x` into the injection powers `s`, shared among
/// the generators that are on, and call `each` with the member's appliance and whether it is
/// at a limit.
pub(crate) fn apply(net: &Network, on: &[bool], x: &[C], s: &mut [C], mut each: impl FnMut(usize, bool)) {
    let n = net.free_base.len();
    for (g, hold) in net.holds.iter().enumerate() {
        let q = x.get(n + g).map_or(0.0, |q| q.re);
        let mut set = |m: &Member, q: f64| {
            for x in s.get_mut(m.injections.clone()).unwrap_or_default() {
                x.im = -q;
            }
            let near = |limit: f64| limit.is_finite() && (q - limit).abs() <= 1e-9 * limit.abs();
            each(m.appliance, near(m.limits[0]) || near(m.limits[1]));
        };
        if let [only] = hold.members.as_slice() {
            if on.get(only.appliance).copied().unwrap_or(false) {
                set(only, q);
            }
            continue;
        }
        let limits: Vec<[f64; 2]> = hold.on(on).map(|m| m.limits).collect();
        for (m, q) in hold.on(on).zip(shares(q, &limits)) {
            set(m, q);
        }
    }
}

/// The Jacobian entries of the holds in the real system of `2n` voltages and one reactive
/// power per hold: the current each `Q` drives, the voltage derivatives of each equation and
/// its diagonal. Every entry exists at and off a limit, so the pattern never changes.
pub(crate) fn pattern(net: &Network, out: &mut Vec<(usize, usize)>) {
    let n = net.free_base.len();
    for (g, hold) in net.holds.iter().enumerate() {
        let at = 2 * n + g;
        let local = hold.sense.is_empty();
        for (p, _) in hold.connections(net).iter().flat_map(signed_pins) {
            out.extend([(2 * p, at), (2 * p + 1, at)]);
            if local {
                out.extend([(at, 2 * p), (at, 2 * p + 1)]);
            }
        }
        for (p, _) in hold.sense.iter().flat_map(signed_pins) {
            out.extend([(at, 2 * p), (at, 2 * p + 1)]);
        }
        out.push((at, at));
    }
}

/// The values of [`pattern`] at the state `x`.
///
/// A connection carries `I = conj(s)/ū` with `conj(s) = −P + jQ`, so `∂I/∂Q = j/ū`; the
/// voltage equation has `∂U/∂(Re u_k, Im u_k) = (Re u_k, Im u_k)/(m·u_n,k·|u_k|)` over the `m`
/// connections it holds.
pub(crate) fn values(net: &Network, targets: &[Target], x: &[C], fixed: &[C], out: &mut Vec<f64>) {
    let n = net.free_base.len();
    for (g, (hold, target)) in net.holds.iter().zip(targets).enumerate() {
        let m = hold.sensed(net).len().max(1) as f64;
        let q = x.get(n + g).map_or(0.0, |q| q.re);
        let (_, holding) = target.equation(q, hold.voltage(net, x, fixed));
        let du = |i: &Injection| {
            let u = across(i, x, fixed);
            let r = math::abs(u);
            if r == 0.0 || !holding { C::new(0.0, 0.0) } else { u / (r * m * i.vn) * target.gain }
        };
        let local = hold.sense.is_empty();
        for i in hold.connections(net) {
            let u = across(i, x, fixed);
            let di = if math::abs(u) == 0.0 { C::new(0.0, 0.0) } else { C::new(0.0, 1.0) / u.conj() };
            let du = du(i);
            for (_, sign) in signed_pins(i) {
                out.extend([sign * di.re, sign * di.im]);
                if local {
                    out.extend([sign * du.re, sign * du.im]);
                }
            }
        }
        for i in &hold.sense {
            let du = du(i);
            for (_, sign) in signed_pins(i) {
                out.extend([sign * du.re, sign * du.im]);
            }
        }
        out.push(if holding { target.gain * target.slope } else { 1.0 });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OPEN: [f64; 2] = [f64::NEG_INFINITY, f64::INFINITY];

    #[test]
    fn shares_are_equal_within_limits() {
        assert_eq!(shares(6.0, &[OPEN, OPEN, OPEN]), vec![2.0, 2.0, 2.0]);
        assert_eq!(shares(6.0, &[[-1.0, 1.0], OPEN, [0.0, 3.0]]), vec![1.0, 2.5, 2.5]);
        assert_eq!(shares(-6.0, &[[-1.0, 1.0], OPEN]), vec![-1.0, -5.0]);
        assert_eq!(shares(0.0, &[[2.0, 3.0], OPEN]), vec![2.0, -2.0]);
        assert_eq!(shares(5.0, &[[0.0, 2.0], [0.0, 3.0]]), vec![2.0, 3.0]);
        assert_eq!(shares(1.0, &[[1.0, 1.0]]), vec![1.0]);
        assert_eq!(shares(1.0, &[]), Vec::<f64>::new());
        // Beyond all limits (a solve without them): the rest in equal parts.
        assert_eq!(shares(7.0, &[[0.0, 2.0], [0.0, 3.0]]), vec![3.0, 4.0]);
        assert_eq!(shares(-3.0, &[[-1.0, 1.0], [0.0, 1.0]]), vec![-2.0, -1.0]);
    }

    #[test]
    fn the_equation_is_the_voltage_inside_the_limits_and_the_limit_beyond() {
        let t = Target { set: 1.0, slope: 0.0, limits: [-1.0, 1.0], gain: 10.0 };
        assert_eq!(t.equation(0.5, 1.0), (0.0, true));
        assert_eq!(t.equation(1.0, 0.9), (0.0, false)); // full support, voltage low: a root
        assert_eq!(t.equation(-1.0, 1.1), (0.0, false));
        let (f, holding) = t.equation(1.0, 1.05); // full support, voltage high: leaves the limit
        assert!(f > 0.0 && holding);
    }
}
