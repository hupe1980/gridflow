//! Tap regulators: on-load tap changers that keep a controlled voltage in a band.
//!
//! The taps are a discrete outer loop around the power flow (Peterson & Scott Meyer 1971,
//! IEEE Trans. PAS-90(1)): every round is a converged power flow at given positions, from
//! which each regulator's controlled voltage decides its next position. Regulators are
//! decided in ranks, from the sources outward (an upstream tap moves every downstream
//! voltage). Within a rank the first move is predicted: the controlled voltage scales with
//! the tapped winding's rated voltage, up when the tap is on the controlled side and down
//! otherwise, exact for an unloaded transformer on a stiff source. Every later move is one
//! position, until the strategy's condition holds, a limit is reached, or the band lies
//! between two adjacent positions (then the one closer to the set point is kept).
//!
//! The controlled voltage is `√3·|U₁ − I₁·Z|` at the controlled side: the positive-sequence
//! (Fortescue 1918) phase voltage `U₁` and current `I₁` leaving the transformer into the
//! grid, behind the line-drop compensation `Z = r + jx` (Kersting 2017, ch. 7), line to line.

use crate::error::Error;
use crate::math;
use crate::model::{Id, Model, Side, Tap, Terminal};
use crate::network::{Network, Pin, Port, S_BASE};
use crate::solve::{Converged, Taps, pin_voltage};
use num_complex::Complex64 as C;
use std::collections::VecDeque;

/// What a regulator achieved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegulatorState {
    /// The controlled voltage lies in the band.
    InBand,
    /// Outside the band between two adjacent positions: the band is narrower than a step.
    Outside,
    /// Outside the band with the tap at its limit in the needed direction.
    AtLimit,
    /// Switched off, or its controlled side is not energized.
    Off,
}

impl RegulatorState {
    /// `in_band`, `outside`, `at_limit` or `off`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            RegulatorState::InBand => "in_band",
            RegulatorState::Outside => "outside",
            RegulatorState::AtLimit => "at_limit",
            RegulatorState::Off => "off",
        }
    }
}

/// Tap regulators of a solution, one row per regulator in model order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RegulatorTable {
    /// Regulator id.
    pub id: Vec<Id>,
    /// The regulated transformer.
    pub transformer: Vec<Id>,
    /// The tap position.
    pub tap: Vec<i32>,
    /// Controlled voltage, line to line (V); NaN when off.
    pub u_control: Vec<f64>,
    /// What the regulator achieved.
    pub state: Vec<RegulatorState>,
}

impl RegulatorTable {
    /// The number of regulators.
    #[must_use]
    pub fn len(&self) -> usize {
        self.id.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.id.is_empty()
    }
}

/// An active regulator (switched on) of the search.
#[derive(Clone, Debug)]
struct Reg {
    /// Index into `model.regulators`.
    index: usize,
    /// Index into `model.transformers`.
    transformer: usize,
    tap: Tap,
    side: Side,
    lo: f64,
    hi: f64,
    set: f64,
    z: C,
    rank: usize,
    /// Positions minus one: steps run from the minimum- to the maximum-voltage position.
    steps: i32,
    /// Whether the controlled voltage rises with the step (tap on the controlled side).
    rising: bool,
    /// Rated voltage of the tapped winding before the tap.
    winding: f64,
}

impl Reg {
    fn position(&self, step: i32) -> i32 {
        if self.tap.max < self.tap.min { self.tap.min - step } else { self.tap.min + step }
    }

    fn step_of(&self, position: i32) -> i32 {
        (position - self.tap.min).abs()
    }

    /// The controlled voltage's scale at `step`, relative to the tapped winding.
    fn scale(&self, step: i32) -> f64 {
        let w = self.winding + self.tap.shift_at(self.position(step));
        if self.rising { w } else { 1.0 / w }
    }
}

/// The regulators of a grid and the strategy.
#[derive(Clone, Debug)]
pub(crate) struct Search {
    regs: Vec<Reg>,
    ranks: usize,
    taps: Taps,
    /// Rounds allowed per rank.
    bound: u32,
}

/// One regulator's progress within its rank.
#[derive(Clone, Copy, Debug, Default)]
struct Progress {
    /// Decided for this rank.
    frozen: bool,
    /// Moved at least once in this rank (the first move is predicted).
    moved: bool,
    /// The previous step, its controlled voltage, and the voltage direction of the move from it.
    prev: Option<(i32, f64, i8)>,
    /// The step at the start of the rank.
    origin: i32,
}

/// The search of one scenario.
#[derive(Clone, Debug)]
pub(crate) struct State {
    steps: Vec<i32>,
    progress: Vec<Progress>,
    rank: usize,
    rounds: u32,
    /// The solves at the last two positions, to step back without solving again.
    previous: Vec<(Vec<i32>, Converged)>,
}

/// What a scenario does next.
pub(crate) enum Next {
    /// Solve at the state's new positions.
    Solve,
    /// Settled: the last solve is the result.
    Done,
}

impl Search {
    /// The search over the switched-on regulators of `model`; `None` when there are none or
    /// the strategy holds the taps.
    pub fn new(model: &Model, taps: Taps) -> Option<Search> {
        if taps == Taps::Hold || !model.regulators.iter().any(|r| r.status) {
            return None;
        }
        let index: std::collections::HashMap<Id, usize> =
            model.transformers.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
        let mut regs = Vec::new();
        for (k, r) in model.regulators.iter().enumerate() {
            let Some(&t) = index.get(&r.transformer) else { continue };
            let transformer = &model.transformers[t];
            let (Some(tap), true) = (transformer.tap, r.status) else { continue };
            let winding = match tap.side {
                Side::From => transformer.u1.0,
                Side::To => transformer.u2.0,
            };
            regs.push(Reg {
                index: k,
                transformer: t,
                tap,
                side: r.side,
                lo: r.u_set.0 - r.u_band.0 / 2.0,
                hi: r.u_set.0 + r.u_band.0 / 2.0,
                set: r.u_set.0,
                z: C::new(r.r.0, r.x.0),
                rank: 0,
                steps: (tap.max - tap.min).abs(),
                rising: tap.side == r.side,
                winding,
            });
        }
        if regs.is_empty() {
            return None;
        }
        let ranks = rank(model, &mut regs);
        let widest = regs.iter().map(|r| r.steps).max().unwrap_or(0);
        let bound = 2 * (widest.unsigned_abs() + 1) + 2;
        Some(Search { regs, ranks, taps, bound })
    }

    /// The start of a scenario: every tap at its given position.
    pub fn start(&self) -> State {
        State {
            steps: self.regs.iter().map(|r| r.step_of(r.tap.pos)).collect(),
            progress: vec![Progress::default(); self.regs.len()],
            rank: 0,
            rounds: 0,
            previous: Vec::new(),
        }
    }

    /// The tap positions of `state`, as `(transformer index, position)`.
    pub fn positions<'a>(&'a self, state: &'a State) -> impl Iterator<Item = (usize, i32)> + 'a {
        self.regs.iter().zip(&state.steps).map(|(r, &s)| (r.transformer, r.position(s)))
    }

    /// The positions of `state` as a key.
    pub fn key(state: &State) -> Vec<i32> {
        state.steps.clone()
    }

    /// Whether `state` is at the given positions.
    pub fn at_start(&self, state: &State) -> bool {
        self.regs.iter().zip(&state.steps).all(|(r, &s)| r.position(s) == r.tap.pos)
    }

    /// The controlled voltage of every active regulator at the solved `v`; NaN when its
    /// controlled side is not energized.
    pub fn measure(&self, net: &Network, fixed: &[C], v: &[C]) -> Vec<f64> {
        self.regs.iter().map(|r| controlled(net, fixed, v, r.transformer, r.side, r.z)).collect()
    }

    /// Per active regulator: its index in the model and the position its tap is at.
    pub fn taps(&self) -> impl Iterator<Item = (usize, i32)> + '_ {
        self.regs.iter().map(|r| (r.index, r.tap.pos))
    }

    /// The position next to `position` towards the band of active regulator `k` at the
    /// controlled voltage `u`, with the side of the band it lies on (−1 below, 1 above);
    /// `None` in the band, at the end of the range or without voltage.
    pub fn towards_band(&self, k: usize, position: i32, u: f64) -> Option<(i32, i8)> {
        let reg = self.regs.get(k)?;
        let side: i8 = if u < reg.lo {
            -1
        } else if u > reg.hi {
            1
        } else {
            return None;
        };
        let raise = side < 0;
        let step = reg.step_of(position) + if raise == reg.rising { 1 } else { -1 };
        (0..=reg.steps).contains(&step).then(|| (reg.position(step), side))
    }

    /// The transformer (its index in the model) of active regulator `k`.
    pub fn transformer(&self, k: usize) -> Option<usize> {
        self.regs.get(k).map(|r| r.transformer)
    }

    /// Decide the next positions of `state` from the controlled voltages `u` of the solve at
    /// its current positions.
    ///
    /// # Errors
    /// [`Error::Regulation`] when a rank exceeds its round bound.
    pub fn advance(&self, state: &mut State, u: &[f64]) -> Result<Next, Error> {
        while state.rank < self.ranks {
            let mut changed = false;
            for (k, reg) in self.regs.iter().enumerate() {
                if reg.rank != state.rank || state.progress[k].frozen {
                    continue;
                }
                let Some(&uk) = u.get(k) else { continue };
                if !uk.is_finite() {
                    state.progress[k].frozen = true;
                    continue;
                }
                changed |= self.decide(reg, &mut state.steps[k], &mut state.progress[k], uk);
            }
            if changed {
                state.rounds += 1;
                if state.rounds > self.bound {
                    let regulators = self
                        .regs
                        .iter()
                        .zip(&state.progress)
                        .filter(|(r, p)| r.rank == state.rank && !p.frozen)
                        .map(|(r, _)| r.index as Id)
                        .collect();
                    return Err(Error::Regulation {
                        regulators,
                        message: format!("the taps still moved after {} power flows", self.bound),
                    });
                }
                return Ok(Next::Solve);
            }
            state.rank += 1;
            state.rounds = 0;
        }
        Ok(Next::Done)
    }

    /// One regulator's move; whether its step changed.
    fn decide(&self, reg: &Reg, step: &mut i32, p: &mut Progress, u: f64) -> bool {
        // Highest is Lowest mirrored: negate the voltage and the band.
        let flip = self.taps == Taps::Highest;
        let (lo, hi, set) = if flip { (-reg.hi, -reg.lo, -reg.set) } else { (reg.lo, reg.hi, reg.set) };
        let x = if flip { -u } else { u };
        // Steps that raise the (possibly negated) voltage.
        let up: i32 = if reg.rising == flip { -1 } else { 1 };
        let lowest = self.taps != Taps::Band;
        let s = *step;
        let go = |p: &mut Progress, step: &mut i32, to: i32, vdir: i8| -> bool {
            if !(0..=reg.steps).contains(&to) {
                p.frozen = true;
                return false;
            }
            p.prev = Some((s, x, vdir));
            p.moved = true;
            *step = to;
            true
        };
        if !p.moved {
            p.moved = true;
            p.origin = s;
            let target = self.predict(reg, s, u);
            if target != s {
                p.prev = Some((s, x, if (target - s) * up > 0 { 1 } else { -1 }));
                *step = target;
                return true;
            }
        }
        let adjacent = p.prev.filter(|&(ps, _, _)| (ps - s).abs() == 1);
        // Keep the one of two adjacent positions whose voltage is closer to the set point.
        let closer = |p: &mut Progress, step: &mut i32, ps: i32, px: f64| -> bool {
            p.frozen = true;
            if (px - set).abs() < (x - set).abs() {
                *step = ps;
                return true;
            }
            false
        };
        if x < lo {
            match adjacent {
                // Came down from a position at or above the band.
                Some((ps, px, -1)) if px <= hi => {
                    p.frozen = true;
                    *step = ps;
                    true
                }
                Some((ps, px, -1)) => closer(p, step, ps, px),
                _ => go(p, step, s + up, 1),
            }
        } else if x > hi {
            match adjacent {
                // Came up from a position in the band.
                Some((ps, px, 1)) if px >= lo => {
                    p.frozen = true;
                    *step = ps;
                    true
                }
                Some((ps, px, 1)) => closer(p, step, ps, px),
                _ => go(p, step, s - up, -1),
            }
        } else if lowest && !matches!(adjacent, Some((_, _, 1))) {
            // In band: probe the next lower position.
            go(p, step, s - up, -1)
        } else if let (false, Some((ps, px, _))) = (lowest, p.prev) {
            // Band: the in-band position nearest the origin. A position between this one and
            // the origin is tried when the secant through the last two solves puts it in the
            // band or within a quarter step of it.
            let d = (p.origin - s).signum();
            let next = s + d;
            let delta = (x - px) / f64::from(s - ps);
            let guess = x + delta * f64::from(d);
            let margin = 0.25 * delta.abs();
            if d != 0 && next != p.origin && guess >= lo - margin && guess <= hi + margin {
                go(p, step, next, if d * up > 0 { 1 } else { -1 })
            } else {
                p.frozen = true;
                false
            }
        } else {
            p.frozen = true;
            false
        }
    }

    /// The predicted step: the controlled voltage scales with the tapped winding.
    fn predict(&self, reg: &Reg, s: i32, u: f64) -> i32 {
        let at = reg.scale(s);
        let mut best = s;
        let mut best_key = (f64::INFINITY, f64::INFINITY);
        for t in 0..=reg.steps {
            let x = u * reg.scale(t) / at;
            let outside = (reg.lo - x).max(x - reg.hi).max(0.0);
            let rank = match self.taps {
                Taps::Lowest => x,
                Taps::Highest => -x,
                _ => f64::from((t - s).abs()),
            };
            let key = (outside, rank);
            if key < best_key {
                best_key = key;
                best = t;
            }
        }
        best
    }

    /// The regulator table of a settled scenario (or of the given positions when `state` is
    /// `None`).
    pub fn table(model: &Model, search: Option<&Search>, state: Option<&State>, u: &[f64]) -> RegulatorTable {
        let mut out = RegulatorTable::default();
        for (k, r) in model.regulators.iter().enumerate() {
            let t = model.transformers.iter().find(|t| t.id == r.transformer);
            let found = search.and_then(|s| s.regs.iter().position(|g| g.index == k).map(|j| (s, j)));
            let (tap, uk) = match (found, state) {
                (Some((s, j)), Some(st)) => {
                    (s.regs[j].position(st.steps[j]), u.get(j).copied().unwrap_or(f64::NAN))
                }
                _ => (t.and_then(|t| t.tap).map_or(0, |t| t.pos), f64::NAN),
            };
            let state = match (t.and_then(|t| t.tap), uk.is_finite() && r.status) {
                (Some(tp), true) => classify(&tp, tap, r.side, uk, r.u_set.0, r.u_band.0),
                _ => RegulatorState::Off,
            };
            out.id.push(r.id);
            out.transformer.push(r.transformer);
            out.tap.push(tap);
            out.u_control.push(if state == RegulatorState::Off { f64::NAN } else { uk });
            out.state.push(state);
        }
        out
    }

    /// The table of a solve at the given positions (no regulation), measuring every
    /// switched-on regulator.
    pub fn held(model: &Model, net: &Network, fixed: &[C], v: &[C]) -> RegulatorTable {
        let index: std::collections::HashMap<Id, usize> =
            model.transformers.iter().enumerate().map(|(k, t)| (t.id, k)).collect();
        let mut out = RegulatorTable::default();
        for r in &model.regulators {
            let t = index.get(&r.transformer).copied();
            let tap = t.and_then(|t| model.transformers[t].tap);
            let u = match t {
                Some(t) if r.status => controlled(net, fixed, v, t, r.side, C::new(r.r.0, r.x.0)),
                _ => f64::NAN,
            };
            let state = match tap {
                Some(tp) if u.is_finite() => classify(&tp, tp.pos, r.side, u, r.u_set.0, r.u_band.0),
                _ => RegulatorState::Off,
            };
            out.id.push(r.id);
            out.transformer.push(r.transformer);
            out.tap.push(tap.map_or(0, |t| t.pos));
            out.u_control.push(if state == RegulatorState::Off { f64::NAN } else { u });
            out.state.push(state);
        }
        out
    }
}

impl State {
    /// Keep the solve at the current positions for a possible step back.
    pub fn remember(&mut self, converged: &Converged) {
        if self.recall().is_some() {
            return;
        }
        if self.previous.len() == 2 {
            self.previous.remove(0);
        }
        self.previous.push((self.steps.clone(), converged.clone()));
    }

    /// The remembered solve at the current positions, if any.
    pub fn recall(&self) -> Option<&Converged> {
        self.previous.iter().find(|(steps, _)| *steps == self.steps).map(|(_, c)| c)
    }

    /// Forget the remembered solves (a settled scenario keeps only its result).
    pub fn forget(&mut self) {
        self.previous = Vec::new();
    }
}

/// The state of a regulator at `position` with controlled voltage `u`.
fn classify(tap: &Tap, position: i32, side: Side, u: f64, set: f64, band: f64) -> RegulatorState {
    let (lo, hi) = (set - band / 2.0, set + band / 2.0);
    if (lo..=hi).contains(&u) {
        return RegulatorState::InBand;
    }
    // The position at maximum controlled voltage: maximum winding voltage when the tap is on
    // the controlled side.
    let top = if tap.side == side { tap.max } else { tap.min };
    let bottom = if tap.side == side { tap.min } else { tap.max };
    let limit = if u < lo { top } else { bottom };
    if position == limit { RegulatorState::AtLimit } else { RegulatorState::Outside }
}

/// `√3·|U₁ − I₁·Z|` at `side` of transformer `t`, in volts; NaN when not energized.
fn controlled(net: &Network, fixed: &[C], v: &[C], t: usize, side: Side, z: C) -> f64 {
    let Some(stamp) = net.transformer_stamps.get(t).copied().flatten().and_then(|k| net.stamps.get(k)) else {
        return f64::NAN;
    };
    let m = stamp.pins.len();
    let a = math::polar(1.0, 2.0 * core::f64::consts::FRAC_PI_3);
    let mut u1 = C::new(0.0, 0.0);
    let mut i1 = C::new(0.0, 0.0);
    let mut phases = 0;
    for (j, port) in stamp.ports.iter().enumerate() {
        let Port::Conductor { side: s, terminal, .. } = *port else { continue };
        if s != side || terminal == Terminal::N {
            continue;
        }
        if stamp.pins[j] == Pin::Open {
            return f64::NAN;
        }
        let base = stamp.bases[j];
        let row = &stamp.y.data[j * m..(j + 1) * m];
        let into: C = row.iter().zip(&stamp.pins).map(|(y, &q)| y * pin_voltage(q, v, fixed)).sum();
        let volts = pin_voltage(stamp.pins[j], v, fixed) * base;
        let amps = -into * S_BASE / base;
        let rot = match terminal {
            Terminal::A => C::new(1.0, 0.0),
            Terminal::B => a,
            _ => a * a,
        };
        u1 += rot * volts;
        i1 += rot * amps;
        phases += 1;
    }
    match phases {
        0 => f64::NAN,
        1 => 3f64.sqrt() * math::abs(u1 - i1 * z),
        _ => 3f64.sqrt() * math::abs((u1 - i1 * z) / 3.0),
    }
}

/// Rank every regulator by the number of regulated transformers between a source and it,
/// itself included (0-1 breadth-first search); returns the number of ranks.
fn rank(model: &Model, regs: &mut [Reg]) -> usize {
    let index: std::collections::HashMap<Id, usize> =
        model.nodes.iter().enumerate().map(|(k, n)| (n.id, k)).collect();
    let n = model.nodes.len();
    let regulated: std::collections::HashSet<usize> = regs.iter().map(|r| r.transformer).collect();
    let mut adjacent: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
    let mut edge = |a: Id, b: Id, w: u32| {
        if let (Some(&i), Some(&j)) = (index.get(&a), index.get(&b)) {
            adjacent[i].push((j, w));
            adjacent[j].push((i, w));
        }
    };
    for l in &model.lines {
        if l.from_status && l.to_status {
            edge(l.from, l.to, 0);
        }
    }
    for l in &model.links {
        if l.from_status && l.to_status {
            edge(l.from, l.to, 0);
        }
    }
    for (k, t) in model.transformers.iter().enumerate() {
        if t.from_status && t.to_status {
            edge(t.from, t.to, u32::from(regulated.contains(&k)));
        }
    }
    let mut dist = vec![u32::MAX; n];
    let mut queue = VecDeque::new();
    for s in model.sources.iter().filter(|s| s.status) {
        if let Some(&i) = index.get(&s.node) {
            dist[i] = 0;
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        for &(j, w) in &adjacent[i] {
            let d = dist[i] + w;
            if d < dist[j] {
                dist[j] = d;
                if w == 0 { queue.push_front(j) } else { queue.push_back(j) }
            }
        }
    }
    let mut levels: Vec<u32> = Vec::new();
    for r in regs.iter_mut() {
        let t = &model.transformers[r.transformer];
        let at = |id: Id| index.get(&id).map_or(u32::MAX, |&i| dist[i]);
        let d = at(t.from).min(at(t.to));
        let level = if d == u32::MAX { 0 } else { d };
        r.rank = level as usize;
        levels.push(level);
    }
    levels.sort_unstable();
    levels.dedup();
    for r in regs.iter_mut() {
        r.rank = levels.iter().position(|&l| l as usize == r.rank).unwrap_or(0);
    }
    levels.len()
}
