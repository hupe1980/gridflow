//! Current-injection Newton–Raphson in rectangular coordinates.
//!
//! Unknowns are the real and imaginary parts of every free pin voltage; the mismatch is the
//! current balance `F(V) = Y_LL·V − b − i(V)` (Garcia, Pereira, Carneiro, da Costa & Martins
//! 2000, IEEE TPWRS 15(2); four conductors: Penido, de Araujo, Carneiro, Pereira & Garcia 2008,
//! IEEE TPWRS 23(2)). The Jacobian is the real form of `Y_LL` plus the load derivatives, which
//! for `I = conj(S_n)·(|u|/u_n)^k / ū` are `∂I/∂u = conj(S_n)/u_n^k·(k/2)·|u|^{k−2}` and
//! `∂I/∂ū = conj(S_n)/u_n^k·|u|^k/ū²·(k/2 − 1)` (Wirtinger calculus: Kreutz-Delgado 2009,
//! arXiv:0906.4835, §4). Q(U) and P(U) generators add their derivatives the same way: the
//! power depends on the mean voltage magnitude of all the generator's connections, which
//! couples them (see `network::control`). Generators that hold a voltage border the system with
//! one reactive power and one equation each (see `network::hold`); on such a grid, whose angles
//! may be far from the start, the steps are those of the power balance in polar coordinates
//! (Tinney & Hart 1967, IEEE TPAS 86(11); see [`power_balance`] and [`step`]). Steps are damped by
//! backtracking on the norm of the equations solved (Armijo, factor ½, at most 10 halvings; Dennis & Schnabel 1996,
//! *Numerical Methods for Unconstrained Optimization and Nonlinear Equations*, §6.3).
//!
//! The Newton direction lowers the mismatch norm wherever the Jacobian is regular, and near a
//! solution the full step does. Damped steps that lower the norm by less than 1 % [`STALLS`]
//! iterations in a row mean the iterate sits on a plateau of the norm at a non-zero value, where
//! the Jacobian turns singular: a grid without an operating point (the optimal multiplier tends to zero: Iwamoto & Tamura 1981, IEEE TPAS 100(4); the
//! closest unsolvable point: Overbye 1994, IEEE TPWRS 9(3), §II). Newton stops there as
//! unsolvable.

use super::fixed_point::State;
use super::{Case, Prepared, inject, pin_voltage};
use crate::error::StopReason;
use crate::lu::Pattern;
use crate::math;
use crate::network::hold::{self, Target};
use crate::network::{Injection, Pin, control};
use num_complex::Complex64 as C;

/// The real Jacobian pattern: 2×2 blocks of `Y_LL`, then of every load connection and control,
/// then the border of the held voltages.
pub(crate) fn pattern(prep: &Prepared) -> Option<Pattern> {
    let net = &prep.network;
    let mut entries = Vec::with_capacity(4 * net.y_entries.len() + 16 * net.injections.len());
    for &(r, c) in &net.y_entries {
        entries.extend([(2 * r, 2 * c), (2 * r, 2 * c + 1), (2 * r + 1, 2 * c), (2 * r + 1, 2 * c + 1)]);
    }
    for inj in &net.injections {
        for (a, b) in blocks(inj) {
            entries.extend([(2 * a, 2 * b), (2 * a, 2 * b + 1), (2 * a + 1, 2 * b), (2 * a + 1, 2 * b + 1)]);
        }
    }
    let mut pairs = Vec::new();
    control::pattern(net, &mut pairs);
    // Controls couple the phases of a node, which the admittance matrix need not.
    let coupled = !pairs.is_empty();
    for (a, b) in pairs {
        entries.extend([(2 * a, 2 * b), (2 * a, 2 * b + 1), (2 * a + 1, 2 * b), (2 * a + 1, 2 * b + 1)]);
    }
    let border = entries.len();
    hold::pattern(net, &mut entries);
    let order = if coupled { None } else { order(prep, &entries[border..]) };
    match order {
        Some(order) => Pattern::with_order(size(prep), &entries, order),
        None => Pattern::new(size(prep), &entries),
    }
    .ok()
}

/// The order of the admittance matrix for the Jacobian, whose blocks have its pattern: the two
/// unknowns of a pin together, a held voltage's reactive power right after the last pin its
/// equations in `border` touch, where it adds no fill.
fn order(prep: &Prepared, border: &[(usize, usize)]) -> Option<Vec<usize>> {
    let pins = prep.pin_order()?;
    let mut step = vec![0; pins.len()];
    for (k, &p) in pins.iter().enumerate() {
        step[p] = k;
    }
    let n = 2 * pins.len();
    let mut last = vec![0; size(prep) - n];
    for &(r, c) in border {
        for (q, pin) in [(r, c), (c, r)] {
            if q >= n && pin < n {
                last[q - n] = last[q - n].max(step[pin / 2]);
            }
        }
    }
    let mut after: Vec<(usize, usize)> = last.into_iter().zip(n..).collect();
    after.sort_unstable();
    let mut after = after.into_iter().peekable();
    let mut order = Vec::with_capacity(size(prep));
    for (k, &p) in pins.iter().enumerate() {
        order.extend([2 * p, 2 * p + 1]);
        while let Some((_, q)) = after.next_if(|&(last, _)| last == k) {
            order.push(q);
        }
    }
    Some(order)
}

/// The number of real unknowns: two per free pin, one per held voltage.
pub(crate) fn size(prep: &Prepared) -> usize {
    2 * prep.size() + prep.network.holds.len()
}

/// The Jacobian blocks a load connection touches, with their sign, in a fixed order.
fn blocks(inj: &Injection) -> impl Iterator<Item = (usize, usize)> {
    let free = |p: Pin| if let Pin::Free(i) = p { Some(i) } else { None };
    let (a, b) = (free(inj.from), free(inj.to));
    [(a, a), (a, b), (b, a), (b, b)].into_iter().filter_map(|(x, y)| Some((x?, y?)))
}

fn signed_blocks(inj: &Injection) -> impl Iterator<Item = f64> {
    let free = |p: Pin| matches!(p, Pin::Free(_));
    let (a, b) = (free(inj.from), free(inj.to));
    [(a, a, 1.0), (a, b, -1.0), (b, a, -1.0), (b, b, 1.0)]
        .into_iter()
        .filter_map(|(x, y, s)| (x && y).then_some(s))
}

/// Real 2×2 derivative block of a load current with respect to its across-voltage.
fn derivative(inj: &Injection, s: C, u: C) -> [[f64; 2]; 2] {
    let r = math::abs(u);
    if r == 0.0 {
        return [[0.0; 2]; 2];
    }
    let k = f64::from(inj.k);
    let c = s.conj() / math::powi(inj.vn, i32::from(inj.k));
    let a = c * (k / 2.0) * math::pow(r, k - 2.0);
    let b = c * math::pow(r, k) / (u.conj() * u.conj()) * (k / 2.0 - 1.0);
    let (p, m) = (a + b, a - b);
    [[p.re, -m.im], [p.im, m.re]]
}

/// The real form of `Y_LL`, the constant part of the Jacobian.
pub(crate) fn admittance_values(prep: &Prepared) -> Vec<f64> {
    let mut out = Vec::with_capacity(4 * prep.network.y_values.len());
    for y in &prep.network.y_values {
        out.extend([y.re, -y.im, y.im, y.re]);
    }
    out
}

/// The Jacobian values at `x`, in the order of [`pattern`]: `Y_LL`, the load derivatives,
/// the control couplings, then the border of the held voltages.
pub(crate) fn values_at(
    prep: &Prepared,
    case: &Case,
    targets: &[Target],
    x: &[C],
    base_values: &[f64],
    effective: &mut Vec<C>,
    values: &mut Vec<f64>,
) {
    let net = &prep.network;
    values.clear();
    values.extend_from_slice(base_values);
    let dynamic = control::has_dynamic(net);
    let powers: &[C] = if dynamic {
        control::effective(net, case, x, effective);
        effective
    } else {
        &case.s
    };
    for (inj, &s) in net.injections.iter().zip(powers) {
        let u = pin_voltage(inj.from, x, &case.fixed) - pin_voltage(inj.to, x, &case.fixed);
        let d = derivative(inj, s, u);
        for sign in signed_blocks(inj) {
            values.extend([sign * d[0][0], sign * d[0][1], sign * d[1][0], sign * d[1][1]]);
        }
    }
    if dynamic {
        control::values(net, case, x, values);
        hold::values(net, targets, x, &case.fixed, values);
    }
}

/// The current balance `f` and the equations `phi` of the held voltages at the state `v`, and
/// the norm of the equations solved, each row divided by its diagonal admittance (`weight`) and
/// each held voltage's by its gain: a voltage, the scale of the step that decides convergence.
/// Unscaled, the rounding error of a stiff source's admittance (1e24 per unit for an ideal
/// slack) hides every other row from the line search (Jacobi scaling of the residual, Dennis &
/// Schnabel 1996, §7.1).
#[allow(clippy::too_many_arguments)]
fn mismatch(
    prep: &Prepared,
    case: &Case,
    targets: &[Target],
    weight: &[f64],
    v: &[C],
    inj: &mut [C],
    f: &mut [C],
    phi: &mut Vec<f64>,
) -> f64 {
    let net = &prep.network;
    inject(net, case, v, inj);
    for (i, x) in f.iter_mut().enumerate() {
        *x = -case.b[i] - inj[i];
    }
    for (&(r, c), &y) in net.y_entries.iter().zip(&net.y_values) {
        f[r] += y * v[c];
    }
    phi.clear();
    phi.extend(hold::equations(net, targets, v, &case.fixed));
    // With held voltages the steps solve the power balance v̄·F, so its norm judges them.
    let polar = !net.holds.is_empty();
    let balance = f.iter().zip(v).zip(weight).map(|((f, &v), w)| {
        w * w * if polar && turns(v) { f.norm_sqr() * v.norm_sqr() } else { f.norm_sqr() }
    });
    let held = phi.iter().enumerate().map(|(g, x)| hold::as_voltage(targets, g, *x)).map(|u| u * u);
    (balance.sum::<f64>() + held.sum::<f64>()).sqrt()
}

/// Whether a voltage has an angle to speak of: a phase's does, a neutral's is near zero.
fn turns(v: C) -> bool {
    math::abs(v) > 0.5
}

/// Turns the Jacobian of the current balance `F` into that of the power balance `v̄·F`, divided by
/// `v̄`: `∂(v̄·F)/v̄ = ∂F + F/v̄·∂v̄`. `diagonal` holds each pin with its entry in the pattern.
fn power_balance(diagonal: &[(usize, usize)], v: &[C], f: &[C], values: &mut [f64]) {
    for &(i, k) in diagonal {
        if turns(v[i]) {
            let d = f[i] / v[i].conj();
            for (value, d) in values[4 * k..].iter_mut().zip([d.re, d.im, d.im, -d.re]) {
                *value += d;
            }
        }
    }
}

/// `out = x + alpha·dx` for the state `x` of `n` voltages and the held reactive powers. On a
/// grid with held voltages `Δv/v` changes the logarithm of the voltage, its magnitude and angle.
fn step(x: &[C], dx: &[f64], alpha: f64, n: usize, out: &mut [C]) {
    let (dv, dq) = dx.split_at(2 * n);
    let polar = !dq.is_empty();
    for ((o, x), &[re, im]) in out.iter_mut().zip(x).zip(dv.as_chunks::<2>().0) {
        let d = alpha * C::new(re, im);
        *o = if polar && turns(*x) { x * math::cexp(d / x) } else { x + d };
    }
    for ((o, x), d) in out.iter_mut().zip(x).skip(n).zip(dq) {
        *o = x + alpha * d;
    }
}

/// Consecutive damped steps that lower the mismatch norm by less than 1 % after which Newton
/// stops as unsolvable.
const STALLS: u32 = 4;

/// Outcome of a Newton attempt.
pub(crate) struct Outcome {
    pub x: Vec<C>,
    pub iterations: u32,
    pub residuals: Vec<f64>,
    pub state: State,
    pub worst: usize,
    /// The free pin with the largest current mismatch at the last iterate, and that mismatch
    /// (per unit).
    pub mismatch: Option<(usize, f64)>,
}

/// The free pin with the largest current mismatch and its magnitude.
fn largest(f: &[C]) -> Option<(usize, f64)> {
    f.iter().map(|x| math::abs(*x)).enumerate().fold(None, |best, (i, m)| match best {
        Some((_, b)) if b >= m => best,
        _ if m.is_finite() => Some((i, m)),
        _ => best,
    })
}

/// Newton from `x0` (voltages, then held reactive powers) until the largest step is below
/// `tolerance` (per unit).
pub(crate) fn solve(
    prep: &Prepared,
    case: &Case,
    targets: &[Target],
    x0: Vec<C>,
    tolerance: f64,
    limit: u32,
) -> Outcome {
    let net = &prep.network;
    let n = net.free_base.len();
    let mut out = Outcome {
        x: x0,
        iterations: 0,
        residuals: Vec::new(),
        state: State::Running,
        worst: 0,
        mismatch: None,
    };
    let Some(pattern) = prep.jacobian() else {
        out.state = State::Failed(StopReason::Singular);
        return out;
    };
    let mut inj = vec![C::new(0.0, 0.0); n];
    let mut f = vec![C::new(0.0, 0.0); n];
    let mut phi = Vec::new();
    let mut diagonal = Vec::new();
    if !net.holds.is_empty() {
        diagonal.extend((0..).zip(&net.y_entries).filter(|(_, (r, c))| r == c).map(|(k, e)| (e.0, k)));
        diagonal.sort_unstable();
        diagonal.dedup_by_key(|(i, _)| *i);
    }
    let mut trial = out.x.clone();
    let base_values = admittance_values(prep);
    let mut values = base_values.clone();
    let unknowns = size(prep);
    let mut rhs = vec![0.0f64; unknowns];
    let mut effective = Vec::new();
    let mut weight = vec![0.0f64; n];
    for (&(r, c), y) in net.y_entries.iter().zip(&net.y_values) {
        if r == c {
            weight[r] += math::abs(*y);
        }
    }
    for w in &mut weight {
        *w = if *w > 0.0 { 1.0 / *w } else { 1.0 };
    }
    let mut norm = mismatch(prep, case, targets, &weight, &out.x, &mut inj, &mut f, &mut phi);
    let mut stalls = 0;
    while out.iterations < limit {
        values_at(prep, case, targets, &out.x, &base_values, &mut effective, &mut values);
        power_balance(&diagonal, &out.x, &f, &mut values);
        let Ok(factor) = pattern.factor(&values) else {
            out.state = State::Failed(StopReason::Singular);
            return out;
        };
        for i in 0..n {
            rhs[2 * i] = -f[i].re;
            rhs[2 * i + 1] = -f[i].im;
        }
        for (r, phi) in rhs[2 * n..].iter_mut().zip(&phi) {
            *r = -phi;
        }
        factor.solve(&mut rhs);
        if rhs.iter().any(|x| !x.is_finite()) {
            out.state = State::Failed(StopReason::Singular);
            out.iterations += 1;
            out.residuals.push(f64::INFINITY);
            return out;
        }
        // The full step decides convergence; damping only shortens it.
        let mut full: f64 = 0.0;
        for i in 0..n {
            let d = math::abs(C::new(rhs[2 * i], rhs[2 * i + 1]));
            if d > full {
                full = d;
                out.worst = i;
            }
        }
        // The held voltages: their step in reactive power, as the voltage it stands for.
        let mut held: f64 = 0.0;
        for (g, dq) in rhs[2 * n..].iter().enumerate() {
            held = held.max(hold::as_voltage(targets, g, *dq));
        }
        full = full.max(held);
        if full <= tolerance {
            // The full Newton step estimates the remaining error: converged, once the held
            // voltages meet their equations there too (the step may cross a limit).
            step(&out.x, &rhs, 1.0, n, &mut trial);
            let met = targets.is_empty() || {
                norm = mismatch(prep, case, targets, &weight, &trial, &mut inj, &mut f, &mut phi);
                phi.iter().enumerate().all(|(g, x)| hold::as_voltage(targets, g, *x) <= tolerance)
            };
            out.x.copy_from_slice(&trial);
            out.iterations += 1;
            out.residuals.push(full);
            if met {
                hold::clamp(targets, &mut out.x, n);
                out.state = State::Converged;
                return out;
            }
            continue;
        }
        // Backtracking line search.
        let mut alpha = 1.0;
        let mut trial_norm = f64::INFINITY;
        for _ in 0..=10 {
            step(&out.x, &rhs, alpha, n, &mut trial);
            trial_norm = mismatch(prep, case, targets, &weight, &trial, &mut inj, &mut f, &mut phi);
            if trial_norm.is_finite() && trial_norm <= (1.0 - 1e-4 * alpha) * norm {
                break;
            }
            alpha *= 0.5;
        }
        // A damped step that barely lowers the norm: the iterate is on a plateau of ‖F‖.
        let stalled = alpha < 1.0 && trial_norm.is_finite() && trial_norm > 0.99 * norm;
        out.x.copy_from_slice(&trial);
        norm = trial_norm;
        out.iterations += 1;
        out.residuals.push(full);
        out.mismatch = largest(&f);
        if !full.is_finite() || !norm.is_finite() {
            out.state = State::Failed(StopReason::NonFinite);
            return out;
        }
        stalls = if stalled { stalls + 1 } else { 0 };
        if stalls == STALLS {
            out.state = State::Failed(StopReason::Unsolvable);
            return out;
        }
    }
    out.state = State::Failed(StopReason::IterationLimit);
    out
}
