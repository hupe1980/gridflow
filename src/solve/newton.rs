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
//! couples them (see `network::control`). Steps are damped by backtracking on ‖F‖₂ (Armijo, factor ½, at most
//! 10 halvings; Dennis & Schnabel 1996, *Numerical Methods for Unconstrained Optimization and
//! Nonlinear Equations*, §6.3).

use super::fixed_point::State;
use super::{Case, Prepared, inject, pin_voltage};
use crate::error::StopReason;
use crate::linalg::Pattern;
use crate::network::{Injection, Pin, control};
use faer::MatMut;
use num_complex::Complex64 as C;

/// The real Jacobian pattern: 2×2 blocks of `Y_LL` then of every load connection.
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
    let mut coupled = Vec::new();
    control::pattern(net, &mut coupled);
    for (a, b) in coupled {
        entries.extend([(2 * a, 2 * b), (2 * a, 2 * b + 1), (2 * a + 1, 2 * b), (2 * a + 1, 2 * b + 1)]);
    }
    Pattern::new(2 * net.free_base.len(), &entries).ok()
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
    let r = u.norm();
    if r == 0.0 {
        return [[0.0; 2]; 2];
    }
    let k = f64::from(inj.k);
    let c = s.conj() / inj.vn.powi(i32::from(inj.k));
    let a = c * (k / 2.0) * r.powf(k - 2.0);
    let b = c * r.powf(k) / (u.conj() * u.conj()) * (k / 2.0 - 1.0);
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
/// then the control couplings.
pub(crate) fn values_at(
    prep: &Prepared,
    case: &Case,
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
        control::effective(net, &case.s, &case.status, x, &case.fixed, effective);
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
        control::values(net, &case.s, &case.status, x, &case.fixed, values);
    }
}

fn mismatch(prep: &Prepared, case: &Case, v: &[C], inj: &mut [C], f: &mut [C]) -> f64 {
    let net = &prep.network;
    inject(net, case, v, inj);
    for (i, x) in f.iter_mut().enumerate() {
        *x = -case.b[i] - inj[i];
    }
    for (&(r, c), &y) in net.y_entries.iter().zip(&net.y_values) {
        f[r] += y * v[c];
    }
    f.iter().map(C::norm_sqr).sum::<f64>().sqrt()
}

/// Outcome of a Newton attempt.
pub(crate) struct Outcome {
    pub x: Vec<C>,
    pub iterations: u32,
    pub residuals: Vec<f64>,
    pub state: State,
    pub worst: usize,
}

/// Newton from `x0` until the largest step is below `tolerance` (per unit).
pub(crate) fn solve(prep: &Prepared, case: &Case, x0: Vec<C>, tolerance: f64, limit: u32) -> Outcome {
    let net = &prep.network;
    let n = net.free_base.len();
    let mut out = Outcome { x: x0, iterations: 0, residuals: Vec::new(), state: State::Running, worst: 0 };
    let Some(pattern) = prep.jacobian() else {
        out.state = State::Failed(StopReason::Singular);
        return out;
    };
    let mut inj = vec![C::new(0.0, 0.0); n];
    let mut f = vec![C::new(0.0, 0.0); n];
    let mut trial = vec![C::new(0.0, 0.0); n];
    let base_values = admittance_values(prep);
    let mut values = base_values.clone();
    let mut rhs = vec![0.0f64; 2 * n];
    let mut effective = Vec::new();
    let mut norm = mismatch(prep, case, &out.x, &mut inj, &mut f);
    while out.iterations < limit {
        values_at(prep, case, &out.x, &base_values, &mut effective, &mut values);
        let Ok(factor) = pattern.factor(&values) else {
            out.state = State::Failed(StopReason::Singular);
            return out;
        };
        for i in 0..n {
            rhs[2 * i] = -f[i].re;
            rhs[2 * i + 1] = -f[i].im;
        }
        factor.solve(MatMut::from_column_major_slice_mut(&mut rhs, 2 * n, 1));
        if rhs.iter().any(|x| !x.is_finite()) {
            out.state = State::Failed(StopReason::Singular);
            out.iterations += 1;
            out.residuals.push(f64::INFINITY);
            return out;
        }
        // The full step decides convergence; damping only shortens it.
        let mut full: f64 = 0.0;
        for i in 0..n {
            let d = C::new(rhs[2 * i], rhs[2 * i + 1]).norm();
            if d > full {
                full = d;
                out.worst = i;
            }
        }
        if full <= tolerance {
            // The full Newton step estimates the remaining error: converged.
            for i in 0..n {
                out.x[i] += C::new(rhs[2 * i], rhs[2 * i + 1]);
            }
            out.iterations += 1;
            out.residuals.push(full);
            out.state = State::Converged;
            return out;
        }
        // Backtracking line search on ‖F‖₂.
        let mut alpha = 1.0;
        let mut trial_norm = f64::INFINITY;
        for _ in 0..=10 {
            for i in 0..n {
                trial[i] = out.x[i] + alpha * C::new(rhs[2 * i], rhs[2 * i + 1]);
            }
            trial_norm = mismatch(prep, case, &trial, &mut inj, &mut f);
            if trial_norm.is_finite() && trial_norm <= (1.0 - 1e-4 * alpha) * norm {
                break;
            }
            alpha *= 0.5;
        }
        out.x.copy_from_slice(&trial);
        norm = trial_norm;
        out.iterations += 1;
        out.residuals.push(full);
        if !full.is_finite() || !norm.is_finite() {
            out.state = State::Failed(StopReason::NonFinite);
            return out;
        }
    }
    out.state = State::Failed(StopReason::IterationLimit);
    out
}
